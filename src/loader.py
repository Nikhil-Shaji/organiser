import sys
import asyncio
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import json
import os
from collections import defaultdict

import agentops
import colorama
import ollama
import weave
from llama_index.core import Document, SimpleDirectoryReader
from llama_index.core.schema import ImageDocument
from llama_index.core.node_parser import TokenTextSplitter
from termcolor import colored

# Concurrency limit for local Ollama requests to avoid overloading VRAM / HTTP sockets
OLLAMA_SEMAPHORE = asyncio.Semaphore(2)


def record_function(name):
    def decorator(func):
        if hasattr(agentops, 'record_function'):
            return agentops.record_function(name)(func)
        return func
    return decorator


def record_tool(name):
    def decorator(func):
        if hasattr(agentops, 'record_tool'):
            return agentops.record_tool(name)(func)
        return func
    return decorator


@record_function("get directory summaries")
async def get_dir_summaries(path: str):
    doc_dicts = load_documents(path)
    summaries = await get_summaries(doc_dicts)

    # Convert path to relative path
    for summary in summaries:
        summary["file_path"] = os.path.relpath(summary["file_path"], path)

    return summaries


@record_function("load documents")
def load_documents(path: str):
    reader = SimpleDirectoryReader(
        input_dir=path,
        recursive=False,
        required_exts=[
            ".pdf",
            ".txt",
            ".png",
            ".jpg",
            ".jpeg",
        ],
    )
    splitter = TokenTextSplitter(chunk_size=2000)
    documents = []
    for docs in reader.iter_data():
        if len(docs) > 1:
            for d in docs:
                contents = splitter.split_text("\n".join(d.text))
                text = contents[0] if len(contents) > 0 else ""
                documents.append(Document(text=text[:2000], metadata=docs[0].metadata))
        else:
            text = docs[0].text[:2000] if hasattr(docs[0], 'text') and docs[0].text else ""
            documents.append(Document(text=text, metadata=docs[0].metadata))
    return documents


@record_tool("process_metadata")
def process_metadata(doc_dicts):
    file_seen = set()
    metadata_list = []
    for doc in doc_dicts:
        if doc["file_path"] not in file_seen:
            file_seen.add(doc["file_path"])
            metadata_list.append(doc)
    return metadata_list


async def summarize_document(doc, client):
    PROMPT = """
You will be provided with the contents of a file along with its metadata. Provide a summary of the contents. The purpose of the summary is to organize files based on their content. To this end provide a concise but informative summary. Make the summary as specific to the file as possible.

Write your response as a JSON object with the following schema:

```json
{
    "file_path": "path to the file including name",
    "summary": "summary of the content"
}
```
""".strip()

    file_path = doc.get("file_path", "") or doc.get("file_name", "unknown_file")
    doc_payload = {
        "file_path": file_path,
        "content": doc.get("content", "")[:2000]
    }

    max_retries = 2
    attempt = 0
    model_name = os.environ.get("OLLAMA_MODEL", "llama3")
    async_client = ollama.AsyncClient()
    
    summary_text = "Document file"
    
    async with OLLAMA_SEMAPHORE:
        while attempt < max_retries:
            try:
                # Enforce strict 10-second timeout on Ollama chat completion
                chat_completion = await asyncio.wait_for(
                    async_client.chat(
                        messages=[
                            {"role": "system", "content": PROMPT},
                            {"role": "user", "content": json.dumps(doc_payload)},
                        ],
                        model=model_name,
                        format="json",
                        options={"temperature": 0, "num_predict": 128},
                    ),
                    timeout=10.0
                )
                res_content = chat_completion["message"]["content"]
                parsed = json.loads(res_content)
                if isinstance(parsed, dict) and "summary" in parsed:
                    summary_text = parsed["summary"]
                elif isinstance(parsed, str):
                    summary_text = parsed
                break
            except Exception as e:
                attempt += 1
                print(f"Ollama document summary attempt {attempt} failed for {file_path}: {e}")
                await asyncio.sleep(0.2)

    summary = {
        "file_path": file_path,
        "summary": summary_text
    }

    try:
        print(colored(summary["file_path"], "green"))
        print(summary["summary"])
        print("-" * 80 + "\n")
    except Exception as e:
        print("Summary log error:", e)

    return summary


async def summarize_image_document(doc: ImageDocument, client):
    file_path = getattr(doc, 'image_path', '') or getattr(doc, 'file_path', 'unknown_image')
    summary_text = "Image file"
    
    async with OLLAMA_SEMAPHORE:
        try:
            async_client = ollama.AsyncClient()
            chat_completion = await asyncio.wait_for(
                async_client.chat(
                    messages=[
                        {
                            "role": "user",
                            "content": "Summarize the contents of this image in one concise sentence.",
                            "images": [file_path],
                        },
                    ],
                    model="moondream",
                    options={"num_predict": 64},
                ),
                timeout=10.0
            )
            summary_text = chat_completion["message"]["content"]
        except Exception as e:
            print(f"Error summarizing image {file_path}: {e}")

    summary = {
        "file_path": file_path,
        "summary": summary_text,
    }

    try:
        print(colored(summary["file_path"], "green"))
        print(summary["summary"])
        print("-" * 80 + "\n")
    except Exception as e:
        print("Summary log error:", e)

    return summary


async def dispatch_summarize_document(doc, client):
    try:
        if isinstance(doc, ImageDocument):
            return await summarize_image_document(doc, client)
        elif isinstance(doc, Document):
            return await summarize_document({"content": doc.text, **doc.metadata}, client)
        else:
            return {"file_path": getattr(doc, 'file_path', 'unknown'), "summary": "Generic document"}
    except Exception as e:
        print("Dispatch error:", e)
        return {"file_path": getattr(doc, 'file_path', 'unknown'), "summary": "Document processing fallback"}


async def get_summaries(documents):
    client = ollama.AsyncClient()
    summaries = await asyncio.gather(
        *[dispatch_summarize_document(doc, client) for doc in documents]
    )
    return summaries


@record_function("merge")
def merge_summary_documents(summaries, metadata_list):
    list_summaries = defaultdict(list)

    for item in summaries:
        list_summaries[item["file_path"]].append(item["summary"])

    file_summaries = {
        path: ". ".join(summaries) for path, summaries in list_summaries.items()
    }

    file_list = [
        {"summary": file_summaries.get(file["file_path"], "Summary unavailable"), **file} for file in metadata_list
    ]

    return file_list


################################################################################################
# Non-async versions of the functions                                                        #
################################################################################################


def get_file_summary(path: str):
    client = ollama.Client()
    reader = SimpleDirectoryReader(input_files=[path]).iter_data()

    docs = next(reader)
    splitter = TokenTextSplitter(chunk_size=2000)
    text = splitter.split_text("\n".join([d.text for d in docs]))[0] if hasattr(docs[0], 'text') else ""
    doc = Document(text=text[:2000], metadata=docs[0].metadata)
    summary = dispatch_summarize_document_sync(doc, client)
    return summary


def dispatch_summarize_document_sync(doc, client):
    if isinstance(doc, ImageDocument):
        return summarize_image_document_sync(doc, client)
    elif isinstance(doc, Document):
        return summarize_document_sync({"content": doc.text, **doc.metadata}, client)
    else:
        return {"file_path": getattr(doc, 'file_path', 'unknown'), "summary": "Generic document"}


def summarize_document_sync(doc, client):
    PROMPT = """
You will be provided with the contents of a file along with its metadata. Provide a summary of the contents. The purpose of the summary is to organize files based on their content. To this end provide a concise but informative summary. Make the summary as specific to the file as possible.

Write your response as a JSON object with the following schema:
    
```json 
{
    "file_path": "path to the file including name",
    "summary": "summary of the content"
}
```
""".strip()

    file_path = doc.get("file_path", "") or doc.get("file_name", "unknown_file")
    doc_payload = {
        "file_path": file_path,
        "content": doc.get("content", "")[:2000]
    }

    model_name = os.environ.get("OLLAMA_MODEL", "llama3")
    sync_client = ollama.Client()
    summary_text = "General file document"
    try:
        chat_completion = sync_client.chat(
            messages=[
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": json.dumps(doc_payload)},
            ],
            model=model_name,
            format="json",
            options={"temperature": 0, "num_predict": 128},
        )
        parsed = json.loads(chat_completion["message"]["content"])
        if isinstance(parsed, dict) and "summary" in parsed:
            summary_text = parsed["summary"]
    except Exception as e:
        print(f"Error summarizing {file_path}: {e}")

    summary = {
        "file_path": file_path,
        "summary": summary_text
    }

    try:
        print(colored(summary["file_path"], "green"))
        print(summary["summary"])
        print("-" * 80 + "\n")
    except Exception as e:
        print("Summary log error:", e)

    return summary


def summarize_image_document_sync(doc: ImageDocument, client):
    file_path = getattr(doc, 'image_path', '') or getattr(doc, 'file_path', 'unknown_image')
    summary_text = "Image file"
    try:
        sync_client = ollama.Client()
        chat_completion = sync_client.chat(
            messages=[
                {
                    "role": "user",
                    "content": "Summarize the contents of this image in one concise sentence.",
                    "images": [file_path],
                },
            ],
            model="moondream",
            options={"num_predict": 64},
        )
        summary_text = chat_completion["message"]["content"]
    except Exception as e:
        print(f"Error summarizing image {file_path}: {e}")

    summary = {
        "file_path": file_path,
        "summary": summary_text,
    }

    try:
        print(colored(summary["file_path"], "green"))
        print(summary["summary"])
        print("-" * 80 + "\n")
    except Exception as e:
        print("Summary log error:", e)

    return summary
