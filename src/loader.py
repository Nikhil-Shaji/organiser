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
    # metadata = process_metadata(doc_dicts)

    summaries = await get_summaries(doc_dicts)

    # Convert path to relative path
    for summary in summaries:
        summary["file_path"] = os.path.relpath(summary["file_path"], path)

    return summaries


@record_function("load documents")
def load_documents(path: str):
    reader = SimpleDirectoryReader(
        input_dir=path,
        recursive=True,
        required_exts=[
            ".pdf",
            # ".docx",
            # ".py",
            ".txt",
            # ".md",
            ".png",
            ".jpg",
            ".jpeg",
            # ".ts",
        ],
    )
    splitter = TokenTextSplitter(chunk_size=6144)
    documents = []
    for docs in reader.iter_data():
        # By default, llama index split files into multiple "documents"
        if len(docs) > 1:
            # So we first join all the document contexts, then truncate by token count
            for d in docs:
                # Some files will not have text and need to be handled
                contents = splitter.split_text("\n".join(d.text))
                if len(contents) > 0:
                    text = contents[0]
                else:
                    text = ""
                documents.append(Document(text=text, metadata=docs[0].metadata))
        else:
            documents.append(docs[0])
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

Write your response a JSON object with the following schema:

```json
{
    "file_path": "path to the file including name",
    "summary": "summary of the content"
}
```
""".strip()

    max_retries = 5
    attempt = 0
    model_name = os.environ.get("OLLAMA_MODEL", "llama3")
    async_client = ollama.AsyncClient()
    while attempt < max_retries:
        try:
            chat_completion = await async_client.chat(
                messages=[
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": json.dumps(doc)},
                ],
                model=model_name,
                format="json",
                options={"temperature": 0},
            )
            break
        except Exception as e:
            print("Error {}".format(e))
            attempt += 1

    summary = json.loads(chat_completion["message"]["content"])

    try:
        # Print the filename in green
        print(colored(summary["file_path"], "green"))
        print(summary["summary"])  # Print the summary of the contents
        # Print a separator line with spacing for readability
        print("-" * 80 + "\n")
    except KeyError as e:
        print(e)
        print(summary)

    return summary


async def summarize_image_document(doc: ImageDocument, client):
    PROMPT = """
You will be provided with an image along with its metadata. Provide a summary of the image contents. The purpose of the summary is to organize files based on their content. To this end provide a concise but informative summary. Make the summary as specific to the file as possible.

Write your response a JSON object with the following schema:

```json
{
    "file_path": "path to the file including name",
    "summary": "summary of the content"
}
```
""".strip()

    client = ollama.AsyncClient()
    chat_completion = await client.chat(
        messages=[
            {
                "role": "user",
                "content": "Summarize the contents of this image.",
                "images": [doc.image_path],
            },
        ],
        model="moondream",
        options={"num_predict": 128},
    )

    summary = {
        "file_path": doc.image_path,
        "summary": chat_completion["message"]["content"],
    }

    # Print the filename in green
    print(colored(summary["file_path"], "green"))
    print(summary["summary"])  # Print the summary of the contents
    # Print a separator line with spacing for readability
    print("-" * 80 + "\n")
    return summary


async def dispatch_summarize_document(doc, client):
    if isinstance(doc, ImageDocument):
        return await summarize_image_document(doc, client)
    elif isinstance(doc, Document):
        return await summarize_document({"content": doc.text, **doc.metadata}, client)
    else:
        raise ValueError("Document type not supported")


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
        {"summary": file_summaries[file["file_path"]], **file} for file in metadata_list
    ]

    return file_list


################################################################################################
# Non-async versions of the functions                                                        #
################################################################################################


def get_file_summary(path: str):
    client = ollama.Client()
    reader = SimpleDirectoryReader(input_files=[path]).iter_data()

    docs = next(reader)
    splitter = TokenTextSplitter(chunk_size=6144)
    text = splitter.split_text("\n".join([d.text for d in docs]))[0]
    doc = Document(text=text, metadata=docs[0].metadata)
    summary = dispatch_summarize_document_sync(doc, client)
    return summary


def dispatch_summarize_document_sync(doc, client):
    if isinstance(doc, ImageDocument):
        return summarize_image_document_sync(doc, client)
    elif isinstance(doc, Document):
        return summarize_document_sync({"content": doc.text, **doc.metadata}, client)
    else:
        raise ValueError("Document type not supported")


def summarize_document_sync(doc, client):
    PROMPT = """
You will be provided with the contents of a file along with its metadata. Provide a summary of the contents. The purpose of the summary is to organize files based on their content. To this end provide a concise but informative summary. Make the summary as specific to the file as possible.

Write your response a JSON object with the following schema:
    
```json 
{
    "file_path": "path to the file including name",
    "summary": "summary of the content"
}
```
""".strip()

    model_name = os.environ.get("OLLAMA_MODEL", "llama3")
    sync_client = ollama.Client()
    chat_completion = sync_client.chat(
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": json.dumps(doc)},
        ],
        model=model_name,
        format="json",
        options={"temperature": 0},
    )
    summary = json.loads(chat_completion["message"]["content"])

    try:
        # Print the filename in green
        print(colored(summary["file_path"], "green"))
        print(summary["summary"])  # Print the summary of the contents
        # Print a separator line with spacing for readability
        print("-" * 80 + "\n")
    except KeyError as e:
        print(e)
        print(summary)

    return summary


def summarize_image_document_sync(doc: ImageDocument, client):
    client = ollama.Client()
    chat_completion = client.chat(
        messages=[
            {
                "role": "user",
                "content": "Summarize the contents of this image.",
                "images": [doc.image_path],
            },
        ],
        model="moondream",
        options={"num_predict": 128},
    )

    summary = {
        "file_path": doc.image_path,
        "summary": chat_completion["message"]["content"],
    }

    # Print the filename in green
    print(colored(summary["file_path"], "green"))
    print(summary["summary"])  # Print the summary of the contents
    # Print a separator line with spacing for readability
    print("-" * 80 + "\n")

    return summary
