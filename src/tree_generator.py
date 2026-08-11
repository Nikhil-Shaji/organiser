import json
import os
import ollama

FILE_PROMPT = """
You will be provided with list of source files and a summary of their contents. For each file, propose a new path and filename, using a directory structure that optimally organizes the files using known conventions and best practices.
Follow good naming conventions. Here are a few guidelines
- Think about your files : What related files are you working with?
- Identify metadata (for example, date, sample, experiment) : What information is needed to easily locate a specific file?
- Abbreviate or encode metadata
- Use versioning : Are you maintaining different versions of the same file?
- Think about how you will search for your files : What comes first?
- Deliberately separate metadata elements : Avoid spaces or special characters in your file names
If the file is already named well or matches a known convention, set the destination path to the same as the source path.

Your response must be a JSON object with the following schema:
```json
{
    "files": [
        {
            "src_path": "original file path",
            "dst_path": "new file path under proposed directory structure with proposed file name"
        }
    ]
}
```
""".strip()


def create_file_tree(summaries: list, session=None):
    if not summaries:
        return []

    model_name = os.environ.get("OLLAMA_MODEL", "llama3")
    
    # Compact payload so Ollama generates tree response instantly
    compact_summaries = [
        {
            "src_path": s.get("file_path", ""),
            "summary": (s.get("summary") or "")[:120]
        }
        for s in summaries
    ]

    try:
        client = ollama.Client()
        chat_completion = client.chat(
            messages=[
                {"role": "system", "content": FILE_PROMPT},
                {"role": "user", "content": json.dumps(compact_summaries)},
            ],
            model=model_name,
            format="json",
            options={"temperature": 0, "num_predict": 1024},
        )
        res_json = json.loads(chat_completion["message"]["content"])
        if isinstance(res_json, dict) and "files" in res_json and isinstance(res_json["files"], list):
            return res_json["files"]
    except Exception as e:
        print("Tree generator fallback due to exception:", e)

    # Fast fallback if LLM times out or returns unexpected format
    return [{"src_path": s.get("file_path", ""), "dst_path": s.get("file_path", "")} for s in summaries]
