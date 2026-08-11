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
Organize files into subdirectories (for example: "documents/", "images/", "finance/", "technical/").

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
    client = ollama.Client()
    
    file_tree = []
    try:
        chat_completion = client.chat(
            messages=[
                {"role": "system", "content": FILE_PROMPT},
                {"role": "user", "content": json.dumps(summaries)},
            ],
            model=model_name,
            format="json",
            options={"temperature": 0},
        )
        res_text = chat_completion["message"]["content"]
        parsed = json.loads(res_text)
        
        if isinstance(parsed, dict):
            if "files" in parsed and isinstance(parsed["files"], list):
                file_tree = parsed["files"]
            else:
                for k, v in parsed.items():
                    if isinstance(v, list):
                        file_tree = v
                        break
        elif isinstance(parsed, list):
            file_tree = parsed
    except Exception as e:
        print("Tree generator parsing exception:", e)

    if not file_tree or not isinstance(file_tree, list):
        fallback_files = []
        for s in summaries:
            sp = s.get("file_path", "")
            ext = os.path.splitext(sp)[1].lower()
            if ext in ['.jpg', '.jpeg', '.png', '.gif']:
                dp = f"images/{sp}"
            elif ext in ['.pdf', '.txt', '.docx', '.doc']:
                dp = f"documents/{sp}"
            else:
                dp = f"other/{sp}"
            fallback_files.append({"src_path": sp, "dst_path": dp})
        return fallback_files

    # Ensure every file has src_path and dst_path
    normalized_tree = []
    for item in file_tree:
        if isinstance(item, dict):
            sp = item.get("src_path", "")
            dp = item.get("dst_path", "") or sp
            if sp:
                normalized_tree.append({"src_path": sp, "dst_path": dp})
                
    if not normalized_tree:
        return [{"src_path": s.get("file_path", ""), "dst_path": s.get("file_path", "")} for s in summaries]

    return normalized_tree
