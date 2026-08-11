import json
import os
import ollama

FILE_PROMPT = """
You will be provided with a list of source files and a summary of their contents.
Your task is to organize EVERY file into an appropriate subdirectory structure based on its content, category, topic, or file type (for example: "images/photos/", "documents/work/", "documents/scripts/", "announcements/").

CRITICAL REQUIREMENT:
- EVERY file must be assigned a new destination path (`dst_path`) containing at least one subfolder (e.g. "category/filename.ext").
- Do NOT leave any file in the root directory (do not set `dst_path` equal to `src_path`).

Your response must be a JSON object with the following schema:
```json
{
    "files": [
        {
            "src_path": "original file path",
            "dst_path": "category/subfolder/filename.ext"
        }
    ]
}
```
""".strip()


def create_file_tree(summaries: list, session=None):
    if not summaries:
        return []

    model_name = os.environ.get("OLLAMA_MODEL", "llama3")
    
    compact_summaries = [
        {
            "src_path": s.get("file_path", ""),
            "summary": (s.get("summary") or "")[:150]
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
            options={"temperature": 0.2, "num_predict": 1024},
        )
        res_json = json.loads(chat_completion["message"]["content"])
        if isinstance(res_json, dict) and "files" in res_json and isinstance(res_json["files"], list):
            # Ensure every item has a subfolder in dst_path
            valid_files = []
            for item in res_json["files"]:
                sp = item.get("src_path", "")
                dp = item.get("dst_path", "")
                if sp and dp:
                    if dp == sp or "/" not in dp.replace("\\", "/"):
                        ext = os.path.splitext(sp)[1].lower()
                        folder = "images" if ext in [".jpg", ".jpeg", ".png", ".gif"] else "documents"
                        dp = f"{folder}/{sp}"
                    valid_files.append({"src_path": sp, "dst_path": dp})
            if valid_files:
                return valid_files
    except Exception as e:
        print("Tree generator fallback due to exception:", e)

    # Intelligent fallback categorizing by file extension into subfolders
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
