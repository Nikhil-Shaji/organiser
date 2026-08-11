# LlamaFS (Local Ollama Edition)

<img src="electron-react-app/assets/llama_fs.png" width="30%" />

## What it does

LlamaFS is a self-organizing file manager. It automatically renames and organizes your files based on their content and well-known conventions (e.g., time). It supports many kinds of files, including images (through Moondream) and documents (through Llama 3).

LlamaFS runs in two "modes" - as a batch job (batch mode), and an interactive daemon (watch mode).

- In **batch mode**, you can send a directory to LlamaFS, and it will return a suggested file structure and organize your files.
- In **watch mode**, LlamaFS starts a daemon that watches your directory. It intercepts filesystem operations and proactively learns how you rename files.

100% Private & Local! Every request is routed through **Ollama** locally, ensuring no personal files leave your machine.

## How it's built

Built on a Python backend with FastAPI and LlamaIndex, leveraging Ollama running Llama 3 locally for file content summarization and tree structuring, and Moondream for image analysis. The frontend is crafted with Electron & React, providing an interactive UI to preview and confirm file structure changes.

## Installation

### Prerequisites

- Python 3.10 or higher
- [Ollama](https://ollama.com/) running locally with models pulled:
  ```bash
  ollama pull llama3
  ollama pull moondream
  ```

### Setup

1. Install Python requirements:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure `.env`:
   Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```

## Usage

Start the backend server using FastAPI:
```bash
fastapi dev server.py
```

The API runs on `http://127.0.0.1:8000`. You can query batch organization:
```bash
curl -X POST http://127.0.0.1:8000/batch \
  -H "Content-Type: application/json" \
  -d '{"path": "/path/to/your/folder"}'
```

To run the desktop application:
```bash
cd electron-react-app
npm install
npm start
```
