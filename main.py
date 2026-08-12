import sys
import asyncio
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import os
import json
import argparse
import pathlib
import shutil
from llama_index.core import SimpleDirectoryReader
import colorama
from pathlib import Path
from termcolor import colored
from asciitree import LeftAligned
from asciitree.drawing import BoxStyle, BOX_LIGHT
from src.loader import get_dir_summaries
from src.tree_generator import create_file_tree
from dotenv import load_dotenv
import click
load_dotenv()
colorama.init()


@click.command()
@click.argument("src_path", type=click.Path(exists=True))
@click.argument("dst_path", type=click.Path(), required=False)
@click.option("--auto-yes", is_flag=True, help="Automatically say yes to all prompts")
def main(src_path, dst_path=None, auto_yes=False):
    if not dst_path:
        dst_path = src_path

    summaries = asyncio.run(get_dir_summaries(src_path))

    # Get file tree
    files = create_file_tree(summaries)

    BASE_DIR = pathlib.Path(dst_path)
    BASE_DIR.mkdir(exist_ok=True)

    # Recursively create dictionary from file paths for display
    tree = {}
    for file in files:
        parts = Path(file.get("dst_path", "")).parts
        current = tree
        for part in parts:
            current = current.setdefault(part, {})

    tree = {dst_path: tree}

    print("\nPROPOSED DIRECTORY STRUCTURE:")
    try:
        tr = LeftAligned(draw=BoxStyle(gfx=BOX_LIGHT, horiz_len=1))
        print(tr(tree))
    except Exception:
        for file in files:
            print(f"  {file.get('src_path', '')} -> {file.get('dst_path', '')}")

    if not auto_yes and not click.confirm(
        "\nProceed with moving files to the organized structure?", default=True
    ):
        click.echo("Operation cancelled.")
        return

    print("\nOrganizing files in-place...")
    moved_count = 0
    for file in files:
        src_file = os.path.join(src_path, file["src_path"])
        dst_file = os.path.join(dst_path, file["dst_path"])

        if src_file == dst_file:
            continue

        if os.path.exists(src_file) and os.path.isfile(src_file):
            os.makedirs(os.path.dirname(dst_file), exist_ok=True)
            shutil.move(src_file, dst_file)
            moved_count += 1
            print(colored(f"[OK] Moved: {file['src_path']} -> {file['dst_path']}", "green"))

    print(colored(f"\nSuccessfully organized {moved_count} files in-place inside '{dst_path}'!", "cyan"))


if __name__ == "__main__":
    main()
