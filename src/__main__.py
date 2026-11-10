import fire
from pathlib import Path
import os
import json
from .hasher import hash_files
from .chunker import Chunker


class RagCLI:
    def index(self, max_chunk_size: int = 2000):
        files = []
        folder = Path("data/vllm-0.10.1/")

        for file_name in folder.rglob("*"):
            if file_name.is_file() and file_name.suffix in [".py", ".md", ".txt"]:
                files.append(str(file_name))

        hash_files_path = Path("data/chunks/hash_files.json")

        new_hash = hash_files(files)

        if hash_files_path.exists():
            with open(hash_files_path, "r") as f:
                old_hash = f.read()

            if not old_hash:
                old_hash = {}
            else:
                old_hash = json.loads(old_hash)

            for file_name, hash_s in old_hash.items():
                if file_name in new_hash:
                    if hash_s == new_hash[file_name]:
                        files.pop(file_name.index(file_name))

            with open(hash_files_path, "w") as f:
                json.dump(new_hash, f, indent=4)
        else:
            with open(hash_files_path, "w") as f:
                json.dump(new_hash, f, indent=4)

        chunker_class = Chunker(files, max_chunk_size)
        chunker_class.run_chunker()




if __name__ == "__main__":
    fire.Fire(RagCLI)