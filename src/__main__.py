import fire
from pathlib import Path
import json
from .hasher import hash_files
from .chunker import Chunker
import bm25s

RAG_FILES_PATH = "data/vllm-0.10.1/"
HASH_FILES_PATH = "data/chunks/hash_files.json"
PROCESSED_FILES_PATH = "data/processed/"
CHUNKS_MEMORY = PROCESSED_FILES_PATH + "metadata.json"

class RagCLI:
    def index(self, max_chunk_size: int = 2000):
        files = []
        folder = Path(RAG_FILES_PATH)

        for file_name in folder.rglob("*"):
            if file_name.is_file() and file_name.suffix in {".py", ".md", ".txt"}:
                files.append(str(file_name))

        hash_files_path = Path(HASH_FILES_PATH)

        new_hash = hash_files(files)
        remove_files = set()
        not_modifed_files = set()
        old_chunks_memory = []
        if hash_files_path.exists():
            with open(hash_files_path, "r") as f:
                old_hash = json.load(f)

            for file_name, hash_s in old_hash.items():
                if file_name in new_hash:
                    if hash_s == new_hash[file_name]:
                        fm = files.pop(files.index(file_name))
                        not_modifed_files.add(fm)
                    else:
                        remove_files.add(file_name)
                else:
                    remove_files.add(file_name)

            if not files and not remove_files:
                print("Already indexed")
                return

            with open(hash_files_path, "w") as f:
                json.dump(new_hash, f, indent=4)

            with open(CHUNKS_MEMORY, "r") as f:
                chunks_memory = json.load(f)

            old_chunks = {}
            for l in chunks_memory:
                if l["file_path"] not in remove_files:
                    old_chunks_memory.append(l)

                if l["file_path"] in not_modifed_files:
                    if old_chunks.get(l["file_path"], 0):
                        old_chunks[l["file_path"]].append((l["first_character_index"], l["last_character_index"]))
                    else:
                        old_chunks[l["file_path"]] = [(l["first_character_index"], l["last_character_index"])]

        else:
            with open(hash_files_path, "w") as f:
                json.dump(new_hash, f, indent=4)

        corpus = []
        chunks_memory = []
        if files:
            chunker_obj = Chunker(files, max_chunk_size)
            chunker_obj.run_chunker()

            corpus = chunker_obj.corpus
            chunks_memory = chunker_obj.chunks_memory

        if not_modifed_files:
            for file_path, indexes in old_chunks.items():
                with open(file_path, "r") as f:
                    file_content = f.read()

                for start, end in indexes:
                    corpus.append(file_content[start:end])

        corpus_tokens = bm25s.tokenize(corpus, show_progress=False)

        retriever = bm25s.BM25()
        retriever.index(corpus_tokens)

        Path(PROCESSED_FILES_PATH).mkdir(parents=True, exist_ok=True)

        retriever.save(PROCESSED_FILES_PATH + "bm25_result/")


        chunks_memory += old_chunks_memory

        with open(CHUNKS_MEMORY, "w") as f:
            json.dump(chunks_memory, f, indent=1)


if __name__ == "__main__":
    fire.Fire(RagCLI)
