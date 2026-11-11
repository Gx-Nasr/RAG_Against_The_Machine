from langchain_text_splitters import RecursiveCharacterTextSplitter, PythonCodeTextSplitter
from pathlib import Path
from ..models import MinimalSource
from abc import ABC, abstractmethod
from tqdm import tqdm


class ChunkBase(ABC):
    def __init__(self, max_chunk_size, chunk_overlap):
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunker(self, file_path):
        pass


class TextChunker(ChunkBase):
    def chunker(self, file_path):
        chunks_memory = []
        chunks = []
        chunk_content = []
        with open(file_path, "r") as f:
            content = f.read()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.max_chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True
            )

        documents = splitter.create_documents([content])
        for document in documents:
            start_index = document.metadata["start_index"]
            end_index = start_index + len(document.page_content)
            chunk_content.append(f"file path: {file_path}\n" + document.page_content)

            chunks.append(
                MinimalSource(
                    file_path=file_path,
                    first_character_index=start_index,
                    last_character_index=end_index
                    )
                )
            chunks_memory.append(
                {
                    "file_path": file_path,
                    "first_character_index": start_index,
                    "last_character_index": end_index
                }
            )

        return (chunks, chunk_content, chunks_memory)


class PythonChunker(ChunkBase):
    def chunker(self, file_path):
        chunks_memory = []
        chunks = []
        chunk_content = []
        with open(file_path, "r") as f:
            content = f.read()

        splitter = PythonCodeTextSplitter(
            chunk_size=self.max_chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True
            )

        documents = splitter.create_documents([content])
        for document in documents:
            start_index = document.metadata["start_index"]
            end_index = start_index + len(document.page_content)
            chunk_content.append(f"file path: {file_path}\n" + document.page_content)
        
            chunks.append(
                MinimalSource(
                    file_path=file_path,
                    first_character_index=start_index,
                    last_character_index=end_index
                    )
                )
            chunks_memory.append(
                {
                    "file_path": file_path,
                    "first_character_index": start_index,
                    "last_character_index": end_index
                }
            )

        return (chunks, chunk_content, chunks_memory)


class Chunker():
    def __init__(self, files, max_chunk_size):

        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = max_chunk_size // 10

        self.files = files

        self.text_files = self._get_text_files()
        self.python_files = self._get_python_files()

        self.text_chunks = {}
        self.python_chunks = {}

        self.corpus = []
        self.chunks_memory = []

    def _get_text_files(self):
        files = []
        for f in self.files:
            if Path(f).suffix in [".md", ".txt"]:
                files.append(f)
        return files

    def _get_python_files(self):
        files = []
        for f in self.files:
            if Path(f).suffix == ".py":
                files.append(f)
        return files

    def run_chunker(self):
        text_chunker = TextChunker(
            self.max_chunk_size,
            self.chunk_overlap
            )

        for text_file in tqdm(self.text_files, desc="Chunking Text Files"):
            chunks, chunks_content, chunks_memory = text_chunker.chunker(text_file)
            self.text_chunks[text_file] = chunks
            self.corpus += chunks_content
            self.chunks_memory += chunks_memory

        python_chunker = PythonChunker(
            self.max_chunk_size,
            self.chunk_overlap
            )

        for python_file in tqdm(self.python_files, desc="Chunking Python Files"):
            chunks, chunks_content, chunks_memory = python_chunker.chunker(python_file)
    
            self.python_chunks[python_file] = chunks
            self.corpus += chunks_content
            self.chunks_memory += chunks_memory
