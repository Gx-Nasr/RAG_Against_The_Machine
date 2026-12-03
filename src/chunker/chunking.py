from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Tuple
from tqdm import tqdm
from ..models import MinimalSource
from .lang_chain import (
    RecursivePythonSplitter,
    RecursiveTextSplitter,
)


class ChunkBase(ABC):
    """Base class for text and Python chunkers."""

    def __init__(
        self,
        max_chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        """Initialize the maximum chunk size and overlap."""
        self.max_chunk_size: int = max_chunk_size
        self.chunk_overlap: int = chunk_overlap

    @abstractmethod
    def chunker(
        self,
        file_path: str,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Split a file into chunks and return its content and metadata."""
        pass


class TextChunker(ChunkBase):
    """Split Markdown and text files into smaller chunks."""

    def chunker(
        self,
        file_path: str,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Read a text file and return its chunks with source metadata."""
        chunks_memory: List[Dict[str, Any]] = []
        chunk_content: List[str] = []

        with open(file_path, "r") as f:
            content: str = f.read()

        splitter: RecursiveTextSplitter = RecursiveTextSplitter(
            chunk_size=self.max_chunk_size
        )

        chunks: List[Dict[str, Any]] = splitter.text_spliter(content)

        for chunk in chunks:
            chunk_model: MinimalSource = MinimalSource(
                file_path=file_path,
                first_character_index=chunk["start_index"],
                last_character_index=chunk["end_index"],
            )

            chunk_content.append(
                f"file path: {file_path}\n" + chunk["content"]
            )

            chunks_memory.append(
                chunk_model.model_dump() | {"content": chunk["content"]}
            )

        return (chunk_content, chunks_memory)


class PythonChunker(ChunkBase):
    """Split Python source files into smaller code chunks."""

    def chunker(
        self,
        file_path: str,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Read a Python file and return its chunks with source metadata."""
        chunks_memory: List[Dict[str, Any]] = []
        chunk_content: List[str] = []

        with open(file_path, "r") as f:
            content: str = f.read()

        splitter: RecursivePythonSplitter = RecursivePythonSplitter(
            chunk_size=self.max_chunk_size
        )

        chunks: List[Dict[str, Any]] = splitter.code_spliter(content)

        for chunk in chunks:
            chunk_model: MinimalSource = MinimalSource(
                file_path=file_path,
                first_character_index=chunk["start_index"],
                last_character_index=chunk["end_index"],
            )

            chunk_content.append(
                f"file path: {file_path}\n" + chunk["content"]
            )

            chunks_memory.append(
                chunk_model.model_dump() | {"content": chunk["content"]}
            )

        return (chunk_content, chunks_memory)


class Chunker:
    """Manage file selection and run the appropriate chunkers."""

    def __init__(
        self,
        files: List[str],
        max_chunk_size: int,
    ) -> None:
        """Initialize files and prepare chunking settings."""
        self.max_chunk_size: int = max_chunk_size
        self.chunk_overlap: int = max_chunk_size // 10

        self.files: List[str] = files

        self.text_files: List[str] = self._get_text_files()
        self.python_files: List[str] = self._get_python_files()

        self.corpus: List[str] = []
        self.chunks_memory: List[Dict[str, Any]] = []

    def _get_text_files(self) -> List[str]:
        """Select Markdown and text files from the file list."""
        files: List[str] = []

        for f in self.files:
            if Path(f).suffix in [".md", ".txt"]:
                files.append(f)

        return files

    def _get_python_files(self) -> List[str]:
        """Select Python files from the file list."""
        files: List[str] = []

        for f in self.files:
            if Path(f).suffix == ".py":
                files.append(f)

        return files

    def run_chunker(self) -> None:
        """Chunk all selected files and collect their results."""
        text_chunker: TextChunker = TextChunker(
            self.max_chunk_size,
            self.chunk_overlap,
        )

        for text_file in tqdm(
            self.text_files,
            desc="Chunking Text Files",
        ):
            chunks_content, chunks_memory = text_chunker.chunker(
                text_file
            )

            self.corpus += chunks_content
            self.chunks_memory += chunks_memory

        python_chunker: PythonChunker = PythonChunker(
            self.max_chunk_size,
            self.chunk_overlap,
        )

        for python_file in tqdm(
            self.python_files,
            desc="Chunking Python Files",
        ):
            chunks_content, chunks_memory = python_chunker.chunker(
                python_file
            )

            self.corpus += chunks_content
            self.chunks_memory += chunks_memory
