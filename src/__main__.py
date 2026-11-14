import fire
import bm25s
import json
import os

from pathlib import Path
from typing import Any

from .hasher import hash_files
from .chunker import Chunker
from .llm_model import LlmModel

from .custem_errors import (
    InvalidChunkSizeError,
    VLLMRepositoryNotFoundError,
    EmptyCorpusError,
    MemoryFileNotFoundError,
    ProcessedDataNotFoundError,
    InvalidTopKError,
    DatasetNotFoundError,
    InvalidDatasetFormatError,
    SearchResultsNotFoundError,
    ModelGenerationError,
    SourceFileNotFoundError,
)

from .models import (
    StudentSearchResults,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResultsAndAnswer,
    MinimalAnswer,
)


RAG_FILES_PATH = "data/raw/vllm-0.10.1/"
HASH_DIR_PATH = "data/hash/"
HASH_FILES_PATH = "data/hash/hash_files.json"
PROCESSED_FILES_PATH = "data/processed/"
CHUNKS_MEMORY = PROCESSED_FILES_PATH + "metadata.json"


class RagCLI:

    def index(self, max_chunk_size: int = 2000) -> str | None:
        files: list[str] = []
        folder: Path = Path(RAG_FILES_PATH)

        if max_chunk_size > 2000 or max_chunk_size < 100:
            raise InvalidChunkSizeError(
                "Chunk size must be between 100 and 2000 characters."
            )

        if not folder.exists():
            raise VLLMRepositoryNotFoundError(
                f"vLLM repository not found at: {RAG_FILES_PATH}"
            )

        for file_name in folder.rglob("*"):
            if file_name.is_file() and file_name.suffix in {
                ".py", ".md", ".txt"
            }:
                files.append(str(file_name))

        hash_files_path: Path = Path(HASH_FILES_PATH)

        if not files:
            if hash_files_path.exists():
                os.rmdir(HASH_DIR_PATH)

            if Path(PROCESSED_FILES_PATH).exists():
                os.rmdir(PROCESSED_FILES_PATH)

            raise EmptyCorpusError(
                "No valid files found in the vLLM repository."
            )

        new_hash: dict[str, str] = hash_files(files)
        remove_files: set[str] = set()
        not_modifed_files: set[str] = set()
        old_chunks_memory: list[dict[str, Any]] = []

        if hash_files_path.exists():
            with open(hash_files_path, "r") as f:
                old_hash: dict[str, str] = json.load(f)

            for file_name, hash_s in old_hash.items():
                if file_name in new_hash:
                    if hash_s == new_hash[file_name]:
                        fm: str = files.pop(files.index(file_name))
                        not_modifed_files.add(fm)
                    else:
                        remove_files.add(file_name)
                else:
                    remove_files.add(file_name)

            if not files and not remove_files:
                return "Already indexed"

            if not Path(CHUNKS_MEMORY).exists():
                raise MemoryFileNotFoundError(
                    "Chunk metadata file not found. "
                    "Please run indexing again."
                )

            with open(hash_files_path, "w") as f:
                json.dump(new_hash, f, indent=4)

            with open(CHUNKS_MEMORY, "r") as f:
                chunks_memory: list[dict[str, Any]] = json.load(f)

            old_chunks: dict[str, list[tuple[int, int]]] = {}

            for chunk in chunks_memory:
                if chunk["file_path"] not in remove_files:
                    old_chunks_memory.append(chunk)

                if chunk["file_path"] in not_modifed_files:
                    if old_chunks.get(chunk["file_path"], 0):
                        old_chunks[chunk["file_path"]].append(
                            (
                                chunk["first_character_index"],
                                chunk["last_character_index"],
                            )
                        )
                    else:
                        old_chunks[chunk["file_path"]] = [
                            (
                                chunk["first_character_index"],
                                chunk["last_character_index"],
                            )
                        ]

        else:
            hash_dir: Path = Path(HASH_DIR_PATH)
            hash_dir.mkdir(parents=True, exist_ok=True)

            with open(hash_files_path, "w") as f:
                json.dump(new_hash, f, indent=4)

        corpus: list[str] = []
        chunks_memory: list[dict[str, Any]] = []

        if files:
            chunker_obj: Chunker = Chunker(files, max_chunk_size)
            chunker_obj.run_chunker()

            corpus = chunker_obj.corpus
            chunks_memory = chunker_obj.chunks_memory

        if not_modifed_files:
            for file_path, indexes in old_chunks.items():
                with open(file_path, "r") as f:
                    file_content: str = f.read()

                for start, end in indexes:
                    corpus.append(
                        f"file path: {file_path}\n" + file_content[start:end]
                    )

        corpus_tokens: Any = bm25s.tokenize(corpus)

        retriever: Any = bm25s.BM25()
        retriever.index(corpus_tokens)

        Path(PROCESSED_FILES_PATH).mkdir(
            parents=True,
            exist_ok=True,
        )

        retriever.save(PROCESSED_FILES_PATH + "bm25_result/")

        chunks_memory += old_chunks_memory

        with open(CHUNKS_MEMORY, "w") as f:
            json.dump(chunks_memory, f, indent=1)

    def _bm25_search(
        self,
        query: str,
        k: int,
        pro_files: Path,
    ) -> Any:
        tokenized_query: Any = bm25s.tokenize([query])

        retriever: Any = bm25s.BM25().load(save_dir=str(pro_files))
        best_score, _ = retriever.retrieve(tokenized_query, k=k)

        return best_score[0]

    def search(self, query: str, k: int = 5) -> str:
        if k < 1:
            raise InvalidTopKError(
                "k must be greater than 0."
            )

        pro_files: Path = Path(
            PROCESSED_FILES_PATH
        ) / "bm25_result"

        chunks_memory_path: Path = Path(CHUNKS_MEMORY)

        if not pro_files.exists() or not chunks_memory_path.exists():
            raise ProcessedDataNotFoundError(
                "Processed data or BM25 index not found. "
                "Run the index command first."
            )

        with open(CHUNKS_MEMORY, "r") as f:
            chunks: list[dict[str, Any]] = json.load(f)

        if k > len(chunks):
            raise InvalidTopKError(
                "k cannot exceed the number of available chunks."
            )

        best_score: Any = self._bm25_search(query, k, pro_files)
        best_chunks: list[dict[str, Any]] = [
            chunks[n] for n in best_score
        ]

        print()

        for chunk in best_chunks:
            print(
                f"file_path: {chunk['file_path']} "
                f"[{chunk['first_character_index']}:"
                f"{chunk['last_character_index']}]"
            )
            print("-" * 48)

        print()

        return "Search completed successfully."

    def _bm25_dataset_search(
        self,
        query: str,
        k: int,
        chunks: list[dict[str, Any]],
        retriever: Any,
    ) -> list[MinimalSource]:
        tokenized_query: Any = bm25s.tokenize([query])
        best_score, _ = retriever.retrieve(tokenized_query, k=k)

        best_chunks: list[dict[str, Any]] = [
            chunks[n] for n in best_score[0]
        ]

        result: list[MinimalSource] = []

        for chunk in best_chunks:
            result.append(
                MinimalSource(
                    file_path=chunk["file_path"],
                    first_character_index=chunk["first_character_index"],
                    last_character_index=chunk["last_character_index"],
                )
            )

        return result

    @staticmethod
    def _datasets_format_checker(
        datasets: dict[str, Any],
    ) -> None:
        qs: list[dict[str, Any]] = datasets["rag_questions"]
        qs[0]["question_id"]
        qs[0]["question"]

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str,
    ) -> str:
        pro_files: Path = Path(
            PROCESSED_FILES_PATH
        ) / "bm25_result"

        chunks_memory_path: Path = Path(CHUNKS_MEMORY)

        if not pro_files.exists() or not chunks_memory_path.exists():
            raise ProcessedDataNotFoundError(
                "Processed data or BM25 index not found. "
                "Run the index command first."
            )

        if not Path(dataset_path).exists():
            raise DatasetNotFoundError(
                f"Dataset file not found: {dataset_path}"
            )

        with open(CHUNKS_MEMORY, "r") as f:
            chunks: list[dict[str, Any]] = json.load(f)

        if k < 1 or k > len(chunks):
            raise InvalidTopKError(
                "k must be greater than 0 and cannot exceed "
                "the number of available chunks."
            )

        with open(dataset_path, "r") as f:
            dataset_questions: dict[str, Any] = json.load(f)

        try:
            rag_questions: list[dict[str, Any]] = (
                dataset_questions["rag_questions"]
            )
        except KeyError as exc:
            raise InvalidDatasetFormatError(
                "Invalid dataset format. "
                "Expected a 'rag_questions' field."
            )

        if not len(rag_questions):
            return "Dataset does not contain any questions."

        retriever: Any = bm25s.BM25().load(
            save_dir=str(pro_files)
        )

        search_result: StudentSearchResults = StudentSearchResults(
            search_results=[],
            k=k,
        )

        for q in rag_questions:
            search_result.search_results.append(
                MinimalSearchResults(
                    question_id=q["question_id"],
                    question=q["question"],
                    retrieved_sources=self._bm25_dataset_search(
                        query=q["question"],
                        k=k,
                        chunks=chunks,
                        retriever=retriever,
                    ),
                )
            )

        save_path: Path = Path(save_directory) / "search_results"
        save_path.mkdir(parents=True, exist_ok=True)

        with open(save_path / "search_dataset.json", "w") as f:
            json.dump(search_result.model_dump(), f, indent=2)

        return "All search results have been saved successfully."

    def answer(self, query: str, k: int = 5) -> str:
        if k < 1:
            raise InvalidTopKError(
                "k must be greater than 0."
            )

        pro_files: Path = Path(
            PROCESSED_FILES_PATH
        ) / "bm25_result"

        chunks_memory_path: Path = Path(CHUNKS_MEMORY)

        if not pro_files.exists() or not chunks_memory_path.exists():
            raise ProcessedDataNotFoundError(
                "Processed data or BM25 index not found. "
                "Run the index command first."
            )

        with open(CHUNKS_MEMORY, "r") as f:
            chunks: list[dict[str, Any]] = json.load(f)

        if k > len(chunks):
            raise InvalidTopKError(
                "k cannot exceed the number of available chunks."
            )

        best_score: Any = self._bm25_search(query, k, pro_files)

        best_chunks: list[dict[str, Any]] = [
            chunks[n] for n in best_score
        ]

        chunks_content: list[str] = []

        print()

        for chunk in best_chunks:
            print(
                f"file_path: {chunk['file_path']} "
                f"[{chunk['first_character_index']}:"
                f"{chunk['last_character_index']}]"
            )

            chunks_content.append(chunk["content"])
            print("-" * 48)

        print()

        model: LlmModel = LlmModel()
        answer: str = model.answer_generater(
            query=query,
            chunks=chunks_content,
        )

        return f"Answer: {answer}"

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
    ) -> str:
        if not Path(student_search_results_path).exists():
            raise SearchResultsNotFoundError(
                f"Search results file not found: "
                f"{student_search_results_path}"
            )

        with open(student_search_results_path, "r") as f:
            search_result: dict[str, Any] = json.load(f)

        student_answer_dataset: StudentSearchResultsAndAnswer = (
            StudentSearchResultsAndAnswer(
                search_results=[],
                k=search_result["k"],
            )
        )

        try:
            model: LlmModel = LlmModel()
        except Exception:
            raise ModelGenerationError(
                "Failed to load the language model."
            )

        for q in search_result["search_results"]:
            question_id: str = q["question_id"]
            question: str = q["question"]
            retrieved_sources: list[dict[str, Any]] = (
                q["retrieved_sources"]
            )

            chunks: list[MinimalSource] = []
            chunks_content: list[str] = []

            print(f"\nQuestion: {question}\n")

            for chunk in retrieved_sources:
                chunks.append(MinimalSource.model_validate(chunk))

                if not Path(chunk["file_path"]).exists():
                    raise SourceFileNotFoundError(
                        f"Source file not found: {chunk['file_path']}"
                    )

                with open(chunk["file_path"], "r") as f:
                    content: str = f.read()

                i: int = chunk["first_character_index"]
                j: int = chunk["last_character_index"]

                print("-" * 50)
                print(f"File Path: {chunk['file_path']} [{i}:{j}]")

                chunks_content.append(
                    f"file path: {chunk['file_path']}" + content[i:j]
                )

            try:
                query_answer: str = model.answer_generater(
                    question,
                    chunks_content,
                )
            except Exception:
                raise ModelGenerationError(
                    "Failed to generate an answer using the language model."
                )

            print(f"\nAnswer: {query_answer}\n")
            print("*" * 50)

            answer: MinimalAnswer = MinimalAnswer(
                question_id=question_id,
                question=question,
                retrieved_sources=chunks,
                answer=query_answer,
            )

            student_answer_dataset.search_results.append(answer)

        dir_save: Path = (
            Path(save_directory) / "search_results_and_answer"
        )
        dir_save.mkdir(parents=True, exist_ok=True)

        output_path: Path = dir_save / "answer_dataset.json"

        with open(output_path, "w") as f:
            json.dump(student_answer_dataset.model_dump(), f, indent=2)

        return "Answer dataset has been saved successfully."


if __name__ == "__main__":
    fire.Fire(RagCLI)
