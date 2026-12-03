import json
import shutil
import fire
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from .bm25 import BM25
from .chunker import Chunker
from .custem_errors import (
    RagError,
    CorruptedIndexError,
    DatasetNotFoundError,
    EmptyCorpusError,
    EmptyDatasetError,
    EmptyQueryError,
    InvalidChunkSizeError,
    InvalidDatasetFormatError,
    InvalidMethodError,
    InvalidTopKError,
    MemoryFileNotFoundError,
    ModelGenerationError,
    ProcessedDataNotFoundError,
    QuestionMismatchError,
    SearchResultsNotFoundError,
    SourceFileNotFoundError,
    VLLMRepositoryNotFoundError
)

from .hash_files import hash_files, hash_query
from .hybrid import Hybrid
from .llm_model import LlmModel
from .models import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
    AnsweredQuestion,
    RagDataset
)

RAG_FILES_PATH = "data/raw/vllm-0.10.1/"
HASH_DIR_PATH = "data/hash/"
HASH_FILES_PATH = "data/hash/hash_files.json"
PROCESSED_FILES_PATH = "data/processed/"
CHUNKS_MEMORY = PROCESSED_FILES_PATH + "metadata.json"
ANSWER_CACHE_PATH = "data/cache"


class RagCLI:
    """Command-line interface for indexing, searching, answering, and
    evaluation."""
    def __init__(self) -> None:
        """Initialize the API result containers."""
        self.search_result_api: List[Dict[str, Any]] = []
        self.answer_result_api: Dict[str, Any] = {}

    @staticmethod
    def _bm25_index_and_save(corpus: List[str]) -> None:
        """Build and save a BM25 index for the supplied corpus."""
        bm25 = BM25(corpus=corpus)
        output_path = Path(PROCESSED_FILES_PATH) / "bm25_result"
        bm25.index(output_path)

    @staticmethod
    def _semantic_index_and_save(corpus: List[str]) -> None:
        """Build and save semantic vectors for the supplied corpus."""
        try:
            model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu",
            )
            embeddings = model.encode(corpus)
        except Exception:
            raise ModelGenerationError(
                "Failed to load the language model."
                "Somthing wrong with all-MiniLM-L6-v2."
            )

        vectors: Dict[int, List[float]] = {}
        for i, vector in enumerate(embeddings):
            vectors[i] = vector.tolist()

        output_path = Path(PROCESSED_FILES_PATH) / "semantic_result"
        output_path.mkdir(parents=True, exist_ok=True)
        with open(output_path / "vectors.json", "w") as f:
            json.dump(vectors, f, indent=1)

    def index(self, max_chunk_size: int = 2000) -> Optional[str]:
        """Create or update the retrieval indexes and chunk metadata."""
        files: List[str] = []
        folder: Path = Path(RAG_FILES_PATH)

        if max_chunk_size < 100:
            raise InvalidChunkSizeError(
                "Invalid chunk size: must be biger than 100."
            )

        if not folder.exists():
            raise VLLMRepositoryNotFoundError(
                f"vLLM repository not found at '{RAG_FILES_PATH}'. "
                "Please ensure the raw corpus is placed there."
            )

        for file_name in folder.rglob("*"):
            if file_name.is_file() and file_name.suffix in {
                ".py",
                ".md",
                ".txt",
            }:
                files.append(str(file_name))

        hash_files_path: Path = Path(HASH_FILES_PATH)

        if not files:
            if Path(HASH_DIR_PATH).exists():
                shutil.rmtree(HASH_DIR_PATH, ignore_errors=True)

            if Path(PROCESSED_FILES_PATH).exists():
                shutil.rmtree(PROCESSED_FILES_PATH, ignore_errors=True)

            raise EmptyCorpusError(
                f"No supported files (.py, .md, .txt) found in "
                f"'{RAG_FILES_PATH}'."
            )

        new_hash: Dict[str, str] = hash_files(files, max_chunk_size)
        remove_files: Set[str] = set()
        not_modifed_files: Set[str] = set()
        old_chunks_memory: List[Dict[str, Any]] = []
        old_chunks: Dict[str, List[Tuple[int, int]]] = {}

        if hash_files_path.exists():
            try:
                with open(hash_files_path, "r") as f:
                    old_hash: Dict[str, str] = json.load(f)
            except json.JSONDecodeError:
                raise CorruptedIndexError(
                    "Hash index file is corrupted. Clean data/hash and "
                    "re-run indexing."
                )

            for file_path, hash_s in old_hash.items():
                if file_path in new_hash:
                    if hash_s == new_hash[file_path]:
                        fm: str = files.pop(files.index(file_path))
                        not_modifed_files.add(fm)
                    else:
                        remove_files.add(file_path)
                else:
                    remove_files.add(file_path)

            if not files and not remove_files:
                return "Already indexed"
            else:
                if Path(ANSWER_CACHE_PATH).exists():
                    shutil.rmtree(ANSWER_CACHE_PATH, ignore_errors=True)

            if not Path(CHUNKS_MEMORY).exists():
                raise MemoryFileNotFoundError(
                    "Chunk metadata file is missing. Clean processed data "
                    "and re-run indexing."
                )

            with open(hash_files_path, "w") as f:
                json.dump(new_hash, f, indent=4)

            try:
                with open(CHUNKS_MEMORY, "r") as f:
                    existing_chunks: List[Dict[str, Any]] = json.load(f)
            except json.JSONDecodeError:
                raise CorruptedIndexError(
                    "Chunk metadata file is corrupted. Clean data/processed "
                    "and re-run indexing."
                )

            for chunk in existing_chunks:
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

            Path(PROCESSED_FILES_PATH).mkdir(parents=True, exist_ok=True)
            with open(hash_files_path, "w") as f:
                json.dump(new_hash, f, indent=4)

        corpus: List[str] = []
        chunks_memory: List[Dict[str, Any]] = []

        if files:
            chunker_obj: Chunker = Chunker(files, max_chunk_size)
            chunker_obj.run_chunker()

            corpus = chunker_obj.corpus
            chunks_memory = chunker_obj.chunks_memory

        if not_modifed_files:
            for file_path, indexes in old_chunks.items():
                if not Path(file_path).exists():
                    raise SourceFileNotFoundError(
                        f"Indexed source file not found: '{file_path}'."
                    )
                with open(file_path, "r") as f:
                    file_content: str = f.read()

                for start, end in indexes:
                    corpus.append(
                        f"file path: {file_path}\n" + file_content[start:end]
                    )

        self._bm25_index_and_save(corpus=corpus)
        self._semantic_index_and_save(corpus=corpus)

        chunks_memory += old_chunks_memory

        with open(CHUNKS_MEMORY, "w") as f:
            json.dump(chunks_memory, f, indent=1)

        return None

    @staticmethod
    def _bm25_search(
        query: str,
        k: int,
        pro_files_path: Path,
    ) -> List[int]:
        """Retrieve the best chunk indexes using BM25."""
        bm25 = BM25()
        bm25.load(pro_files_path)
        best_scores = bm25.best_scores(query, k)

        return best_scores

    @staticmethod
    def _semantic_search(
        query: str,
        k: int,
        vectors: Dict[str, List[float]],
        model: Any,
    ) -> List[int]:
        """Retrieve the best chunk indexes using semantic similarity."""
        encoded_query = model.encode(query)
        np_vectors = np.array(list(vectors.values()), dtype="float32")

        scores: List[float] = model.similarity(
            encoded_query, np_vectors
        ).tolist()[0]
        scores_with_index = [(i, score) for i, score in enumerate(scores)]

        sorted_scores = sorted(
            scores_with_index, key=lambda x: x[1], reverse=True
        )[:k]

        best_scores = [score[0] for score in sorted_scores]

        return best_scores

    def search(self, query: str, k: int, method: str = "bm25") -> str:
        """Search the indexed corpus and store results for API access."""
        if not query or not query.strip():
            raise EmptyQueryError(
                "Query cannot be empty or contain only whitespace."
            )

        if method.lower() not in {"bm25", "semantic", "hybrid"}:
            raise InvalidMethodError(
                f"Unsupported retrieval method '{method}'. "
                "Choose from: 'bm25', 'semantic', or 'hybrid'."
            )

        bm25_pro_files: Path = Path(PROCESSED_FILES_PATH) / "bm25_result"
        semantic_pro_files: Path = (
            Path(PROCESSED_FILES_PATH) / "semantic_result"
        )

        chunks_memory_path: Path = Path(CHUNKS_MEMORY)
        if not chunks_memory_path.exists():
            raise ProcessedDataNotFoundError(
                "Chunk metadata not found. Please run the 'index' command "
                "first."
            )

        try:
            with open(CHUNKS_MEMORY, "r") as f:
                chunks: List[Dict[str, Any]] = json.load(f)
        except json.JSONDecodeError:
            raise CorruptedIndexError(
                "Chunk metadata file is corrupted. Re-run indexing."
            )

        if k < 1 or k > len(chunks):
            raise InvalidTopKError(
                f"Invalid k={k}: must be between 1 and {len(chunks)} "
                "(total indexed chunks)."
            )

        best_score: List[int] = []

        if method.lower() == "bm25":
            if not bm25_pro_files.exists():
                raise ProcessedDataNotFoundError(
                    "BM25 index not found. Please run the 'index' command "
                    "first."
                )
            best_score = self._bm25_search(query, k, bm25_pro_files)

        elif method.lower() == "semantic":
            vectors_file = semantic_pro_files / "vectors.json"
            if not vectors_file.exists():
                raise ProcessedDataNotFoundError(
                    "Semantic index not found. Please run the 'index' "
                    "command first."
                )
            try:
                with open(vectors_file, "r") as f:
                    vectors: Dict[str, List[float]] = json.load(f)
            except json.JSONDecodeError:
                raise CorruptedIndexError(
                    "Semantic vectors file is corrupted. Re-run indexing."
                )

            model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu",
            )

            best_score = self._semantic_search(query, k, vectors, model)

        elif method.lower() == "hybrid":
            vectors_file = semantic_pro_files / "vectors.json"
            if not bm25_pro_files.exists() or not vectors_file.exists():
                raise ProcessedDataNotFoundError(
                    "BM25 or Semantic index not found. Please run the "
                    "'index' command first."
                )
            bm25 = BM25()
            bm25.load(bm25_pro_files)

            try:
                with open(vectors_file, "r") as f:
                    vectors = json.load(f)
            except json.JSONDecodeError:
                raise CorruptedIndexError(
                    "Semantic vectors file is corrupted. Re-run indexing."
                )

            model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu",
            )
            hybrid = Hybrid(bm25, model, vectors, chunks)
            best_score = hybrid.hybrid_best_scores(query, k)

        best_chunks: List[Dict[str, Any]] = [chunks[n] for n in best_score]

        print()
        for chunk in best_chunks:
            i = chunk['first_character_index']
            j = chunk['last_character_index']
            print(f"\t-> {chunk['file_path']} [{i}:{j}]")
            del chunk["content"]

        self.search_result_api = best_chunks

        return "\nSearch completed successfully."

    @staticmethod
    def _get_best_chunks(
        query: str,
        chunks: List[Dict[str, Any]],
        best_score: List[int],
    ) -> List[MinimalSource]:
        """Convert selected chunk indexes into minimal source objects."""
        best_chunks: List[Dict[str, Any]] = [chunks[n] for n in best_score]
        result: List[MinimalSource] = []
        print(f"\nQuestion: {query}")
        for chunk in best_chunks:
            i = chunk["first_character_index"]
            j = chunk["last_character_index"]

            print(f"\t-> {chunk['file_path']} [{i}:{j}]")
            result.append(
                MinimalSource(
                    file_path=chunk["file_path"],
                    first_character_index=i,
                    last_character_index=j,
                )
            )
        return result

    @staticmethod
    def _dataset_serch_method(
        query: str,
        k: int,
        retriever: Any,
        method: str,
        chunks: List[Dict[str, Any]],
        vectors: Optional[Dict[str, List[float]]] = None,
    ) -> List[MinimalSource]:
        """Retrieve source objects for one dataset question."""
        if method.lower() == "bm25":
            best_score = retriever.best_scores(Q=query, k=k)
            result = RagCLI._get_best_chunks(query, chunks, best_score)

            return result

        elif method.lower() == "semantic":
            encoded_query = retriever.encode(query)
            vec_values = list(vectors.values()) if vectors else []
            np_vectors = np.array(vec_values, dtype="float32")

            scores: List[float] = retriever.similarity(
                encoded_query, np_vectors
            ).tolist()[0]
            scores_with_index = [(i, score) for i, score in enumerate(scores)]

            sorted_scores = sorted(
                scores_with_index, key=lambda x: x[1], reverse=True
            )[:k]

            best_score = [score[0] for score in sorted_scores]

            result = RagCLI._get_best_chunks(query, chunks, best_score)

            return result

        elif method.lower() == "hybrid":
            best_score = retriever.hybrid_best_scores(query, k)
            result = RagCLI._get_best_chunks(query, chunks, best_score)

            return result

        return []

    @staticmethod
    def _get_question(
        datasets: Dict[str, Any],
    ) -> List[UnansweredQuestion]:
        """Validate and extract unanswered questions from a dataset."""
        qs: List[Dict[str, Any]] = datasets["rag_questions"]
        questions = []
        for q in qs:
            questions.append(UnansweredQuestion.model_validate(q))

        return questions

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str,
        method: str = "bm25",
    ) -> str:
        """Run retrieval for every question in a dataset and save results."""
        if method.lower() not in {"bm25", "semantic", "hybrid"}:
            raise InvalidMethodError(
                f"Unsupported retrieval method '{method}'. "
                "Choose from: 'bm25', 'semantic', or 'hybrid'."
            )

        if not dataset_path.endswith(".json"):
            raise InvalidDatasetFormatError(
                f"Invalid dataset file '{dataset_path}': "
                "expected a .json file."
            )

        if not Path(dataset_path).exists():
            raise DatasetNotFoundError(
                f"Dataset file not found at '{dataset_path}'."
            )

        bm25_pro_files: Path = Path(PROCESSED_FILES_PATH) / "bm25_result"
        semantic_pro_files: Path = (
            Path(PROCESSED_FILES_PATH) / "semantic_result"
        )

        chunks_memory_path: Path = Path(CHUNKS_MEMORY)
        if not chunks_memory_path.exists():
            raise ProcessedDataNotFoundError(
                "Chunk metadata not found. Please run the 'index' command "
                "first."
            )

        try:
            with open(CHUNKS_MEMORY, "r") as f:
                chunks: List[Dict[str, Any]] = json.load(f)
        except json.JSONDecodeError:
            raise CorruptedIndexError(
                "Chunk metadata file is corrupted. Re-run indexing."
            )

        if k < 1 or k > len(chunks):
            raise InvalidTopKError(
                f"Invalid k={k}: must be between 1 and {len(chunks)} "
                "(total indexed chunks)."
            )

        vectors: Dict[str, List[float]] = {}
        retriever: Any = None

        if method.lower() == "bm25":
            if not bm25_pro_files.exists():
                raise ProcessedDataNotFoundError(
                    "BM25 index not found. Please run the 'index' command "
                    "first."
                )
            retriever = BM25()
            retriever.load(bm25_pro_files)

        elif method.lower() == "semantic":
            vectors_file = semantic_pro_files / "vectors.json"
            if not vectors_file.exists():
                raise ProcessedDataNotFoundError(
                    "Semantic index not found. Please run the 'index' "
                    "command first."
                )
            retriever = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu",
            )

            try:
                with open(vectors_file, "r") as f:
                    vectors = json.load(f)
            except json.JSONDecodeError:
                raise CorruptedIndexError(
                    "Semantic vectors file is corrupted. Re-run indexing."
                )
        elif method.lower() == "hybrid":
            vectors_file = semantic_pro_files / "vectors.json"
            if not vectors_file.exists():
                raise ProcessedDataNotFoundError(
                    "Semantic index not found. Please run the 'index' "
                    "command first."
                )

            if not bm25_pro_files.exists():
                raise ProcessedDataNotFoundError(
                    "BM25 index not found. Please run the 'index' command "
                    "first."
                )

            bm25 = BM25()
            bm25.load(bm25_pro_files)

            model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu",
            )

            try:
                with open(vectors_file, "r") as f:
                    vectors = json.load(f)
            except json.JSONDecodeError:
                raise CorruptedIndexError(
                    "Semantic vectors file is corrupted. Re-run indexing."
                )

            retriever = Hybrid(bm25, model, vectors, chunks)

        try:
            with open(dataset_path, "r") as f:
                dataset_questions: Dict[str, Any] = json.load(f)
        except json.JSONDecodeError:
            raise InvalidDatasetFormatError(
                f"Malformed JSON in dataset file '{dataset_path}'."
            )
        rag_dataset = RagDataset(rag_questions=[])

        rag_dataset.rag_questions = (
            self._get_question(dataset_questions)
        )

        if not len(rag_dataset.rag_questions):
            raise EmptyDatasetError(
                f"Dataset '{dataset_path}' does not contain any questions."
            )

        search_result: StudentSearchResults = StudentSearchResults(
            search_results=[],
            k=k,
        )

        for q in rag_dataset.rag_questions:
            minimal_source_obj = self._dataset_serch_method(
                query=q.question,
                k=k,
                retriever=retriever,
                method=method,
                chunks=chunks,
                vectors=vectors,
            )
            search_result.search_results.append(
                MinimalSearchResults(
                    question_id=q.question_id,
                    question=q.question,
                    retrieved_sources=minimal_source_obj,
                    method=method,
                )
            )

        save_path: Path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)

        with open(save_path / Path(dataset_path).name, "w") as f:
            json.dump(search_result.model_dump(), f, indent=2)

        return "\nAll search results have been saved successfully."

    def answer(self, query: str, k: int, method: str = "bm25") -> str:
        """Generate an answer from the best retrieved chunks."""
        if not query or not query.strip():
            raise EmptyQueryError(
                "Query cannot be empty or contain only whitespace."
            )

        if k < 1:
            raise InvalidTopKError(
                f"Invalid k={k}: must be greater than 0."
            )

        chunks_memory_path: Path = Path(CHUNKS_MEMORY)

        if not chunks_memory_path.exists():
            raise ProcessedDataNotFoundError(
                "Chunk metadata not found. Please run the 'index' command "
                "first."
            )

        try:
            with open(CHUNKS_MEMORY, "r") as f:
                chunks: List[Dict[str, Any]] = json.load(f)
        except json.JSONDecodeError:
            raise CorruptedIndexError(
                "Chunk metadata file is corrupted. Re-run indexing."
            )

        if k > len(chunks):
            raise InvalidTopKError(
                f"Invalid k={k}: cannot exceed {len(chunks)} available chunks."
            )

        best_score: List[int] = []

        if method.lower() == "bm25":
            pro_files: Path = Path(PROCESSED_FILES_PATH) / "bm25_result"

            if not pro_files.exists():
                raise ProcessedDataNotFoundError(
                    "BM25 index not found. Please run the 'index' command "
                    "first."
                )

            best_score = self._bm25_search(query, k, pro_files)

        elif method.lower() == "semantic":
            semantic_pro_files: Path = (
                Path(PROCESSED_FILES_PATH) / "semantic_result"
            )
            vectors_path = semantic_pro_files / "vectors.json"

            if not vectors_path.exists():
                raise ProcessedDataNotFoundError(
                    "Semantic index not found. Please run the 'index' "
                    "command first."
                )
            model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu",
            )

            try:
                with open(vectors_path, "r") as f:
                    vectors: Dict[str, List[float]] = json.load(f)
            except json.JSONDecodeError:
                raise CorruptedIndexError(
                    "Semantic vectors file is corrupted. Re-run indexing."
                )

            best_score = self._semantic_search(query, k, vectors, model)

        elif method.lower() == "hybrid":
            pro_files = Path(PROCESSED_FILES_PATH) / "bm25_result"
            semantic_pro_files = (
                Path(PROCESSED_FILES_PATH) / "semantic_result"
            )
            vectors_path = semantic_pro_files / "vectors.json"

            if not pro_files.exists() or not vectors_path.exists():
                raise ProcessedDataNotFoundError(
                    "BM25 or Semantic index not found. Please run the "
                    "'index' command first."
                )

            bm25 = BM25()
            bm25.load(pro_files)

            model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu",
            )

            try:
                with open(vectors_path, "r") as f:
                    vectors = json.load(f)
            except json.JSONDecodeError:
                raise CorruptedIndexError(
                    "Semantic vectors file is corrupted. Re-run indexing."
                )

            hybrid = Hybrid(bm25, model, vectors, chunks)
            best_score = hybrid.hybrid_best_scores(query, k)
        else:
            raise InvalidMethodError(
                f"Unsupported retrieval method '{method}'. "
                "Choose from: 'bm25', 'semantic', or 'hybrid'."
            )

        chunks_content: List[str] = []
        answer_obj = AnsweredQuestion(question=query, sources=[], answer="")
        for chunk_id in best_score:
            i = chunks[chunk_id]["first_character_index"]
            j = chunks[chunk_id]["last_character_index"]
            chunk_obj = MinimalSource(
                file_path=chunks[chunk_id]["file_path"],
                first_character_index=i,
                last_character_index=j
                )
            answer_obj.sources.append(chunk_obj)

            chunks_content.append(chunks[chunk_id]["content"])

        for chunk in answer_obj.sources:
            i = chunk.first_character_index
            j = chunk.last_character_index
            print(f"\t-> {chunk.file_path} [{i}:{j}]")

        old_cache: Dict[str, Any] = {}
        cache_file = Path(ANSWER_CACHE_PATH) / "answers_cache.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r") as f:
                    old_cache = json.load(f)
            except json.JSONDecodeError:
                old_cache = {}

        query_for_hash = query + method
        hashed_query: str = hash_query(query_for_hash, k)

        if hashed_query in old_cache:
            cached_answer = old_cache[hashed_query]
            self.answer_result_api = {"answer": cached_answer}
            return f"\nAnswer: {cached_answer}"

        try:
            llm_model: LlmModel = LlmModel()
            answer_obj.answer = llm_model.answer_generater(
                query=query,
                chunks=chunks_content,
            )
        except Exception:
            raise ModelGenerationError(
                "Failed to load the language model."
                "Somthing wrong with LLM."
            )

        cache = {hashed_query: answer_obj.answer}

        Path(ANSWER_CACHE_PATH).mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w") as f:
            json.dump(old_cache | cache, f, indent=1)

        self.answer_result_api = {"answer": answer_obj.answer}
        return f"\nAnswer: {answer_obj.answer}"

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
    ) -> str:
        """Generate answers for a dataset of retrieved search results."""
        if not Path(student_search_results_path).exists():
            raise SearchResultsNotFoundError(
                "Search results file not found at "
                f"'{student_search_results_path}'."
            )

        if not student_search_results_path.endswith(".json"):
            raise InvalidDatasetFormatError(
                f"Invalid file '{student_search_results_path}': "
                "expected a .json file."
            )

        try:
            with open(student_search_results_path, "r") as f:
                search_result: Dict[str, Any] = json.load(f)
        except json.JSONDecodeError:
            raise InvalidDatasetFormatError(
                f"Malformed JSON in '{student_search_results_path}'."
            )

        try:
            student_answer_dataset: StudentSearchResultsAndAnswer = (
                StudentSearchResultsAndAnswer(
                    search_results=[],
                    k=search_result["k"],
                )
            )
            questions_list = search_result["search_results"]
        except KeyError:
            raise InvalidDatasetFormatError(
                "Invalid search results schema: missing 'k' or "
                "'search_results' field."
            )

        old_cache: Dict[str, Any] = {}
        cache_file = Path(ANSWER_CACHE_PATH) / "answers_cache.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r") as f:
                    old_cache = json.load(f)
            except json.JSONDecodeError:
                old_cache = {}

        try:
            model: LlmModel = LlmModel()
        except Exception:
            raise ModelGenerationError(
                "Failed to load the language model."
                "Somthing wrong with LLM."
            )

        new_cache: Dict[str, Any] = {}
        for q in questions_list:
            try:
                question_id: str = q["question_id"]
                question: str = q["question"]
                retrieved_sources: List[Dict[str, Any]] = (
                    q["retrieved_sources"]
                )
            except KeyError:
                raise InvalidDatasetFormatError(
                    "Invalid entry in 'search_results': missing required "
                    "question fields."
                )

            chunks: List[MinimalSource] = []
            chunks_content: List[str] = []
            cache_content: List[str] = []
            print(f"\nQuestion: {question}\n")

            for chunk in retrieved_sources:
                chunks.append(MinimalSource.model_validate(chunk))

                if not Path(chunk["file_path"]).exists():
                    raise SourceFileNotFoundError(
                        f"Referenced source file not found: "
                        f"'{chunk['file_path']}'."
                    )

                with open(chunk["file_path"], "r") as f:
                    content: str = f.read()

                i: int = chunk["first_character_index"]
                j: int = chunk["last_character_index"]

                print(f"\t-> {chunk['file_path']} [{i}:{j}]")

                chunks_content.append(
                    f"file path: {chunk['file_path']}" + content[i:j]
                )
                cache_content.append(content[i:j])

            method_used = q.get("method", "bm25")
            query_for_hash = question + method_used + "".join(cache_content)
            hashed_query = hash_query(query_for_hash, search_result["k"])
            if hashed_query in old_cache:
                query_answer: str = old_cache[hashed_query]
            else:
                try:
                    query_answer = model.answer_generater(
                        question,
                        chunks_content,
                    )
                    new_cache[hashed_query] = query_answer
                except Exception:
                    raise ModelGenerationError(
                        "Failed to load the language model."
                        "Somthing wrong with LLM."
                    )

            print(f"\nAnswer: {query_answer}")
            print("=" * 60)

            answer: MinimalAnswer = MinimalAnswer(
                question_id=question_id,
                question=question,
                retrieved_sources=chunks,
                answer=query_answer,
            )

            student_answer_dataset.search_results.append(answer)

        cache_path = Path(ANSWER_CACHE_PATH)
        cache_path.mkdir(parents=True, exist_ok=True)

        with open(cache_path / "answers_cache.json", "w") as f:
            json.dump(new_cache | old_cache, f, indent=1)

        dir_save: Path = Path(save_directory)
        dir_save.mkdir(parents=True, exist_ok=True)

        file_name = Path(student_search_results_path).name
        output_path: Path = dir_save / file_name

        with open(output_path, "w") as f:
            json.dump(student_answer_dataset.model_dump(), f, indent=2)

        return "Answer dataset has been saved successfully."

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Calculate recall at the configured cutoff values."""
        search_path: Path = Path(student_search_results_path)
        gt_dataset_path: Path = Path(dataset_path)

        if not search_path.exists():
            raise SearchResultsNotFoundError(
                f"Search results file not found at "
                f"'{student_search_results_path}'."
            )

        if not gt_dataset_path.exists():
            raise DatasetNotFoundError(
                f"Ground-truth dataset file not found at '{dataset_path}'."
            )

        try:
            with open(search_path, "r") as f:
                student_result: Dict[str, Any] = json.load(f)

            with open(gt_dataset_path, "r") as f:
                answerd_questions: Dict[str, Any] = json.load(f)
        except json.JSONDecodeError:
            raise InvalidDatasetFormatError(
                "Malformed JSON in search results or dataset file."
            )

        try:
            k: int = student_result["k"]
            gt_sources: Dict[str, List[Dict[str, Any]]] = {
                q["question_id"]: q["sources"]
                for q in answerd_questions["rag_questions"]
            }

            student_sources: Dict[str, List[Dict[str, Any]]] = {
                q["question_id"]: q["retrieved_sources"]
                for q in student_result["search_results"]
            }
        except KeyError:
            raise InvalidDatasetFormatError(
                "Invalid JSON schema: missing required keys in search results "
                "or dataset."
            )

        for q in student_sources.values():
            if len(q) != k:
                raise InvalidTopKError(
                    f"Mismatch between k={k} and number of retrieved "
                    f"sources ({len(q)})."
                )

        if not student_sources:
            raise EmptyDatasetError(
                "Search results file contains no questions to evaluate."
            )

        recall_dict: Dict[int, float] = {
            1: 0.0,
            3: 0.0,
            5: 0.0,
            10: 0.0,
        }

        questions_counter: int = 0
        for question_id, chunks in tqdm(
            student_sources.items(),
            desc="Recall Calculation:",
        ):
            if question_id not in gt_sources:
                raise QuestionMismatchError(
                    f"Question ID '{question_id}' not found in ground-truth "
                    f"dataset."
                )

            if not gt_sources[question_id]:
                raise InvalidDatasetFormatError(
                    f"Question '{question_id}' has no reference sources."
                )

            for best_chunk in gt_sources[question_id]:
                for i, chunk in enumerate(chunks, start=1):
                    if chunk["file_path"] == best_chunk["file_path"]:
                        s_f: int = chunk["first_character_index"]
                        s_l: int = chunk["last_character_index"]

                        a_f: int = best_chunk["first_character_index"]
                        a_l: int = best_chunk["last_character_index"]
                        overlap: int = min(a_l, s_l) - max(a_f, s_f)
                        if overlap <= 0:
                            continue
                        iou: float = overlap / (max(a_l, s_l) - min(a_f, s_f))
                        if iou >= 0.05:
                            for recall_k in recall_dict:
                                if recall_k >= i:
                                    recall_dict[recall_k] += (
                                        1.0 / len(gt_sources[question_id])
                                    )
                            break

            questions_counter += 1

        print(f"Total number of questions: {questions_counter}\n")
        print("# Evaluation Results")
        print("========================================")
        print(f"# Questions evaluated: {questions_counter}")
        for recall_k in recall_dict:
            recall: float = recall_dict[recall_k] / questions_counter
            print(f"# Recall@{recall_k}: {recall:.3f} ({recall * 100:.2f}%)")

        return None


if __name__ == "__main__":
    try:
        fire.Fire(RagCLI)
    except RagError as e:
        print(f"Rag Error: {e}")
    except Exception as e:
        print(f"Error: {e}")
