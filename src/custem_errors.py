
class RagError(Exception):
    """Base exception for all RAG project errors."""
    pass


class VLLMRepositoryNotFoundError(RagError):
    """Raised when the vLLM repository directory is missing."""
    pass


class EmptyCorpusError(RagError):
    """Raised when no valid files are found in the corpus."""
    pass


class InvalidChunkSizeError(RagError):
    """Raised when the maximum chunk size is invalid."""
    pass


class MemoryFileNotFoundError(RagError):
    """Raised when the hash metadata file is missing."""
    pass


class CorruptedIndexError(RagError):
    """Raised when the retrieval index is corrupted."""
    pass


class ProcessedDataNotFoundError(RagError):
    """Raised when processed data or the retrieval index is missing."""
    pass


class InvalidTopKError(RagError):
    """Raised when the requested number of results is invalid."""
    pass


class DatasetNotFoundError(RagError):
    """Raised when the questions dataset file is missing."""
    pass


class InvalidDatasetFormatError(RagError):
    """Raised when the dataset JSON has an invalid structure."""
    pass


class SearchResultsNotFoundError(RagError):
    """Raised when the search results file is missing."""
    pass


class SourceFileNotFoundError(RagError):
    """Raised when a retrieved source file cannot be found."""
    pass


class ModelGenerationError(RagError):
    """Raised when the language model fails to generate an answer."""
    pass


class EmptyDatasetError(RagError):
    """Raised when the dataset contains no questions."""
    pass


class QuestionMismatchError(RagError):
    """Raised when question IDs do not match the expected dataset."""
    pass


class EmptyQueryError(RagError):
    """Raised when the search query is empty."""
    pass


class InvalidMethodError(RagError):
    """Raised when an unsupported retrieval method is specified."""
    pass
