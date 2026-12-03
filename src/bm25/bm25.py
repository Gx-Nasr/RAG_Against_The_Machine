
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .stopwods import STOPWORDS_EN, STOPWORDS_EN_PLUS


TF_FILE_NAME = "term_frequency.json"
IDF_FILE_NAME = "inverse_document_frequency.json"
VOCAB_FILE_NAME = "vocab.json"
DOCS_LEN_FILE_NAME = "docs_len.json"


class BM25:
    """Implement BM25 indexing and document scoring."""

    def __init__(self, corpus: Optional[List[str]] = None) -> None:
        """Initialize the corpus and BM25 parameters."""
        self.corpus: List[str] = corpus or []

        self.doc_lengths: Dict[Any, Any] = {}
        self.avgdl: float = 0.0

        self.k1: float = 1.75
        self.b: float = 0.25
        self.pattern: str = r"\w+"

        self.vocab: Dict[str, int] = {}
        self.TF: Dict[Any, Dict[Any, int]] = {}
        self.DF: Dict[int, int] = {}
        self.IDF: Dict[Any, float] = {}

    def _get_doc_lens(self) -> None:
        """Calculate the length of each document and the average length."""
        number_of_all_terms: int = 0

        for i, chunk in enumerate(self.corpus):
            terms: List[str] = re.findall(self.pattern, chunk.lower())

            terms = [
                term
                for term in terms
                if (
                    term not in STOPWORDS_EN
                    and term not in STOPWORDS_EN_PLUS
                )
            ]

            terms_len: int = len(terms)
            self.doc_lengths[i] = terms_len

            number_of_all_terms += terms_len

        avgdl: float = number_of_all_terms / len(self.corpus)
        self.doc_lengths["avgdl"] = avgdl

    def _creat_vocab(self) -> None:
        """Create a vocabulary from the corpus."""
        index: int = 0

        for chunk in self.corpus:
            words: List[str] = re.findall(self.pattern, chunk.lower())

            for word in words:
                if word in STOPWORDS_EN or word in STOPWORDS_EN_PLUS:
                    continue
                if word not in self.vocab:
                    self.vocab[word] = index
                    index += 1

    def _term_frequency(self) -> None:
        """Calculate the term frequency for each document."""
        for index, chunk in enumerate(self.corpus):
            words: List[str] = re.findall(self.pattern, chunk.lower())
            self.TF[index] = {}

            for word in words:
                if word in STOPWORDS_EN or word in STOPWORDS_EN_PLUS:
                    continue

                word_id: int = self.vocab[word]
                if word_id not in self.TF[index]:
                    self.TF[index][word_id] = 1
                else:
                    self.TF[index][word_id] += 1

    def _document_frequency(self) -> None:
        """Calculate the number of documents containing each term."""
        self.DF = {val: 0 for val in self.vocab.values()}

        for chunk in self.TF.values():
            for word_id in chunk.keys():
                self.DF[word_id] += 1

    @staticmethod
    def _IDF_formula(N: float, nqi: float) -> float:
        """Calculate the inverse document frequency."""
        N = float(N - nqi + 0.5)
        nqi += 0.5
        res: float = (N / nqi) + 1

        return math.log(res)

    def _inverse_document_frequency(self) -> None:
        """Calculate the inverse document frequency for all terms."""
        chunks_len: int = len(self.corpus)

        for word_id in self.vocab.values():
            self.IDF[word_id] = self._IDF_formula(
                N=chunks_len,
                nqi=self.DF[word_id],
            )

    def index(self, output_path: Path) -> None:
        """Build and save the BM25 index."""
        self._creat_vocab()
        self._term_frequency()
        self._document_frequency()
        self._inverse_document_frequency()
        self._get_doc_lens()

        output_path.mkdir(parents=True, exist_ok=True)

        with open(output_path / TF_FILE_NAME, "w") as f:
            json.dump(self.TF, f, indent=1)

        with open(output_path / IDF_FILE_NAME, "w") as f:
            json.dump(self.IDF, f, indent=1)

        with open(output_path / VOCAB_FILE_NAME, "w") as f:
            json.dump(self.vocab, f, indent=1)

        with open(output_path / DOCS_LEN_FILE_NAME, "w") as f:
            json.dump(self.doc_lengths, f, indent=1)

    def load(self, path: Path) -> None:
        """Load the previously saved BM25 index."""
        if not path.exists():
            raise FileNotFoundError("Proccessed files not found")

        with open(path / TF_FILE_NAME, "r") as f:
            self.TF = json.load(f)

        with open(path / IDF_FILE_NAME, "r") as f:
            self.IDF = json.load(f)

        with open(path / VOCAB_FILE_NAME, "r") as f:
            self.vocab = json.load(f)

        with open(path / DOCS_LEN_FILE_NAME, "r") as f:
            self.doc_lengths = json.load(f)

        self.avgdl = self.doc_lengths["avgdl"]
        del self.doc_lengths["avgdl"]

    def get_score(self, Q: str, D_id: str) -> float:
        """Calculate the BM25 score for a query and document."""
        score: float = 0.0

        words: List[str] = re.findall(self.pattern, Q.lower())
        for word in words:
            if word in STOPWORDS_EN or word in STOPWORDS_EN_PLUS:
                continue

            if word not in self.vocab:
                score += 0
                continue

            token_id: str = str(self.vocab[word])
            idf_result: float = self.IDF[token_id]
            tf_result: int = (
                self.TF[D_id][token_id]
                if token_id in self.TF[D_id]
                else 0
            )

            f1: float = tf_result * (self.k1 + 1)

            f2: float = tf_result + self.k1 * (
                1 - self.b
                + self.b * (self.doc_lengths[D_id] / self.avgdl)
            )

            res: float = f1 / f2
            score += idf_result * res

        return score

    def best_scores(self, Q: str, k: int) -> List[int]:
        """Return the indexes of the top-k scoring documents."""
        scores: Dict[Any, float] = {}

        for doc_id in self.doc_lengths.keys():
            result: float = self.get_score(Q, str(doc_id))
            scores[doc_id] = result

        sorted_scores: List[Any] = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:k]

        return [int(i) for i, _ in sorted_scores]
