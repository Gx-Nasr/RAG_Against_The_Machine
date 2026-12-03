import numpy as np

from typing import Any, Dict, List
from tqdm import tqdm
from ..bm25 import BM25


class Hybrid:
    """Combine BM25 and semantic scores for hybrid retrieval."""

    def __init__(
        self,
        bm25: BM25,
        model: Any,
        vectors: Dict[Any, Any],
        chunks: List[Any],
    ) -> None:
        """Initialize the hybrid retriever and its data."""
        self.bm25: BM25 = bm25
        self.model: Any = model
        self.vectors: Any = np.array(
            list(vectors.values()),
            dtype="float32",
        )
        self.chunks: List[Any] = chunks
        self.chunks_len: int = len(chunks)
        self.alpha: float = 0.5

    @staticmethod
    def _normalisation(
        v: float,
        minv: float,
        maxv: float,
    ) -> float:
        """Normalize a score using min-max normalization."""
        if maxv - minv == 0:
            return 0.0
        return (v - minv) / (maxv - minv)

    def _hybrid_formula(
        self,
        bm25_score: float,
        semantic_score: float,
    ) -> float:
        """Calculate the weighted hybrid score."""
        res: float = (1 - self.alpha) * bm25_score + (
            self.alpha * semantic_score
        )
        return res

    def hybrid_best_scores(self, query: str, k: int) -> List[int]:
        """Return the indexes of the top-k hybrid scoring chunks."""
        encoded_query: Any = self.model.encode(query)
        semantic_scores: List[float] = self.model.similarity(
            encoded_query,
            self.vectors,
        ).tolist()[0]

        bm25_scores: List[float] = [
            self.bm25.get_score(query, str(i))
            for i in range(self.chunks_len)
        ]

        semantic_min: float = min(semantic_scores)
        semantic_max: float = max(semantic_scores)

        bm25_min: float = min(bm25_scores)
        bm25_max: float = max(bm25_scores)

        hybrid_scores: List[Any] = []
        for i in tqdm(
            range(self.chunks_len),
            desc="Hybrid is running:",
        ):
            semantic_v: float = semantic_scores[i]
            normalis_st: float = self._normalisation(
                semantic_v,
                semantic_min,
                semantic_max,
            )

            bm25_v: float = bm25_scores[i]
            normalis_bm: float = self._normalisation(
                bm25_v,
                bm25_min,
                bm25_max,
            )

            hybrid_score: float = self._hybrid_formula(
                normalis_bm,
                normalis_st,
            )
            hybrid_scores.append((i, hybrid_score))

        sorted_scores: List[Any] = sorted(
            hybrid_scores,
            key=lambda x: x[1],
            reverse=True,
        )[:k]
        best_score: List[int] = [score[0] for score in sorted_scores]

        return best_score
