# Reranking: The production pattern for most AI applications.
#

from typing import List, Tuple

from dataclasses import dataclass
from sentence_transformers import CrossEncoder


@dataclass
class Document:
    id: str
    content: str
    metadata: dict


class Reranker:
    """
    CrossEncoder reranker.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.cross_encoder = CrossEncoder(model=model_name, max_length=512)

    def rerank(
        self, query: str, documents: List[Document], top_k: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Rerank documents by relevance to query.

        Args:
            query: The search query
            documents: Candidate documents from first-stage retrieval
            top_k: Number of top results to return
        Returns:
            Reranked (document, score) pairs, highest relevance first
        """
        if not documents:
            return []

        pairs = [(query, doc.content) for doc in documents]

        scores = self.cross_encoder.predict(pairs)

        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return scored_docs[:top_k]
