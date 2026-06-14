# Hybrid Search: The production pattern for most AI applications.
#   - BM25 for exact-match terms
#   - Dense retrieval for broader terms

import re
import math
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple
from collections import Counter


@dataclass
class Document:
    id: str
    content: str
    metadata: dict


class BM25:
    """
    Full BM25 implementation from scratch.
    In production, use rank_bm25 or Elasticsearch. This is for understanding.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: List[Document] = []
        self.doc_term_freqs: List[Counter] = []  # Term frequencies per doc
        self.doc_lengths: List[int] = []  # Word count per doc
        self.avg_doc_length: float = 0.0
        self.idf: Dict[str, float] = {}  # Inverse document frequency
        self.vocab: set = set()

    def _tokenize(self, text: str) -> List[str]:
        """Simple whitespace + lowercasing tokenizer."""
        return re.findall(r"\w+", text.lower())

    def index(self, documents: List[Document]):
        """Build the BM25 index."""
        self.docs = documents
        N = len(documents)

        # Count term frequencies in each document
        df = Counter()  # Document frequency: how many docs contain each term
        for doc in documents:
            tokens = self._tokenize(doc.content)
            tf = Counter(tokens)
            self.doc_term_freqs.append(tf)
            self.doc_lengths.append(len(tokens))
            self.vocab.update(tokens)

            # Count document frequency (each term counted once per doc)
            for term in set(tokens):
                df[term] += 1

        self.avg_doc_length = sum(self.doc_lengths) / N if N > 0 else 0
        # Compute IDF for each term
        # IDF(q) = ln((N - n(q) + 0.5) / (n(q) + 0.5) + 1)
        for term, freq in df.items():
            self.idf[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 50) -> List[Tuple[Document, float]]:
        """Search and return (document, score) pairs."""
        query_tokens = self._tokenize(query)
        scores = []

        for i, doc in enumerate(self.docs):
            score = 0.0
            tf = self.doc_term_freqs[i]
            doc_len = self.doc_lengths[i]

            for token in query_tokens:
                if token not in self.idf:
                    continue
                term_freq = tf.get(token, 0)
                idf = self.idf[token]

                # BM25 scoring formula
                numerator = term_freq * (self.k1 + 1)
                denominator = term_freq + self.k1 * (
                    1 - self.b + self.b * doc_len / self.avg_doc_length
                )
                score += idf * (numerator / denominator)
            scores.append((doc, score))
        # Sort by score descending, return top_k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class DenseRetriever:
    """
    Dense embedding retrieval using cosine similarity.
    In production, use a vector database (Qdrant, Pinecone, Weaviate).
    """

    def __init__(self, embedding_fn):
        """
        embedding_fn: function that takes a list of strings
                      and returns numpy array of shape (n, dim)
        """
        self.embedding_fn = embedding_fn
        self.docs: List[Document] = []
        self.embeddings: np.ndarray = None  # (num_docs, embed_dim)

    def index(self, documents: List[Document]):
        """Embed and store all documents."""
        self.docs = documents
        texts = [doc.content for doc in documents]
        self.embeddings = self.embedding_fn(texts)
        # Normalize for cosine similarity
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.embeddings = self.embeddings / (norms + 1e-10)

    def search(self, query: str, top_k: int = 50) -> List[Tuple[Document, float]]:
        """Search by cosine similarity."""
        query_emb = self.embedding_fn([query])
        query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-10)

        # Cosine similarity = dot product of normalized vectors
        similarities = (self.embeddings @ query_emb.T).flatten()
        # Get top_k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = [(self.docs[i], float(similarities[i])) for i in top_indices]
        return results


def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[Document, float]]],
    k: int = 60,
    top_k: int = 20,
) -> List[Tuple[Document, float]]:
    """
    Merge multiple ranked lists using Reciprocal Rank Fusion.

    Args:
        ranked_lists: List of ranked result lists, each containing
                      (Document, score) tuples.
        k: RRF constant (default 60, standard value from the paper).
        top_k: Number of results to return.

    Returns:
        Merged and re-ranked list of (Document, RRF_score) tuples.
    """
    rrf_scores: Dict[str, float] = {}  # doc_id → cumulative RRF score
    doc_lookup: Dict[str, Document] = {}

    for ranked_list in ranked_lists:
        for rank, (doc, _score) in enumerate(ranked_list, start=1):
            # RRF score contribution from this list
            rrf_scores[doc.id] = rrf_scores.get(doc.id, 0.0) + 1.0 / (k + rank)
            doc_lookup[doc.id] = doc

    # Sort by RRF score
    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    return [(doc_lookup[doc_id], score) for doc_id, score in sorted_docs[:top_k]]


class HybridSearcher:
    """
    Complete hybrid search: Dense + BM25 + RRF.

    Usage:
        searcher = HybridSearcher(embedding_fn)
        searcher.index(documents)
        results = searcher.search("error code E-4012", top_k=10)
    """

    def __init__(self, embedding_fn, dense_weight: float = 0.5):
        self.dense = DenseRetriever(embedding_fn)
        self.bm25 = BM25()
        self.dense_weight = dense_weight

    def index(self, documents: List[Document]):
        """Build the index."""
        self.dense.index(documents)
        self.bm25.index(documents)

    def search(self, query: str, top_k: int = 50) -> List[Tuple[Document, float]]:
        """Search and return (document, score) pairs."""
        dense_results = self.dense.search(query, top_k=50)
        bm25_results = self.bm25.search(query, top_k=50)

        # Reciprocal rank fusion
        rrf_results = reciprocal_rank_fusion([dense_results, bm25_results], top_k=top_k)
        return rrf_results


if __name__ == "__main__":
    # Simulated embedding function (replace with real model)
    # In production: OpenAI text-embedding-3-small, Cohere embed-v3, etc.
    def mock_embedding_fn(texts):
        np.random.seed(42)
        return np.random.randn(len(texts), 384)

    # Create test documents
    documents = [
        Document(
            "doc1",
            "Error code E-4012 indicates a database connection timeout. "
            "This typically occurs when the connection pool is exhausted.",
            {"source": "troubleshooting"},
        ),
        Document(
            "doc2",
            "Common database errors include connection timeouts, "
            "deadlocks, and query performance issues.",
            {"source": "overview"},
        ),
        Document(
            "doc3",
            "To resolve E-4012, increase the max_connections parameter "
            "in your database configuration to at least 100.",
            {"source": "troubleshooting"},
        ),
        Document(
            "doc4",
            "The payment processing system experienced intermittent "
            "failures due to network latency.",
            {"source": "incident_report"},
        ),
    ]

    searcher = HybridSearcher(mock_embedding_fn)
    searcher.index(documents)

    # This query benefits from BM25 (exact match on "E-4012")
    results = searcher.search("How to fix error E-4012?")

    print("How to fix error E-4012?")
    for doc, score in results:
        print(f"  [{score:.4f}] {doc.id}: {doc.content[:80]}...")

    # This query benefits from BM25 (exact match on "E-4012")
    results = searcher.search("Error E-4012")

    print("Error E-4012")
    for doc, score in results:
        print(f"  [{score:.4f}] {doc.id}: {doc.content[:80]}...")

    # This query benefits from BM25 (exact match on "E-4012")
    results = searcher.search("automobile maintainance tips")

    print("automobile maintainance tips")
    for doc, score in results:
        print(f"  [{score:.4f}] {doc.id}: {doc.content[:80]}...")

    # This query benefits from BM25 (exact match on "E-4012")
    results = searcher.search("config param max_connections")

    print("config param max_connections")
    for doc, score in results:
        print(f"  [{score:.4f}] {doc.id}: {doc.content[:80]}...")

    # This query benefits from BM25 (exact match on "E-4012")
    results = searcher.search("employee onboarding best practices")

    print("employee onboarding best practices")
    for doc, score in results:
        print(f"  [{score:.4f}] {doc.id}: {doc.content[:80]}...")
