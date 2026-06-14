# Advanced RAG + GraphRAG — Complete Tutorial

## For GenAI Engineers Who Already Build RAG but Want Production-Grade Expertise

> **Prerequisites:** You've built at least one RAG pipeline (LangChain, LlamaIndex, or custom). You understand embeddings, vector databases, and basic retrieval. Python fluency.
> **Time to complete:** 12–18 hours of focused study + coding
> **Outcome:** You'll be able to build production RAG that handles edge cases, implement GraphRAG for multi-hop reasoning, and rigorously evaluate retrieval quality with quantified metrics.

---

## Table of Contents

**Part 1 — Production RAG Patterns**
1. Why Your Tutorial RAG Fails in Production
2. Hybrid Search: Dense + Sparse Retrieval
3. Reranking: The Single Biggest Quality Improvement
4. Query Decomposition & Transformation
5. Chunking Strategies — A Rigorous Comparison
6. Multi-Index Routing
7. Metadata Filtering

**Part 2 — GraphRAG & Knowledge Graphs**
8. What Vector RAG Can't Do (And Why It Matters)
9. Knowledge Graph Fundamentals
10. Microsoft GraphRAG Architecture — End to End
11. Neo4j + LLM Integration
12. Building a GraphRAG Pipeline from Scratch
13. When to Use What: Decision Framework

**Part 3 — RAG Evaluation & Hardening**
14. The RAG Failure Mode Taxonomy
15. Evaluation Metrics That Actually Matter
16. RAGAS Framework — Automated Evaluation
17. Semantic Caching
18. RAG Pipeline Optimization
19. Hands-On: Complete Production RAG System

---

# Part 1 — Production RAG Patterns

---

## 1. Why Your Tutorial RAG Fails in Production

Every RAG tutorial shows the same happy path:

```python
# The tutorial version (works on demos, breaks in production)
docs = vector_store.similarity_search(query, k=5)
context = "\n".join([d.page_content for d in docs])
response = llm(f"Answer based on this context:\n{context}\n\nQuestion: {query}")
```

This breaks in production because of problems the tutorial never mentions:

**Problem 1: Lexical blind spots.** User asks about "error code E-4012." Your embedding model maps this to a general "error" region of the vector space. It retrieves documents about errors in general, not the specific error code. BM25 would find it instantly because it's an exact string match.

**Problem 2: Semantic similarity ≠ relevance.** A document about "reducing customer churn through improved onboarding" is semantically similar to "what caused our Q3 churn spike?" — but it doesn't answer the question. The retrieved document is topically related but not information-satisfying.

**Problem 3: Diluted context.** You retrieve 10 chunks and stuff them all into the prompt. Only 2 are actually relevant. The other 8 are noise that confuses the LLM, wastes tokens, and increases latency and cost.

**Problem 4: Chunk boundary destruction.** Your chunker split a critical table across two chunks. Neither chunk alone makes sense. The embedding for each partial chunk doesn't represent the original meaning.

**Problem 5: Single-hop limitation.** User asks "Which team leads have experience with both Kubernetes and the payment system?" This requires finding people → checking their skills → intersecting two skill sets. No single chunk contains this answer.

The rest of this tutorial solves each of these problems systematically.

---

## 2. Hybrid Search: Dense + Sparse Retrieval

### The Core Insight

Dense embeddings (from models like text-embedding-3-small) capture semantic meaning. They know that "automobile" and "car" are similar. But they struggle with exact matches — product IDs, error codes, proper nouns, acronyms, and technical terms that need to be matched literally, not semantically.

Sparse retrieval (BM25) does the opposite. It matches exact terms. It finds "E-4012" perfectly. But it has no idea that "automobile" and "car" mean the same thing.

**Hybrid search runs both in parallel and merges the results.** You get semantic understanding AND lexical precision.

### BM25 — How It Actually Works

BM25 (Best Match 25) is a term-frequency scoring function. For each document, it computes:

```
score(q, d) = Σ  IDF(qi) × [ f(qi, d) × (k1 + 1) ]
              i              ─────────────────────────────
                             f(qi, d) + k1 × (1 - b + b × |d| / avgdl)

Where:
  qi     = each term in the query
  f(qi,d)= frequency of term qi in document d
  |d|    = length of document d
  avgdl  = average document length in the corpus
  IDF    = inverse document frequency (rare terms score higher)
  k1     = 1.2 (controls term frequency saturation)
  b      = 0.75 (controls length normalization)
```

**Intuition:** A document scores high if it contains the query terms (especially rare ones), has those terms appearing frequently, and isn't artificially inflated by being very long.

### Reciprocal Rank Fusion (RRF)

You now have two ranked lists — one from dense retrieval, one from BM25. How do you merge them?

**RRF** assigns a score to each document based on its rank in each list:

```
RRF_score(d) = Σ      1 / (k + rank_i(d))
               i∈lists

Where:
  k = 60 (constant, standard value)
  rank_i(d) = rank of document d in list i (1-indexed)
  
If d doesn't appear in a list, it gets rank = infinity → score = 0 for that list.
```

**Why RRF works:** It's rank-based, not score-based. This is important because BM25 scores and cosine similarity scores are on completely different scales — you can't just add them. RRF doesn't care about absolute scores, only relative ordering.

**Example:**
```
Dense retrieval top-5:  [Doc_A, Doc_C, Doc_F, Doc_B, Doc_D]
BM25 retrieval top-5:   [Doc_B, Doc_A, Doc_E, Doc_G, Doc_C]

RRF scores (k=60):
  Doc_A: 1/(60+1) + 1/(60+2) = 0.01639 + 0.01613 = 0.03252  ← top result
  Doc_B: 1/(60+4) + 1/(60+1) = 0.01563 + 0.01639 = 0.03201
  Doc_C: 1/(60+2) + 1/(60+5) = 0.01613 + 0.01538 = 0.03151
  Doc_F: 1/(60+3) + 0         = 0.01587              = 0.01587
  Doc_E: 0        + 1/(60+3)  = 0.01587              = 0.01587
  Doc_D: 1/(60+5) + 0         = 0.01538              = 0.01538
  Doc_G: 0        + 1/(60+4)  = 0.01563              = 0.01563

Final ranking: [Doc_A, Doc_B, Doc_C, Doc_G, Doc_F, Doc_E, Doc_D]
```

Doc_A wins because it ranked well in BOTH lists. Doc_F and Doc_E only appeared in one list each, so they rank lower.

### Complete Implementation

```python
"""
Hybrid Search: Dense + BM25 with Reciprocal Rank Fusion
"""

import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
import math
from collections import Counter
import re


@dataclass
class Document:
    id: str
    content: str
    metadata: dict


# ─── BM25 IMPLEMENTATION ──────────────────────────────────────────

class BM25:
    """
    Full BM25 implementation from scratch.
    In production, use rank_bm25 or Elasticsearch. This is for understanding.
    """
    
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: List[Document] = []
        self.doc_term_freqs: List[Counter] = []   # Term frequencies per doc
        self.doc_lengths: List[int] = []           # Word count per doc
        self.avg_doc_length: float = 0.0
        self.idf: Dict[str, float] = {}           # Inverse document frequency
        self.vocab: set = set()
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple whitespace + lowercasing tokenizer."""
        return re.findall(r'\w+', text.lower())
    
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
            self.idf[term] = math.log(
                (N - freq + 0.5) / (freq + 0.5) + 1.0
            )
    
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


# ─── DENSE RETRIEVAL ───────────────────────────────────────────────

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
        
        results = [
            (self.docs[i], float(similarities[i]))
            for i in top_indices
        ]
        return results


# ─── RECIPROCAL RANK FUSION ───────────────────────────────────────

def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[Document, float]]],
    k: int = 60,
    top_k: int = 20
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


# ─── HYBRID SEARCH PIPELINE ───────────────────────────────────────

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
        """Index documents in both retrieval systems."""
        self.dense.index(documents)
        self.bm25.index(documents)
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        """
        Run both retrievers, fuse with RRF.
        """
        # Retrieve candidates from both
        dense_results = self.dense.search(query, top_k=50)
        bm25_results = self.bm25.search(query, top_k=50)
        
        # Fuse with RRF
        fused = reciprocal_rank_fusion(
            [dense_results, bm25_results],
            k=60,
            top_k=top_k
        )
        
        return fused


# ─── EXAMPLE USAGE ─────────────────────────────────────────────────

if __name__ == "__main__":
    # Simulated embedding function (replace with real model)
    # In production: OpenAI text-embedding-3-small, Cohere embed-v3, etc.
    def mock_embedding_fn(texts):
        np.random.seed(42)
        return np.random.randn(len(texts), 384)
    
    # Create test documents
    documents = [
        Document("doc1", "Error code E-4012 indicates a database connection timeout. "
                 "This typically occurs when the connection pool is exhausted.", 
                 {"source": "troubleshooting"}),
        Document("doc2", "Common database errors include connection timeouts, "
                 "deadlocks, and query performance issues.", 
                 {"source": "overview"}),
        Document("doc3", "To resolve E-4012, increase the max_connections parameter "
                 "in your database configuration to at least 100.", 
                 {"source": "troubleshooting"}),
        Document("doc4", "The payment processing system experienced intermittent "
                 "failures due to network latency.", 
                 {"source": "incident_report"}),
    ]
    
    searcher = HybridSearcher(mock_embedding_fn)
    searcher.index(documents)
    
    # This query benefits from BM25 (exact match on "E-4012")
    results = searcher.search("How to fix error E-4012?")
    
    for doc, score in results:
        print(f"  [{score:.4f}] {doc.id}: {doc.content[:80]}...")
```

### When Dense Wins vs When BM25 Wins

| Query Type | Dense Wins | BM25 Wins |
|-----------|-----------|-----------|
| "How to handle connection errors" | ✅ Semantic match | ❌ Might miss "timeout" |
| "Error E-4012" | ❌ Maps to general "error" | ✅ Exact term match |
| "automobile maintenance tips" | ✅ Finds "car repair" | ❌ Misses synonym |
| "config param max_connections" | ❌ Generic embedding | ✅ Exact identifier |
| "employee onboarding best practices" | ✅ Conceptual matching | ✅ Also works if terms match |

**Rule of thumb:** Hybrid with RRF almost always outperforms either alone. The cost of running BM25 is negligible (it's pure CPU, no model inference), so there's rarely a reason not to include it.

---

## 3. Reranking: The Single Biggest Quality Improvement

### The Two-Stage Retrieval Architecture

```
Query
  │
  ▼
┌─────────────────────────────┐
│  Stage 1: Fast Retrieval    │  ← Retrieves top-50 candidates
│  (Bi-encoder / BM25)        │     ~10-50ms
│  Approximate, high recall    │
└──────────┬──────────────────┘
           │ 50 candidates
           ▼
┌─────────────────────────────┐
│  Stage 2: Reranking         │  ← Rescores to top-5
│  (Cross-encoder)            │     ~100-500ms
│  Precise, high precision     │
└──────────┬──────────────────┘
           │ 5 highly relevant docs
           ▼
       LLM Generation
```

### Why Cross-Encoders Are More Accurate Than Bi-Encoders

**Bi-encoder** (what you use for embedding search):
```
Query  → Encoder → query_vector  ─┐
                                   ├→ cosine_similarity(q, d) = score
Doc    → Encoder → doc_vector    ─┘

The query and document are encoded INDEPENDENTLY.
They never "see" each other. Similarity is computed
by comparing their pre-computed vectors.
```

**Cross-encoder** (what rerankers use):
```
[CLS] Query [SEP] Document [SEP] → Encoder → score

The query and document are encoded TOGETHER as one sequence.
The model can see both simultaneously, allowing fine-grained
token-level interactions between query and document.
```

**Why this matters:** With a bi-encoder, the model must compress the document's meaning into a single vector before it ever sees the query. Subtle distinctions are lost. A cross-encoder can look at specific query terms and specific document passages simultaneously — "does this particular sentence answer this particular question?"

**The tradeoff:** Cross-encoders are O(n) — you must run the model once for each (query, document) pair. That's why you can't use them for initial retrieval over millions of documents. But for rescoring 50 candidates, it's fast enough.

### Implementation with Sentence-Transformers

```python
"""
Reranking with cross-encoders.
This is the single highest-impact improvement you can add to a RAG pipeline.
"""

from sentence_transformers import CrossEncoder
from typing import List, Tuple
import numpy as np


class Reranker:
    """
    Cross-encoder reranker.
    
    Models (in order of quality vs speed):
      - 'cross-encoder/ms-marco-MiniLM-L-6-v2'    — fast, good
      - 'cross-encoder/ms-marco-MiniLM-L-12-v2'   — balanced
      - 'BAAI/bge-reranker-v2-m3'                  — state-of-the-art
      - Cohere Rerank API                           — best quality, paid
    """
    
    def __init__(self, model_name: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'):
        self.model = CrossEncoder(model_name, max_length=512)
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5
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
        
        # Create (query, document) pairs for the cross-encoder
        pairs = [(query, doc.content) for doc in documents]
        
        # Score all pairs
        # The cross-encoder processes query+document together
        # and outputs a relevance score
        scores = self.model.predict(pairs)
        
        # Sort by score descending
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        return scored_docs[:top_k]


# ─── USING COHERE RERANK (PRODUCTION-GRADE) ──────────────────────

import cohere  # pip install cohere

class CohereReranker:
    """
    Cohere Rerank API — highest quality reranking.
    Pricing: ~$1 per 1000 search queries (very cheap for the quality gain).
    """
    
    def __init__(self, api_key: str):
        self.client = cohere.Client(api_key)
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5
    ) -> List[Tuple[Document, float]]:
        
        response = self.client.rerank(
            query=query,
            documents=[doc.content for doc in documents],
            top_n=top_k,
            model='rerank-english-v3.0'
        )
        
        results = []
        for result in response.results:
            doc = documents[result.index]
            results.append((doc, result.relevance_score))
        
        return results


# ─── COMPLETE PIPELINE: HYBRID SEARCH + RERANKING ─────────────────

class ProductionRAGRetriever:
    """
    Full retrieval pipeline:
      1. Hybrid search (dense + BM25 + RRF) → top 50 candidates
      2. Cross-encoder reranking → top 5 results
    """
    
    def __init__(self, embedding_fn, reranker_model: str = None):
        self.searcher = HybridSearcher(embedding_fn)
        self.reranker = Reranker(reranker_model) if reranker_model else None
    
    def index(self, documents: List[Document]):
        self.searcher.index(documents)
    
    def retrieve(
        self,
        query: str,
        first_stage_k: int = 50,
        final_k: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Two-stage retrieval.
        
        Stage 1: Hybrid search retrieves broad candidate set (fast)
        Stage 2: Cross-encoder reranks for precision (slower, accurate)
        """
        # Stage 1: Fast retrieval — cast a wide net
        candidates = self.searcher.search(query, top_k=first_stage_k)
        candidate_docs = [doc for doc, _score in candidates]
        
        # Stage 2: Precise reranking — narrow to the best
        if self.reranker and len(candidate_docs) > final_k:
            return self.reranker.rerank(query, candidate_docs, top_k=final_k)
        
        return candidates[:final_k]
```

### Quantified Impact

In typical benchmarks and production systems:

| Setup | Recall@5 | MRR | Notes |
|-------|----------|-----|-------|
| Dense only | 0.62 | 0.54 | Baseline |
| BM25 only | 0.58 | 0.51 | Better for exact match |
| Hybrid (RRF) | 0.71 | 0.63 | +15% over dense alone |
| Hybrid + Reranking | 0.82 | 0.76 | +32% over dense alone |

**Reranking is the single biggest quality improvement you can add to an existing pipeline.** It's also the easiest to implement — it's just a scoring step between retrieval and generation.

---

## 4. Query Decomposition & Transformation

### The Problem

Complex queries fail with basic RAG because no single chunk answers the full question:

```
"How does our Q3 customer retention compare to Q2, and which regions 
improved the most?"
```

This requires: (1) Q3 retention data, (2) Q2 retention data, (3) per-region breakdown, (4) comparison logic. No single document chunk contains all of this.

### Strategy 1: Query Decomposition

Break one complex query into multiple simpler sub-queries, retrieve for each, then synthesize.

```python
"""
Query Decomposition: Break complex queries into retrievable sub-queries.
"""

from typing import List
import json

def decompose_query(query: str, llm_fn) -> List[str]:
    """
    Use an LLM to break a complex query into sub-queries.
    
    Args:
        query: The original complex query
        llm_fn: Function that takes a prompt and returns LLM response
    
    Returns:
        List of simpler sub-queries
    """
    prompt = f"""Break this complex question into simpler sub-questions that 
can each be answered by searching a document collection independently.

Return ONLY a JSON array of strings. No explanation.

Complex question: {query}

Rules:
- Each sub-question should be self-contained and searchable
- 2-4 sub-questions maximum
- Each should retrieve different information needed to answer the original
- Do NOT include the synthesis step as a sub-question

JSON array:"""
    
    response = llm_fn(prompt)
    sub_queries = json.loads(response)
    return sub_queries


def retrieval_with_decomposition(
    query: str,
    retriever: ProductionRAGRetriever,
    llm_fn,
    final_k: int = 5
) -> List[Tuple[Document, float]]:
    """
    Decompose → Retrieve for each sub-query → Deduplicate → Rerank.
    """
    # Step 1: Decompose
    sub_queries = decompose_query(query, llm_fn)
    # Example output for "How does Q3 retention compare to Q2 by region?":
    # [
    #   "Q3 customer retention rates by region",
    #   "Q2 customer retention rates by region",
    #   "Customer retention trends quarter over quarter"
    # ]
    
    # Step 2: Retrieve for each sub-query
    all_candidates = {}  # doc_id → (Document, best_score)
    for sub_query in sub_queries:
        results = retriever.retrieve(sub_query, first_stage_k=20, final_k=10)
        for doc, score in results:
            if doc.id not in all_candidates or score > all_candidates[doc.id][1]:
                all_candidates[doc.id] = (doc, score)
    
    # Step 3: Deduplicate and sort by best score
    unique_results = sorted(
        all_candidates.values(), 
        key=lambda x: x[1], 
        reverse=True
    )
    
    return unique_results[:final_k]
```

### Strategy 2: HyDE (Hypothetical Document Embeddings)

**The insight:** Sometimes the question is a poor search query, but a hypothetical answer would be a great one.

"What causes intermittent latency spikes in our payment service?"

This question is abstract. But a hypothetical answer — "Intermittent latency spikes in payment services are commonly caused by garbage collection pauses, connection pool exhaustion, and upstream DNS resolution timeouts..." — contains the exact technical terms that real documents about this problem would contain.

```python
"""
HyDE: Hypothetical Document Embeddings.

Instead of embedding the QUESTION and searching, we:
1. Ask the LLM to generate a hypothetical answer
2. Embed the hypothetical answer
3. Search using THAT embedding

The hypothetical answer contains domain vocabulary that matches
real documents better than the question does.
"""

def hyde_retrieval(
    query: str,
    retriever,  # DenseRetriever
    llm_fn,
    top_k: int = 10
) -> List[Tuple[Document, float]]:
    """
    Generate hypothetical answer → embed → search.
    """
    # Step 1: Generate hypothetical document
    prompt = f"""Write a short, factual paragraph that would answer this question.
Write as if you're an expert writing documentation. Include specific technical 
details, terminology, and concrete information.

Question: {query}

Hypothetical answer:"""
    
    hypothetical_answer = llm_fn(prompt)
    
    # Step 2: Search using the hypothetical answer as the query
    # The hypothetical answer contains domain-specific terms that
    # embed closer to real documents than the question would
    results = retriever.search(hypothetical_answer, top_k=top_k)
    
    return results


# ─── STEP-BACK PROMPTING ──────────────────────────────────────────

def step_back_query(query: str, llm_fn) -> str:
    """
    Transform a specific query into a more general one that 
    retrieves broader but relevant context.
    
    Specific: "Why did server-12 crash at 3am on Tuesday?"
    Step-back: "What are common causes of server crashes and failure patterns?"
    
    The step-back query retrieves general knowledge that helps
    reason about the specific case.
    """
    prompt = f"""Given this specific question, generate a more general 
"step-back" question that would retrieve background knowledge helpful 
for answering the original.

Specific question: {query}
Step-back question:"""
    
    return llm_fn(prompt)
```

### When to Use Which Strategy

| Strategy | Best For | Cost | Latency |
|----------|----------|------|---------|
| Direct query | Simple factual questions | Low | Low |
| HyDE | Technical questions with jargon mismatch | +1 LLM call | +200-500ms |
| Decomposition | Complex multi-part questions | +1 LLM call + N retrievals | +500ms-2s |
| Step-back | Specific questions needing general context | +1 LLM call + 1 retrieval | +300-600ms |

**Production pattern:** Classify the query complexity first (simple → direct, complex → decompose, technical → HyDE), then route to the appropriate strategy.

---

## 5. Chunking Strategies — A Rigorous Comparison

Chunking is the most underrated component of RAG. Bad chunking destroys information before retrieval even begins.

### Strategy 1: Fixed-Size Chunking

```python
"""
Fixed-size chunking with token-aware boundaries.
"""

import tiktoken

def fixed_size_chunk(
    text: str,
    chunk_size: int = 512,      # tokens
    chunk_overlap: int = 128,   # tokens of overlap between chunks
    model: str = "gpt-4"
) -> List[str]:
    """
    Split text into fixed-size token chunks with overlap.
    
    Overlap ensures that information at chunk boundaries isn't lost.
    A sentence that spans the boundary exists in both chunks.
    """
    enc = tiktoken.encoding_for_model(model)
    tokens = enc.encode(text)
    
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)
        chunks.append(chunk_text)
        start += chunk_size - chunk_overlap  # Step by (size - overlap)
    
    return chunks

# Example:
# Text with 1500 tokens, chunk_size=512, overlap=128
# Chunk 1: tokens   0 - 511   (512 tokens)
# Chunk 2: tokens 384 - 895   (512 tokens, overlaps 128 with chunk 1)
# Chunk 3: tokens 768 - 1279  (512 tokens, overlaps 128 with chunk 2)
# Chunk 4: tokens 1152 - 1499 (348 tokens, last chunk may be smaller)
```

**Pros:** Simple, predictable, fast. Good baseline.
**Cons:** Splits semantic units. A paragraph about one concept gets cut in half. Tables get destroyed. Code blocks get split mid-function.

### Strategy 2: Semantic Chunking

```python
"""
Semantic Chunking: Split where meaning shifts, not at fixed intervals.

The idea: compute embeddings for consecutive sentences. When the 
similarity between adjacent sentences drops below a threshold,
that's a natural breakpoint — the topic is changing.
"""

import numpy as np
from typing import List
import re


def semantic_chunk(
    text: str,
    embedding_fn,
    similarity_threshold: float = 0.75,
    min_chunk_size: int = 100,   # characters
    max_chunk_size: int = 2000   # characters
) -> List[str]:
    """
    Split text at semantic boundaries.
    
    Algorithm:
    1. Split into sentences
    2. Embed each sentence
    3. Compute cosine similarity between adjacent sentences
    4. Split where similarity drops below threshold
    5. Merge very small chunks, split very large ones
    """
    # Step 1: Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if len(sentences) <= 1:
        return [text]
    
    # Step 2: Embed each sentence
    embeddings = embedding_fn(sentences)  # (n_sentences, embed_dim)
    
    # Normalize for cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-10)
    
    # Step 3: Compute similarities between adjacent sentences
    similarities = []
    for i in range(len(embeddings) - 1):
        sim = float(np.dot(embeddings[i], embeddings[i + 1]))
        similarities.append(sim)
    
    # Step 4: Find split points (where similarity drops)
    split_points = [0]  # Always start at the beginning
    for i, sim in enumerate(similarities):
        if sim < similarity_threshold:
            split_points.append(i + 1)
    split_points.append(len(sentences))  # Always end at the end
    
    # Step 5: Create chunks from split points
    chunks = []
    for i in range(len(split_points) - 1):
        start = split_points[i]
        end = split_points[i + 1]
        chunk = ' '.join(sentences[start:end])
        
        # Enforce size limits
        if len(chunk) < min_chunk_size and chunks:
            # Too small — merge with previous chunk
            chunks[-1] += ' ' + chunk
        elif len(chunk) > max_chunk_size:
            # Too large — fall back to fixed-size splitting
            sub_chunks = [chunk[j:j+max_chunk_size] 
                         for j in range(0, len(chunk), max_chunk_size)]
            chunks.extend(sub_chunks)
        else:
            chunks.append(chunk)
    
    return chunks
```

**Pros:** Preserves semantic units. Each chunk is about one coherent topic.
**Cons:** Requires an embedding model call per sentence (expensive for large corpora). Variable chunk sizes complicate batching. Threshold tuning needed per domain.

### Strategy 3: Parent-Child Chunking (Best for Production)

```python
"""
Parent-Child Chunking: The best of both worlds.

Small chunks → better retrieval precision (specific match)
Large chunks → better LLM context (full information)

Solution: Index SMALL chunks for retrieval, but when a small chunk matches,
send the PARENT (larger) chunk to the LLM.

Example:
  Parent chunk (800 tokens): Full section about database configuration
  Child chunks (200 tokens each):
    - Child 1: Connection pool settings
    - Child 2: Timeout configuration  ← This matches the query
    - Child 3: Replication setup
    - Child 4: Backup procedures
    
  Search matches Child 2, but LLM receives the full Parent chunk
  with complete context about database configuration.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class HierarchicalChunk:
    id: str
    content: str
    parent_id: Optional[str] = None
    parent_content: Optional[str] = None
    metadata: dict = field(default_factory=dict)


def create_parent_child_chunks(
    text: str,
    parent_size: int = 800,    # tokens
    child_size: int = 200,     # tokens
    child_overlap: int = 50,   # tokens
    model: str = "gpt-4"
) -> List[HierarchicalChunk]:
    """
    Create hierarchical chunks: large parents with small children.
    
    Children are indexed for retrieval.
    When a child matches, the parent is sent to the LLM.
    """
    enc = tiktoken.encoding_for_model(model)
    tokens = enc.encode(text)
    
    chunks = []
    parent_idx = 0
    parent_start = 0
    
    while parent_start < len(tokens):
        # Create parent chunk
        parent_end = min(parent_start + parent_size, len(tokens))
        parent_tokens = tokens[parent_start:parent_end]
        parent_text = enc.decode(parent_tokens)
        parent_id = f"parent_{parent_idx}"
        
        # Create child chunks within this parent
        child_start = 0
        child_idx = 0
        while child_start < len(parent_tokens):
            child_end = min(child_start + child_size, len(parent_tokens))
            child_tokens = parent_tokens[child_start:child_end]
            child_text = enc.decode(child_tokens)
            
            chunks.append(HierarchicalChunk(
                id=f"{parent_id}_child_{child_idx}",
                content=child_text,          # Small: for embedding & retrieval
                parent_id=parent_id,
                parent_content=parent_text,  # Large: for LLM context
                metadata={"parent_idx": parent_idx, "child_idx": child_idx}
            ))
            
            child_start += child_size - child_overlap
            child_idx += 1
        
        parent_start += parent_size
        parent_idx += 1
    
    return chunks


class ParentChildRetriever:
    """
    Retriever that searches children but returns parents.
    """
    
    def __init__(self, embedding_fn):
        self.embedding_fn = embedding_fn
        self.chunks: List[HierarchicalChunk] = []
        self.child_embeddings: np.ndarray = None
    
    def index(self, chunks: List[HierarchicalChunk]):
        self.chunks = chunks
        # Embed the CHILD content (small, specific)
        texts = [c.content for c in chunks]
        self.child_embeddings = self.embedding_fn(texts)
        norms = np.linalg.norm(self.child_embeddings, axis=1, keepdims=True)
        self.child_embeddings = self.child_embeddings / (norms + 1e-10)
    
    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        """
        Search children, return deduplicated parents.
        """
        query_emb = self.embedding_fn([query])
        query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        
        similarities = (self.child_embeddings @ query_emb.T).flatten()
        top_indices = np.argsort(similarities)[::-1]
        
        # Deduplicate by parent — don't send the same parent twice
        seen_parents = set()
        parent_contents = []
        
        for idx in top_indices:
            chunk = self.chunks[idx]
            if chunk.parent_id not in seen_parents:
                seen_parents.add(chunk.parent_id)
                parent_contents.append(chunk.parent_content)
                if len(parent_contents) >= top_k:
                    break
        
        return parent_contents
```

### Strategy 4: Document-Aware Chunking

```python
"""
Document-Aware Chunking: Respect the document's own structure.

Don't split tables, code blocks, or logical sections.
Use headers, blank lines, and structural markers as natural boundaries.
"""

def document_aware_chunk(
    text: str,
    max_chunk_size: int = 1500,  # characters
) -> List[dict]:
    """
    Split on document structure: headers, blank lines, and markers.
    Never split tables or code blocks.
    """
    # Split on structural boundaries
    sections = re.split(
        r'\n(?=#{1,3}\s)|'    # Markdown headers
        r'\n{2,}|'             # Double newlines (paragraph boundaries)
        r'\n(?=\|.*\|)|'      # Table starts
        r'\n(?=```)',          # Code block starts
        text
    )
    
    chunks = []
    current_chunk = ""
    current_header = ""
    
    for section in sections:
        section = section.strip()
        if not section:
            continue
        
        # Track the most recent header for context
        header_match = re.match(r'^(#{1,3})\s+(.+)', section)
        if header_match:
            current_header = section
        
        # If adding this section would exceed max size, start new chunk
        if len(current_chunk) + len(section) > max_chunk_size:
            if current_chunk:
                chunks.append({
                    "content": current_chunk.strip(),
                    "header": current_header
                })
            current_chunk = section
        else:
            current_chunk += "\n\n" + section if current_chunk else section
    
    # Don't forget the last chunk
    if current_chunk:
        chunks.append({
            "content": current_chunk.strip(),
            "header": current_header
        })
    
    return chunks
```

### Comparison Summary

| Strategy | Retrieval Precision | LLM Context Quality | Cost | Best For |
|----------|-------------------|-------------------|------|----------|
| Fixed-size | Medium | Low (split context) | Lowest | General, large corpora |
| Semantic | High | Medium | Expensive (embedding per sentence) | Research, accuracy-critical |
| Parent-child | High | High (full context) | Medium | Production systems |
| Document-aware | Medium-High | High | Low | Structured documents |

**Recommendation for production:** Start with document-aware chunking to respect structure, then apply parent-child on top for the retrieval/context split. This gives you structural integrity AND precision.

---

## 6. Multi-Index Routing

```python
"""
Multi-Index Routing: Different content types need different 
indexes and different embedding models.

Code doesn't embed well with a model trained on prose.
Tables need different chunking than paragraphs.
Conversations need different retrieval than documentation.
"""

from enum import Enum
from typing import Dict


class ContentType(Enum):
    DOCUMENTATION = "documentation"
    CODE = "code"
    CONVERSATION = "conversation"
    TABULAR = "tabular"


class MultiIndexRouter:
    """
    Routes queries to the appropriate index based on content type.
    
    Architecture:
      Query → Classifier → Route to correct index → Retrieve → Merge
    """
    
    def __init__(self, indexes: Dict[ContentType, ProductionRAGRetriever], llm_fn):
        self.indexes = indexes
        self.llm_fn = llm_fn
    
    def classify_query(self, query: str) -> List[ContentType]:
        """
        Determine which indexes to search based on query intent.
        """
        prompt = f"""Classify this query into content types it needs.
Return a JSON array from: ["documentation", "code", "conversation", "tabular"]

Query: {query}
JSON array:"""
        
        response = self.llm_fn(prompt)
        types = json.loads(response)
        return [ContentType(t) for t in types]
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        """
        Route query to relevant indexes, merge results.
        """
        target_types = self.classify_query(query)
        
        all_results = []
        for content_type in target_types:
            if content_type in self.indexes:
                results = self.indexes[content_type].retrieve(query, final_k=top_k)
                all_results.append(results)
        
        if len(all_results) > 1:
            return reciprocal_rank_fusion(all_results, top_k=top_k)
        elif all_results:
            return all_results[0]
        return []
```

---

## 7. Metadata Filtering

```python
"""
Metadata Filtering: Attach structured metadata to chunks, 
then filter BEFORE or DURING vector search.

This dramatically reduces noise for scoped queries.

"What was our retention rate last quarter?" should only search
Q3 2025 reports — not the entire document corpus.
"""

@dataclass
class ChunkWithMetadata:
    id: str
    content: str
    embedding: np.ndarray
    metadata: dict
    # metadata example:
    # {
    #   "source": "quarterly_report",
    #   "date": "2025-09-30",
    #   "quarter": "Q3_2025",
    #   "department": "customer_success",
    #   "doc_type": "report",
    #   "author": "jane.smith"
    # }


def extract_filters_from_query(query: str, llm_fn) -> dict:
    """
    Use LLM to extract metadata filters from natural language query.
    
    "What was our retention rate last quarter?" →
    {"quarter": "Q3_2025", "doc_type": "report"}
    """
    prompt = f"""Extract metadata filters from this query.
Available filters: source, date, quarter, department, doc_type, author.
Return a JSON object with only the relevant filters. If no filters 
are clearly implied, return empty object {{}}.

Query: {query}
Current date: 2026-05-21
JSON:"""
    
    response = llm_fn(prompt)
    return json.loads(response)


def filtered_search(
    query: str,
    chunks: List[ChunkWithMetadata],
    embedding_fn,
    filters: dict,
    top_k: int = 10
) -> List[Tuple[ChunkWithMetadata, float]]:
    """
    Pre-filter chunks by metadata, then search within filtered set.
    
    This is MUCH more effective than searching everything and 
    hoping the relevant documents rank highest.
    """
    # Step 1: Apply metadata filters
    filtered = chunks
    for key, value in filters.items():
        filtered = [c for c in filtered if c.metadata.get(key) == value]
    
    if not filtered:
        # No documents match filters — fall back to unfiltered search
        filtered = chunks
    
    # Step 2: Vector search within filtered set
    query_emb = embedding_fn([query])
    query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-10)
    
    doc_embeddings = np.array([c.embedding for c in filtered])
    norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    doc_embeddings = doc_embeddings / (norms + 1e-10)
    
    similarities = (doc_embeddings @ query_emb.T).flatten()
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    return [(filtered[i], float(similarities[i])) for i in top_indices]
```

---

# Part 2 — GraphRAG & Knowledge Graphs

---

## 8. What Vector RAG Can't Do (And Why It Matters)

Consider these queries your users might ask:

**Query 1:** "Which suppliers are connected to companies that had quality issues last quarter?"

Vector RAG approach: Embed the query → search → get chunks mentioning "suppliers" and "quality issues" separately. But no single chunk contains the full supplier → company → quality issue chain. The answer requires *traversing relationships across multiple documents.*

**Query 2:** "What are the main themes across all our customer feedback this year?"

Vector RAG approach: Search for "customer feedback themes"... but you're asking about the ENTIRE corpus, not a specific document. You need a global summary, not a local chunk retrieval.

**Query 3:** "How is the engineering team connected to the recent billing outage?"

This requires: engineering team members → their recent commits → systems affected → billing system dependency → outage timeline. Five hops across different document types.

**Vector RAG is fundamentally a similarity search tool.** It finds text chunks that are similar to your query. It cannot:
- Traverse relationships between entities
- Reason about connections that span multiple documents
- Provide global summaries over entire corpora
- Answer multi-hop questions where the reasoning path crosses chunk boundaries

**GraphRAG solves this by building a knowledge graph first, then combining graph traversal with vector retrieval.**

---

## 9. Knowledge Graph Fundamentals

### The Triple: Subject → Predicate → Object

Everything in a knowledge graph is represented as triples:

```
(Acme Corp)  ──[supplies_to]──▶  (TechStart Inc)
(TechStart Inc)  ──[reported]──▶  (Quality Issue #412)
(Quality Issue #412)  ──[affected]──▶  (Widget Component)
(Jane Smith)  ──[works_at]──▶  (Acme Corp)
(Jane Smith)  ──[role]──▶  (Account Manager)
```

Now the query "Which suppliers are connected to companies with quality issues?" becomes a graph traversal:

```
Find: (Supplier) ──[supplies_to]──▶ (Company) ──[reported]──▶ (Quality Issue)
Result: Acme Corp → TechStart Inc → Quality Issue #412
```

### Nodes, Edges, Properties

```python
"""
Knowledge Graph data structures.
"""

@dataclass
class Entity:
    """A node in the knowledge graph."""
    id: str
    name: str
    entity_type: str           # "person", "company", "product", "event"
    properties: dict           # Arbitrary key-value pairs
    description: str = ""      # LLM-generated description
    
    # Example:
    # Entity(
    #   id="ent_001",
    #   name="Acme Corp",
    #   entity_type="company",
    #   properties={"industry": "manufacturing", "founded": 2015},
    #   description="A manufacturing company that supplies electronic components"
    # )


@dataclass 
class Relationship:
    """An edge in the knowledge graph."""
    source_id: str             # Entity ID
    target_id: str             # Entity ID
    relationship_type: str     # "supplies_to", "works_at", "caused_by"
    properties: dict           # Arbitrary key-value pairs
    weight: float = 1.0        # Strength of relationship
    description: str = ""      # LLM-generated description
    
    # Example:
    # Relationship(
    #   source_id="ent_001",
    #   target_id="ent_002",
    #   relationship_type="supplies_to",
    #   properties={"since": "2020", "contract_value": "$2M"},
    #   description="Acme Corp has been supplying electronic components 
    #                to TechStart Inc since 2020"
    # )


@dataclass
class KnowledgeGraph:
    """Simple knowledge graph implementation."""
    entities: Dict[str, Entity]
    relationships: List[Relationship]
    
    def get_neighbors(self, entity_id: str, rel_type: str = None) -> List[Entity]:
        """Get all entities connected to a given entity."""
        neighbors = []
        for rel in self.relationships:
            if rel.source_id == entity_id:
                if rel_type is None or rel.relationship_type == rel_type:
                    if rel.target_id in self.entities:
                        neighbors.append(self.entities[rel.target_id])
            elif rel.target_id == entity_id:
                if rel_type is None or rel.relationship_type == rel_type:
                    if rel.source_id in self.entities:
                        neighbors.append(self.entities[rel.source_id])
        return neighbors
    
    def traverse(
        self, 
        start_id: str, 
        path_pattern: List[str],  # e.g., ["supplies_to", "reported"]
        max_depth: int = 3
    ) -> List[List[Entity]]:
        """
        Traverse the graph following a relationship pattern.
        Returns all paths matching the pattern.
        """
        if not path_pattern:
            return [[self.entities[start_id]]]
        
        results = []
        current_rel = path_pattern[0]
        remaining_pattern = path_pattern[1:]
        
        neighbors = self.get_neighbors(start_id, current_rel)
        for neighbor in neighbors:
            sub_paths = self.traverse(neighbor.id, remaining_pattern, max_depth - 1)
            for path in sub_paths:
                results.append([self.entities[start_id]] + path)
        
        return results
```

---

## 10. Microsoft GraphRAG Architecture — End to End

### The Complete Pipeline

```
                    ┌─────────────────────────────────┐
                    │  RAW DOCUMENTS                   │
                    │  (reports, emails, docs, code)   │
                    └──────────┬──────────────────────┘
                               │
                    ┌──────────▼──────────────────────┐
                    │  STEP 1: Chunk documents         │
                    │  (same chunking as vector RAG)   │
                    └──────────┬──────────────────────┘
                               │
                    ┌──────────▼──────────────────────┐
                    │  STEP 2: LLM extracts entities   │
                    │  and relationships from chunks   │
                    │  "Who/what is mentioned? How     │
                    │   are they related?"              │
                    └──────────┬──────────────────────┘
                               │
                    ┌──────────▼──────────────────────┐
                    │  STEP 3: Build knowledge graph   │
                    │  Deduplicate entities             │
                    │  Resolve aliases                  │
                    │  Merge relationships              │
                    └──────────┬──────────────────────┘
                               │
                    ┌──────────▼──────────────────────┐
                    │  STEP 4: Community detection     │
                    │  (Leiden algorithm)               │
                    │  Find clusters of related         │
                    │  entities                         │
                    └──────────┬──────────────────────┘
                               │
                    ┌──────────▼──────────────────────┐
                    │  STEP 5: Generate summaries       │
                    │  LLM writes a summary for each   │
                    │  community at each hierarchy      │
                    │  level                            │
                    └──────────┬──────────────────────┘
                               │
                    ┌──────────▼──────────────────────┐
                    │  QUERY TIME                      │
                    │  Local search: entity → neighbors │
                    │  Global search: community maps    │
                    └─────────────────────────────────┘
```

### Step 2: Entity and Relationship Extraction

```python
"""
Entity and Relationship Extraction using LLMs.
This is the core of GraphRAG — converting unstructured text
into structured knowledge.
"""

import json
from typing import Tuple


EXTRACTION_PROMPT = """You are an expert at extracting structured knowledge 
from text. Extract ALL entities and relationships from the following text.

For each ENTITY, provide:
- name: The entity's canonical name
- type: One of [person, organization, product, technology, event, location, concept]
- description: A brief description based on the text

For each RELATIONSHIP, provide:
- source: Source entity name (must match an extracted entity)
- target: Target entity name (must match an extracted entity)
- type: The relationship type (e.g., "works_at", "developed_by", "caused_by", "uses")
- description: A brief description of the relationship

Return JSON with two arrays: "entities" and "relationships".

Text to analyze:
---
{text}
---

JSON:"""


def extract_entities_and_relationships(
    text: str,
    llm_fn
) -> Tuple[List[Entity], List[Relationship]]:
    """
    Use LLM to extract structured knowledge from a text chunk.
    """
    prompt = EXTRACTION_PROMPT.format(text=text)
    response = llm_fn(prompt)
    
    # Parse the JSON response
    data = json.loads(response)
    
    entities = []
    for e in data.get("entities", []):
        entities.append(Entity(
            id=f"ent_{hash(e['name']) % 10000:04d}",
            name=e["name"],
            entity_type=e["type"],
            properties={},
            description=e.get("description", "")
        ))
    
    relationships = []
    # Build name → id lookup
    name_to_id = {e.name: e.id for e in entities}
    
    for r in data.get("relationships", []):
        source_id = name_to_id.get(r["source"])
        target_id = name_to_id.get(r["target"])
        if source_id and target_id:
            relationships.append(Relationship(
                source_id=source_id,
                target_id=target_id,
                relationship_type=r["type"],
                properties={},
                description=r.get("description", "")
            ))
    
    return entities, relationships


def build_graph_from_documents(
    documents: List[Document],
    llm_fn
) -> KnowledgeGraph:
    """
    Process all documents to build a complete knowledge graph.
    
    Key challenge: Entity deduplication across chunks.
    "John Smith", "J. Smith", "the CTO" might all be the same person.
    """
    all_entities = {}  # name_normalized → Entity
    all_relationships = []
    
    for doc in documents:
        entities, relationships = extract_entities_and_relationships(
            doc.content, llm_fn
        )
        
        # Deduplicate entities (simple: normalize names)
        # In production, use embedding similarity for fuzzy matching
        for entity in entities:
            normalized = entity.name.lower().strip()
            if normalized not in all_entities:
                all_entities[normalized] = entity
            else:
                # Merge descriptions
                existing = all_entities[normalized]
                if entity.description and entity.description not in existing.description:
                    existing.description += " " + entity.description
        
        # Remap relationship IDs to deduplicated entities
        name_to_deduped = {
            e.name: all_entities[e.name.lower().strip()].id 
            for e in entities 
            if e.name.lower().strip() in all_entities
        }
        
        for rel in relationships:
            # Find the original entity names to remap
            for e in entities:
                if e.id == rel.source_id:
                    rel.source_id = name_to_deduped.get(e.name, rel.source_id)
                if e.id == rel.target_id:
                    rel.target_id = name_to_deduped.get(e.name, rel.target_id)
            all_relationships.append(rel)
    
    return KnowledgeGraph(
        entities={e.id: e for e in all_entities.values()},
        relationships=all_relationships
    )
```

### Step 4: Community Detection

```python
"""
Community Detection: Find clusters of closely related entities.

The Leiden algorithm groups entities that are densely connected.
These communities become the basis for "global search" — answering
questions about themes and patterns across the entire corpus.
"""

# In production, use: pip install leidenalg igraph
import igraph as ig
import leidenalg


def detect_communities(
    graph: KnowledgeGraph,
    resolution: float = 1.0  # Higher = more, smaller communities
) -> Dict[int, List[Entity]]:
    """
    Run Leiden community detection on the knowledge graph.
    
    Returns: community_id → list of entities in that community
    """
    # Build igraph from our knowledge graph
    entity_ids = list(graph.entities.keys())
    id_to_idx = {eid: i for i, eid in enumerate(entity_ids)}
    
    g = ig.Graph(directed=False)
    g.add_vertices(len(entity_ids))
    
    edges = []
    for rel in graph.relationships:
        if rel.source_id in id_to_idx and rel.target_id in id_to_idx:
            edges.append((id_to_idx[rel.source_id], id_to_idx[rel.target_id]))
    g.add_edges(edges)
    
    # Run Leiden algorithm
    partition = leidenalg.find_partition(
        g, 
        leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=resolution
    )
    
    # Group entities by community
    communities = {}
    for idx, community_id in enumerate(partition.membership):
        entity_id = entity_ids[idx]
        entity = graph.entities[entity_id]
        
        if community_id not in communities:
            communities[community_id] = []
        communities[community_id].append(entity)
    
    return communities


def generate_community_summaries(
    communities: Dict[int, List[Entity]],
    graph: KnowledgeGraph,
    llm_fn
) -> Dict[int, str]:
    """
    Generate an LLM summary for each community.
    
    These summaries are used for "global search" — answering
    broad questions about themes and patterns.
    """
    summaries = {}
    
    for community_id, entities in communities.items():
        # Collect entity descriptions and their relationships
        entity_names = [e.name for e in entities]
        entity_descriptions = [
            f"- {e.name} ({e.entity_type}): {e.description}"
            for e in entities if e.description
        ]
        
        # Find relationships within this community
        entity_ids = {e.id for e in entities}
        internal_rels = [
            r for r in graph.relationships
            if r.source_id in entity_ids and r.target_id in entity_ids
        ]
        rel_descriptions = [
            f"- {graph.entities[r.source_id].name} → "
            f"[{r.relationship_type}] → "
            f"{graph.entities[r.target_id].name}: {r.description}"
            for r in internal_rels
            if r.source_id in graph.entities and r.target_id in graph.entities
        ]
        
        prompt = f"""Summarize this group of related entities and their relationships.
Describe the main themes, key players, and important connections.
Write 2-3 paragraphs.

Entities:
{chr(10).join(entity_descriptions)}

Relationships:
{chr(10).join(rel_descriptions)}

Summary:"""
        
        summaries[community_id] = llm_fn(prompt)
    
    return summaries
```

### Query Time: Local vs Global Search

```python
"""
GraphRAG Query Engine: Local and Global search modes.
"""

class GraphRAGQueryEngine:
    """
    Two search modes:
    
    LOCAL: Start from specific entities, traverse nearby relationships.
    "What does Jane Smith work on?" → Find Jane → traverse her connections.
    
    GLOBAL: Search across community summaries.
    "What are the main themes in our technical debt?" → Search all 
    community summaries for tech-debt-related themes.
    """
    
    def __init__(
        self,
        graph: KnowledgeGraph,
        communities: Dict[int, List[Entity]],
        community_summaries: Dict[int, str],
        embedding_fn,
        llm_fn
    ):
        self.graph = graph
        self.communities = communities
        self.summaries = community_summaries
        self.embedding_fn = embedding_fn
        self.llm_fn = llm_fn
        
        # Embed entity descriptions for local search
        self.entity_list = list(graph.entities.values())
        entity_texts = [
            f"{e.name} ({e.entity_type}): {e.description}" 
            for e in self.entity_list
        ]
        self.entity_embeddings = embedding_fn(entity_texts)
        
        # Embed community summaries for global search
        self.summary_list = list(community_summaries.items())
        summary_texts = [s for _, s in self.summary_list]
        self.summary_embeddings = embedding_fn(summary_texts)
    
    def local_search(self, query: str, top_k_entities: int = 3, 
                     traversal_depth: int = 2) -> str:
        """
        LOCAL SEARCH: Find relevant entities → traverse neighbors → 
        collect context → generate answer.
        
        Best for: Specific questions about particular entities.
        """
        # Step 1: Find most relevant entities by embedding similarity
        query_emb = self.embedding_fn([query])
        
        norms = np.linalg.norm(self.entity_embeddings, axis=1, keepdims=True)
        normed = self.entity_embeddings / (norms + 1e-10)
        query_normed = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        
        similarities = (normed @ query_normed.T).flatten()
        top_indices = np.argsort(similarities)[::-1][:top_k_entities]
        
        seed_entities = [self.entity_list[i] for i in top_indices]
        
        # Step 2: Traverse graph from seed entities
        context_parts = []
        visited = set()
        
        for entity in seed_entities:
            self._collect_context(
                entity, context_parts, visited, 
                depth=0, max_depth=traversal_depth
            )
        
        # Step 3: Generate answer using collected context
        context = "\n".join(context_parts)
        
        answer_prompt = f"""Answer this question using ONLY the knowledge 
graph context below. If the context doesn't contain enough information, 
say so.

Knowledge Graph Context:
{context}

Question: {query}
Answer:"""
        
        return self.llm_fn(answer_prompt)
    
    def _collect_context(self, entity, context_parts, visited, 
                         depth, max_depth):
        """Recursively collect entity and relationship info."""
        if entity.id in visited or depth > max_depth:
            return
        visited.add(entity.id)
        
        context_parts.append(
            f"Entity: {entity.name} ({entity.entity_type}) — {entity.description}"
        )
        
        # Get relationships
        for rel in self.graph.relationships:
            if rel.source_id == entity.id and rel.target_id in self.graph.entities:
                target = self.graph.entities[rel.target_id]
                context_parts.append(
                    f"  → [{rel.relationship_type}] → {target.name}: "
                    f"{rel.description}"
                )
                # Recurse into neighbors
                self._collect_context(
                    target, context_parts, visited, depth + 1, max_depth
                )
    
    def global_search(self, query: str, top_k_communities: int = 5) -> str:
        """
        GLOBAL SEARCH: Search across community summaries to answer
        broad, thematic questions about the entire corpus.
        
        Best for: "What are the main themes...", "How is X connected 
        to the broader picture...", summary/analysis questions.
        """
        # Find most relevant community summaries
        query_emb = self.embedding_fn([query])
        
        norms = np.linalg.norm(self.summary_embeddings, axis=1, keepdims=True)
        normed = self.summary_embeddings / (norms + 1e-10)
        query_normed = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        
        similarities = (normed @ query_normed.T).flatten()
        top_indices = np.argsort(similarities)[::-1][:top_k_communities]
        
        relevant_summaries = [self.summary_list[i][1] for i in top_indices]
        
        context = "\n\n---\n\n".join(relevant_summaries)
        
        answer_prompt = f"""Based on these thematic summaries of different 
groups in the knowledge base, answer the following question.
Synthesize information across multiple groups if needed.

Community Summaries:
{context}

Question: {query}
Answer:"""
        
        return self.llm_fn(answer_prompt)
```

---

## 11. Neo4j + LLM Integration

```python
"""
Neo4j Integration: Production-grade knowledge graph storage.

Neo4j stores the graph persistently, provides Cypher query language,
and handles complex traversals efficiently.

The LLM generates Cypher queries from natural language.
"""

from neo4j import GraphDatabase


class Neo4jGraphStore:
    """
    Store and query knowledge graphs using Neo4j.
    """
    
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        self.driver.close()
    
    def insert_entity(self, entity: Entity):
        """Create a node in Neo4j."""
        with self.driver.session() as session:
            session.run(
                f"""
                MERGE (e:{entity.entity_type} {{id: $id}})
                SET e.name = $name, 
                    e.description = $description,
                    e += $properties
                """,
                id=entity.id,
                name=entity.name,
                description=entity.description,
                properties=entity.properties
            )
    
    def insert_relationship(self, rel: Relationship, graph: KnowledgeGraph):
        """Create an edge in Neo4j."""
        source = graph.entities.get(rel.source_id)
        target = graph.entities.get(rel.target_id)
        if not source or not target:
            return
        
        with self.driver.session() as session:
            session.run(
                f"""
                MATCH (a {{id: $source_id}})
                MATCH (b {{id: $target_id}})
                MERGE (a)-[r:{rel.relationship_type}]->(b)
                SET r.description = $description,
                    r += $properties
                """,
                source_id=rel.source_id,
                target_id=rel.target_id,
                description=rel.description,
                properties=rel.properties
            )
    
    def natural_language_query(self, question: str, llm_fn) -> str:
        """
        Convert natural language → Cypher → execute → return results.
        
        This is the magic of Neo4j + LLM: users ask in plain English,
        the LLM translates to Cypher, Neo4j executes.
        """
        # Step 1: Get the graph schema for context
        schema = self._get_schema()
        
        # Step 2: LLM generates Cypher
        prompt = f"""You are a Neo4j Cypher expert. Convert this natural 
language question into a Cypher query.

Graph schema:
{schema}

Rules:
- Return ONLY the Cypher query, no explanation
- Use MATCH patterns for traversal
- Include RETURN clause with clear aliases
- Limit results to 20

Question: {question}
Cypher:"""
        
        cypher = llm_fn(prompt).strip()
        
        # Step 3: Execute Cypher
        with self.driver.session() as session:
            result = session.run(cypher)
            records = [dict(record) for record in result]
        
        # Step 4: LLM formats results into natural language
        format_prompt = f"""Format these database results into a clear 
natural language answer to the question.

Question: {question}
Results: {json.dumps(records, default=str)}
Answer:"""
        
        return llm_fn(format_prompt)
    
    def _get_schema(self) -> str:
        """Get the graph schema (node labels, relationship types)."""
        with self.driver.session() as session:
            # Get node labels and their properties
            labels_result = session.run(
                "CALL db.schema.nodeTypeProperties()"
            )
            
            schema_parts = ["Node types and properties:"]
            for record in labels_result:
                schema_parts.append(
                    f"  :{record['nodeType']} has {record['propertyName']} "
                    f"({record['propertyTypes']})"
                )
            
            # Get relationship types
            rels_result = session.run(
                "CALL db.schema.relTypeProperties()"
            )
            schema_parts.append("\nRelationship types:")
            for record in rels_result:
                schema_parts.append(f"  :{record['relType']}")
            
            return "\n".join(schema_parts)


# ─── EXAMPLE CYPHER QUERIES ──────────────────────────────────────

# The LLM would generate queries like these:

EXAMPLE_QUERIES = """
-- "Who does Jane Smith work with?"
MATCH (p:person {name: 'Jane Smith'})-[:works_with]->(colleague:person)
RETURN colleague.name, colleague.role

-- "Which suppliers connect to companies with quality issues?"
MATCH (s:organization)-[:supplies_to]->(c:organization)-[:reported]->(qi:event)
WHERE qi.entity_type = 'quality_issue'
RETURN s.name AS supplier, c.name AS company, qi.description AS issue

-- "What is the shortest path between Engineering and the billing outage?"
MATCH path = shortestPath(
  (a:organization {name: 'Engineering'})-[*..6]-(b:event {name: 'Billing Outage'})
)
RETURN path

-- "Which communities have the most cross-team dependencies?"
MATCH (t1:team)-[r:depends_on]->(t2:team)
WHERE t1 <> t2
RETURN t1.name, t2.name, count(r) AS dependency_count
ORDER BY dependency_count DESC
LIMIT 10
"""
```

---

## 13. When to Use What: Decision Framework

```
START
  │
  ├─ Is this a single-hop factual question?
  │   ("What is X?", "Define Y", "When did Z happen?")
  │   └─▶ VECTOR RAG is sufficient. Fast, cheap, effective.
  │
  ├─ Does it require relationships between entities?
  │   ("How is X connected to Y?", "Which A are linked to B?")
  │   └─▶ GRAPHRAG LOCAL SEARCH. Find entities, traverse graph.
  │
  ├─ Does it need a global view of the entire corpus?
  │   ("What are the main themes?", "Summarize all X across Y")
  │   └─▶ GRAPHRAG GLOBAL SEARCH. Use community summaries.
  │
  ├─ Does it require multi-hop reasoning?
  │   ("Who supplies companies that had issues affecting product Z?")
  │   └─▶ GRAPHRAG with multi-hop traversal. Vector RAG will fail.
  │
  └─ Is it a mix of factual + relational?
      ("Tell me about X and how it relates to our Q3 goals")
      └─▶ HYBRID: Vector RAG for factual content + GraphRAG for 
          relationship context. Merge both into the LLM prompt.
```

---

# Part 3 — RAG Evaluation & Hardening

---

## 14. The RAG Failure Mode Taxonomy

Every RAG failure fits one of these five categories. Knowing which category lets you fix the RIGHT component.

```python
"""
RAG Failure Mode Taxonomy.

When your RAG pipeline gives a bad answer, diagnose which component failed:
"""

FAILURE_MODES = {
    "retrieval_failure": {
        "description": "Relevant information exists in the knowledge base "
                       "but wasn't retrieved.",
        "symptoms": [
            "Answer says 'I don't have information about...' but the info exists",
            "Retrieved chunks are topically related but don't contain the answer",
        ],
        "root_causes": [
            "Poor embedding quality for this domain",
            "Chunking split the relevant information across boundaries",
            "Query-document vocabulary mismatch (user says 'car', docs say 'vehicle')",
            "No BM25 fallback for exact-match terms",
        ],
        "fixes": [
            "Add hybrid search (BM25 + dense)",
            "Try different embedding models",
            "Improve chunking (semantic or parent-child)",
            "Add query expansion / HyDE",
        ]
    },
    
    "context_poisoning": {
        "description": "Irrelevant or contradictory context was retrieved, "
                       "misleading the LLM.",
        "symptoms": [
            "Answer is confident but wrong",
            "Answer mixes information from unrelated topics",
            "Answer contradicts the ground truth despite correct docs existing",
        ],
        "root_causes": [
            "Too many chunks retrieved (dilutes relevant context with noise)",
            "No reranking stage (relevant docs ranked below irrelevant ones)",
            "Stale or outdated documents mixed with current ones",
            "No metadata filtering (searching all docs instead of scoped subset)",
        ],
        "fixes": [
            "Add cross-encoder reranking",
            "Reduce k (retrieve fewer, more relevant chunks)",
            "Add metadata filtering (date, source, category)",
            "Implement freshness scoring",
        ]
    },
    
    "synthesis_failure": {
        "description": "Correct context was retrieved but the LLM "
                       "hallucinated, misinterpreted, or ignored it.",
        "symptoms": [
            "Retrieved chunks contain the answer but the response is wrong",
            "LLM adds information not present in the context",
            "LLM contradicts the retrieved information",
            "LLM picks up on an irrelevant detail and ignores the key info",
        ],
        "root_causes": [
            "LLM's parametric knowledge overrides retrieved context",
            "Context too long — relevant info lost in the middle",
            "Poor prompt design (doesn't instruct faithful use of context)",
            "Ambiguous context that the LLM misinterprets",
        ],
        "fixes": [
            "Improve system prompt: 'Answer ONLY from the provided context'",
            "Place most relevant chunk first (attention is strongest at start)",
            "Reduce context length — fewer, better chunks beat more, worse ones",
            "Use a model with stronger instruction following",
        ]
    },
    
    "stale_data": {
        "description": "Retrieved information is outdated but presented as current.",
        "symptoms": [
            "Answer was correct last month but not today",
            "Answer references old policies, prices, or team structures",
        ],
        "root_causes": [
            "No freshness metadata on documents",
            "Index not refreshed after document updates",
            "No mechanism to mark documents as superseded",
        ],
        "fixes": [
            "Add date metadata to all chunks",
            "Implement incremental indexing (re-embed when docs change)",
            "Add freshness decay to relevance scoring",
            "Mark outdated documents as archived (filter out in retrieval)",
        ]
    },
    
    "missing_context": {
        "description": "The question requires information not in the knowledge base.",
        "symptoms": [
            "Answer is a hallucination (sounds plausible but no source)",
            "Answer correctly says 'this information is not available'",
        ],
        "root_causes": [
            "Knowledge base gaps — the relevant document was never ingested",
            "Information exists only in people's heads, not in documents",
            "Question requires reasoning that no single document supports",
        ],
        "fixes": [
            "Identify knowledge gaps through failed query analysis",
            "Implement 'I don't know' detection (low retrieval scores → abstain)",
            "Expand knowledge base based on common unanswered queries",
            "Use GraphRAG for questions needing multi-document reasoning",
        ]
    }
}
```

---

## 15. Evaluation Metrics That Actually Matter

```python
"""
RAG Evaluation Metrics — implemented from scratch for understanding.
"""


def faithfulness_score(
    answer: str,
    context: str,
    llm_fn
) -> float:
    """
    FAITHFULNESS: Is the answer grounded in the retrieved context?
    Detects hallucination.
    
    Score: 0.0 (completely hallucinated) to 1.0 (fully grounded)
    
    Method: Extract claims from the answer, then verify each claim
    against the context.
    """
    # Step 1: Extract individual claims from the answer
    extract_prompt = f"""Extract every factual claim from this answer as 
a JSON array of strings. Each claim should be a single, verifiable statement.

Answer: {answer}
JSON array of claims:"""
    
    claims = json.loads(llm_fn(extract_prompt))
    
    if not claims:
        return 1.0  # No claims = nothing to hallucinate
    
    # Step 2: Verify each claim against the context
    supported = 0
    for claim in claims:
        verify_prompt = f"""Is this claim supported by the provided context?
Answer ONLY "yes" or "no".

Context: {context}
Claim: {claim}
Supported:"""
        
        verdict = llm_fn(verify_prompt).strip().lower()
        if verdict == "yes":
            supported += 1
    
    return supported / len(claims)


def answer_relevance_score(
    question: str,
    answer: str,
    llm_fn
) -> float:
    """
    ANSWER RELEVANCE: Does the answer actually address the question?
    
    Method: Generate questions that the answer would address,
    then measure similarity to the original question.
    
    If the answer is about something different from what was asked,
    the generated questions won't match the original.
    """
    # Generate 3 questions that the answer would address
    gen_prompt = f"""Generate 3 different questions that this answer 
would be a good response to. Return as JSON array.

Answer: {answer}
JSON array:"""
    
    generated_questions = json.loads(llm_fn(gen_prompt))
    
    # Compare generated questions to original question
    # using a simpler LLM-based similarity check
    similarities = []
    for gen_q in generated_questions:
        sim_prompt = f"""Rate the semantic similarity between these two 
questions on a scale of 0.0 to 1.0. Return ONLY the number.

Question 1: {question}
Question 2: {gen_q}
Similarity:"""
        
        score = float(llm_fn(sim_prompt).strip())
        similarities.append(score)
    
    return sum(similarities) / len(similarities) if similarities else 0.0


def context_relevance_score(
    question: str,
    retrieved_chunks: List[str],
    llm_fn
) -> float:
    """
    CONTEXT RELEVANCE: Are the retrieved chunks relevant to the question?
    Detects retrieval failure.
    
    Low score = retrieval is returning noise.
    """
    relevant_count = 0
    
    for chunk in retrieved_chunks:
        relevance_prompt = f"""Is this document chunk relevant to answering 
the question? Answer ONLY "relevant" or "irrelevant".

Question: {question}
Chunk: {chunk[:500]}
Verdict:"""
        
        verdict = llm_fn(relevance_prompt).strip().lower()
        if "relevant" in verdict:
            relevant_count += 1
    
    return relevant_count / len(retrieved_chunks) if retrieved_chunks else 0.0


def context_recall_score(
    question: str,
    ground_truth: str,
    retrieved_chunks: List[str],
    llm_fn
) -> float:
    """
    CONTEXT RECALL: Did retrieval find ALL the information needed?
    
    Requires ground truth answer. Checks if each claim in the
    ground truth is supported by at least one retrieved chunk.
    """
    # Extract claims from ground truth
    extract_prompt = f"""Extract factual claims from this answer as 
a JSON array of strings.

Answer: {ground_truth}
JSON array:"""
    
    gt_claims = json.loads(llm_fn(extract_prompt))
    if not gt_claims:
        return 1.0
    
    context_combined = "\n\n".join(retrieved_chunks)
    
    recalled = 0
    for claim in gt_claims:
        check_prompt = f"""Is this claim present in or inferable from 
the retrieved context? Answer ONLY "yes" or "no".

Context: {context_combined[:3000]}
Claim: {claim}
Present:"""
        
        if llm_fn(check_prompt).strip().lower() == "yes":
            recalled += 1
    
    return recalled / len(gt_claims)
```

---

## 16. RAGAS Framework — Automated Evaluation

```python
"""
Using RAGAS for automated RAG evaluation.
pip install ragas
"""

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from datasets import Dataset


def run_ragas_evaluation(
    test_cases: List[dict]  # Each: {question, answer, contexts, ground_truth}
) -> dict:
    """
    Run RAGAS evaluation on your RAG pipeline.
    
    test_cases format:
    [
        {
            "question": "What is our return policy?",
            "answer": "Our return policy allows returns within 30 days...",
            "contexts": ["chunk1 text...", "chunk2 text..."],
            "ground_truth": "The return policy allows 30-day returns..."
        },
        ...
    ]
    """
    # Convert to HuggingFace Dataset format (required by RAGAS)
    dataset = Dataset.from_dict({
        "question": [tc["question"] for tc in test_cases],
        "answer": [tc["answer"] for tc in test_cases],
        "contexts": [tc["contexts"] for tc in test_cases],
        "ground_truth": [tc["ground_truth"] for tc in test_cases],
    })
    
    # Run evaluation
    results = evaluate(
        dataset,
        metrics=[
            faithfulness,          # Is the answer grounded in context?
            answer_relevancy,      # Does the answer address the question?
            context_precision,     # Are retrieved chunks relevant?
            context_recall,        # Did we retrieve all needed info?
        ]
    )
    
    print("\n=== RAGAS Evaluation Results ===")
    print(f"Faithfulness:       {results['faithfulness']:.3f}")
    print(f"Answer Relevancy:   {results['answer_relevancy']:.3f}")
    print(f"Context Precision:  {results['context_precision']:.3f}")
    print(f"Context Recall:     {results['context_recall']:.3f}")
    
    return results


# ─── BUILDING YOUR EVALUATION DATASET ────────────────────────────

def generate_eval_dataset(
    documents: List[Document],
    llm_fn,
    num_questions: int = 50
) -> List[dict]:
    """
    Auto-generate an evaluation dataset from your documents.
    
    For each document chunk:
    1. Generate a question that the chunk can answer
    2. Generate the ground truth answer from the chunk
    3. Store for later evaluation
    """
    eval_cases = []
    
    # Sample chunks evenly across documents
    sample_size = min(num_questions, len(documents))
    sampled = np.random.choice(documents, sample_size, replace=False)
    
    for doc in sampled:
        prompt = f"""Based on this document chunk, generate:
1. A natural question a user might ask that this chunk answers
2. The correct answer based ONLY on this chunk

Return JSON with "question" and "ground_truth" keys.

Chunk:
{doc.content[:1500]}

JSON:"""
        
        result = json.loads(llm_fn(prompt))
        eval_cases.append({
            "question": result["question"],
            "ground_truth": result["ground_truth"],
            "source_doc_id": doc.id,
        })
    
    return eval_cases
```

---

## 17. Semantic Caching

```python
"""
Semantic Caching: If a user asks nearly the same question as before,
return the cached answer instead of recomputing.

Saves cost (no LLM call), reduces latency (cache lookup vs generation),
and improves consistency (same question → same answer).
"""

import time
from typing import Optional


class SemanticCache:
    """
    Cache LLM responses keyed by query embedding similarity.
    
    If a new query is semantically similar to a cached query
    (above threshold), return the cached response.
    """
    
    def __init__(
        self,
        embedding_fn,
        similarity_threshold: float = 0.95,  # High = fewer hits, more accurate
        max_size: int = 10000,
        ttl_seconds: int = 3600  # Cache entries expire after 1 hour
    ):
        self.embedding_fn = embedding_fn
        self.threshold = similarity_threshold
        self.max_size = max_size
        self.ttl = ttl_seconds
        
        self.cache_queries: List[str] = []
        self.cache_embeddings: Optional[np.ndarray] = None
        self.cache_responses: List[str] = []
        self.cache_timestamps: List[float] = []
    
    def get(self, query: str) -> Optional[str]:
        """
        Check if a semantically similar query has been cached.
        Returns cached response or None.
        """
        if not self.cache_queries:
            return None
        
        # Remove expired entries
        self._evict_expired()
        
        if not self.cache_queries:
            return None
        
        # Embed the query
        query_emb = self.embedding_fn([query])
        query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        
        norms = np.linalg.norm(self.cache_embeddings, axis=1, keepdims=True)
        normed_cache = self.cache_embeddings / (norms + 1e-10)
        
        # Find most similar cached query
        similarities = (normed_cache @ query_emb.T).flatten()
        best_idx = np.argmax(similarities)
        best_sim = similarities[best_idx]
        
        if best_sim >= self.threshold:
            return self.cache_responses[best_idx]
        
        return None
    
    def put(self, query: str, response: str):
        """Add a query-response pair to the cache."""
        query_emb = self.embedding_fn([query])
        
        self.cache_queries.append(query)
        self.cache_responses.append(response)
        self.cache_timestamps.append(time.time())
        
        if self.cache_embeddings is None:
            self.cache_embeddings = query_emb
        else:
            self.cache_embeddings = np.vstack([self.cache_embeddings, query_emb])
        
        # Evict oldest if over capacity
        if len(self.cache_queries) > self.max_size:
            self.cache_queries.pop(0)
            self.cache_responses.pop(0)
            self.cache_timestamps.pop(0)
            self.cache_embeddings = self.cache_embeddings[1:]
    
    def _evict_expired(self):
        """Remove entries older than TTL."""
        now = time.time()
        valid = [i for i, t in enumerate(self.cache_timestamps) if now - t < self.ttl]
        
        if len(valid) < len(self.cache_queries):
            self.cache_queries = [self.cache_queries[i] for i in valid]
            self.cache_responses = [self.cache_responses[i] for i in valid]
            self.cache_timestamps = [self.cache_timestamps[i] for i in valid]
            self.cache_embeddings = self.cache_embeddings[valid] if valid else None
    
    def stats(self) -> dict:
        """Cache statistics."""
        return {
            "size": len(self.cache_queries),
            "max_size": self.max_size,
            "threshold": self.threshold,
            "ttl_seconds": self.ttl
        }


# ─── CHOOSING THE RIGHT THRESHOLD ────────────────────────────────
#
# threshold = 0.99 → Almost exact match only. Very few cache hits.
#                     Safe but low savings.
#
# threshold = 0.95 → Semantically equivalent queries match.
#                     "What is our return policy?" matches
#                     "What's the return policy?"
#                     Good balance for most cases.
#
# threshold = 0.90 → Broader matching. Higher hit rate, but risk of
#                     returning answers to subtly different questions.
#                     "What is our return policy?" might match
#                     "What is our refund policy?" which could differ.
#
# Start at 0.95, monitor cache hit rate and accuracy, adjust.
```

---

## 18. RAG Pipeline Optimization

```python
"""
RAG Pipeline Latency Profiling.

Every millisecond matters in production. Profile each component
to find bottlenecks.
"""

import time
from contextlib import contextmanager
from typing import Dict


class RAGProfiler:
    """
    Profile each component of the RAG pipeline.
    Identifies where time and cost are spent.
    """
    
    def __init__(self):
        self.timings: Dict[str, List[float]] = {}
        self.token_counts: Dict[str, List[int]] = {}
    
    @contextmanager
    def measure(self, component_name: str):
        """Context manager to time a component."""
        start = time.perf_counter()
        yield
        elapsed = time.perf_counter() - start
        
        if component_name not in self.timings:
            self.timings[component_name] = []
        self.timings[component_name].append(elapsed * 1000)  # ms
    
    def report(self):
        """Print latency report."""
        print("\n=== RAG Pipeline Latency Report ===\n")
        total_p50 = 0
        
        for component, times in self.timings.items():
            times_sorted = sorted(times)
            p50 = times_sorted[len(times_sorted) // 2]
            p95 = times_sorted[int(len(times_sorted) * 0.95)]
            p99 = times_sorted[int(len(times_sorted) * 0.99)] if len(times_sorted) >= 100 else times_sorted[-1]
            avg = sum(times) / len(times)
            total_p50 += p50
            
            print(f"  {component:25s}  P50: {p50:7.1f}ms  "
                  f"P95: {p95:7.1f}ms  P99: {p99:7.1f}ms  "
                  f"Avg: {avg:7.1f}ms  (n={len(times)})")
        
        print(f"\n  {'TOTAL (P50 sum)':25s}  {total_p50:7.1f}ms")


# ─── USAGE WITH A FULL PIPELINE ──────────────────────────────────

async def profiled_rag_query(query: str, pipeline, profiler: RAGProfiler):
    """
    Example of a fully profiled RAG pipeline.
    """
    # 1. Query embedding
    with profiler.measure("query_embedding"):
        query_embedding = pipeline.embed(query)
    
    # 2. Cache check
    with profiler.measure("cache_lookup"):
        cached = pipeline.cache.get(query)
        if cached:
            return cached
    
    # 3. Metadata filter extraction
    with profiler.measure("filter_extraction"):
        filters = extract_filters_from_query(query, pipeline.llm)
    
    # 4. Hybrid search (dense + BM25)
    with profiler.measure("dense_retrieval"):
        dense_results = pipeline.dense.search(query, top_k=50)
    
    with profiler.measure("bm25_retrieval"):
        bm25_results = pipeline.bm25.search(query, top_k=50)
    
    with profiler.measure("rrf_fusion"):
        fused = reciprocal_rank_fusion([dense_results, bm25_results], top_k=20)
    
    # 5. Reranking
    with profiler.measure("reranking"):
        reranked = pipeline.reranker.rerank(query, [d for d, _ in fused], top_k=5)
    
    # 6. LLM generation
    with profiler.measure("llm_generation"):
        context = "\n\n".join([doc.content for doc, _ in reranked])
        response = pipeline.llm.generate(query, context)
    
    # 7. Cache store
    with profiler.measure("cache_store"):
        pipeline.cache.put(query, response)
    
    return response


# ─── TYPICAL LATENCY BREAKDOWN ────────────────────────────────────
#
# Component              P50 (ms)    % of Total
# ─────────────────────────────────────────────
# query_embedding          15           1.5%
# cache_lookup              2           0.2%
# filter_extraction       200          20.0%  ← LLM call (can be optimized)
# dense_retrieval          25           2.5%
# bm25_retrieval            5           0.5%
# rrf_fusion                1           0.1%
# reranking               150          15.0%  ← Cross-encoder (batch helps)
# llm_generation          600          60.0%  ← Dominates total latency
# cache_store               3           0.3%
# ─────────────────────────────────────────────
# TOTAL                  ~1000         100%
#
# OPTIMIZATION PRIORITIES:
# 1. Cache hit → skip everything below filter_extraction → ~20ms total
# 2. Streaming LLM response → user sees first token at ~200ms
# 3. Replace LLM filter extraction with classifier → 200ms → 5ms
# 4. Async parallel: dense + BM25 run simultaneously → save 25ms
# 5. Batch reranking with larger batch → amortize overhead
```

---

## 19. Hands-On: What to Build

You now have all the components. Here's the integration project that ties everything together:

**Build a production RAG system for your actual domain data with:**

1. **Ingestion pipeline:** Document-aware chunking with parent-child hierarchy. Metadata extraction (date, source, category). Dual indexing: dense embeddings + BM25.

2. **Retrieval pipeline:** Metadata filter extraction from query. Hybrid search (dense + BM25 + RRF). Cross-encoder reranking (top 50 → top 5). Semantic caching layer.

3. **GraphRAG layer (for multi-hop queries):** Entity and relationship extraction from your chunks. Knowledge graph in Neo4j. Community detection and summaries. Query routing: simple → vector RAG, complex → GraphRAG.

4. **Evaluation system:** 50+ test cases with ground truth. RAGAS automated evaluation. Latency profiling per component. Quality dashboards.

5. **Measurement:** Run your test suite BEFORE each improvement (baseline) and AFTER (with improvement). Document the delta for each: hybrid search, reranking, GraphRAG, caching. Your final deliverable should show quantified before/after metrics for every enhancement.

**Expected results from this project:**
- Recall@5 improvement: +25-40% over baseline vector RAG
- Multi-hop accuracy: +200-300% with GraphRAG vs vector-only
- Latency: <1.5s P95 for cached queries, <3s for uncached
- Cost: 30-50% reduction from semantic caching on repeated query patterns

---

## Key Resources

**Production RAG:**
- Pinecone: "Retrieval Augmented Generation" (comprehensive guide)
- LangChain documentation on retrievers and chains
- Sentence-Transformers cross-encoder documentation

**GraphRAG:**
- Microsoft Research: "GraphRAG: Unlocking LLM discovery on narrative private data"
- Microsoft GraphRAG GitHub: github.com/microsoft/graphrag
- Neo4j + LangChain integration docs
- LazyGraphRAG documentation

**Evaluation:**
- RAGAS documentation: docs.ragas.io
- Hamel Husain's RAG evaluation guides (hamel.dev)
- LangSmith evaluation features documentation
