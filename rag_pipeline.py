"""
Sample RAG pipeline for demonstration.

This uses a simple in-memory document store and TF-IDF-style retrieval.
Replace this with your actual RAG pipeline (LangChain, LlamaIndex, 
direct vector DB calls, etc.) by implementing the same interface.
"""

import os
import re
from collections import Counter
from dataclasses import dataclass, field
from math import log
from typing import List, Optional

import anthropic


@dataclass
class Chunk:
    """A retrieved document chunk."""
    chunk_id: str
    text: str
    score: float = 0.0
    metadata: dict = field(default_factory=dict)


class SampleRAGPipeline:
    """
    A minimal RAG pipeline using TF-IDF retrieval and Claude for generation.
    
    This exists to demonstrate the eval framework. In production, you'd
    replace this with your actual retrieval + generation stack.
    """

    def __init__(self, documents: Optional[List[dict]] = None, api_key: Optional[str] = None):
        self.documents = documents or []
        self.chunks: List[Chunk] = []
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self._index_documents()

    def _tokenize(self, text: str) -> List[str]:
        """Basic whitespace + lowercase tokenization."""
        return re.findall(r'\w+', text.lower())

    def _index_documents(self):
        """Build chunks from loaded documents."""
        self.chunks = []
        for doc in self.documents:
            for chunk_data in doc.get("chunks", []):
                self.chunks.append(Chunk(
                    chunk_id=chunk_data["chunk_id"],
                    text=chunk_data["text"],
                    metadata=chunk_data.get("metadata", {}),
                ))
        # Precompute IDF
        self._doc_count = len(self.chunks)
        self._df = Counter()
        self._chunk_tokens = {}
        for chunk in self.chunks:
            tokens = set(self._tokenize(chunk.text))
            self._chunk_tokens[chunk.chunk_id] = self._tokenize(chunk.text)
            for token in tokens:
                self._df[token] += 1

    def retrieve(self, query: str, top_k: int = 5) -> List[Chunk]:
        """
        TF-IDF-based retrieval. Returns top-K chunks sorted by relevance.

        In production, replace this with:
          - Vector similarity search (Pinecone, Weaviate, pgvector, etc.)
          - Hybrid search (BM25 + vector)
          - Any retrieval strategy you use
        """
        query_tokens = self._tokenize(query)
        scores = {}

        for chunk in self.chunks:
            chunk_tokens = self._chunk_tokens[chunk.chunk_id]
            chunk_tf = Counter(chunk_tokens)
            score = 0.0
            for token in query_tokens:
                if token in chunk_tf:
                    tf = chunk_tf[token] / max(len(chunk_tokens), 1)
                    idf = log((self._doc_count + 1) / (self._df.get(token, 0) + 1))
                    score += tf * idf
            scores[chunk.chunk_id] = score

        ranked = sorted(self.chunks, key=lambda c: scores[c.chunk_id], reverse=True)
        for chunk in ranked:
            chunk.score = scores[chunk.chunk_id]
        return ranked[:top_k]

    def generate(self, query: str, context: List[Chunk]) -> str:
        """
        Generate an answer using Claude given the query and retrieved context.

        In production, you might:
          - Use a specific prompt template versioned in your repo
          - Add guardrails or output parsing
          - Route to different models based on query complexity
        """
        context_text = "\n\n---\n\n".join(
            f"[{c.chunk_id}]: {c.text}" for c in context
        )

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            temperature=0.0,
            system="Answer the question using ONLY the provided context. If the context doesn't contain enough information, say so. Do not make up information.",
            messages=[{
                "role": "user",
                "content": f"Context:\n{context_text}\n\nQuestion: {query}",
            }],
        )
        return response.content[0].text
