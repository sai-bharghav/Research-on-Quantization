# src/rag_research/pipelines/baseline_rag.py

import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import faiss
import tiktoken

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag_research import config
from rag_research.models.schemas import DatasetBundle, MetricsResult


class BaselineRAG:
    """
    Stage 1 — Baseline RAG Pipeline.
    Full float32 precision. No compression. Exact nearest neighbor search.
    This is the control group — all other stages compare against this.
    """

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            model=config.EMBED_MODEL,
            openai_api_key=config.OPENAI_API_KEY
        )
        self.llm = ChatOpenAI(
            model=config.MODEL_NAME,
            temperature=0,
            openai_api_key=config.OPENAI_API_KEY
        )
        self.encoder = tiktoken.get_encoding("cl100k_base")

    # ── Index builder ─────────────────────────────────────────

    def build_index(self, dataset: DatasetBundle):
        """Embeds all chunks and builds a FAISS FlatL2 index."""
        print(f"\n[BASELINE] Building index for {dataset.name}...")
        texts = [doc.page_content for doc in dataset.documents]
        embed_tokens = sum(self._count_tokens(t) for t in texts)

        print(f"[BASELINE] Embedding {len(texts)} chunks ({embed_tokens:,} tokens)...")
        vectors = self.embeddings.embed_documents(texts)
        vectors_np = np.array(vectors, dtype=np.float32)

        index = faiss.IndexFlatL2(config.EMBED_DIM)
        index.add(vectors_np)

        print(f"[BASELINE] ✅ Index built: {index.ntotal} vectors | "
              f"{self._index_memory(index):,} bytes")

        return index, dataset.documents, embed_tokens

    # ── Retriever ─────────────────────────────────────────────

    def retrieve(self, query: str, index, documents: list):
        """Finds top-k most similar chunks for a query."""
        t0 = time.perf_counter()

        query_vector = np.array(
            self.embeddings.embed_query(query),
            dtype=np.float32
        ).reshape(1, -1)

        distances, indices = index.search(query_vector, config.TOP_K_RETRIEVAL)

        retrieved = [
            documents[i] for i in indices[0]
            if i < len(documents)
        ]

        return retrieved, time.perf_counter() - t0

    # ── Generator ─────────────────────────────────────────────

    def generate(self, query: str, retrieved_docs: list):
        """Generates an answer from retrieved chunks + query."""
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])

        prompt = ChatPromptTemplate.from_template("""
You are a financial research analyst. Answer the question based strictly \
on the provided context. Be specific, cite numbers where available, \
and keep your answer concise.

Context:
{context}

Question: {question}

Answer:""")

        chain = prompt | self.llm | StrOutputParser()

        t0 = time.perf_counter()
        answer = chain.invoke({"context": context, "question": query})
        gen_time = time.perf_counter() - t0

        in_tokens = (
            self._count_tokens(context) +
            self._count_tokens(query) +
            50
        )
        out_tokens = self._count_tokens(answer)

        return answer, in_tokens, out_tokens, gen_time

    # ── Metrics helpers ───────────────────────────────────────

    def _count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def _index_memory(self, index) -> int:
        return index.ntotal * config.EMBED_DIM * 4

    def _kv_cache_size(self, context_tokens: int) -> int:
        return context_tokens * 2 * 32 * 64 * 2

    def _retrieval_accuracy(self, query: str, retrieved_docs: list) -> float:
        stopwords = {
            "the","a","an","is","are","was","were","what","how",
            "has","have","for","of","in","on","at","to","and",
            "or","it","its","be","been","by","from","with","as"
        }
        query_keywords = set(query.lower().split()) - stopwords
        if not query_keywords:
            return 0.5
        scores = []
        for doc in retrieved_docs:
            doc_words = set(doc.page_content.lower().split())
            overlap = len(query_keywords & doc_words) / len(query_keywords)
            scores.append(overlap)
        return round(sum(scores) / len(scores), 3) if scores else 0.0

    def _answer_quality(self, query: str, answer: str) -> float:
        if not answer or len(answer) < 20:
            return 0.1
        score = 0.0
        length = len(answer)
        if 50 <= length <= 500:
            score += 0.3
        elif length > 500:
            score += 0.2
        else:
            score += 0.1
        stopwords = {"the","a","an","is","what","how","for","of","was"}
        query_keywords = set(query.lower().split()) - stopwords
        answer_words   = set(answer.lower().split())
        if query_keywords:
            overlap = len(query_keywords & answer_words) / len(query_keywords)
            score += overlap * 0.4
        score += 0.3 if any(c.isdigit() for c in answer) else 0.0
        return round(min(score, 1.0), 3)

    def _calculate_cost(
        self,
        in_tokens: int,
        out_tokens: int,
        embed_tokens: int,
        num_queries: int
    ) -> float:
        return round(
            (in_tokens  / 1000 * config.COST_PER_1K_INPUT_TOKENS) +
            (out_tokens / 1000 * config.COST_PER_1K_OUTPUT_TOKENS) +
            (embed_tokens / 1000 / num_queries * config.COST_PER_1K_EMBED_TOKENS),
            6
        )

    # ── Main run method ───────────────────────────────────────

    def run(self, dataset: DatasetBundle, queries: list) -> list:
        """Runs baseline RAG for all queries. Returns list of MetricsResult."""
        print(f"\n{'='*60}")
        print(f"[BASELINE] Running Baseline RAG — {dataset.name}")
        print(f"{'='*60}")

        index, documents, embed_tokens = self.build_index(dataset)
        memory_bytes = self._index_memory(index)
        results = []

        for i, query in enumerate(queries):
            print(f"\n[BASELINE] Query {i+1}/{len(queries)}: {query[:55]}...")
            try:
                t_start = time.perf_counter()

                retrieved_docs, _ = self.retrieve(query, index, documents)
                answer, in_tokens, out_tokens, _ = self.generate(
                    query, retrieved_docs
                )

                total_latency  = time.perf_counter() - t_start
                context_tokens = sum(
                    self._count_tokens(d.page_content) for d in retrieved_docs
                )
                cost         = self._calculate_cost(
                    in_tokens, out_tokens, embed_tokens, len(queries)
                )
                ret_accuracy = self._retrieval_accuracy(query, retrieved_docs)
                ans_quality  = self._answer_quality(query, answer)
                kv_cache     = self._kv_cache_size(context_tokens)

                result = MetricsResult(
                    stage="Baseline RAG",
                    dataset=dataset.name,
                    query=query,
                    latency_seconds=round(total_latency, 3),
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                    embed_tokens=embed_tokens // len(queries),
                    total_cost_usd=cost,
                    answer=answer,
                    answer_length=len(answer),
                    chunks_retrieved=len(retrieved_docs),
                    context_length_tokens=context_tokens,
                    memory_bytes=memory_bytes,
                    kv_cache_size_bytes=kv_cache,
                    compression_ratio=1.0,
                    bit_width=32,
                    retrieval_accuracy_score=ret_accuracy,
                    answer_quality_score=ans_quality,
                )
                results.append(result)

                print(f"[BASELINE] ✅ Latency={total_latency:.2f}s | "
                      f"Cost=${cost:.6f} | "
                      f"Quality={ans_quality:.2f} | "
                      f"Retrieval={ret_accuracy:.2f}")
                print(f"[BASELINE] Answer: {answer[:120]}...")

            except Exception as e:
                print(f"[BASELINE] ❌ Query {i+1} failed: {e}")
                results.append(MetricsResult(
                    stage="Baseline RAG",
                    dataset=dataset.name,
                    query=query,
                    latency_seconds=0,
                    input_tokens=0,
                    output_tokens=0,
                    embed_tokens=0,
                    total_cost_usd=0,
                    answer="",
                    answer_length=0,
                    chunks_retrieved=0,
                    context_length_tokens=0,
                    memory_bytes=memory_bytes,
                    kv_cache_size_bytes=0,
                    error=str(e)
                ))

        print(f"\n[BASELINE] Complete — {len(results)} results for {dataset.name}")
        return results