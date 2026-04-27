# src/rag_research/pipelines/kv_cache.py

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


class KVCacheSimulation:
    """
    Stage 2 — KV Cache Simulation Pipeline.

    What is the KV Cache?
    Every token in your context gets processed by the LLM into two
    matrices — Keys (K) and Values (V). These are stored in memory
    so the model doesn't recompute earlier tokens as it generates.
    This storage is the KV cache.

    The problem:
    KV cache memory grows linearly with context length.
    Double your context → double your KV cache memory.
    At large scale this is the biggest bottleneck in LLM deployment.

    What this stage measures:
    Runs the same query at 4 different context sizes:
        512 tokens  → small context, fast, cheap
       1024 tokens  → medium context
       2048 tokens  → large context
       4096 tokens  → maximum context

    For each size we measure:
    - KV cache memory (grows linearly — the chokepoint)
    - Latency         (grows with context — more to process)
    - Cost            (grows with tokens — more input tokens)
    - Answer quality  (plateaus — more context stops helping)

    The chokepoint is where quality plateaus but cost keeps rising.
    That gap is exactly what TurboQuant solves in Stage 3.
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

    # ── Helpers ───────────────────────────────────────────────

    def _count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def _truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """
        Truncates text to exactly max_tokens tokens.
        This is how we simulate different context window sizes —
        we take the full retrieved context and cut it to the target size.
        """
        tokens = self.encoder.encode(text)
        return self.encoder.decode(tokens[:max_tokens])

    def _kv_cache_size(self, context_tokens: int) -> int:
        """
        KV cache memory estimate.
        Formula: tokens × 2 (K+V) × 32 layers × 64 head_dim × 2 bytes (float16)
        This is the memory cost of holding the context in the model's attention.
        """
        return context_tokens * 2 * 32 * 64 * 2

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

    def _calculate_cost(self, in_tokens: int, out_tokens: int) -> float:
        return round(
            (in_tokens  / 1000 * config.COST_PER_1K_INPUT_TOKENS) +
            (out_tokens / 1000 * config.COST_PER_1K_OUTPUT_TOKENS),
            6
        )

    def _index_memory(self, index) -> int:
        return index.ntotal * config.EMBED_DIM * 4

    # ── Index builder ─────────────────────────────────────────

    def build_index(self, dataset: DatasetBundle):
        """Same as baseline — full float32 FAISS index."""
        texts = [doc.page_content for doc in dataset.documents]
        vectors = self.embeddings.embed_documents(texts)
        vectors_np = np.array(vectors, dtype=np.float32)
        index = faiss.IndexFlatL2(config.EMBED_DIM)
        index.add(vectors_np)
        return index, dataset.documents

    # ── Main run method ───────────────────────────────────────

    def run(self, dataset: DatasetBundle, queries: list) -> list:
        """
        Runs KV cache simulation across all context sizes.
        Tests first 2 queries only — each runs 4 times (once per context size).
        Total API calls: 2 queries × 4 context sizes = 8 calls per dataset.
        """
        print(f"\n{'='*60}")
        print(f"[KV CACHE] Running KV Cache Simulation — {dataset.name}")
        print(f"[KV CACHE] Context sizes: {config.KV_CONTEXT_SIZES} tokens")
        print(f"{'='*60}")

        print(f"\n[KV CACHE] Building FAISS index...")
        index, documents = self.build_index(dataset)
        memory_bytes = self._index_memory(index)
        print(f"[KV CACHE] ✅ Index ready: {index.ntotal} vectors")

        results = []

        # Only test first 2 queries to keep API cost reasonable
        # Each query runs 4 times (once per context size)
        test_queries = queries[:2]

        for context_size in config.KV_CONTEXT_SIZES:
            print(f"\n[KV CACHE] {'─'*40}")
            print(f"[KV CACHE] Context size: {context_size} tokens")
            print(f"[KV CACHE] Estimated KV cache: "
                  f"{self._kv_cache_size(context_size)/1024:.1f} KB")

            for i, query in enumerate(test_queries):
                print(f"\n[KV CACHE] Query {i+1}: {query[:50]}...")

                try:
                    # ── Retrieve more chunks to fill the context window ──
                    # We retrieve up to 10 chunks so we have enough text
                    # to fill larger context windows like 2048 and 4096
                    query_vector = np.array(
                        self.embeddings.embed_query(query),
                        dtype=np.float32
                    ).reshape(1, -1)

                    k = min(10, len(documents))
                    _, indices = index.search(query_vector, k)
                    retrieved_docs = [
                        documents[idx] for idx in indices[0]
                        if idx < len(documents)
                    ]

                    # ── Build full context then truncate to target size ──
                    # This simulates feeding exactly context_size tokens
                    # to the model's attention mechanism
                    full_context = "\n\n".join(
                        [d.page_content for d in retrieved_docs]
                    )
                    truncated_context = self._truncate_to_tokens(
                        full_context, context_size
                    )
                    actual_tokens = self._count_tokens(truncated_context)

                    # ── Generate answer with truncated context ──
                    prompt = ChatPromptTemplate.from_template("""
You are a financial research analyst. Answer the question based strictly \
on the provided context. Be specific, cite numbers where available, \
and keep your answer concise.

Context:
{context}

Question: {question}

Answer:""")
                    chain = prompt | self.llm | StrOutputParser()

                    t_start = time.perf_counter()
                    answer = chain.invoke({
                        "context": truncated_context,
                        "question": query
                    })
                    total_latency = time.perf_counter() - t_start

                    # ── Calculate metrics ──
                    in_tokens  = actual_tokens + self._count_tokens(query) + 50
                    out_tokens = self._count_tokens(answer)
                    cost       = self._calculate_cost(in_tokens, out_tokens)
                    kv_cache   = self._kv_cache_size(actual_tokens)
                    quality    = self._answer_quality(query, answer)

                    result = MetricsResult(
                        stage=f"KV Cache (ctx={context_size})",
                        dataset=dataset.name,
                        query=query,
                        latency_seconds=round(total_latency, 3),
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        embed_tokens=0,
                        total_cost_usd=cost,
                        answer=answer,
                        answer_length=len(answer),
                        chunks_retrieved=len(retrieved_docs),
                        context_length_tokens=actual_tokens,
                        memory_bytes=memory_bytes,
                        kv_cache_size_bytes=kv_cache,
                        compression_ratio=1.0,
                        bit_width=16,
                        retrieval_accuracy_score=0.0,
                        answer_quality_score=quality,
                    )
                    results.append(result)

                    print(f"[KV CACHE] ✅ Latency={total_latency:.2f}s | "
                          f"Tokens={actual_tokens} | "
                          f"KV={kv_cache/1024:.1f}KB | "
                          f"Cost=${cost:.6f} | "
                          f"Quality={quality:.2f}")

                except Exception as e:
                    print(f"[KV CACHE] ❌ Failed: {e}")
                    results.append(MetricsResult(
                        stage=f"KV Cache (ctx={context_size})",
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
                        context_length_tokens=context_size,
                        memory_bytes=memory_bytes,
                        kv_cache_size_bytes=self._kv_cache_size(context_size),
                        error=str(e)
                    ))

        print(f"\n[KV CACHE] Complete — {len(results)} results for {dataset.name}")
        return results