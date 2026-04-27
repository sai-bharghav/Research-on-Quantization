# src/rag_research/pipelines/turboquant.py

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


class TurboQuantRAG:
    """
    Stage 3 — TurboQuant RAG Pipeline.

    Applies TurboQuant compression to the FAISS vector index.
    Tests 4 bit widths: 16, 8, 4, 3 bits.

    The three-step TurboQuant algorithm:
    ─────────────────────────────────────
    Step 1 — PolarQuant:
        Rotate all vectors using a random orthogonal matrix.
        This spreads values uniformly so quantization error
        is distributed evenly rather than concentrated.
        Think: rotating a cloud of points so they align better
        with the quantization grid.

    Step 2 — N-bit Quantization:
        Compress each float32 value to N bits.
        32-bit → 1.0x memory (baseline)
        16-bit → 2.0x smaller
         8-bit → 4.0x smaller
         4-bit → 8.0x smaller
         3-bit → 10.7x smaller

    Step 3 — QJL Correction:
        Computes the error introduced by quantization.
        Applies a 1-bit sign correction to cancel the bias.
        This is what makes TurboQuant different from basic
        quantization — it preserves inner products (dot products)
        which is what similarity search depends on.

    Key research question:
        At which bit width does quality start to degrade?
        TurboQuant claims 3-bit with near-zero accuracy loss.
        We measure this directly.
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

        # Generate fixed rotation matrix once — reused for all bit widths
        # np.random.seed(42) ensures same matrix every run (reproducible)
        np.random.seed(42)
        raw = np.random.randn(config.EMBED_DIM, config.EMBED_DIM).astype(np.float32)
        # QR decomposition gives us a proper orthogonal rotation matrix
        # Orthogonal means: rotation preserves distances and dot products
        self.rotation_matrix, _ = np.linalg.qr(raw)

    # ── TurboQuant core algorithm ─────────────────────────────

    def polar_quant_rotate(self, vectors: np.ndarray) -> np.ndarray:
        """
        Step 1: PolarQuant rotation.
        Multiplies vectors by the rotation matrix.
        Result: values spread uniformly → better quantization.
        The rotation is orthogonal so it perfectly reverses —
        no information is lost in this step.
        """
        return vectors @ self.rotation_matrix

    def quantize(
        self,
        vectors: np.ndarray,
        bits: int
    ):
        """
        Step 2: N-bit quantization.
        Maps float32 values to integers in range [0, 2^bits - 1].

        n_levels = number of discrete steps (e.g. 8-bit = 256 levels)
        scale    = how much each integer step represents in float space
        zero_pt  = the float value that maps to integer 0

        Returns quantized integers, scale, and zero point
        (needed to reconstruct float values in dequantize step)
        """
        n_levels = 2 ** bits

        # Find min and max per vector (each vector quantized independently)
        v_min = vectors.min(axis=1, keepdims=True)
        v_max = vectors.max(axis=1, keepdims=True)

        # Scale: how much float range each integer level covers
        scale = (v_max - v_min) / (n_levels - 1)
        scale = np.where(scale == 0, 1e-8, scale)  # prevent division by zero

        # Quantize: map floats to integers
        quantized = np.round((vectors - v_min) / scale).astype(np.int32)
        quantized = np.clip(quantized, 0, n_levels - 1)

        return quantized, scale, v_min

    def dequantize(
        self,
        quantized: np.ndarray,
        scale: np.ndarray,
        zero_point: np.ndarray
    ) -> np.ndarray:
        """Reconstruct float32 values from quantized integers."""
        return quantized.astype(np.float32) * scale + zero_point

    def qjl_correction(
        self,
        original: np.ndarray,
        dequantized: np.ndarray
    ) -> np.ndarray:
        """
        Step 3: QJL bias correction.
        Calculates the error between original and dequantized vectors.
        Applies a 1-bit sign correction to cancel the quantization bias.

        Why this matters:
        Basic quantization introduces a systematic bias — the reconstructed
        vectors consistently over or under-estimate the original values.
        This bias distorts dot products which breaks similarity search.
        QJL correction removes this bias, preserving retrieval accuracy
        even at very low bit widths like 3-bit and 4-bit.
        """
        residual = original - dequantized
        # 1-bit correction: direction (sign) of error × average magnitude
        correction = np.sign(residual) * np.abs(residual).mean(axis=1, keepdims=True)
        return dequantized + correction

    def turboquant_compress(
        self,
        vectors: np.ndarray,
        bits: int
    ):
        """
        Full TurboQuant pipeline: rotate → quantize → correct → reverse rotate.
        Returns compressed vectors (float32) and compression metadata.
        """
        # Step 1: PolarQuant rotation
        rotated = self.polar_quant_rotate(vectors)

        # Step 2: Quantize to N bits
        quantized, scale, zero_point = self.quantize(rotated, bits)

        # Step 3a: Dequantize (simulate what retrieval sees)
        dequantized = self.dequantize(quantized, scale, zero_point)

        # Step 3b: QJL bias correction
        corrected = self.qjl_correction(rotated, dequantized)

        # Reverse rotation — get back to original embedding space
        # rotation_matrix.T is the inverse of an orthogonal matrix
        reconstructed = corrected @ self.rotation_matrix.T

        # ── Compute compression metadata ──
        original_bytes   = vectors.nbytes                       # float32
        compressed_bytes = max(int(vectors.size * bits / 8), 1) # N-bit storage

        cosine_sim = self._cosine_similarity(vectors, reconstructed)
        dot_distortion = self._dot_product_distortion(vectors, reconstructed)

        metadata = {
            "bits":              bits,
            "original_bytes":    original_bytes,
            "compressed_bytes":  compressed_bytes,
            "compression_ratio": round(original_bytes / compressed_bytes, 2),
            "cosine_similarity": round(float(cosine_sim), 4),
            "dot_distortion":    round(float(dot_distortion), 6),
            "quality_pct":       round(float(cosine_sim) * 100, 2),
        }

        return reconstructed.astype(np.float32), metadata

    # ── Quality measurement ───────────────────────────────────

    def _cosine_similarity(
        self,
        original: np.ndarray,
        reconstructed: np.ndarray
    ) -> float:
        """
        Measures how similar original and compressed vectors are.
        Score 0.0 to 1.0 — higher means compression preserved more information.
        1.0 = perfect preservation, 0.0 = completely different vectors.

        This is the key TurboQuant quality metric.
        TurboQuant claims cosine similarity stays above 0.99 even at 3-bit.
        """
        orig_norm  = original      / (np.linalg.norm(original,      axis=1, keepdims=True) + 1e-8)
        recon_norm = reconstructed / (np.linalg.norm(reconstructed, axis=1, keepdims=True) + 1e-8)
        similarities = np.sum(orig_norm * recon_norm, axis=1)
        return float(np.mean(np.clip(similarities, -1, 1)))

    def _dot_product_distortion(
        self,
        original: np.ndarray,
        reconstructed: np.ndarray
    ) -> float:
        """
        Measures how much compression distorts dot products.
        Lower is better — 0.0 means perfect dot product preservation.
        Dot products are what FAISS uses for similarity search,
        so high distortion means wrong chunks get retrieved.
        """
        orig_n  = original      / (np.linalg.norm(original,      axis=1, keepdims=True) + 1e-8)
        recon_n = reconstructed / (np.linalg.norm(reconstructed, axis=1, keepdims=True) + 1e-8)
        dot_orig  = np.sum(orig_n * orig_n,  axis=1)
        dot_recon = np.sum(orig_n * recon_n, axis=1)
        return float(np.mean((dot_orig - dot_recon) ** 2))

    # ── Helpers ───────────────────────────────────────────────

    def _count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def _kv_cache_size(self, context_tokens: int) -> int:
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

    # ── Index builder ─────────────────────────────────────────

    def build_turbo_index(self, dataset: DatasetBundle, bits: int):
        """
        Embeds all chunks then applies TurboQuant compression.
        Builds a FAISS index with compressed vectors.

        The FAISS index still stores float32 vectors — the compression
        happens before storing. In a production TurboQuant system
        the index itself would store N-bit integers natively,
        but for this research implementation we decompress to float32
        for FAISS compatibility while measuring the theoretical memory savings.
        """
        texts = [doc.page_content for doc in dataset.documents]
        embed_tokens = sum(self._count_tokens(t) for t in texts)

        print(f"[TURBO] Embedding {len(texts)} chunks...")
        vectors = np.array(
            self.embeddings.embed_documents(texts),
            dtype=np.float32
        )

        print(f"[TURBO] Applying TurboQuant {bits}-bit compression...")
        compressed_vectors, metadata = self.turboquant_compress(vectors, bits)

        # Build FAISS index with compressed vectors
        index = faiss.IndexFlatL2(config.EMBED_DIM)
        index.add(compressed_vectors)

        print(f"[TURBO] ✅ {bits}-bit index built | "
              f"Compression={metadata['compression_ratio']}x | "
              f"Cosine sim={metadata['cosine_similarity']:.4f} | "
              f"Quality={metadata['quality_pct']}%")

        return index, dataset.documents, metadata, embed_tokens

    # ── Main run method ───────────────────────────────────────

    def run(self, dataset: DatasetBundle, queries: list) -> list:
        """
        Runs TurboQuant RAG across all bit widths.
        Tests 3 queries per bit width.
        Total API calls: 4 bit widths × 3 queries = 12 calls per dataset.
        """
        print(f"\n{'='*60}")
        print(f"[TURBO] Running TurboQuant RAG — {dataset.name}")
        print(f"[TURBO] Bit widths: {config.TURBO_BIT_WIDTHS}")
        print(f"{'='*60}")

        results = []
        test_queries = queries[:3]

        for bits in config.TURBO_BIT_WIDTHS:
            print(f"\n[TURBO] {'─'*40}")
            print(f"[TURBO] Building {bits}-bit TurboQuant index...")

            try:
                index, documents, tq_meta, embed_tokens = self.build_turbo_index(
                    dataset, bits
                )
                memory_bytes = tq_meta["compressed_bytes"]

                for i, query in enumerate(test_queries):
                    print(f"\n[TURBO] {bits}-bit | Query {i+1}: {query[:45]}...")

                    try:
                        t_start = time.perf_counter()

                        # Retrieve — apply same rotation to query vector
                        # so it lives in the same rotated space as the index
                        raw_query_vec = np.array(
                            self.embeddings.embed_query(query),
                            dtype=np.float32
                        ).reshape(1, -1)

                        # Rotate query to match compressed index space
                        rotated_query = (raw_query_vec @ self.rotation_matrix).astype(np.float32)
                        _, indices = index.search(rotated_query, config.TOP_K_RETRIEVAL)
                        retrieved_docs = [
                            documents[idx] for idx in indices[0]
                            if idx < len(documents)
                        ]

                        # Generate
                        context = "\n\n".join([d.page_content for d in retrieved_docs])
                        prompt  = ChatPromptTemplate.from_template("""
You are a financial research analyst. Answer the question based strictly \
on the provided context. Be specific, cite numbers where available, \
and keep your answer concise.

Context:
{context}

Question: {question}

Answer:""")
                        chain  = prompt | self.llm | StrOutputParser()
                        answer = chain.invoke({"context": context, "question": query})

                        total_latency  = time.perf_counter() - t_start
                        context_tokens = self._count_tokens(context)
                        in_tokens      = context_tokens + self._count_tokens(query) + 50
                        out_tokens     = self._count_tokens(answer)
                        cost           = self._calculate_cost(
                            in_tokens, out_tokens, embed_tokens, len(test_queries)
                        )
                        kv_cache    = self._kv_cache_size(context_tokens)
                        ans_quality = self._answer_quality(query, answer)

                        result = MetricsResult(
                            stage=f"TurboQuant ({bits}-bit)",
                            dataset=dataset.name,
                            query=query,
                            latency_seconds=round(total_latency, 3),
                            input_tokens=in_tokens,
                            output_tokens=out_tokens,
                            embed_tokens=embed_tokens // len(test_queries),
                            total_cost_usd=cost,
                            answer=answer,
                            answer_length=len(answer),
                            chunks_retrieved=len(retrieved_docs),
                            context_length_tokens=context_tokens,
                            memory_bytes=memory_bytes,
                            kv_cache_size_bytes=kv_cache,
                            compression_ratio=tq_meta["compression_ratio"],
                            bit_width=bits,
                            retrieval_accuracy_score=tq_meta["cosine_similarity"],
                            answer_quality_score=ans_quality,
                        )
                        results.append(result)

                        print(f"[TURBO] ✅ Latency={total_latency:.2f}s | "
                              f"Cost=${cost:.6f} | "
                              f"Quality={ans_quality:.2f} | "
                              f"VecSim={tq_meta['cosine_similarity']:.4f} | "
                              f"Compression={tq_meta['compression_ratio']}x")

                    except Exception as e:
                        print(f"[TURBO] ❌ Query failed: {e}")
                        results.append(MetricsResult(
                            stage=f"TurboQuant ({bits}-bit)",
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
                            compression_ratio=tq_meta["compression_ratio"],
                            bit_width=bits,
                            error=str(e)
                        ))

            except Exception as e:
                print(f"[TURBO] ❌ Failed to build {bits}-bit index: {e}")

        print(f"\n[TURBO] Complete — {len(results)} results for {dataset.name}")
        return results