# tests/test_baseline_rag.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_research.data.collector import DataCollector
from rag_research.pipelines.baseline_rag import BaselineRAG
from rag_research.models.schemas import MetricsResult
from rag_research import config

print("=== BASELINE RAG CHECK ===")

collector = DataCollector()
pipeline  = BaselineRAG()

# ── Test on AAPL first — 2 queries only to keep API cost low ──
aapl = collector.fetch_financial_statements("AAPL")
test_queries = config.FINANCIAL_QUERIES[:2]

results = pipeline.run(aapl, test_queries)

# ── Assertions ────────────────────────────────────────────────
print("\n[TEST] Checking results...")
assert len(results) == 2,                        "❌ Should have 2 results"

for i, result in enumerate(results):
    assert isinstance(result, MetricsResult),    f"❌ Result {i+1} wrong type"
    assert result.stage == "Baseline RAG",       f"❌ Result {i+1} wrong stage"
    assert result.error is None,                 f"❌ Result {i+1} has error: {result.error}"
    assert result.latency_seconds > 0,           f"❌ Result {i+1} zero latency"
    assert result.input_tokens > 0,              f"❌ Result {i+1} zero input tokens"
    assert result.output_tokens > 0,             f"❌ Result {i+1} zero output tokens"
    assert result.total_cost_usd > 0,            f"❌ Result {i+1} zero cost"
    assert len(result.answer) > 20,              f"❌ Result {i+1} answer too short"
    assert result.chunks_retrieved == 3,         f"❌ Result {i+1} wrong chunk count"
    assert result.memory_bytes > 0,              f"❌ Result {i+1} zero memory"
    assert result.compression_ratio == 1.0,      f"❌ Result {i+1} wrong compression"
    assert result.bit_width == 32,               f"❌ Result {i+1} wrong bit width"

    print(f"\n✅ Query {i+1}: {result.query[:50]}...")
    print(f"   Latency:    {result.latency_seconds}s")
    print(f"   Tokens in:  {result.input_tokens}")
    print(f"   Tokens out: {result.output_tokens}")
    print(f"   Cost:       ${result.total_cost_usd}")
    print(f"   Quality:    {result.answer_quality_score}")
    print(f"   Retrieval:  {result.retrieval_accuracy_score}")
    print(f"   Memory:     {result.memory_bytes:,} bytes")
    print(f"   KV Cache:   {result.kv_cache_size_bytes:,} bytes")
    print(f"   Answer:     {result.answer[:100]}...")

print("\n=== ALL BASELINE RAG CHECKS PASSED ===")