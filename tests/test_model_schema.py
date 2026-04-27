# tests/test_model_schema.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_research.models.schemas import DatasetBundle, MetricsResult

print("=== MODEL SCHEMA CHECK ===")

# ── Test MetricsResult ───────────────────────────────────────
test_result = MetricsResult(
    stage="Baseline RAG",
    dataset="AAPL Financial Statements",
    query="Test query",
    latency_seconds=1.23,
    input_tokens=100,
    output_tokens=50,
    embed_tokens=200,
    total_cost_usd=0.000015,
    answer="Test answer",
    answer_length=11,
    chunks_retrieved=3,
    context_length_tokens=300,
    memory_bytes=12288,
    kv_cache_size_bytes=4096,
)

print(f"✅ MetricsResult created")
print(f"   stage             = {test_result.stage}")
print(f"   dataset           = {test_result.dataset}")
print(f"   latency_seconds   = {test_result.latency_seconds}")
print(f"   input_tokens      = {test_result.input_tokens}")
print(f"   output_tokens     = {test_result.output_tokens}")
print(f"   total_cost_usd    = {test_result.total_cost_usd}")
print(f"   compression_ratio = {test_result.compression_ratio}  ← default")
print(f"   bit_width         = {test_result.bit_width}          ← default")
print(f"   error             = {test_result.error}          ← default")

# ── Test MetricsResult with TurboQuant values ────────────────
test_turbo = MetricsResult(
    stage="TurboQuant (8-bit)",
    dataset="NVDA AI Data",
    query="Test query",
    latency_seconds=0.95,
    input_tokens=100,
    output_tokens=50,
    embed_tokens=200,
    total_cost_usd=0.000012,
    answer="Test answer",
    answer_length=11,
    chunks_retrieved=3,
    context_length_tokens=300,
    memory_bytes=3072,
    kv_cache_size_bytes=4096,
    compression_ratio=4.0,
    bit_width=8,
)

print(f"\n✅ TurboQuant MetricsResult created")
print(f"   compression_ratio = {test_turbo.compression_ratio}  ← overridden")
print(f"   bit_width         = {test_turbo.bit_width}           ← overridden")

# ── Test MetricsResult with error ────────────────────────────
test_error = MetricsResult(
    stage="Baseline RAG",
    dataset="MSFT Market News",
    query="Failed query",
    latency_seconds=0,
    input_tokens=0,
    output_tokens=0,
    embed_tokens=0,
    total_cost_usd=0,
    answer="",
    answer_length=0,
    chunks_retrieved=0,
    context_length_tokens=0,
    memory_bytes=0,
    kv_cache_size_bytes=0,
    error="API timeout",
)

print(f"\n✅ Error MetricsResult created")
print(f"   error = {test_error.error}  ← pipeline won't crash")

# ── Test DatasetBundle ───────────────────────────────────────
test_bundle = DatasetBundle(
    name="AAPL Financial Statements",
    ticker="AAPL",
    documents=[],
    raw_text="Revenue: $100B",
    total_chars=14,
    total_tokens=5,
)

print(f"\n✅ DatasetBundle created")
print(f"   name         = {test_bundle.name}")
print(f"   ticker       = {test_bundle.ticker}")
print(f"   total_chars  = {test_bundle.total_chars}")
print(f"   total_tokens = {test_bundle.total_tokens}")
print(f"   documents    = {len(test_bundle.documents)} (empty for test)")

print("\n=== ALL SCHEMA CHECKS PASSED ===")