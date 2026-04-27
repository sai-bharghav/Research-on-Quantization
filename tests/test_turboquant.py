# tests/test_turboquant.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_research.data.collector import DataCollector
from rag_research.pipelines.turboquant import TurboQuantRAG
from rag_research.models.schemas import MetricsResult
from rag_research import config

print("=== TURBOQUANT CHECK ===")

collector = DataCollector()
pipeline  = TurboQuantRAG()

# Test on AAPL — 4 bit widths × 3 queries = 12 API calls
aapl    = collector.fetch_financial_statements("AAPL")
results = pipeline.run(aapl, config.FINANCIAL_QUERIES)

# ── Basic assertions ──────────────────────────────────────────
print("\n[TEST] Checking results...")

# 4 bit widths × 3 queries = 12 results
assert len(results) == 12, f"❌ Expected 12 results, got {len(results)}"

# Check all bit widths present
stages = [r.stage for r in results]
for bits in config.TURBO_BIT_WIDTHS:
    assert f"TurboQuant ({bits}-bit)" in stages, \
        f"❌ Missing results for {bits}-bit"

# ── Compression ratio check ───────────────────────────────────
print(f"\n✅ Compression ratios by bit width:")
seen = set()
for r in results:
    if r.bit_width not in seen and r.error is None:
        seen.add(r.bit_width)
        print(f"   {r.bit_width}-bit → "
              f"Compression={r.compression_ratio}x | "
              f"Memory={r.memory_bytes:,} bytes")

# Higher bit width should mean less compression
ratios = {}
for r in results:
    if r.error is None:
        ratios[r.bit_width] = r.compression_ratio

assert ratios[3] > ratios[8],   "❌ 3-bit should compress more than 8-bit"
assert ratios[4] > ratios[16],  "❌ 4-bit should compress more than 16-bit"
print(f"✅ Compression increases as bit width decreases")

# ── Vector quality check ──────────────────────────────────────
print(f"\n✅ Vector quality (cosine similarity) by bit width:")
seen = set()
for r in results:
    if r.bit_width not in seen and r.error is None:
        seen.add(r.bit_width)
        print(f"   {r.bit_width}-bit → "
              f"Cosine sim={r.retrieval_accuracy_score:.4f} | "
              f"Quality={r.answer_quality_score:.3f}")

# ── Answer quality check ──────────────────────────────────────
print(f"\n✅ Answer quality by bit width (first query):")
first_query = config.FINANCIAL_QUERIES[0]
for bits in config.TURBO_BIT_WIDTHS:
    for r in results:
        if r.bit_width == bits and r.query == first_query and r.error is None:
            print(f"   {bits}-bit → Quality={r.answer_quality_score:.3f} | "
                  f"Answer: {r.answer[:80]}...")
            break

# ── Cost comparison ───────────────────────────────────────────
print(f"\n✅ Cost by bit width (first query):")
for bits in config.TURBO_BIT_WIDTHS:
    for r in results:
        if r.bit_width == bits and r.query == first_query and r.error is None:
            print(f"   {bits}-bit → Cost=${r.total_cost_usd:.6f} | "
                  f"Latency={r.latency_seconds}s")
            break

valid = [r for r in results if r.error is None]
print(f"\n✅ Valid results: {len(valid)}/{len(results)}")
print(f"✅ Bit widths tested: {sorted(set(r.bit_width for r in valid))}")

print("\n=== ALL TURBOQUANT CHECKS PASSED ===")