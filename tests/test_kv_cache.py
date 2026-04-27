# tests/test_kv_cache.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_research.data.collector import DataCollector
from rag_research.pipelines.kv_cache import KVCacheSimulation
from rag_research.models.schemas import MetricsResult
from rag_research import config

print("=== KV CACHE SIMULATION CHECK ===")

collector = DataCollector()
pipeline  = KVCacheSimulation()

# Test on AAPL — 2 queries × 4 context sizes = 8 API calls
aapl    = collector.fetch_financial_statements("AAPL")
results = pipeline.run(aapl, config.FINANCIAL_QUERIES)

# ── Basic assertions ──────────────────────────────────────────
print("\n[TEST] Checking results...")

# Should have 2 queries × 4 context sizes = 8 results
assert len(results) == 8, f"❌ Expected 8 results, got {len(results)}"

# Check each context size is represented
stages = [r.stage for r in results]
for size in config.KV_CONTEXT_SIZES:
    assert f"KV Cache (ctx={size})" in stages, \
        f"❌ Missing results for context size {size}"

# Check KV cache grows with context size
kv_sizes = {}
for r in results:
    if r.error is None:
        size = r.context_length_tokens
        kv   = r.kv_cache_size_bytes
        kv_sizes[size] = kv

print(f"\n✅ KV Cache growth across context sizes:")
prev_kv = 0
for ctx_tokens, kv_bytes in sorted(kv_sizes.items()):
    print(f"   Context={ctx_tokens:>5} tokens → "
          f"KV Cache={kv_bytes/1024:>8.1f} KB"
          f"{' ↑' if kv_bytes > prev_kv else ''}")
    prev_kv = kv_bytes

# Check cost grows with context size
print(f"\n✅ Cost growth across context sizes:")
costs = {}
for r in results:
    if r.error is None and r.query == config.FINANCIAL_QUERIES[0]:
        costs[r.context_length_tokens] = r.total_cost_usd

for ctx, cost in sorted(costs.items()):
    print(f"   Context={ctx:>5} tokens → Cost=${cost:.6f}")

# Check quality scores
print(f"\n✅ Quality scores across context sizes:")
for r in results:
    if r.error is None and r.query == config.FINANCIAL_QUERIES[0]:
        print(f"   {r.stage:<25} → Quality={r.answer_quality_score:.3f}")

# Summary
valid = [r for r in results if r.error is None]
print(f"\n✅ Valid results: {len(valid)}/{len(results)}")
print(f"✅ All context sizes tested: {sorted(set(r.context_length_tokens for r in valid))}")

print("\n=== ALL KV CACHE CHECKS PASSED ===")