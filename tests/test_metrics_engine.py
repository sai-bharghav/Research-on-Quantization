# tests/test_metrics_engine.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_research.data.collector import DataCollector
from rag_research.pipelines.baseline_rag import BaselineRAG
from rag_research.pipelines.kv_cache import KVCacheSimulation
from rag_research.pipelines.turboquant import TurboQuantRAG
from rag_research.metrics.engine import MetricsEngine
from rag_research import config

print("=== METRICS ENGINE CHECK ===")
print("Running all 3 stages on AAPL — this takes ~2 minutes and costs ~$0.01")
print()

collector = DataCollector()
aapl      = collector.fetch_financial_statements("AAPL")
queries   = config.FINANCIAL_QUERIES

# ── Run all three stages ──────────────────────────────────────
all_results = []

print("[TEST] Stage 1: Baseline RAG...")
baseline_results = BaselineRAG().run(aapl, queries[:2])
all_results.extend(baseline_results)

print("\n[TEST] Stage 2: KV Cache Simulation...")
kv_results = KVCacheSimulation().run(aapl, queries)
all_results.extend(kv_results)

print("\n[TEST] Stage 3: TurboQuant...")
tq_results = TurboQuantRAG().run(aapl, queries)
all_results.extend(tq_results)

print(f"\n[TEST] Total results collected: {len(all_results)}")

# ── Run metrics engine ────────────────────────────────────────
engine = MetricsEngine(all_results)

# Check dataframe built correctly
assert not engine.df.empty,              "❌ Dataframe is empty"
assert "Stage"    in engine.df.columns,  "❌ Missing Stage column"
assert "Cost ($)" in engine.df.columns,  "❌ Missing Cost column"
assert "Dataset"  in engine.df.columns,  "❌ Missing Dataset column"
print(f"\n✅ Dataframe built: {len(engine.df)} rows × {len(engine.df.columns)} columns")

# Print all tables
engine.print_all()

# Save outputs
engine.save_csv("outputs/results.csv")
engine.save_answers("outputs/answers_sample.txt")

print("\n=== ALL METRICS ENGINE CHECKS PASSED ===")