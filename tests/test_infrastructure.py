# tests/test_infrastructure.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_research.data.collector import DataCollector
from rag_research.pipelines.turboquant import TurboQuantRAG
from rag_research.metrics.infrastructure import InfrastructureAnalyzer

print("=== INFRASTRUCTURE ANALYSIS CHECK ===")
print("Builds real indexes, measures sizes, maps to GPU costs.\n")

collector = DataCollector()
pipeline  = TurboQuantRAG()
analyzer  = InfrastructureAnalyzer()

# ── Step 1: Build and save indexes for all datasets ───────────
print("[TEST] Building and saving indexes for all datasets...")
all_file_sizes = {}

datasets = [
    ("fetch_financial_statements", "AAPL"),
    ("fetch_market_news",          "MSFT"),
    ("fetch_ai_data",              "NVDA"),
]

for method, ticker in datasets:
    dataset = getattr(collector, method)(ticker)
    file_sizes = pipeline.save_indexes(dataset, output_dir="outputs/indexes")
    all_file_sizes[ticker] = file_sizes
    print(f"✅ {ticker} indexes saved")

# ── Step 2: Run infrastructure analysis ──────────────────────
print("\n[TEST] Running infrastructure analysis...")
all_metrics = analyzer.analyze_all(all_file_sizes)
print(f"✅ Analysis complete: {sum(len(v) for v in all_metrics.values())} metric rows")

# ── Step 3: Assertions ────────────────────────────────────────
print("\n[TEST] Running assertions...")

for ticker, metrics in all_metrics.items():

    # Should have 5 rows: Float32, 16-bit, 8-bit, 4-bit, 3-bit
    assert len(metrics) == 5, \
        f"❌ {ticker} should have 5 rows, got {len(metrics)}"

    baseline = metrics[0]
    assert baseline.label == "Float32", \
        f"❌ {ticker} first row should be Float32"
    assert baseline.annual_saving_usd == 0.0, \
        f"❌ {ticker} Float32 should have zero saving"

    # Compression ratios should increase
    ratios = [m.compression_ratio for m in metrics]
    for i in range(1, len(ratios)):
        assert ratios[i] >= ratios[i-1], \
            f"❌ {ticker} compression should increase: {ratios}"

    # Index sizes should decrease
    sizes = [m.index_bytes for m in metrics]
    for i in range(1, len(sizes)):
        assert sizes[i] < sizes[i-1], \
            f"❌ {ticker} index size should decrease: {sizes}"

    # Annual cost should decrease or stay same as index shrinks
    costs = [m.annual_cost_usd for m in metrics]
    assert costs[-1] <= costs[0], \
        f"❌ {ticker} most compressed should not cost more than baseline"

    # QPS should increase as index shrinks
    qps_values = [m.queries_per_second for m in metrics]
    assert qps_values[-1] > qps_values[0], \
        f"❌ {ticker} QPS should increase with compression"

    print(f"✅ {ticker} all assertions passed")

# ── Step 4: Print all tables ──────────────────────────────────
print("\n[TEST] Printing analysis tables...")

for ticker, metrics in all_metrics.items():
    analyzer.print_all(metrics, ticker)

# Cross dataset summary
analyzer.print_cross_dataset_summary(all_metrics)

# ── Step 5: Save CSV ──────────────────────────────────────────
analyzer.save_csv(all_metrics, "outputs/infrastructure_comparison.csv")

# Verify CSV was created
assert os.path.exists("outputs/infrastructure_comparison.csv"), \
    "❌ infrastructure_comparison.csv not created"
print(f"\n✅ CSV saved and verified")

# ── Step 6: Quick sanity check on numbers ────────────────────
print("\n[TEST] Sanity checking key numbers...")

aapl_metrics = all_metrics["AAPL"]
float32_m    = next(m for m in aapl_metrics if m.label == "Float32")
bit4_m       = next(m for m in aapl_metrics if m.label == "4-bit")
bit3_m       = next(m for m in aapl_metrics if m.label == "3-bit")

# 4-bit should be 8x smaller
assert abs(bit4_m.compression_ratio - 8.0) < 0.1, \
    f"❌ 4-bit compression should be ~8x, got {bit4_m.compression_ratio}"

# 4-bit QPS should be ~8x higher
assert bit4_m.queries_per_second >= float32_m.queries_per_second * 7, \
    f"❌ 4-bit QPS should be ~8x higher"

# 3-bit should be 10.67x smaller
assert abs(bit3_m.compression_ratio - 10.67) < 0.1, \
    f"❌ 3-bit compression should be ~10.67x"

print(f"✅ AAPL 4-bit compression: {bit4_m.compression_ratio}x")
print(f"✅ AAPL 4-bit QPS: {bit4_m.queries_per_second:,} vs baseline {float32_m.queries_per_second:,}")
print(f"✅ AAPL 3-bit compression: {bit3_m.compression_ratio}x (theoretical)")
print(f"✅ AAPL 4-bit annual saving: ${bit4_m.annual_saving_usd:,.2f} ({bit4_m.saving_pct}%)")

print("\n=== ALL INFRASTRUCTURE CHECKS PASSED ===")