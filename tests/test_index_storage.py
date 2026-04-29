# tests/test_index_storage.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_research.data.collector import DataCollector
from rag_research.pipelines.turboquant import TurboQuantRAG

print("=== INDEX STORAGE CHECK ===")
print("Builds and saves real FAISS indexes at each bit width.")
print("Measures actual vector data bytes — not file size.")
print("File size includes FAISS metadata overhead (~81 bytes)")
print("Vector data bytes gives exact compression ratios: 2x, 4x, 8x\n")

collector  = DataCollector()
pipeline   = TurboQuantRAG()

# ── Test on all three datasets ────────────────────────────────
datasets = [
    ("fetch_financial_statements", "AAPL"),
    ("fetch_market_news",          "MSFT"),
    ("fetch_ai_data",              "NVDA"),
]

all_sizes = {}

for method, ticker in datasets:
    dataset    = getattr(collector, method)(ticker)
    file_sizes = pipeline.save_indexes(dataset, output_dir="outputs/indexes")
    all_sizes[ticker] = file_sizes

    # ── Assertions per dataset ────────────────────────────────
    print(f"\n[TEST] Checking {ticker} compression ratios...")

    float32_bytes = file_sizes["Float32"]["bytes"]

    # 16-bit: exactly 2x smaller (float32 → float16)
    assert file_sizes["16-bit"]["bytes"] < float32_bytes, \
        f"❌ {ticker} 16-bit should be smaller than float32"
    assert abs(file_sizes["16-bit"]["compression_ratio"] - 2.0) < 0.1, \
        f"❌ {ticker} 16-bit should be ~2x, got {file_sizes['16-bit']['compression_ratio']}"

    # 8-bit: exactly 4x smaller
    assert file_sizes["8-bit"]["bytes"] < file_sizes["16-bit"]["bytes"], \
        f"❌ {ticker} 8-bit should be smaller than 16-bit"
    assert abs(file_sizes["8-bit"]["compression_ratio"] - 4.0) < 0.1, \
        f"❌ {ticker} 8-bit should be ~4x, got {file_sizes['8-bit']['compression_ratio']}"

    # 4-bit: exactly 8x smaller
    assert file_sizes["4-bit"]["bytes"] < file_sizes["8-bit"]["bytes"], \
        f"❌ {ticker} 4-bit should be smaller than 8-bit"
    assert abs(file_sizes["4-bit"]["compression_ratio"] - 8.0) < 0.1, \
        f"❌ {ticker} 4-bit should be ~8x, got {file_sizes['4-bit']['compression_ratio']}"

    # 3-bit: theoretical, 10.67x
    assert file_sizes["3-bit"]["bytes"] < file_sizes["4-bit"]["bytes"], \
        f"❌ {ticker} 3-bit theoretical should be smaller than 4-bit"
    assert abs(file_sizes["3-bit"]["compression_ratio"] - 10.67) < 0.1, \
        f"❌ {ticker} 3-bit should be ~10.67x, got {file_sizes['3-bit']['compression_ratio']}"

    print(f"✅ {ticker} all compression ratios correct")
    for label, info in file_sizes.items():
        real_label = (
            "✅ real"         if info["storage_type"] == "native_faiss"  else
            "📐 theoretical"  if info["storage_type"] == "theoretical"   else
            "📌 baseline"
        )
        cosine = info.get("cosine_similarity", "—")
        cosine_str = f"{cosine:.4f}" if isinstance(cosine, float) else str(cosine)
        print(
            f"   {label:<8} → "
            f"{info['kb']:>8.2f} KB | "
            f"{info['compression_ratio']:>6.2f}x | "
            f"cosine={cosine_str} | "
            f"{real_label}"
        )

# ── Check files exist on disk ─────────────────────────────────
print(f"\n[TEST] Checking files exist on disk...")
for ticker, file_sizes in all_sizes.items():
    for label, info in file_sizes.items():
        if info["path"] is not None:
            assert os.path.exists(info["path"]), \
                f"❌ File not found: {info['path']}"
            print(f"   ✅ {ticker} {label}: {info['path']}")
        else:
            print(f"   ℹ️  {ticker} {label}: theoretical — no file (expected)")

# ── Cross dataset compression consistency ─────────────────────
print(f"\n[TEST] Checking compression consistency across datasets...")
for label in ["16-bit", "8-bit", "4-bit", "3-bit"]:
    ratios = [all_sizes[t][label]["compression_ratio"] for t in ["AAPL", "MSFT", "NVDA"]]
    max_diff = max(ratios) - min(ratios)
    assert max_diff < 0.1, \
        f"❌ {label} compression ratio inconsistent across datasets: {ratios}"
    print(f"   ✅ {label}: AAPL={ratios[0]}x MSFT={ratios[1]}x NVDA={ratios[2]}x — consistent")

# ── Summary table ─────────────────────────────────────────────
print(f"\n{'='*72}")
print(f"  FINAL SUMMARY — Index sizes across all datasets")
print(f"{'='*72}")
print(f"  {'Config':<12} {'AAPL':>10} {'MSFT':>10} {'NVDA':>10} {'Compression':>14}")
print(f"  {'─'*58}")
for label in ["Float32", "16-bit", "8-bit", "4-bit", "3-bit"]:
    aapl_kb  = all_sizes["AAPL"][label]["kb"]
    msft_kb  = all_sizes["MSFT"][label]["kb"]
    nvda_kb  = all_sizes["NVDA"][label]["kb"]
    ratio    = all_sizes["AAPL"][label]["compression_ratio"]
    print(
        f"  {label:<12} "
        f"{aapl_kb:>8.2f} KB "
        f"{msft_kb:>8.2f} KB "
        f"{nvda_kb:>8.2f} KB "
        f"{ratio:>13.2f}x"
    )

print("\n=== ALL INDEX STORAGE CHECKS PASSED ===")