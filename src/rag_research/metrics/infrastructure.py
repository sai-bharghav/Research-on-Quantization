# src/rag_research/metrics/infrastructure.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pandas as pd
from dataclasses import dataclass


# ── AWS GPU Instance Catalog ──────────────────────────────────
# Real AWS on-demand pricing as of 2026
# Source: aws.amazon.com/ec2/pricing/on-demand
GPU_INSTANCES = [
    {
        "name":          "g4dn.xlarge",
        "gpu":           "NVIDIA T4",
        "vram_gb":       16,
        "cost_per_hour": 0.526,
        "best_for":      "Small indexes, development, testing",
    },
    {
        "name":          "g5.xlarge",
        "gpu":           "NVIDIA A10G",
        "vram_gb":       24,
        "cost_per_hour": 1.006,
        "best_for":      "Medium indexes, production RAG",
    },
    {
        "name":          "g5.12xlarge",
        "gpu":           "NVIDIA A10G x4",
        "vram_gb":       96,
        "cost_per_hour": 5.672,
        "best_for":      "Large indexes, high throughput",
    },
    {
        "name":          "p4d.24xlarge",
        "gpu":           "NVIDIA A100 x8",
        "vram_gb":       320,
        "cost_per_hour": 32.77,
        "best_for":      "Very large indexes, enterprise scale",
    },
]

# Document scale factors
# How many times larger is a real deployment vs our research dataset
# Research dataset: ~34 chunks average across AAPL/MSFT/NVDA
# We scale the index sizes proportionally
SCALE_FACTORS = {
    "Research (current)":   1,
    "Small   (100K docs)":  3_000,
    "Medium  (1M docs)":    30_000,
    "Large   (10M docs)":   300_000,
    "Enterprise (100M)":    3_000_000,
}

# GPU memory overhead multiplier
# Index size x 2.5 = total GPU VRAM needed
# Accounts for:
#   1.0x  index itself
#   0.5x  FAISS search buffers
#   0.5x  query vectors and results batch
#   0.5x  OS and CUDA framework overhead
GPU_OVERHEAD = 2.5

# Baseline queries per second for float32 index on one GPU instance
# Conservative estimate — real production depends on batch size and hardware
BASELINE_QPS = 100


@dataclass
class IndexMetrics:
    """
    Holds all infrastructure metrics for one index configuration.
    One row in the comparison table.
    """
    label:                     str
    ticker:                    str
    index_bytes:               int
    index_kb:                  float
    compression_ratio:         float
    cosine_similarity:         float
    storage_type:              str
    gpu_vram_needed_gb:        float
    recommended_instance:      str
    recommended_gpu:           str
    instance_vram_gb:          float
    cost_per_hour:             float
    annual_cost_usd:           float
    queries_per_second:        int
    cost_per_million_queries:  float
    annual_saving_usd:         float
    saving_pct:                float


class InfrastructureAnalyzer:
    """
    Takes real index file sizes from save_indexes() and maps them
    to GPU instance requirements, annual costs, and throughput.

    Connects algorithm research to business impact.

    Input:  file_sizes dict from TurboQuantRAG.save_indexes()
    Output: comparison tables showing what each compression level
            actually costs to run in production
    """

    def __init__(self):
        self.results: list[IndexMetrics] = []

    # ── Core calculation methods ──────────────────────────────

    def _gpu_vram_needed(self, index_bytes: int) -> float:
        """
        GPU VRAM needed to hold this index in production.
        Formula: index_bytes x GPU_OVERHEAD / bytes_per_GB

        Why overhead of 2.5x?
        The index itself fits in 1x its size.
        FAISS needs additional memory for search buffers,
        temporary results, and the CUDA runtime.
        2.5x is a conservative production estimate.
        """
        return round((index_bytes * GPU_OVERHEAD) / (1024 ** 3), 6)

    def _recommend_instance(self, gpu_vram_gb: float) -> dict:
        """
        Returns cheapest AWS GPU instance that can hold this index.
        If index needs more than all instances, returns largest.
        """
        for instance in GPU_INSTANCES:
            if instance["vram_gb"] >= gpu_vram_gb:
                return instance
        return GPU_INSTANCES[-1]

    def _annual_cost(self, cost_per_hour: float) -> float:
        """Annual cost running 24 hours x 365 days."""
        return round(cost_per_hour * 24 * 365, 2)

    def _queries_per_second(
        self,
        index_bytes: int,
        baseline_bytes: int
    ) -> int:
        """
        Theoretical throughput scales inversely with index size.
        10.7x smaller index means 10.7x more queries per second
        from the same hardware — because less data to scan per query.

        Baseline: float32 index serves BASELINE_QPS = 100 QPS.
        """
        if index_bytes <= 0:
            return 0
        ratio = baseline_bytes / index_bytes
        return max(1, int(BASELINE_QPS * ratio))

    def _cost_per_million_queries(
        self,
        annual_cost: float,
        qps: int
    ) -> float:
        """
        Annual infrastructure cost divided by annual query capacity.
        Scaled to per-million-queries for readability.
        """
        annual_queries = qps * 60 * 60 * 24 * 365
        if annual_queries == 0:
            return 0.0
        return round((annual_cost / annual_queries) * 1_000_000, 6)

    # ── Main analysis method ──────────────────────────────────

    def analyze(self, ticker: str, file_sizes: dict) -> list:
        """
        Takes file_sizes from TurboQuantRAG.save_indexes()
        and computes all infrastructure metrics.

        Returns list of IndexMetrics — one per compression level.
        """
        metrics      = []
        baseline_bytes  = file_sizes["Float32"]["bytes"]
        baseline_annual = None

        for label, info in file_sizes.items():
            index_bytes = info["bytes"]

            gpu_vram    = self._gpu_vram_needed(index_bytes)
            instance    = self._recommend_instance(gpu_vram)
            ann_cost    = self._annual_cost(instance["cost_per_hour"])
            qps         = self._queries_per_second(index_bytes, baseline_bytes)
            cost_per_mq = self._cost_per_million_queries(ann_cost, qps)

            if baseline_annual is None:
                baseline_annual = ann_cost

            saving     = round(baseline_annual - ann_cost, 2)
            saving_pct = round((saving / baseline_annual * 100), 1) if baseline_annual > 0 else 0.0

            m = IndexMetrics(
                label                    = label,
                ticker                   = ticker,
                index_bytes              = index_bytes,
                index_kb                 = info["kb"],
                compression_ratio        = info["compression_ratio"],
                cosine_similarity        = info.get("cosine_similarity", 1.0) or 1.0,
                storage_type             = info["storage_type"],
                gpu_vram_needed_gb       = gpu_vram,
                recommended_instance     = instance["name"],
                recommended_gpu          = instance["gpu"],
                instance_vram_gb         = instance["vram_gb"],
                cost_per_hour            = instance["cost_per_hour"],
                annual_cost_usd          = ann_cost,
                queries_per_second       = qps,
                cost_per_million_queries = cost_per_mq,
                annual_saving_usd        = saving,
                saving_pct               = saving_pct,
            )
            metrics.append(m)

        self.results = metrics
        return metrics

    def analyze_all(self, all_file_sizes: dict) -> dict:
        """
        Runs analyze() for multiple tickers.
        all_file_sizes: {ticker: file_sizes_dict}
        Returns: {ticker: list[IndexMetrics]}
        """
        all_metrics = {}
        for ticker, file_sizes in all_file_sizes.items():
            all_metrics[ticker] = self.analyze(ticker, file_sizes)
        return all_metrics

    # ── Print methods ─────────────────────────────────────────

    def print_comparison_table(self, metrics: list, ticker: str) -> None:
        """
        Main comparison table — one row per compression level.
        Shows index size, GPU needed, annual cost, and saving.
        This is what goes in your presentation.
        """
        print(f"\n{'='*80}")
        print(f"  INFRASTRUCTURE COMPARISON — {ticker}")
        print(f"  What does each compression level cost to run in production?")
        print(f"{'='*80}")
        print(
            f"  {'Config':<12} "
            f"{'Index':>9} "
            f"{'Ratio':>7} "
            f"{'Vec Sim':>8} "
            f"{'GPU VRAM':>10} "
            f"{'Instance':<14} "
            f"{'Annual $':>10} "
            f"{'Saving':>10}"
        )
        print(f"  {'─'*78}")

        for m in metrics:
            saving_str = (
                f"${m.annual_saving_usd:,.0f} ({m.saving_pct}%)"
                if m.annual_saving_usd > 0
                else "baseline"
            )
            cosine_str = f"{m.cosine_similarity:.4f}" if m.cosine_similarity else "—"
            real_flag  = "" if m.storage_type == "float32" else \
                         " ✅" if m.storage_type == "native_faiss" else " 📐"
            print(
                f"  {m.label + real_flag:<14} "
                f"{m.index_kb:>7.2f} KB "
                f"{m.compression_ratio:>6.2f}x "
                f"{cosine_str:>8} "
                f"{m.gpu_vram_needed_gb * 1024:>8.4f} MB "
                f"{m.recommended_instance:<14} "
                f"${m.annual_cost_usd:>8,.0f} "
                f"{saving_str:>18}"
            )

        print(f"\n  ✅ = real FAISS compression   📐 = theoretical")

    def print_gpu_breakdown(self, metrics: list, ticker: str) -> None:
        """
        Shows GPU instance details for each compression level.
        Useful for infrastructure teams planning deployments.
        """
        print(f"\n{'='*80}")
        print(f"  GPU INSTANCE BREAKDOWN — {ticker}")
        print(f"  Which AWS GPU instance do you need at each compression level?")
        print(f"{'='*80}")

        for m in metrics:
            bar_fill = max(1, int(m.gpu_vram_needed_gb * 1024 / 10))
            bar      = "█" * min(bar_fill, 40)
            print(f"\n  {m.label} ({m.storage_type})")
            print(f"  Index size:       {m.index_kb:.2f} KB")
            print(f"  GPU VRAM needed:  {m.gpu_vram_needed_gb * 1024:.4f} MB  {bar}")
            print(f"  Instance:         {m.recommended_instance} "
                  f"({m.recommended_gpu}, {m.instance_vram_gb} GB VRAM)")
            print(f"  Cost/hour:        ${m.cost_per_hour}")
            print(f"  Annual cost:      ${m.annual_cost_usd:,.2f}")
            print(f"  Throughput:       {m.queries_per_second:,} queries/second")
            print(f"  Cost/1M queries:  ${m.cost_per_million_queries:.6f}")
            if m.annual_saving_usd > 0:
                print(f"  Annual saving:    ${m.annual_saving_usd:,.2f} "
                      f"({m.saving_pct}% vs float32)")

    def print_scale_analysis(self, metrics: list, ticker: str) -> None:
        """
        Shows annual cost at different deployment scales.
        This is the number that gets attention in a business presentation.

        Compares float32 baseline vs best real compression (4-bit)
        at each scale from research up to enterprise.
        """
        print(f"\n{'='*80}")
        print(f"  SCALE ANALYSIS — {ticker}")
        print(f"  Annual infrastructure cost at different document volumes")
        print(f"{'='*80}")

        baseline = next(m for m in metrics if m.label == "Float32")
        best     = next(
            (m for m in metrics if m.label == "4-bit"),
            metrics[-1]
        )

        print(f"\n  Comparing Float32 vs {best.label} compression ({best.compression_ratio}x)")
        print(f"  Current research dataset = {baseline.index_kb:.2f} KB index")
        print()
        print(
            f"  {'Scale':<26} "
            f"{'Float32 Cost':>14} "
            f"{best.label + ' Cost':>14} "
            f"{'Annual Saving':>15}"
        )
        print(f"  {'─'*72}")

        for scale_name, multiplier in SCALE_FACTORS.items():
            b_index_bytes = baseline.index_bytes  * multiplier
            t_index_bytes = best.index_bytes      * multiplier

            b_vram     = self._gpu_vram_needed(b_index_bytes)
            t_vram     = self._gpu_vram_needed(t_index_bytes)
            b_instance = self._recommend_instance(b_vram)
            t_instance = self._recommend_instance(t_vram)
            b_cost     = self._annual_cost(b_instance["cost_per_hour"])
            t_cost     = self._annual_cost(t_instance["cost_per_hour"])
            saving     = b_cost - t_cost

            print(
                f"  {scale_name:<26} "
                f"${b_cost:>12,.0f} "
                f"${t_cost:>12,.0f} "
                f"${saving:>13,.0f}"
            )

    def print_throughput_table(self, metrics: list, ticker: str) -> None:
        """
        Shows queries per second and daily user capacity
        at each compression level from the same hardware.
        """
        print(f"\n{'='*80}")
        print(f"  THROUGHPUT COMPARISON — {ticker}")
        print(f"  More compression = smaller index = faster search = more users")
        print(f"{'='*80}")

        baseline_qps = metrics[0].queries_per_second

        print(
            f"\n  {'Config':<12} "
            f"{'QPS':>8} "
            f"{'vs Baseline':>14} "
            f"{'Daily Users':>14} "
            f"{'Cost/1M Queries':>18}"
        )
        print(f"  {'─'*70}")

        for m in metrics:
            mult        = round(m.queries_per_second / baseline_qps, 1)
            mult_str    = f"{mult}x" if mult != 1.0 else "baseline"
            # Assume each user makes 10 queries per day
            daily_users = int(m.queries_per_second * 60 * 60 * 24 / 10)
            print(
                f"  {m.label:<12} "
                f"{m.queries_per_second:>8,} "
                f"{mult_str:>14} "
                f"{daily_users:>14,} "
                f"  ${m.cost_per_million_queries:>14.6f}"
            )

    def print_all(self, metrics: list, ticker: str) -> None:
        """Prints all four analysis tables for one ticker."""
        self.print_comparison_table(metrics, ticker)
        self.print_gpu_breakdown(metrics, ticker)
        self.print_throughput_table(metrics, ticker)
        self.print_scale_analysis(metrics, ticker)

    def print_cross_dataset_summary(self, all_metrics: dict) -> None:
        """
        Prints a summary across all three datasets.
        Shows that compression ratios and savings are consistent.
        This is your strongest research proof.
        """
        print(f"\n{'='*80}")
        print(f"  CROSS DATASET SUMMARY")
        print(f"  Compression is consistent across all three data types")
        print(f"{'='*80}")

        labels = ["Float32", "16-bit", "8-bit", "4-bit", "3-bit"]
        tickers = list(all_metrics.keys())

        # Index size table
        print(f"\n  Index sizes (KB):")
        print(
            f"  {'Config':<12} "
            + "".join(f"{t:>12}" for t in tickers)
            + f"  {'Compression':>12}"
        )
        print(f"  {'─'*60}")

        for label in labels:
            row = f"  {label:<12} "
            ratio = None
            for ticker in tickers:
                m = next(
                    (x for x in all_metrics[ticker] if x.label == label),
                    None
                )
                if m:
                    row += f"{m.index_kb:>10.2f} KB"
                    ratio = m.compression_ratio
                else:
                    row += f"{'—':>12}"
            row += f"  {ratio:>10.2f}x" if ratio else ""
            print(row)

        # Annual saving table
        print(f"\n  Annual infrastructure saving vs float32:")
        print(
            f"  {'Config':<12} "
            + "".join(f"{t:>18}" for t in tickers)
        )
        print(f"  {'─'*70}")

        for label in labels[1:]:  # skip Float32
            row = f"  {label:<12} "
            for ticker in tickers:
                m = next(
                    (x for x in all_metrics[ticker] if x.label == label),
                    None
                )
                if m and m.annual_saving_usd > 0:
                    row += f"  ${m.annual_saving_usd:>10,.2f} ({m.saving_pct}%)"
                elif m:
                    row += f"{'baseline':>18}"
                else:
                    row += f"{'—':>18}"
            print(row)

        # Cosine similarity table
        print(f"\n  Vector quality (cosine similarity) at each compression level:")
        print(
            f"  {'Config':<12} "
            + "".join(f"{t:>14}" for t in tickers)
        )
        print(f"  {'─'*56}")

        for label in labels:
            row = f"  {label:<12} "
            for ticker in tickers:
                m = next(
                    (x for x in all_metrics[ticker] if x.label == label),
                    None
                )
                if m:
                    cosine_str = (
                        f"{m.cosine_similarity:.4f}"
                        if m.cosine_similarity and m.cosine_similarity != 1.0
                        else "1.0000"
                    )
                    row += f"{cosine_str:>14}"
                else:
                    row += f"{'—':>14}"
            print(row)

    # ── Export ────────────────────────────────────────────────

    def save_csv(
        self,
        all_metrics: dict,
        path: str = "outputs/infrastructure_comparison.csv"
    ) -> None:
        """
        Saves all infrastructure metrics to CSV.
        One row per compression level per ticker.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rows = []
        for ticker, metrics in all_metrics.items():
            for m in metrics:
                rows.append({
                    "Ticker":                   ticker,
                    "Configuration":            m.label,
                    "Storage Type":             m.storage_type,
                    "Index Size (KB)":          m.index_kb,
                    "Compression Ratio":        m.compression_ratio,
                    "Cosine Similarity":        m.cosine_similarity,
                    "GPU VRAM Needed (GB)":     m.gpu_vram_needed_gb,
                    "Recommended Instance":     m.recommended_instance,
                    "Recommended GPU":          m.recommended_gpu,
                    "Instance VRAM (GB)":       m.instance_vram_gb,
                    "Cost Per Hour ($)":        m.cost_per_hour,
                    "Annual Cost ($)":          m.annual_cost_usd,
                    "Queries Per Second":       m.queries_per_second,
                    "Cost Per 1M Queries ($)":  m.cost_per_million_queries,
                    "Annual Saving ($)":        m.annual_saving_usd,
                    "Saving (%)":               m.saving_pct,
                })
        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
        print(f"\n[INFRA] ✅ Infrastructure comparison saved → {path}")