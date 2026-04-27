# tests/test_collector.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_research.data.collector import DataCollector
from rag_research.models.schemas import DatasetBundle

print("=== COLLECTOR CHECK ===")

collector = DataCollector()

# ── Fetch all three datasets ──────────────────────────────────
aapl = collector.fetch_financial_statements("AAPL")
msft = collector.fetch_market_news("MSFT")
nvda = collector.fetch_ai_data("NVDA")

# ── AAPL assertions ───────────────────────────────────────────
print("\n[TEST] Checking AAPL...")
assert isinstance(aapl, DatasetBundle),          "❌ AAPL should return DatasetBundle"
assert aapl.ticker == "AAPL",                    "❌ AAPL ticker mismatch"
assert len(aapl.documents) >= 5,                 "❌ AAPL should have at least 5 chunks"
assert aapl.total_chars > 1000,                  "❌ AAPL too little data"
assert aapl.total_tokens > 200,                  "❌ AAPL too few tokens"
assert aapl.name == "AAPL Financial Statements", "❌ AAPL name mismatch"
assert aapl.documents[0].metadata["type"]   == "financial_statement", "❌ AAPL wrong type"
assert aapl.documents[0].metadata["ticker"] == "AAPL",                "❌ AAPL wrong ticker in metadata"
assert aapl.documents[0].metadata["source"] == "AAPL_financials",     "❌ AAPL wrong source"
for doc in aapl.documents:
    assert len(doc.page_content) <= 900, f"❌ AAPL chunk too large: {len(doc.page_content)}"
print(f"✅ AAPL Financials: {len(aapl.documents)} chunks | {aapl.total_tokens:,} tokens | {aapl.total_chars:,} chars")
print(f"   Metadata: {aapl.documents[0].metadata}")
print(f"   First chunk preview: {aapl.documents[0].page_content[:80]}...")

# ── MSFT assertions ───────────────────────────────────────────
print("\n[TEST] Checking MSFT...")
assert isinstance(msft, DatasetBundle),          "❌ MSFT should return DatasetBundle"
assert msft.ticker == "MSFT",                    "❌ MSFT ticker mismatch"
assert len(msft.documents) >= 5,                 "❌ MSFT should have at least 5 chunks"
assert msft.total_chars > 1000,                  "❌ MSFT too little data"
assert msft.total_tokens > 200,                  "❌ MSFT too few tokens"
assert msft.name == "MSFT Market News",          "❌ MSFT name mismatch"
assert msft.documents[0].metadata["type"]   == "market_news", "❌ MSFT wrong type"
assert msft.documents[0].metadata["ticker"] == "MSFT",        "❌ MSFT wrong ticker in metadata"
assert msft.documents[0].metadata["source"] == "MSFT_news",   "❌ MSFT wrong source"
for doc in msft.documents:
    assert len(doc.page_content) <= 500, f"❌ MSFT chunk too large: {len(doc.page_content)}"
print(f"✅ MSFT News:       {len(msft.documents)} chunks | {msft.total_tokens:,} tokens | {msft.total_chars:,} chars")
print(f"   Metadata: {msft.documents[0].metadata}")
print(f"   First chunk preview: {msft.documents[0].page_content[:80]}...")

# ── NVDA assertions ───────────────────────────────────────────
print("\n[TEST] Checking NVDA...")
assert isinstance(nvda, DatasetBundle),          "❌ NVDA should return DatasetBundle"
assert nvda.ticker == "NVDA",                    "❌ NVDA ticker mismatch"
assert len(nvda.documents) >= 5,                 "❌ NVDA should have at least 5 chunks"
assert nvda.total_chars > 1000,                  "❌ NVDA too little data"
assert nvda.total_tokens > 200,                  "❌ NVDA too few tokens"
assert nvda.name == "NVDA AI Data",              "❌ NVDA name mismatch"
assert nvda.documents[0].metadata["type"]   == "ai_company_data", "❌ NVDA wrong type"
assert nvda.documents[0].metadata["ticker"] == "NVDA",            "❌ NVDA wrong ticker in metadata"
assert nvda.documents[0].metadata["source"] == "NVDA_ai_data",    "❌ NVDA wrong source"
for doc in nvda.documents:
    assert len(doc.page_content) <= 700, f"❌ NVDA chunk too large: {len(doc.page_content)}"
print(f"✅ NVDA AI Data:    {len(nvda.documents)} chunks | {nvda.total_tokens:,} tokens | {nvda.total_chars:,} chars")
print(f"   Metadata: {nvda.documents[0].metadata}")
print(f"   First chunk preview: {nvda.documents[0].page_content[:80]}...")

# ── Cross dataset checks ──────────────────────────────────────
print("\n[TEST] Cross dataset checks...")

# All three should be different datasets
assert aapl.name != msft.name != nvda.name,      "❌ Dataset names should be unique"

# AAPL should have more tokens than MSFT news (financial data is denser)
assert aapl.total_tokens > msft.total_tokens,    "❌ AAPL financials should be denser than news"

# All documents should have non-empty content
for bundle in [aapl, msft, nvda]:
    for doc in bundle.documents:
        assert len(doc.page_content.strip()) > 0, f"❌ Empty chunk found in {bundle.name}"

print(f"✅ All dataset names unique")
print(f"✅ AAPL denser than MSFT: {aapl.total_tokens:,} vs {msft.total_tokens:,} tokens")
print(f"✅ No empty chunks across any dataset")

# ── Summary ───────────────────────────────────────────────────
print("\n[TEST] Summary:")
print(f"   AAPL: {len(aapl.documents):>3} chunks | {aapl.total_tokens:>6,} tokens | type: {aapl.documents[0].metadata['type']}")
print(f"   MSFT: {len(msft.documents):>3} chunks | {msft.total_tokens:>6,} tokens | type: {msft.documents[0].metadata['type']}")
print(f"   NVDA: {len(nvda.documents):>3} chunks | {nvda.total_tokens:>6,} tokens | type: {nvda.documents[0].metadata['type']}")

print("\n=== ALL COLLECTOR CHECKS PASSED ===")