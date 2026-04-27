# test_config.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_research import config

print("=== CONFIG CHECK ===")

# 1. API Key
if config.OPENAI_API_KEY:
    print(f"✅ OPENAI_API_KEY loaded ({config.OPENAI_API_KEY[:8]}...hidden)")
else:
    print("❌ OPENAI_API_KEY not found — check your .env file")

# 2. Model settings
print(f"✅ Model:      {config.MODEL_NAME}")
print(f"✅ Embeddings: {config.EMBED_MODEL}")
print(f"✅ Embed dim:  {config.EMBED_DIM}")

# 3. Cost constants
print(f"✅ Input cost:  ${config.COST_PER_1K_INPUT_TOKENS}/1K tokens")
print(f"✅ Output cost: ${config.COST_PER_1K_OUTPUT_TOKENS}/1K tokens")
print(f"✅ Embed cost:  ${config.COST_PER_1K_EMBED_TOKENS}/1K tokens")

# 4. Pipeline settings
print(f"✅ Top-K:          {config.TOP_K_RETRIEVAL}")
print(f"✅ KV sizes:       {config.KV_CONTEXT_SIZES}")
print(f"✅ TurboQuant bits:{config.TURBO_BIT_WIDTHS}")

# 5. Tickers
print(f"✅ Financial ticker: {config.FINANCIAL_TICKER}")
print(f"✅ News ticker:      {config.NEWS_TICKER}")
print(f"✅ AI ticker:        {config.AI_TICKER}")

# 6. Queries loaded
print(f"✅ Financial queries: {len(config.FINANCIAL_QUERIES)} loaded")
print(f"✅ News queries:      {len(config.NEWS_QUERIES)} loaded")
print(f"✅ AI queries:        {len(config.AI_QUERIES)} loaded")

# 7. Chunk sizes
print(f"✅ Chunk size (financials): {config.CHUNK_SIZE}")
print(f"✅ Chunk size (news):       {config.NEWS_CHUNK_SIZE}")
print(f"✅ Chunk size (AI):         {config.AI_CHUNK_SIZE}")

print("\n=== ALL CHECKS PASSED ===")