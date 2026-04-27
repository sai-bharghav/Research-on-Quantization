import os 
from dotenv import load_dotenv

load_dotenv()

# API keys
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY',"")

if OPENAI_API_KEY == "":
    raise ValueError("OPENAI_API_KEY is not set. Please set it in the .env file or as an environment variable.")

# Models name wer will be using

MODEL_NAME = 'gpt-4o-mini'
EMBED_MODEL = 'text-embedding-3-small'
EMBED_DIM = 1536

# Let's go with cost per 1K tokens for gpt-4o-mini, which is $0.00015 for input and $0.0006 for output
COST_PER_1K_INPUT_TOKENS = 0.000150
COST_PER_1K_OUTPUT_TOKENS = 0.000600
COST_PER_1K_EMBED_TOKENS=0.000020


# chunking parameters
'''
Financial Statements are dense and structured, a single table row might refernece three other rows. 800 characters 
keeps related information together.

News articles are more verbose and less structured, so we use smaller chunks to capture finer details. 
The smaller overlap for news helps avoid redundancy while still maintaining context.
'''
CHUNK_SIZE         = 800
CHUNK_OVERLAP      = 100
NEWS_CHUNK_SIZE    = 400
NEWS_CHUNK_OVERLAP = 5
AI_CHUNK_SIZE    = 600    # between financial (800) and news (400)
AI_CHUNK_OVERLAP = 75     # proportional overlap to chunk size, slightly less than financial to balance redundancy and context retention for AI-domain data which is moderately dense and structured.

# Pipeline parameters
TOP_K_RETRIEVAL  = 3 
KV_CONTEXT_SIZES = [512, 1024, 2048, 4096] # For stage 2 experiment, we will be running the same query for all these tokens of context. Each doubling roughly increases the KV cache memory and increases cost linearly, cannot say the same for answer quality(it plateaus or stays constant). The point where quality flattens but cost continues to increase is the choke spot for KV cache context size.
TURBO_BIT_WIDTHS = [16, 8, 4, 3] # For  Stage 3 experiment design. 16-bit is the industry standard baseline, nearly identical to float32. 8-bit is where most production quantization runs today. 4-bit is aggressive but TurboQuant claims to handle it. 3-bit is the paper's headline claim. You're measuring whether quality actually holds at each level.

# Tickers
FINANCIAL_TICKER = "AAPL" # Used for dataset 1: financial statements
NEWS_TICKER      = "MSFT" # Used for dataset 2: market news
AI_TICKER        = "NVDA"    # Dataset 3 — AI-domain specific data

# Queries 
FINANCIAL_QUERIES = [
    "What is the revenue growth trend for AAPL over the last 3 years?",
    "How has AAPL's gross profit margin changed recently?",
    "What are AAPL's total operating expenses?",
    "Describe AAPL's net income performance.",
    "What is AAPL's EBITDA trend?",
    "What has AAPL spent on AI and R&D investment?",
    "How is AAPL's AI strategy reflected in their financials?",
]

NEWS_QUERIES = [
    "What are the latest developments for Microsoft?",
    "Has there been any news about MSFT acquisitions or partnerships?",
    "What do analysts say about Microsoft's AI strategy?",
    "Are there any regulatory concerns mentioned for MSFT?",
    "What is the market sentiment around Microsoft recently?",
    "What AI products has Microsoft announced recently?",
    "How is Microsoft's Copilot performing in the market?",
]

AI_QUERIES = [
    "What is NVDA's revenue from data center and AI chips?",
    "How has Nvidia's gross margin changed with AI demand?",
    "What do analysts say about Nvidia's AI dominance?",
    "Are there any supply chain risks mentioned for NVDA?",
    "What is Nvidia's competitive position in the AI chip market?",
]