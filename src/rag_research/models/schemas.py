from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class DatasetBundle:
    '''
    DatasetBundle is the output of your data collector. Every time you fetch data from Yahoo Finance, 
    you get back one DatasetBundle. 

    Think of it as a clean container that says  "here is everything about this dataset in one place."
    '''
    name: str
    ticker: str
    documents: List        # list of LangChain Document objects
    raw_text: str       # the original raw text you fed into the chunking process, useful for reference and debugging
    total_chars: int       #character count of the full dataset   
    total_tokens: int      # token count of the full dataset using tiktoken. This is what actually matters for cost and context window calculations


@dataclass
class MetricsResult:
    '''
    MetricsResult is the single most important dataclass in the project. 
    Every pipeline stage —> Baseline RAG, KV Cache, TurboQuant —> writes its results into a MetricsResult object. 
    The metrics engine then collects all of them and builds comparison tables.
    '''
    stage: str   #which pipeline produced this result. Values will be "Baseline RAG", "KV Cache (ctx=512)", "TurboQuant (8-bit)"
    dataset: str #which dataset this ran on. Values will be "AAPL Financial Statements", "MSFT Market News", "NVDA AI Data"
    query: str   #the exact query string. Keeping the full query lets you do per-query analysis later — maybe TurboQuant degrades on numerical queries but holds on open-ended ones.


    # Speed
    latency_seconds: float # Total wall-clock time from when the query starts to when the answer comes back. Measured with time.perf_counter()

    # Token usage
    input_tokens: int   # number of tokens in the input prompt
    output_tokens: int  # number of tokens in the output response
    embed_tokens: int   # number of tokens used for embedding

    # Cost
    total_cost_usd: float
    '''
    (input_tokens  / 1000 * 0.000150) +
    (output_tokens / 1000 * 0.000600) +
    (embed_tokens  / 1000 * 0.000020)
    '''

    # Answer
    answer: str
    answer_length: int
    chunks_retrieved: int
    context_length_tokens: int 

    # Memory
    memory_bytes: int #size of the FAISS vector index in bytes. Formula is num_vectors × EMBED_DIM × 4 (4 bytes per float32). TurboQuant reduces this by the compression ratio.
    kv_cache_size_bytes: int #estimated KV cache memory during generation. Formula is context_tokens × 2 × num_layers × head_dim × 2. The × 2 is for Keys and Values (that's what KV stands for). This is what explodes with long contexts.

    # TurboQuant specific
    compression_ratio: float = 1.0 # how much smaller the compressed index is vs the original. Baseline RAG = 1.0 (no compression). TurboQuant 8-bit = 4.0 (4x smaller). TurboQuant 4-bit = 8.0. TurboQuant 3-bit = ~10.7.
    bit_width: int = 32 #which quantization level produced this result. Default 32 for baseline (full float32 precision).

    # Quality scores 
    retrieval_accuracy_score: float = 0.0 #for Baseline RAG this is keyword overlap between query and retrieved chunks. For TurboQuant this is cosine similarity between original and compressed vectors — directly measures how much the compression distorted the vectors.
    answer_quality_score: float = 0.0 #heuristic score combining answer length, keyword overlap with query, and presence of numbers. Not perfect but gives you a comparable signal across all stages.

    # Error handling
    error: Optional[str] = None