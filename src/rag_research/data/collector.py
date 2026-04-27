# src/rag_research/data/collector.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import tiktoken

from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag_research import config
from rag_research.models.schemas import DatasetBundle


# =============================================================================
# HARDCODED INVESTMENT DATA
# Three datasets — each stresses the RAG pipeline differently:
#   AAPL — long dense financial statements  → stresses context length + KV cache
#   MSFT — market news and sentiment        → stresses retrieval speed + semantics
#   NVDA — AI company mix of both           → stresses compression + accuracy
# =============================================================================

AAPL_FINANCIAL_DATA = """
=== AAPL INCOME STATEMENT ===
Metric                        2024                2023                2022
Total Revenue:                $391,035,000,000    $383,285,000,000    $394,328,000,000
Cost of Revenue:              $210,352,000,000    $214,137,000,000    $223,546,000,000
Gross Profit:                 $180,683,000,000    $169,148,000,000    $170,782,000,000
Gross Profit Margin:          46.2%               44.1%               43.3%
Operating Expenses:           $57,467,000,000     $54,847,000,000     $51,345,000,000
R&D Expenses:                 $31,370,000,000     $29,915,000,000     $26,251,000,000
SG&A Expenses:                $26,097,000,000     $24,932,000,000     $25,094,000,000
Operating Income:             $123,216,000,000    $114,301,000,000    $119,437,000,000
Operating Margin:             31.5%               29.8%               30.3%
Net Income:                   $93,736,000,000     $96,995,000,000     $99,803,000,000
Earnings Per Share (EPS):     $6.11               $6.16               $6.15
EBITDA:                       $134,661,000,000    $125,820,000,000    $130,101,000,000

=== AAPL BALANCE SHEET ===
Metric                        2024                2023
Total Assets:                 $364,980,000,000    $352,583,000,000
Current Assets:               $152,987,000,000    $143,566,000,000
Cash and Equivalents:         $29,965,000,000     $29,965,000,000
Short Term Investments:       $35,228,000,000     $31,590,000,000
Accounts Receivable:          $33,410,000,000     $29,508,000,000
Inventories:                  $7,286,000,000      $6,331,000,000
Total Liabilities:            $308,030,000,000    $290,437,000,000
Current Liabilities:          $176,392,000,000    $145,308,000,000
Accounts Payable:             $68,960,000,000     $62,611,000,000
Total Debt:                   $104,590,000,000    $109,280,000,000
Long Term Debt:               $85,750,000,000     $95,281,000,000
Total Equity:                 $56,950,000,000     $62,146,000,000
Retained Earnings:            $-19,154,000,000    $-214,000,000

=== AAPL CASH FLOW STATEMENT ===
Metric                        2024                2023
Operating Cash Flow:          $118,254,000,000    $113,881,000,000
Capital Expenditures:         $9,447,000,000      $10,959,000,000
Free Cash Flow:               $108,807,000,000    $102,922,000,000
Dividends Paid:               $15,234,000,000     $15,025,000,000
Share Buybacks:               $94,949,000,000     $77,550,000,000
Net Change in Cash:           $-2,263,000,000     $-10,497,000,000
Depreciation & Amortization:  $11,445,000,000     $11,519,000,000

=== AAPL COMPANY OVERVIEW ===
Sector:                       Technology
Industry:                     Consumer Electronics
Market Cap:                   $3,500,000,000,000
P/E Ratio:                    33.2
Forward P/E:                  29.8
Price to Sales:                8.95
Price to Book:                 61.4
Revenue (TTM):                $391,035,000,000
Gross Margins:                46.2%
Operating Margins:            31.5%
Net Profit Margins:           23.97%
Return on Equity:             160.6%
Return on Assets:             25.7%
Debt to Equity:               151.8%
Current Ratio:                0.87
52 Week High:                 $237.23
52 Week Low:                  $164.08
Beta:                         1.24
Dividend Yield:               0.44%
Employee Count:               161,000

Business Summary:
Apple Inc. designs, manufactures, and markets smartphones, personal computers, tablets,
wearables, and accessories worldwide. The company offers iPhone, Mac, iPad, and wearables
including Apple Watch and AirPods. Apple also provides services including AppleCare, iCloud,
Apple TV+, Apple Music, Apple Arcade, and Apple Pay. Services revenue reached $96.2 billion
in FY2024, growing 13% year over year and now representing 24.6% of total revenue.
The company has made significant investments in AI with Apple Intelligence features launched
across its device ecosystem in 2024. Apple operates 518 retail stores in 25 countries and
sells through carrier partners, resellers, and its online store. The company generates
approximately 57% of revenue from international markets.

=== AAPL KEY RATIOS AND METRICS ===
Revenue Growth (YoY):         2.0% in 2024, -2.8% in 2023, 7.8% in 2022
Net Income Growth (YoY):      -3.4% in 2024, -2.8% in 2023, 5.4% in 2022
EPS Growth (YoY):             -0.8% in 2024, 0.2% in 2023, 8.2% in 2022
Services Revenue:             $96,169,000,000 in 2024, growing 13% YoY
iPhone Revenue:               $201,183,000,000 in 2024, 51.5% of total
Mac Revenue:                  $29,984,000,000 in 2024
iPad Revenue:                 $26,694,000,000 in 2024
Wearables Revenue:            $37,005,000,000 in 2024
Americas Revenue:             $167,045,000,000 in 2024
Europe Revenue:               $101,329,000,000 in 2024
Greater China Revenue:        $66,952,000,000 in 2024, declined 8% YoY
"""

MSFT_NEWS_DATA = """
=== MSFT NEWS ARTICLE 1 ===
Title: Microsoft Reports Strong Q2 FY2025 Results Driven by Azure AI Growth
Published: 2025-01-29
Summary: Microsoft reported quarterly revenue of $69.6 billion, up 12% year over year.
Azure and other cloud services grew 31% driven by AI workloads. CEO Satya Nadella highlighted
that AI services are now a significant contributor to Azure growth, with over 53,000 Azure
AI customers. Microsoft 365 Copilot adoption accelerated with commercial seats growing 3x
quarter over quarter. The company raised full year guidance citing sustained AI demand.

=== MSFT NEWS ARTICLE 2 ===
Title: Microsoft Expands Copilot AI Across Enterprise Products
Published: 2025-02-14
Summary: Microsoft announced new Copilot capabilities integrated across Teams, Outlook,
Word, Excel, and PowerPoint. The AI assistant now supports autonomous task completion,
meeting summarization, and real-time document collaboration. Enterprise customers report
average productivity gains of 30% on repetitive tasks. GitHub Copilot crossed 1.8 million
paid subscribers, making it the most widely used AI coding assistant in the market.

=== MSFT NEWS ARTICLE 3 ===
Title: Microsoft and OpenAI Deepen Strategic Partnership
Published: 2025-03-05
Summary: Microsoft confirmed an extended multi-year partnership with OpenAI valued at
over $13 billion total commitment. The deal gives Microsoft exclusive cloud rights for
OpenAI models and priority access to new model releases. Microsoft Azure is the exclusive
cloud provider for OpenAI training infrastructure. Analysts estimate the OpenAI partnership
contributes $3-4 billion annually to Azure revenue and is a key competitive differentiator
against Google Cloud and Amazon AWS in the enterprise AI market.

=== MSFT NEWS ARTICLE 4 ===
Title: Analysts Raise Microsoft Price Targets Citing AI Monetization
Published: 2025-03-18
Summary: Multiple Wall Street analysts raised price targets for Microsoft citing accelerating
AI monetization across its product portfolio. Morgan Stanley set a $550 target, Goldman Sachs
raised to $520, and JPMorgan increased to $530. Key bull thesis includes Azure AI growing
faster than anticipated, Copilot enterprise adoption exceeding expectations, and Microsoft
gaming division stabilizing after Activision integration. Bears cite valuation stretched at
35x forward earnings and potential OpenAI dependency risk.

=== MSFT NEWS ARTICLE 5 ===
Title: Microsoft Azure Gains Market Share in Enterprise Cloud
Published: 2025-04-02
Summary: Gartner reported Microsoft Azure gained 2 percentage points of enterprise cloud
market share in 2024, reaching 24% of the market compared to AWS at 31% and Google Cloud
at 11%. Azure growth is predominantly driven by AI and machine learning workloads. Microsoft
hybrid cloud strategy combining on-premise Windows Server with Azure is resonating with
regulated industries including financial services, healthcare, and government. Azure Arc now
manages over 30,000 customer environments across hybrid and multi-cloud deployments.

=== MSFT NEWS ARTICLE 6 ===
Title: Microsoft Faces EU Regulatory Scrutiny Over Teams Bundling
Published: 2025-04-10
Summary: The European Commission opened a formal investigation into Microsoft Teams bundling
practices with Microsoft 365. The EU alleges Microsoft leverages its dominant position in
productivity software to unfairly advantage Teams over competitors like Slack and Zoom.
Microsoft previously unbundled Teams from Microsoft 365 in Europe in September 2023 but
regulators argue this was insufficient. The company faces potential fines of up to 10% of
global annual revenue if found in violation of EU competition law.

=== MSFT NEWS ARTICLE 7 ===
Title: Microsoft Gaming Division Reports First Profitable Quarter Post-Activision
Published: 2025-04-15
Summary: Microsoft Gaming reported its first profitable quarter since completing the $69
billion Activision Blizzard acquisition in October 2023. Gaming revenue reached $8.9 billion,
up 61% year over year including Activision. Call of Duty remains the top-selling franchise.
Xbox Game Pass reached 34 million subscribers. Microsoft confirmed Call of Duty will remain
on PlayStation as part of the regulatory approval conditions. CEO Phil Spencer outlined plans
to bring more Activision titles to Game Pass in the coming quarters.
"""

NVDA_AI_DATA = """
=== NVDA INCOME STATEMENT ===
Metric                        FY2025              FY2024              FY2023
Total Revenue:                $130,497,000,000    $60,922,000,000     $26,974,000,000
Revenue Growth YoY:           114.2%              125.9%              -16.2%
Cost of Revenue:              $38,083,000,000     $16,621,000,000     $11,618,000,000
Gross Profit:                 $92,414,000,000     $44,301,000,000     $15,356,000,000
Gross Margin:                 70.8%               72.7%               56.9%
Operating Expenses:           $10,698,000,000     $11,329,000,000     $11,132,000,000
R&D Expenses:                 $12,914,000,000     $8,675,000,000      $7,339,000,000
Operating Income:             $81,716,000,000     $32,972,000,000     $4,224,000,000
Operating Margin:             62.6%               54.1%               15.7%
Net Income:                   $72,880,000,000     $29,760,000,000     $4,368,000,000
Net Profit Margin:            55.9%               48.8%               16.2%
EPS (Diluted):                $2.94               $1.19               $0.17
EBITDA:                       $84,208,000,000     $34,988,000,000     $5,848,000,000

=== NVDA REVENUE BY SEGMENT ===
Segment                       FY2025              FY2024
Data Center:                  $115,168,000,000    $47,532,000,000
Data Center Growth:           142.3% YoY
Gaming:                       $11,446,000,000     $10,448,000,000
Professional Visualization:   $1,873,000,000      $1,553,000,000
Automotive:                   $1,695,000,000      $1,091,000,000
OEM and Other:                $315,000,000        $298,000,000

=== NVDA BALANCE SHEET ===
Metric                        FY2025              FY2024
Total Assets:                 $111,601,000,000    $65,728,000,000
Cash and Equivalents:         $8,589,000,000      $7,280,000,000
Short Term Investments:       $24,264,000,000     $18,704,000,000
Total Liquidity:              $43,210,000,000     $25,984,000,000
Total Liabilities:            $30,012,000,000     $22,070,000,000
Total Equity:                 $81,589,000,000     $42,978,000,000
Total Debt:                   $8,462,000,000      $8,458,000,000

=== NVDA CASH FLOW STATEMENT ===
Metric                        FY2025              FY2024
Operating Cash Flow:          $64,089,000,000     $28,000,000,000
Capital Expenditures:         $3,204,000,000      $1,069,000,000
Free Cash Flow:               $60,885,000,000     $26,931,000,000
Share Buybacks:               $33,714,000,000     $9,533,000,000

=== NVDA COMPANY OVERVIEW ===
Sector:                       Technology
Industry:                     Semiconductors and AI Infrastructure
Market Cap:                   $2,800,000,000,000
P/E Ratio:                    35.8
Forward P/E:                  28.4
Revenue (TTM):                $130,497,000,000
Gross Margins:                70.8%
Operating Margins:            62.6%
52 Week High:                 $153.13
52 Week Low:                  $75.61
Employee Count:               36,000

Business Summary:
NVIDIA Corporation provides graphics, compute, and networking solutions worldwide.
The company operates through two segments: Compute and Networking, and Graphics.
NVIDIA dominates the AI infrastructure market with over 80% market share in AI training
chips. The H100 and H200 Tensor Core GPUs are the primary workhorses for large language
model training at hyperscalers including Microsoft, Google, Amazon, and Meta.
The Blackwell architecture launched in FY2025 represents the next generation of AI compute,
offering 4x the training performance of Hopper. NVIDIA CUDA ecosystem with over 4 million
developers creates a significant switching cost moat. The company's NVLink interconnect
technology enables multi-GPU scaling critical for frontier AI model training.
Data center revenue now represents 88.3% of total revenue, reflecting the transformation
from a gaming GPU company to an AI infrastructure company.

=== NVDA AI RESEARCH AND DEVELOPMENT ===
R&D Investment:               $12,914,000,000 in FY2025, up 49% year over year
Key Products:                 H100, H200, Blackwell B100, B200 GPU architectures
Software Platform:            CUDA, cuDNN, TensorRT, Triton Inference Server
Networking:                   InfiniBand, NVLink, NVSwitch for GPU interconnects
AI Frameworks:                Native support for PyTorch, TensorFlow, JAX
Inference Optimization:       TensorRT reduces inference latency by up to 5x
New Architectures:            Blackwell delivers 4x training and 30x inference vs Hopper

=== NVDA MARKET POSITION AND COMPETITION ===
AI Chip Market Share:         Over 80% of AI training market as of 2025
Key Competitors:              AMD MI300X, Google TPU v5, Amazon Trainium 2, Intel Gaudi 3
Competitive Moat:             CUDA software ecosystem with 4 million developers
Customer Concentration:       Top 5 customers represent approximately 46% of revenue
Hyperscaler Customers:        Microsoft Azure, Google Cloud, Amazon AWS, Meta, Oracle
Supply Chain:                 TSMC 4nm and 3nm manufacturing, CoWoS advanced packaging
Export Controls:              US export restrictions limit sales of H100/H200 to China
China Revenue Impact:         China revenue declined from 20% to under 5% of total revenue
"""


class DataCollector:
    """
    Provides hardcoded investment datasets for the RAG pipeline.
    Three datasets with different characteristics to stress-test
    Baseline RAG, KV Cache, and TurboQuant across varied data types.
    """

    def __init__(self):
        self.encoder = tiktoken.get_encoding("cl100k_base")

    def _count_tokens(self, text: str) -> int:
        """Count tokens using OpenAI's tokenizer."""
        return len(self.encoder.encode(text))

    def fetch_financial_statements(self, ticker: str = "AAPL") -> DatasetBundle:
        """
        Dataset 1 — AAPL Financial Statements
        Long, dense, structured numerical text.
        Stresses context length and KV cache memory.
        Best for testing: retrieval of specific numbers,
        context window limits, and KV cache growth.
        """
        print(f"\n[COLLECTOR] Loading {ticker} financial statements (hardcoded)...")

        raw_text = AAPL_FINANCIAL_DATA.strip()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " "]
        )
        chunks = splitter.create_documents(
            [raw_text],
            metadatas=[{
                "source": f"{ticker}_financials",
                "type": "financial_statement",
                "ticker": ticker
            }]
        )
        total_tokens = self._count_tokens(raw_text)

        print(f"[COLLECTOR] ✅ {ticker} Financials: "
              f"{len(chunks)} chunks | "
              f"{len(raw_text):,} chars | "
              f"{total_tokens:,} tokens")

        return DatasetBundle(
            name=f"{ticker} Financial Statements",
            ticker=ticker,
            documents=chunks,
            raw_text=raw_text,
            total_chars=len(raw_text),
            total_tokens=total_tokens
        )

    def fetch_market_news(self, ticker: str = "MSFT") -> DatasetBundle:
        """
        Dataset 2 — MSFT Market News
        Short, varied, unstructured text with multiple articles.
        Stresses retrieval speed and semantic search quality.
        Best for testing: semantic similarity, retrieval accuracy,
        and performance across varied writing styles.
        """
        print(f"\n[COLLECTOR] Loading {ticker} market news (hardcoded)...")

        raw_text = MSFT_NEWS_DATA.strip()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.NEWS_CHUNK_SIZE,
            chunk_overlap=config.NEWS_CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". "]
        )
        chunks = splitter.create_documents(
            [raw_text],
            metadatas=[{
                "source": f"{ticker}_news",
                "type": "market_news",
                "ticker": ticker
            }]
        )
        total_tokens = self._count_tokens(raw_text)

        print(f"[COLLECTOR] ✅ {ticker} News: "
              f"{len(chunks)} chunks | "
              f"{len(raw_text):,} chars | "
              f"{total_tokens:,} tokens")

        return DatasetBundle(
            name=f"{ticker} Market News",
            ticker=ticker,
            documents=chunks,
            raw_text=raw_text,
            total_chars=len(raw_text),
            total_tokens=total_tokens
        )

    def fetch_ai_data(self, ticker: str = "NVDA") -> DatasetBundle:
        """
        Dataset 3 — NVDA AI Company Data
        Mix of dense financials and AI-specific analysis.
        Stresses both numerical retrieval and semantic understanding.
        Best for testing: TurboQuant compression on mixed content,
        retrieval accuracy across technical AI terminology.
        """
        print(f"\n[COLLECTOR] Loading {ticker} AI company data (hardcoded)...")

        raw_text = NVDA_AI_DATA.strip()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.AI_CHUNK_SIZE,
            chunk_overlap=config.AI_CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". "]
        )
        chunks = splitter.create_documents(
            [raw_text],
            metadatas=[{
                "source": f"{ticker}_ai_data",
                "type": "ai_company_data",
                "ticker": ticker
            }]
        )
        total_tokens = self._count_tokens(raw_text)

        print(f"[COLLECTOR] ✅ {ticker} AI Data: "
              f"{len(chunks)} chunks | "
              f"{len(raw_text):,} chars | "
              f"{total_tokens:,} tokens")

        return DatasetBundle(
            name=f"{ticker} AI Data",
            ticker=ticker,
            documents=chunks,
            raw_text=raw_text,
            total_chars=len(raw_text),
            total_tokens=total_tokens
        )