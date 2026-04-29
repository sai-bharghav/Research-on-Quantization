# src/rag_research/data/collector.py

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import tiktoken

from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag_research import config
from rag_research.models.schemas import DatasetBundle


# =============================================================================
# DATASET 1 — AAPL FINANCIAL STATEMENTS
# Long, dense, structured numerical text.
# Stresses context length and KV cache memory.
# Expanded: income statements, balance sheets, cash flows,
# quarterly breakdowns, segment revenue, key ratios, analyst notes.
# =============================================================================

AAPL_FINANCIAL_DATA = """
=== AAPL INCOME STATEMENT — ANNUAL ===
Metric                        FY2024              FY2023              FY2022              FY2021
Total Revenue:                $391,035,000,000    $383,285,000,000    $394,328,000,000    $365,817,000,000
Cost of Revenue:              $210,352,000,000    $214,137,000,000    $223,546,000,000    $212,981,000,000
Gross Profit:                 $180,683,000,000    $169,148,000,000    $170,782,000,000    $152,836,000,000
Gross Profit Margin:          46.2%               44.1%               43.3%               41.8%
Operating Expenses:           $57,467,000,000     $54,847,000,000     $51,345,000,000     $43,887,000,000
R&D Expenses:                 $31,370,000,000     $29,915,000,000     $26,251,000,000     $21,914,000,000
SG&A Expenses:                $26,097,000,000     $24,932,000,000     $25,094,000,000     $21,973,000,000
Operating Income:             $123,216,000,000    $114,301,000,000    $119,437,000,000    $108,949,000,000
Operating Margin:             31.5%               29.8%               30.3%               29.8%
Interest Income:              $3,705,000,000      $3,750,000,000      $2,825,000,000      $2,843,000,000
Pre-tax Income:               $125,820,000,000    $113,736,000,000    $119,103,000,000    $109,207,000,000
Tax Provision:                $29,749,000,000     $29,252,000,000     $19,300,000,000     $14,527,000,000
Effective Tax Rate:           23.6%               25.7%               16.2%               13.3%
Net Income:                   $93,736,000,000     $96,995,000,000     $99,803,000,000     $94,680,000,000
Net Profit Margin:            24.0%               25.3%               25.3%               25.9%
Earnings Per Share (Diluted): $6.11               $6.16               $6.15               $5.61
Shares Outstanding:           15,343,783,000      15,744,231,000      16,215,963,000      16,864,919,000
EBITDA:                       $134,661,000,000    $125,820,000,000    $130,101,000,000    $120,233,000,000

=== AAPL INCOME STATEMENT — QUARTERLY FY2024 ===
Metric                        Q4 FY2024           Q3 FY2024           Q2 FY2024           Q1 FY2024
Total Revenue:                $94,930,000,000     $85,777,000,000     $90,753,000,000     $119,575,000,000
Gross Profit:                 $43,880,000,000     $39,676,000,000     $42,271,000,000     $54,856,000,000
Gross Margin:                 46.2%               46.3%               46.6%               45.9%
Operating Income:             $29,590,000,000     $25,352,000,000     $27,901,000,000     $40,373,000,000
Net Income:                   $14,736,000,000     $21,448,000,000     $23,636,000,000     $33,916,000,000
EPS Diluted:                  $0.97               $1.40               $1.53               $2.18

=== AAPL REVENUE BY SEGMENT — ANNUAL ===
Segment                       FY2024              FY2023              FY2022              FY2021
iPhone Revenue:               $201,183,000,000    $200,583,000,000    $205,489,000,000    $191,973,000,000
iPhone % of Total:            51.5%               52.3%               52.1%               52.5%
Mac Revenue:                  $29,984,000,000     $29,357,000,000     $40,177,000,000     $35,190,000,000
iPad Revenue:                 $26,694,000,000     $28,300,000,000     $29,292,000,000     $32,154,000,000
Wearables Revenue:            $37,005,000,000     $39,845,000,000     $41,242,000,000     $38,367,000,000
Services Revenue:             $96,169,000,000     $85,200,000,000     $78,129,000,000     $68,425,000,000
Services Growth YoY:          12.9%               9.1%                14.2%               27.3%
Services Gross Margin:        74.0%               70.8%               72.4%               69.7%

=== AAPL REVENUE BY GEOGRAPHY — ANNUAL ===
Region                        FY2024              FY2023              FY2022
Americas Revenue:             $167,045,000,000    $162,560,000,000    $169,658,000,000
Americas Growth:              2.8%                -4.2%               19.3%
Europe Revenue:               $101,329,000,000    $94,294,000,000     $95,118,000,000
Europe Growth:                7.5%                -0.9%               19.4%
Greater China Revenue:        $66,952,000,000     $72,559,000,000     $74,200,000,000
Greater China Growth:         -7.7%               -2.2%               9.0%
Japan Revenue:                $25,052,000,000     $24,257,000,000     $25,977,000,000
Rest of Asia Pacific:         $30,657,000,000     $29,615,000,000     $29,375,000,000

=== AAPL BALANCE SHEET — ANNUAL ===
Metric                        FY2024              FY2023              FY2022
Total Assets:                 $364,980,000,000    $352,583,000,000    $352,755,000,000
Current Assets:               $152,987,000,000    $143,566,000,000    $135,405,000,000
Cash and Equivalents:         $29,965,000,000     $29,965,000,000     $23,646,000,000
Short Term Investments:       $35,228,000,000     $31,590,000,000     $24,658,000,000
Total Liquid Assets:          $65,193,000,000     $61,555,000,000     $48,304,000,000
Accounts Receivable:          $33,410,000,000     $29,508,000,000     $28,945,000,000
Inventories:                  $7,286,000,000      $6,331,000,000      $4,946,000,000
Non-Current Assets:           $211,993,000,000    $209,017,000,000    $217,350,000,000
Long Term Investments:        $103,954,000,000    $100,544,000,000    $120,805,000,000
Property Plant Equipment:     $45,680,000,000     $43,715,000,000     $42,117,000,000
Total Liabilities:            $308,030,000,000    $290,437,000,000    $302,083,000,000
Current Liabilities:          $176,392,000,000    $145,308,000,000    $153,982,000,000
Accounts Payable:             $68,960,000,000     $62,611,000,000     $64,115,000,000
Deferred Revenue:             $8,044,000,000      $8,061,000,000      $7,912,000,000
Long Term Debt:               $85,750,000,000     $95,281,000,000     $98,959,000,000
Total Debt:                   $104,590,000,000    $109,280,000,000    $120,069,000,000
Total Equity:                 $56,950,000,000     $62,146,000,000     $50,672,000,000
Retained Earnings:            -$19,154,000,000    -$214,000,000       $3,068,000,000
Debt to Equity Ratio:         151.8%              175.8%              237.0%

=== AAPL CASH FLOW STATEMENT — ANNUAL ===
Metric                        FY2024              FY2023              FY2022
Operating Cash Flow:          $118,254,000,000    $113,881,000,000    $122,151,000,000
Capital Expenditures:         $9,447,000,000      $10,959,000,000     $10,708,000,000
Free Cash Flow:               $108,807,000,000    $102,922,000,000    $111,443,000,000
Depreciation & Amortization:  $11,445,000,000     $11,519,000,000     $11,104,000,000
Stock Based Compensation:     $11,688,000,000     $10,833,000,000     $9,038,000,000
Dividends Paid:               $15,234,000,000     $15,025,000,000     $14,841,000,000
Share Buybacks:               $94,949,000,000     $77,550,000,000     $89,402,000,000
Total Capital Returned:       $110,183,000,000    $92,575,000,000     $104,243,000,000
Net Change in Cash:           -$2,263,000,000     -$10,497,000,000    -$10,952,000,000

=== AAPL KEY FINANCIAL RATIOS ===
Ratio                         FY2024              FY2023              FY2022
P/E Ratio (trailing):         33.2                29.4                23.1
Forward P/E:                  29.8                26.7                21.3
Price to Sales:                8.95                8.12                6.22
Price to Free Cash Flow:      32.1                29.6                22.8
Price to Book:                 61.4                47.2                39.8
EV to EBITDA:                  26.4                22.9                18.3
Return on Equity:              160.6%              147.9%              196.9%
Return on Assets:              25.7%               27.5%               28.3%
Return on Invested Capital:    58.3%               56.4%               61.9%
Current Ratio:                 0.87                0.99                0.88
Quick Ratio:                   0.83                0.94                0.83
Interest Coverage:             28.4                25.1                28.7
Dividend Yield:                0.44%               0.52%               0.67%
Payout Ratio:                  16.2%               15.5%               14.9%

=== AAPL COMPANY OVERVIEW ===
Sector:                       Technology
Industry:                     Consumer Electronics
Market Cap:                   $3,500,000,000,000
P/E Ratio:                    33.2
Revenue (TTM):                $391,035,000,000
Gross Margins:                46.2%
Operating Margins:            31.5%
Net Profit Margins:           24.0%
52 Week High:                 $237.23
52 Week Low:                  $164.08
Beta:                         1.24
Dividend Yield:               0.44%
Employee Count:               161,000

Business Summary:
Apple Inc. designs, manufactures, and markets smartphones, personal computers,
tablets, wearables, and accessories worldwide. The company offers iPhone, Mac,
iPad, and wearables including Apple Watch and AirPods. Apple also provides
services including AppleCare, iCloud, Apple TV+, Apple Music, Apple Arcade,
and Apple Pay. Services revenue reached $96.2 billion in FY2024, growing 13%
year over year and now representing 24.6% of total revenue. The company has
made significant investments in AI with Apple Intelligence features launched
across its device ecosystem in 2024. Apple operates 518 retail stores in 25
countries and sells through carrier partners, resellers, and its online store.
The company generates approximately 57% of revenue from international markets.
Apple returned over $110 billion to shareholders in FY2024 through dividends
and share buybacks, continuing its longstanding capital return program.

=== AAPL AI AND R&D STRATEGY ===
R&D Investment FY2024:        $31,370,000,000 (8.0% of revenue)
R&D Investment FY2023:        $29,915,000,000 (7.8% of revenue)
R&D Investment FY2022:        $26,251,000,000 (6.7% of revenue)
R&D Growth FY2024:            4.9% year over year

Apple Intelligence launched in 2024 represents the company's most significant
AI initiative. Key features include on-device large language model processing,
enhanced Siri with natural language understanding, writing tools across all
apps, image generation capabilities through Image Playground, and integration
with ChatGPT for complex queries. Apple processes AI workloads on-device using
the Neural Engine in its A and M chip families, prioritizing user privacy.

The Apple Silicon transition is complete with M4 chips powering Mac lineup.
M4 Pro and M4 Max chips deliver industry-leading performance per watt.
Custom silicon gives Apple competitive advantages in AI inference speed,
battery life, and thermal management versus x86 competitors.

=== AAPL ANALYST ESTIMATES AND GUIDANCE ===
FY2025 Revenue Estimate:      $413,000,000,000 (consensus)
FY2025 EPS Estimate:          $7.12 (consensus)
FY2025 Revenue Growth:        5.6% (estimated)
Services Revenue FY2025:      $108,000,000,000 (estimated)

Bull case: Apple Intelligence drives iPhone upgrade supercycle in FY2025.
Services margin expansion continues as digital advertising and financial
services scale. India and Southeast Asia represent significant untapped markets.

Bear case: China revenue pressure from local competitors Huawei and Xiaomi.
Regulatory headwinds in EU around App Store practices. Antitrust scrutiny
of Google search revenue sharing agreement worth estimated $15-20 billion
annually to Apple's operating income.

Price targets: Morgan Stanley $230, Goldman Sachs $222, JPMorgan $215.
Average analyst price target: $221.50 with 32 buy ratings, 8 hold, 2 sell.
"""

# =============================================================================
# DATASET 2 — MSFT MARKET NEWS
# Short, varied, unstructured text.
# Stresses retrieval speed and semantic search quality.
# Expanded: 20 news articles covering diverse Microsoft topics.
# =============================================================================

MSFT_NEWS_DATA = """
=== MSFT NEWS ARTICLE 1 ===
Title: Microsoft Reports Strong Q2 FY2025 Results Driven by Azure AI Growth
Published: 2025-01-29
Summary: Microsoft reported quarterly revenue of $69.6 billion, up 12% year
over year. Azure and other cloud services grew 31% driven by AI workloads.
CEO Satya Nadella highlighted that AI services now contribute significantly
to Azure growth with over 53,000 Azure AI customers. Microsoft 365 Copilot
adoption accelerated with commercial seats growing 3x quarter over quarter.
The company raised full year guidance citing sustained AI demand across all
segments. Intelligent Cloud revenue reached $25.5 billion for the quarter.

=== MSFT NEWS ARTICLE 2 ===
Title: Microsoft Expands Copilot AI Across Enterprise Products
Published: 2025-02-14
Summary: Microsoft announced new Copilot capabilities integrated across Teams,
Outlook, Word, Excel, and PowerPoint. The AI assistant now supports autonomous
task completion, meeting summarization, and real-time document collaboration.
Enterprise customers report average productivity gains of 30% on repetitive
tasks according to Microsoft's internal research. GitHub Copilot crossed 1.8
million paid subscribers making it the most widely used AI coding assistant.
New Copilot Studio allows enterprises to build custom AI agents without code.

=== MSFT NEWS ARTICLE 3 ===
Title: Microsoft and OpenAI Deepen Strategic Partnership
Published: 2025-03-05
Summary: Microsoft confirmed an extended multi-year partnership with OpenAI
valued at over $13 billion total commitment. The deal gives Microsoft exclusive
cloud rights for OpenAI models and priority access to new model releases.
Microsoft Azure remains the exclusive cloud provider for OpenAI training
infrastructure. Analysts estimate the OpenAI partnership contributes $3-4
billion annually to Azure revenue and is a key competitive differentiator
against Google Cloud and Amazon AWS in the enterprise AI market.

=== MSFT NEWS ARTICLE 4 ===
Title: Analysts Raise Microsoft Price Targets Citing AI Monetization
Published: 2025-03-18
Summary: Multiple Wall Street analysts raised price targets for Microsoft
citing accelerating AI monetization across its product portfolio. Morgan
Stanley set a $550 target, Goldman Sachs raised to $520, and JPMorgan
increased to $530. Key bull thesis includes Azure AI growing faster than
anticipated, Copilot enterprise adoption exceeding expectations, and
Microsoft gaming division stabilizing after Activision integration. Bears
cite valuation stretched at 35x forward earnings and OpenAI dependency risk.

=== MSFT NEWS ARTICLE 5 ===
Title: Microsoft Azure Gains Market Share in Enterprise Cloud
Published: 2025-04-02
Summary: Gartner reported Microsoft Azure gained 2 percentage points of
enterprise cloud market share in 2024, reaching 24% of the market versus
AWS at 31% and Google Cloud at 11%. Azure growth is predominantly driven
by AI and machine learning workloads. Microsoft hybrid cloud strategy
combining on-premise Windows Server with Azure resonates with regulated
industries including financial services, healthcare, and government.
Azure Arc now manages over 30,000 customer environments across hybrid
and multi-cloud deployments.

=== MSFT NEWS ARTICLE 6 ===
Title: Microsoft Faces EU Regulatory Scrutiny Over Teams Bundling
Published: 2025-04-10
Summary: The European Commission opened a formal investigation into Microsoft
Teams bundling practices with Microsoft 365. The EU alleges Microsoft leverages
its dominant position in productivity software to unfairly advantage Teams over
competitors like Slack and Zoom. Microsoft previously unbundled Teams from
Microsoft 365 in Europe in September 2023 but regulators argue this was
insufficient. The company faces potential fines of up to 10% of global annual
revenue if found in violation of EU competition law.

=== MSFT NEWS ARTICLE 7 ===
Title: Microsoft Gaming Division Reports First Profitable Quarter
Published: 2025-04-15
Summary: Microsoft Gaming reported its first profitable quarter since
completing the $69 billion Activision Blizzard acquisition in October 2023.
Gaming revenue reached $8.9 billion, up 61% year over year including
Activision. Call of Duty remains the top-selling franchise globally.
Xbox Game Pass reached 34 million subscribers. Microsoft confirmed Call
of Duty will remain on PlayStation as part of regulatory approval conditions.
CEO Phil Spencer outlined plans to bring more Activision titles to Game Pass.

=== MSFT NEWS ARTICLE 8 ===
Title: Microsoft Invests $3.3 Billion in Wisconsin Data Center Campus
Published: 2025-02-08
Summary: Microsoft announced a $3.3 billion investment in a new data center
campus in Wisconsin, its largest single investment in a US state. The campus
will focus on AI computing infrastructure and is expected to create 2,300
permanent jobs. The investment is part of Microsoft's broader $80 billion
global data center expansion plan announced for 2025. President Biden
attended the announcement alongside Governor Tony Evers. The Wisconsin
campus will be powered by renewable energy sources including wind and solar.

=== MSFT NEWS ARTICLE 9 ===
Title: Microsoft Security Revenue Exceeds $20 Billion Annual Run Rate
Published: 2025-01-15
Summary: Microsoft's security business surpassed $20 billion in annual
revenue run rate, making it one of the largest cybersecurity companies
globally. Microsoft Sentinel, Defender, and Purview products drove growth.
The company has invested heavily in security following high-profile breaches
including the 2024 Exchange Online incident involving state-sponsored actors.
CEO Satya Nadella declared security as Microsoft's top priority, establishing
a Secure Future Initiative with dedicated engineering resources across all products.

=== MSFT NEWS ARTICLE 10 ===
Title: Microsoft Launches Phi-4 Small Language Model for Edge Deployment
Published: 2025-01-23
Summary: Microsoft Research released Phi-4, a small language model with 14
billion parameters that outperforms models three times its size on reasoning
benchmarks. Phi-4 is designed for deployment on laptops, phones, and edge
devices where large cloud models are impractical. The model is available
through Azure AI Studio and on-device via Windows AI Platform. Microsoft
positions Phi-4 as ideal for enterprise use cases requiring data privacy
and offline operation. The model's efficiency demonstrates Microsoft's
commitment to AI at every scale from data center to device.

=== MSFT NEWS ARTICLE 11 ===
Title: Microsoft and Mistral AI Announce Strategic Partnership
Published: 2025-02-26
Summary: Microsoft announced a strategic partnership with French AI startup
Mistral AI, including a multi-million euro investment and cloud hosting
agreement. Mistral's open-source models will be available through Azure AI
Studio alongside OpenAI models. The partnership diversifies Microsoft's AI
model portfolio and gives European customers access to EU-developed AI.
The deal was seen as a diplomatic move to address European concerns about
US AI dominance and data sovereignty.

=== MSFT NEWS ARTICLE 12 ===
Title: Microsoft Bing Market Share Increases with AI Integration
Published: 2025-03-12
Summary: Bing's global search market share increased to 4.2% in February 2025,
up from 2.8% before the Bing Chat AI integration in early 2023. While still
far behind Google's 90%+ dominance, the growth represents Microsoft's first
meaningful search share gain in over a decade. Bing Chat powered by GPT-4
processes over 1 billion queries per day. Enterprise search through Microsoft
365 and SharePoint represents a larger near-term revenue opportunity than
consumer search according to most analyst estimates.

=== MSFT NEWS ARTICLE 13 ===
Title: Microsoft Power Platform Reaches 50 Million Users
Published: 2025-03-25
Summary: Microsoft announced Power Platform surpassed 50 million monthly
active users, driven by AI-enhanced capabilities in Power Apps, Power
Automate, and Power BI. The low-code platform allows business users to
build applications and automate workflows without traditional programming.
Copilot integration in Power Platform enables natural language app creation.
Microsoft estimates Power Platform saves enterprise customers an average of
$2.7 million annually through process automation. The platform processes
over 100 billion automations per month.

=== MSFT NEWS ARTICLE 14 ===
Title: Microsoft Azure OpenAI Service Adds New Models and Regions
Published: 2025-04-05
Summary: Microsoft expanded Azure OpenAI Service with GPT-4o, o1 reasoning
models, and DALL-E 3 available across 15 new regions. Enterprise customers
can now access the latest OpenAI models with Azure's compliance, security,
and data residency guarantees. Azure OpenAI now serves customers across
financial services, healthcare, government, and manufacturing. The service
offers private deployments where customer data never leaves their Azure
tenant. Enterprise features include fine-tuning, batch processing, and
dedicated capacity options for predictable performance.

=== MSFT NEWS ARTICLE 15 ===
Title: Microsoft Recall AI Feature Delayed After Privacy Concerns
Published: 2025-01-10
Summary: Microsoft delayed the launch of Recall, an AI feature that takes
continuous screenshots of user activity to enable natural language search
of past computer activity. The feature was originally announced for Copilot+
PCs but faced significant privacy criticism from security researchers and
regulators. The UK Information Commissioner's Office opened an investigation.
Microsoft said it would redesign Recall with opt-in by default and enhanced
encryption before releasing it. The delay highlights ongoing tensions between
AI convenience features and user privacy expectations.

=== MSFT NEWS ARTICLE 16 ===
Title: Microsoft LinkedIn Revenue Grows 10% Driven by AI Tools
Published: 2025-02-19
Summary: LinkedIn generated approximately $16 billion in revenue for fiscal
year 2024, up 10% year over year. AI-powered features including LinkedIn
Learning with personalized course recommendations and AI writing assistance
for job applications drove engagement. LinkedIn Premium subscriptions grew
25% as job seekers used AI tools to improve application success rates.
B2B advertising on LinkedIn outperformed other social platforms as brands
prioritized professional audiences. Microsoft CEO noted LinkedIn as one of
its most valuable AI monetization opportunities.

=== MSFT NEWS ARTICLE 17 ===
Title: Microsoft Dynamics 365 Gains Enterprise ERP Customers
Published: 2025-03-30
Summary: Microsoft Dynamics 365 added over 1,000 new enterprise customers
in Q3 FY2025, competing directly with SAP and Oracle in the enterprise
resource planning market. Copilot integration in Dynamics 365 Finance,
Supply Chain, and Sales gives Microsoft a differentiated AI offering.
Customers can automate invoice processing, demand forecasting, and sales
pipeline management using natural language. Microsoft partners with Accenture,
Deloitte, and KPMG to implement Dynamics 365 at Fortune 500 companies.

=== MSFT NEWS ARTICLE 18 ===
Title: Microsoft Cloud for Healthcare Expands AI Diagnostic Capabilities
Published: 2025-04-18
Summary: Microsoft Cloud for Healthcare added AI-powered clinical documentation,
medical imaging analysis, and patient engagement tools. The Dragon Ambient
eXperience (DAX) Copilot automatically generates clinical notes from
physician-patient conversations, saving doctors an estimated 2-3 hours daily.
Microsoft partnered with Epic Systems, the dominant electronic health records
provider, to integrate AI capabilities directly into clinical workflows.
Over 500 hospital systems are using Microsoft healthcare AI tools in production.

=== MSFT NEWS ARTICLE 19 ===
Title: Microsoft Azure Stack HCI Targets On-Premises AI Workloads
Published: 2025-02-28
Summary: Microsoft released Azure Stack HCI 23H2 with native AI acceleration
for on-premises deployments. The product allows enterprises to run Azure AI
services and OpenAI models in their own data centers, addressing data
sovereignty and latency requirements. Financial institutions, government
agencies, and healthcare organizations with strict data residency requirements
are the primary target customers. Azure Stack HCI competes with Dell APEX,
HPE GreenLake, and Nutanix in the hyper-converged infrastructure market.

=== MSFT NEWS ARTICLE 20 ===
Title: Microsoft Surface Copilot Plus PCs See Strong Back-to-School Demand
Published: 2025-03-08
Summary: Microsoft's Surface Copilot+ PC lineup featuring Snapdragon X Elite
chips saw strong demand during the back-to-school season. The Neural Processing
Unit in Copilot+ PCs enables on-device AI features including real-time
translation, image editing, and AI-assisted writing. Battery life of 18-22
hours appeals to students and business travelers. Microsoft Surface revenue
grew 12% year over year in the most recent quarter. The shift to ARM-based
Windows represents a significant architecture transition for the Windows ecosystem.
"""

# =============================================================================
# DATASET 3 — NVDA AI COMPANY DATA
# Mix of dense financials and AI-specific technical analysis.
# Stresses both numerical retrieval and semantic understanding.
# Expanded: financials, segments, products, competition, supply chain.
# =============================================================================

NVDA_AI_DATA = """
=== NVDA INCOME STATEMENT — ANNUAL ===
Metric                        FY2025              FY2024              FY2023              FY2022
Total Revenue:                $130,497,000,000    $60,922,000,000     $26,974,000,000     $26,914,000,000
Revenue Growth YoY:           114.2%              125.9%              0.2%                61.4%
Cost of Revenue:              $38,083,000,000     $16,621,000,000     $11,618,000,000     $9,439,000,000
Gross Profit:                 $92,414,000,000     $44,301,000,000     $15,356,000,000     $17,475,000,000
Gross Margin:                 70.8%               72.7%               56.9%               64.9%
Operating Expenses:           $10,698,000,000     $11,329,000,000     $11,132,000,000     $6,922,000,000
R&D Expenses:                 $12,914,000,000     $8,675,000,000      $7,339,000,000      $5,268,000,000
SG&A Expenses:                $3,612,000,000      $2,654,000,000      $2,440,000,000      $2,166,000,000
Operating Income:             $81,716,000,000     $32,972,000,000     $4,224,000,000      $10,041,000,000
Operating Margin:             62.6%               54.1%               15.7%               37.3%
Net Income:                   $72,880,000,000     $29,760,000,000     $4,368,000,000      $9,752,000,000
Net Profit Margin:            55.9%               48.8%               16.2%               36.2%
EPS Diluted:                  $2.94               $1.19               $0.17               $0.37
EBITDA:                       $84,208,000,000     $34,988,000,000     $5,848,000,000      $11,052,000,000

=== NVDA INCOME STATEMENT — QUARTERLY FY2025 ===
Metric                        Q4 FY2025           Q3 FY2025           Q2 FY2025           Q1 FY2025
Total Revenue:                $39,331,000,000     $35,082,000,000     $30,040,000,000     $26,044,000,000
Gross Profit:                 $27,848,000,000     $24,626,000,000     $21,177,000,000     $18,763,000,000
Gross Margin:                 70.8%               70.2%               70.5%               72.1%
Operating Income:             $23,499,000,000     $21,869,000,000     $18,642,000,000     $17,706,000,000
Net Income:                   $22,091,000,000     $19,309,000,000     $16,952,000,000     $14,881,000,000
Data Center Revenue:          $35,580,000,000     $30,770,000,000     $26,300,000,000     $22,604,000,000

=== NVDA REVENUE BY SEGMENT — ANNUAL ===
Segment                       FY2025              FY2024              FY2023
Data Center:                  $115,168,000,000    $47,532,000,000     $15,005,000,000
Data Center Growth:           142.3%              216.8%              -10.9%
Data Center % of Revenue:     88.3%               78.0%               55.6%
Gaming:                       $11,446,000,000     $10,448,000,000     $9,069,000,000
Gaming Growth:                9.6%                15.2%               -27.0%
Professional Visualization:   $1,873,000,000      $1,553,000,000      $1,544,000,000
Automotive:                   $1,695,000,000      $1,091,000,000      $903,000,000
OEM and Other:                $315,000,000        $298,000,000        $453,000,000

=== NVDA BALANCE SHEET — ANNUAL ===
Metric                        FY2025              FY2024              FY2023
Total Assets:                 $111,601,000,000    $65,728,000,000     $41,193,000,000
Cash and Equivalents:         $8,589,000,000      $7,280,000,000      $3,389,000,000
Short Term Investments:       $24,264,000,000     $18,704,000,000     $9,907,000,000
Total Liquid Assets:          $43,210,000,000     $25,984,000,000     $13,296,000,000
Accounts Receivable:          $17,227,000,000     $9,999,000,000      $3,827,000,000
Inventories:                  $5,725,000,000      $5,282,000,000      $5,159,000,000
Total Liabilities:            $30,012,000,000     $22,070,000,000     $19,081,000,000
Total Equity:                 $81,589,000,000     $42,978,000,000     $22,101,000,000
Total Debt:                   $8,462,000,000      $8,458,000,000      $9,703,000,000
Debt to Equity:               10.4%               19.7%               43.9%

=== NVDA CASH FLOW STATEMENT — ANNUAL ===
Metric                        FY2025              FY2024              FY2023
Operating Cash Flow:          $64,089,000,000     $28,000,000,000     $5,641,000,000
Capital Expenditures:         $3,204,000,000      $1,069,000,000      $1,833,000,000
Free Cash Flow:               $60,885,000,000     $26,931,000,000     $3,808,000,000
Share Buybacks:               $33,714,000,000     $9,533,000,000      $3,371,000,000
Dividends Paid:               $395,000,000        $395,000,000        $398,000,000
Total Capital Returned:       $34,109,000,000     $9,928,000,000      $3,769,000,000

=== NVDA COMPANY OVERVIEW ===
Sector:                       Technology
Industry:                     Semiconductors and AI Infrastructure
Market Cap:                   $2,800,000,000,000
P/E Ratio (trailing):         35.8
Forward P/E:                  28.4
Price to Sales:                21.5
Price to Free Cash Flow:       46.0
Revenue (TTM):                $130,497,000,000
Gross Margins:                70.8%
Operating Margins:            62.6%
52 Week High:                 $153.13
52 Week Low:                  $75.61
Beta:                         1.68
Employee Count:               36,000
Revenue Per Employee:         $3,624,916

Business Summary:
NVIDIA Corporation provides graphics, compute, and networking solutions
worldwide. The company dominates AI infrastructure with over 80% market share
in AI training chips. The H100 and H200 Tensor Core GPUs are the primary
workhorses for large language model training at hyperscalers including
Microsoft, Google, Amazon, and Meta. The Blackwell architecture launched in
FY2025 represents the next generation with 4x training performance versus
Hopper. NVIDIA CUDA ecosystem with over 4 million developers creates
significant switching cost moat. Data center revenue now represents 88.3%
of total revenue reflecting transformation from gaming GPU to AI infrastructure.

=== NVDA AI PRODUCTS AND ARCHITECTURE ===
H100 GPU:
  Architecture:           Hopper (previous generation)
  Memory:                 80 GB HBM3
  Memory Bandwidth:       3.35 TB/s
  FP8 Performance:        3,958 TFLOPS
  Interconnect:           NVLink 4.0, 900 GB/s bidirectional
  Use Case:               LLM training, inference, HPC
  Status:                 Supply constrained through FY2024

H200 GPU:
  Architecture:           Hopper with HBM3e
  Memory:                 141 GB HBM3e
  Memory Bandwidth:       4.8 TB/s (43% faster than H100)
  Key Advantage:          Larger memory enables larger model inference
  Use Case:               Inference of 70B+ parameter models
  Status:                 Ramping production in FY2025

Blackwell B100/B200 GPU:
  Architecture:           Blackwell (current generation)
  Training Improvement:   4x vs H100 Hopper
  Inference Improvement:  30x vs H100 for LLM inference
  Key Feature:            Transformer Engine with FP4 precision
  NVLink:                 NVLink 5.0, 1.8 TB/s bidirectional
  Memory:                 192 GB HBM3e per GPU
  Status:                 High demand, supply ramping FY2025

DGX B200 System:
  GPUs:                   8x B200 GPUs
  GPU Memory:             1.4 TB total HBM3e
  GPU Interconnect:       NVLink Switch System 1.8 TB/s
  CPU:                    Intel Xeon or AMD EPYC
  Use Case:               On-premise AI training and inference

GB200 NVL72 Rack:
  Configuration:          36 Grace CPUs + 72 Blackwell GPUs
  GPU Memory:             13.5 TB HBM3e
  NVLink Bandwidth:       130 TB/s within rack
  Target Customer:        Hyperscale data centers
  Annual Revenue Impact:  Single rack = $3M+ revenue for NVIDIA

=== NVDA SOFTWARE PLATFORM ===
CUDA Platform:
  Developer Ecosystem:    4+ million developers
  Frameworks:             PyTorch, TensorFlow, JAX all optimized for CUDA
  Libraries:              cuDNN, cuBLAS, NCCL for distributed training
  Competitive Moat:       10+ years of optimization, industry standard
  Lock-in:                Code written for CUDA does not run on AMD or Intel

TensorRT:
  Purpose:                Inference optimization engine
  Performance:            5x latency reduction vs unoptimized
  Precision:              FP32, FP16, INT8, FP8, INT4
  Deployment:             Production inference on NVIDIA GPUs

Triton Inference Server:
  Purpose:                Production model serving framework
  Models Supported:       PyTorch, TensorFlow, ONNX, TensorRT
  Features:               Dynamic batching, model ensemble, A/B testing
  Usage:                  Standard for large-scale LLM deployment

NeMo Framework:
  Purpose:                LLM training and customization
  Features:               Distributed training, PEFT, RLHF, fine-tuning
  Models:                 Megatron-LM for trillion-parameter model training

=== NVDA COMPETITIVE LANDSCAPE ===
AMD MI300X:
  Memory:                 192 GB HBM3
  Performance:            Competitive with H100 on inference workloads
  CUDA Alternative:       ROCm software stack, but developer adoption low
  Market Position:        ~15-20% of AI accelerator market
  Key Win:                Microsoft Azure selected MI300X for some workloads
  Weakness:               Software ecosystem significantly behind CUDA

Google TPU v5p:
  Type:                   Google-designed ASIC, not available to buy
  Use Case:               Internal Google training only
  Performance:            Competitive for Google's specific workloads
  Limitation:             Not for sale, only available via Google Cloud
  Threat Level:           Medium — reduces Google's NVIDIA spending

Amazon Trainium 2:
  Type:                   AWS-designed ASIC
  Performance:            4x improvement over Trainium 1
  Availability:           AWS cloud only
  Use Case:               Training large language models
  Threat:                 Reduces AWS dependence on NVIDIA

Intel Gaudi 3:
  Performance:            Competitive with H100 on some benchmarks
  Software:               OpenAPI ecosystem, not CUDA compatible
  Market Traction:        Limited, Intel AI revenue declining
  Threat Level:           Low

=== NVDA SUPPLY CHAIN AND MANUFACTURING ===
Manufacturing Partner:    TSMC (Taiwan Semiconductor)
Process Node:             TSMC 4nm (Hopper), TSMC 3nm (Blackwell)
Advanced Packaging:       CoWoS (Chip-on-Wafer-on-Substrate) for HBM stacking
HBM Suppliers:            SK Hynix (primary), Samsung, Micron
Networking:               Mellanox InfiniBand (acquired 2020, $7B)

Supply Chain Risks:
1. TSMC concentration risk — all advanced AI GPUs from single foundry
2. CoWoS packaging bottleneck — capacity constrained through 2025
3. HBM supply — SK Hynix dominant, Samsung and Micron ramping
4. US-China export controls — H100/H200 restricted for China
5. Geopolitical risk — Taiwan Strait tensions affect TSMC

China Revenue Impact:
  Pre-export controls:    ~20% of data center revenue
  Post-export controls:   Under 5% of data center revenue
  China-specific chip:    H20 GPU designed for China compliance
  H20 Revenue:            Approximately $5-7 billion estimated FY2025

=== NVDA ANALYST COVERAGE AND PRICE TARGETS ===
Consensus Rating:         Strong Buy
Average Price Target:     $165 (as of April 2026)
High Price Target:        $220 (Rosenblatt)
Low Price Target:         $110 (Redburn Atlantic)
Buy Ratings:              42
Hold Ratings:             7
Sell Ratings:             2

Bull Case Arguments:
- Blackwell demand exceeds supply through FY2026
- Sovereign AI investments from governments globally
- CUDA moat prevents meaningful competition for 3-5 years
- Inference market as large as training market long term
- Automotive and robotics AI represent next growth wave

Bear Case Arguments:
- Customer concentration: top 5 customers are ~46% of revenue
- US export controls limit China opportunity
- AMD MI300X gaining share with hyperscalers
- Custom silicon from Google, Amazon, Microsoft reduces dependence
- Valuation pricing in perfection at 35x earnings

=== NVDA KEY FINANCIAL RATIOS ===
Return on Equity FY2025:  89.3%
Return on Assets FY2025:  65.3%
Return on Invested Capital: 82.1%
Free Cash Flow Margin:    46.7%
Revenue Per Employee:     $3,624,916
R&D as % of Revenue:      9.9%
Operating Leverage:       Gross margin expanded from 56.9% to 70.8% as
                          revenue grew 383% over two years demonstrating
                          significant operating leverage in the business model.
"""


class DataCollector:
    """
    Provides hardcoded investment datasets for the RAG pipeline.
    Three datasets with different characteristics to stress-test
    Baseline RAG, KV Cache, and TurboQuant across varied data types.

    AAPL: Long dense financials — stresses context length and KV cache
    MSFT: Short varied news   — stresses retrieval speed and semantics
    NVDA: Mixed AI + finance  — stresses compression and accuracy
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
                "type":   "financial_statement",
                "ticker": ticker
            }]
        )
        total_tokens = self._count_tokens(raw_text)
        print(
            f"[COLLECTOR] ✅ {ticker} Financials: "
            f"{len(chunks)} chunks | "
            f"{len(raw_text):,} chars | "
            f"{total_tokens:,} tokens"
        )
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
        Short, varied, unstructured text with 20 articles.
        Stresses retrieval speed and semantic search quality.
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
                "type":   "market_news",
                "ticker": ticker
            }]
        )
        total_tokens = self._count_tokens(raw_text)
        print(
            f"[COLLECTOR] ✅ {ticker} News: "
            f"{len(chunks)} chunks | "
            f"{len(raw_text):,} chars | "
            f"{total_tokens:,} tokens"
        )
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
        Mix of dense financials and AI-specific technical analysis.
        Stresses both numerical retrieval and semantic understanding.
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
                "type":   "ai_company_data",
                "ticker": ticker
            }]
        )
        total_tokens = self._count_tokens(raw_text)
        print(
            f"[COLLECTOR] ✅ {ticker} AI Data: "
            f"{len(chunks)} chunks | "
            f"{len(raw_text):,} chars | "
            f"{total_tokens:,} tokens"
        )
        return DatasetBundle(
            name=f"{ticker} AI Data",
            ticker=ticker,
            documents=chunks,
            raw_text=raw_text,
            total_chars=len(raw_text),
            total_tokens=total_tokens
        )