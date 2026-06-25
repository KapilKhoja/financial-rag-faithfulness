# Citation Faithfulness Checker

> Does the AI's answer actually match what the source document says?

A tool that audits AI-generated answers about financial filings (10-K reports) for citation faithfulness — checking whether the cited source genuinely supports the claim, or whether the model hallucinated, mis-cited, or simply couldn't find the answer.

Built on real 10-K filings from 8 large public companies, using 100% free APIs.

---

## Results

| Company | Faithful | Honest "Not Found" | Other |
|---------|----------|---------------------|-------|
| Alphabet (GOOGL) | **90%** | 10% | — |
| Meta (META) | **86%** | 14% | — |
| JPMorgan Chase (JPM) | **82%** | 6% | 12% |
| Tesla (TSLA) | **84%** | 12% | 4% |
| Apple (AAPL) | **80%** | 20% | — |
| Microsoft (MSFT) | **76%** | 20% | 4% |
| Amazon (AMZN) | **72%** | 22% | 6% |
| NVIDIA (NVDA) | **64%** | 26% | 10% |
| **Average** | **~79%** | | |

400 questions total (50 per company), grounded in real SEC 10-K filings, verified against XBRL structured financial data.

---

## What This Measures

Three possible outcomes for every question:

- **Faithful (SUPPORTED)** — the AI's answer is genuinely backed by the source it cited
- **Honest non-answer (RETRIEVAL_FAILURE)** — the AI correctly said it couldn't find the answer, rather than guessing
- **Unfaithful (UNSUPPORTED / UNCLEAR)** — the AI's answer doesn't match its cited source, or the source can't be verified

A high "faithful" rate combined with a low "unfaithful" rate is the goal — an AI that admits uncertainty is far safer than one that confidently makes things up.

---

## How It Works

**1. Retrieval — find the right passage**
A hybrid search combining keyword matching (BM25) and semantic search (BGE embeddings) retrieves the most relevant passages from the filing for a given question, using a two-stage cascade: keyword search narrows the field first, semantic search picks the best matches from that smaller pool.

**2. Answer generation**
An LLM (Llama-4-Scout, via Groq's free API) answers the question using only the retrieved passages, and states which passage it used.

**3. Faithfulness check**
A second pass verifies whether the cited passage actually supports the specific claim made — not whether it matches a separate "ideal" answer word-for-word, since a shorter but accurate answer should not be penalized.

---

## Data Sources

- **Narrative content** (Business, Risk Factors, MD&A) — pulled via [EdgarTools](https://github.com/dgunning/edgartools), which parses SEC filings into clean, structured sections instead of raw HTML-to-text dumps.
- **Financial figures** (revenue, net income, segment breakdowns, balance sheet, cash flow) — pulled directly from each filing's XBRL-tagged structured data, converted into natural-language sentences. This avoids the number corruption that happens when financial tables are flattened into plain text.
- **Questions** — a mix of GPT-4-generated questions (from the public [virattt/financial-qa-10K](https://huggingface.co/datasets/virattt/financial-qa-10K) dataset) and custom questions generated from sections not covered by that dataset, each independently verified against the real, current 10-K filing.

---

## Handling Messy Source Data

10-K filings are formatted for human readers, not for parsing — tables, exhibit lists, and cover-page elements often collapse into unreadable text when extracted naively. Two specific issues were addressed directly:

**Tables losing their structure.** A revenue table converted to plain text often loses its column boundaries (e.g. region names running directly into dollar figures with no separator). Rather than trying to repair table formatting after the fact, financial figures are sourced from the filing's XBRL data — the same structured, machine-readable layer used for regulatory reporting — and converted into plain sentences (e.g. *"Apple's net sales for the Americas segment in fiscal year 2025 was $178,353 million"*). This keeps the relevant words and the exact figure in the same sentence, which is what both keyword and semantic search need to retrieve it correctly.

**Ambiguous duplicate labels.** The same line-item label can appear multiple times under different financial categories in the underlying XBRL data (e.g. a regional breakdown reported under both revenue and a different metric). Sentence generation was scoped to avoid this ambiguity, ensuring each generated fact maps to a single, unambiguous figure.

---

## Setup

```bash
git clone https://github.com/yourusername/citation-faithfulness-checker
cd citation-faithfulness-checker
pip install -r requirements.txt
cp .env.example .env
# Add your free Groq API key to .env
```

Free API key — no credit card required: [console.groq.com](https://console.groq.com)

---

## Run

```bash
# Download a clean corpus for a company (one-time per company)
python download_corpus.py --ticker AAPL

# Run the full faithfulness check (50 questions)
python run_pipeline.py --ticker AAPL --k 3

# Quick test (10 questions)
python run_pipeline.py --ticker AAPL --k 3 --limit 10
```

---

## Project Structure

```
citation_checker/
├── modules/
│   ├── retriever.py            # Hybrid BM25 + semantic search, cascade retrieval
│   ├── judge_runner.py         # Unified API caller (Groq)
│   ├── answer_generator.py     # Question + retrieved passages → answer + citation
│   └── faithfulness_checker.py # Verifies claim against cited source
├── corpus_v3/                  # Clean, structured 10-K text per company
├── financial_facts/            # XBRL-derived financial facts, as natural sentences
├── qa_data/                    # 400 questions, grounded in real filing content
├── results/                    # Per-company faithfulness results
├── run_pipeline.py              # Master script
└── requirements.txt
```

---

## Limitations

- Retrieval performance varies with how distinctively a fact is phrased — common financial vocabulary ("operating expenses," "year-over-year") sometimes outranks the passage containing the specific number needed.
- Qualitative, narrative facts (e.g., descriptions of company culture or strategy) are harder to retrieve precisely than numeric facts, since they lack a unique anchor like a dollar figure or date.
- Coverage is scoped to Business, Risk Factors, MD&A, Notes, and core financial statements — a small number of questions sourced from other filing sections may have no answer in the current corpus.

---

## Citation

```bibtex
@misc{citation-faithfulness-checker-2025,
  title  = {Citation Faithfulness Checker for Financial Document QA},
  author = {Kapil Khoja},
  year   = {2025},
  url    = {https://github.com/yourusername/citation-faithfulness-checker}
}
```