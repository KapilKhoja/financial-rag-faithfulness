# retriever.py
# Hybrid retriever combining BM25 (exact keyword matching) with
# BGE-base semantic embeddings, on a clean corpus (corpus_v2/ +
# financial_facts/). BM25 ensures precise financial-fact sentences
# (which use formal/structured phrasing) score well for exact-term
# matches like "diluted", "earnings per share", "2025" — while
# embeddings still handle conceptual narrative questions.

import re
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

CORPUS_DIR = Path(__file__).parent.parent / "corpus_v3"
FACTS_DIR  = Path(__file__).parent.parent / "financial_facts"

_model = None
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def get_embedding_model():
    # Clause 1: Load the embedding model once and cache it
    global _model
    if _model is None:
        _model = SentenceTransformer("BAAI/bge-base-en-v1.5")
    return _model


def chunk_text(text: str, target_words: int = 250) -> list[str]:
    # Clause 2: Split text into sentence-aware chunks (never breaks mid-sentence)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current_chunk, current_word_count = [], [], 0

    for sentence in sentences:
        sentence_words = len(sentence.split())
        if current_word_count + sentence_words > target_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_word_count = sentence_words
        else:
            current_chunk.append(sentence)
            current_word_count += sentence_words

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def financial_facts_to_sentences(ticker: str) -> list[str]:
    # Clause 3: Load pre-generated, clean financial fact sentences from
    # the rebuilt financial_facts/{ticker}_financial_facts.txt file.
    # These were already converted to natural-language sentences by
    # rebuild_financial_facts.py — covering income statement, balance
    # sheet, and cash flow statement, including segment/product
    # dimensional breakdowns (e.g. "Operating segments - Americas").
    facts_path = FACTS_DIR / f"{ticker}_financial_facts.txt"
    if not facts_path.exists():
        return []

    with open(facts_path, "r", encoding="utf-8") as f:
        sentences = [line.strip() for line in f if line.strip()]

    return sentences


MONTH_NAMES = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}


def normalize_dates(text: str) -> str:
    # Clause 3b: Convert "September 30, 2024" style dates into a single
    # token "30-09-2024" so BM25 treats the whole date as one unit instead
    # of three separate, dilutable tokens ("september", "30", "2024").
    # This must run on BOTH chunks and queries for matching to work.
    pattern = re.compile(
        r'\b(' + '|'.join(MONTH_NAMES.keys()) + r')\s+(\d{1,2}),?\s+(\d{4})\b',
        re.IGNORECASE
    )

    def replace(match):
        month_name, day, year = match.groups()
        month_num = MONTH_NAMES[month_name.lower()]
        day_padded = day.zfill(2)
        return f"{month_name} {day}, {year} DATETOKEN_{day_padded}-{month_num}-{year}"

    return pattern.sub(replace, text)


def tokenize(text: str) -> list[str]:
    # Clause 4: Tokenizer for BM25 — normalize dates first, then split
    text = normalize_dates(text)
    return re.findall(r'\w+', text.lower())


class CompanyRetriever:
    """
    Hybrid retriever: combines BM25 keyword scores with BGE semantic
    similarity scores. Final score = weighted sum of both, normalized.

    Usage:
        retriever = CompanyRetriever("AAPL")
        top_chunks = retriever.retrieve("What was Apple's diluted EPS in 2025?", k=3)
    """

    def __init__(self, ticker: str, target_words: int = 250, bm25_weight: float = 0.4):
        self.ticker = ticker
        self.bm25_weight = bm25_weight  # 0.0 = pure semantic, 1.0 = pure keyword

        filepath = CORPUS_DIR / f"{ticker}.txt"
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        narrative_chunks = chunk_text(text, target_words=target_words)
        fact_chunks = financial_facts_to_sentences(ticker)
        self.chunks = narrative_chunks + fact_chunks

        # Clause 5: Build BM25 index (keyword search)
        tokenized_chunks = [tokenize(c) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)

        # Clause 6: Build embedding index (semantic search)
        model = get_embedding_model()
        self.chunk_embeddings = model.encode(self.chunks, show_progress_bar=False, normalize_embeddings=True)

        print(f"[{ticker}] Loaded {len(narrative_chunks)} narrative chunks + "
              f"{len(fact_chunks)} financial facts = {len(self.chunks)} total "
              f"(hybrid BM25 + BGE-base).")

    def retrieve(self, question: str, k: int = 3, bm25_candidates: int = 30) -> list[str]:
        # Clause 7: Stage 1 — BM25 does a fast, broad first pass over the
        # ENTIRE corpus, narrowing it down to bm25_candidates (e.g. 30).
        # This is cheap and casts a wide net.
        bm25_scores = np.array(self.bm25.get_scores(tokenize(question)))
        candidate_idx = np.argsort(bm25_scores)[::-1][:bm25_candidates]

        # Clause 8: Stage 2 — semantic search RE-SCORES only the small
        # candidate pool from Stage 1, then picks the final top-k. Since
        # this only runs on ~30 chunks (not the whole corpus), it can
        # afford to be more discriminating without extra cost.
        model = get_embedding_model()
        q_embedding = model.encode([BGE_QUERY_PREFIX + question], normalize_embeddings=True)[0]

        candidate_embeddings = self.chunk_embeddings[candidate_idx]
        semantic_scores_on_candidates = np.dot(candidate_embeddings, q_embedding)

        # Re-rank the candidates by their semantic score, take top-k
        reranked_order = np.argsort(semantic_scores_on_candidates)[::-1][:k]
        final_idx = candidate_idx[reranked_order]

        return [self.chunks[i] for i in final_idx]


if __name__ == "__main__":
    # Clause 10: Quick test
    retriever = CompanyRetriever("AAPL")
    question = "What was Apple's diluted earnings per share for fiscal year 2025?"
    chunks = retriever.retrieve(question, k=3)

    print(f"\nQuestion: {question}")
    for i, c in enumerate(chunks):
        print(f"\n--- Chunk {i+1} ---")
        print(c[:300])