# run_pipeline.py
# Master script: runs the full citation faithfulness pipeline.
#
# For each question:
#   1. Retrieve top-k chunks from the company's 10-K
#   2. Ask the LLM to answer using those chunks + cite which one it used
#   3. Check if the cited chunk actually supports the answer
#      (separately tracks RETRIEVAL_FAILURE when model honestly says it can't find the answer)
#
# Usage:
#   python run_pipeline.py --ticker AAPL
#   python run_pipeline.py --ticker AAPL --limit 10 --k 5

import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from rich.console import Console
from rich.panel import Panel

from modules.retriever import CompanyRetriever
from modules.judge_runner import JudgeRunner
from modules.answer_generator import generate_answer
from modules.faithfulness_checker import check_faithfulness

console = Console()
QA_DIR = Path("qa_data")
RESULTS_DIR = Path("results")


def load_questions(ticker: str) -> pd.DataFrame:
    # Clause 1: Load the question set for one company
    path = QA_DIR / f"{ticker}_questions.csv"
    df = pd.read_csv(path, escapechar="\\")
    return df


def run_pipeline(ticker: str, limit: int = None, k: int = 5):
    console.print(Panel.fit(
        f"[bold white]Citation Faithfulness Checker[/bold white]\n"
        f"[dim]Company: {ticker}[/dim]",
        border_style="cyan",
    ))

    # Clause 2: Load questions and build retriever
    df = load_questions(ticker)
    if limit:
        df = df.head(limit)
    console.print(f"Loaded {len(df)} questions for {ticker}")

    retriever = CompanyRetriever(ticker)
    runner = JudgeRunner(model= "meta-llama/llama-4-scout-17b-16e-instruct")

    results = []

    # Clause 3: Run the 3-step pipeline per question
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {ticker}"):
        question = row["Question"]
        gold_source = row["Source"]

        # Step 1: retrieve
        retrieved_chunks = retriever.retrieve(question, k=k)

        # Step 2: answer + cite
        answer_result = generate_answer(question, retrieved_chunks, runner)

        # Clause 4: Detect honest "cannot find" responses as a separate category
        # from genuine hallucination/unsupported-citation failures
        answer_lower = answer_result["answer"].lower()
        if "cannot find" in answer_lower or "not contained" in answer_lower or "no passage" in answer_lower:
            verdict = "RETRIEVAL_FAILURE"
        else:
            # Step 3: faithfulness check
            verdict = check_faithfulness(
                claim=answer_result["answer"],
                source=answer_result["cited_chunk_text"],
                runner=runner,
            )

        results.append({
            "question": question,
            "gold_source": gold_source,
            "answer": answer_result["answer"],
            "cited_chunk_number": answer_result["cited_chunk_number"],
            "cited_chunk_text": answer_result["cited_chunk_text"],
            "faithfulness_verdict": verdict,
        })

    # Clause 5: Compute summary stats and save
    results_df = pd.DataFrame(results)
    counts = results_df["faithfulness_verdict"].value_counts()

    console.print(f"\n[bold]Results for {ticker}[/bold]")
    for verdict, count in counts.items():
        pct = count / len(results_df) * 100
        console.print(f"  {verdict:18s}: {count:3d}  ({pct:.1f}%)")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_file = RESULTS_DIR / f"{ticker}_faithfulness_results.csv"
    results_df.to_csv(out_file, index=False)
    console.print(f"\n[green]✓ Saved → {out_file}[/green]")

    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", type=str, required=True, help="Company ticker, e.g. AAPL")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions (for quick testing)")
    parser.add_argument("--k", type=int, default=5, help="Number of chunks to retrieve")
    args = parser.parse_args()

    run_pipeline(args.ticker, limit=args.limit, k=args.k)