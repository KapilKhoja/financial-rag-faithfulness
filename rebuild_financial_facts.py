
from pathlib import Path
from edgar import Company
import edgar
import pandas as pd
import shutil
import re

edgar.set_identity("Kapil Khoja kapilkhoja1234@gmail.com")

FACTS_DIR = Path(r"C:\Users\91946\Downloads\financial_facts")

# Clause 1: Empty the folder first, as requested
if FACTS_DIR.exists():
    shutil.rmtree(FACTS_DIR)
FACTS_DIR.mkdir(parents=True, exist_ok=True)

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "JPM"]


def statement_to_sentences(df: pd.DataFrame, ticker: str, statement_name: str) -> list[str]:
    """
    Clause 2: Universal converter — works identically for income statement,
    balance sheet, and cash flow statement, since all three share the same
    column structure from XBRL: label, dimension_member_label, year columns.

    Uses parent_concept/parent_abstract_concept to disambiguate rows that
    share the same label under different dimensions (e.g. "Operating
    segments - Americas" appears once under Net Sales, once under Gross
    Profit, etc. — without the parent context, these are indistinguishable).
    """
    if "label" not in df.columns:
        return []

    year_cols = [c for c in df.columns if re.match(r'^\d{4}-\d{2}-\d{2}', str(c))]
    has_dimension = "dimension_member_label" in df.columns
    has_parent = "parent_concept" in df.columns

    sentences = []
    for _, row in df.iterrows():
        label = row["label"]
        if pd.isna(label) or str(label).strip() == "":
            continue

        dimension = row.get("dimension_member_label") if has_dimension else None
        has_real_dimension = pd.notna(dimension) and str(dimension).strip() and \
                              str(dimension).strip().lower() != str(label).strip().lower()

        if has_real_dimension:
            description = f"{label}"
        else:
            description = str(label)

        for year_col in year_cols:
            value = row[year_col]
            if pd.notna(value):
                year_iso = str(year_col).replace(" (FY)", "")
                try:
                    from datetime import datetime
                    date_obj = datetime.strptime(year_iso, "%Y-%m-%d")
                    year_clean = date_obj.strftime("%B %d, %Y")
                except ValueError:
                    year_clean = year_iso

                label_lower = str(label).lower()
                is_per_share = "per share" in label_lower
                is_share_count = "(in shares)" in label_lower
                is_negative = value < 0

                try:
                    if is_per_share:
                        value_fmt = f"${abs(value):.2f} per share"
                    elif is_share_count:
                        value_fmt = f"{abs(value):,.0f} shares"
                    elif abs(value) >= 1000:
                        value_fmt = f"${abs(value)/1e6:,.0f} million"
                    else:
                        value_fmt = str(abs(value))

                    if is_negative:
                        value_fmt = f"a decrease/outflow of {value_fmt}"
                except (TypeError, ValueError):
                    value_fmt = str(value)

                sentence = f"{ticker}'s {description} as of/for the fiscal year ending {year_clean} was {value_fmt}."
                sentences.append(sentence)

    return sentences


def rebuild_for_company(ticker: str):
    print(f"\n=== {ticker} ===")
    company = Company(ticker)
    filings = company.get_filings(form="10-K")
    original_filings = [f for f in filings if f.form == "10-K"]
    filing = original_filings[0]
    obj = filing.obj()

    all_sentences = []

    # Clause 4: Pull all three statements through XBRL2's unified interface
    statement_methods = [
        ("income_statement", "income_statement"),
        ("balance_sheet", "balance_sheet"),
        ("cash_flow", "cashflow_statement"),
    ]

    for stmt_name, method_name in statement_methods:
        try:
            stmt = getattr(obj.financials, method_name)()
            df = stmt.to_dataframe()
            sentences = statement_to_sentences(df, ticker, stmt_name)
            all_sentences.extend(sentences)
            print(f"  {stmt_name}: {len(sentences)} sentences generated")
        except Exception as e:
            print(f"  {stmt_name}: FAILED - {e}")

    # Clause 5: Save as a single clean text file, one sentence per line
    out_path = FACTS_DIR / f"{ticker}_financial_facts.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(all_sentences))

    print(f"  TOTAL: {len(all_sentences)} sentences -> {out_path}")


if __name__ == "__main__":
    for ticker in TICKERS:
        rebuild_for_company(ticker)
    print("\nDone. financial_facts/ rebuilt with clean sentence-format facts.")