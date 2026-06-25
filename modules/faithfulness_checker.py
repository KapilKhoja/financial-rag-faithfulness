# faithfulness_checker.py
# Checks whether the cited chunk actually supports the SPECIFIC claim


from modules.judge_runner import JudgeRunner

FAITHFULNESS_SYSTEM_PROMPT = """You are a strict fact-checker for a financial RAG system.

You will be given a CLAIM (an answer an AI system gave) and a SOURCE passage (the text it was supposed to be based on).

Your ONLY job: determine if the SOURCE passage contains information that CONTRADICTS or FAILS TO SUPPORT the specific claim made.

IMPORTANT RULES:
- Do NOT penalize the claim for being less detailed or shorter than you might expect. A partial-but-true statement is SUPPORTED, not unsupported.
- Only mark UNSUPPORTED if the claim states something the source does not say, or contradicts the source, or uses a wrong number/name/date that doesn't match the source.
- Only mark PARTIAL if the claim makes multiple distinct factual assertions and at least one is supported while another is wrong or unverifiable from the source.
- If the claim's core assertion matches the source, mark SUPPORTED even if the source contains additional detail the claim didn't mention.

Reply with EXACTLY one word:
SUPPORTED    - the claim's core factual assertion matches the source (even if less detailed)
UNSUPPORTED  - the claim states something not in the source, or contradicts the source
PARTIAL      - the claim makes multiple assertions and only some are supported"""


def check_faithfulness(claim: str, source: str, runner: JudgeRunner) -> str:
    # Clause 1: No citation at all = cannot be supported
    if not source:
        return "UNSUPPORTED"

    # Clause 2: Ask the LLM if the source supports the SPECIFIC claim made
    # (not whether it matches a separate gold answer's full scope)
    prompt = f"""CLAIM: {claim}

SOURCE: {source}

Does the SOURCE support this specific CLAIM (even if the source has more detail than the claim mentions)?

Verdict:"""

    raw = runner.call(FAITHFULNESS_SYSTEM_PROMPT, prompt, max_tokens=100)

    text = raw.strip().upper()
    if "SUPPORTED" in text and "UN" not in text:
        return "SUPPORTED"
    if "UNSUPPORTED" in text:
        return "UNSUPPORTED"
    if "PARTIAL" in text:
        return "PARTIAL"
    return "UNCLEAR"