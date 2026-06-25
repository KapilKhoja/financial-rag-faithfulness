# answer_generator.py
# Given a question and retrieved chunks, asks the LLM to answer
# and state which chunk it used.

from modules.judge_runner import JudgeRunner

# Updated ANSWER_SYSTEM_PROMPT — loosens the "100% certain" rule that
# was causing rejection of valid, clearly-stated facts (confirmed via
# evidence: model said "cannot find" even when the exact number was
# present in a retrieved chunk, rank #1, for 7 confirmed cases).

ANSWER_SYSTEM_PROMPT = """You are a financial analyst assistant. You will be given a question and 
several numbered passages retrieved from a company's 10-K filing.

STRICT RULES:
1. Answer using ONLY information that is EXPLICITLY stated in the passages. Do not infer, guess, or fill in missing details.
2. If a passage mentions a related topic but does NOT state the exact fact needed to answer the question, treat it as NOT containing the answer.
3. Do not combine information from multiple passages to construct an answer unless each individual fact you state is explicitly present in at least one passage.
4. Be skeptical of generic risk language, legal disclaimers, or checkbox/cover-page content as a source — but if a passage clearly and specifically addresses the topic in the question with concrete facts, use it even if surrounding text is boilerplate.
5. If a passage contains the specific number, date, or fact needed — even if it's phrased in an unusual or structured format (e.g. "Company's [Label] for the fiscal year ending [date] was [value]") — treat that as a valid, citable source. Do not reject a fact just because its phrasing looks mechanical or unfamiliar.
6. Only say "I cannot find this information in the provided passages" if NONE of the passages contain the specific fact needed — not because the phrasing seems unusual.

After your answer, on a new line write "CITED_CHUNK:" followed by ONLY the single passage number that most directly and explicitly supports your answer."""

def build_user_prompt(question: str, chunks: list[str]) -> str:
    # Clause 1: Format the question and numbered chunks into one prompt
    parts = [f"Question: {question}\n"]
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[Passage {i}]\n{chunk}\n")
    return "\n".join(parts)


def generate_answer(question: str, chunks: list[str], runner: JudgeRunner) -> dict:
    # Clause 2: Call the LLM and parse out the answer + cited chunk number
    prompt = build_user_prompt(question, chunks)
    raw = runner.call(ANSWER_SYSTEM_PROMPT, prompt, max_tokens=200)

    # Split answer from cited chunk marker
    if "CITED_CHUNK:" in raw:
        answer_part, cited_part = raw.split("CITED_CHUNK:", 1)
        answer = answer_part.strip()
        cited_str = cited_part.strip()
        # Extract first digit found
        cited_num = next((int(c) for c in cited_str if c.isdigit()), None)
    else:
        answer = raw.strip()
        cited_num = None

    cited_chunk_text = chunks[cited_num - 1] if cited_num and 1 <= cited_num <= len(chunks) else None

    return {
        "question": question,
        "answer": answer,
        "cited_chunk_number": cited_num,
        "cited_chunk_text": cited_chunk_text,
        "raw_response": raw,
    }
