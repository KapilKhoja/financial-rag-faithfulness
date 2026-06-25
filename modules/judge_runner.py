# judge_runner.py
# Unified interface for calling Groq or Cerebras models.

import os
import time
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

SAFE_RPM = {
    "groq":     24,
    "cerebras": 5,
    "ainative": 10,
}

MODEL_TO_PROVIDER = {
    "llama-3.1-8b-instant":                    "groq",
    "llama-3.3-70b-versatile":                 "groq",
    "meta-llama/llama-4-scout-17b-16e-instruct": "groq",
    "gpt-oss-120b":                             "cerebras",
    "gpt-4-7550":                               "ainative",
}


class JudgeRunner:

    def __init__(self, model: str = "llama-3.1-8b-instant", verbose: bool = False):
        # Clause 1: Determine provider and set up client + rate limiting
        if model not in MODEL_TO_PROVIDER:
            raise ValueError(f"Unknown model '{model}'. Choose from: {list(MODEL_TO_PROVIDER.keys())}")

        self.model    = model
        self.provider = MODEL_TO_PROVIDER[model]
        self.verbose  = verbose
        self._min_gap = 60.0 / SAFE_RPM[self.provider]
        self._last_call_at = 0.0

        self.client = (
            self._build_groq_client() if self.provider == "groq"
            else self._build_cerebras_client() if self.provider == "cerebras"
            else self._build_ainative_client()
        )

        console.print(f"[green]✓ JudgeRunner ready[/green] — {model} via {self.provider}")

    def call(self, system_prompt: str, user_prompt: str, max_tokens: int = 200,
              temperature: float = 0.2, retries: int = 3) -> str:
        # Clause 2: Make a chat completion call with retry logic
        for attempt in range(retries):
            try:
                self._respect_rate_limit()
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                )

                if self.provider in ("cerebras", "ainative"):
                    # Clause 3: gpt-oss-120b is a reasoning model — answer may be in
                    # the 'reasoning' field instead of 'content'
                    msg = response.choices[0].message
                    text = (msg.content or getattr(msg, "reasoning", "") or "").strip()
                else:
                    text = response.choices[0].message.content.strip()

                if self.verbose:
                    console.print(f"  [dim]{text[:100]}...[/dim]")
                return text

            except Exception as exc:
                backoff = 2 ** attempt
                console.print(f"  [yellow]Attempt {attempt+1}/{retries} failed: {exc}. Retrying in {backoff}s...[/yellow]")
                time.sleep(backoff)

        console.print("  [red]All retries exhausted.[/red]")
        return "ERROR"

    def _respect_rate_limit(self):
        # Clause 4: Sleep to stay within free-tier RPM cap
        elapsed = time.monotonic() - self._last_call_at
        if elapsed < self._min_gap:
            time.sleep(self._min_gap - elapsed)
        self._last_call_at = time.monotonic()

    def _build_groq_client(self):
        # Clause 5: Build Groq client
        from groq import Groq
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise EnvironmentError("GROQ_API_KEY not set. Add it to your .env file.")
        return Groq(api_key=key)

    def _build_cerebras_client(self):
        # Clause 6: Build Cerebras client (OpenAI-compatible)
        from openai import OpenAI
        key = os.getenv("CEREBRAS_API_KEY")
        if not key:
            raise EnvironmentError("CEREBRAS_API_KEY not set. Add it to your .env file.")
        return OpenAI(api_key=key, base_url="https://api.cerebras.ai/v1")
    
    def _build_ainative_client(self):
        from openai import OpenAI

        key = os.getenv("AINATIVE_API_KEY")
        if not key:
            raise EnvironmentError("AINATIVE_API_KEY not set. Add it to your .env file.")

        return OpenAI(
            api_key=key,
            base_url="https://api.ainative.studio/api/v1"
    )