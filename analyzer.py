"""Core LLM call + parsing + validation for the Customer Review Analyzer.

Works with any OpenAI-compatible endpoint (Groq, Gemini, Ollama, OpenAI...).
Configure with environment variables (or a .env file):

  LLM_API_KEY   your key (for Ollama any non-empty string works)
  LLM_BASE_URL  default: Groq  https://api.groq.com/openai/v1
  LLM_MODEL     default: llama-3.3-70b-versatile
"""
import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

from prompts import CATEGORIES, SENTIMENTS, build_messages

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.3-70b-versatile"


def get_client():
    from openai import OpenAI

    key = os.getenv("LLM_API_KEY")
    if not key:
        raise RuntimeError(
            "LLM_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL),
                  timeout=120.0, max_retries=2)


def get_model() -> str:
    return os.getenv("LLM_MODEL", DEFAULT_MODEL)


# --------------------------------------------------------------------------
# Parsing and validation
# --------------------------------------------------------------------------

def extract_json(text: str) -> Optional[dict]:
    """Parse JSON from a model reply, tolerating ```json fences and extra prose."""
    if not text:
        return None
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def validate(obj: Optional[dict]) -> list:
    """Return a list of schema problems (empty list = valid)."""
    if obj is None:
        return ["not parseable as JSON"]
    problems = []
    for key in ("sentiment", "rating_estimate", "topics", "complaint_category", "suggested_reply"):
        if key not in obj:
            problems.append(f"missing key: {key}")
    if problems:
        return problems
    if str(obj["sentiment"]).strip().lower() not in SENTIMENTS:
        problems.append(f"bad sentiment: {obj['sentiment']!r}")
    if str(obj["complaint_category"]).strip().lower() not in CATEGORIES:
        problems.append(f"bad complaint_category: {obj['complaint_category']!r}")
    rating = obj["rating_estimate"]
    if isinstance(rating, bool) or not isinstance(rating, int) or not 1 <= rating <= 5:
        problems.append(f"bad rating_estimate: {rating!r}")
    topics = obj["topics"]
    if not isinstance(topics, list) or not topics or not all(isinstance(t, str) for t in topics):
        problems.append("topics must be a non-empty list of strings")
    reply = obj["suggested_reply"]
    if not isinstance(reply, str) or not reply.strip():
        problems.append("suggested_reply must be a non-empty string")
    return problems


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------

@dataclass
class AnalysisResult:
    review: str
    strategy: str
    temperature: float
    top_p: float
    model: str
    raw: str = ""
    parsed: Optional[dict] = None
    json_parsed: bool = False
    schema_valid: bool = False
    problems: list = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    error: str = ""

    @property
    def sentiment(self) -> str:
        return str(self.parsed.get("sentiment", "")).strip().lower() if self.parsed else ""

    @property
    def category(self) -> str:
        return str(self.parsed.get("complaint_category", "")).strip().lower() if self.parsed else ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sentiment"] = self.sentiment
        d["category"] = self.category
        return d


def chat(messages, temperature=0.0, top_p=1.0, model=None, client=None,
         json_mode=False, max_tokens=4096, max_retries=6):
    """Low-level chat call with retries. Returns (text, usage, latency).

    max_tokens is generous because "thinking" models (e.g. Gemini Flash) count
    hidden reasoning tokens against it. Set LLM_REASONING_EFFORT=low in .env to
    reduce thinking (faster); it is dropped automatically if the model rejects it.
    """
    from openai import (APIConnectionError, APITimeoutError, BadRequestError,
                        InternalServerError, RateLimitError)

    client = client or get_client()
    model = model or get_model()
    kwargs = dict(model=model, messages=messages, temperature=temperature,
                  top_p=top_p, max_tokens=max_tokens)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    effort = os.getenv("LLM_REASONING_EFFORT")
    if effort:
        kwargs["reasoning_effort"] = effort

    last_exc = None
    for attempt in range(max_retries):
        try:
            t0 = time.perf_counter()
            resp = client.chat.completions.create(**kwargs)
            latency = time.perf_counter() - t0
            usage = getattr(resp, "usage", None)
            return resp.choices[0].message.content or "", usage, latency
        except (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError) as exc:
            last_exc = exc  # temporary: rate limit, 503 overload, network blip
            time.sleep(min(2 ** attempt * 2, 30))
        except BadRequestError:
            # Some providers reject optional parameters; drop them one at a time.
            if "response_format" in kwargs:
                kwargs.pop("response_format")
            elif "reasoning_effort" in kwargs:
                kwargs.pop("reasoning_effort")
            else:
                raise
    raise RuntimeError(f"Gave up after {max_retries} attempts. Last error: {last_exc}")


def analyze(review, strategy="full", temperature=0.0, top_p=1.0, model=None, client=None):
    model = model or get_model()
    res = AnalysisResult(review=review, strategy=strategy, temperature=temperature,
                         top_p=top_p, model=model)
    messages, json_mode = build_messages(strategy, review)
    try:
        text, usage, latency = chat(messages, temperature, top_p, model, client, json_mode)
    except Exception as exc:  # keep batch runs alive
        res.error = f"{type(exc).__name__}: {exc}"
        res.problems = [res.error]
        return res

    res.raw = text
    res.latency_s = round(latency, 3)
    if usage is not None:
        res.prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        res.completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    res.parsed = extract_json(text)
    res.json_parsed = res.parsed is not None
    res.problems = validate(res.parsed)
    res.schema_valid = not res.problems
    return res