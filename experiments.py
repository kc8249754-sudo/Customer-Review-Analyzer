"""Concept experiments for the assignment: tokens, context, temperature.

  python experiments.py tokens        # how input size maps to tokens, latency
  python experiments.py context       # does position of key info matter?
  python experiments.py temperature   # consistency across temperatures
  python experiments.py temperature --top-p-sweep   # vary top_p instead

Each experiment prints a markdown table and saves a CSV to results/.
"""
import argparse
import os
from collections import Counter

import pandas as pd

from analyzer import analyze, chat, get_client, get_model
from evaluate import to_markdown
from prompts import build_messages

RESULTS_DIR = "results"


def _save(df, name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = f"{RESULTS_DIR}/{name}.csv"
    df.to_csv(path, index=False)
    print(f"\nSaved {path}")


# ---------------------------------------------------------------- tokens ---

def exp_tokens(df, client, strategy):
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        enc = None

    rows = []
    for n in (1, 3, 6, 12, 24):
        text = " ".join(df["review"].head(n).tolist())
        res = analyze(text, strategy, 0.0, 1.0, None, client)
        rows.append({
            "reviews_in_input": n,
            "input_chars": len(text),
            "input_words": len(text.split()),
            "tiktoken_estimate": len(enc.encode(text)) if enc else "n/a",
            "api_prompt_tokens": res.prompt_tokens,
            "api_completion_tokens": res.completion_tokens,
            "latency_s": res.latency_s,
        })
    out = pd.DataFrame(rows)
    out["chars_per_token"] = (out["input_chars"] / out["api_prompt_tokens"].replace(0, pd.NA)).astype(float).round(2)
    print(to_markdown(out))
    print("\nNote: api_prompt_tokens includes the fixed prompt (system text + examples); "
          "the growth between rows is what the extra reviews cost.")
    _save(out, "exp_tokens")


# --------------------------------------------------------------- context ---

NEEDLE = ("ORDER-7731: They delivered an iron when I had ordered a blender. "
          "This is not what I paid for.")
QUESTION = ("Several customer reviews are listed above. Find the review that mentions "
            "ORDER-7731 and answer with ONLY its complaint category, chosen from: none, "
            "product_defect, late_delivery, wrong_item, poor_service, pricing, other.")


def exp_context(df, client):
    fillers = df[df["complaint_category"] != "wrong_item"]["review"].tolist()
    rows = []
    for size in (10, 40, 100):
        pool = [fillers[i % len(fillers)] for i in range(size - 1)]
        for position in ("start", "middle", "end"):
            idx = {"start": 0, "middle": len(pool) // 2, "end": len(pool)}[position]
            items = pool[:idx] + [NEEDLE] + pool[idx:]
            body = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(items))
            messages = [{"role": "user", "content": f"{body}\n\n{QUESTION}"}]
            text, usage, latency = chat(messages, 0.0, 1.0, None, client, False, max_tokens=1024)
            answer = text.strip().lower().replace(".", "")
            rows.append({
                "reviews_in_context": size,
                "needle_position": position,
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
                "model_answer": answer[:40],
                "correct": "wrong_item" in answer,
            })
    out = pd.DataFrame(rows)
    print(to_markdown(out))
    _save(out, "exp_context")


# ----------------------------------------------------------- temperature ---

def exp_temperature(df, client, strategy, runs, n_reviews, top_p_sweep):
    sample = df.head(n_reviews)
    settings = ([("top_p", v) for v in (0.1, 0.5, 1.0)] if top_p_sweep
                else [("temperature", v) for v in (0.0, 0.5, 1.0)])
    rows = []
    for knob, value in settings:
        temperature = 0.7 if knob == "top_p" else value
        top_p = value if knob == "top_p" else 1.0
        agree, valid, diverse, total = 0, 0, 0, 0
        for _, r in sample.iterrows():
            results = [analyze(r["review"], strategy, temperature, top_p, None, client)
                       for _ in range(runs)]
            labels = [(x.sentiment, x.category) for x in results]
            majority = Counter(labels).most_common(1)[0][1]
            agree += majority / runs
            valid += sum(x.schema_valid for x in results) / runs
            replies = {(x.parsed or {}).get("suggested_reply", "") for x in results}
            diverse += len(replies) / runs
            total += 1
        rows.append({
            knob: value,
            "runs_per_review": runs,
            "label_consistency": round(agree / total, 3),
            "schema_valid_rate": round(valid / total, 3),
            "reply_diversity": round(diverse / total, 3),
        })
        print(f"done {knob}={value}")
    out = pd.DataFrame(rows)
    print("\n" + to_markdown(out))
    print("\nlabel_consistency: 1.0 = same label every run. "
          "reply_diversity: 1/runs = identical replies, 1.0 = every reply different.")
    _save(out, "exp_top_p" if top_p_sweep else "exp_temperature")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=["tokens", "context", "temperature"])
    p.add_argument("--data", default="test_reviews.csv")
    p.add_argument("--strategy", default="full")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--n-reviews", type=int, default=10)
    p.add_argument("--top-p-sweep", action="store_true")
    args = p.parse_args()

    df = pd.read_csv(args.data)
    client = get_client()
    print(f"Model: {get_model()}")
    if args.experiment == "tokens":
        exp_tokens(df, client, args.strategy)
    elif args.experiment == "context":
        exp_context(df, client)
    else:
        exp_temperature(df, client, args.strategy, args.runs, args.n_reviews, args.top_p_sweep)


if __name__ == "__main__":
    main()