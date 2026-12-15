"""Compare prompt strategies on the labelled test set.

Examples
  python evaluate.py                                  # all 5 strategies, temperature 0
  python evaluate.py --strategies zero_shot full      # just two
  python evaluate.py --limit 8                        # quick smoke test
  python evaluate.py --temperature 0.7 --top-p 0.9

Outputs (in results/):
  raw_<timestamp>.csv           every prediction, raw reply and validation problems
  summary_<timestamp>.csv       one row per strategy
  strategy_comparison.png       bar chart for the report
Prints a markdown table you can paste straight into the report.
"""
import argparse
import os
import time
from datetime import datetime

import pandas as pd

from analyzer import analyze, get_client, get_model
from prompts import STRATEGIES

RESULTS_DIR = "results"


def run_strategy(df, strategy, temperature=0.0, top_p=1.0, client=None, model=None,
                 sleep_s=0.0):
    rows = []
    for _, row in df.iterrows():
        res = analyze(row["review"], strategy, temperature, top_p, model, client)
        d = res.to_dict()
        d.update(id=row["id"], true_sentiment=row["sentiment"],
                 true_category=row["complaint_category"])
        d["sentiment_correct"] = d["sentiment"] == row["sentiment"]
        d["category_correct"] = d["category"] == row["complaint_category"]
        rows.append(d)
        if sleep_s:
            time.sleep(sleep_s)
    return pd.DataFrame(rows)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    g = raw.groupby("strategy", sort=False)
    out = pd.DataFrame({
        "n": g.size(),
        "json_parse_rate": g["json_parsed"].mean(),
        "schema_valid_rate": g["schema_valid"].mean(),
        "sentiment_acc": g["sentiment_correct"].mean(),
        "category_acc": g["category_correct"].mean(),
        "avg_prompt_tokens": g["prompt_tokens"].mean(),
        "avg_completion_tokens": g["completion_tokens"].mean(),
        "avg_latency_s": g["latency_s"].mean(),
    }).reset_index()
    return out.round(3)


def to_markdown(summary: pd.DataFrame) -> str:
    cols = list(summary.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in summary.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def make_chart(summary: pd.DataFrame, path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = range(len(summary))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([i - w for i in x], summary["sentiment_acc"], w, label="Sentiment accuracy")
    ax.bar(list(x), summary["category_acc"], w, label="Category accuracy")
    ax.bar([i + w for i in x], summary["schema_valid_rate"], w, label="Schema-valid rate")
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary["strategy"], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Prompt strategy comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="test_reviews.csv")
    p.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=None, help="use only the first N reviews")
    p.add_argument("--sleep", type=float, default=0.5, help="pause between calls (free-tier limits)")
    args = p.parse_args()

    df = pd.read_csv(args.data)
    if args.limit:
        df = df.head(args.limit)

    client = get_client()
    print(f"Model: {get_model()} | reviews: {len(df)} | temperature: {args.temperature}")

    frames = []
    for s in args.strategies:
        print(f"Running {s} ...")
        frames.append(run_strategy(df, s, args.temperature, args.top_p, client, sleep_s=args.sleep))
    raw = pd.concat(frames, ignore_index=True)
    summary = summarize(raw)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw.drop(columns=["parsed"]).to_csv(f"{RESULTS_DIR}/raw_{stamp}.csv", index=False)
    summary.to_csv(f"{RESULTS_DIR}/summary_{stamp}.csv", index=False)
    make_chart(summary, f"{RESULTS_DIR}/strategy_comparison.png")

    print("\n" + to_markdown(summary))
    print(f"\nSaved to {RESULTS_DIR}/ (raw, summary, strategy_comparison.png)")


if __name__ == "__main__":
    main()
