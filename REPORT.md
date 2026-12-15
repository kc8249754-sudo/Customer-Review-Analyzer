# Customer Review Analyzer: Report

**Course topic:** Transformers, LLM Fundamentals & Prompt Engineering
**Name / Roll no.:**
**Model and provider used:** (e.g. llama-3.3-70b-versatile on Groq)
**Date:**

## 1. Introduction
- Problem: businesses receive many free-text reviews; manual triage is slow.
- What the app does (input, JSON output, reply draft).
- Why an LLM suits this task (one paragraph).

## 2. Background
Keep this short (about one page) and in your own words.
- Transformer idea: self-attention, tokens as units, context window, next-token prediction.
- How an LLM generates text: logits, sampling, temperature, top-p.
- Why prompt design matters for a fixed model.

## 3. System design
- Architecture sketch: UI → prompt builder → LLM API → parser/validator → output.
- Output schema (sentiment, rating_estimate, topics, complaint_category, suggested_reply).
- The 5 strategies and what each one adds (table).

| Strategy | Adds |
|---|---|
| zero_shot | |
| few_shot | |
| contextual | |
| system_structured | |
| full | |

## 4. Experiments and observations

### 4.1 Tokens
Paste the table from `results/exp_tokens.csv`.
- How do words and characters relate to tokens (chars per token)?
- How does input size affect latency and cost? Note the fixed overhead of the few-shot prompt.

### 4.2 Context
Paste the table from `results/exp_context.csv`.
- Did accuracy change with the number of reviews or the position of the key review?

### 4.3 Temperature and top-p
Paste the table from `results/exp_temperature.csv` (and `exp_top_p.csv`).
- Label consistency, valid-JSON rate and reply diversity at each setting.
- Which setting would you use for classification, and which for drafting replies?

### 4.4 Prompt strategy comparison
Paste the table from `evaluate.py` and include `results/strategy_comparison.png`.
- Which strategy gave the best sentiment and category accuracy?
- What did structured prompting do to the schema-valid rate?
- Where did few-shot help most (look at the sarcasm and mixed reviews)?
- Token and latency cost of each strategy against the gain.

### 4.5 Error analysis
List 3 to 5 reviews the model got wrong in `raw_*.csv`. For each: the review, true label,
predicted label, and your explanation (ambiguous label, sarcasm, missing context, and so on).

## 5. Findings
5 to 7 bullet points, each backed by a number from your tables.

## 6. Limitations
- Small test set (24 reviews) and hand-written labels.
- Single model; results may differ on other models.
- Non-determinism even at low temperature on some providers.
- Replies are drafts and need human review before sending.

## 7. Conclusion and future work
- Which prompt design you recommend and why.
- Next steps: larger labelled set, other models, retrieval of company policy documents,
  human evaluation of reply quality.

## Appendix
- Final prompts (copy from `prompts.py`).
- Screenshots of the app.
- Link to the GitHub repository.
