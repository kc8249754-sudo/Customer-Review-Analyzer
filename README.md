# Customer Review Analyzer: Report

**Course topic:** Transformers, LLM Fundamentals & Prompt Engineering
**Name /** KRISH CHOUHAN
**Model and provider used:** gemini-3.5-flash-lite via the Google Gemini API (OpenAI-compatible endpoint)
**Date:** 15 December 2026

## 1. Introduction

Online stores receive large numbers of free-text customer reviews, and reading them one by one to find complaints and draft replies is slow. This project builds a **Customer Review Analyzer**: given one review, a large language model (LLM) returns a JSON object containing the sentiment, an estimated star rating, topics, a complaint category and a draft support reply.

An LLM suits this task because the input is unstructured natural language, sometimes with sarcasm or mixed English and Hindi, and the output needs judgement (for example, "mixed" sentiment) that is hard to capture with keyword rules. The project also serves as an experiment bench: the same task is run under five prompt strategies, and tokens, context, temperature and top-p are tested separately, so that the effect of each can be measured and documented.

## 2. Background



- **Transformers.** A transformer processes text as a sequence of tokens. Its self-attention mechanism lets every token weigh every other token in the input, so the model can use context from anywhere in the prompt. LLMs are transformers trained to predict the next token.
- **Tokens and context window.** Text is split into sub-word tokens (about 4 characters of English each, as measured in Section 4.1). Everything the model sees, including instructions, examples and the review, must fit in its context window, and cost and latency grow with token count.
- **Generation and sampling.** At each step the model produces a probability distribution over the next token. *Temperature* rescales this distribution (low values favour the most likely token, high values flatten it), and *top-p* restricts sampling to the smallest set of tokens whose probabilities add up to p.
- **Prompting.** The model's weights are fixed, so behaviour is steered through the prompt: a *system instruction* sets role and rules, *zero-shot* prompts give only the task, *few-shot* prompts add worked examples, *contextual* prompts add background information, and *structured* prompts specify an exact output format such as a JSON schema.

## 3. System design

**Flow:** Streamlit UI or evaluation script → prompt builder (`prompts.py`) → LLM API → parser and validator (`analyzer.py`) → structured result.

**Output schema** (all keys required):

| Key | Type / allowed values |
|---|---|
| `sentiment` | positive, negative, neutral, mixed |
| `rating_estimate` | integer 1 to 5 |
| `topics` | non-empty list of strings |
| `complaint_category` | none, product_defect, late_delivery, wrong_item, poor_service, pricing, other |
| `suggested_reply` | non-empty string (at most 3 sentences when instructed) |

Each model reply is parsed (tolerating code fences) and then validated against this schema; "schema-valid rate" is the share of replies that pass.

**Prompt strategies:**

| Strategy | Adds |
|---|---|
| zero_shot | One-line instruction listing the JSON keys, no examples, no system prompt |
| few_shot | Zero-shot instruction plus 4 worked examples as chat turns |
| contextual | Zero-shot instruction plus business context (online store, tone, reply policy, support email) |
| system_structured | System prompt with role, strict schema, label definitions and rules (for example, what "mixed" means), plus JSON mode |
| full | system_structured plus business context plus the 4 few-shot examples |

**Test set:** 24 hand-labelled reviews (sentiment and complaint category), including sarcasm, Hinglish and mixed-sentiment cases. The few-shot examples are not in the test set. All runs used temperature 0 unless stated.

## 4. Experiments and observations

### 4.1 Tokens

Input made of 1 to 24 concatenated reviews, sent with the `full` strategy:

| Reviews in input | Characters | tiktoken estimate | API prompt tokens | Latency (s) |
|---|---|---|---|---|
| 1 | 100 | 21 | 801 | 2.05 |
| 3 | 308 | 72 | 853 | 0.85 |
| 6 | 619 | 144 | 926 | 1.05 |
| 12 | 1051 | 250 | 1028 | 1.85 |
| 24 | 2124 | 485 | 1266 | 1.54 |

- The API's prompt-token count includes a **fixed overhead of about 780 tokens** (system prompt plus few-shot examples). Going from 1 to 24 reviews adds 465 tokens for 2,024 extra characters, which is about **4.4 characters per token**.
- Subtracting the fixed overhead from the API count gives almost exactly the tiktoken estimate (for example 1266 − 780 = 486 against 485), so tiktoken is a good approximation even though it is OpenAI's tokenizer, not Gemini's.
- Latency showed no clear relation to input length in this range (0.8 to 2.0 s), so at this scale the number of calls matters more than the length of one prompt.

### 4.2 Context

A single review containing a unique order number was hidden among 10, 40 or 100 reviews (up to about 2,400 tokens) at the start, middle or end, and the model was asked for its complaint category.

| Reviews in context | Prompt tokens | Start | Middle | End |
|---|---|---|---|---|
| 10 | 299 | correct | correct | correct |
| 40 | 999 | correct | correct | correct |
| 100 | 2405 | correct | correct | correct |

The model found the target in 9 of 9 cases, so no "lost in the middle" effect was observed. This test is easy (a unique identifier is simple to retrieve, and 2,400 tokens is small for a modern model), so it shows only that the model handles this scale without difficulty, not where its limit lies.

### 4.3 Temperature and top-p

10 reviews, 5 runs each, `full` strategy. *Label consistency* is the share of runs agreeing with the most common (sentiment, category) pair; *reply diversity* is the number of distinct reply texts divided by runs (0.2 means identical replies, 1.0 means all different).

| Temperature | Label consistency | Schema-valid | Reply diversity |
|---|---|---|---|
| 0.0 | 0.98 | 1.00 | 0.96 |
| 0.5 | 0.96 | 1.00 | 0.98 |
| 1.0 | 0.98 | 1.00 | 0.94 |

| Top-p (temperature 0.7) | Label consistency | Schema-valid | Reply diversity |
|---|---|---|---|
| 0.1 | 0.98 | 1.00 | 0.98 |
| 0.5 | 0.96 | 1.00 | 0.96 |
| 1.0 | 1.00 | 1.00 | 0.96 |

- Labels were nearly identical across settings, and no setting broke the JSON format. The differences (for example 0.94 against 0.98) are within noise for 50 runs per setting, so **no real trend was found**.
- Replies differed in wording in almost every run **even at temperature 0** (diversity 0.96). This model is not fully deterministic at temperature 0, so exact repeatability cannot be assumed.
- Practical reading: for classification the label is stable at any setting, so temperature 0 is still the sensible default for reproducibility. Reply drafting is the part that varies, and its variation is mostly wording.

### 4.4 Prompt strategy comparison

24 reviews, temperature 0:

| Strategy | JSON parsed | Schema valid | Sentiment acc. | Category acc. | Avg prompt tokens | Avg completion tokens | Avg latency (s) |
|---|---|---|---|---|---|---|---|
| zero_shot | 1.00 | 1.00 | 0.917 (22/24) | 1.00 | 105 | 128 | 1.52 |
| few_shot | 1.00 | 1.00 | 0.917 (22/24) | 1.00 | 812 | 110 | 1.43 |
| contextual | 1.00 | 1.00 | 0.833 (20/24) | 1.00 | 188 | 121 | 1.36 |
| system_structured | 1.00 | 1.00 | 0.958 (23/24) | 1.00 | 314 | 101 | 1.48 |
| full | 1.00 | 1.00 | 0.958 (23/24) | 1.00 | 800 | 85 | 1.39 |

![Prompt strategy comparison](results/strategy_comparison.png)

- **Structured output was not the differentiator.** Every strategy produced valid JSON for all 24 reviews, so even the one-line zero-shot instruction was enough for this model to follow the schema.
- **Category accuracy was 100% everywhere**, so the test set is easy on that dimension and cannot separate the strategies.
- **Sentiment accuracy differed by only 1 to 3 reviews.** `system_structured` and `full` scored best (23/24), `zero_shot` and `few_shot` 22/24, and `contextual` worst (20/24, reproduced at 20/24 in a second run). With 24 reviews these differences are suggestive, not conclusive.
- **Few-shot gave no accuracy gain** over zero-shot while using about 7.7 times as many prompt tokens (812 against 105).
- **`system_structured` gave the best accuracy for its cost:** the same 23/24 as `full` with 314 instead of 800 prompt tokens.
- **The system prompt shortened replies:** average completion tokens fell from 128 (`zero_shot`) to 101 and 85 (`system_structured`, `full`), because of the explicit "at most 3 sentences" rule.
- **Latency was about 1.3 to 1.5 s for every strategy**, so prompt length had no visible effect on speed at these sizes.

### 4.5 Error analysis

Across the five strategies there were 10 sentiment errors, spread over only 5 distinct reviews, and all of them were borderline calls between "mixed" and another label:

| ID | Review (shortened) | Label | Predicted | Strategies that missed |
|---|---|---|---|---|
| 3 | Ordered on the 3rd, promised by the 7th, got it on the 16th. Product is fine but this wait was ridiculous. | negative | mixed | all except contextual |
| 22 | Wrong colour sent, but the support team replaced it in two days without any fuss. Happy with the service. | mixed | positive | zero_shot, few_shot, contextual |
| 6 | Decent kettle but honestly overpriced... | mixed | negative | contextual |
| 21 | The speaker sounds amazing... Wish it were a bit cheaper though. | mixed | positive | contextual |
| 7 | It works. Does what it says. Nothing more to add. | neutral | positive | contextual |

- **Review 3** is mainly a labelling problem: "Product is fine" is a positive clause, so "mixed" is defensible. The few-shot examples also contain a near-identical case ("arrived late, but the product is really nice", labelled mixed), so the model followed the example. If review 3 were relabelled "mixed", `system_structured` and `full` would score 24/24, `zero_shot` and `few_shot` 23/24, and `contextual` 19/24. The original labels were kept for the main results because they were fixed before the experiments ran.
- **Review 22**: only the two strategies containing the rule "mixed means clearly positive AND clearly negative" labelled it correctly. Without that definition the model weighted the happy ending.
- **Reviews 6, 7 and 21** were wrong only under `contextual`. In each, the model committed to a positive or negative label instead of "mixed" or "neutral". A plausible cause is that the business-context text (polite, empathetic support tone) pushes the model toward a firm polarity while giving no definitions of the labels. This explanation was not tested directly.
- The deliberately hard reviews, sarcasm (9) and Hinglish (10), were classified correctly by all five strategies.

## 5. Findings

1. All five strategies returned valid JSON 100% of the time, so for this model a clear schema in the instruction is enough for format compliance.
2. Sentiment accuracy ranged from 0.833 to 0.958, a spread of only 3 reviews out of 24.
3. Few-shot prompting raised prompt size 7.7 times (105 to 812 tokens) without improving accuracy over zero-shot (both 22/24).
4. Explicit label definitions in a system prompt gave the best result (23/24) and fixed the "mixed" case in review 22.
5. Adding business context alone made accuracy worse (20/24, reproduced in a second run), because the model chose firm labels for ambiguous reviews.
6. A system prompt with a length rule reduced average output from 128 to 85 tokens.
7. Tokens average about 4.4 characters, a fixed prompt costs about 780 tokens per call, and sampling settings had no measurable effect on labels (0.96 to 1.00 consistency).

## 6. Limitations

- **Small, easy test set:** 24 hand-written reviews. Category accuracy was 100% everywhere, and differences of 1 to 3 reviews are within what noise could produce.
- **Label ambiguity:** several sentiment labels are debatable (Section 4.5), and the labels were written by the same person who wrote the prompts.
- **One model:** results are for gemini-3.5-flash-lite only and may differ for other models.
- **Non-determinism:** replies varied between runs even at temperature 0, and each strategy was run once on the full set (plus one rerun of `contextual`).
- **Easy context test:** the needle test used a unique identifier and under 2,400 tokens.
- **Replies were not rated:** only labels were scored. The quality of the drafted replies was not measured, and they need human review before being sent to customers.

## 7. Conclusion and future work

For this task I would recommend the **`system_structured` strategy**: it reached the best sentiment accuracy (shared with `full`) at less than 40% of the prompt tokens, produced shorter replies and always returned valid JSON. Few-shot examples and generic business context did not help here. Explicit label definitions did.

Future work: a larger labelled set with harder, more ambiguous reviews and a second annotator; repeated runs to put confidence intervals on the accuracy figures; other models and sizes; a longer-context test with harder retrieval; human rating of reply quality; and retrieval of real company policy documents for the replies.

## Appendix

- **Final prompts:** see `prompts.py` (copy the system prompt and the four few-shot examples here).
- **App screenshots:** [text](<mkdir screenshots>)
- **GitHub repository:** 