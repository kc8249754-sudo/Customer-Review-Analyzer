"""Prompt strategies for the Customer Review Analyzer.

Five strategies, each adding one idea on top of the previous baseline so the
effect of every technique can be measured separately:

  zero_shot         instruction only, no examples, no system prompt
  few_shot          zero_shot + 4 worked examples (as chat turns)
  contextual        zero_shot + business context (audience, tone, reply policy)
  system_structured system prompt (role + rules + strict schema) + JSON mode
  full              system_structured + context + few-shot examples
"""
import json

SENTIMENTS = ["positive", "negative", "neutral", "mixed"]
CATEGORIES = [
    "none",
    "product_defect",
    "late_delivery",
    "wrong_item",
    "poor_service",
    "pricing",
    "other",
]
TOPICS = [
    "product_quality",
    "delivery",
    "price",
    "customer_service",
    "usability",
    "packaging",
    "other",
]

STRATEGIES = ["zero_shot", "few_shot", "contextual", "system_structured", "full"]

STRATEGY_DESCRIPTIONS = {
    "zero_shot": "One-line instruction, no examples, no system prompt.",
    "few_shot": "Zero-shot instruction plus 4 worked examples.",
    "contextual": "Zero-shot instruction plus business context (tone, reply policy).",
    "system_structured": "System prompt with role, rules, strict JSON schema and JSON mode.",
    "full": "System prompt + business context + few-shot examples + JSON mode.",
}

# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------

ZERO_SHOT_INSTRUCTION = (
    "Analyze the customer review below. Return a JSON object with these keys: "
    "sentiment (positive, negative, neutral or mixed), "
    "rating_estimate (integer 1-5), "
    "topics (list of short topic strings), "
    "complaint_category (one of: none, product_defect, late_delivery, wrong_item, "
    "poor_service, pricing, other), "
    "suggested_reply (a reply to the customer)."
)

BUSINESS_CONTEXT = (
    "Business context: ShopSphere is an Indian online store for electronics and "
    "home goods. Customers write in English, sometimes mixed with Hindi (Hinglish). "
    "Replies are sent by the support team. They must be polite, empathetic and at most "
    "3 sentences. Only offer a refund or replacement when the review reports a defect "
    "or a wrong item. Always invite the customer to write to support@shopsphere.example."
)

SYSTEM_PROMPT = f"""You are a customer-feedback analyst for an online electronics and home-goods store.
You read ONE customer review at a time and return ONE JSON object and nothing else
(no markdown, no commentary).

Schema (all keys required):
{{
  "sentiment": one of {SENTIMENTS},
  "rating_estimate": integer from 1 to 5,
  "topics": list of one or more of {TOPICS},
  "complaint_category": one of {CATEGORIES},
  "suggested_reply": string, at most 3 sentences
}}

Rules:
- "mixed" means the review contains clearly positive AND clearly negative points.
- "neutral" means no strong opinion either way.
- Sarcasm: judge the real meaning, not the surface words.
- complaint_category is "none" when the review does not complain about anything.
  If there are several complaints, pick the main one.
- Reviews may mix English and Hindi; reply in English.
- Never invent facts about the order that are not in the review."""

# Examples are deliberately NOT in test_reviews.csv.
FEW_SHOT_EXAMPLES = [
    (
        "This blender crushes ice in seconds and is easy to clean. Very happy with it!",
        {
            "sentiment": "positive",
            "rating_estimate": 5,
            "topics": ["product_quality", "usability"],
            "complaint_category": "none",
            "suggested_reply": "Thank you for the lovely feedback! We're delighted the blender is working so well for you. If you ever need anything, write to support@shopsphere.example.",
        },
    ),
    (
        "The shoes tore apart after two washes. Complete waste of money.",
        {
            "sentiment": "negative",
            "rating_estimate": 1,
            "topics": ["product_quality", "price"],
            "complaint_category": "product_defect",
            "suggested_reply": "We're very sorry the shoes didn't hold up. Please write to support@shopsphere.example with your order number and we will arrange a replacement or refund.",
        },
    ),
    (
        "Arrived 10 days late, but the product itself is really nice.",
        {
            "sentiment": "mixed",
            "rating_estimate": 3,
            "topics": ["delivery", "product_quality"],
            "complaint_category": "late_delivery",
            "suggested_reply": "Thanks for your feedback and our apologies for the delay. We're glad you like the product, and we're working with our couriers to improve delivery times.",
        },
    ),
    (
        "It's a standard power bank. Does the job.",
        {
            "sentiment": "neutral",
            "rating_estimate": 3,
            "topics": ["product_quality"],
            "complaint_category": "none",
            "suggested_reply": "Thank you for sharing your experience. If there's anything we can do to make it better, write to us at support@shopsphere.example.",
        },
    ),
]


def _user_message(review: str, with_context: bool = False) -> str:
    parts = []
    if with_context:
        parts.append(BUSINESS_CONTEXT)
    parts.append(ZERO_SHOT_INSTRUCTION)
    parts.append(f"Review: {review}")
    return "\n\n".join(parts)


def _few_shot_turns(with_context: bool) -> list:
    turns = []
    for review, answer in FEW_SHOT_EXAMPLES:
        turns.append({"role": "user", "content": _user_message(review, with_context)})
        turns.append({"role": "assistant", "content": json.dumps(answer)})
    return turns


def build_messages(strategy: str, review: str):
    """Return (messages, json_mode) for the chosen strategy."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from {STRATEGIES}")

    if strategy == "zero_shot":
        return [{"role": "user", "content": _user_message(review)}], False

    if strategy == "few_shot":
        msgs = _few_shot_turns(with_context=False)
        msgs.append({"role": "user", "content": _user_message(review)})
        return msgs, False

    if strategy == "contextual":
        return [{"role": "user", "content": _user_message(review, True)}], False

    if strategy == "system_structured":
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Review: {review}\n\nReturn the JSON object."},
        ], True

    # full
    system = SYSTEM_PROMPT + "\n\n" + BUSINESS_CONTEXT
    msgs = [{"role": "system", "content": system}]
    for r, answer in FEW_SHOT_EXAMPLES:
        msgs.append({"role": "user", "content": f"Review: {r}\n\nReturn the JSON object."})
        msgs.append({"role": "assistant", "content": json.dumps(answer)})
    msgs.append({"role": "user", "content": f"Review: {review}\n\nReturn the JSON object."})
    return msgs, True
