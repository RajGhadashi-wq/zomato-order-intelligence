"""Ticket triage: prompt a local model, parse its JSON answer and validate the label."""
import json
import re

from app.llm import generate, llm_mode

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
PLACEHOLDER = "<<TICKET>>"

# deterministic stub (used only when the language model cannot run): the first rule that matches wins
STUB_RULES = [
    ("payment_failure", ["deducted", "debited", "charged", "payment"]),
    ("refund", ["refund", "money back", "reimburse"]),
    ("wrong_item", ["wrong", "different dish", "missing", "someone else"]),
    ("food_quality", ["cold", "stale", "hair", "soggy", "undercooked", "tasted", "smelled", "oily", "quality"]),
    ("account", ["log in", "account", "phone number", "otp", "address"]),
    ("delivery_delay", ["late", "rider", "hour", "waiting", "delivery time", "wait"]),
]


def stub_classify(text):
    t = text.lower()
    for label, words in STUB_RULES:
        if any(w in t for w in words):
            return json.dumps({"category": label})
    return ""                                                   # nothing matched: counted as an invalid output


def parse_label(raw):
    """Parse the JSON object in the model output and validate the label. Anything else is an error."""
    m = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            label = obj.get("category") if isinstance(obj, dict) else None
            if label in LABELS:
                return {"label": label, "valid": True, "raw": raw}
        except json.JSONDecodeError:
            pass
    return {"label": None, "valid": False, "raw": raw}


def classify_ticket(text, prompt):
    """Run the model with greedy decoding on the prompt template filled with the ticket text.
    Returns {"label": a valid label or None, "valid": bool, "raw": the raw model output}."""
    filled = prompt.replace(PLACEHOLDER, text)
    raw = generate(filled, max_new_tokens=24) if llm_mode() == "model" else stub_classify(text)
    return parse_label(raw)