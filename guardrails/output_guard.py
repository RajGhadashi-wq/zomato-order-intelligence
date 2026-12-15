"""Output guardrail: mask personal data and remove links whose domain is not on the allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = ("foodapp.example",)                      # the platform's own domain (subdomains are allowed too)

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
CARD = re.compile(r"(?<!\d)(?:\d{16}|(?:\d{4}[ -]){3}\d{4})(?!\d)")                          # sixteen-digit card-like number
PHONE = re.compile(r"(?:\+91[ -]?)?(?<!\d)(?:\d{10}|\d{5}[ -]\d{5})(?!\d)")                  # ten-digit mobile number
URL = re.compile(r"(?:https?://|www\.)[^\s<>()\[\]\"']+", re.IGNORECASE)


def domain_allowed(url):
    full = url if re.match(r"https?://", url, re.IGNORECASE) else "http://" + url
    host = (urlparse(full).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def mask_output(text):
    """Returns {"text": the cleaned response, "changed": bool, "counts": what was masked or removed}."""
    counts = dict(email=0, card=0, phone=0, link=0)
    for key, pattern, token in [("email", EMAIL, "[email masked]"), ("card", CARD, "[card masked]"),
                                ("phone", PHONE, "[phone masked]")]:       # cards before phones, so a card is never read as a phone
        text, n = pattern.subn(token, text)
        counts[key] += n

    def drop_link(m):
        raw = m.group(0)
        core = raw.rstrip(".,;:!?")
        if domain_allowed(core):
            return raw
        counts["link"] += 1
        return "[link removed]" + raw[len(core):]

    text = URL.sub(drop_link, text)
    return dict(text=text, changed=any(counts.values()), counts=counts)