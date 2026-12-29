"""Method A: keyword rules. Kept as the baseline for RESEARCH.md."""
import re

from .text import normalise

THEME_WORDS = {
    "late_delivery": r"\blate\b|delay|slower|time laga|took \d+|\d+ min|delivery time",
    "cold_food": r"cold|thanda|freezing|lukewarm|chilled|warm-ish|not even warm",
    "wrong_item": r"missing|wrong order|someone else|instead of|i got|mixup|different drink|galat|no cheese|got only",
    "rude_staff": r"rude|shout|yell|argued|hung up|impatient|attitude|friendly|threw the bag",
    "price": r"price|pricey|costly|expensive|mehenga|charge|cheap|rs \d+|fee",
    "app_issue": r"\bapp\b|coupon|promo|payment|checkout|crash|login|address",
}
NEGATIVE = r"worst|pathetic|disappoint|bekaa?r|bakwas|uninstall|never order|1 star|kharab|😡|🤬|👎|😞|🤡|🙄|🙃"
NEUTRAL = r"\bok\b|chalega|fine|average|theek|next time|a bit|slightly|bit "
POSITIVE = r"amazing|superb|happy|mast|badhiya|love|recommended|keep it up|thank|perfect|best|good|great|❤|😍|🔥|👍"


def theme_of(text: str) -> str:
    """The theme whose keyword appears first in the review."""
    clean = normalise(text)
    found = {}
    for theme, pattern in THEME_WORDS.items():
        match = re.search(pattern, clean)
        if match:
            found[theme] = match.start()
    return min(found, key=found.get) if found else "other"


def sentiment_of(text: str) -> str:
    clean = normalise(text)
    if re.search(NEGATIVE, clean):
        return "negative"
    if re.search(NEUTRAL, clean):
        return "neutral"
    if re.search(POSITIVE, clean):
        return "positive"
    return "negative" if theme_of(text) != "other" else "neutral"
