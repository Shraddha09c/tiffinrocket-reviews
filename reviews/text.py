"""Small text clean-up shared by the rules and the model."""
import re


def normalise(text: str) -> str:
    """Lowercase and shorten stretched letters ("sooo" -> "so")."""
    return re.sub(r"([a-z])\1{2,}", r"\1", text.lower())
