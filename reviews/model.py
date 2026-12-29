"""Method B: TF-IDF features with logistic regression (the chosen method)."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from .text import normalise


def build_model():
    """Words and word pairs, plus letter groups so that typos still match."""
    features = make_union(
        TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2), token_pattern=r"[^\s.,!?]+"),
        TfidfVectorizer(preprocessor=normalise, analyzer="char_wb", ngram_range=(2, 5)),
    )
    return make_pipeline(features, LogisticRegression(C=5, max_iter=3000))


def train(rows: list[dict], label: str):
    """Train one model for `label` ("theme" or "sentiment") on the labelled rows."""
    labelled = [row for row in rows if row[label]]
    return build_model().fit([row["text"] for row in labelled], [row[label] for row in labelled])
