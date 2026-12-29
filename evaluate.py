"""Compares the methods on labelled reviews they did not learn from: python evaluate.py"""
import time

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB

from reviews import load_reviews, rules
from reviews.model import build_model
from reviews.text import normalise


def naive_bayes():
    model = build_model()
    model.steps[-1] = ("multinomialnb", MultinomialNB(alpha=0.3))
    return model


def cross_validate(make_model, texts, labels):
    """5 folds; identical texts always stay in the same fold."""
    groups = [normalise(t) for t in texts]
    predictions = [None] * len(texts)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for train_ids, test_ids in splitter.split(texts, labels, groups):
        model = make_model().fit([texts[i] for i in train_ids], [labels[i] for i in train_ids])
        for i, predicted in zip(test_ids, model.predict([texts[i] for i in test_ids])):
            predictions[i] = predicted
    return predictions


def accuracy(predictions, labels):
    return sum(p == y for p, y in zip(predictions, labels)) / len(labels)


def main():
    rows = [r for r in load_reviews() if r["theme"] and r["sentiment"]]
    texts = [r["text"] for r in rows]
    results = {"Keyword rules": {}, "Naive Bayes": {}, "Logistic regression": {}}
    for label, rule in (("theme", rules.theme_of), ("sentiment", rules.sentiment_of)):
        truth = [r[label] for r in rows]
        results["Keyword rules"][label] = accuracy([rule(t) for t in texts], truth)
        results["Naive Bayes"][label] = accuracy(cross_validate(naive_bayes, texts, truth), truth)
        predicted = cross_validate(build_model, texts, truth)
        results["Logistic regression"][label] = accuracy(predicted, truth)
        wrong = [(t, y, p) for t, y, p in zip(texts, truth, predicted) if y != p]
        print(f"\nSome {label} mistakes (text | label | predicted):")
        for text, expected, got in wrong[:12]:
            print(f"  {text} | {expected} | {got}")

    print(f"\nLabelled reviews: {len(rows)}")
    for name, scores in results.items():
        print(f"{name:20} theme {scores['theme']:.3f}   sentiment {scores['sentiment']:.3f}")

    start = time.perf_counter()
    model = build_model().fit(texts, [r["theme"] for r in rows])
    trained = time.perf_counter() - start
    start = time.perf_counter()
    model.predict((texts * 2)[:1000])
    print(f"Train: {trained:.2f}s, classify 1,000 reviews: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
