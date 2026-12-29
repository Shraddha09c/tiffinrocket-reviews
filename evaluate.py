"""Compares the methods on labelled reviews they did not learn from: python evaluate.py"""

import time
from statistics import median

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
        model = make_model().fit(
            [texts[i] for i in train_ids],
            [labels[i] for i in train_ids]
        )

        for i, predicted in zip(
            test_ids,
            model.predict([texts[i] for i in test_ids])
        ):
            predictions[i] = predicted

    return predictions


def accuracy(predictions, labels):
    return sum(p == y for p, y in zip(predictions, labels)) / len(labels)


def measure_runtime(function):
    """Measure prediction time five times and return the median."""
    function()  # Warm-up run

    times = []

    for _ in range(5):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)

    return median(times)


def main():
    rows = [r for r in load_reviews() if r["theme"] and r["sentiment"]]
    texts = [r["text"] for r in rows]

    results = {
        "Keyword rules": {},
        "Naive Bayes": {},
        "Logistic regression": {}
    }

    # Compare classification accuracy using 5-fold cross-validation.
    for label, rule in (
        ("theme", rules.theme_of),
        ("sentiment", rules.sentiment_of)
    ):
        truth = [r[label] for r in rows]

        results["Keyword rules"][label] = accuracy(
            [rule(t) for t in texts], truth
        )

        results["Naive Bayes"][label] = accuracy(
            cross_validate(naive_bayes, texts, truth), truth
        )

        predicted = cross_validate(build_model, texts, truth)

        results["Logistic regression"][label] = accuracy(
            predicted, truth
        )

        wrong = [
            (t, y, p)
            for t, y, p in zip(texts, truth, predicted)
            if y != p
        ]

        print(f"\nSome {label} mistakes (text | label | predicted):")

        for text, expected, got in wrong[:12]:
            print(f"  {text} | {expected} | {got}")

    print(f"\nLabelled reviews: {len(rows)}")

    for name, scores in results.items():
        print(
            f"{name:20} theme {scores['theme']:.3f}"
            f"   sentiment {scores['sentiment']:.3f}"
        )

    # Prepare 1,000 reviews for a fair runtime comparison.
    test_texts = (texts * ((1000 + len(texts) - 1) // len(texts)))[:1000]

    theme_labels = [r["theme"] for r in rows]
    sentiment_labels = [r["sentiment"] for r in rows]

    # Measure training time for both models of each ML approach.
    start = time.perf_counter()

    nb_theme = naive_bayes().fit(texts, theme_labels)
    nb_sentiment = naive_bayes().fit(texts, sentiment_labels)

    nb_train_time = time.perf_counter() - start

    start = time.perf_counter()

    lr_theme = build_model().fit(texts, theme_labels)
    lr_sentiment = build_model().fit(texts, sentiment_labels)

    lr_train_time = time.perf_counter() - start

    # Measure prediction time on the same 1,000 reviews.
    rule_time = measure_runtime(
        lambda: [
            (rules.theme_of(t), rules.sentiment_of(t))
            for t in test_texts
        ]
    )

    nb_time = measure_runtime(
        lambda: (
            nb_theme.predict(test_texts),
            nb_sentiment.predict(test_texts)
        )
    )

    lr_time = measure_runtime(
        lambda: (
            lr_theme.predict(test_texts),
            lr_sentiment.predict(test_texts)
        )
    )

    print("\nRuntime comparison")
    print("Prediction time is the median of 5 runs on the same 1,000 reviews.")
    print(f"Keyword rules        prediction: {rule_time:.4f}s")
    print(f"Naive Bayes          prediction: {nb_time:.4f}s")
    print(f"Logistic regression  prediction: {lr_time:.4f}s")

    print("\nTraining time (both theme and sentiment models):")
    print(f"Naive Bayes          training: {nb_train_time:.2f}s")
    print(f"Logistic regression  training: {lr_train_time:.2f}s")


if __name__ == "__main__":
    main()