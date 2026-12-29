"""Tricky cases: ties, week edges, unlabelled rows, stretched letters and Hinglish."""
from reviews import classify, weekly_report
from reviews.text import normalise


def row(day, theme="", sentiment="", text="x"):
    return {"date": f"2026-10-{day:02d}", "theme": theme, "sentiment": sentiment, "text": text}


def test_week_includes_day_seven_but_not_day_eight():
    reviews = [row(11, "price", "negative"), row(12, "cold_food", "negative")]
    assert [x["theme"] for x in weekly_report(reviews, "2026-10-05")] == ["price"]


def test_tie_is_alphabetical_and_only_three_are_returned():
    themes = ["wrong_item", "price", "cold_food", "app_issue"]
    reviews = [row(5, theme, "negative") for theme in themes]
    assert [x["theme"] for x in weekly_report(reviews, "2026-10-05")] == ["app_issue", "cold_food", "price"]


def test_unlabelled_review_is_classified():
    report = weekly_report([row(5, text="the biryani was ice cold")], "2026-10-05")
    assert report[0]["theme"] == "cold_food"


def test_empty_week():
    assert weekly_report([], "2026-10-05") == []


def test_stretched_letters_are_shortened():
    assert normalise("Sooo COOOLD") == "so cold"


def test_hinglish_cold_food():
    assert classify(["khana bilkul thanda tha"])[0]["theme"] == "cold_food"

def test_positive_reviews_are_not_counted():
    reviews = [row(5, "price", "positive")]
    assert weekly_report(reviews, "2026-10-05") == []