"""Prints the top 3 problems for each week of your data: python run_report.py"""
from datetime import date, timedelta

from reviews import load_reviews, weekly_report


def week_starts(rows):
    day = date.fromisoformat(min(r["date"] for r in rows))
    last = date.fromisoformat(max(r["date"] for r in rows))
    while day <= last:
        yield day.isoformat()
        day += timedelta(days=7)


def main():
    rows = load_reviews()
    for start in week_starts(rows):
        print(f"\nWeek starting {start}")
        for place, item in enumerate(weekly_report(rows, start), 1):
            print(f"  {place}. {item['theme']}: {item['count']} complaints")
            print(f"     Example: {item['example']}")


if __name__ == "__main__":
    main()
