# Research note

## 1. What I compared

I compared three approaches using the 600 labelled reviews.

Naive Bayes and Logistic Regression were evaluated using 5-fold cross-validation. Each fold used approximately 480 reviews for training and 120 for testing. Identical normalised texts were kept in the same fold to prevent duplicate reviews from appearing in both training and testing.

| Approach | Theme accuracy | Sentiment accuracy | Prediction time per 1,000 reviews | Notes |
| --- | --- | --- | --- | --- |
| Keywords and rules | 0.818 | 0.808 | 0.0195 seconds | Evaluated on labelled examples used during rule development, so results are optimistic |
| Naive Bayes (TF-IDF) | 0.812 | 0.882 | 0.1702 seconds | |
| Logistic Regression (TF-IDF) | 0.868 | 0.883 | 0.1501 seconds | Chosen |
| AI model | Not tested | Not tested | Not measured | |

**Note:** Keyword-rule accuracy was measured on all labelled examples used during rule development. Therefore, it is not directly comparable to the cross-validation results of the trained models.

The prediction times are the median of five runs on the same 1,000 reviews. Training both theme and sentiment models took approximately 0.13 seconds for Naive Bayes and 0.51 seconds for Logistic Regression. Actual runtime may vary depending on the computer.

Features used by both trained models include individual words, word pairs and character groups of 2–5 letters to help handle spelling variations and typos.

## 2. Labels

The generated dataset contained 1,440 reviews:
- 600 labelled reviews used for training and evaluation.
- 840 unlabelled reviews that were not used.

No original labels were changed.

## 3. What I chose and why

I chose Logistic Regression because it achieved the highest theme accuracy (0.868), while its sentiment accuracy (0.883) was almost equal to Naive Bayes (0.882).

It uses free libraries and classified 1,000 reviews in approximately 0.15 seconds on my computer, making it suitable for a workload of around 2,000 reviews per week.

One limitation is that it may struggle with unfamiliar wording, sarcasm and reviews containing multiple complaints.

## 4. Where it goes wrong

- **Two problems:** "Seriously. the delay was ridiculous. aluo it was cold. never ordering again" was labelled late_delivery but predicted as cold_food.
- **Borderline mood:** "Bit pricey. also no spoon. ok" was labelled neutral but predicted as negative.
- **Sarcasm:** "yaar. love paying rs 249 delivry fee for 1 km. thanks a lot" was labelled other but predicted as price. The original label may be questionable.

These examples show that the model can struggle when a review contains multiple issues, ambiguous sentiment or sarcasm.

## 5. One number that shows it works

Logistic Regression achieved 0.868 theme accuracy across the five cross-validation folds on labelled reviews excluded from the corresponding training folds.

This is a useful result on the provided dataset, although performance may be lower on genuinely new reviews with unfamiliar wording, slang or more complex sarcasm.
