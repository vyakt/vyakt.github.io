const e=`---
id: cross-validation-article
title: "Cross-Validation"
description: "How much can a single difficult fold change the score?"
searchDescription: "Change one fold’s accuracy and recompute the average. Learn how K-fold cross-validation evaluates a model and why the spread of scores matters."
heroImage: /images/lessons/cross-validation.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1974
    title: Cross-validatory choice
    description: Mervyn Stone
  - year: 1995
    title: Resampling for model selection
    description: Ron Kohavi
---

# Cross-Validation

## Prerequisites

[Training and Test Data: The Exam You Never Show the Student](/topic/training-test-data-article)

## Evolution

### 1974: Cross-validatory choice

Stone studied how predictions on omitted observations could guide the choice and assessment of statistical procedures.

### 1995: Resampling for model selection

Kohavi compared cross-validation and bootstrap estimates on classification problems. Fold construction and sample size affected the reliability of estimated accuracy.

## Intuition

Two models score 88% and 90% on one small test set. Would the ranking survive a different choice of test rows? Cross-validation moves the held-out boundary and repeats the fit.

\`\`\`learninglab
{"kind":"experiment","scene":"cross-validation","control":"Fifth accuracy (%)","output":"Mean accuracy (%)","labels":["Fold 1","Fold 2","Fold 3","Fold 4","Fold 5"],"rows":[[40,80,90,85,95,40,78],[50,80,90,85,95,50,80],[60,80,90,85,95,60,82],[70,80,90,85,95,70,84],[80,80,90,85,95,80,86],[90,80,90,85,95,90,88],[100,80,90,85,95,100,90]]}
\`\`\`

### How much can a single difficult fold change the score?

Five equally sized folds take turns as the validation set. Four accuracies are fixed. Lower the fifth to simulate a harder slice of the data.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Fifth accuracy (%)","output":"Mean accuracy (%)","rows":[[40,78],[50,80],[60,82],[70,84],[80,86],[90,88],[100,90]],"calculation":"Equal-fold mean = (350 + {x}) / 5 = {y}%."}
\`\`\`

### Follow one row across five fits

Divide 100 rows into groups of 20. The first group is held out once and used for training four times. A row in that group receives exactly one prediction from a model trained without it.

At a fifth score of 50%, the five models get 16, 18, 17, 19 and 10 answers right. Their combined count is 80 out of 100. Equal fold sizes let us take the simple mean.

The last group contributes half the mistakes. Check whether it contains a different time period or a difficult customer segment. Overlapping training sets also mean the five scores are dependent.

The score s for fold k comes from a model fitted on the other folds. With unequal fold sizes and a per-row metric, weight each score by its number of validation rows.

$$\\bar s=\\frac1K\\sum_{k=1}^K s_k$$

## In Practice

### Cross-validation in practice

Use stratified folds for class proportions, group folds for repeated customers and forward splits for future predictions. Fit preprocessing again inside each fold.

### Where it can go wrong

Selecting the best settings and reporting the same cross-validation score is optimistic. Use an outer evaluation loop or an untouched [test set](/topic/training-test-data-article).

## Implementation

### Reproduce the chart

The input is **fifth accuracy (%)**. Each line prints the input, the measurements (Fold 1, Fold 2, Fold 3, Fold 4, Fold 5) and the result (mean accuracy (%)).

\`\`\`python
def experiment(x):
    bars = [80, 90, 85, 95, x]
    result = sum(bars) / len(bars)
    return bars, result

for x in [40, 50, 60, 70, 80, 90, 100]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Read each fold score before averaging. Use the same folds when comparing candidates. If you use those scores to select settings, evaluate the selected procedure on untouched data or in an outer validation loop.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.tree import DecisionTreeClassifier
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
from sklearn.model_selection import cross_val_score
scores = cross_val_score(tree, X, y, cv=4)
print(scores, scores.mean())
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "cross-validation-quiz",
  "title": "Cross-validation · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "cross-validation-1",
      "type": "multiple-choice",
      "question": "How often does one row serve as validation in one ordinary five-fold run?",
      "options": [
        "Once",
        "Four times"
      ],
      "correctAnswer": 0,
      "explanation": "Each row trains four models and validates one."
    },
    {
      "id": "cross-validation-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Fifth accuracy (%)” to 70. Which value do you get for “Mean accuracy (%)” (rounded)?",
      "options": [
        "78",
        "84"
      ],
      "correctAnswer": 1,
      "explanation": "At 70 the calculation gives 84. The bars read fold 1 = 80, fold 2 = 90, fold 3 = 85, fold 4 = 95, fold 5 = 70."
    },
    {
      "id": "cross-validation-case",
      "type": "multiple-choice",
      "question": "Should two folds with very different sizes contribute equally when measuring accuracy per row?",
      "options": [
        "No, weight them by the number of held-out rows",
        "Yes, always average the percentages"
      ],
      "correctAnswer": 0,
      "explanation": "Each held-out prediction should contribute once to the per-row accuracy."
    }
  ]
}
\`\`\`

## Summary

Each fold tests a fresh fit on a different slice of the data. Look at the weakest fold before relying on the average.

## Glossary

- **Fold** — A subset of rows held together during a validation rotation.

## References

[scikit-learn.org · Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html)

## Related Concepts

Use the folds to compare settings in [hyperparameter search](/topic/hyperparameter-search-article). Fit each preprocessing step inside its fold to prevent [data leakage](/topic/data-leakage-article).
`;export{e as default};
