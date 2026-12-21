const e=`---
id: roc-auc-article
title: "ROC Curves and AUC"
description: "Can a ranking improve without a change in accuracy?"
searchDescription: "Change the score of a positive case and check how its rank affects ROC AUC. Connect pairwise comparisons to the shape of the ROC curve."
heroImage: /images/lessons/roc-auc.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1982
    title: What an ROC area means
    description: James Hanley and Barbara McNeil
  - year: 2006
    title: ROC and precision–recall curves
    description: Jesse Davis and Mark Goadrich
---

# ROC Curves and AUC

## Prerequisites

[The Confusion Matrix](/topic/confusion-matrix-article)

## Evolution

### 1982: What an ROC area means

The authors explained area under the ROC curve in terms of ranking a randomly chosen positive and negative example. The interpretation is useful even when no threshold has been selected.

### 2006: ROC and precision–recall curves

The authors related points and dominance in the two spaces. A false-positive rate that looks small can still translate into many unwanted alerts when negatives are abundant.

[Jesse Davis and Mark Goadrich](https://pages.cs.wisc.edu/~shavlik/abstracts/davis.icml06.abstract.html)

## Intuition

A review team sorts cases by score. Put one genuine case and one ordinary case side by side. How often does the genuine case appear first? That ranking question leads directly to AUC.

\`\`\`learninglab
{"kind":"experiment","scene":"roc-auc","control":"Second positive score","output":"ROC AUC","labels":["First positive","Second positive"],"rows":[[0.1,1,0,0.5],[0.2,1,0,0.5],[0.3,1,0.25,0.625],[0.4,1,0.5,0.75],[0.5,1,0.5,0.75],[0.6,1,0.5,0.75],[0.7,1,0.75,0.875],[0.8,1,1,1],[0.9,1,1,1]]}
\`\`\`

### Can a ranking improve without a change in accuracy?

Two positives score 0.9 and a value you choose. Two negatives score 0.3 and 0.7. Each bar is one positive’s share of wins against the negatives, counting ties as half.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Second positive score","output":"ROC AUC","rows":[[0.1,0.5],[0.2,0.5],[0.3,0.625],[0.4,0.75],[0.5,0.75],[0.6,0.75],[0.7,0.875],[0.8,1],[0.9,1]],"calculation":"With positive scores 0.9 and {x}, divide wins plus half the ties by four. AUC = {y}."}
\`\`\`

### Rank four pairs

Set the second positive score to 0.5. The positive at 0.9 beats both negatives, 0.3 and 0.7. The positive at 0.5 beats only the first. That makes three wins from four comparisons.

To trace the ROC curve, start above the highest score and lower the threshold. Each positive moves the curve up by one half. Each negative moves it right by one half.

In this order the first horizontal step sits at height 0.5 and the second at height 1. Their combined area is 0.25 + 0.5 = 0.75. Tied pairs receive half a win.

S+ is a score drawn from the positive group and S− comes from the negative group. The two probabilities count strict wins and ties separately.

$$\\mathrm{AUC}=P(S_+>S_-)+\\tfrac12 P(S_+=S_-)$$

## In Practice

### ROC and AUC in practice

Compare rankings on the same test population. Inspect the region of false positive rates you can actually afford before choosing a threshold.

### Where it can go wrong

AUC does not tell you whether a score of 0.8 means an 80% event rate. Check calibration separately.

## Implementation

### Reproduce the chart

The input is **second positive score**. Each line prints the input, the measurements (First positive, Second positive) and the result (roc auc).

\`\`\`python
def experiment(x):
    bars = [sum(((p > n) + 0.5 * (p == n) for n in [0.3, 0.7])) / 2 for p in [0.9, x]]
    result = sum(bars) / 2
    return bars, result

for x in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Use the continuous scores in the example. Squaring nonnegative probabilities preserves their ordering and AUC. Compare the actual probabilities afterward to see how much calibration can change.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
model = LogisticRegression().fit(X, y == 1)
score = model.predict_proba(test)[:, 1]
print(roc_auc_score(truth == 1, score))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "roc-auc-quiz",
  "title": "ROC and AUC · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "roc-auc-1",
      "type": "multiple-choice",
      "question": "With the second positive at 0.6, what is AUC?",
      "options": [
        "0.75",
        "0.50"
      ],
      "correctAnswer": 0,
      "explanation": "Three of four positive-negative pairs are ordered correctly."
    },
    {
      "id": "roc-auc-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Second positive score” to 0.5. Which value do you get for “ROC AUC” (rounded)?",
      "options": [
        "0.5",
        "0.75"
      ],
      "correctAnswer": 1,
      "explanation": "At 0.5 the calculation gives 0.75. The bars read first positive = 1, second positive = 0.5."
    },
    {
      "id": "roc-auc-case",
      "type": "multiple-choice",
      "question": "What happens to AUC when every probability in the example is squared?",
      "options": [
        "It stays the same",
        "It always falls"
      ],
      "correctAnswer": 0,
      "explanation": "Squaring preserves order and ties on the interval from zero to one."
    }
  ]
}
\`\`\`

## Summary

AUC counts how often a randomly chosen positive ranks above a randomly chosen negative. A tie earns half credit.

## Glossary

- **False positive rate** — False alarms divided by the total number of negatives.

## References

[scikit-learn.org · ROC Curves and AUC](https://scikit-learn.org/stable/modules/model_evaluation.html)

## Related Concepts

When positives are rare, also inspect [precision and recall](/topic/precision-recall-article). To see whether the scores represent trustworthy probabilities, check [calibration](/topic/calibration-article).
`;export{e as default};
