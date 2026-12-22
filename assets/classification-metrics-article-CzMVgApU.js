const e=`---
id: classification-metrics-article
title: "Accuracy, Precision, Recall and F1"
description: "How expensive are extra false alarms?"
searchDescription: "Count faulty items and false alarms in a batch of 100. Change the false alarm count to compare accuracy, precision, recall and F1 on the same predictions."
heroImage: /images/lessons/classification-metrics.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 2006
    title: ROC and precision–recall curves
    description: Jesse Davis and Mark Goadrich
  - year: 2015
    title: Precision with rare positives
    description: Takaya Saito and Marc Rehmsmeier
---

# Accuracy, Precision, Recall and F1

## Prerequisites

[The Confusion Matrix](/topic/confusion-matrix-article)

## Evolution

### 2006: ROC and precision–recall curves

The authors related points and dominance in the two spaces. A false-positive rate that looks small can still translate into many unwanted alerts when negatives are abundant.

[Jesse Davis and Mark Goadrich](https://pages.cs.wisc.edu/~shavlik/abstracts/davis.icml06.abstract.html)

### 2015: Precision with rare positives

Their comparison showed why precision–recall plots are informative for imbalanced binary datasets. Precision makes the burden of reviewing false alarms visible.

## Intuition

An inspection team has ten faulty items to find in a batch of a hundred. The detector finds eight. How much inspection time will those eight discoveries cost?

\`\`\`learninglab
{"kind":"experiment","scene":"classification-metrics","control":"False alarms","output":"F1 score","labels":["Accuracy","Precision","Recall","F1"],"rows":[[0,0.98,1,0.8,0.888888889,0.888888889],[1,0.97,0.888888889,0.8,0.842105263,0.842105263],[2,0.96,0.8,0.8,0.8,0.8],[4,0.94,0.666666667,0.8,0.727272727,0.727272727],[8,0.9,0.5,0.8,0.615384615,0.615384615],[12,0.86,0.4,0.8,0.533333333,0.533333333],[20,0.78,0.285714286,0.8,0.421052632,0.421052632],[30,0.68,0.210526316,0.8,0.333333333,0.333333333],[50,0.48,0.137931034,0.8,0.235294118,0.235294118],[90,0.08,0.0816326531,0.8,0.148148148,0.148148148]]}
\`\`\`

### How expensive are extra false alarms?

A detector catches 8 of 10 faulty parts among 100. Keep those catches fixed and add false alarms. Compare the four scores.

With four false alarms, inspectors open 12 cases to find eight defects. [Precision](/topic/precision-recall-article) is 8/12, about 67%. Recall stays at 8/10 because the detector still finds the same eight faulty items.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"False alarms","output":"F1 score","rows":[[0,0.888888889],[1,0.842105263],[2,0.8],[4,0.727272727],[8,0.615384615],[12,0.533333333],[20,0.421052632],[30,0.333333333],[50,0.235294118],[90,0.148148148]],"calculation":"F1 = 16 / (16 + {x} + 2) ≈ {y}."}
\`\`\`

### Count what enters each denominator

Set false alarms to 8. The team inspects sixteen items to find eight faults. Precision is 8/16. Recall is 8/10 because two of the ten faults slipped through.

F1 takes the harmonic mean of precision and recall. Substituting their count formulas cancels the common factors. You get twice the hits divided by twice the hits plus false alarms plus misses.

Here that is 16/26, about 0.615. The 82 correctly ignored items contribute to accuracy, which is 90%. They never enter F1. Clearing every item also reaches 90% accuracy on this batch.

P denotes precision and R denotes recall. If a model never raises an alert, precision has a zero denominator. State how you handle that case when comparing scores.

$$P=\\frac{TP}{TP+FP},\\quad R=\\frac{TP}{TP+FN},\\quad F_1=\\frac{2PR}{P+R}$$

## In Practice

### Precision and recall in practice

Choose the positive class explicitly. For several classes, macro averaging gives each class equal weight. Micro averaging pools counts before calculating a score.

### Where it can go wrong

F1 ignores true negatives. A high F1 can still involve too many reviews. Decide how to handle a denominator of zero.

## Implementation

### Reproduce the chart

The input is **false alarms**. Each line prints the input, the measurements (Accuracy, Precision, Recall, F1) and the result (f1 score).

\`\`\`python
def experiment(x):
    tp = 8
    fn = 2
    tn = 90 - x
    bars = [(tp + tn) / 100, tp / (tp + x), tp / 10, 2 * tp / (2 * tp + x + fn)]
    result = bars[3]
    return bars, result

for x in [0, 1, 2, 4, 8, 12, 20, 30, 50, 90]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Read the support column alongside each class score. Macro averaging gives every class the same weight. Weighted averaging lets common classes dominate. Check which one matches the decision the inspection team faces.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.tree import DecisionTreeClassifier
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
from sklearn.metrics import classification_report
print(classification_report(truth, tree.fit(X, y).predict(test)))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "classification-metrics-quiz",
  "title": "Precision and recall · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "classification-metrics-1",
      "type": "multiple-choice",
      "question": "Which score stays fixed as false alarms increase here?",
      "options": [
        "Precision",
        "Recall"
      ],
      "correctAnswer": 1,
      "explanation": "The detector still catches the same eight faults."
    },
    {
      "id": "classification-metrics-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “False alarms” to 12. Which value do you get for “F1 score” (rounded)?",
      "options": [
        "0.53333",
        "0.88889"
      ],
      "correctAnswer": 0,
      "explanation": "At 12 the calculation gives 0.53333. The bars read accuracy = 0.86, precision = 0.4, recall = 0.8, f1 = 0.53333."
    },
    {
      "id": "classification-metrics-case",
      "type": "multiple-choice",
      "question": "How accurate is a detector that clears every item when ten out of one hundred are faulty?",
      "options": [
        "90%",
        "10%"
      ],
      "correctAnswer": 0,
      "explanation": "It classifies all ninety good items correctly and misses every fault."
    }
  ]
}
\`\`\`

## Summary

Precision answers how many alerts were correct. Recall answers how many actual cases triggered an alert.

## Glossary

- **Recall** — The fraction of actual positives found by the model.

## References

[scikit-learn.org · Accuracy, Precision, Recall and F1](https://scikit-learn.org/stable/modules/model_evaluation.html)

## Related Concepts

Start with the four counts in a [confusion matrix](/topic/confusion-matrix-article). Then trace a [precision–recall curve](/topic/precision-recall-article) to see how the tradeoff changes across thresholds.
`;export{e as default};
