const e=`---
id: precision-recall-article
title: "Precision–Recall Curves"
description: "How many candidates should a reviewer open?"
searchDescription: "A team can review only three reports. Move the cutoff down a ranked list and calculate precision and recall at each step to trace the curve."
heroImage: /images/lessons/precision-recall.svg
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

# Precision–Recall Curves

## Prerequisites

[Accuracy, Precision, Recall and F1](/topic/classification-metrics-article)

## Evolution

### 2006: ROC and precision–recall curves

The authors related points and dominance in the two spaces. A false-positive rate that looks small can still translate into many unwanted alerts when negatives are abundant.

[Jesse Davis and Mark Goadrich](https://pages.cs.wisc.edu/~shavlik/abstracts/davis.icml06.abstract.html)

### 2015: Precision with rare positives

Their comparison showed why precision–recall plots are informative for imbalanced binary datasets. Precision makes the burden of reviewing false alarms visible.

## Intuition

You have enough people to examine three reports today. The model ranks six reports. How many real incidents will the team find, and how much of the queue will turn out to be noise?

\`\`\`learninglab
{"kind":"experiment","scene":"precision-recall","control":"Queue length","output":"Precision","labels":["Precision","Recall"],"rows":[[1,1,0.333333333,1],[2,0.5,0.333333333,0.5],[3,0.666666667,0.666666667,0.666666667],[4,0.5,0.666666667,0.5],[5,0.4,0.666666667,0.4],[6,0.5,1,0.5]]}
\`\`\`

### How many candidates should a reviewer open?

Six records are sorted by descending score. Positions 1, 3 and 6 are relevant. Expand the review queue one record at a time.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Queue length","output":"Precision","rows":[[1,1],[2,0.5],[3,0.666666667],[4,0.5],[5,0.4],[6,0.5]],"calculation":"Among the first {x} reports, divide hits by queue length. Precision ≈ {y}."}
\`\`\`

### Grow the review queue one row at a time

The first report is real. Precision starts at one and recall at one third. The next report is a false alarm. Precision falls to one half while recall stays put.

At three reports there are two hits. Both [precision and recall](/topic/classification-metrics-article) equal two thirds. Reviewing reports four and five adds work without adding a hit. The sixth report finally gives full recall.

Average precision adds precision at each increase in recall, weighted by that increase. With three untied positives the result is (1 + 2/3 + 3/6)/3, about 0.722.

Walk down the ranked list from highest score to lowest. At each cutoff k, multiply the increase in recall R by the precision P at that cutoff. Equal scores should enter together.

$$AP=\\sum_k (R_k-R_{k-1})P_k$$

## In Practice

### PR curves in practice

Plot precision against recall while lowering the threshold. For rare positives, compare with the prevalence baseline and report precision at the required recall.

### Where it can go wrong

Precision changes when prevalence changes. Compare models on the same population. Trapezoidal area and stepwise average precision can differ.

## Implementation

### Reproduce the chart

The input is **queue length**. Each line prints the input, the measurements (Precision, Recall) and the result (precision).

\`\`\`python
def experiment(x):
    hits = sum([1, 0, 1, 0, 0, 1][:x])
    bars = [hits / x, hits / 3]
    result = bars[0]
    return bars, result

for x in [1, 2, 3, 4, 5, 6]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The function returns precision and recall arrays with one extra endpoint beyond the thresholds. Pair the first entries with their cutoffs. Compute the number of scores at or above each cutoff to find a feasible daily workload.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
model = LogisticRegression().fit(X, y == 1)
score = model.predict_proba(test)[:, 1]
print(precision_recall_curve(truth == 1, score))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "precision-recall-quiz",
  "title": "PR curves · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "precision-recall-1",
      "type": "multiple-choice",
      "question": "What happens when record two enters the queue?",
      "options": [
        "Both rise",
        "Precision falls and recall stays fixed"
      ],
      "correctAnswer": 1,
      "explanation": "The second record adds a false positive and no new hit."
    },
    {
      "id": "precision-recall-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Queue length” to 4. Which value do you get for “Precision” (rounded)?",
      "options": [
        "0.5",
        "1"
      ],
      "correctAnswer": 0,
      "explanation": "At 4 the calculation gives 0.5. The bars read precision = 0.5, recall = 0.66667."
    },
    {
      "id": "precision-recall-case",
      "type": "multiple-choice",
      "question": "You can review three reports and the hits are at positions 1, 3 and 6. What fraction of all hits do you find?",
      "options": [
        "Two thirds",
        "One half"
      ],
      "correctAnswer": 0,
      "explanation": "Two of the three genuine reports are in the first three positions."
    }
  ]
}
\`\`\`

## Summary

Read a precision–recall curve at the number of cases your team can review. The useful threshold depends on how many misses and false alarms you can afford.

## Glossary

- **Average precision** — A sum of precision scores weighted by increases in recall.

## References

[scikit-learn.org · Precision–Recall Curves](https://scikit-learn.org/stable/modules/model_evaluation.html)

## Related Concepts

Compare the same ranking with an [ROC curve](/topic/classification-metrics-article#roc-curve). If positive cases are scarce, explore how [class imbalance](/topic/class-imbalance-article) changes the number of false alarms.
`;export{e as default};
