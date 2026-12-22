const e=`---
id: class-imbalance-article
title: "Class Imbalance, Oversampling and SMOTE"
description: "Where does a synthetic minority example come from?"
searchDescription: "A detector can reach 95% accuracy while missing every faulty part. Build a synthetic minority example with SMOTE and see where it lands between neighbors."
heroImage: /images/lessons/class-imbalance.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - data-preparation
timeline:
  - year: 2002
    title: Synthetic minority samples
    description: Nitesh Chawla and colleagues
  - year: 2015
    title: Precision with rare positives
    description: Takaya Saito and Marc Rehmsmeier
---

# Class Imbalance, Oversampling and SMOTE

## Prerequisites

[K-Nearest Neighbors](/topic/knn-article)

## Evolution

### 2002: Synthetic minority samples

SMOTE proposed synthesizing minority examples along segments joining nearby minority observations. This changes the region occupied by the class during training.

[Nitesh Chawla and colleagues](https://www3.nd.edu/~dial/publications/chawla2002smote.pdf)

### 2015: Precision with rare positives

Their comparison showed why precision–recall plots are informative for imbalanced binary datasets. Precision makes the burden of reviewing false alarms visible.

## Intuition

A production line has 50 faulty parts per thousand. A classifier that clears every part scores 95% accuracy and misses all the faults. More minority examples can give the decision boundary a better chance of following the fault region.

\`\`\`learninglab
{"kind":"experiment","scene":"class-imbalance","control":"Fraction along edge","output":"Second coordinate","labels":["First coordinate","Second coordinate"],"rows":[[0,2,4,4],[0.1,2.4,4.6,4.6],[0.2,2.8,5.2,5.2],[0.3,3.2,5.8,5.8],[0.4,3.6,6.4,6.4],[0.5,4,7,7],[0.6,4.4,7.6,7.6],[0.7,4.8,8.2,8.2],[0.8,5.2,8.8,8.8],[0.9,5.6,9.4,9.4],[1,6,10,10]]}
\`\`\`

### Where does a synthetic minority example come from?

Two rare observations sit at (2, 4) and (6, 10). Move along the segment between them. The bars show the two coordinates of a synthetic row.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Fraction along edge","output":"Second coordinate","rows":[[0,4],[0.1,4.6],[0.2,5.2],[0.3,5.8],[0.4,6.4],[0.5,7],[0.6,7.6],[0.7,8.2],[0.8,8.8],[0.9,9.4],[1,10]],"calculation":"Synthetic row = (2 + 4 × {x}, 4 + 6 × {x}). Second coordinate = {y}."}
\`\`\`

### Draw a synthetic row

Choose two nearby faulty parts with coordinates (2,4) and (6,10). Subtracting the first from the second gives the direction (4,6).

Move 20% of the way along the segment. The displacement is (0.8,1.2), so the synthetic part is (2.8,5.2). Halfway gives the midpoint shown in the chart.

At either endpoint you have a copy of an existing part. Intermediate positions can add variety. Every new point still depends on the same two observations. It adds no evidence about a different type of fault.

The indices i and j identify the original minority row and its chosen minority neighbor. A random fraction λ between zero and one determines where the synthetic row lands.

$$x_{\\rm new}=x_i+\\lambda(x_j-x_i),\\quad 0\\leq\\lambda\\leq1$$

## In Practice

### SMOTE in practice

Split first. Resample inside each training fold. Compare against class weights and threshold tuning on a validation set with the original prevalence.

### Where it can go wrong

An edge can cross a region occupied by the other class. Interpolating category codes can also invent impossible values. Use a method designed for mixed data when needed.

## Implementation

### Reproduce the chart

The input is **fraction along edge**. Each line prints the input, the measurements (First coordinate, Second coordinate) and the result (second coordinate).

\`\`\`python
def experiment(x):
    a = [2, 4]
    neighbor = [6, 10]
    bars = [v + x * (w - v) for v, w in zip(a, neighbor)]
    result = bars[1]
    return bars, result

for x in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The second example tries class weights as an alternative to synthetic rows. Read the lower-left cells to compare missed faults. Then check how many more good parts would need manual inspection.

\`\`\`python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
X, y = make_classification(n_samples=1000, weights=[0.95, 0.05], random_state=4)
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=4)
for weight in [None, "balanced"]:
    model = LogisticRegression(class_weight=weight).fit(X, y)
    print(weight, confusion_matrix(truth, model.predict(test)))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "class-imbalance-quiz",
  "title": "SMOTE · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "class-imbalance-1",
      "type": "multiple-choice",
      "question": "Should the test fold contain synthetic rows?",
      "options": [
        "No",
        "Yes"
      ],
      "correctAnswer": 0,
      "explanation": "Synthetic examples change the prevalence and can resemble training rows."
    },
    {
      "id": "class-imbalance-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Fraction along edge” to 0.5. Which value do you get for “Second coordinate” (rounded)?",
      "options": [
        "4",
        "7"
      ],
      "correctAnswer": 1,
      "explanation": "At 0.5 the calculation gives 7. The bars read first coordinate = 4, second coordinate = 7."
    },
    {
      "id": "class-imbalance-case",
      "type": "multiple-choice",
      "question": "Which dataset should preserve the real frequency of faults when estimating alert precision?",
      "options": [
        "A balanced resample of the evaluation set",
        "The evaluation set"
      ],
      "correctAnswer": 1,
      "explanation": "Precision depends on how common faults are where the detector runs."
    }
  ]
}
\`\`\`

## Summary

SMOTE places synthetic examples between minority neighbors. Keep the validation set at the real class frequency so you can measure how often an alert will be right.

## Glossary

- **Minority class** — The less frequent outcome in a classification dataset.

## References

[imbalanced-learn.org · Class Imbalance, Oversampling and SMOTE](https://imbalanced-learn.org/stable/over_sampling.html)

## Related Concepts

Check the detector with a [precision–recall curve](/topic/classification-metrics-article#precisionrecall-curve). Split the data before oversampling to avoid [leakage](/topic/data-leakage-article) between training and evaluation.
`;export{e as default};
