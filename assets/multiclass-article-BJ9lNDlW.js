const e=`---
id: multiclass-article
title: "Multiclass Classification: OvR and OvO"
description: "How many binary classifiers do six categories need?"
searchDescription: "How many binary models do six classes need? Compare one-vs-rest and one-vs-one classification by counting the models and following their decisions."
heroImage: /images/lessons/multiclass.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - supervised-learning
timeline:
  - year: 1997
    title: Pairwise coupling
    description: Trevor Hastie and Robert Tibshirani
  - year: 2004
    title: Revisiting one against all
    description: Ryan Rifkin and Aldebaro Klautau
---

# Multiclass Classification: OvR and OvO

## Prerequisites

[Logistic Regression: From Probability to Prediction](/topic/logistic-regression-article)

## Evolution

### 1997: Pairwise coupling

Pairwise coupling combined probabilities from two-class comparisons to estimate a distribution over several classes. Pairwise decisions need a rule that brings the separate answers together.

[Trevor Hastie and Robert Tibshirani](https://proceedings.neurips.cc/paper/1997/file/70feb62b69f16e0238f741fab228fec2-Paper.pdf)

### 2004: Revisiting one against all

The authors compared multiclass strategies using well-tuned binary classifiers. Their results made a case for keeping one-vs-rest as a serious baseline.

[Ryan Rifkin and Aldebaro Klautau](https://www.jmlr.org/papers/v5/rifkin04a.html)

## Intuition

A parcel must go to exactly one depot. A binary classifier answers one yes-or-no question. You can reuse it by changing the question and training several classifiers.

\`\`\`learninglab
{"kind":"experiment","scene":"multiclass","control":"Classes","output":"Pairwise models","labels":["One vs rest","One vs one"],"rows":[[2,2,1,1],[3,3,3,3],[4,4,6,6],[5,5,10,10],[6,6,15,15],[8,8,28,28],[10,10,45,45],[12,12,66,66]]}
\`\`\`

### How many binary classifiers do six categories need?

A sorter routes parcels to one of several depots. One-vs-rest learns one detector per depot. One-vs-one runs a separate contest for each pair.

For six depots, one-vs-rest trains six models. Pairing every depot with each of the other five would count each contest twice, so one-vs-one trains 6 × 5 ÷ 2 = 15. A [confusion matrix](/topic/confusion-matrix-article) can show which pair is hardest to distinguish.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Classes","output":"Pairwise models","rows":[[2,1],[3,3],[4,6],[5,10],[6,15],[8,28],[10,45],[12,66]],"calculation":"For {x} classes there are {x} × ({x} − 1) / 2 = {y} pairs."}
\`\`\`

### Count the contests for four depots

Call the depots A, B, C and D. One-vs-rest trains A against BCD, then B against ACD, and so on. At prediction time compare the four decision scores.

For one-vs-one, train AB, AC, AD, BC, BD and CD. Each model sees rows from just two depots. If A wins three contests, B wins two and C wins one, A gets the parcel.

Adding a fifth depot creates four new pairs. Summing 1 + 2 + 3 + 4 gives 10. This count grows quickly, though each pairwise [training set](/topic/training-test-data-article) can be much smaller.

K classes each have K−1 possible rivals. Multiplication counts A against B and B against A separately. Divide by two to count each trained pair once.

$\${K\\choose2}=\\frac{K(K-1)}{2}$$

## In Practice

### OvR and OvO in practice

Compare training time and per-class recall. Each pairwise fit sees only its two classes, which can help an expensive base estimator.

### Where it can go wrong

One-vs-rest produces heavily imbalanced problems with many classes. Pairwise votes can tie. Specify how to break ties before evaluation.

## Implementation

### Reproduce the chart

The input is **classes**. Each line prints the input, the measurements (One vs rest, One vs one) and the result (pairwise models).

\`\`\`python
def experiment(x):
    bars = [x, x * (x - 1) // 2]
    result = bars[1]
    return bars, result

for x in [2, 3, 4, 5, 6, 8, 10, 12]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Look at the decision scores for the first test parcel using model.decision_function(test[:1]). A class can win even when every binary score is negative. Decide how to route uncertain cases before deploying the sorter.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
model = OneVsRestClassifier(LogisticRegression(max_iter=500)).fit(X, y)
print("Test accuracy", model.score(test, truth))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "multiclass-quiz",
  "title": "OvR and OvO · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "multiclass-1",
      "type": "multiple-choice",
      "question": "Add a fifth class to four. How many new pairwise contests appear?",
      "options": [
        "4",
        "5"
      ],
      "correctAnswer": 0,
      "explanation": "The newcomer faces each existing class once."
    },
    {
      "id": "multiclass-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Classes” to 6. Which value do you get for “Pairwise models” (rounded)?",
      "options": [
        "1",
        "15"
      ],
      "correctAnswer": 1,
      "explanation": "At 6 the calculation gives 15. The bars read one vs rest = 6, one vs one = 15."
    },
    {
      "id": "multiclass-case",
      "type": "multiple-choice",
      "question": "Four depots become five. How many extra pairwise classifiers are needed?",
      "options": [
        "Five",
        "Four"
      ],
      "correctAnswer": 1,
      "explanation": "The new depot faces each of the four existing depots once."
    }
  ]
}
\`\`\`

## Summary

For five classes, one-vs-rest fits five classifiers. One-vs-one needs ten because each distinct pair gets a classifier.

## Glossary

- **One-vs-rest** — A classifier per class trained against all remaining classes.

## References

[scikit-learn.org · Multiclass Classification: OvR and OvO](https://scikit-learn.org/stable/modules/multiclass.html)

## Related Concepts

Try the multiclass example in [support vector machines](/topic/svm-article). To see which classes get mistaken for each other, inspect the [confusion matrix](/topic/confusion-matrix-article).
`;export{e as default};
