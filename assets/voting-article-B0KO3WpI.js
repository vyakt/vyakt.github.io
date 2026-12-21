const e=`---
id: voting-article
title: "Voting Ensembles"
description: "Can one confident classifier overturn two weak votes?"
searchDescription: "Can one confident forecast overturn two weak votes? Change a model’s prediction and compare hard voting with averaging class probabilities."
heroImage: /images/lessons/voting.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - ensembles
timeline:
  - year: 1996
    title: Bagging predictors
    description: Leo Breiman
  - year: 2001
    title: Random forests
    description: Leo Breiman
---

# Voting Ensembles

## Prerequisites

[Logistic Regression: From Probability to Prediction](/topic/logistic-regression-article)

## Evolution

### 1996: Bagging predictors

Breiman trained predictors on bootstrap samples and combined their outputs. The procedure helped most when small changes in training rows led to different predictions.

### 2001: Random forests

Randomly limiting the features available at a split helps trees make different errors. Breiman also examined how prediction quality changed when a variable was scrambled.

## Intuition

Three forecasts arrive before an outdoor event. Two barely favor dry weather and the third is almost certain it will rain. A show of hands and an average of the probabilities give different answers.

\`\`\`learninglab
{"kind":"experiment","scene":"voting","control":"Third forecast","output":"Soft vote","labels":["Model A","Model B","Model C"],"rows":[[0,0.45,0.48,0,0.31],[0.2,0.45,0.48,0.2,0.376666667],[0.4,0.45,0.48,0.4,0.443333333],[0.5,0.45,0.48,0.5,0.476666667],[0.6,0.45,0.48,0.6,0.51],[0.7,0.45,0.48,0.7,0.543333333],[0.8,0.45,0.48,0.8,0.576666667],[0.9,0.45,0.48,0.9,0.61],[1,0.45,0.48,1,0.643333333]]}
\`\`\`

### Can one confident classifier overturn two weak votes?

Three models estimate the chance of rain. Two give 0.45 and 0.48. Change the third forecast. Compare a majority of binary calls with the mean probability.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Third forecast","output":"Soft vote","rows":[[0,0.31],[0.2,0.376666667],[0.4,0.443333333],[0.5,0.476666667],[0.6,0.51],[0.7,0.543333333],[0.8,0.576666667],[0.9,0.61],[1,0.643333333]],"calculation":"Mean rain probability = (0.45 + 0.48 + {x}) / 3 ≈ {y}."}
\`\`\`

### Find the tipping point

With the third forecast at 0.9, the models vote dry, dry and wet. Hard voting picks dry. The mean rain probability is (0.45 + 0.48 + 0.9)/3 = 0.61.

To reach a mean of 0.5 the three probabilities must sum to 1.5. The first two contribute 0.93. The third needs to supply at least 0.57 if ties count as rain.

Weighted voting replaces the simple average with a weighted sum divided by the total weight. Choose weights on held-out predictions. Overconfident forecasts can dominate a vote even when they are unreliable.

Each model supplies a probability p and a nonnegative weight w. Divide by the sum of weights to keep the combined probability on the same scale. At least one weight must be positive.

$$\\hat p=\\frac{\\sum_j w_jp_j}{\\sum_j w_j}$$

## In Practice

### Voting in practice

Calibrate probabilities on unseen rows. Select weights on validation data and compare against the strongest single model.

### Where it can go wrong

A highly confident but poorly calibrated classifier can dominate the average. Several copies of one model effectively give it extra votes.

## Implementation

### Reproduce the chart

The input is **third forecast**. Each line prints the input, the measurements (Model A, Model B, Model C) and the result (soft vote).

\`\`\`python
def experiment(x):
    bars = [0.45, 0.48, x]
    result = sum(bars) / 3
    return bars, result

for x in [0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Try voting="hard" and inspect the individual predictions for disagreements. Compare soft voting only after checking how well each model’s probabilities track observed frequencies.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
members = [("linear", LogisticRegression(max_iter=500)),
           ("tree", DecisionTreeClassifier(max_depth=3, random_state=42))]
model = VotingClassifier(members, voting="soft").fit(X, y)
print("Test accuracy", model.score(test, truth))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "voting-quiz",
  "title": "Voting · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "voting-1",
      "type": "multiple-choice",
      "question": "At 0.9 for model C, which method calls rain?",
      "options": [
        "Soft voting",
        "Hard voting"
      ],
      "correctAnswer": 0,
      "explanation": "The average is 0.61, but two individual forecasts remain below 0.5."
    },
    {
      "id": "voting-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Third forecast” to 0.6. Which value do you get for “Soft vote” (rounded)?",
      "options": [
        "0.31",
        "0.51"
      ],
      "correctAnswer": 1,
      "explanation": "At 0.6 the calculation gives 0.51. The bars read model a = 0.45, model b = 0.48, model c = 0.6."
    },
    {
      "id": "voting-case",
      "type": "multiple-choice",
      "question": "Two models give 0.45 and 0.48. A third gives 0.90. Which rule predicts rain at 0.5?",
      "options": [
        "Hard voting",
        "Soft voting"
      ],
      "correctAnswer": 1,
      "explanation": "The mean is 0.61 but only one individual model crosses 0.5."
    }
  ]
}
\`\`\`

## Summary

A mean gives each forecast a vote proportional to its weight. For classification, soft voting averages class probabilities before choosing a label.

## Glossary

- **Soft voting** — Combining predicted probabilities before selecting a class.

## References

[scikit-learn.org · Voting Ensembles](https://scikit-learn.org/stable/modules/ensemble.html)

## Related Concepts

Check [calibration](/topic/calibration-article) before averaging probabilities. For an ensemble that learns how to combine different forecasts, try [stacking](/topic/stacking-article).
`;export{e as default};
