const e=`---
id: bagging-article
title: "Bagging and Bootstrap Sampling"
description: "Why does averaging more trees eventually stop helping?"
searchDescription: "Draw bootstrap samples and see why averaging trees reduces variance. Change the number of trees to find the limit imposed by correlated predictions."
heroImage: /images/lessons/bagging.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - ensembles
timeline:
  - year: 1979
    title: Resampling with replacement
    description: Bradley Efron
  - year: 1996
    title: Bagging predictors
    description: Leo Breiman
---

# Bagging and Bootstrap Sampling

## Prerequisites

[Decision Trees](/topic/tree-based-methods-article)

## Evolution

### 1979: Resampling with replacement

The bootstrap estimates sampling variability by repeatedly drawing new samples from observed rows. Some observations appear several times and others disappear from a draw.

### 1996: Bagging predictors

Breiman trained predictors on bootstrap samples and combined their outputs. The procedure helped most when small changes in training rows led to different predictions.

## Intuition

Change a few training rows and a [decision tree](/topic/tree-based-methods-article) may choose a completely different first split. Bagging turns that instability into a source of variety. Fit lots of versions and let their predictions share the decision.

\`\`\`learninglab
{"kind":"experiment","scene":"bagging","control":"Trees","output":"Variance of average","labels":["Shared","Reducible"],"rows":[[1,0.2,0.8,1],[2,0.2,0.4,0.6],[3,0.2,0.266666667,0.466666667],[4,0.2,0.2,0.4],[5,0.2,0.16,0.36],[8,0.2,0.1,0.3],[10,0.2,0.08,0.28],[20,0.2,0.04,0.24],[50,0.2,0.016,0.216],[100,0.2,0.008,0.208]]}
\`\`\`

### Why does averaging more trees eventually stop helping?

Each tree has prediction variance one. Their errors have pairwise correlation 0.2. Compare the shared part of the variance with the part that averaging can remove.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Trees","output":"Variance of average","rows":[[1,1],[2,0.6],[3,0.466666667],[4,0.4],[5,0.36],[8,0.3],[10,0.28],[20,0.24],[50,0.216],[100,0.208]],"calculation":"Variance = 0.2 + 0.8 / {x} ≈ {y}."}
\`\`\`

### What survives averaging?

Draw n times with replacement from n training rows. A particular row has chance (1−1/n) raised to n of being missed entirely. For large n that is about 37%. Those omissions make the trees differ.

For two trees, the variance of their sum is 1 + 1 + twice the covariance of 0.2. Dividing by four gives an average with variance 0.6.

For B trees the sum contains B variance terms and B(B−1) ordered covariance terms. Divide by B². At ten trees the variance is 0.28. Even an enormous forest keeps the shared 0.2.

Here σ² is the common prediction variance, ρ is the common correlation and B is the number of models. The equal-correlation assumption makes this a useful benchmark for a real ensemble.

$$\\operatorname{Var}(\\bar f)=\\sigma^2\\left(\\rho+\\frac{1-\\rho}{B}\\right)$$

## In Practice

### Bagging in practice

Use omitted rows to estimate out-of-bag error. For classification, average probabilities or vote. Compare against one unpruned tree.

### Where it can go wrong

Identical errors survive averaging. Highly correlated trees leave a large floor even when you train hundreds.

## Implementation

### Reproduce the chart

The input is **trees**. Each line prints the input, the measurements (Shared, Reducible) and the result (variance of average).

\`\`\`python
def experiment(x):
    bars = [0.2, 0.8 / x]
    result = sum(bars)
    return bars, result

for x in [1, 2, 3, 4, 5, 8, 10, 20, 50, 100]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Enable oob_score=True on the bagging classifier. Compare its out-of-bag estimate with test accuracy. Each training row gets an out-of-bag prediction only from models whose bootstrap samples omitted it.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.ensemble import BaggingClassifier
model = BaggingClassifier(n_estimators=30, random_state=42).fit(X, y)
print("Test accuracy", model.score(test, truth))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "bagging-quiz",
  "title": "Bagging · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "bagging-1",
      "type": "multiple-choice",
      "question": "What variance remains as the number of trees grows here?",
      "options": [
        "0",
        "0.2"
      ],
      "correctAnswer": 1,
      "explanation": "Averaging reduces the independent part of the variance. The shared component of 0.2 remains even with arbitrarily many trees."
    },
    {
      "id": "bagging-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Trees” to 8. Which value do you get for “Variance of average” (rounded)?",
      "options": [
        "0.3",
        "1"
      ],
      "correctAnswer": 0,
      "explanation": "At 8 the calculation gives 0.3. The bars read shared = 0.2, reducible = 0.1."
    },
    {
      "id": "bagging-case",
      "type": "multiple-choice",
      "question": "A thousand trees all make the same systematic error. What does averaging do to that error?",
      "options": [
        "Removes it",
        "Preserves it"
      ],
      "correctAnswer": 1,
      "explanation": "An error shared by every tree also appears in their average."
    }
  ]
}
\`\`\`

## Summary

Averaging reduces the errors that vary across trees. If every tree makes the same error, adding more trees leaves it in place.

## Glossary

- **Bootstrap sample** — A sample drawn with replacement from observed rows.

## References

[scikit-learn.org · Bagging and Bootstrap Sampling](https://scikit-learn.org/stable/modules/ensemble.html)

## Related Concepts

A [random forest](/topic/random-forests-article) varies the features available at each split. [Extra Trees](/topic/extra-trees-article) also varies the thresholds. Both strategies can reduce agreement between trees.
`;export{e as default};
