const e=`---
id: bias-variance-article
title: "Bias–Variance Tradeoff"
description: "Why can a more flexible predictor get worse?"
searchDescription: "Compare predictions from repeated training samples. Adjust model flexibility to see how squared bias, variance and noise contribute to test error."
heroImage: /images/lessons/bias-variance.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1918
    title: Variance as a quantity to divide
    description: Ronald Fisher
  - year: 1992
    title: The bias and variance dilemma
    description: Geman, Bienenstock and Doursat
  - year: 1996
    title: Bagging predictors
    description: Leo Breiman
---

# Bias–Variance Tradeoff

## Prerequisites

[Overfitting: Learning the Noise by Heart](/topic/overfitting-article)

## Evolution

### 1918: Variance as a quantity to divide

Fisher used variance to separate sources of variation. Squaring the deviations made it possible to add the contributions of uncorrelated components.

### 1992: The bias and variance dilemma

The authors analyzed why flexible predictors need enough observations to control variation across training samples. A model can fit an individual sample very well and still vary widely on the next sample.

### 1996: Bagging predictors

Breiman trained predictors on bootstrap samples and combined their outputs. The procedure helped most when small changes in training rows led to different predictions.

## Intuition

Train the same kind of model on fifty different samples. Ask all fifty models for the price of the same house. The average prediction can miss its value, and individual predictions can disagree with each other. These are different problems.

\`\`\`learninglab
{"kind":"experiment","scene":"bias-variance","control":"Flexibility","output":"Expected squared error","labels":["Bias squared","Variance","Noise"],"rows":[[1,16,0.125,1,17.125],[2,4,0.5,1,5.5],[3,1.77777778,1.125,1,3.90277778],[4,1,2,1,4],[5,0.64,3.125,1,4.765],[6,0.444444444,4.5,1,5.94444444],[7,0.326530612,6.125,1,7.45153061],[8,0.25,8,1,9.25]]}
\`\`\`

### Why can a more flexible predictor get worse?

Imagine fitting many training samples. In this illustration flexibility lowers systematic error but increases variation between fits. The measurement noise stays fixed.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Flexibility","output":"Expected squared error","rows":[[1,17.125],[2,5.5],[3,3.90277778],[4,4],[5,4.765],[6,5.94444444],[7,7.45153061],[8,9.25]],"calculation":"Illustrative risk at flexibility {x} = 16 / {x}² + {x}² / 8 + 1 ≈ {y}."}
\`\`\`

### Separate the two sources of error

Suppose the true average price is 100 and three fitted models predict 90, 96 and 102. Their mean is 96, so the squared bias is 16.

The deviations from 96 are −6, 0 and 6. Their mean square is 24. Against the true mean, the three squared errors average (100+16+4)/3 = 40. That equals 16 + 24.

The cross term disappears because the deviations sum to zero. If individual sales add independent noise with variance 1, the expected [squared error](/topic/loss-functions-article) for a new sale rises to 41.

The expectation covers fresh training samples and a new outcome at the same input. Here σ² is the variation in that outcome even when its true conditional mean is known.

$$E[(Y-\\hat f)^2]=\\operatorname{Bias}(\\hat f)^2+\\operatorname{Var}(\\hat f)+\\sigma^2$$

## In Practice

### Bias and variance in practice

Refit shallow and deep trees on bootstrap samples. At the same input, compare the range of predictions. Check held-out loss before increasing depth.

### Where it can go wrong

Repeated predictions reveal instability. Estimating bias also requires a reference for the true mean. The three curves here illustrate one possible tradeoff.

## Implementation

### Reproduce the chart

The input is **flexibility**. Each line prints the input, the measurements (Bias squared, Variance, Noise) and the result (expected squared error).

\`\`\`python
def experiment(x):
    bars = [16 / x ** 2, x * x / 8, 1]
    result = sum(bars)
    return bars, result

for x in [1, 2, 3, 4, 5, 6, 7, 8]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The simulation gives us the true curve. That lets us estimate both terms over sixty fits. Real data rarely supplies the curve, so use repeated validation and examine how much predictions vary across fits.

\`\`\`python
import numpy as np
from sklearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(2)
test = np.linspace(0, 1, 101)[:, None]
truth = np.sin(6*test[:, 0])
for depth in [1, 4, 10]:
    predictions = []
    for run in range(60):
        X = rng.random((45, 1))
        y = np.sin(6*X[:, 0]) + rng.normal(0, 0.3, 45)
        model = DecisionTreeRegressor(max_depth=depth, random_state=run).fit(X, y)
        predictions.append(model.predict(test))
    bias = np.mean(predictions, axis=0) - truth
    print(depth, "Squared bias", np.mean(bias**2),
          "Variance", np.var(predictions, axis=0).mean())
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "bias-variance-quiz",
  "title": "Bias and variance · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "bias-variance-1",
      "type": "multiple-choice",
      "question": "If the mean prediction is correct, can test error still be high?",
      "options": [
        "No",
        "Yes"
      ],
      "correctAnswer": 1,
      "explanation": "Individual fits can vary widely and observations can be noisy."
    },
    {
      "id": "bias-variance-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Flexibility” to 5. Which value do you get for “Expected squared error” (rounded)?",
      "options": [
        "4.765",
        "17.125"
      ],
      "correctAnswer": 0,
      "explanation": "At 5 the calculation gives 4.765. The bars read bias squared = 0.64, variance = 3.125, noise = 1."
    },
    {
      "id": "bias-variance-case",
      "type": "multiple-choice",
      "question": "A predictor always returns 96 for a target mean of 100. What is its squared bias?",
      "options": [
        "0",
        "16"
      ],
      "correctAnswer": 1,
      "explanation": "The prediction never varies, but its mean is four units below the target."
    }
  ]
}
\`\`\`

## Summary

Bias describes a systematic miss. Variance describes how much a prediction moves when you replace the training sample. Both contribute to expected squared error.

## Glossary

- **Irreducible noise** — Variation in the outcome that remains even with the true conditional mean.

## References

[scikit-learn.org · Bias–Variance Tradeoff](https://scikit-learn.org/stable/auto_examples/ensemble/plot_bias_variance.html)

## Related Concepts

Use [learning curves](/topic/learning-curves-article) to see whether more data might help. If fitting different samples changes predictions sharply, try [bagging](/topic/bagging-article).
`;export{e as default};
