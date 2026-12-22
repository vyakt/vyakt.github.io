const e=`---
id: gaussian-processes-article
title: "Gaussian Processes"
description: "How far does a single observation reach?"
searchDescription: "Move away from a greenhouse sensor and watch its influence on predicted temperature fade. Explore how a Gaussian process uses similarity to make predictions."
heroImage: /images/lessons/gaussian-processes.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - supervised-learning
timeline:
  - year: 1763
    title: Reasoning back from observations
    description: Thomas Bayes and Richard Price
  - year: 2006
    title: Gaussian processes for prediction
    description: Carl Rasmussen and Christopher Williams
---

# Gaussian Processes

## Prerequisites

[Probability: Putting Numbers on What You Don't Know](/topic/probability-article)

## Evolution

### 1763: Reasoning back from observations

The published essay considered how observing repeated outcomes changes a distribution over an unknown probability. The same update principle applies to uncertain model parameters.

### 2006: Gaussian processes for prediction

Gaussian Processes for Machine Learning connected covariance functions, posterior predictions and model selection. A kernel specifies which inputs are expected to vary together.

[Carl Rasmussen and Christopher Williams](https://gaussianprocess.org/gpml/chapters/)

## Intuition

You have a single temperature sensor in a greenhouse. A reading should tell you quite a lot about the next pot. How much should it tell you about the far wall?

A Gaussian process gives a prediction and a measure of uncertainty at each location.

\`\`\`learninglab
{"kind":"experiment","scene":"gaussian-processes","control":"Distance from sensor","output":"Posterior mean","labels":["Mean","Posterior SD"],"rows":[[0,2,0,2],[0.25,1.93846647,0.246144139,1.93846647],[0.5,1.76499381,0.470318208,1.76499381],[0.75,1.5096792,0.655909426,1.5096792],[1,1.21306132,0.795060098,1.21306132],[1.5,0.649304935,0.945833376,0.649304935],[2,0.270670566,0.990799859,0.270670566],[2.5,0.0878738672,0.999034307,0.0878738672],[3,0.0222179931,0.999938293,0.0222179931]]}
\`\`\`

### How far does a single observation reach?

A sensor at position zero reads 2. Move away from it. The predicted mean falls toward the prior mean of zero while the uncertainty rises.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Distance from sensor","output":"Posterior mean","rows":[[0,2],[0.25,1.93846647],[0.5,1.76499381],[0.75,1.5096792],[1,1.21306132],[1.5,0.649304935],[2,0.270670566],[2.5,0.0878738672],[3,0.0222179931]],"calculation":"At distance {x}, multiply the sensor reading 2 by exp(−distance²/2) to get {y}."}
\`\`\`

### Use the sensor to predict a second value

A Gaussian process assigns a joint normal distribution to the unknown values at any chosen locations. Start with two locations, the sensor and the pot. Give both mean zero and variance one.

Use a noiseless sensor and a Gaussian kernel with length scale one. At distance x the [covariance](/topic/covariance-article) k is exp(−x²/2). Close pots share much of the same variation.

Write the second value as k times the first plus an independent remainder. The shared part has variance k². To keep the total variance at one the remainder needs variance 1−k².

After observing 2 at the sensor the shared part is known. At distance 1, k is about 0.607. The prediction is 1.213 and the remaining standard deviation is √(1−0.607²), about 0.795.

For several sensors, K contains their pairwise covariances. The vector k at the query connects them to the new pot. Add the noise variance on the diagonal and solve the resulting linear system for the weights on readings y.

$$\\mu_*=k_*^\\top(K+\\sigma_n^2I)^{-1}y$$

## In Practice

### Gaussian processes in practice

Use a kernel that reflects how the quantity changes. Fit a noise term for noisy readings. Inspect uncertainty bands on held-out locations.

### Where it can go wrong

Exact fitting usually needs cubic time in the number of observations. A poorly chosen length scale can give confident estimates between unrelated points.

## Implementation

### Reproduce the chart

The input is **distance from sensor**. Each line prints the input, the measurements (Mean, Posterior SD) and the result (posterior mean).

\`\`\`python
from math import exp, sqrt

def experiment(x):
    k = exp(-x * x / 2)
    bars = [2 * k, sqrt(1 - k * k)]
    result = bars[0]
    return bars, result

for x in [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The fitted example uses noisy readings. Compare the standard deviations at 3.5 and 8. Try changing the kernel length scale. A longer scale lets observations influence more distant predictions.

\`\`\`python
from sklearn.gaussian_process import GaussianProcessRegressor
X = [[1], [2], [3], [4], [5], [6]]
y = [1, 3, 2, 4, 7, 9]
model = GaussianProcessRegressor(alpha=0.1).fit(X, y)
print(model.predict([[3.5], [8]], return_std=True))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "gaussian-processes-quiz",
  "title": "Gaussian processes · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "gaussian-processes-1",
      "type": "multiple-choice",
      "question": "What happens at the noiseless observation?",
      "options": [
        "Posterior uncertainty falls to zero",
        "Uncertainty reaches its maximum"
      ],
      "correctAnswer": 0,
      "explanation": "With an exact observation and no measurement noise, the function value at that input is known. Its conditional variance is zero."
    },
    {
      "id": "gaussian-processes-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Distance from sensor” to 1. Which value do you get for “Posterior mean” (rounded)?",
      "options": [
        "2",
        "1.2131"
      ],
      "correctAnswer": 1,
      "explanation": "At 1 the calculation gives 1.2131. The bars read mean = 1.2131, posterior sd = 0.79506."
    },
    {
      "id": "gaussian-processes-case",
      "type": "multiple-choice",
      "question": "What does the estimated mean approach far from the sensor in the displayed model?",
      "options": [
        "The reading of two",
        "Zero"
      ],
      "correctAnswer": 1,
      "explanation": "The covariance with the sensor tends to zero, leaving the prior mean."
    }
  ]
}
\`\`\`

## Summary

A prediction near an observation inherits more of its value when their covariance is high. Far away, the prediction approaches the prior and the uncertainty grows.

## Glossary

- **Kernel** — A function giving the covariance between two function values.

## References

[scikit-learn.org · Gaussian Processes](https://scikit-learn.org/stable/modules/gaussian_process.html)

## Related Concepts

Compare the prediction with a single slope in [Bayesian linear regression](/topic/bayesian-regression-article). [Kernel PCA](/topic/kernel-pca-article) uses a related idea of similarity to find structure in data.
`;export{e as default};
