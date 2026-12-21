const e=`---
id: bayesian-regression-article
title: "Bayesian Linear Regression"
description: "How many readings should outweigh a cautious prior?"
searchDescription: "Calibrate a noisy meter with Bayesian linear regression. Add readings and watch the posterior slope shift as the data gain influence over the prior."
heroImage: /images/lessons/bayesian-regression.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - supervised-learning
timeline:
  - year: 1763
    title: Reasoning back from observations
    description: Thomas Bayes and Richard Price
  - year: 2001
    title: Sparse Bayesian learning
    description: Michael Tipping
---

# Bayesian Linear Regression

## Prerequisites

[Linear Regression: The Line That Started It All](/topic/linear-regression-article)

## Evolution

### 1763: Reasoning back from observations

The published essay considered how observing repeated outcomes changes a distribution over an unknown probability. The same update principle applies to uncertain model parameters.

### 2001: Sparse Bayesian learning

Tipping described how separate prior scales for model weights can produce sparse predictors. Data can leave some coefficients tightly concentrated near zero.

[Michael Tipping](https://www.jmlr.org/papers/v1/tipping01a.html)

## Intuition

A noisy meter needs calibration. With only one reading, fitting the slope exactly might amplify a measurement error. Start with a range of plausible slopes and revise it each time a reading arrives.

\`\`\`learninglab
{"kind":"experiment","scene":"bayesian-regression","control":"Readings","output":"Posterior slope","labels":["Prior precision","Data precision"],"rows":[[1,1,0.25,0.8],[2,1,0.5,1.33333333],[3,1,0.75,1.71428571],[4,1,1,2],[6,1,1.5,2.4],[8,1,2,2.66666667],[12,1,3,3],[20,1,5,3.33333333],[40,1,10,3.63636364]]}
\`\`\`

### How many readings should outweigh a cautious prior?

A sensor with no intercept has an unknown slope. Each input equals one and the average reading is 4. Give the slope a normal prior with mean zero and variance one.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Readings","output":"Posterior slope","rows":[[1,0.8],[2,1.33333333],[3,1.71428571],[4,2],[6,2.4],[8,2.66666667],[12,3],[20,3.33333333],[40,3.63636364]],"calculation":"With {x} readings, posterior slope = 4 × {x} / (4 + {x}) ≈ {y}."}
\`\`\`

### Combine two estimates of the same slope

Precision is the reciprocal of variance. The prior has precision 1. Each independent reading has variance 4 and adds precision 1/4. Four readings together carry as much weight as the prior.

Multiply the two Gaussian densities. In the exponent their squared penalties add. Ignoring constants, twice the negative log density is slope² + (n/4)(slope−4)².

Set the [derivative](/topic/derivatives-article) to zero. The slope becomes 4n/(4+n) and the posterior variance is 4/(4+n). Four readings give a slope of 2 and variance 0.5. At twelve readings the slope reaches 3.

The prior mean μ₀ and sample mean each get a weight equal to their precision τ. Dividing by the combined precision turns these into shares that sum to one.

$$\\mu_{\\rm post}=\\frac{\\tau_0\\mu_0+\\tau_D\\bar y}{\\tau_0+\\tau_D}$$

## In Practice

### Bayesian regression in practice

Choose priors in the units of the features. Draw predictions for plausible coefficients and check whether the intervals cover new readings.

### Where it can go wrong

A tight prior on the wrong scale can dominate a small sample. Prediction intervals must also include observation noise.

## Implementation

### Reproduce the chart

The input is **readings**. Each line prints the input, the measurements (Prior precision, Data precision) and the result (posterior slope).

\`\`\`python
def experiment(x):
    bars = [1, x / 4]
    result = 4 * bars[1] / sum(bars)
    return bars, result

for x in [1, 2, 3, 4, 6, 8, 12, 20, 40]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Bayesian Ridge estimates precision parameters from the data. Compare its uncertainty inside and beyond the observed range. That predictive uncertainty includes observation noise as well as uncertainty about the fitted line.

\`\`\`python
from sklearn.linear_model import BayesianRidge
X = [[1], [2], [3], [4], [5], [6]]
y = [1, 3, 2, 4, 7, 9]
model = BayesianRidge().fit(X, y)
print(model.predict([[3.5], [8]], return_std=True))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "bayesian-regression-quiz",
  "title": "Bayesian regression · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "bayesian-regression-1",
      "type": "multiple-choice",
      "question": "With four readings which source gets more weight?",
      "options": [
        "The readings get four times the weight",
        "They are equal"
      ],
      "correctAnswer": 1,
      "explanation": "Each observation contributes precision 0.25."
    },
    {
      "id": "bayesian-regression-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Readings” to 6. Which value do you get for “Posterior slope” (rounded)?",
      "options": [
        "2.4",
        "0.8"
      ],
      "correctAnswer": 0,
      "explanation": "At 6 the calculation gives 2.4. The bars read prior precision = 1, data precision = 1.5."
    },
    {
      "id": "bayesian-regression-case",
      "type": "multiple-choice",
      "question": "A reading has variance four. How many independent readings match a prior of precision one?",
      "options": [
        "Four",
        "Two"
      ],
      "correctAnswer": 0,
      "explanation": "Each contributes one quarter of a unit of precision."
    }
  ]
}
\`\`\`

## Summary

The posterior balances prior information against the evidence in the readings. More independent measurements of the same precision give the data a larger say.

## Glossary

- **Precision** — The reciprocal of variance in a normal model.

## References

[scikit-learn.org · Bayesian Linear Regression](https://scikit-learn.org/stable/modules/linear_model.html)

## Related Concepts

Compare the effect of a prior with a [ridge penalty](/topic/regularized-regression-article). For a relationship that can curve between readings, explore [Gaussian process regression](/topic/gaussian-processes-article).
`;export{e as default};
