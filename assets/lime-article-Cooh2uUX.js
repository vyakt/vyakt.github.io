const e=`---
id: lime-article
title: "LIME and Local Surrogate Models"
description: "Why can two local explanations disagree?"
searchDescription: "Fit a simple line near one prediction of a curved model. Move the center and see why LIME can give different explanations at nearby inputs."
heroImage: /images/lessons/lime.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - explainable-ml
timeline:
  - year: 2016
    title: Explaining a single prediction
    description: Ribeiro, Singh and Guestrin
  - year: 2017
    title: Additive feature attributions
    description: Scott Lundberg and Su-In Lee
---

# LIME and Local Surrogate Models

## Prerequisites

[Linear Regression: The Line That Started It All](/topic/linear-regression-article)

## Evolution

### 2016: Explaining a single prediction

LIME fitted a simple model around an individual case by emphasizing nearby examples. The resulting explanation depends on how those nearby examples are defined.

[Ribeiro, Singh and Guestrin](https://arxiv.org/abs/1602.04938)

### 2017: Additive feature attributions

SHAP connected several local explanation methods to a common additive framework. The baseline and the feature contributions reconstruct the explained output.

[Scott Lundberg and Su-In Lee](https://arxiv.org/abs/1705.07874)

## Intuition

A curved model can behave almost like a straight line near one input. LIME fits that small explanation using nearby samples. A different input may need a line with the opposite slope.

\`\`\`learninglab
{"kind":"experiment","scene":"lime","control":"Center","output":"Local slope","labels":["At −2","At −1","At 0","At 1","At 2"],"rows":[[-2,1,0.367879441,0.0183156389,0.000123409804,1.12535175e-07,-2.80070069],[-1.5,0.778800783,0.778800783,0.105399225,0.00193045414,4.78511739e-06,-2.4803716],[-1,0.367879441,1,0.367879441,0.0183156389,0.000123409804,-1.8359564],[-0.5,0.105399225,0.778800783,0.778800783,0.105399225,0.00193045414,-0.968283253],[0,0.0183156389,0.367879441,1,0.367879441,0.0183156389,0],[0.5,0.00193045414,0.105399225,0.778800783,0.778800783,0.105399225,0.968283253],[1,0.000123409804,0.0183156389,0.367879441,1,0.367879441,1.8359564],[1.5,4.78511739e-06,0.00193045414,0.105399225,0.778800783,0.778800783,2.4803716],[2,1.12535175e-07,0.000123409804,0.0183156389,0.367879441,1,2.80070069]]}
\`\`\`

### Why can two local explanations disagree?

A model returns t². Fit a line to the same five points but move the center of the neighborhood. The bars show the weights given to nearby samples.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Center","output":"Local slope","rows":[[-2,-2.80070069],[-1.5,-2.4803716],[-1,-1.8359564],[-0.5,-0.968283253],[0,0],[0.5,0.968283253],[1,1.8359564],[1.5,2.4803716],[2,2.80070069]],"calculation":"Center {x} determines the five weights. Weighted covariance divided by weighted variance ≈ {y}."}
\`\`\`

### Fit the neighborhood around zero

The model squares its input. At −2, −1, 0, 1 and 2 it returns 4, 1, 0, 1 and 4. Give points near the chosen center larger weights.

At zero, equal and opposite inputs have equal weights and identical predictions. Their contributions to the weighted [covariance](/topic/covariance-article) cancel. The fitted slope is zero even though the outputs vary.

Move the center to one. Positive points now count more. Compute the weighted mean of inputs, subtract it from each input and divide the weighted cross product with predictions by the weighted sum of squared gaps.

The original prediction f is compared with the local approximation g on sampled inputs. Each w measures proximity. The extra term Ω can discourage a complicated explanation. This example fits an unpenalized line.

$$\\min_g\\sum_i w_i[f(x_i)-g(x_i)]^2+\\Omega(g)$$

## In Practice

### LIME in practice

Check how closely the surrogate reproduces the model near the selected row. Vary kernel width and random seed. Keep perturbations realistic.

### Where it can go wrong

A local slope can reverse elsewhere. Independent perturbations of correlated features can create impossible inputs.

## Implementation

### Reproduce the chart

The input is **center**. Each line prints the input, the measurements (At −2, At −1, At 0, At 1, At 2) and the result (local slope).

\`\`\`python
from math import exp

def experiment(x):
    t = [-2, -1, 0, 1, 2]
    bars = [exp(-(v - x) ** 2) for v in t]
    m = sum((w * v for w, v in zip(bars, t))) / sum(bars)
    result = sum((w * (v - m) * v * v for w, v in zip(bars, t))) / sum((w * (v - m) ** 2 for w, v in zip(bars, t)))
    return bars, result

for x in [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Vary the neighborhood width. Compare the fitted value at the center with its true square. If a line misses the very point you want to explain, its coefficients deserve little trust.

\`\`\`python
import numpy as np
from sklearn.linear_model import LinearRegression
X = np.linspace(-2, 2, 101)[:, None]
y = X[:, 0]**2
for center in [-1, 0, 1]:
    for width in [0.2, 2]:
        w = np.exp(-((X[:, 0] - center)/width)**2)
        local = LinearRegression().fit(X, y, sample_weight=w)
        print(center, width, local.coef_[0], local.predict([[center]])[0])
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "lime-quiz",
  "title": "LIME · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "lime-1",
      "type": "multiple-choice",
      "question": "Which samples receive the most weight?",
      "options": [
        "Those closest to the chosen center",
        "Those with the largest outputs"
      ],
      "correctAnswer": 0,
      "explanation": "The example assigns weights by distance from the center."
    },
    {
      "id": "lime-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Center” to 0. Which value do you get for “Local slope” (rounded)?",
      "options": [
        "-2.8007",
        "0"
      ],
      "correctAnswer": 1,
      "explanation": "At 0 the calculation gives 0. The bars read at −2 = 0.018316, at −1 = 0.36788, at 0 = 1, at 1 = 0.36788, at 2 = 0.018316."
    },
    {
      "id": "lime-case",
      "type": "multiple-choice",
      "question": "The local line misses the original model at the case being explained. Which check matters first?",
      "options": [
        "The global training row count alone",
        "Local prediction fidelity"
      ],
      "correctAnswer": 1,
      "explanation": "An explanation that fails at the selected case is unreliable there."
    }
  ]
}
\`\`\`

## Summary

LIME fits a simple approximation around one case. Move the center and the local explanation can change even when the original model stays fixed.

## Glossary

- **Surrogate** — A simpler model fitted to reproduce another model’s outputs.

## References

[christophm.github.io · LIME and Local Surrogate Models](https://christophm.github.io/interpretable-ml-book/lime.html)

## Related Concepts

Compare the local slope with [SHAP contributions](/topic/shap-article) for a single prediction. To follow a feature across many values, try [ICE plots](/topic/partial-dependence-article).
`;export{e as default};
