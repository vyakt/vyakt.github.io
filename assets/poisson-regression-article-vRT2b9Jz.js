const e=`---
id: poisson-regression-article
title: "Poisson Regression"
description: "How does doubling exposure affect a count forecast?"
searchDescription: "Compare call counts across shifts of different lengths. Calculate expected calls with Poisson regression and see how exposure affects the forecast."
heroImage: /images/lessons/poisson-regression.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - supervised-learning
timeline:
  - year: 1922
    title: A theory of estimation
    description: Ronald Fisher
  - year: 1972
    title: Generalized linear models
    description: John Nelder and Robert Wedderburn
---

# Poisson Regression

## Prerequisites

[Linear Regression: The Line That Started It All](/topic/linear-regression-article)

## Evolution

### 1922: A theory of estimation

Fisher organized a theory of estimation around the likelihood of the observed sample. The data stay fixed while different parameter values compete to explain them.

### 1972: Generalized linear models

A link function connected the expected response to a linear predictor. Count and binary outcomes could share a fitting framework while keeping distinct probability models.

## Intuition

A three-hour shift received more calls than a one-hour shift. Before you blame the staffing pattern, account for how long the phones were open. Rates describe activity per unit time. Counts accumulate over the shift.

\`\`\`learninglab
{"kind":"experiment","scene":"poisson-regression","control":"Extra technicians","output":"Expected calls in three hours","labels":["One hour","Three hours"],"rows":[[0,2,6,6],[1,2.5,7.5,7.5],[2,3.125,9.375,9.375],[3,3.90625,11.71875,11.71875],[4,4.8828125,14.6484375,14.6484375],[5,6.10351562,18.3105469,18.3105469],[6,7.62939453,22.8881836,22.8881836]]}
\`\`\`

### How does doubling exposure affect a count forecast?

A repair shop expects two calls per hour at baseline.

Each additional technician on duty marks a busier shift with a fitted rate ratio of 1.25. Compare one hour and three hours of exposure.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Extra technicians","output":"Expected calls in three hours","rows":[[0,6],[1,7.5],[2,9.375],[3,11.71875],[4,14.6484375],[5,18.3105469],[6,22.8881836]],"calculation":"Expected count = 3 × 2 × 1.25 raised to {x} ≈ {y}."}
\`\`\`

### Turn a rate into a count

A Poisson model describes a nonnegative integer count with mean μ. The model can predict 7.5 calls even though no individual shift receives half a call.

Start with log rate = log 2 + x log 1.25. Exponentiating gives 2 times 1.25 raised to the number of extra technicians. At two extra technicians the rate is 3.125 per hour.

For a three-hour shift multiply by three to get 9.375. In the log equation this amounts to adding log 3 with a fixed coefficient of one. That term is called an exposure offset.

The exposure t must be positive. The intercept β₀ is the log rate at zero extra technicians. Exponentiating β₁ gives the rate ratio for one additional technician.

$$\\log E[Y\\mid x,t]=\\log t+\\beta_0+\\beta_1x$$

## In Practice

### Poisson regression in practice

Use a log exposure offset for unequal periods. Compare fitted counts with observed totals in bins of predicted rate.

### Where it can go wrong

The Poisson model ties conditional variance to the mean. Excess variability can call for a negative binomial model. Staffing here reflects demand and need not cause calls.

## Implementation

### Reproduce the chart

The input is **extra technicians**. Each line prints the input, the measurements (One hour, Three hours) and the result (expected calls in three hours).

\`\`\`python
def experiment(x):
    rate = 2 * 1.25 ** x
    bars = [rate, 3 * rate]
    result = bars[1]
    return bars, result

for x in [0, 1, 2, 3, 4, 5, 6]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The code uses equal exposure for every row. With unequal exposures, fit rates using exposure as the sample weight, then multiply predictions by future exposure. Check for extra variability within groups with similar predicted rates.

\`\`\`python
from sklearn.linear_model import PoissonRegressor
X = [[1], [2], [3], [4], [5], [6]]
y = [1, 3, 2, 4, 7, 9]
model = PoissonRegressor(alpha=0.1).fit(X, y)
print(model.predict([[3.5], [8]]))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "poisson-regression-quiz",
  "title": "Poisson regression · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "poisson-regression-1",
      "type": "multiple-choice",
      "question": "If exposure doubles at a fixed rate, what happens to the expected count?",
      "options": [
        "It doubles",
        "It rises by one"
      ],
      "correctAnswer": 0,
      "explanation": "Expected count equals rate times exposure."
    },
    {
      "id": "poisson-regression-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Extra technicians” to 3. Which value do you get for “Expected calls in three hours” (rounded)?",
      "options": [
        "6",
        "11.719"
      ],
      "correctAnswer": 1,
      "explanation": "At 3 the calculation gives 11.719. The bars read one hour = 3.9062, three hours = 11.719."
    },
    {
      "id": "poisson-regression-case",
      "type": "multiple-choice",
      "question": "At a fixed hourly rate, what happens when the observation window doubles?",
      "options": [
        "The expected rate doubles",
        "The expected count doubles"
      ],
      "correctAnswer": 1,
      "explanation": "The count equals the rate multiplied by exposure."
    }
  ]
}
\`\`\`

## Summary

The log link turns each unit increase in a feature into a multiplier on the expected count. A coefficient of 0.69 roughly doubles that expectation.

## Glossary

- **Offset** — A known contribution to the linear predictor with coefficient fixed at one.

## References

[scikit-learn.org · Poisson Regression](https://scikit-learn.org/stable/modules/linear_model.html)

## Related Concepts

Estimate a rate with [maximum likelihood](/topic/maximum-likelihood-article). If a predictor has a curved effect on demand, explore [generalized additive models](/topic/additive-models-article).
`;export{e as default};
