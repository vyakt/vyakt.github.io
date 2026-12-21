const e=`---
id: additive-models-article
title: "Generalized Additive Models (GAMs)"
description: "Can a model show how both heat and cold affect demand?"
searchDescription: "Explore a generalized additive model for store orders. Change the temperature and see how separate curves capture demand for heaters and fans."
heroImage: /images/lessons/additive-models.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - supervised-learning
timeline:
  - year: 1972
    title: Generalized linear models
    description: John Nelder and Robert Wedderburn
  - year: 1986
    title: Generalized additive models
    description: Trevor Hastie and Robert Tibshirani
---

# Generalized Additive Models (GAMs)

## Prerequisites

[Polynomial Regression](/topic/polynomial-regression-article)

## Evolution

### 1972: Generalized linear models

A link function connected the expected response to a linear predictor. Count and binary outcomes could share a fitting framework while keeping distinct probability models.

### 1986: Generalized additive models

Hastie and Tibshirani replaced individual linear terms with smooth functions. A response could bend with temperature while retaining a separate, readable effect for another predictor.

[Trevor Hastie and Robert Tibshirani](https://web.stanford.edu/~hastie/TALKS/gam_tibs.pdf)

## Intuition

A straight trend in temperature can miss a store that sells heaters in winter and fans in summer. A smooth curve can rise at both ends. Keeping a separate curve for each feature makes individual contributions easy to read.

\`\`\`learninglab
{"kind":"experiment","scene":"additive-models","control":"Temperature","output":"Weekend orders","labels":["Baseline","Weekend","Temperature"],"rows":[[5,40,8,18,66],[10,40,8,8,56],[15,40,8,2,50],[20,40,8,0,48],[25,40,8,2,50],[30,40,8,8,56],[35,40,8,18,66]]}
\`\`\`

### Can a model show how both heat and cold affect demand?

A store starts at 40 orders. A weekend adds 8. Temperature contributes a U-shaped effect around 20 degrees. Move the thermometer to read each contribution.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Temperature","output":"Weekend orders","rows":[[5,66],[10,56],[15,50],[20,48],[25,50],[30,56],[35,66]],"calculation":"Weekend forecast = 48 + 0.08 × ({x} − 20)² = {y}."}
\`\`\`

### Build the forecast in pieces

At 20 degrees the temperature term is zero. Add the weekend contribution of 8 to the baseline of 40. That gives 48 orders.

At 10 degrees the difference from 20 is −10. Squaring and multiplying by 0.08 gives another 8. At 30 degrees you get the same 8. Both weekend forecasts are 56.

A fitted model can build the temperature curve from overlapping smooth basis functions. Each basis function supplies a column. Fitting their coefficients determines how the curve bends between knots.

Each function f describes a single predictor. The link g puts the expected outcome on the scale where those contributions add. Our example uses the identity link.

$$g(E[Y\\mid X])=\\beta_0+\\sum_j f_j(x_j)$$

## In Practice

### GAMs in practice

Fit spline bases with a roughness penalty. Plot each centered effect and check that the training data cover both ends of the curve.

### Where it can go wrong

An additive model gives weekends the same lift at every temperature. Add an interaction surface if the weekend effect changes with weather.

## Implementation

### Reproduce the chart

The input is **temperature**. Each line prints the input, the measurements (Baseline, Weekend, Temperature) and the result (weekend orders).

\`\`\`python
def experiment(x):
    bars = [40, 8, 0.08 * (x - 20) ** 2]
    result = sum(bars)
    return bars, result

for x in [5, 10, 15, 20, 25, 30, 35]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The dataset shows one smooth component fitted with splines and ridge regression. Vary the knot count and compare interpolation with extrapolation. With more columns, build a separate basis for each smooth input.

\`\`\`python
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
X = [[1], [2], [3], [4], [5], [6]]
y = [1, 3, 2, 4, 7, 9]
model = make_pipeline(SplineTransformer(n_knots=3), Ridge()).fit(X, y)
print(model.predict([[3.5], [8]]))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "additive-models-quiz",
  "title": "GAMs · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "additive-models-1",
      "type": "multiple-choice",
      "question": "How much does a 25-degree weekend add over the baseline?",
      "options": [
        "8",
        "10"
      ],
      "correctAnswer": 1,
      "explanation": "The weekend adds 8 and the temperature adds 2."
    },
    {
      "id": "additive-models-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Temperature” to 20. Which value do you get for “Weekend orders” (rounded)?",
      "options": [
        "48",
        "66"
      ],
      "correctAnswer": 0,
      "explanation": "At 20 the calculation gives 48. The bars read baseline = 40, weekend = 8, temperature = 0."
    },
    {
      "id": "additive-models-case",
      "type": "multiple-choice",
      "question": "A heatwave adds orders only on weekends. What should you consider adding?",
      "options": [
        "A larger constant baseline",
        "A temperature and weekend interaction"
      ],
      "correctAnswer": 1,
      "explanation": "An interaction allows the temperature curve to differ between weekdays and weekends."
    }
  ]
}
\`\`\`

## Summary

An additive model fits one curve per input and sums the contributions. If hot weather matters more on weekends, the model needs an interaction to express that difference.

## Glossary

- **Smooth term** — A fitted function that lets the effect of one feature bend.

## References

[pygam.readthedocs.io · Generalized Additive Models (GAMs)](https://pygam.readthedocs.io/en/latest/notebooks/tour_of_pygam.html)

## Related Concepts

A [polynomial regression](/topic/polynomial-regression-article) can also fit a bend. To see whether the temperature effect differs between stores, compare [individual prediction curves](/topic/partial-dependence-article).
`;export{e as default};
