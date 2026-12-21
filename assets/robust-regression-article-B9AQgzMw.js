const e=`---
id: robust-regression-article
title: "Robust and Quantile Regression"
description: One unusually long commute changes the average. Should it change your prediction by as much?
searchDescription: "Compare Huber loss with squared error as a delay grows. Learn how robust regression limits extreme errors and how quantile regression targets a percentile."
heroImage: /images/lessons/robust-regression.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - linear_model
timeline:
  - year: 1964
    title: Robust estimation
    description: Peter Huber
  - year: 1978
    title: Regression quantiles
    description: Koenker and Bassett
---

# Robust and Quantile Regression

## Prerequisites

[Linear Regression](/topic/linear-regression-article) · [Loss Functions](/topic/loss-functions-article)

## Evolution

### 1964: Robust estimation

Huber proposed an estimator that limits how strongly a large error can pull the fit.

### 1978: Regression quantiles

Quantile regression extended the idea of a sample percentile to predictions that depend on the input features.

## Intuition

\`\`\`learninglab
{"kind":"huber"}
\`\`\`

### How much influence should a bad reading have?

Move the residual from 1 to 2. The Huber loss rises from 0.5 to 2. Now try 7 and 8. Every extra unit of error beyond the cutoff adds the same amount.

For a cutoff of 2, small residuals cost half their square. A residual of 8 costs 14. A pure half-squared loss would charge 32.

Huber regression helps when a few large response errors dominate the fit. If the real question is how much time to allow for a trip, choose the percentile you want to predict.

## Mathematics

\`\`\`learninglab
{"kind":"quantile"}
\`\`\`

### Why predict a percentile?

Our trips took 20, 22, 24, 26 and 58 minutes. Suppose each minute late costs nine times as much as each minute early. We can give them weights 0.9 and 0.1.

Let $u=y-\\hat y$. Positive $u$ means the trip took longer than expected. The **pinball loss** at quantile $q$ is

$$L_q(u)=\\max(qu,(q-1)u).$$

Allow 26 minutes. The last trip costs $0.9(58-26)=28.8$. The early arrivals cost $0.1(6+4+2)=1.2$. Total loss is 30.

Allow 58 minutes and the total drops to 14. The sample’s 90th percentile under this loss is 58. Five trips are a weak basis for a real schedule.

### What one reading does to a fitted location

The five trip times sum to 150. Their mean is 30 and median is 24. Replace the 58-minute ride with 158. The mean jumps to 50 while the middle observation stays at 24.

Huber loss uses a quadratic close to zero and a straight line outside a chosen threshold. At threshold 5, residuals of 34 and 134 exert the same capped slope of 5 in magnitude.

RANSAC handles unusual observations differently. It fits small random subsets and checks how many observations agree within a tolerance. The largest consistent group can represent a different route from the one you meant to model.

## In Practice

### Choose the target first

If typical error matters, compare median regression using [absolute error](/topic/loss-functions-article). For planning capacity, fit an upper quantile and check how often new outcomes fall below it. Use pinball loss to compare forecasts at the same quantile.

Huber loss limits the effect of a large residual. A remote input can still exert considerable leverage. Plot the input values and investigate sensor failures before changing the loss.

Separate quantile fits may cross. Check the order of predicted percentiles across the input range.

### Keep the rare trips in evaluation

Report ordinary-day error and delay-day error separately. A fit that ignores unusual delays may be useful for a typical schedule but poor for a service guarantee. Check whether the desired percentile has enough examples in the tail.

Before choosing a loss, compare [MAE and RMSE](/topic/regression-metrics-article) on the same delays. Which score changes more when one trip takes an extra hour?

## Implementation

### Compare fits after a sensor failure

\`\`\`python
import numpy as np
from sklearn.linear_model import LinearRegression, HuberRegressor, QuantileRegressor
rng = np.random.default_rng(12)
X = np.arange(50)[:, None]
y = 5 + 2*X[:, 0] + rng.normal(size=50)
y[-3:] += 30
for model in [LinearRegression(), HuberRegressor(),
              QuantileRegressor(quantile=0.5, alpha=0, solver="highs"),
              QuantileRegressor(quantile=0.9, alpha=0, solver="highs")]:
    model.fit(X, y)
    print(model, model.coef_[0], model.predict([[40]])[0])
\`\`\`

Remove the line that adds 30. Which slope changes the most? The library’s Huber estimator also fits a scale, so its cutoff is relative to that scale.

## Test Yourself

\`\`\`quiz
{
  "id": "robust-regression-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "robust-regression-0",
      "type": "multiple-choice",
      "question": "What does the chart charge for a residual of 8 at cutoff 2?",
      "options": [
        "32",
        "8",
        "14"
      ],
      "correctAnswer": 2,
      "explanation": "Above the cutoff the loss is twice the absolute error minus two."
    },
    {
      "id": "robust-regression-1",
      "type": "multiple-choice",
      "question": "Which quantile gives equal cost to early and late minutes?",
      "options": [
        "0.5",
        "0.9",
        "0.1"
      ],
      "correctAnswer": 0,
      "explanation": "At the median both weights are one half."
    },
    {
      "id": "robust-regression-2",
      "type": "multiple-choice",
      "question": "How would you check a 90th percentile forecast?",
      "options": [
        "Maximize training accuracy",
        "Measure held-out coverage and pinball loss",
        "Check only the mean forecast"
      ],
      "correctAnswer": 1,
      "explanation": "Coverage checks the fraction below the forecast. Pinball loss also measures the size of misses."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Huber regression limits the effect of extreme residuals. Quantile regression uses asymmetric costs to estimate a chosen conditional percentile.

## Glossary

- **Residual**. An observation minus its prediction.
- **Quantile**. A value at a chosen cumulative probability.
- **Coverage**. The fraction of observations at or below a forecast.

## References

[Scikit-learn guide to Robust and Quantile Regression](https://scikit-learn.org/stable/modules/linear_model.html)

## Related Concepts

Identify unusually long trips with [outlier checks](/topic/outliers-article). If small errors have no cost at all, examine the tolerance band in [support vector regression](/topic/svr-article).
`;export{e as default};
