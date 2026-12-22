const e=`---
id: regression-metrics-article
title: "Regression Metrics: MAE, MSE, RMSE, R² and MAPE"
description: "How much should one large error matter?"
searchDescription: "Change one large travel-time error and compare MAE, MSE, RMSE, R² and MAPE. See which regression metrics stay in minutes and which reward different fits."
heroImage: /images/lessons/regression-metrics.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1805
    title: Least squares in print
    description: Adrien-Marie Legendre
  - year: 1809
    title: A model of measurement error
    description: Carl Friedrich Gauss
---

# Regression Metrics: MAE, MSE, RMSE, R² and MAPE

## Prerequisites

[Loss Functions: What Counts as a Mistake?](/topic/loss-functions-article)

## Evolution

### 1805: Least squares in print

Legendre published a method for reconciling inconsistent measurements. Squaring each discrepancy prevented positive and negative errors from cancelling when choosing a fit.

### 1809: A model of measurement error

Gauss connected a bell-shaped model of errors with least squares. Under independent errors with a shared normal distribution centered at zero, the most likely fit minimizes squared discrepancies.

## Intuition

Two route planners have different weaknesses. One is always a few minutes late. The other is usually right and occasionally very wrong. The error measure determines which planner you would choose.

\`\`\`learninglab
{"kind":"experiment","scene":"regression-metrics","control":"Final forecast","output":"RMSE in minutes","labels":["MAE","RMSE"],"rows":[[15,5.66666667,8.6986589,8.6986589],[20,4,5.83095189,5.83095189],[25,2.33333333,3,3],[28,1.33333333,1.41421356,1.41421356],[29,1,1,1],[30,0.666666667,0.816496581,0.816496581],[31,1,1,1],[32,1.33333333,1.41421356,1.41421356],[35,2.33333333,3,3],[40,4,5.83095189,5.83095189],[45,5.66666667,8.6986589,8.6986589]]}
\`\`\`

### How much should one large error matter?

Actual travel times are 10, 20 and 30 minutes. Forecasts are 11, 19 and a final time you control. Both bars are measured in minutes.

Set the last forecast to 40 minutes. Absolute misses are 1, 1 and 10, so MAE is 4 minutes. RMSE is the square root of (1 + 1 + 100)/3, about 5.83 minutes. Which number better reflects the cost of missing a train?

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Final forecast","output":"RMSE in minutes","rows":[[15,8.6986589],[20,5.83095189],[25,3],[28,1.41421356],[29,1],[30,0.816496581],[31,1],[32,1.41421356],[35,3],[40,5.83095189],[45,8.6986589]],"calculation":"RMSE = √((2 + ({x} − 30)²) / 3) ≈ {y} minutes."}
\`\`\`

### Compare the same three misses

Set the final forecast to 40. The errors are 1, −1 and 10. Signed errors can cancel. Taking absolute values gives an average of 12/3 = 4 minutes.

Squaring instead gives 1 + 1 + 100 = 102. Divide by three and take the square root. RMSE is √34, or 5.83 minutes. The last ride supplies nearly all the [squared error](/topic/loss-functions-article).

The actual times have mean 20 and total squared deviation 200. Relative to that constant prediction the model explains 1 − 102/200 = 0.49 of the variation. On new data this score can fall below zero.

Each e is a prediction minus its observation. All three scores average over n predictions. For MSE the units are squared, so the square root is needed to report minutes again.

$$MAE=\\frac{\\sum|e_i|}{n},\\quad MSE=\\frac{\\sum e_i^2}{n},\\quad RMSE=\\sqrt{MSE}$$

## In Practice

### Regression scores in practice

R² compares squared errors with predicting the observed mean.

Here it is 1 − 102/200 = 0.49. MAPE averages absolute errors divided by absolute actuals. Here the three percentages are 10%, 5% and about 33.3%.

### Where it can go wrong

MAPE is undefined at zero actuals. R² can be negative on new data. Compare against a practical baseline in the units people use.

## Implementation

### Reproduce the chart

The input is **final forecast**. Each line prints the input, the measurements (MAE, RMSE) and the result (rmse in minutes).

\`\`\`python
from math import e, sqrt

def experiment(x):
    errors = [1, -1, x - 30]
    mse = sum((e * e for e in errors)) / 3
    bars = [sum(map(abs, errors)) / 3, sqrt(mse)]
    result = bars[1]
    return bars, result

for x in [15, 20, 25, 28, 29, 30, 31, 32, 35, 40, 45]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The two forecasts in the second example reverse their ranking under MAE and RMSE. Write down the cost of one nine-minute delay and compare it with four three-minute delays before choosing a metric.

\`\`\`python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
truth = [10, 20, 30, 40]
for pred in [[13, 23, 33, 43], [10, 20, 30, 49]]:
    print("MAE", mean_absolute_error(truth, pred))
    print("RMSE", mean_squared_error(truth, pred)**0.5)
    print("R squared", r2_score(truth, pred))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "regression-metrics-quiz",
  "title": "Regression scores · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "regression-metrics-1",
      "type": "multiple-choice",
      "question": "Which score has squared units?",
      "options": [
        "MSE",
        "RMSE"
      ],
      "correctAnswer": 0,
      "explanation": "The square root restores the original units."
    },
    {
      "id": "regression-metrics-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Final forecast” to 30. Which value do you get for “RMSE in minutes” (rounded)?",
      "options": [
        "8.6987",
        "0.8165"
      ],
      "correctAnswer": 1,
      "explanation": "At 30 the calculation gives 0.8165. The bars read mae = 0.66667, rmse = 0.8165."
    },
    {
      "id": "regression-metrics-case",
      "type": "multiple-choice",
      "question": "One planner misses by 3 on four trips. Another misses by 9 once and gets three trips right. Which has smaller MAE?",
      "options": [
        "The first planner",
        "The second planner"
      ],
      "correctAnswer": 1,
      "explanation": "The average absolute errors are 2.25 and 3 respectively."
    }
  ]
}
\`\`\`

## Summary

Squaring errors makes RMSE sensitive to occasional large misses. MAE reports the average size of a miss in the original units.

## Glossary

- **Residual magnitude** — The absolute gap between a prediction and its observed target.

## References

[scikit-learn.org · Regression Metrics: MAE, MSE, RMSE, R² and MAPE](https://scikit-learn.org/stable/modules/model_evaluation.html)

## Related Concepts

Choose a [loss function](/topic/loss-functions-article) that reflects the cost of mistakes. Compare the resulting forecasts on [held-out data](/topic/training-test-data-article) to estimate performance on future trips.
`;export{e as default};
