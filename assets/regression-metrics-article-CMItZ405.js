const e=`---
id: regression-metrics-article
title: "Metrics: Regression"
description: "A delivery estimate misses by ten minutes. How much should that trip count when the shop chooses a route planner?"
searchDescription: "Compare delivery forecasts with MAE, MSE, RMSE, R² and MAPE. Move one estimate, check a mean baseline and see how the cost of a delay changes the choice."
heroImage: /images/lessons/regression-metrics.svg
duration: 25
difficulty: intermediate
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

# Metrics: Regression

## Prerequisites

You need averages and squares. We will calculate the scores for three deliveries by hand.

## Evolution

### 1805: Least squares in print

Legendre published a method for reconciling inconsistent measurements. Squaring each discrepancy prevented positive and negative errors from cancelling when choosing a fit.

### 1809: A model of measurement error

Gauss connected a bell-shaped model of errors with least squares. Under independent errors with a shared normal distribution centered at zero, the most likely fit minimizes squared discrepancies.

## Intuition

### Introduction

A bakery sends the same van on a short delivery, a trip across town and a longer run to a hotel. The driver takes 10, 20 and 30 minutes. The dispatcher kept the estimates that two route planners made before the van left.

The bakery wants to put one of those planners on its order page. Customers will use the estimate to decide when to come downstairs.

| Delivery | Actual minutes | Planner A | Planner B |
| --- | ---: | ---: | ---: |
| Local | 10 | 11 | 15 |
| Across town | 20 | 19 | 25 |
| Hotel | 30 | 40 | 35 |

The first customer expects the van a minute after it arrives. The next expects it a minute early. For the hotel, Planner A leaves the receptionist expecting the van ten minutes after the driver gets there.

### Signed error

Choose **Planner A** and move the last estimate to 30. The first two estimates still miss by a minute each. What happens to the mean error?

\`\`\`learninglab
{"kind": "evaluation", "scene": "trips", "mode": "delivery", "title": "Actual and predicted times", "reading": "At a hotel estimate of 30 the errors are +1, −1 and 0. The mean error is zero. The mean absolute error is two thirds of a minute. At 40 the absolute errors sum to 12 minutes."}
\`\`\`

We subtract the actual time from the estimate. A positive error means the estimate was too long. A negative error means the van took longer than promised.

The first two errors cancel. The hotel estimate is exactly right. The average of the three signed errors is zero, although two customers received the wrong time.

The dispatcher might find the direction useful. A planner that usually underestimates the trip keeps people waiting. To measure the size of a typical miss, we need a way to count errors in either direction.

### Absolute error

Put the last estimate back at 40. Ignore the signs for a moment. Planner A misses by one minute, one minute and ten minutes. Those misses add up to 12 minutes across three trips.

Planner B misses by five minutes every time. Its total is 15 minutes. If every minute of error costs the bakery the same amount, choose A.

The hotel has a different arrangement. If the driver and the receiving team miss each other by more than eight minutes, the driver must book a second unloading slot. Which planner would the hotel prefer?

## Mathematics

### Mean absolute error

Let $y_i$ be the actual time and $\\hat y_i$ the estimate for trip $i$. Write $e_i=\\hat y_i-y_i$. The vertical bars around an error tell us to take its magnitude. The sample contains $n$ trips.

$$\\mathrm{MAE}=\\frac{1}{n}\\sum_{i=1}^n |e_i|=\\frac{1+1+10}{3}=4\\text{ minutes}$$

The **mean absolute error** gives each additional minute the same weight. If the last estimate increases from 40 to 41, the total absolute error rises by a minute. The average rises by a third of a minute.

### Mean squared error and RMSE

Now give a larger miss more influence. Select Planner A. Move the last estimate from 30 to 31, then from 40 to 41. Both moves add a minute. Watch the last column of the table.

\`\`\`learninglab
{"kind": "evaluation", "scene": "trips", "mode": "penalty", "title": "Squared errors and R²", "reading": "Moving from zero error to one adds one squared minute. Moving from ten to eleven adds 21. With the last estimate at 40 the sum is 102 and the mean is 34."}
\`\`\`

The first move changes the squared error from zero to one. The second changes it from 100 to 121. A further minute matters more when the estimate is already far away.

The **mean squared error** averages these squares. For A, the hotel alone contributes 100 of the 102 squared minutes.

$$\\mathrm{MSE}=\\frac{1}{n}\\sum_{i=1}^n e_i^2=\\frac{1+1+100}{3}=34\\text{ minutes}^2$$

A dispatcher reads a clock in minutes. Take the square root after averaging to return to those units. The result is the **root mean squared error**.

$$\\mathrm{RMSE}=\\sqrt{\\mathrm{MSE}}=\\sqrt{34}\\approx5.83\\text{ minutes}$$

Taking the square root of each square before averaging would give us MAE again. The order of these operations determines how much influence the ten-minute miss keeps.

### Model comparison

Planner B contributes $25+25+25=75$ squared minutes. Its MSE is 25 and its RMSE is five minutes. The table now gives two answers to the dispatcher’s question.

| Measure | Planner A | Planner B |
| --- | ---: | ---: |
| MAE in minutes | 4 | 5 |
| MSE in squared minutes | 34 | 25 |
| RMSE in minutes | 5.83 | 5 |

MAE favours A. RMSE favours B. MSE and RMSE always rank models in the same order on the same predictions because a square root preserves the order of nonnegative numbers.

For any one planner, RMSE is at least as large as MAE. The difference comes from variation in the sizes of the misses. With B all three sizes are equal, so the two scores coincide.

### Coefficient of determination (R²)

Imagine writing the same estimate on every order. Once the trips are over, the average of 10, 20 and 30 is 20 minutes. Predicting 20 for all of them gives squared errors of 100, zero and 100.

The lower bar in the animation shows that reference total. The upper bar shows the planner’s sum of squared errors, often abbreviated **SSE**.

The coefficient of determination, **R²**, measures the reduction in squared error relative to that reference. Write $\\bar y$ for the mean of the observed times.

$$R^2=1-\\frac{\\sum_i(y_i-\\hat y_i)^2}{\\sum_i(y_i-\\bar y)^2}=1-\\frac{102}{200}=0.49$$

Planner A reduces squared error by 49% relative to this constant. Planner B reduces it by $1-75/200=0.625$. Neither number tells us how many trips arrived on time.

Set the hotel estimate to 45. The model total becomes 227. The reference total stays at 200. The score falls to $1-227/200=-0.135$. The mean would have done better on these trips.

The reference uses the mean of the trips being scored. We only know it after observing the outcomes.

For a real dispatch comparison, also test an estimate the bakery could have issued in advance, such as last week’s typical time for each route.

If every trip takes the same time, the reference error is zero. The fraction above is undefined. Check how your software handles that case before averaging scores across routes.

## In Practice

### Mean absolute percentage error

A one-minute miss is a tenth of a ten-minute trip. The same minute is a twentieth of a twenty-minute trip. The bakery may care about error relative to the time each customer expected to spend waiting.

Divide each absolute error by the magnitude of its actual time. Average the fractions and express the result as a percentage. This is **mean absolute percentage error**.

$$\\mathrm{MAPE}=\\frac{100\\%}{n}\\sum_i\\frac{|y_i-\\hat y_i|}{|y_i|}$$

Planner A gives $(10\\%+5\\%+33.33\\%)/3\\approx16.11\\%$. Each trip gets one vote after we divide by its own duration.

\`\`\`learninglab
{"kind": "evaluation", "scene": "trips", "mode": "percent", "title": "Percentage error near zero", "reading": "Hold the first estimate at 11. An actual duration of one minute gives a 1,000% absolute error on that order. At zero the percentage cannot be calculated. MAE remains available."}
\`\`\`

Move the first trip down to one minute. Keep the estimate at 11. The difference is ten minutes, exactly the size of the hotel miss. Yet the first trip contributes 1,000% and the hotel contributes about 33%.

At zero minutes the customer collected the order at the bakery. There is no duration to divide by. Reporting an enormous number in place of the division can make a month of deliveries look worse because one person walked in.

If collections and deliveries are distinct services, report them separately. If the question concerns minutes lost across both services, an absolute error still has meaning at zero.

### Cost of errors

Return to the original trips. Suppose a minute of error costs ₹10 and a hotel miss greater than eight minutes adds a ₹200 rebooking fee.

Planner A costs $12\\times10+200=320$ rupees. Planner B costs $15\\times10=150$ rupees. The bakery would choose B for this arrangement.

A squared error also favours B here. It does not tell the bakery that the difference is ₹170. If you know the price of a specific mistake, calculate it directly.

### Asymmetric costs

Suppose the bakery mainly wants to avoid making someone wait outside. With our sign convention, a negative error means the van arrived after the estimate. An early arrival has a different consequence.

Report the fraction of late trips and the minutes late alongside the average error.

Compare the planners on the same future routes. Check hotel trips separately if their fees differ. Collect more trips before estimating a monthly budget.

## Implementation

### Regression metrics in Python

Run these blocks in order. The first calculation follows the table. The MAPE result is a percentage. A missing percentage is represented by \`None\`.

\`\`\`python
from math import sqrt
from statistics import mean

actual = [10, 20, 30]
A = [11, 19, 40]
B = [15, 25, 35]

def evaluate(y, estimates):
    errors = [p - t for p, t in zip(estimates, y)]
    squares = [e**2 for e in errors]
    reference = sum((t - mean(y))**2 for t in y)
    return {
        "MAE": mean(abs(e) for e in errors),
        "MSE": mean(squares),
        "RMSE": sqrt(mean(squares)),
        "R2": 1 - sum(squares)/reference if reference else None,
        "MAPE": 100*mean(abs(e/t) for e, t in zip(errors, y))
                if all(y) else None,
    }

for planner in [A, B]:
    print(evaluate(actual, planner))
\`\`\`

### Verification with scikit-learn

For each hotel estimate, compare our result with scikit-learn. The library returns a fraction for MAPE, so multiply by 100 for the percentage shown here.

\`\`\`python
from math import isclose
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics import r2_score, mean_absolute_percentage_error

for last in range(15, 51):
    p = [11, 19, last]
    result = evaluate(actual, p)
    assert isclose(result["MAE"], mean_absolute_error(actual, p))
    assert isclose(result["MSE"], mean_squared_error(actual, p))
    assert isclose(result["R2"], r2_score(actual, p))
    assert isclose(result["MAPE"], 100*mean_absolute_percentage_error(actual, p))

print(evaluate(actual, [11, 19, 45]))
print(evaluate([0, 20, 30], A))
\`\`\`

The first result has a negative R². The second keeps the errors in minutes and leaves the percentage undefined.

### Cost calculation

The hotel is the last entry in each list. Try changing the rebooking fee. At what fee do the two planners cost the same?

\`\`\`python
def cost(estimates, fee):
    misses = [abs(p-t) for p, t in zip(estimates, actual)]
    return 10*sum(misses) + (fee if misses[-1] > 8 else 0)

for fee in [0, 30, 200]:
    print(fee, cost(A, fee), cost(B, fee))
\`\`\`

At ₹30 the fee exactly cancels A’s three-minute advantage. The forecasts stayed fixed throughout the comparison.

## Test Yourself

\`\`\`quiz
{
  "id": "regression-metrics-quiz",
  "title": "Metrics: Regression",
  "passingScore": 75,
  "questions": [
    {
      "id": "regression-metrics-1",
      "type": "multiple-choice",
      "question": "The van takes 20 minutes and the estimate is 19. What is the signed error here?",
      "options": [
        "1 minute",
        "−1 minute",
        "19 minutes"
      ],
      "correctAnswer": 1,
      "explanation": "We subtract actual time from the estimate."
    },
    {
      "id": "regression-metrics-2",
      "type": "multiple-choice",
      "question": "The errors are +1, −1 and zero. What is the MAE?",
      "options": [
        "2/3 minute",
        "Zero",
        "One minute"
      ],
      "correctAnswer": 0,
      "explanation": "Absolute values prevent the first two errors from cancelling."
    },
    {
      "id": "regression-metrics-3",
      "type": "multiple-choice",
      "question": "Planner A has squared errors of 1, 1 and 100. What is RMSE?",
      "options": [
        "34 minutes",
        "4 minutes",
        "√34 minutes"
      ],
      "correctAnswer": 2,
      "explanation": "Average the squares before taking the square root."
    },
    {
      "id": "regression-metrics-4",
      "type": "multiple-choice",
      "question": "Which planner has the smaller MAE on the original trips?",
      "options": [
        "B",
        "A",
        "They tie"
      ],
      "correctAnswer": 1,
      "explanation": "The total absolute errors are 12 and 15."
    },
    {
      "id": "regression-metrics-5",
      "type": "multiple-choice",
      "question": "Which planner has the smaller RMSE?",
      "options": [
        "B",
        "A",
        "They tie"
      ],
      "correctAnswer": 0,
      "explanation": "The squared error totals are 75 for B and 102 for A."
    },
    {
      "id": "regression-metrics-6",
      "type": "multiple-choice",
      "question": "What does an R² of −0.135 mean here?",
      "options": [
        "The estimated times are negative",
        "The model is correct on 13.5% of trips",
        "The mean has less squared error"
      ],
      "correctAnswer": 2,
      "explanation": "The model total exceeds the reference total."
    },
    {
      "id": "regression-metrics-7",
      "type": "multiple-choice",
      "question": "What happens to MAPE for a zero-minute collection?",
      "options": [
        "It becomes zero",
        "It is undefined",
        "It equals the MAE"
      ],
      "correctAnswer": 1,
      "explanation": "The percentage would divide by zero."
    },
    {
      "id": "regression-metrics-8",
      "type": "multiple-choice",
      "question": "A ₹30 hotel fee is added to A. Each minute costs ₹10. Who wins?",
      "options": [
        "They tie",
        "A",
        "B"
      ],
      "correctAnswer": 0,
      "explanation": "The fee exactly offsets A’s three-minute advantage."
    },
    {
      "id": "regression-metrics-9",
      "type": "multiple-choice",
      "question": "Why are MAE and RMSE both five for B?",
      "options": [
        "The mean error is zero",
        "The actual times are equally spaced",
        "All absolute errors are equal"
      ],
      "correctAnswer": 2,
      "explanation": "A constant magnitude is unchanged by squaring, averaging and taking the root."
    }
  ]
}
\`\`\`

## Summary

A signed error retains direction. MAE counts minutes. Squaring gives large misses more influence. RMSE brings that calculation back to minutes. R² compares squared error with a constant reference.

MAPE asks how large the miss is relative to each actual value. Check the denominator. Where the bakery knows its costs, translate the errors into money before choosing a planner.

## Glossary

- **Error** is the estimate minus the actual time in this lesson.
- **MAE** averages the magnitudes of the errors.
- **MSE** averages their squares.
- **RMSE** takes the square root of MSE.
- **R²** measures the reduction in squared error relative to the observed mean.
- **MAPE** averages individual absolute percentage errors.

## References

- [Scikit-learn guide to regression metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics)
- [Mean absolute percentage error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html)

## Related Concepts

Compare the penalties used by [loss functions](/topic/loss-functions-article). Use [held-out data](/topic/training-test-data-article) to measure performance on trips the planner has never seen.
`;export{e as default};
