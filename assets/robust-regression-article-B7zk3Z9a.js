const e=`---
id: robust-regression-article
title: "Robust and Quantile Regression"
description: "A driver records a 58-minute journey. The dispatcher wonders whether the keypad added a digit or the road really was blocked."
searchDescription: "Compare a recording error with a genuine long trip. Calculate Huber and pinball losses, then fit a median and an upper quantile for the same journey times."
heroImage: /images/lessons/robust-regression.svg
duration: 25
difficulty: intermediate
tags:
  - machine-learning
  - supervised-learning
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

You need a mean and a median. We will fit one time to repeated journeys before adding other predictors.

## Evolution

### 1964: Robust estimation

Huber proposed an estimator that limits how strongly a large error can pull the fit.

### 1978: Regression quantiles

Quantile regression extended the idea of a sample percentile to predictions that depend on the input features.

## Intuition

### Introduction

A dispatcher looks at the last five journeys to a hotel. The driver recorded 20, 22, 24, 26 and 58 minutes. The usual booking slot lasts half an hour.

The last trip has a note beside it. The road was closed near the hotel. A colleague remembers seeing 158 minutes on the driver’s screen. The team needs to check the original record.

Meanwhile the dispatcher has two jobs. The booking page needs a typical journey time. The hotel also wants an allowance long enough to cover most delays.

### Mean and median

Move the last reading from 58 to 158. The driver has made the same first four trips. Watch what changes in the estimates for the next one.

\`\`\`learninglab
{"kind": "evaluation", "scene": "robust", "mode": "record", "title": "Effect of an outlier", "reading": "At 58 the mean is 30, the median is 24 and the Huber estimate with a five-minute cutoff is 24.25. At 158 the mean rises to 50. The other two estimates stay put."}
\`\`\`

The mean takes all the minutes from the log and divides by five. Adding 100 minutes to one entry therefore adds 20 minutes to the estimate.

The median asks for the middle entry after sorting. The disputed trip remains the longest in both versions. The middle journey still takes 24 minutes.

The third estimate sits close to the median. It uses the size of a small miss, but limits how much one very large miss can pull the estimate. We will see how that limit works.

### Outliers and recording errors

A mistyped duration is a measurement problem. A road closure is a real event. Both can put a point far from the rest of the data, but the dispatcher should handle them differently.

If the record is wrong, correct it from the original timestamps. If the closure was real, the hotel may care about that journey more than any other. Keep it in the record when assessing the promise made to the hotel.

## Mathematics

### Squared loss

Let $u=y-\\hat y$ denote actual time minus the allowance. A positive value means the trip ran late. For the moment, suppose early and late errors of the same size have the same cost.

A squared loss of $u^2/2$ assigns a cost of two to a two-minute miss and 32 to an eight-minute miss. The factor of one half simplifies its derivative and leaves the minimising estimate unchanged.

\`\`\`learninglab
{"kind": "evaluation", "scene": "robust", "mode": "huber", "title": "Squared and Huber losses", "reading": "With a cutoff of two minutes, Huber loss at eight is 14. Half the squared loss is 32. Increasing the miss from seven to eight adds two to the Huber loss."}
\`\`\`

The green curve keeps bending upward. The orange curve follows it until the miss reaches two minutes. From there the orange curve follows a straight line. This is **Huber loss**.

### Huber loss

Call the cutoff $\\delta$. For a miss no larger than $\\delta$ in magnitude, use half the square. At the boundary the loss is $\\delta^2/2$. Every additional minute contributes $\\delta$.

$$L_\\delta(u)=\\begin{cases}\\frac12u^2 & |u|\\leq\\delta\\\\ \\frac12\\delta^2+\\delta(|u|-\\delta) & |u|>\\delta\\end{cases}$$

For the chart’s cutoff of two, an eight-minute miss costs $2+2(8-2)=14$. The two parts meet at the same value and slope. That makes a smooth transition between the two treatments.

### Huber estimation

Return to the five trips in the first animation. That fit uses a cutoff of five minutes. Imagine increasing the proposed time slightly. A late trip pulls the estimate up. An early trip pulls it down.

For squared loss the signed pull is the residual $u$. For Huber loss it is the residual clipped to the interval from $-\\delta$ to $\\delta$. At the best constant estimate the signed pulls balance.

Try allowing 24 minutes. The residuals for the log ending in 58 are $-4,-2,0,2,34$. After clipping they add up to $-4-2+0+2+5=1$. The estimate should move up a little.

Near 24 the first four residuals are inside the cutoff. The last contributes a fixed five. Write $m$ for the proposed time and solve the balance equation.

$$(20-m)+(22-m)+(24-m)+(26-m)+5=0$$

The result is $m=97/4=24.25$ minutes. The largest absolute residual among the first four is 4.25. The last residual exceeds five. Those checks confirm that we used the correct part of the loss for every journey.

Replacing 58 with 158 leaves the final pull at five. The loss on that journey still grows. Its influence on this constant fit has stopped growing.

### Robust regression

So far every trip received the same estimate. A regression model can instead use distance, time of day or route features to give each trip its own prediction. Fit the coefficients by minimising the sum of the Huber losses.

A large residual then has a limited contribution to the slope of the loss with respect to its prediction. A very unusual input can still exert substantial leverage on a coefficient. Inspect both the features and the recorded times.

## In Practice

### Asymmetric costs

Suppose the driver costs the hotel nine times as much per minute late as per minute early. Divide both costs by ten to make the weights 0.9 and 0.1. Multiplying all costs by the same positive number leaves the choice unchanged.

Set the last reading back to 58. The next animation uses that confirmed log. Move the allowance from 26 to 58 minutes. Which trip contributes most at the start? Which trips contribute at the end?

\`\`\`learninglab
{"kind": "evaluation", "scene": "robust", "mode": "allowance", "title": "Quantile loss", "reading": "At 26 minutes the 90th-quantile loss totals 30. At 58 it totals 14. At the median setting, the lowest loss occurs at 24 minutes."}
\`\`\`

At 26 minutes the last trip runs late by 32 minutes. It costs $0.9\\times32=28.8$. The first three trips arrive six, four and two minutes early. They contribute $0.1\\times12=1.2$. Total cost is 30.

At 58 minutes the last trip arrives exactly on time. The others are 38, 36, 34 and 32 minutes early. Their total cost is 14.

### Pinball loss

Write $q$ for the weight given to a minute late. The other side receives weight $1-q$. The resulting penalty is called **pinball loss**.

$$L_q(u)=\\begin{cases}qu & u\\ge0\\\\ (1-q)(-u) & u<0\\end{cases}$$

At $q=0.5$ the two sides have equal weight. The total is half the sum of absolute errors, and a median minimises it. At $q=0.9$ the fitted constant is a 90th percentile under this loss.

Consider raising the allowance by one minute while it lies between 26 and 58. The four early journeys together cost 0.4 more. The late journey costs 0.9 less. The total falls by 0.5 per minute until the allowance reaches 58.

Beyond 58 every journey is early. Any further increase costs more. This is why the best allowance lands exactly at the longest observation in this small sample. An interpolated percentile from a spreadsheet can give a different value.

### Quantile coverage

A sample of five trips cannot establish that 90% of future trips will arrive within 58 minutes. Measure coverage on new trips. Report how often they run over and how long the overruns are.

With many routes, a quantile regression can estimate a different allowance at each distance. Check coverage by route as well as across the fleet. Independently fitted upper and lower quantiles can cross, so inspect their order.

The dispatcher can now use separate estimates for separate jobs. The booking page may show a typical duration. The hotel can plan with a longer allowance and an explicit cost for a late arrival.

## Implementation

### Fitting a constant

Run the blocks in order. The first function searches for the constant that balances the clipped residuals. The cutoff is in minutes.

\`\`\`python
from statistics import mean, median

times = [20, 22, 24, 26, 58]

def typical(values, delta=5):
    lo, hi = min(values), max(values)
    for _ in range(60):
        m = (lo+hi)/2
        pull = sum(max(-delta, min(delta, y-m)) for y in values)
        if pull > 0:
            lo = m
        else:
            hi = m
    return (lo+hi)/2

for log in [times, times[:-1]+[158]]:
    print(mean(log), median(log), typical(log))
\`\`\`

A fitted model that estimates its own residual scale can use a different cutoff convention. The explicit calculation here matches the fixed five-minute rule in the chart.

### Loss calculations

Compute a single Huber loss and search all whole-minute allowances. The quantile calculation returns the total over the five journeys.

\`\`\`python
def huber(u, delta):
    a = abs(u)
    if a <= delta:
        return a*a/2
    return delta*(a-delta/2)

def cost(m, q):
    return sum(max(q*(y-m), (q-1)*(y-m)) for y in times)

print(huber(8, 2))
for q in [0.5, 0.9]:
    best = min(range(20, 61), key=lambda m: cost(m, q))
    print(q, best, cost(best, q))
print(cost(26, 0.9), cost(58, 0.9))
\`\`\`

### Quantile regression in Python

Use a constant feature with no additional intercept. Its coefficient is the fitted time. Set the penalty to zero so that we are solving the same problem as the animation.

\`\`\`python
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_pinball_loss
from math import isclose

X = [[1]]*len(times)
for q in [0.5, 0.9]:
    model = QuantileRegressor(quantile=q, alpha=0, fit_intercept=False,
                              solver="highs").fit(X, times)
    m = model.coef_[0]
    average = mean_pinball_loss(times, model.predict(X), alpha=q)
    assert isclose(average*len(times), cost(m, q))
    print(q, m, average)
\`\`\`

The library reports a mean loss. The animation reports the sum. Multiply the library result by five to compare the two.

## Test Yourself

\`\`\`quiz
{
  "id": "robust-regression-quiz",
  "title": "Robust and Quantile Regression",
  "passingScore": 75,
  "questions": [
    {
      "id": "robust-regression-1",
      "type": "multiple-choice",
      "question": "The last reading changes from 58 to 158. How much does the mean change?",
      "options": [
        "100 minutes",
        "20 minutes",
        "Zero"
      ],
      "correctAnswer": 1,
      "explanation": "The extra 100 minutes are shared across five records."
    },
    {
      "id": "robust-regression-2",
      "type": "multiple-choice",
      "question": "Which trip determines the sample median here?",
      "options": [
        "The 24-minute trip",
        "The 58-minute trip",
        "The 26-minute trip"
      ],
      "correctAnswer": 0,
      "explanation": "The third ordered observation is the middle of five."
    },
    {
      "id": "robust-regression-3",
      "type": "multiple-choice",
      "question": "What is Huber loss at an error of eight with a cutoff of two?",
      "options": [
        "32",
        "Eight",
        "14"
      ],
      "correctAnswer": 2,
      "explanation": "The curved part contributes two and the linear part contributes twelve."
    },
    {
      "id": "robust-regression-4",
      "type": "multiple-choice",
      "question": "What stays fixed for a very large positive Huber residual?",
      "options": [
        "Its loss",
        "Its pull on the constant estimate",
        "Its recorded duration"
      ],
      "correctAnswer": 1,
      "explanation": "Past the cutoff the slope stays fixed while the loss grows."
    },
    {
      "id": "robust-regression-5",
      "type": "multiple-choice",
      "question": "Why keep a confirmed road closure in the test log?",
      "options": [
        "It can affect the promise to the hotel",
        "It must be an error",
        "Every long trip is typical"
      ],
      "correctAnswer": 0,
      "explanation": "A genuine rare delay is part of the service being evaluated."
    },
    {
      "id": "robust-regression-6",
      "type": "multiple-choice",
      "question": "Which late-to-early cost ratio corresponds to q equal to 0.9?",
      "options": [
        "One to nine",
        "Equal weights",
        "Nine to one"
      ],
      "correctAnswer": 2,
      "explanation": "Divide 0.9 by 0.1."
    },
    {
      "id": "robust-regression-7",
      "type": "multiple-choice",
      "question": "What minimises pinball loss at q equal to 0.5?",
      "options": [
        "Always the mean",
        "A median",
        "Always the largest time"
      ],
      "correctAnswer": 1,
      "explanation": "Both sides cost half the absolute error."
    },
    {
      "id": "robust-regression-8",
      "type": "multiple-choice",
      "question": "Does the fitted 58-minute allowance guarantee future coverage?",
      "options": [
        "No, check fresh journeys",
        "Yes, by definition",
        "Only if the mean is 30"
      ],
      "correctAnswer": 0,
      "explanation": "The same five observations selected the allowance."
    }
  ]
}
\`\`\`

## Summary

A disputed record calls for investigation. Huber loss limits the pull of a large residual on a typical estimate.

Quantile loss lets the dispatcher put different prices on early and late arrivals. Test the resulting promise on fresh journeys.

## Glossary

- **Residual** is the actual time minus the predicted time here.
- **Huber loss** changes from a squared penalty to a linear one at a cutoff.
- **Quantile** describes a position in an ordered distribution.
- **Pinball loss** weights the two directions of error differently.
- **Coverage** is the fraction of trips within the stated allowance.

## References

- [Scikit-learn guide to robust regression](https://scikit-learn.org/stable/modules/linear_model.html#robustness-regression-outliers-and-modeling-errors)
- [Quantile regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html)

## Related Concepts

Investigate unusual journeys with [outlier checks](/topic/outliers-article). Compare the penalty with the tolerance band in [support vector regression](/topic/svr-article).
`;export{e as default};
