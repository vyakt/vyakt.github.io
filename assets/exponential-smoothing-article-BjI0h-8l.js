const e=`---
id: exponential-smoothing-article
title: "Exponential Smoothing"
description: "How quickly should a forecast follow a sudden jump?"
searchDescription: "Weekly demand suddenly doubles. Change the smoothing weight to see how quickly a forecast adapts and how much influence older observations retain."
heroImage: /images/lessons/exponential-smoothing.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - time-series
timeline:
  - year: 1959
    title: Forecasting for inventory
    description: Robert Brown
  - year: 1960
    title: Seasonal smoothing
    description: Peter Winters
---

# Exponential Smoothing

## Prerequisites

[Mean, Variance and Standard Deviation](/topic/mean-variance-article)

## Evolution

### 1959: Forecasting for inventory

Brown described exponential smoothing for inventory decisions. A running estimate could respond to recent demand without storing every older observation.

### 1960: Seasonal smoothing

Winters described a forecasting procedure that tracked seasonality alongside level and trend. A repeating peak could be handled separately from a change in the underlying level.

## Intuition

Weekly demand suddenly doubles. A long average will lag behind. Using only the latest week can make a temporary rush look permanent. Exponential smoothing lets you choose how rapidly the old level fades.

\`\`\`learninglab
{"kind":"experiment","scene":"exponential-smoothing","control":"Smoothing weight","output":"Final level","labels":["Day 1","Day 2","Day 3","Day 4"],"rows":[[0,20,20,20,20,20],[0.1,20,20,22,23.8,23.8],[0.2,20,20,24,27.2,27.2],[0.3,20,20,26,30.2,30.2],[0.4,20,20,28,32.8,32.8],[0.5,20,20,30,35,35],[0.6,20,20,32,36.8,36.8],[0.7,20,20,34,38.2,38.2],[0.8,20,20,36,39.2,39.2],[0.9,20,20,38,39.8,39.8],[1,20,20,40,40,40]]}
\`\`\`

### How quickly should a forecast follow a sudden jump?

Start at 20 and observe 20, 20, 40, 40. Change the smoothing weight. The four bars show the level estimate after each observation.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Smoothing weight","output":"Final level","rows":[[0,20],[0.1,23.8],[0.2,27.2],[0.3,30.2],[0.4,32.8],[0.5,35],[0.6,36.8],[0.7,38.2],[0.8,39.2],[0.9,39.8],[1,40]],"calculation":"Final level = 40 − 20 × (1 − {x})² ≈ {y}."}
\`\`\`

### Track the weight of the first forecast

Start at 20. The first two observations are both 20, so neither produces an error. With weight 0.5 the first observation of 40 moves the estimate halfway to 30.

The second 40 moves the estimate halfway again, to 35. Each update multiplies the remaining gap by 1−α. After two updates the original gap of 20 has shrunk to 20(1−α)².

Expand the recurrence one step further. The latest observation has weight α, the preceding one has α(1−α), and the one before that has α(1−α)². This geometric decay gives the method its name.

The level ℓ combines the latest observation y with the previous level. At weight one the new observation takes over. At zero the initial level never changes.

$$\\ell_t=\\alpha y_t+(1-\\alpha)\\ell_{t-1}$$

## In Practice

### Smoothing in practice

Use simple smoothing for a level without persistent trend or seasonality.

Holt adds a trend. Holt–Winters adds a seasonal component. Compare forecasts at the horizon you actually need.

### Where it can go wrong

A large weight follows noise closely. A small one can lag behind a lasting change. Use time-ordered validation to choose it.

## Implementation

### Reproduce the chart

The input is **smoothing weight**. Each line prints the input, the measurements (Day 1, Day 2, Day 3, Day 4) and the result (final level).

\`\`\`python
def experiment(x):
    third = 20 + 20 * x
    bars = [20, 20, third, x * 40 + (1 - x) * third]
    result = bars[-1]
    return bars, result

for x in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Compare the three forecasts after the later observations fluctuate. Score each weight by rolling one-step errors. For persistent growth or repeating seasons, consider a model with explicit trend or seasonal components.

\`\`\`python
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
train = [20, 20, 40, 40, 38, 39, 45, 46]
for alpha in [0.1, 0.5, 0.9]:
    fit = SimpleExpSmoothing(train, initialization_method="known",
                             initial_level=20).fit(smoothing_level=alpha, optimized=False)
    print(alpha, "Next forecast", fit.forecast(1)[0])
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "exponential-smoothing-quiz",
  "title": "Smoothing · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "exponential-smoothing-1",
      "type": "multiple-choice",
      "question": "At weight one, what determines the next simple forecast?",
      "options": [
        "The latest value",
        "The mean of all values"
      ],
      "correctAnswer": 0,
      "explanation": "The previous level receives zero weight."
    },
    {
      "id": "exponential-smoothing-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Smoothing weight” to 0.5. Which value do you get for “Final level” (rounded)?",
      "options": [
        "20",
        "35"
      ],
      "correctAnswer": 1,
      "explanation": "At 0.5 the calculation gives 35. The bars read day 1 = 20, day 2 = 20, day 3 = 30, day 4 = 35."
    },
    {
      "id": "exponential-smoothing-case",
      "type": "multiple-choice",
      "question": "What fraction of the original level remains after two updates at weight 0.5?",
      "options": [
        "One quarter",
        "One half"
      ],
      "correctAnswer": 0,
      "explanation": "Each update halves the old level’s remaining contribution."
    }
  ]
}
\`\`\`

## Summary

A larger smoothing weight makes the level respond faster to a new observation. A smaller weight keeps more of the earlier estimate.

## Glossary

- **Level** — The smoothed estimate of the current baseline of a series.

## References

[otexts.com · Exponential Smoothing](https://otexts.com/fpp3/exponential-smoothing.html)

## Related Concepts

For changes that persist from one period to the next, try [ARIMA](/topic/arima-article). If the jump recurs each year, model that pattern with [SARIMA](/topic/sarima-article).
`;export{e as default};
