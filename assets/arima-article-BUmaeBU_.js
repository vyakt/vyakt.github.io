const e=`---
id: arima-article
title: "ARIMA Forecasting"
description: "Will the next observation continue the last jump?"
searchDescription: "Work through an ARIMA forecast from a short series of daily counts. Change the autoregressive coefficient and see how much of the last jump carries forward."
heroImage: /images/lessons/arima.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - time-series
timeline:
  - year: 1970
    title: Time series analysis
    description: George Box and Gwilym Jenkins
  - year: 2008
    title: Automatic ARIMA modelling
    description: Rob Hyndman and Yeasmin Khandakar
---

# ARIMA Forecasting

## Prerequisites

[Linear Regression: The Line That Started It All](/topic/linear-regression-article)

## Evolution

### 1970: Time series analysis

Box and Jenkins presented an iterative approach to identification, estimation and residual checking for time series models, including seasonal structures.

### 2008: Automatic ARIMA modelling

Their forecasting paper described a practical search over ARIMA models. Automatic order selection still leaves the analyst responsible for evaluating future forecasts.

[Rob Hyndman and Yeasmin Khandakar](https://www.jstatsoft.org/article/view/v027i03)

## Intuition

A daily count has climbed from 92 to 100. A model fitted to the raw levels may chase that trend. Work with the latest changes instead, then convert the predicted change back into tomorrow’s level.

\`\`\`learninglab
{"kind":"experiment","scene":"arima","control":"AR coefficient","output":"Next level","labels":["Last level","Forecast change"],"rows":[[-0.8,100,-6.4,93.6],[-0.6,100,-4.8,95.2],[-0.4,100,-3.2,96.8],[-0.2,100,-1.6,98.4],[0,100,0,100],[0.2,100,1.6,101.6],[0.4,100,3.2,103.2],[0.6,100,4.8,104.8],[0.8,100,6.4,106.4],[0.95,100,7.6,107.6]]}
\`\`\`

### Will the next observation continue the last jump?

The last level is 100 and the latest change is 8. Fit the idea of an ARIMA(1,1,0) forecast without drift by varying persistence in the changes.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"AR coefficient","output":"Next level","rows":[[-0.8,93.6],[-0.6,95.2],[-0.4,96.8],[-0.2,98.4],[0,100],[0.2,101.6],[0.4,103.2],[0.6,104.8],[0.8,106.4],[0.95,107.6]],"calculation":"Next level = 100 + 8 × ({x}) ≈ {y}."}
\`\`\`

### Difference once and predict the change

Subtract yesterday from today. The latest change is 8. At a coefficient of 0.6, the next expected change is 4.8. Add it to 100 for a forecast of 104.8.

For one more step use the predicted change because the true one is still unknown. The following change is 0.6 × 4.8 = 2.88. The two-step level forecast becomes 107.68.

In ARIMA(p,d,q), p counts lagged changes after differencing, d counts differencing passes and q counts lagged forecast shocks. The example uses (1,1,0) with zero drift. Future shocks have conditional mean zero.

The symbol Δ denotes a change from one time to the next. The fitted coefficient φ multiplies the previous change and ε represents a fresh shock. For the forecast its expected value is zero.

$$\\Delta y_t=\\phi\\Delta y_{t-1}+\\epsilon_t,\\quad \\hat y_{t+1}=y_t+\\phi\\Delta y_t$$

## In Practice

### ARIMA in practice

Plot levels and differences. Compare plausible orders using rolling forecast origins. Inspect residual autocorrelation and compare against the last observed level.

### Where it can go wrong

Excess differencing can create artificial dependence. A structural break can invalidate a stable historical coefficient.

## Implementation

### Reproduce the chart

The input is **ar coefficient**. Each line prints the input, the measurements (Last level, Forecast change) and the result (next level).

\`\`\`python
def experiment(x):
    bars = [100, 8 * x]
    result = sum(bars)
    return bars, result

for x in [-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 0.95]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The program fits the coefficient from simulated observations. Compare the ten-step forecast with holding the last observation fixed. Repeat at earlier cutoffs and inspect residual autocorrelation before adding more lags.

\`\`\`python
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
rng = np.random.default_rng(5)
changes = [0.]
for noise in rng.normal(size=89):
    changes.append(0.65*changes[-1] + noise)
y = 100 + np.cumsum(changes)
fit = ARIMA(y[:-10], order=(1, 1, 0)).fit()
print("MAE", np.mean(abs(y[-10:] - fit.forecast(10))))
print("Flat forecast", np.mean(abs(y[-10:] - y[-11])))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "arima-quiz",
  "title": "ARIMA · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "arima-1",
      "type": "multiple-choice",
      "question": "What happens at zero persistence here?",
      "options": [
        "The forecast stays at 100",
        "The forecast becomes zero"
      ],
      "correctAnswer": 0,
      "explanation": "A zero predicted change preserves the latest level."
    },
    {
      "id": "arima-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “AR coefficient” to 0.2. Which value do you get for “Next level” (rounded)?",
      "options": [
        "93.6",
        "101.6"
      ],
      "correctAnswer": 1,
      "explanation": "At 0.2 the calculation gives 101.6. The bars read last level = 100, forecast change = 1.6."
    },
    {
      "id": "arima-case",
      "type": "multiple-choice",
      "question": "The latest change was 8 and the coefficient is 0.6. What change is expected two steps ahead?",
      "options": [
        "2.88",
        "4.8"
      ],
      "correctAnswer": 0,
      "explanation": "Multiply the predicted first change of 4.8 by 0.6 again."
    }
  ]
}
\`\`\`

## Summary

An ARIMA forecast works on the differenced series when differencing is needed. Reverse that transformation to report the forecast in the original units.

## Glossary

- **Innovation** — The unexpected part of a time-series observation after its one-step prediction.

## References

[otexts.com · ARIMA Forecasting](https://otexts.com/fpp3/arima.html)

## Related Concepts

If the pattern repeats every year, try [seasonal ARIMA](/topic/sarima-article). For a forecast that updates the level directly after each observation, see [exponential smoothing](/topic/exponential-smoothing-article).
`;export{e as default};
