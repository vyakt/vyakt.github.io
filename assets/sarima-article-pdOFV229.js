const e=`---
id: sarima-article
title: "Seasonal ARIMA (SARIMA)"
description: "How much does the same month last year matter?"
searchDescription: "Forecast February sales using the same month last year. Follow seasonal differencing and change the persistence of recent movements in a SARIMA forecast."
heroImage: /images/lessons/sarima.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - time-series
timeline:
  - year: 1960
    title: Seasonal smoothing
    description: Peter Winters
  - year: 1970
    title: Time series analysis
    description: George Box and Gwilym Jenkins
  - year: 2008
    title: Automatic ARIMA modelling
    description: Rob Hyndman and Yeasmin Khandakar
---

# Seasonal ARIMA (SARIMA)

## Prerequisites

[ARIMA Forecasting](/topic/arima-article)

## Evolution

### 1960: Seasonal smoothing

Winters described a forecasting procedure that tracked seasonality alongside level and trend. A repeating peak could be handled separately from a change in the underlying level.

### 1970: Time series analysis

Box and Jenkins presented an iterative approach to identification, estimation and residual checking for time series models, including seasonal structures.

### 2008: Automatic ARIMA modelling

Their forecasting paper described a practical search over ARIMA models. Automatic order selection still leaves the analyst responsible for evaluating future forecasts.

[Rob Hyndman and Yeasmin Khandakar](https://www.jstatsoft.org/article/view/v027i03)

## Intuition

Sales rise every February. Subtracting January from February mixes the usual seasonal jump with genuine growth. Compare the same month in consecutive years to remove the repeating part first.

\`\`\`learninglab
{"kind":"experiment","scene":"sarima","control":"Persistence","output":"February forecast","labels":["Last February","Change forecast"],"rows":[[-0.5,120,-10,110],[-0.25,120,-5,115],[0,120,0,120],[0.25,120,5,125],[0.5,120,10,130],[0.75,120,15,135],[0.9,120,18,138]]}
\`\`\`

### How much does the same month last year matter?

Last February recorded 120 orders. January’s year-over-year increase was 20. Treat that increase as a persistent signal after subtracting the annual cycle.

If all 20 extra orders carry forward, the forecast is 120 + 20 = 140. If only half carry forward, it is 130. Compare both against a [seasonal baseline](/topic/exponential-smoothing-article) of 120 before adding complexity.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Persistence","output":"February forecast","rows":[[-0.5,110],[-0.25,115],[0,120],[0.25,125],[0.5,130],[0.75,135],[0.9,138]],"calculation":"Forecast = 120 + 20 × ({x}) = {y} orders."}
\`\`\`

### Restore the seasonal baseline

Suppose this January recorded 130 orders and last January recorded 110. The annual difference is 20. If half that extra demand persists, February should be ten orders above its own previous level.

Last February recorded 120. Restore that baseline and add the forecast difference to get 130. At persistence zero we simply repeat last February. A negative coefficient predicts a reversal of the recent increase.

The seasonal period is 12. Seasonal differencing subtracts a value twelve months earlier. A seasonal autoregressive coefficient instead estimates how strongly to weight a lag of twelve. These are separate choices.

The difference z compares a month with the same month twelve observations earlier. In the forecast, t−11 is the same month as t+1 one year ago.

$$z_t=y_t-y_{t-12},\\qquad \\hat y_{t+1}=y_{t-11}+\\phi z_t$$

## In Practice

### SARIMA in practice

Check the sampling frequency and look for repeated peaks. Validate over whole seasonal cycles. Compare with simply repeating the corresponding month from last year.

### Where it can go wrong

Moving holidays and changing periods can defeat a fixed seasonal lag. Several full cycles help distinguish trend from seasonality.

## Implementation

### Reproduce the chart

The input is **persistence**. Each line prints the input, the measurements (Last February, Change forecast) and the result (february forecast).

\`\`\`python
def experiment(x):
    bars = [120, 20 * x]
    result = sum(bars)
    return bars, result

for x in [-0.5, -0.25, 0, 0.25, 0.5, 0.75, 0.9]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The simulation starts with one year of sales. Each year-over-year change keeps half the previous change and adds a random shock. Fit the model without the final year. Compare its twelve forecasts with last year’s observations.

\`\`\`python
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
rng = np.random.default_rng(5)
y = list(50.0 + np.arange(12))
change = 0.0
for shock in rng.normal(size=96):
    change = 0.5 * change + shock
    y.append(y[-12] + change)
y = np.asarray(y)
fit = SARIMAX(y[:-12], order=(1, 0, 0), seasonal_order=(0, 1, 0, 12),
              trend="n").fit(disp=False)
print("Persistence", fit.params[0])
print("Model MAE", np.mean(abs(y[-12:] - fit.forecast(12))))
print("Repeat last year", np.mean(abs(y[-12:] - y[-24:-12])))
\`\`\`

The fitted persistence is about 0.58. The simulation used 0.5. Try a second seed and compare the errors again. One good year gives you only one seasonal cycle of evidence.

## Test Yourself

\`\`\`quiz
{
  "id": "sarima-quiz",
  "title": "SARIMA · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "sarima-1",
      "type": "multiple-choice",
      "question": "Which observation anchors the February forecast?",
      "options": [
        "Last January",
        "Last February"
      ],
      "correctAnswer": 1,
      "explanation": "A seasonal lag of 12 months moves one year back while keeping the same calendar month. February lines up with the previous February."
    },
    {
      "id": "sarima-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Persistence” to 0.25. Which value do you get for “February forecast” (rounded)?",
      "options": [
        "125",
        "110"
      ],
      "correctAnswer": 0,
      "explanation": "At 0.25 the calculation gives 125. The bars read last february = 120, change forecast = 5."
    },
    {
      "id": "sarima-case",
      "type": "multiple-choice",
      "question": "What does zero persistence give in the February example?",
      "options": [
        "Last January’s orders",
        "Last February’s orders"
      ],
      "correctAnswer": 1,
      "explanation": "The predicted annual difference is zero, leaving the seasonal baseline."
    }
  ]
}
\`\`\`

## Summary

A seasonal lag compares observations one full cycle apart. For monthly data with yearly seasonality, that means looking twelve months back.

## Glossary

- **Seasonal difference** — A value minus the observation one full period earlier.

## References

[otexts.com · Seasonal ARIMA (SARIMA)](https://otexts.com/fpp3/seasonal-arima.html)

## Related Concepts

Revisit [ARIMA](/topic/arima-article) for the nonseasonal part of the forecast. Compare its response to a new observation with [exponential smoothing](/topic/exponential-smoothing-article).
`;export{e as default};
