const e=`---
id: outliers-article
title: "Outlier Detection and Treatment"
description: "When should a long delivery trigger a review?"
searchDescription: "Decide whether a long ride deserves investigation. Move the trip time across an outlier fence and see how unusual values affect a dataset."
heroImage: /images/lessons/outliers.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - data-preparation
timeline:
  - year: 1977
    title: Exploring before modelling
    description: John Tukey
  - year: 2000
    title: Local outlier factors
    description: Breunig and colleagues
---

# Outlier Detection and Treatment

## Prerequisites

[Exploratory Data Analysis](/topic/eda-article)

## Evolution

### 1977: Exploring before modelling

Exploratory Data Analysis collected practical ways to inspect shape, spread and unusual values. A resistant summary can keep one extreme measurement from dominating the first description.

### 2000: Local outlier factors

LOF compared the local reachability density of each observation with that of its neighbors. A sparse region could have a different standard of normality from a dense one.

## Intuition

Most rides take less than half an hour. One lasts an hour. Should it set the price of a normal ride? Should a delay predictor learn from it? Those questions can lead to different decisions about the same row.

\`\`\`learninglab
{"kind":"experiment","scene":"outliers","control":"Trip minutes","output":"Gap from fence","labels":["Observed","Upper fence","Capped"],"rows":[[12,12,32,12,-20],[20,20,32,20,-12],[24,24,32,24,-8],[28,28,32,28,-4],[32,32,32,32,0],[36,36,32,32,4],[40,40,32,32,8],[60,60,32,32,28]]}
\`\`\`

### When should a long delivery trigger a review?

Historical delivery times have lower and upper quartiles of 12 and 20 minutes. Compare a new trip with the upper fence. The readout shows the signed gap above it.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Trip minutes","output":"Gap from fence","rows":[[12,-20],[20,-12],[24,-8],[28,-4],[32,0],[36,4],[40,8],[60,28]],"calculation":"Gap = {x} − (20 + 1.5 × 8) = {y} minutes."}
\`\`\`

### Build a fence from the middle half

The first and third quartiles of the reference trips are 12 and 20 minutes. The interquartile range is their difference, 8. It describes the width of the middle half.

Extend the upper quartile by 1.5 such widths. The upper fence lands at 32. A ride lasting 36 is four minutes beyond it. A ride at exactly 32 stays inside.

Capping replaces every flagged value with 32. The 36-minute ride loses four minutes and the 60-minute ride loses 28. If your goal is to measure delays, those lost minutes are important.

Q₁ and Q₃ are the lower and upper quartiles. Compare the upper fence U with the corresponding lower fence Q₁ − 1.5 IQR. A flag on either side is a reason to investigate.

$$IQR=Q_3-Q_1,\\qquad U=Q_3+1.5\\,IQR$$

## In Practice

### Outliers in practice

Validate units and duplicate rows. Compare a robust model with and without capping at a training-derived bound. Keep the original observation for auditing.

### Where it can go wrong

A genuine late delivery may be the event you care about most. Automatically discarding it hides the cost of delays.

## Implementation

### Reproduce the chart

The input is **trip minutes**. Each line prints the input, the measurements (Observed, Upper fence, Capped) and the result (gap from fence).

\`\`\`python
def experiment(x):
    fence = 20 + 1.5 * (20 - 12)
    bars = [x, fence, min(x, fence)]
    result = x - fence
    return bars, result

for x in [12, 20, 24, 28, 32, 36, 40, 60]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The code learns quartiles from five reference trips. Compare the two means on later trips. Keep the original values and a flag so you can audit the effect of capping.

\`\`\`python
import numpy as np
train = [8, 12, 15, 20, 25]
q1, q3 = np.percentile(train, [25, 75])
fence = q3 + 1.5*(q3-q1)
future = np.array([15, 32, 36, 60])
print("Flag", future > fence)
print("Mean before and after capping", future.mean(), np.minimum(future, fence).mean())
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "outliers-quiz",
  "title": "Outliers · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "outliers-1",
      "type": "multiple-choice",
      "question": "Does crossing the fence prove a data error?",
      "options": [
        "No",
        "Yes"
      ],
      "correctAnswer": 0,
      "explanation": "The rule flags an unusual observation for investigation."
    },
    {
      "id": "outliers-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Trip minutes” to 32. Which value do you get for “Gap from fence” (rounded)?",
      "options": [
        "-20",
        "0"
      ],
      "correctAnswer": 1,
      "explanation": "At 32 the calculation gives 0. The bars read observed = 32, upper fence = 32, capped = 32."
    },
    {
      "id": "outliers-case",
      "type": "multiple-choice",
      "question": "A 60-minute ride is genuine and the task is predicting severe delays. What evidence does capping at 32 remove?",
      "options": [
        "The typical duration of all ordinary trips",
        "How long the delay actually lasted"
      ],
      "correctAnswer": 1,
      "explanation": "The most severe delays become indistinguishable from the cutoff."
    }
  ]
}
\`\`\`

## Summary

Before removing an unusual trip, check the route and time. A genuine delay may be exactly the event the model needs to predict.

## Glossary

- **Interquartile range** — The spread between the 25th and 75th percentiles.

## References

[itl.nist.gov · Outlier Detection and Treatment](https://www.itl.nist.gov/div898/handbook/eda/eda.htm)

## Related Concepts

Look at the distribution first with [exploratory data analysis](/topic/eda-article). If a long trip is genuine, [robust regression](/topic/robust-regression-article) can reduce its influence without deleting the row.
`;export{e as default};
