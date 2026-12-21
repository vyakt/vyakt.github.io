const n=`---
id: feature-engineering-article
title: "Feature Engineering"
description: "Why does midnight look far from 11 pm?"
searchDescription: "Why do 11 pm and 1 am look far apart in a spreadsheet? Encode the hour on a circle and measure the distance between times across midnight."
heroImage: /images/lessons/feature-engineering.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - data-preparation
timeline:
  - year: 1975
    title: The vector space model
    description: Salton, Wong and Yang
  - year: 2011
    title: A common modelling interface
    description: Fabian Pedregosa and colleagues
  - year: 2023
    title: Statistical learning in Python
    description: James, Witten, Hastie, Tibshirani and Taylor
---

# Feature Engineering

## Prerequisites

[From Real-World Data to Machine Learning](/topic/intro-to-data-article)

## Evolution

### 1975: The vector space model

Representing documents and queries as weighted vectors made a geometric comparison possible. A reader profile can serve as a query built from earlier preferences.

### 2011: A common modelling interface

The scikit-learn paper described a shared Python interface for fitting estimators and transforming arrays. A fitted preprocessing step could travel with the model that needed it.

[Fabian Pedregosa and colleagues](https://scikit-learn.org/1.4/about.html)

### 2023: Statistical learning in Python

The Python edition of An Introduction to Statistical Learning paired statistical ideas with executable labs. Readers could trace a table through feature construction, model fitting and validation.

[James, Witten, Hastie, Tibshirani and Taylor](https://www.statlearning.com/)

## Intuition

A café stays open all night. Orders at 23:00 and 01:00 look similar. A model that sees only an integer hour thinks those times are twenty-two units apart.

\`\`\`learninglab
{"kind":"experiment","scene":"feature-engineering","control":"Hour of day","output":"Clock chord length","labels":["Cosine","Sine"],"rows":[[0,1,0,0],[1,0.965925826,0.258819045,0.261052384],[3,0.707106781,0.707106781,0.765366865],[6,0,1,1.41421356],[9,-0.707106781,0.707106781,1.84775907],[12,-1,0,2],[15,-0.707106781,-0.707106781,1.84775907],[18,0,-1,1.41421356],[21,0.707106781,-0.707106781,0.765366865],[23,0.965925826,-0.258819045,0.261052384]]}
\`\`\`

### Why does midnight look far from 11 pm?

Set the hour of a second event and compare it with midnight. An ordinary number line puts 23 at the far end. A clock puts it next to zero.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Hour of day","output":"Clock chord length","rows":[[0,0],[1,0.261052384],[3,0.765366865],[6,1.41421356],[9,1.84775907],[12,2],[15,1.84775907],[18,1.41421356],[21,0.765366865],[23,0.261052384]],"calculation":"Distance from midnight = √(2 − 2 cos(2π × {x}/24)) ≈ {y}."}
\`\`\`

### Wrap the hours onto a circle

One hour covers 360/24 = 15 degrees. Midnight sits at (1,0). Six in the morning sits at (0,1). Noon sits at (−1,0).

At 23:00 the coordinates are about (0.966,−0.259). At 01:00 only the sign of the second coordinate changes. Each time is about 0.261 from midnight.

Using cosine alone would give both times exactly the same feature. The sine component tells the model which side of midnight each observation occupies.

The hour h becomes a fraction of a full turn. Multiply it by 2π to express the angle in radians. For a day-of-week feature use seven positions per turn.

$$h\\mapsto(\\cos(2\\pi h/24),\\sin(2\\pi h/24))$$

## In Practice

### Feature design in practice

Encode a day of the week with period seven. For demand forecasting, compare the clock features with hour indicators and add a weekend interaction.

### Where it can go wrong

Use the local clock relevant to the event. A rolling feature that includes later orders leaks the future into training.

## Implementation

### Reproduce the chart

The input is **hour of day**. Each line prints the input, the measurements (Cosine, Sine) and the result (clock chord length).

\`\`\`python
from math import cos, dist, pi, sin

def experiment(x):
    a = 2 * pi * x / 24
    bars = [cos(a), sin(a)]
    result = dist([1, 0], bars)
    return bars, result

for x in [0, 1, 3, 6, 9, 12, 15, 18, 21, 23]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Fit the two features to a day with one peak. If the café also gets a lunch rush, try adding a second pair with twice the angular frequency. Compare errors on a different day.

\`\`\`python
import numpy as np
from sklearn.linear_model import LinearRegression
def clock(h):
    a = 2*np.pi*h/24
    return np.column_stack([np.sin(a), np.cos(a)])
hours = np.arange(0, 24, 3)
orders = [30, 27, 20, 13, 10, 13, 20, 27]
model = LinearRegression().fit(clock(hours), orders)
print(model.predict(clock(np.array([23, 0, 1]))))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "feature-engineering-quiz",
  "title": "Feature design · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "feature-engineering-1",
      "type": "multiple-choice",
      "question": "Which hour is as close to midnight as 1 am?",
      "options": [
        "12",
        "23"
      ],
      "correctAnswer": 1,
      "explanation": "Both differ from midnight by one hour around the circle."
    },
    {
      "id": "feature-engineering-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Hour of day” to 12. Which value do you get for “Clock chord length” (rounded)?",
      "options": [
        "2",
        "0"
      ],
      "correctAnswer": 0,
      "explanation": "At 12 the calculation gives 2. The bars read cosine = -1, sine = 0."
    },
    {
      "id": "feature-engineering-case",
      "type": "multiple-choice",
      "question": "Which pair has the same cosine coordinate on a 24-hour clock?",
      "options": [
        "01:00 and 23:00",
        "00:00 and 12:00"
      ],
      "correctAnswer": 0,
      "explanation": "The first pair lies on opposite sides of midnight at the same horizontal position."
    }
  ]
}
\`\`\`

## Summary

An hour on a clock repeats every day. Sine and cosine together keep midnight close to 23:00 and 01:00 while preserving the difference between morning and evening.

## Glossary

- **Cyclic feature** — A measurement whose endpoints meet after one period.

## References

[scikit-learn.org · Feature Engineering](https://scikit-learn.org/stable/modules/preprocessing.html)

## Related Concepts

Compare this clock with [categorical encoding](/topic/categorical-encoding-article), which can give every hour a separate indicator. Check how the representation affects [neighbor distances](/topic/distance-measures-article).
`;export{n as default};
