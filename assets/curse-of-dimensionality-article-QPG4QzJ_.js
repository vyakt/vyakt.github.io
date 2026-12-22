const e=`---
id: curse-of-dimensionality-article
title: "The Curse of Dimensionality"
description: "How much of a room stays close to its center?"
searchDescription: "Add criteria to a housing search and watch the pool of comparable homes shrink. See why finding close neighbors gets harder in high dimensions."
heroImage: /images/lessons/curse-of-dimensionality.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - data-preparation
timeline:
  - year: 1961
    title: The cost of extra dimensions
    description: Richard Bellman
  - year: 1999
    title: When is nearest meaningful?
    description: Kevin Beyer and colleagues
---

# The Curse of Dimensionality

## Prerequisites

[Distance and Similarity Measures](/topic/distance-measures-article)

## Evolution

### 1961: The cost of extra dimensions

Bellman described how a grid-based calculation grows with the number of state variables. Ten positions along each axis become a million locations with just six axes.

### 1999: When is nearest meaningful?

Beyer and colleagues studied conditions under which distances to nearby and distant points become similar. They showed why measuring the contrast between distances helps diagnose a neighbor search.

## Intuition

You want comparable homes. First keep 80% of properties by floor area. Then apply similar filters for age, distance and cost. A generous filter on each column can leave very few neighbors.

\`\`\`learninglab
{"kind":"experiment","scene":"curse-of-dimensionality","control":"Dimensions","output":"Fraction retained","labels":["Inside","Outside"],"rows":[[1,0.8,0.2,0.8],[2,0.64,0.36,0.64],[3,0.512,0.488,0.512],[4,0.4096,0.5904,0.4096],[5,0.32768,0.67232,0.32768],[8,0.16777216,0.83222784,0.16777216],[10,0.107374182,0.892625818,0.107374182],[15,0.0351843721,0.964815628,0.0351843721],[20,0.011529215,0.988470785,0.011529215],[30,0.00123794004,0.99876206,0.00123794004]]}
\`\`\`

### How much of a room stays close to its center?

Keep the middle 80% of each independent uniform coordinate. A point must pass every coordinate check to stay inside the smaller cube.

With ten independent filters, the expected share left is 0.8¹⁰, about 11%. A pool of 1,000 homes shrinks to roughly 107. Real features can move together, so check [correlations](/topic/covariance-article) before trusting that calculation.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Dimensions","output":"Fraction retained","rows":[[1,0.8],[2,0.64],[3,0.512],[4,0.4096],[5,0.32768],[8,0.16777216],[10,0.107374182],[15,0.0351843721],[20,0.011529215],[30,0.00123794004]],"calculation":"Retained fraction = 0.8 raised to {x} ≈ {y}."}
\`\`\`

### Multiply the surviving fractions

With independent coordinates, each extra filter keeps 0.8 of the previous survivors. From 1,000 rows the expected count goes from 800 to 640 to 512.

At ten filters about 107 remain. At thirty filters the expected count is about 1.24. An expectation near one leaves a real chance that you will find none.

To keep half the rows in ten independent dimensions, each filter must retain about 0.5 raised to the power 1/10, or 93.3%. Wider neighborhoods can combine very different homes.

The product has one factor per coordinate. If each coordinate keeps a different fraction, replace each 0.8 with the corresponding fraction. The multiplication still assumes independence.

$$P(\\text{inside})=\\prod_{j=1}^d0.8=0.8^d$$

## In Practice

### High dimensions in practice

Compare neighbor distances before and after removing irrelevant features. Validate the downstream model when changing the representation.

### Where it can go wrong

Real features can be correlated or concentrated near a lower-dimensional surface. The uniform cube illustrates one mechanism and can exaggerate the effect on real data.

## Implementation

### Reproduce the chart

The input is **dimensions**. Each line prints the input, the measurements (Inside, Outside) and the result (fraction retained).

\`\`\`python
def experiment(x):
    p = 0.8 ** x
    bars = [p, 1 - p]
    result = p
    return bars, result

for x in [1, 2, 3, 4, 5, 8, 10, 15, 20, 30]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The simulation also compares the shortest distance with the longest. Watch the ratio rise with dimension. Then duplicate the first column many times. Correlated coordinates behave differently from independent ones.

\`\`\`python
import numpy as np
rng = np.random.default_rng(4)
for d in [2, 10, 30, 100]:
    rows = rng.random((2000, d))
    dist = np.linalg.norm(rows - 0.5, axis=1)
    print(d, "Inside", np.mean((abs(rows-0.5) <= 0.4).all(axis=1)))
    print("Nearest / farthest", dist.min()/dist.max())
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "curse-of-dimensionality-quiz",
  "title": "High dimensions · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "curse-of-dimensionality-1",
      "type": "multiple-choice",
      "question": "What happens to the fraction inside as dimensions increase?",
      "options": [
        "It stays at 80%",
        "It shrinks"
      ],
      "correctAnswer": 1,
      "explanation": "Each additional independent coordinate multiplies the retained fraction by 0.8."
    },
    {
      "id": "curse-of-dimensionality-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Dimensions” to 8. Which value do you get for “Fraction retained” (rounded)?",
      "options": [
        "0.16777",
        "0.8"
      ],
      "correctAnswer": 0,
      "explanation": "At 8 the calculation gives 0.16777. The bars read inside = 0.16777, outside = 0.83223."
    },
    {
      "id": "curse-of-dimensionality-case",
      "type": "multiple-choice",
      "question": "What happens if thirty columns are identical copies?",
      "options": [
        "The independent-filter calculation overstates how many points disappear",
        "The surviving share must be 0.8 raised to 30"
      ],
      "correctAnswer": 0,
      "explanation": "After one filter, every surviving row passes the repeated condition."
    }
  ]
}
\`\`\`

## Summary

In ten dimensions a box spanning half the range on each axis holds about one point in a thousand under a uniform distribution. A neighborhood can become empty surprisingly quickly.

## Glossary

- **Intrinsic dimension** — The number of independent directions needed to describe the structure in data.

## References

[scikit-learn.org · The Curse of Dimensionality](https://scikit-learn.org/stable/modules/neighbors.html)

## Related Concepts

Check what counts as close in [KNN](/topic/knn-article). To reduce the number of dimensions, compare keeping original columns through [feature selection](/topic/feature-selection-article) with combining them through [PCA](/topic/pca-article).
`;export{e as default};
