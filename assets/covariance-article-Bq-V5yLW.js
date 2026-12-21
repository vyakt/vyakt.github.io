const e=`---
id: covariance-article
title: "Covariance and Correlation"
description: "Do warmer afternoons bring more orders?"
searchDescription: "Change one day’s order count to see how covariance and Pearson correlation describe the relationship between temperature and sales."
heroImage: /images/lessons/covariance.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - mathematical-foundations
timeline:
  - year: 1886
    title: Regression toward the mean
    description: Francis Galton
  - year: 1896
    title: A standardized association
    description: Karl Pearson
---

# Covariance and Correlation

## Prerequisites

[Mean, Variance and Standard Deviation](/topic/mean-variance-article)

## Evolution

### 1886: Regression toward the mean

Galton compared the heights of parents and children. Group averages showed how the expected value of one measurement could vary with another without matching it exactly.

### 1896: A standardized association

Pearson developed the mathematical treatment of product-moment correlation. Dividing the joint variation by the two separate scales made comparisons across units possible.

## Intuition

The shop owner wants to know whether warm days bring extra orders. Averages alone lose the pairing. Shuffle the orders across days and both averages stay the same, even if the relationship reverses.

\`\`\`learninglab
{"kind":"experiment","scene":"covariance","control":"Last order count","output":"Pearson correlation","labels":["Cool day","Mild day","Warm day"],"rows":[[0,-1.33333333,0,-6.66666667,-0.654653671],[2,0,0,-4,-0.5],[4,1.33333333,0,-1.33333333,0],[6,2.66666667,0,1.33333333,0.866025404],[8,4,0,4,1],[10,5.33333333,0,6.66666667,0.981980506],[12,6.66666667,0,9.33333333,0.960768923]]}
\`\`\`

### Do warmer afternoons bring more orders?

The temperatures are 18, 20 and 22 degrees.

The shop gets 4, 6 and a variable number of orders. Raise the last count. A positive bar means that both measurements sit on the same side of their averages.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Last order count","output":"Pearson correlation","rows":[[0,-0.654653671],[2,-0.5],[4,0],[6,0.866025404],[8,1],[10,0.981980506],[12,0.960768923]],"calculation":"For orders 4, 6 and {x}, divide the centered dot product by both vector lengths. Correlation = {y}."}
\`\`\`

### Why multiply two gaps?

Set the last count to 8. The mean temperature is 20 and the mean order count is 6. Both columns now have centered values −2, 0 and 2.

Multiply within each row. The cold day contributes 4 because both gaps are negative. The warm day contributes another 4. Dividing the total by three gives a population covariance of 8/3.

Each column has variance 8/3. Dividing covariance by the product of the standard deviations gives 1. At a last count of 4 the two end contributions cancel. The middle day still has the most orders.

The bars over x and y denote the two means. The numerator adds up paired products. Dividing by both lengths puts the result between −1 and 1 whenever both columns vary.

$$r=\\frac{\\sum_i(x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum_i(x_i-\\bar x)^2\\sum_i(y_i-\\bar y)^2}}$$

## In Practice

### Correlation in practice

Plot pairs before using a correlation to screen features. Convert Celsius to Fahrenheit and check which statistic stays fixed.

### Where it can go wrong

A U-shaped relationship can have zero correlation. A constant column gives an undefined correlation because its spread is zero.

Even zero correlation can leave two signals dependent. The [two-microphone example in ICA](/topic/ica-article) shows why that matters when separating voices.

## Implementation

### Reproduce the chart

The input is **last order count**. Each line prints the input, the measurements (Cool day, Mild day, Warm day) and the result (pearson correlation).

\`\`\`python
from math import sqrt

def experiment(x):
    a = [-2, 0, 2]
    orders = [4, 6, x]
    d = [v - sum(orders) / 3 for v in orders]
    bars = [u * v for u, v in zip(a, d)]
    result = sum(bars) / sqrt(sum((u * u for u in a)) * sum((v * v for v in d)))
    return bars, result

for x in [0, 2, 4, 6, 8, 10, 12]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Compare the first two runs. Counting orders in batches changes the covariance but leaves the correlation alone. Try replacing the orders with three equal values. A zero standard deviation makes the correlation undefined.

\`\`\`python
import numpy as np
temperature = [18, 20, 22]
for orders in [[4, 6, 8], [40, 60, 80], [8, 6, 4]]:
    print("Sample covariance", np.cov(temperature, orders)[0, 1])
    print("Correlation", np.corrcoef(temperature, orders)[0, 1])
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "covariance-quiz",
  "title": "Correlation · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "covariance-1",
      "type": "multiple-choice",
      "question": "Does a correlation of zero rule out a curved relationship?",
      "options": [
        "No",
        "Yes"
      ],
      "correctAnswer": 0,
      "explanation": "Pearson correlation measures linear association."
    },
    {
      "id": "covariance-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Last order count” to 6. Which value do you get for “Pearson correlation” (rounded)?",
      "options": [
        "-0.65465",
        "0.86603"
      ],
      "correctAnswer": 1,
      "explanation": "At 6 the calculation gives 0.86603. The bars read cool day = 2.6667, mild day = 0, warm day = 1.3333."
    },
    {
      "id": "covariance-case",
      "type": "multiple-choice",
      "question": "Orders peak on mild days and fall equally on hot and cold days. Can correlation be zero?",
      "options": [
        "No, every pattern produces correlation",
        "Yes, the contributions from the two ends can cancel"
      ],
      "correctAnswer": 1,
      "explanation": "A straight-line summary can miss a curved relationship."
    }
  ]
}
\`\`\`

## Summary

Changing rupees to paise multiplies the covariance with order count by 100. The correlation stays the same because the standard deviation of the price also grows by 100.

## Glossary

- **Covariance** — The average product of two centered measurements.

## References

[docs.python.org · Covariance and Correlation](https://docs.python.org/3/library/statistics.html)

## Related Concepts

Use [standard deviation](/topic/mean-variance-article) to understand how correlation removes units. Then fit a [linear regression](/topic/linear-regression-article) to estimate orders at a given temperature.
`;export{e as default};
