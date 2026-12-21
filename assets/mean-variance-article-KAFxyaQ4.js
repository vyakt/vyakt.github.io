const e=`---
id: mean-variance-article
title: "Mean, Variance and Standard Deviation"
description: "How much does one late trip change your usual commute?"
searchDescription: "Compare two bus routes with the same average journey time. Change a late trip and calculate the effect on the mean, variance and standard deviation."
heroImage: /images/lessons/mean-variance.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - mathematical-foundations
timeline:
  - year: 1805
    title: Least squares in print
    description: Adrien-Marie Legendre
  - year: 1918
    title: Variance as a quantity to divide
    description: Ronald Fisher
  - year: 1925
    title: Statistics for researchers
    description: Ronald Fisher
---

# Mean, Variance and Standard Deviation

## Prerequisites

[From Real-World Data to Machine Learning](/topic/intro-to-data-article)

## Evolution

### 1805: Least squares in print

Legendre published a method for reconciling inconsistent measurements. Squaring each discrepancy prevented positive and negative errors from cancelling when choosing a fit.

### 1918: Variance as a quantity to divide

Fisher used variance to separate sources of variation. Squaring the deviations made it possible to add the contributions of uncorrelated components.

### 1925: Statistics for researchers

Statistical Methods for Research Workers showed how to use sampling distributions and estimates of variation in experiments. The distinction between a sample and its population matters when estimating spread.

## Intuition

A bus that takes 20 minutes every day and one that alternates between 10 and 30 have the same average. If you leave home 25 minutes before work, only one of those schedules gets you there every time.

\`\`\`learninglab
{"kind":"experiment","scene":"mean-variance","control":"Last trip (min)","output":"Population SD (min)","labels":["Trip A","Trip B","Trip C"],"rows":[[10,3.33333333,3.33333333,-6.66666667,4.71404521],[15,1.66666667,1.66666667,-3.33333333,2.3570226],[20,0,0,0,0],[25,-1.66666667,-1.66666667,3.33333333,2.3570226],[30,-3.33333333,-3.33333333,6.66666667,4.71404521],[35,-5,-5,10,7.07106781],[40,-6.66666667,-6.66666667,13.3333333,9.42809042]]}
\`\`\`

### How much does one late trip change your usual commute?

Move the last journey from 20 to 40 minutes. All three bars show gaps from the new mean. Even the two unchanged trips now sit below average.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Last trip (min)","output":"Population SD (min)","rows":[[10,4.71404521],[15,2.3570226],[20,0],[25,2.3570226],[30,4.71404521],[35,7.07106781],[40,9.42809042]],"calculation":"Mean = (40 + {x}) / 3. Square the three gaps, average them and take the square root to get {y} minutes."}
\`\`\`

### Why take a square root?

Set the last journey to 35. Total travel time is 75 minutes. Sharing it equally gives 25 minutes per trip. The three gaps from that average are −5, −5 and 10.

Adding the gaps gives zero. That happens for every dataset because subtracting the mean n times removes the entire total. Squaring each gap gives 25, 25 and 100. Their average is 50 minutes squared.

A spread of √50 is about 7.07 minutes. Compare that with the mean of 25. If you convert all trips to seconds, the variance grows by 3,600 while the standard deviation grows by 60.

In the population formula, n counts the trips and μ is their mean. Read the sum as one squared gap per trip. The square root turns variance σ² into the standard deviation σ.

$$\\sigma^2=\\frac{1}{n}\\sum_i(x_i-\\mu)^2,\\quad \\sigma=\\sqrt{\\sigma^2}$$

## In Practice

### Spread in practice

Compare arrival times at the same hour on both routes.

Report mean and spread together. Use the sample variance with denominator n − 1 when estimating population variance from independent draws.

### Where it can go wrong

A rare traffic jam can pull both numbers upward. Inspect a histogram and the median before describing a typical commute.

## Implementation

### Reproduce the chart

The input is **last trip (min)**. Each line prints the input, the measurements (Trip A, Trip B, Trip C) and the result (population sd (min)).

\`\`\`python
from math import sqrt

def experiment(x):
    times = [20, 20, x]
    mean = sum(times) / 3
    bars = [t - mean for t in times]
    result = sqrt(sum((v * v for v in bars)) / 3)
    return bars, result

for x in [10, 15, 20, 25, 30, 35, 40]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Compare the two standard deviations printed for each route. Estimating the mean from the same three trips leaves only two independent gaps. The third is fixed by the first two. That explains the sample variance denominator.

\`\`\`python
from statistics import mean, pstdev, stdev
for trips in [[20, 20, 20], [20, 20, 35], [15, 25, 35]]:
    print("Minutes", trips, "mean", mean(trips))
    print("Population SD", pstdev(trips), "sample SD", stdev(trips))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "mean-variance-quiz",
  "title": "Spread · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "mean-variance-1",
      "type": "multiple-choice",
      "question": "Add five minutes to every journey. What changes?",
      "options": [
        "Only the standard deviation",
        "Only the mean"
      ],
      "correctAnswer": 1,
      "explanation": "Every trip and the mean move together. All deviations stay the same."
    },
    {
      "id": "mean-variance-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Last trip (min)” to 25. Which value do you get for “Population SD (min)” (rounded)?",
      "options": [
        "2.357",
        "4.714"
      ],
      "correctAnswer": 0,
      "explanation": "At 25 the calculation gives 2.357. The bars read trip a = -1.6667, trip b = -1.6667, trip c = 3.3333."
    },
    {
      "id": "mean-variance-case",
      "type": "multiple-choice",
      "question": "Two routes have the same mean. Does the one with smaller standard deviation always have fewer late journeys at a particular deadline?",
      "options": [
        "Yes, for any deadline",
        "No, check the fraction above that deadline"
      ],
      "correctAnswer": 1,
      "explanation": "Spread alone does not tell you how much of the distribution lies above a particular cutoff."
    }
  ]
}
\`\`\`

## Summary

For three trips of 20, 20 and 35 minutes the mean is 25. The deviations are −5, −5 and 10. Their squares average 50, so the standard deviation is about 7.07 minutes.

## Glossary

- **Standard deviation** — The root mean square distance from the population mean.

## References

[docs.python.org · Mean, Variance and Standard Deviation](https://docs.python.org/3/library/statistics.html)

## Related Concepts

Use standard deviation to [standardize features](/topic/feature-scaling-article). To measure whether two quantities vary together, work through [covariance and correlation](/topic/covariance-article).
`;export{e as default};
