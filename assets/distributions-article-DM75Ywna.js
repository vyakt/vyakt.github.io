const e=`---
id: distributions-article
title: "Probability Distributions"
description: "How many of four deliveries will arrive late?"
searchDescription: "What is the chance that exactly two of four deliveries arrive late? Vary the delay probability and work through the binomial calculation in Python."
heroImage: /images/lessons/distributions.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - mathematical-foundations
timeline:
  - year: 1809
    title: A model of measurement error
    description: Carl Friedrich Gauss
  - year: 1925
    title: Statistics for researchers
    description: Ronald Fisher
---

# Probability Distributions

## Prerequisites

[Probability: Putting Numbers on What You Don't Know](/topic/probability-article)

## Evolution

### 1809: A model of measurement error

Gauss connected a bell-shaped model of errors with least squares. Under independent errors with a shared normal distribution centered at zero, the most likely fit minimizes squared discrepancies.

### 1925: Statistics for researchers

Statistical Methods for Research Workers showed how to use sampling distributions and estimates of variation in experiments. The distinction between a sample and its population matters when estimating spread.

## Intuition

A courier has four deliveries before lunch. One spare driver can cover one delay. To plan the shift you need the chance of two or more delays, which includes several possible outcomes.

\`\`\`learninglab
{"kind":"experiment","scene":"distributions","control":"Delay probability","output":"Chance of two delays","labels":["Zero","One","Two","Three","Four"],"rows":[[0,1,0,0,0,0,0],[0.1,0.6561,0.2916,0.0486,0.0036,0.0001,0.0486],[0.2,0.4096,0.4096,0.1536,0.0256,0.0016,0.1536],[0.3,0.2401,0.4116,0.2646,0.0756,0.0081,0.2646],[0.4,0.1296,0.3456,0.3456,0.1536,0.0256,0.3456],[0.5,0.0625,0.25,0.375,0.25,0.0625,0.375],[0.6,0.0256,0.1536,0.3456,0.3456,0.1296,0.3456],[0.7,0.0081,0.0756,0.2646,0.4116,0.2401,0.2646],[0.8,0.0016,0.0256,0.1536,0.4096,0.4096,0.1536],[0.9,0.0001,0.0036,0.0486,0.2916,0.6561,0.0486],[1,0,0,0,0,1,0]]}
\`\`\`

### How many of four deliveries will arrive late?

Give each independent delivery the same chance of delay. The five bars show the probability of each possible count. Watch the mass shift from zero delays to four.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Delay probability","output":"Chance of two delays","rows":[[0,0],[0.1,0.0486],[0.2,0.1536],[0.3,0.2646],[0.4,0.3456],[0.5,0.375],[0.6,0.3456],[0.7,0.2646],[0.8,0.1536],[0.9,0.0486],[1,0]],"calculation":"Exactly two delays = 6 × {x}² × (1 − {x})² ≈ {y}."}
\`\`\`

### Count the ways to get two delays

Label deliveries A through D. The delayed pair could be AB, AC, AD, BC, BD or CD. Each arrangement needs two delays and two on-time arrivals.

At a delay probability of 0.3, the chance of one particular arrangement is 0.3² × 0.7² = 0.0441. Six arrangements give 0.2646. That is the middle bar.

To answer the staffing question, subtract the first two bars from one. The result is 1 − 0.2401 − 0.4116 = 0.3483. A shared traffic jam would break our independence assumption.

Here K counts delays. The binomial coefficient counts choices of k delayed deliveries out of four. The powers supply the probability of any one such choice.

$$P(K=k)=\\binom{4}{k}p^k(1-p)^{4-k}$$

## In Practice

### Distributions in practice

Use a Bernoulli variable for a single yes or no, a binomial count for a fixed number of trials and a Poisson model for independent arrivals at a steady rate.

Compare continuous travel times with a normal curve when the shape is symmetric.

### Where it can go wrong

A storm can delay every vehicle together. In that case the independence assumption understates the chance of a very bad day.

## Implementation

### Reproduce the chart

The input is **delay probability**. Each line prints the input, the measurements (Zero, One, Two, Three, Four) and the result (chance of two delays).

\`\`\`python
from math import comb

def experiment(x):
    bars = [comb(4, k) * x ** k * (1 - x) ** (4 - k) for k in range(5)]
    result = bars[2]
    return bars, result

for x in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The simulation repeats the morning 10,000 times. Change the number of mornings and compare the observed fraction with 0.3483. More repetitions reduce simulation noise. They cannot fix a poor assumption about dependence.

\`\`\`python
from random import Random
from collections import Counter
rng = Random(7)
counts = Counter(sum(rng.random() < 0.3 for _ in range(4))
                 for _ in range(10000))
print("Simulated frequencies", sorted(counts.items()))
print("At least two", sum(counts[k] for k in (2, 3, 4)) / 10000)
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "distributions-quiz",
  "title": "Distributions · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "distributions-1",
      "type": "multiple-choice",
      "question": "Where is the chance of exactly two delays highest?",
      "options": [
        "At p = 1",
        "At p = 0.5"
      ],
      "correctAnswer": 1,
      "explanation": "Exactly two delays in four independent trials has probability 6p²(1−p)². The product p(1−p) is largest at 0.5."
    },
    {
      "id": "distributions-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Delay probability” to 0.5. Which value do you get for “Chance of two delays” (rounded)?",
      "options": [
        "0.375",
        "0"
      ],
      "correctAnswer": 0,
      "explanation": "At 0.5 the calculation gives 0.375. The bars read zero = 0.0625, one = 0.25, two = 0.375, three = 0.25, four = 0.0625."
    },
    {
      "id": "distributions-case",
      "type": "multiple-choice",
      "question": "All four deliveries share a road that sometimes floods. Which assumption deserves attention?",
      "options": [
        "The number of deliveries",
        "Independence of the delays"
      ],
      "correctAnswer": 1,
      "explanation": "A shared event can make several deliveries late at once."
    }
  ]
}
\`\`\`

## Summary

A probability describes one trial. A distribution assigns probabilities to all possible outcomes. Add the probabilities of several outcomes to answer a question like “at least two delays”.

## Glossary

- **Probability mass** — The probability assigned to one possible value of a discrete variable.

## References

[docs.scipy.org · Probability Distributions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html)

## Related Concepts

If you know the delay rate, use [probability](/topic/probability-article) to predict outcomes. If you have only delivery records, try [maximum likelihood](/topic/maximum-likelihood-article) to estimate the rate.
`;export{e as default};
