const e=`---
id: maximum-likelihood-article
title: "Maximum Likelihood Estimation"
description: "A machine makes three good parts and one faulty part. What success rate fits the run?"
searchDescription: "Three parts pass inspection and one fails. Vary the proposed success rate and calculate which value makes the observed sequence most likely."
heroImage: /images/lessons/maximum-likelihood.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - mathematical-foundations
timeline:
  - year: 1809
    title: A model of measurement error
    description: Carl Friedrich Gauss
  - year: 1922
    title: A theory of estimation
    description: Ronald Fisher
---

# Maximum Likelihood Estimation

## Prerequisites

[Probability Distributions](/topic/distributions-article)

## Evolution

### 1809: A model of measurement error

Gauss connected a bell-shaped model of errors with least squares. Under independent errors with a shared normal distribution centered at zero, the most likely fit minimizes squared discrepancies.

### 1922: A theory of estimation

Fisher organized a theory of estimation around the likelihood of the observed sample. The data stay fixed while different parameter values compete to explain them.

## Intuition

Imagine choosing between two factories. One claims a 50% pass rate. The other claims 90%. You inspect the first four parts in order and see three passes followed by a failure. Which claim makes that sequence easier to explain?

\`\`\`learninglab
{"kind":"experiment","scene":"maximum-likelihood","control":"Proposed success rate","output":"Sequence likelihood","labels":["Good 1","Good 2","Good 3","Fault"],"rows":[[0,0,0,0,1,0],[0.1,0.1,0.1,0.1,0.9,0.0009],[0.2,0.2,0.2,0.2,0.8,0.0064],[0.3,0.3,0.3,0.3,0.7,0.0189],[0.4,0.4,0.4,0.4,0.6,0.0384],[0.5,0.5,0.5,0.5,0.5,0.0625],[0.6,0.6,0.6,0.6,0.4,0.0864],[0.7,0.7,0.7,0.7,0.3,0.1029],[0.75,0.75,0.75,0.75,0.25,0.10546875],[0.8,0.8,0.8,0.8,0.2,0.1024],[0.9,0.9,0.9,0.9,0.1,0.0729],[1,1,1,1,0,0]]}
\`\`\`

### A machine makes three good parts and one faulty part. What success rate fits the run?

Try different rates. Each bar shows the probability the proposed rate assigns to one observed result. A rate of one makes the fault impossible.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Proposed success rate","output":"Sequence likelihood","rows":[[0,0],[0.1,0.0009],[0.2,0.0064],[0.3,0.0189],[0.4,0.0384],[0.5,0.0625],[0.6,0.0864],[0.7,0.1029],[0.75,0.10546875],[0.8,0.1024],[0.9,0.0729],[1,0]],"calculation":"Observed order G, G, G, F gives {x}³ × (1 − {x}) ≈ {y}."}
\`\`\`

### Turn four observations into one score

At 0.5 each result contributes a factor of one half, so the sequence has probability 0.0625. At 0.9 the three passes help, but the failure contributes only 0.1. The product is 0.0729.

Write the log score as 3 log p + log(1−p). Increasing p helps the first term and hurts the second. Balancing their slopes gives 3/p = 1/(1−p).

Solving gives p = 3/4. Both endpoints assign probability zero to the run. If only the count mattered, four arrangements would be possible. That extra constant factor would leave the best p unchanged.

L is the likelihood of the ordered run. The prime on ℓ denotes the slope of its logarithm for probabilities strictly between zero and one.

$$L(p)=p^3(1-p),\\qquad \\ell'(p)=3/p-1/(1-p)$$

## In Practice

### Likelihood in practice

Use summed log probabilities for long sequences. Multiplying thousands of tiny probabilities can underflow to zero.

### Where it can go wrong

Four good parts would give an estimate of one. More observations or a prior can temper that extreme estimate.

## Implementation

### Reproduce the chart

The input is **proposed success rate**. Each line prints the input, the measurements (Good 1, Good 2, Good 3, Fault) and the result (sequence likelihood).

\`\`\`python
from math import prod

def experiment(x):
    bars = [x, x, x, 1 - x]
    result = prod(bars)
    return bars, result

for x in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The program selects a rate using four training parts. Compare its log score on a second batch with a rate of 0.5. Fitting one small batch well is weak evidence about the next batch.

\`\`\`python
from math import log
train, test = [1, 1, 1, 0], [0, 0, 1, 1]
def log_likelihood(data, p):
    return sum(log(p if y else 1-p) for y in data)
grid = [k/100 for k in range(1, 100)]
best = max(grid, key=lambda p: log_likelihood(train, p))
for p in [best, 0.5]:
    print(p, log_likelihood(train, p), log_likelihood(test, p))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "maximum-likelihood-quiz",
  "title": "Likelihood · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "maximum-likelihood-1",
      "type": "multiple-choice",
      "question": "If you double both counts, what happens to the best rate?",
      "options": [
        "It stays at 0.75",
        "It doubles"
      ],
      "correctAnswer": 0,
      "explanation": "Squaring this nonnegative likelihood preserves the location of its peak."
    },
    {
      "id": "maximum-likelihood-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Proposed success rate” to 0.6. Which value do you get for “Sequence likelihood” (rounded)?",
      "options": [
        "0",
        "0.0864"
      ],
      "correctAnswer": 1,
      "explanation": "At 0.6 the calculation gives 0.0864. The bars read good 1 = 0.6, good 2 = 0.6, good 3 = 0.6, fault = 0.4."
    },
    {
      "id": "maximum-likelihood-case",
      "type": "multiple-choice",
      "question": "You remember only the count of three good parts out of four. Does the best success rate change?",
      "options": [
        "Yes, it becomes one quarter",
        "No, all four orders have the same probability"
      ],
      "correctAnswer": 1,
      "explanation": "Multiplying the likelihood by four changes its height while keeping its peak."
    }
  ]
}
\`\`\`

## Summary

Fit the parameter by asking which candidate makes the observed data most likely. With many observations, add log probabilities to avoid multiplying tiny numbers.

## Glossary

- **Likelihood** — A score for a proposed parameter with the observations held fixed.

## References

[itl.nist.gov · Maximum Likelihood Estimation](https://www.itl.nist.gov/div898/handbook/apr/section4/apr412.htm)

## Related Concepts

Use a [binomial distribution](/topic/distributions-article) to predict the next batch. For an example where prior evidence also affects the estimate, see [Bayesian regression](/topic/bayesian-regression-article).
`;export{e as default};
