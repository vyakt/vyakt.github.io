const e=`---
id: gaussian-mixtures-article
title: "Gaussian Mixture Models"
description: Two machines produce similar readings. Can you estimate which machine produced a particular measurement?
searchDescription: "Two machines produce overlapping readings. Use a Gaussian mixture model to estimate how likely each machine is to have produced a particular reading."
heroImage: /images/lessons/gaussian-mixtures.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - mixture
timeline:
  - year: 1894
    title: A mixture of populations
    description: Karl Pearson
  - year: 1977
    title: Expectation maximization
    description: Dempster, Laird and Rubin
---

# Gaussian Mixture Models

## Prerequisites

[Probability](/topic/probability-article) · [K Means](/topic/k-means-article)

## Evolution

### 1894: A mixture of populations

Pearson used a mixture of normal distributions to study variation in measurements of crabs.

### 1977: Expectation maximization

EM gave a common framework for fitting models when part of each observation is missing. Here the missing part is the source of each reading.

## Intuition

### Introduction

A factory records the vibration of each part as it leaves the line. A fault erases the machine ID. Machine A usually reads near 2 and B near 6. The next part reads 4. Which machine made it?

![The readings of machines A and B peak at 2 and 6. The curves cross at 4.](/images/lessons/gaussian-mixtures-example.svg)

### Overlap

Both machines have a standard deviation of 1. If each makes half the parts, a reading of 4 gives equal support to both machines.

Now suppose A makes eight parts in every ten. Even at the midpoint, A is the more likely source.

\`\`\`learninglab
{"kind":"bells"}
\`\`\`

Keep Observation at 4 and set Left share to 0.8. A gets 80% of the weight. Move to 5. The reading now favors B despite its smaller share of production.

### Responsibilities

The model calls these weights **responsibilities**. A part can contribute to the estimated average of both machines. Its influence on each depends on its weight.

## Mathematics

### Responsibilities

Machines A and B make equal numbers of parts. Their readings have means 2 and 6 and standard deviation 1. Compare the heights of the curves at a reading of 3.

![The readings of machines A and B peak at 2 and 6. The curves cross at 4.](/images/lessons/gaussian-mixtures-example.svg)

The reading is one unit from A and three from B. A Gaussian density with unit variance falls in proportion to $e^{-d^2/2}$ at distance $d$ from its mean. Divide B’s height by A’s to get $e^{-(9-1)/2}=e^{-4}$. A’s share of their combined height is $1/(1+e^{-4})$, about 98.2%.

\`\`\`learninglab
{"kind":"mixture"}
\`\`\`

Write $\\pi_j$ for the fraction produced by source $j$ and $g_j(x)$ for its Gaussian density. Multiply each density by the source’s share. Divide by the total.

$$r_{ij}=\\frac{\\pi_jg_j(x_i)}{\\sum_k\\pi_kg_k(x_i)}$$

### Expectation-Maximization

Start with guesses for the means, variances and shares. In the E step, calculate the responsibilities. In the M step, count each point in proportion to its responsibility.

$$N_j=\\sum_i r_{ij},\\quad \\mu_j=\\frac{\\sum_i r_{ij}x_i}{N_j},\\quad \\pi_j=N_j/n$$

Update each variance using the same weights on squared distances to the new mean. Repeat until the log likelihood settles. In several dimensions a covariance matrix describes the spread and orientation.

### Updating the Mean

Suppose the observations 1, 3 and 8 receive responsibilities 0.9, 0.8 and 0.1 for component A. Their effective count is 1.8. Its updated mixture share is 1.8/3 = 0.6.

Multiply each value by its responsibility. The weighted total is 0.9 + 2.4 + 0.8 = 4.1. The updated mean is 4.1/1.8, about 2.28. Use that new mean to compute the weighted squared deviations.

The second component gets the remaining responsibilities. With the new shares, means and variances, recompute every responsibility. This alternation is expectation-maximization. Different starting points can lead to different final fits.

## In Practice

### Model Selection

Compare held-out log likelihood or the Bayesian information criterion (BIC). Smaller BIC favors a good fit with fewer parameters. Try several starts because different initial means can give different fits.

### Small Components

A Gaussian can shrink around a single reading and give it enormous density. Inspect effective counts and the smallest [covariance](/topic/covariance-article) eigenvalues. Set a small positive floor on the variance. With few examples and many features, try diagonal covariances.

Check fitted groups against parts with known IDs before naming them after machines. A single machine running at different speeds could produce several peaks.

## Implementation

### Scikit-learn

Simulate 200 readings per machine. Sort the fitted components by their means so the first column always represents the lower peak.

\`\`\`python
import numpy as np
from sklearn.mixture import GaussianMixture

rng = np.random.default_rng(42)
X = np.r_[rng.normal(2, 1, 200), rng.normal(6, 1, 200)][:, None]
for k in (1, 2, 3):
    model = GaussianMixture(k, n_init=5, random_state=7).fit(X)
    print(k, "BIC", round(model.bic(X), 1))
    if k == 2:
        order = model.means_.ravel().argsort()
        print(model.means_[order])
        print(model.predict_proba([[3], [4], [5]])[:, order])
\`\`\`

The simulated sample has its own mean and spread. Compare its weights at 4 with the exact 50–50 case in the chart.

## Test Yourself

### Quiz

\`\`\`quiz
{
  "id": "gaussian-mixtures-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "gaussian-mixtures-0",
      "type": "multiple-choice",
      "question": "What do the responsibilities for one observation sum to?",
      "options": [
        "The number of components",
        "Its distance to the mean",
        "1"
      ],
      "correctAnswer": 2,
      "explanation": "We divide each weighted density by their total."
    },
    {
      "id": "gaussian-mixtures-1",
      "type": "multiple-choice",
      "question": "When the two densities match, what determines their relative weights?",
      "options": [
        "The component shares",
        "The row number",
        "The number of features"
      ],
      "correctAnswer": 0,
      "explanation": "Each component score is its share times its density. When the densities are equal and positive, they cancel during normalization."
    },
    {
      "id": "gaussian-mixtures-2",
      "type": "multiple-choice",
      "question": "What does the M step update?",
      "options": [
        "The measured values",
        "The parameters of the components",
        "The number of rows"
      ],
      "correctAnswer": 1,
      "explanation": "Each observation contributes according to its responsibility."
    },
    {
      "id": "gaussian-mixtures-article-worked-0",
      "type": "multiple-choice",
      "question": "Both machines have unit variance and equal production shares. Which mean gets more weight for a reading of 3?",
      "options": [
        "2",
        "6",
        "Both equally"
      ],
      "correctAnswer": 0,
      "explanation": "The reading is one unit from 2 and three from 6."
    },
    {
      "id": "gaussian-mixtures-article-worked-1",
      "type": "multiple-choice",
      "question": "A component receives weights 0.9, 0.8 and 0.1 for three parts. What is its updated share?",
      "options": [
        "0.9",
        "0.6",
        "1.8"
      ],
      "correctAnswer": 1,
      "explanation": "Divide the effective count of 1.8 by three parts."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Fit a collection of Gaussian densities. Estimate the source weights for each reading. Use those weights to update the curves.

## Glossary

- **Responsibility**. The estimated probability that one component generated a point.
- **Covariance**. The way features vary together within a component.
- **EM**. Alternating estimates of missing memberships and model parameters.

## References

[Scikit-learn guide to Gaussian Mixture Models](https://scikit-learn.org/stable/modules/mixture.html)

## Related Concepts

Compare a mixture’s probabilities with [fuzzy C-means memberships](/topic/fuzzy-c-means-article). For a single nearest-center assignment, try [K-means](/topic/k-means-article).
`;export{e as default};
