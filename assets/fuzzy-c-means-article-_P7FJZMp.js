const e=`---
id: fuzzy-c-means-article
title: "Fuzzy C-Means"
description: "How much can one observation belong to two groups?"
searchDescription: "Move a point between two groups and watch its membership change. Learn how fuzzy C-means represents customers who belong partly to several segments."
heroImage: /images/lessons/fuzzy-c-means.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 1973
    title: Fuzzy partitions
    description: Joseph Dunn
  - year: 1981
    title: Fuzzy objective functions
    description: James Bezdek
---

# Fuzzy C-Means

## Prerequisites

[K-Means Clustering](/topic/k-means-article)

## Evolution

### 1973: Fuzzy partitions

Dunn adapted a minimum-variance clustering objective to allow partial memberships. A point near a boundary could contribute to more than one group.

### 1981: Fuzzy objective functions

Bezdek developed fuzzy clustering through objective functions. The membership exponent affects how strongly uncertain assignments influence the fitted prototypes.

## Intuition

### Introduction

A shop sells kitchen tools and camping gear. A customer’s last ten purchases include eight kitchen items and two camping items. The shop wants to recommend products from both departments. How much weight should each get?

![A shopper with two camping purchases is two units from the kitchen center and eight from the camping center.](/images/lessons/fuzzy-c-means-example.svg)

### Membership

Count camping purchases. A shopper at 0 buys only kitchen tools. A shopper at 10 buys only camping gear. Use these as the first group centers.

\`\`\`learninglab
{"kind":"experiment","scene":"fuzzy-c-means","control":"Position","output":"Membership in left group","labels":["Left","Right"],"rows":[[0,1,0,1],[1,0.987804878,0.012195122,0.987804878],[2,0.941176471,0.0588235294,0.941176471],[3,0.844827586,0.155172414,0.844827586],[4,0.692307692,0.307692308,0.692307692],[5,0.5,0.5,0.5],[6,0.307692308,0.692307692,0.307692308],[7,0.155172414,0.844827586,0.155172414],[8,0.0588235294,0.941176471,0.0588235294],[9,0.012195122,0.987804878,0.012195122],[10,0,1,0]]}
\`\`\`

Move Position to 2. The kitchen group gets about 94% of the membership. At 5 the groups split it equally.

The 80% kitchen purchase share describes the basket. The 94% membership measures how close that basket is to each center under the rule we chose.

### Updating centers

Each shopper pulls on both centers in proportion to a power of their membership. Recalculate the memberships after the centers move. Repeat until the changes become small.

## Mathematics

### Membership Weights

A shopper buys two camping items in ten purchases. The kitchen center is at 0 and the camping center at 10. The lines show the two distances.

![A shopper with two camping purchases is two units from the kitchen center and eight from the camping center.](/images/lessons/fuzzy-c-means-example.svg)

Let $u$ be the kitchen membership. The camping membership is $1-u$. Give each membership an exponent of two. Multiply each squared membership by the corresponding squared distance and add.

$$J(u)=4u^2+64(1-u)^2$$

The minimum occurs where the derivative is zero.

$$8u-128(1-u)=0\\quad\\Rightarrow\\quad u=16/17$$

The shopper gives the kitchen group about 94.1% and camping about 5.9%. At position 5 the two distances match.

\`\`\`learninglab
{"kind":"experiment","control":"Position","output":"Membership in left group","rows":[[0,1],[1,0.987804878],[2,0.941176471],[3,0.844827586],[4,0.692307692],[5,0.5],[6,0.307692308],[7,0.155172414],[8,0.0588235294],[9,0.012195122],[10,0]],"calculation":"Left share at {x} = (10 − {x})² / (({x})² + (10 − {x})²) ≈ {y}."}
\`\`\`

### Updating Centers

A shopper at 2 contributes a weight of $(16/17)^2$ to the kitchen center. A shopper at 5 contributes $(1/2)^2$. Using only these two shoppers, the new kitchen center is

$$\\frac{2(16/17)^2+5(1/2)^2}{(16/17)^2+(1/2)^2}\\approx2.66.$$

### Objective Function

For shopper $i$ and center $k$, write $u_{ik}$ for membership. Each shopper’s memberships sum to one. The exponent $m>1$ controls how spread out the memberships are.

$$J_m=\\sum_i\\sum_k u_{ik}^m\\|x_i-c_k\\|^2$$

Alternate between minimizing this cost over memberships and over centers. Each center becomes a weighted average with weights $u_{ik}^m$.

## In Practice

### Customer Segments

Compare shoppers with 1, 2, 5, 8 and 9 camping items in their last ten purchases. The middle shopper pulls both centers inward. Change that basket from 5 to 3 and check which center moves more.

### Interpreting Membership

A shopper with five items from each department receives equal membership when the centers are at 0 and 10. That alone tells us little about the next purchase. Check forecasts against actual purchases before using them as [calibrated probabilities](/topic/calibration-article).

Even an observation far from every center has to distribute its full membership. Inspect the distances as well as the shares.

## Implementation

### Python

Each row represents a shopper. The first column gives kitchen membership. Print the initial shares before updating the centers. An exact match gets all the weight, split equally if centers coincide.

\`\`\`python
import numpy as np

x = np.array([1., 2., 5., 8., 9.])
c = np.array([0., 10.])

def memberships(c):
    squared = (x[:, None] - c)**2
    exact = squared == 0
    w = 1 / np.where(exact, 1, squared)
    w = np.where(exact.any(axis=1, keepdims=True), exact, w)
    return w / w.sum(axis=1, keepdims=True)

print(memberships(c).round(3))
for _ in range(100):
    weights = memberships(c)**2
    new = (weights.T @ x) / weights.sum(axis=0)
    shift = max(abs(new - c))
    c = new
    if shift < 1e-8:
        break
print("Centers", c, "memberships", memberships(c).round(3))
\`\`\`

## Test Yourself

### Quiz

\`\`\`quiz
{
  "id": "fuzzy-c-means-quiz",
  "title": "Fuzzy C-Means · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "fuzzy-c-means-1",
      "type": "multiple-choice",
      "question": "With centers at 0 and 10, where are both memberships equal?",
      "options": [
        "5",
        "2"
      ],
      "correctAnswer": 0,
      "explanation": "At the midpoint both distances are equal."
    },
    {
      "id": "fuzzy-c-means-2",
      "type": "multiple-choice",
      "question": "Does buying eight kitchen items in ten purchases guarantee kitchen membership of 0.8?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "The distances, centers and exponent determine membership."
    },
    {
      "id": "fuzzy-c-means-case",
      "type": "multiple-choice",
      "question": "A shopper has membership 0.5. With exponent two, what weight enters the center update?",
      "options": [
        "0.5",
        "0.25",
        "1"
      ],
      "correctAnswer": 1,
      "explanation": "Squaring 0.5 gives 0.25."
    },
    {
      "id": "fuzzy-c-means-article-worked-0",
      "type": "multiple-choice",
      "question": "What do a shopper’s memberships sum to even when all centers are distant?",
      "options": [
        "1",
        "0",
        "The nearest distance"
      ],
      "correctAnswer": 0,
      "explanation": "The model distributes a unit of membership across all centers."
    },
    {
      "id": "fuzzy-c-means-article-worked-1",
      "type": "multiple-choice",
      "question": "Does a kitchen membership of 0.94 establish a 94% chance of buying another kitchen item?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "Membership measures relative closeness. A purchase forecast needs separate validation."
    }
  ]
}
\`\`\`

## Summary

Fuzzy c-means alternates between updating memberships and moving centers. A point can influence several centers at once.

## Glossary

- **Fuzzifier** — The exponent controlling how diffuse memberships can become.

## References

[scikit-fuzzy.readthedocs.io · Fuzzy C-Means](https://scikit-fuzzy.readthedocs.io/en/latest/auto_examples/plot_cmeans.html)

## Related Concepts

Compare those memberships with the single assignment in [K-means](/topic/k-means-article) and the probabilities from a [Gaussian mixture model](/topic/gaussian-mixtures-article).
`;export{e as default};
