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

A customer buys both camping gear and kitchen equipment. A single segment label loses that mixture. Fuzzy c-means gives the customer a share in each group and uses those shares when moving the group centers.

\`\`\`learninglab
{"kind":"experiment","scene":"fuzzy-c-means","control":"Position","output":"Membership in left group","labels":["Left","Right"],"rows":[[0,1,0,1],[1,0.987804878,0.012195122,0.987804878],[2,0.941176471,0.0588235294,0.941176471],[3,0.844827586,0.155172414,0.844827586],[4,0.692307692,0.307692308,0.692307692],[5,0.5,0.5,0.5],[6,0.307692308,0.692307692,0.307692308],[7,0.155172414,0.844827586,0.155172414],[8,0.0588235294,0.941176471,0.0588235294],[9,0.012195122,0.987804878,0.012195122],[10,0,1,0]]}
\`\`\`

### How much can one observation belong to two groups?

Place two centers at 0 and 10. Slide an observation between them. The two membership weights always add to one.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Position","output":"Membership in left group","rows":[[0,1],[1,0.987804878],[2,0.941176471],[3,0.844827586],[4,0.692307692],[5,0.5],[6,0.307692308],[7,0.155172414],[8,0.0588235294],[9,0.012195122],[10,0]],"calculation":"Left share at {x} = (10 − {x})² / (({x})² + (10 − {x})²) ≈ {y}."}
\`\`\`

### Derive the share of the left center

Let u be the left membership. The right membership is 1−u. At position 2 the distances to the centers are 2 and 8. With exponent two, the cost is 4u² + 64(1−u)².

Differentiate to get 8u − 128(1−u). Setting this to zero gives u = 16/17. At the midpoint both squared distances are 25, so each membership becomes one half.

Hold memberships fixed and minimize over a center instead. Its new position is a weighted mean with squared memberships as weights. Alternate the two updates until the movement becomes small.

Membership u links observation i to center k. For each observation the memberships sum to one. Larger exponents m above one generally spread the memberships more evenly.

$$J_m=\\sum_i\\sum_k u_{ik}^m\\|x_i-c_k\\|^2$$

## In Practice

### Fuzzy C-Means in practice

Alternate membership updates and center updates weighted by membership raised to m. Try multiple starts and inspect points with nearly equal weights.

### Where it can go wrong

Weights express relative closeness. Even a point far from every center must distribute one unit of membership. They need not be [calibrated probabilities](/topic/calibration-article).

## Implementation

### Reproduce the chart

The input is **position**. Each line prints the input, the measurements (Left, Right) and the result (membership in left group).

\`\`\`python
def experiment(x):
    left = (10 - x) ** 2 / (x * x + (10 - x) ** 2)
    bars = [left, 1 - left]
    result = left
    return bars, result

for x in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The middle observation pulls both centers inward. Change it from 5 to 3 and rerun. These shares come from distances and a chosen exponent. They have no automatic interpretation as calibrated class probabilities.

\`\`\`python
import numpy as np
x = np.array([1., 2., 5., 8., 9.])
c = np.array([0., 10.])
def memberships(c):
    squared = (x[:, None] - c)**2
    w = 1 / np.maximum(squared, 1e-12)
    return w / w.sum(axis=1, keepdims=True)
for _ in range(20):
    weights = memberships(c)**2
    c = (weights.T @ x) / weights.sum(axis=0)
print("Centers", c, "memberships", memberships(c).round(3))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "fuzzy-c-means-quiz",
  "title": "Fuzzy C-Means · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "fuzzy-c-means-1",
      "type": "multiple-choice",
      "question": "Where are both memberships equal?",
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
      "question": "In the experiment, set “Position” to 5. Which value do you get for “Membership in left group” (rounded)?",
      "options": [
        "1",
        "0.5"
      ],
      "correctAnswer": 1,
      "explanation": "At 5 the calculation gives 0.5. The bars read left = 0.5, right = 0.5."
    },
    {
      "id": "fuzzy-c-means-case",
      "type": "multiple-choice",
      "question": "What happens to a point exactly halfway between two centers in this example?",
      "options": [
        "It is removed as noise",
        "It contributes equally to both updates"
      ],
      "correctAnswer": 1,
      "explanation": "The two distances and therefore the membership weights are equal."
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
