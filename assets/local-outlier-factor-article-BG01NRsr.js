const e=`---
id: local-outlier-factor-article
title: "Local Outlier Factor (LOF)"
description: "Is a quiet street unusual in this neighborhood?"
searchDescription: "Is a quiet shop unusual for its neighborhood? Change its local density and calculate the Local Outlier Factor score relative to nearby shops."
heroImage: /images/lessons/local-outlier-factor.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - anomaly-detection
timeline:
  - year: 1996
    title: Density-connected regions
    description: Ester and colleagues
  - year: 2000
    title: Local outlier factors
    description: Breunig and colleagues
---

# Local Outlier Factor (LOF)

## Prerequisites

[K-Nearest Neighbors](/topic/knn-article)

## Evolution

### 1996: Density-connected regions

DBSCAN linked observations through neighborhoods containing enough points. Sparse observations could remain outside every cluster.

### 2000: Local outlier factors

LOF compared the local reachability density of each observation with that of its neighbors. A sparse region could have a different standard of normality from a dense one.

## Intuition

A shop in a rural market may have fewer nearby shops than an urban one. A single global distance cutoff can flag the whole market. LOF compares each shop with the density its own neighbors experience.

\`\`\`learninglab
{"kind":"experiment","scene":"local-outlier-factor","control":"Shop density","output":"Local outlier factor","labels":["Ratio A","Ratio B","Ratio C"],"rows":[[0.5,6,8,10,8],[1,3,4,5,4],[1.5,2,2.66666667,3.33333333,2.66666667],[2,1.5,2,2.5,2],[3,1,1.33333333,1.66666667,1.33333333],[4,0.75,1,1.25,1],[5,0.6,0.8,1,0.8],[6,0.5,0.666666667,0.833333333,0.666666667],[8,0.375,0.5,0.625,0.5]]}
\`\`\`

### Is a quiet street unusual in this neighborhood?

The neighbors of a shop have local densities 3, 4 and 5. Move the shop’s density. Compare its crowding with nearby shops instead of using a citywide average.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Shop density","output":"Local outlier factor","rows":[[0.5,8],[1,4],[1.5,2.66666667],[2,2],[3,1.33333333],[4,1],[5,0.8],[6,0.666666667],[8,0.5]],"calculation":"LOF = (3 + 4 + 5) / (3 × {x}) ≈ {y}."}
\`\`\`

### Why compare densities locally?

Around each shop find its nearest neighbors. When measuring distance to a neighbor, use at least that neighbor’s own neighborhood radius.

This prevents a pile of very close points from creating arbitrarily small distances in an otherwise spread-out group.

Average those adjusted distances and take the reciprocal. This gives local reachability density. If the shop’s density is 2, its neighboring densities of 3, 4 and 5 give ratios of 1.5, 2 and 2.5.

The average ratio is 2. Its neighbors are twice as dense on average. Raise the shop density to four and the ratio falls to one. A different neighborhood size can change all four density estimates.

The neighborhood N contains the points that contribute to the comparison. LRD means local reachability density. Point p supplies the common denominator for all the ratios.

$$LOF_k(p)=\\frac{1}{|N_k|}\\sum_{q\\in N_k}\\frac{LRD_k(q)}{LRD_k(p)}$$

## In Practice

### LOF in practice

Try several neighborhood sizes. A small neighborhood detects local gaps. A larger one can treat a whole small group as unusual. Use novelty mode when scoring new observations.

### Where it can go wrong

Duplicate points can make distance estimates unstable. A cluster of anomalies may look ordinary to its own members.

## Implementation

### Reproduce the chart

The input is **shop density**. Each line prints the input, the measurements (Ratio A, Ratio B, Ratio C) and the result (local outlier factor).

\`\`\`python
def experiment(x):
    bars = [d / x for d in [3, 4, 5]]
    result = sum(bars) / 3
    return bars, result

for x in [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Inspect model.negative_outlier_factor_ on the training rows. The most negative responses are the most unusual. For future observations, use novelty mode and fit on a separate reference sample.

\`\`\`python
from sklearn.datasets import make_blobs
X, labels = make_blobs(n_samples=90, centers=3, cluster_std=0.5, random_state=42)
import numpy as np
from sklearn import neighbors
X = np.vstack([X, [30, 30]])
model = neighbors.LocalOutlierFactor(n_neighbors=8)
flags = model.fit_predict(X)
print("Flagged rows", np.where(flags == -1)[0])
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "local-outlier-factor-quiz",
  "title": "LOF · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "local-outlier-factor-1",
      "type": "multiple-choice",
      "question": "At what density is this shop typical by the average ratio?",
      "options": [
        "2",
        "4"
      ],
      "correctAnswer": 1,
      "explanation": "The neighbors have average density 4. Dividing 4 by the shop’s own density gives the typical ratio of 1 when that density is also 4."
    },
    {
      "id": "local-outlier-factor-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Shop density” to 3. Which value do you get for “Local outlier factor” (rounded)?",
      "options": [
        "1.3333",
        "8"
      ],
      "correctAnswer": 0,
      "explanation": "At 3 the calculation gives 1.3333. The bars read ratio a = 1, ratio b = 1.3333, ratio c = 1.6667."
    },
    {
      "id": "local-outlier-factor-case",
      "type": "multiple-choice",
      "question": "A shop and all of its neighbors have the same low density. What is the shop’s LOF?",
      "options": [
        "One",
        "Close to zero"
      ],
      "correctAnswer": 0,
      "explanation": "Each density ratio equals one even though the whole region is sparse."
    }
  ]
}
\`\`\`

## Summary

LOF compares local density with the density of nearby points. A sparse group can still look ordinary when its members have similar densities.

## Glossary

- **Local density ratio** — Neighbor density divided by the density at the candidate point.

## References

[scikit-learn.org · Local Outlier Factor (LOF)](https://scikit-learn.org/stable/modules/outlier_detection.html)

## Related Concepts

Check how [distance](/topic/distance-measures-article) defines a neighborhood. For a different way to find unusual observations, trace the random splits in [Isolation Forest](/topic/isolation-forest-article).
`;export{e as default};
