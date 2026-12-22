const e=`---
id: optics-article
title: "OPTICS"
description: "Why does a reachability plot have valleys?"
searchDescription: "Why do valleys appear in an OPTICS reachability plot? Change the distance to a neighbor and trace the calculation that reveals clusters of different densities."
heroImage: /images/lessons/optics.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 1996
    title: Density-connected regions
    description: Ester and colleagues
  - year: 1999
    title: Ordering by reachability
    description: Ankerst and colleagues
---

# OPTICS

## Prerequisites

[DBSCAN](/topic/dbscan-article)

## Evolution

### 1996: Density-connected regions

DBSCAN linked observations through neighborhoods containing enough points. Sparse observations could remain outside every cluster.

### 1999: Ordering by reachability

OPTICS recorded an ordering and reachability values to expose density structure over a range of distances. Valleys in the ordering can reveal nested groups.

## Intuition

A dense town and a sparse village may need different neighborhood radii. OPTICS visits points in an order that records the cost of reaching them. You can examine several density levels from the same ordering.

\`\`\`learninglab
{"kind":"experiment","scene":"optics","control":"Neighbor distance","output":"Candidate reachability","labels":["Core distance","Direct distance"],"rows":[[0,2,0,2],[0.5,2,0.5,2],[1,2,1,2],[1.5,2,1.5,2],[2,2,2,2],[3,2,3,3],[4,2,4,4],[5,2,5,5],[6,2,6,6]]}
\`\`\`

### Why does a reachability plot have valleys?

A core point has core distance two. Move a candidate neighbor away. The proposed reachability stays flat until the gap exceeds two.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Neighbor distance","output":"Candidate reachability","rows":[[0,2],[0.5,2],[1,2],[1.5,2],[2,2],[3,3],[4,4],[5,5],[6,6]],"calculation":"Proposed reachability = max(2, {x}) = {y}."}
\`\`\`

### Why the larger distance wins

A point becomes a core point once its neighborhood contains the required number of observations. In this example that takes a radius of two. A candidate one unit away still needs a radius of two for this core to reach it.

Move the candidate to three units. Now the radius must cover the separation as well. The proposal is three. If another processed core offers a smaller proposal, keep the smaller value.

Visit the unprocessed candidate with the lowest current proposal and update its neighbors. A sequence of low values forms a valley in the reachability plot. A jump suggests a boundary.

Point p must be a core point for this proposal. Its core distance c sets a floor on the reachability of q. Reversing the direction can change that floor.

$$r(q\\mid p)=\\max\\{c(p),d(p,q)\\}$$

## In Practice

### OPTICS in practice

Plot reachability in visit order. Low stretches suggest dense regions. Extract clusters using a distance cut or a steep-change rule. Compare several minimum sample counts.

### Where it can go wrong

This chart shows one proposal. The full ordering depends on other core points. Tall values can mark transitions as well as isolated observations.

## Implementation

### Reproduce the chart

The input is **neighbor distance**. Each line prints the input, the measurements (Core distance, Direct distance) and the result (candidate reachability).

\`\`\`python
def experiment(x):
    bars = [2, x]
    result = max(bars)
    return bars, result

for x in [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Inspect model.reachability_[model.ordering_] in visit order. Vary the extraction radius while holding the minimum sample count fixed. Watch which low valleys remain distinct and which points get the noise label.

\`\`\`python
from sklearn.datasets import make_blobs
X, labels = make_blobs(n_samples=90, centers=3, cluster_std=0.5, random_state=42)
from sklearn.cluster import OPTICS
from collections import Counter
model = OPTICS(min_samples=6, cluster_method="dbscan", eps=1.2)
print(Counter(model.fit_predict(X).tolist()))  # -1 means noise
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "optics-quiz",
  "title": "OPTICS · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "optics-1",
      "type": "multiple-choice",
      "question": "At direct distance one what value does this source propose?",
      "options": [
        "2",
        "1"
      ],
      "correctAnswer": 0,
      "explanation": "Reachability uses the larger of the source core distance and the direct distance. The maximum of 2 and 1 is 2."
    },
    {
      "id": "optics-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Neighbor distance” to 2. Which value do you get for “Candidate reachability” (rounded)?",
      "options": [
        "3",
        "2"
      ],
      "correctAnswer": 1,
      "explanation": "At 2 the calculation gives 2. The bars read core distance = 2, direct distance = 2."
    },
    {
      "id": "optics-case",
      "type": "multiple-choice",
      "question": "A second core can reach a pending point at cost three instead of five. Which proposal survives?",
      "options": [
        "Three",
        "Five"
      ],
      "correctAnswer": 0,
      "explanation": "The algorithm keeps the cheapest available route to that point."
    }
  ]
}
\`\`\`

## Summary

OPTICS orders points by density connectivity. Valleys in its reachability plot suggest clusters and a horizontal cut extracts groups at one scale.

## Glossary

- **Reachability** — A distance to a candidate constrained by the source density.

## References

[scikit-learn.org · OPTICS](https://scikit-learn.org/stable/modules/clustering.html)

## Related Concepts

Start with the core points in [DBSCAN](/topic/dbscan-article). To follow groups through a hierarchy of density levels, explore [HDBSCAN](/topic/hdbscan-article).
`;export{e as default};
