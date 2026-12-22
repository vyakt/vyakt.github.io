const e=`---
id: hdbscan-article
title: "HDBSCAN"
description: "Can a sparse bridge keep two dense groups together?"
searchDescription: "Can a sparse bridge connect two dense groups? Change a core distance and calculate mutual reachability to see how HDBSCAN handles uneven density."
heroImage: /images/lessons/hdbscan.svg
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
  - year: 2013
    title: A hierarchy of densities
    description: Campello, Moulavi and Sander
---

# HDBSCAN

## Prerequisites

[OPTICS](/topic/optics-article)

## Evolution

### 1996: Density-connected regions

DBSCAN linked observations through neighborhoods containing enough points. Sparse observations could remain outside every cluster.

### 1999: Ordering by reachability

OPTICS recorded an ordering and reachability values to expose density structure over a range of distances. Valleys in the ordering can reveal nested groups.

### 2013: A hierarchy of densities

Their hierarchical density method built clusters across density levels. Stability offered a way to choose groups that persist over a meaningful part of the hierarchy.

## Intuition

A short chain of scattered observations can connect two clouds. HDBSCAN asks how dense the neighborhood is at both ends of a connection before it trusts that short link.

\`\`\`learninglab
{"kind":"experiment","scene":"hdbscan","control":"Second core distance","output":"Mutual reachability","labels":["Direct","Core A","Core B"],"rows":[[0.5,1,2,0.5,2],[1,1,2,1,2],[1.5,1,2,1.5,2],[2,1,2,2,2],[3,1,2,3,3],[4,1,2,4,4],[5,1,2,5,5],[6,1,2,6,6]]}
\`\`\`

### Can a sparse bridge keep two dense groups together?

Two nearby points are one unit apart. The first has core distance two. Make the second point more isolated. Its neighborhood starts to determine the cost of their connection.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Second core distance","output":"Mutual reachability","rows":[[0.5,2],[1,2],[1.5,2],[2,2],[3,3],[4,4],[5,5],[6,6]],"calculation":"Mutual reachability = max(1, 2, {x}) = {y}."}
\`\`\`

### Turn a sparse link into an expensive edge

The two points are one unit apart. The first needs a radius of two to find enough neighbors. If the second needs four, a radius of two is insufficient for that endpoint.

Taking the largest of the three distances gives four. A minimum spanning tree connects the observations using these adjusted costs. Cutting its longest edges first separates groups supported only by sparse links.

Track branches as the density requirement increases. Small fragments drop out when the hierarchy is condensed. A long-lived group with many members can earn more stability than several short-lived descendants.

The core distances c depend on the chosen minimum sample count. Taking the maximum over both endpoints and their separation makes this cost symmetric.

$$d_{\\rm mr}(a,b)=\\max\\{c(a),c(b),d(a,b)\\}$$

## In Practice

### HDBSCAN in practice

Condense the hierarchy using a minimum cluster size. Select groups that persist across density levels. Inspect noise labels and membership strengths before naming clusters.

### Where it can go wrong

Many small groups can disappear when minimum cluster size is large. Membership strengths depend on the fitted hierarchy.

## Implementation

### Reproduce the chart

The input is **second core distance**. Each line prints the input, the measurements (Direct, Core A, Core B) and the result (mutual reachability).

\`\`\`python
def experiment(x):
    bars = [1, 2, x]
    result = max(bars)
    return bars, result

for x in [0.5, 1, 1.5, 2, 3, 4, 5, 6]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Compare labels and model.probabilities_ after changing the minimum cluster size. A weak membership signals that a row leaves its cluster early. A noise label alone cannot establish a data error.

\`\`\`python
from sklearn.datasets import make_blobs
X, labels = make_blobs(n_samples=90, centers=3, cluster_std=0.5, random_state=42)
from sklearn.cluster import HDBSCAN
from collections import Counter
model = HDBSCAN(min_cluster_size=8)
print(Counter(model.fit_predict(X).tolist()))  # -1 means noise
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "hdbscan-quiz",
  "title": "HDBSCAN · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "hdbscan-1",
      "type": "multiple-choice",
      "question": "Which endpoint can raise the edge cost?",
      "options": [
        "Only the first endpoint",
        "Either endpoint"
      ],
      "correctAnswer": 1,
      "explanation": "Mutual reachability takes the largest of the direct distance and both core distances. Either endpoint can therefore set the cost."
    },
    {
      "id": "hdbscan-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Second core distance” to 3. Which value do you get for “Mutual reachability” (rounded)?",
      "options": [
        "3",
        "2"
      ],
      "correctAnswer": 0,
      "explanation": "At 3 the calculation gives 3. The bars read direct = 1, core a = 2, core b = 3."
    },
    {
      "id": "hdbscan-case",
      "type": "multiple-choice",
      "question": "A close pair has one endpoint in a very sparse area. What can make their edge expensive?",
      "options": [
        "The small direct distance by itself",
        "The sparse endpoint’s large core distance"
      ],
      "correctAnswer": 1,
      "explanation": "Mutual reachability takes the maximum of the two core distances and the separation."
    }
  ]
}
\`\`\`

## Summary

HDBSCAN builds a hierarchy from density-adjusted distances. It condenses small branches and scores how long groups persist across density levels.

## Glossary

- **Mutual reachability** — A symmetric distance that accounts for density at both endpoints.

## References

[scikit-learn.org · HDBSCAN](https://scikit-learn.org/stable/modules/clustering.html)

## Related Concepts

Start with the neighborhood rule in [DBSCAN](/topic/dbscan-article). Then read an [OPTICS reachability plot](/topic/optics-article) to find the gaps between dense regions.
`;export{e as default};
