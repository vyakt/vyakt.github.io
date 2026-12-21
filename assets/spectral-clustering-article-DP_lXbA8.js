const e=`---
id: spectral-clustering-article
title: "Spectral Clustering"
description: "What makes a bridge between groups expensive to cut?"
searchDescription: "Connect two groups of friends with one bridge. Change its weight and calculate the cost of separating the groups to explore spectral clustering."
heroImage: /images/lessons/spectral-clustering.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 2000
    title: Normalized cuts
    description: Jianbo Shi and Jitendra Malik
  - year: 2002
    title: Clustering in spectral coordinates
    description: Ng, Jordan and Weiss
---

# Spectral Clustering

## Prerequisites

[Eigenvalues, Eigenvectors and SVD](/topic/eigenvectors-svd-article)

## Evolution

### 2000: Normalized cuts

The authors cast image segmentation as a graph partition. Scaling the cut by the volume on either side reduces the temptation to split off a single weakly connected vertex.

### 2002: Clustering in spectral coordinates

Their algorithm used a set of eigenvectors of a normalized similarity matrix to represent observations. A familiar clustering algorithm could then group the transformed rows.

## Intuition

Two groups of friends meet often within their group. Just one friendship connects the groups. The seating plan should keep strong friendships together even if people’s coordinates on a map tell a different story.

\`\`\`learninglab
{"kind":"experiment","scene":"spectral-clustering","control":"Bridge weight","output":"Normalized triangle cut","labels":["Bridge","Internal volume"],"rows":[[0,0,6,0],[0.1,0.1,6,0.0327868852],[0.25,0.25,6,0.08],[0.5,0.5,6,0.153846154],[1,1,6,0.285714286],[2,2,6,0.5],[3,3,6,0.666666667],[4,4,6,0.8],[6,6,6,1]]}
\`\`\`

### What makes a bridge between groups expensive to cut?

Two triangles have unit internal edges. Join them by a single edge of adjustable weight. Watch the cost of separating the triangles as the bridge gets stronger.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Bridge weight","output":"Normalized triangle cut","rows":[[0,0],[0.1,0.0327868852],[0.25,0.08],[0.5,0.153846154],[1,0.285714286],[2,0.5],[3,0.666666667],[4,0.8],[6,1]],"calculation":"Normalized cut = 2 × {x} / (6 + {x}) ≈ {y}."}
\`\`\`

### From a bridge to a graph partition

Each triangle has three internal edges. Counting the weight touching each vertex counts every internal edge twice. A bridge of weight one raises the volume of each triangle from six to seven.

Cutting the bridge costs one. Divide that cost by each side’s volume and add. The normalized cut is 2/7. Isolating a corner of degree two costs 2/2 + 2/12, a much worse score.

Exhaustive partition search becomes expensive. A spectral relaxation allows continuous assignments. Compute low-eigenvalue directions of the normalized graph Laplacian, represent each vertex by its row and cluster those rows.

The crossing weight w counts each edge connecting A to B once. Each volume v sums all degrees on its side. An isolated vertex with degree zero needs special handling before normalization.

$$\\operatorname{Ncut}(A,B)=w(A,B)\\left(\\frac{1}{v_A}+\\frac{1}{v_B}\\right)$$

## In Practice

### Spectral in practice

Build a similarity graph, compute a few low-frequency [eigenvectors](/topic/eigenvectors-svd-article) of a normalized Laplacian and cluster the embedded rows.

Try curved clusters where coordinate means are misleading.

### Where it can go wrong

The graph determines what counts as nearby. Too few neighbors can disconnect it. A dense graph can be costly to store.

## Implementation

### Reproduce the chart

The input is **bridge weight**. Each line prints the input, the measurements (Bridge, Internal volume) and the result (normalized triangle cut).

\`\`\`python
def experiment(x):
    bars = [x, 6]
    result = 2 * x / sum(bars)
    return bars, result

for x in [0, 0.1, 0.25, 0.5, 1, 2, 3, 4, 6]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The nearest-neighbor graph may already contain disconnected components. Inspect them before adjusting the cluster count. Increasing the neighbor count can reconnect the graph and also introduce unwanted shortcuts.

\`\`\`python
from sklearn.datasets import make_blobs
X, labels = make_blobs(n_samples=90, centers=3, cluster_std=0.5, random_state=42)
from sklearn.cluster import SpectralClustering
from collections import Counter
model = SpectralClustering(n_clusters=3, affinity="nearest_neighbors", random_state=42)
print(Counter(model.fit_predict(X).tolist()))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "spectral-clustering-quiz",
  "title": "Spectral · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "spectral-clustering-1",
      "type": "multiple-choice",
      "question": "What is the triangle cut cost if the bridge disappears?",
      "options": [
        "Two",
        "Zero"
      ],
      "correctAnswer": 1,
      "explanation": "There is no edge crossing the partition."
    },
    {
      "id": "spectral-clustering-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Bridge weight” to 1. Which value do you get for “Normalized triangle cut” (rounded)?",
      "options": [
        "0.28571",
        "0"
      ],
      "correctAnswer": 0,
      "explanation": "At 1 the calculation gives 0.28571. The bars read bridge = 1, internal volume = 6."
    },
    {
      "id": "spectral-clustering-case",
      "type": "multiple-choice",
      "question": "A bridge becomes much stronger while internal edges stay fixed. How does the normalized cost of separating the triangles change?",
      "options": [
        "It decreases",
        "It increases"
      ],
      "correctAnswer": 1,
      "explanation": "The bridge carries more weight relative to each side’s volume."
    }
  ]
}
\`\`\`

## Summary

The graph encodes which points belong together. Eigenvectors of its Laplacian give coordinates in which weakly connected groups are easier to separate.

## Glossary

- **Volume** — The sum of weighted degrees on one side of a graph cut.

## References

[scikit-learn.org · Spectral Clustering](https://scikit-learn.org/stable/modules/clustering.html)

## Related Concepts

See how [eigenvectors](/topic/eigenvectors-svd-article) provide coordinates for the graph. [K-means](/topic/k-means-article) can then group points in the new coordinates.
`;export{e as default};
