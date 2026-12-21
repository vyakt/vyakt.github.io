const n=`---
id: umap-article
title: "UMAP"
description: "What if two observations disagree about being neighbors?"
searchDescription: "Two points can disagree about how close they are. Change the strength of one connection and see how UMAP combines local neighborhoods into a graph."
heroImage: /images/lessons/umap.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - dimensionality-reduction
timeline:
  - year: 2008
    title: Heavy tails on the map
    description: Laurens van der Maaten and Geoffrey Hinton
  - year: 2018
    title: A fuzzy neighborhood graph
    description: Leland McInnes and colleagues
---

# UMAP

## Prerequisites

[t-SNE](/topic/tsne-article)

## Evolution

### 2008: Heavy tails on the map

The t-SNE paper used a heavy-tailed distribution for map distances. It gave moderately distant pairs room to spread apart in a low-dimensional display.

[Laurens van der Maaten and Geoffrey Hinton](https://www.jmlr.org/papers/v9/vandermaaten08a.html)

### 2018: A fuzzy neighborhood graph

UMAP combined neighborhoods with local distance scales and optimized a low-dimensional representation of the resulting graph. This gave practitioners another way to explore nonlinear structure.

[Leland McInnes and colleagues](https://arxiv.org/abs/1802.03426)

## Intuition

Imagine two towns with different population densities. A neighbor 500 metres away could be unusually close in one town and far away in the other. UMAP builds a neighborhood scale for each observation before joining the neighborhoods.

\`\`\`learninglab
{"kind":"experiment","scene":"umap","control":"Reverse strength","output":"Combined strength","labels":["Forward","Reverse","Overlap"],"rows":[[0,0.6,0,0,0.6],[0.1,0.6,0.1,0.06,0.64],[0.2,0.6,0.2,0.12,0.68],[0.3,0.6,0.3,0.18,0.72],[0.4,0.6,0.4,0.24,0.76],[0.5,0.6,0.5,0.3,0.8],[0.6,0.6,0.6,0.36,0.84],[0.7,0.6,0.7,0.42,0.88],[0.8,0.6,0.8,0.48,0.92],[0.9,0.6,0.9,0.54,0.96],[1,0.6,1,0.6,1]]}
\`\`\`

### What if two observations disagree about being neighbors?

One point gives a link strength of 0.6. Vary the strength assigned in the reverse direction. The default fuzzy union treats agreement as stronger evidence.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Reverse strength","output":"Combined strength","rows":[[0,0.6],[0.1,0.64],[0.2,0.68],[0.3,0.72],[0.4,0.76],[0.5,0.8],[0.6,0.84],[0.7,0.88],[0.8,0.92],[0.9,0.96],[1,1]],"calculation":"Fuzzy union = 0.6 + {x} − 0.6 × {x} ≈ {y}."}
\`\`\`

### Combine two opinions about one edge

Find nearby points for each observation. Subtract its nearest positive distance and use a local scale to turn the remaining gaps into decaying strengths. The same pair can have two different strengths.

If A gives B a strength of 0.6 and B gives A a strength of 0.5, adding would give 1.1. Subtract the overlap of 0.3. The combined strength is 0.8.

The embedding places points so that strong links tend to stay close. Sampled negative pairs supply a repulsive force. The minimum distance parameter changes how tightly points can gather in the display.

The two arrows describe the two directed memberships. The product measures their overlap under the fuzzy union rule. Subtract it once to keep the result between zero and one.

$$w_{ij}=p_{i\\to j}+p_{j\\to i}-p_{i\\to j}p_{j\\to i}$$

## In Practice

### UMAP in practice

Increase the neighbor count to emphasize broader structure. Adjust min_dist to change how tightly points can pack. Compare the nearest neighbors before and after embedding.

### Where it can go wrong

Small min_dist can produce tight islands. Check their stability under different settings before treating them as classes.

## Implementation

### Reproduce the chart

The input is **reverse strength**. Each line prints the input, the measurements (Forward, Reverse, Overlap) and the result (combined strength).

\`\`\`python
def experiment(x):
    bars = [0.6, x, 0.6 * x]
    result = bars[0] + bars[1] - bars[2]
    return bars, result

for x in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The browser code builds the graph on six observations. Compare the two directions in W with the symmetric output. This exercise ends before the embedding optimization. A local UMAP fit is shown separately.

\`\`\`python
import numpy as np
from sklearn.neighbors import NearestNeighbors
X = np.array([[0.], [0.1], [0.25], [1.], [1.5], [1.8]])
dist, idx = NearestNeighbors(n_neighbors=3).fit(X).kneighbors()
W = np.zeros((len(X), len(X)))
for i, (d, j) in enumerate(zip(dist, idx)):
    lo, hi = 1e-8, 10
    for _ in range(40):
        scale = (lo + hi)/2
        w = np.exp(-(d-d.min())/scale)
        if w.sum() > np.log2(3):
            hi = scale
        else:
            lo = scale
    W[i, j] = w
print("Undirected graph", (W + W.T - W*W.T).round(2))
\`\`\`

### Fit the full model locally

This example needs the umap-learn package in your local Python environment.

\`\`\`python:static
from sklearn.datasets import load_iris
from sklearn.manifold import trustworthiness
from umap import UMAP
X = load_iris().data
for k in [5, 30]:
    Z = UMAP(n_neighbors=k, min_dist=0.1, random_state=3).fit_transform(X)
    print(k, Z.shape, trustworthiness(X, Z, n_neighbors=5))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "umap-quiz",
  "title": "UMAP · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "umap-1",
      "type": "multiple-choice",
      "question": "What happens if one direction has strength one?",
      "options": [
        "The union is one",
        "The other direction cancels it"
      ],
      "correctAnswer": 0,
      "explanation": "The reverse contribution equals the subtracted overlap."
    },
    {
      "id": "umap-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Reverse strength” to 0.5. Which value do you get for “Combined strength” (rounded)?",
      "options": [
        "0.6",
        "0.8"
      ],
      "correctAnswer": 1,
      "explanation": "At 0.5 the calculation gives 0.8. The bars read forward = 0.6, reverse = 0.5, overlap = 0.3."
    },
    {
      "id": "umap-case",
      "type": "multiple-choice",
      "question": "One direction gives a strength of one. How strong is the fuzzy union?",
      "options": [
        "Half of the reverse strength",
        "One"
      ],
      "correctAnswer": 1,
      "explanation": "The reverse term cancels with the overlap."
    }
  ]
}
\`\`\`

## Summary

UMAP combines directed neighborhood strengths into a graph and fits low-dimensional points to it. The neighbor count sets the scale at which that graph is built.

## Glossary

- **Fuzzy union** — Combining two strengths by subtracting their product from their sum.

## References

[umap-learn.readthedocs.io · UMAP](https://umap-learn.readthedocs.io/en/latest/how_umap_works.html)

## Related Concepts

Compare neighborhood weights in [t-SNE](/topic/tsne-article). If you want to identify groups in the graph, examine how [spectral clustering](/topic/spectral-clustering-article) chooses a cut.
`;export{n as default};
