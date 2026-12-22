const e=`---
id: tsne-article
title: "t-SNE"
description: "Why can distant groups spread apart in a t-SNE map?"
searchDescription: "Change the distance between two points on a t-SNE map and inspect their similarity. Learn which neighborhood patterns and gaps you can interpret."
heroImage: /images/lessons/tsne.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - dimensionality-reduction
timeline:
  - year: 2002
    title: Stochastic neighbor embedding
    description: Geoffrey Hinton and Sam Roweis
  - year: 2008
    title: Heavy tails on the map
    description: Laurens van der Maaten and Geoffrey Hinton
---

# t-SNE

## Prerequisites

[Principal Component Analysis](/topic/pca-article)

## Evolution

### 2002: Stochastic neighbor embedding

SNE translated high-dimensional neighborhoods into probability distributions. Fitting a map became a problem of matching probabilities rather than preserving every distance.

### 2008: Heavy tails on the map

The t-SNE paper used a heavy-tailed distribution for map distances. It gave moderately distant pairs room to spread apart in a low-dimensional display.

[Laurens van der Maaten and Geoffrey Hinton](https://www.jmlr.org/papers/v9/vandermaaten08a.html)

## Intuition

A photo collection may have hundreds of measurements per image. A two-dimensional page has room for only a few close neighbors around each dot. Which relationships should the map protect first?

\`\`\`learninglab
{"kind":"experiment","scene":"tsne","control":"Map distance","output":"Student kernel weight","labels":["Gaussian","Student"],"rows":[[0,1,1,1],[0.5,0.882496903,0.8,0.8],[1,0.60653066,0.5,0.5],[1.5,0.324652467,0.307692308,0.307692308],[2,0.135335283,0.2,0.2],[3,0.0111089965,0.1,0.1],[4,0.000335462628,0.0588235294,0.0588235294],[5,3.72665317e-06,0.0384615385,0.0384615385],[6,1.52299797e-08,0.027027027,0.027027027]]}
\`\`\`

### Why can distant groups spread apart in a t-SNE map?

Move two points farther apart on the map. Compare two unnormalized similarities. A heavy tail gives distant pairs more weight than a Gaussian with this scale.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Map distance","output":"Student kernel weight","rows":[[0,1],[0.5,0.8],[1,0.5],[1.5,0.307692308],[2,0.2],[3,0.1],[4,0.0588235294],[5,0.0384615385],[6,0.027027027]],"calculation":"Raw map weight = 1 / (1 + {x}²) ≈ {y}. The graph shows this numerator before normalization."}
\`\`\`

### From pair weights to a map

For each original point, convert distances into conditional neighbor probabilities with a Gaussian kernel. Adjust the width per point to reach the chosen perplexity. Combine both directions to get symmetric pair probabilities P.

On the map, a pair at distance 2 receives raw weight 1/5. At distance 4 the weight is 1/17. Divide by the sum of the weights of all ordered pairs of different points to get Q.

The objective sums P times log(P/Q) over pairs. If a close original pair gets P = 0.1 and Q = 0.01, that term costs 0.1 log 10. Moving the pair closer can reduce the cost. Every move also changes the normalization.

Each z is a position on the map. The denominator includes every ordered pair of distinct indices. That makes the map probabilities sum to one even while the points move.

$$q_{ij}=\\frac{(1+\\|z_i-z_j\\|^2)^{-1}}{\\sum_{k\\ne l}(1+\\|z_k-z_l\\|^2)^{-1}}$$

## In Practice

### t-SNE in practice

Scale inputs, try several perplexities and compare seeds.

Check whether neighbors on the map were neighbors before projection. Perplexity controls the effective neighborhood size.

### Where it can go wrong

Cluster area and gaps on a t-SNE plot can be misleading. A map can exaggerate separation even for a continuous distribution.

## Implementation

### Reproduce the chart

The input is **map distance**. Each line prints the input, the measurements (Gaussian, Student) and the result (student kernel weight).

\`\`\`python
from math import exp

def experiment(x):
    bars = [exp(-x * x / 2), 1 / (1 + x * x)]
    result = bars[1]
    return bars, result

for x in [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Compare the nearby flower indices across several runs. A rotation changes the coordinates while preserving neighbors. Test a second perplexity and check which neighbors persist before interpreting apparent islands.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.manifold import TSNE
model = TSNE(n_components=2, perplexity=15, random_state=42)
Z = model.fit_transform(X)
print(X.shape, Z.shape)
print(Z[:4].round(3))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "tsne-quiz",
  "title": "t-SNE · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "tsne-1",
      "type": "multiple-choice",
      "question": "At distance three, what is the unnormalized Student weight?",
      "options": [
        "0.333",
        "0.1"
      ],
      "correctAnswer": 1,
      "explanation": "The weight is 1/(1 + distance²). Substituting 3 gives 1/(1 + 9) = 0.1 before normalization."
    },
    {
      "id": "tsne-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Map distance” to 2. Which value do you get for “Student kernel weight” (rounded)?",
      "options": [
        "0.2",
        "1"
      ],
      "correctAnswer": 0,
      "explanation": "At 2 the calculation gives 0.2. The bars read gaussian = 0.13534, student = 0.2."
    },
    {
      "id": "tsne-case",
      "type": "multiple-choice",
      "question": "Two maps have rotated relative to each other. What would you compare first?",
      "options": [
        "The neighbors of each observation",
        "The signs of the first coordinates"
      ],
      "correctAnswer": 0,
      "explanation": "Rotation can preserve every pairwise distance."
    }
  ]
}
\`\`\`

## Summary

t-SNE tries to preserve neighbor probabilities. Run it with a few seeds and perplexities before interpreting an apparent gap.

## Glossary

- **Perplexity** — A measure of the effective number of neighbors used to set a local scale.

## References

[scikit-learn.org · t-SNE](https://scikit-learn.org/stable/modules/manifold.html)

## Related Concepts

Compare the local connections in [UMAP](/topic/umap-article) with the variance retained by [PCA](/topic/pca-article). A gap can mean different things under these objectives.
`;export{e as default};
