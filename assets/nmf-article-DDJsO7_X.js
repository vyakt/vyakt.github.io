const n=`---
id: nmf-article
title: "Non-negative Matrix Factorization (NMF)"
description: "Can a document be a mixture of two word lists?"
searchDescription: "Mix two lists of word counts to reconstruct a document. Change a topic weight and measure the error in nonnegative matrix factorization."
heroImage: /images/lessons/nmf.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - dimensionality-reduction
timeline:
  - year: 1936
    title: A best low-rank approximation
    description: Carl Eckart and Gale Young
  - year: 1999
    title: Learning parts by addition
    description: Daniel Lee and Sebastian Seung
---

# Non-negative Matrix Factorization (NMF)

## Prerequisites

[Eigenvalues, Eigenvectors and SVD](/topic/eigenvectors-svd-article)

## Evolution

### 1936: A best low-rank approximation

Eckart and Young described the closest lower-rank matrix under squared error. Keeping the largest singular values gives a precise meaning to retaining the most information under that criterion.

### 1999: Learning parts by addition

The authors demonstrated how nonnegative factors could describe images and text as additive combinations of reusable components. The constraints change which decompositions are possible.

## Intuition

A document can mention a team and an oven. Represent its word counts as a combination of reusable topics. A nonnegative weight tells you how much of a topic to add to the reconstruction.

\`\`\`learninglab
{"kind":"experiment","scene":"nmf","control":"Second topic weight","output":"Squared reconstruction error","labels":["Goal","Team","Oven"],"rows":[[0,3,1,0,68],[0.5,3,1.5,2,38.25],[1,3,2,4,17],[1.5,3,2.5,6,4.25],[2,3,3,8,0],[2.5,3,3.5,10,4.25],[3,3,4,12,17],[3.5,3,4.5,14,38.25]]}
\`\`\`

### Can a document be a mixture of two word lists?

One topic contributes [3, 1, 0] counts for goal, team and oven. Another contributes [0, 1, 4]. Keep one unit of the first topic and vary the second to reconstruct [3, 3, 8].

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Second topic weight","output":"Squared reconstruction error","rows":[[0,68],[0.5,38.25],[1,17],[1.5,4.25],[2,0],[2.5,4.25],[3,17],[3.5,38.25]],"calculation":"Squared reconstruction error = 17 × ({x} − 2)² ≈ {y}."}
\`\`\`

### Rebuild one document

Start with the counts (3,1,0) and add x copies of (0,1,4). The target is (3,3,8). The first word already matches. The other two gaps are x−2 and 4x−8.

Square both gaps and add them. The loss simplifies to 17(x−2)². At weight 1 it is 17. At weight 2 the reconstruction is exact.

For a whole collection, hold the topic descriptions fixed and estimate nonnegative document weights. Then hold the weights fixed and refine the topics. Repeated updates can finish at different local solutions.

Rows of H describe parts. A row of W contains the amounts used by one observation. Squaring the Frobenius norm adds the squared reconstruction errors of every entry in X.

$$\\min_{W,H\\ge0}\\|X-WH\\|_F^2$$

## In Practice

### NMF in practice

Choose a small rank, fit several starts and inspect the largest terms of each topic. Compare reconstruction error and topic stability.

### Where it can go wrong

Negative input values violate the standard model. Scaling a topic up while scaling its weights down leaves the product unchanged.

## Implementation

### Reproduce the chart

The input is **second topic weight**. Each line prints the input, the measurements (Goal, Team, Oven) and the result (squared reconstruction error).

\`\`\`python
def experiment(x):
    bars = [3, 1 + x, 4 * x]
    result = sum(((a - t) ** 2 for a, t in zip(bars, [3, 3, 8])))
    return bars, result

for x in [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The returned coordinates are W. Multiply them by model.components_ to reconstruct the flower measurements. Inspect the largest residuals. More parts can reduce the error while making the components harder to name.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.decomposition import NMF
model = NMF(n_components=2, init="nndsvda", max_iter=2000, random_state=42)
Z = model.fit_transform(X)
print(X.shape, Z.shape)
print(Z[:4].round(3))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "nmf-quiz",
  "title": "NMF · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "nmf-1",
      "type": "multiple-choice",
      "question": "Can one topic subtract a word contributed by another?",
      "options": [
        "No",
        "Yes"
      ],
      "correctAnswer": 0,
      "explanation": "Every term in the reconstruction is nonnegative."
    },
    {
      "id": "nmf-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Second topic weight” to 2. Which value do you get for “Squared reconstruction error” (rounded)?",
      "options": [
        "68",
        "0"
      ],
      "correctAnswer": 1,
      "explanation": "At 2 the calculation gives 0. The bars read goal = 3, team = 3, oven = 8."
    },
    {
      "id": "nmf-case",
      "type": "multiple-choice",
      "question": "Can two positive components cancel a word count by using a negative document weight?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "Both factor matrices are constrained to be nonnegative."
    }
  ]
}
\`\`\`

## Summary

NMF reconstructs each row by adding scaled components. Nonnegative weights make it possible to read the reconstruction as a mixture of parts.

## Glossary

- **Rank parameter** — The number of components used in the factorization.

## References

[scikit-learn.org · Non-negative Matrix Factorization (NMF)](https://scikit-learn.org/stable/modules/decomposition.html)

## Related Concepts

Look at [matrix factorization for recommendations](/topic/matrix-factorization-article) for another use of learned factors. Compare the positive parts here with the directions in [PCA](/topic/pca-article).
`;export{n as default};
