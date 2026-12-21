const e=`---
id: eigenvectors-svd-article
title: "Eigenvalues, Eigenvectors and SVD"
description: "Which direction does a matrix stretch the most?"
searchDescription: "Turn a circle into an ellipse with a matrix transformation. Rotate an input vector to explore eigenvectors, singular values and directions of maximum stretch."
heroImage: /images/lessons/eigenvectors-svd.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - mathematical-foundations
timeline:
  - year: 1873
    title: Singular directions
    description: Eugenio Beltrami
  - year: 1936
    title: A best low-rank approximation
    description: Carl Eckart and Gale Young
---

# Eigenvalues, Eigenvectors and SVD

## Prerequisites

[Vectors and Matrices: Data as Points, Models as Moves](/topic/vectors-matrices-article)

## Evolution

### 1873: Singular directions

Beltrami studied how a change of coordinates could put a bilinear form into a simpler diagonal form. Those paired directions underlie the modern singular value decomposition.

### 1936: A best low-rank approximation

Eckart and Young described the closest lower-rank matrix under squared error. Keeping the largest singular values gives a precise meaning to retaining the most information under that criterion.

## Intuition

Draw a circle around the origin and stretch it horizontally. It becomes an ellipse. Its long and short axes tell you which directions matter most. The same idea works when each point has hundreds of coordinates.

\`\`\`learninglab
{"kind":"experiment","scene":"eigenvectors-svd","control":"Angle in degrees","output":"Output length","labels":["Horizontal","Vertical"],"rows":[[0,3,0,3],[15,2.89777748,0.258819045,2.90931291],[30,2.59807621,0.5,2.64575131],[45,2.12132034,0.707106781,2.23606798],[60,1.5,0.866025404,1.73205081],[75,0.776457135,0.965925826,1.23931367],[90,0,1,1]]}
\`\`\`

### Which direction does a matrix stretch the most?

A map stretches horizontal steps threefold and leaves vertical steps unchanged. Rotate a unit arrow from horizontal to vertical. The bars give its transformed components.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Angle in degrees","output":"Output length","rows":[[0,3],[15,2.90931291],[30,2.64575131],[45,2.23606798],[60,1.73205081],[75,1.23931367],[90,1]],"calculation":"Length = √(9 cos² θ + sin² θ) ≈ {y} at θ = {x}°."}
\`\`\`

### Follow a unit vector through the map

At 45° the starting components are both 1/√2. After stretching they become 3/√2 and 1/√2. The new squared length is 9/2 + 1/2 = 5.

For a square matrix an eigenvector keeps its line under the map. In this example the horizontal and vertical arrows do that. Their eigenvalues are 3 and 1.

For a rectangular matrix A, compare squared lengths through AᵀA. Its eigenvalues are the squared singular values. The right singular vectors give input directions.

Multiplying by A and normalizing gives output directions for nonzero stretches.

Av = λv describes an eigenvector v with scale λ. In the factorization on the right, the columns of V are input directions, Σ contains the stretches and U supplies the output directions.

$$Av=\\lambda v,\\qquad A=U\\Sigma V^\\top$$

## In Practice

### SVD in practice

For a rectangular data table, center each feature and compute its SVD.

The right singular vectors give the [PCA](/topic/pca-article) directions. Squared singular values tell you how much spread each direction carries.

### Where it can go wrong

Eigenvectors require a square matrix. Singular vectors also work for rectangular matrices. A repeated singular value can leave the choice of directions ambiguous.

## Implementation

### Reproduce the chart

The input is **angle in degrees**. Each line prints the input, the measurements (Horizontal, Vertical) and the result (output length).

\`\`\`python
from math import cos, hypot, radians, sin

def experiment(x):
    angle = radians(x)
    bars = [3 * cos(angle), sin(angle)]
    result = hypot(*bars)
    return bars, result

for x in [0, 15, 30, 45, 60, 75, 90]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The example embeds two coordinates in three dimensions. Keep just the largest singular value and inspect the missing entry. The discarded stretch explains the reconstruction error. Add it back to recover every entry.

\`\`\`python
import numpy as np
A = np.array([[3., 0.], [0., 1.], [0., 0.]])
U, s, Vt = np.linalg.svd(A, full_matrices=False)
for rank in (1, 2):
    rebuilt = (U[:, :rank] * s[:rank]) @ Vt[:rank]
    print(rebuilt, "Error", np.linalg.norm(A - rebuilt))
print("Eigenvalues of A transpose A", np.linalg.eigvalsh(A.T @ A))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "eigenvectors-svd-quiz",
  "title": "SVD · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "eigenvectors-svd-1",
      "type": "multiple-choice",
      "question": "What is the largest singular value here?",
      "options": [
        "9",
        "3"
      ],
      "correctAnswer": 1,
      "explanation": "The horizontal unit vector grows to length 3. Its squared length is 9."
    },
    {
      "id": "eigenvectors-svd-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Angle in degrees” to 45. Which value do you get for “Output length” (rounded)?",
      "options": [
        "2.2361",
        "3"
      ],
      "correctAnswer": 0,
      "explanation": "At 45 the calculation gives 2.2361. The bars read horizontal = 2.1213, vertical = 0.70711."
    },
    {
      "id": "eigenvectors-svd-case",
      "type": "multiple-choice",
      "question": "A matrix maps two input coordinates to three outputs. Which vectors identify directions in the input plane?",
      "options": [
        "Right singular vectors",
        "Left singular vectors"
      ],
      "correctAnswer": 0,
      "explanation": "The right vectors have one entry per input coordinate."
    }
  ]
}
\`\`\`

## Summary

A matrix can stretch one direction much more than another. The right singular vectors give the input directions and the singular values tell you how much each stretches.

## Glossary

- **Singular value** — A nonnegative stretch factor along a singular direction.

## References

[numpy.org · Eigenvalues, Eigenvectors and SVD](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html)

## Related Concepts

Apply these directions to [PCA](/topic/pca-article) to retain variation in data, or see how [spectral clustering](/topic/spectral-clustering-article) uses eigenvectors to separate groups in a graph.
`;export{e as default};
