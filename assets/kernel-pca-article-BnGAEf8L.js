const e=`---
id: kernel-pca-article
title: "Kernel PCA"
description: "How can a curved pattern become a straight direction?"
searchDescription: "Change an input and inspect its similarity to a reference point. See how kernel PCA can reveal a curved pattern that a linear projection misses."
heroImage: /images/lessons/kernel-pca.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - dimensionality-reduction
timeline:
  - year: 1901
    title: Fit a line through a cloud
    description: Karl Pearson
  - year: 1995
    title: Kernel classification
    description: Corinna Cortes and Vladimir Vapnik
  - year: 1998
    title: Nonlinear principal components
    description: Schölkopf, Smola and Müller
---

# Kernel PCA

## Prerequisites

[Principal Component Analysis](/topic/pca-article)

## Evolution

### 1901: Fit a line through a cloud

Pearson studied lines and planes that minimize squared perpendicular distances. This geometric view leads to the principal directions of a centered dataset.

### 1995: Kernel classification

Support-vector networks used similarities to construct separating surfaces in a transformed feature space. The model can evaluate those similarities without explicitly listing the transformed coordinates.

### 1998: Nonlinear principal components

The authors formulated PCA through a matrix of pairwise kernel evaluations. The leading directions can describe curved structure in the original coordinates.

## Intuition

The two ends of a curved dataset can be far apart along one coordinate yet share a common property. Mapping x to its value and its square makes distance from zero visible as a separate coordinate.

\`\`\`learninglab
{"kind":"experiment","scene":"kernel-pca","control":"Input","output":"Similarity to 2","labels":["With minus two","With two"],"rows":[[-3,42,30,30],[-2,20,12,12],[-1,6,2,2],[0,0,0,0],[1,2,6,6],[2,12,20,20],[3,30,42,42]]}
\`\`\`

### How can a curved pattern become a straight direction?

Use the feature map (x, x²). The two inputs −2 and 2 share the same second coordinate. Compare their inner products with the moving point.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Input","output":"Similarity to 2","rows":[[-3,30],[-2,12],[-1,2],[0,0],[1,6],[2,20],[3,42]],"calculation":"Similarity to 2 = 2 × ({x}) + 4 × ({x})² ≈ {y}."}
\`\`\`

### Compute a dot product without writing the features

Map −2 to (−2,4) and 2 to (2,4). Their dot product is −4 + 16 = 12. Each vector has squared length 20. The squared feature gives both ends a large positive contribution.

For any pair x and z the same answer comes from xz + x²z². Evaluate that expression for every pair of training rows. The resulting square matrix contains their feature-space inner products.

Subtract the row and column means and add the grand mean. This centers the implicit features. Multiply each leading unit eigenvector by the square root of its eigenvalue to obtain a training coordinate.

The map φ supplies implicit features. Each entry of K compares two rows. The matrix H subtracts an average. Multiplying on both sides centers both arguments of the kernel.

$$K_{ij}=\\phi(x_i)^\\top\\phi(x_j),\\qquad K_c=HKH,\\quad H=I-\\frac{\\mathbf{1}\\mathbf{1}^\\top}{n}$$

## In Practice

### Kernel PCA in practice

Fit on training rows. Use the training centering statistics for future rows. Compare with [PCA](/topic/pca-article) using downstream validation scores.

### Where it can go wrong

A full kernel matrix needs quadratic storage in sample count. Recovering a unique original observation from a projected point can be difficult.

## Implementation

### Reproduce the chart

The input is **input**. Each line prints the input, the measurements (With minus two, With two) and the result (similarity to 2).

\`\`\`python
def experiment(x):
    bars = [x * v + x * x * v * v for v in [-2, 2]]
    result = bars[1]
    return bars, result

for x in [-3, -2, -1, 0, 1, 2, 3]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The fitted example uses an RBF kernel, which measures similarity differently. Compare several gamma values on the same split. Fit the transformation only on training rows when the coordinates feed a predictor.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.decomposition import KernelPCA
model = KernelPCA(n_components=2, kernel="rbf", gamma=0.3)
Z = model.fit_transform(X)
print(X.shape, Z.shape)
print(Z[:4].round(3))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "kernel-pca-quiz",
  "title": "Kernel PCA · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "kernel-pca-1",
      "type": "multiple-choice",
      "question": "Why center the kernel matrix?",
      "options": [
        "To center the mapped observations",
        "To force every distance to one"
      ],
      "correctAnswer": 0,
      "explanation": "Multiplication by H subtracts the feature-space mean."
    },
    {
      "id": "kernel-pca-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Input” to 0. Which value do you get for “Similarity to 2” (rounded)?",
      "options": [
        "30",
        "0"
      ],
      "correctAnswer": 1,
      "explanation": "At 0 the calculation gives 0. The bars read with minus two = 0, with two = 0."
    },
    {
      "id": "kernel-pca-case",
      "type": "multiple-choice",
      "question": "Which operation centers the implicit feature vectors?",
      "options": [
        "Subtract row and column means of the kernel matrix and add the grand mean",
        "Subtract only the largest kernel entry"
      ],
      "correctAnswer": 0,
      "explanation": "Double centering removes the feature-space mean on both sides of the inner product."
    }
  ]
}
\`\`\`

## Summary

Kernel PCA centers the similarity matrix and extracts its leading eigenvectors. A different kernel changes which patterns appear prominent.

## Glossary

- **Gram matrix** — The table of pairwise inner products between feature vectors.

## References

[scikit-learn.org · Kernel PCA](https://scikit-learn.org/stable/modules/decomposition.html)

## Related Concepts

Compare with [linear PCA](/topic/pca-article) on the original coordinates. To use a kernel for classification, explore the boundary in a [support vector machine](/topic/svm-article).
`;export{e as default};
