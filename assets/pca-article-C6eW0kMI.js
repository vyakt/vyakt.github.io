const e=`---
id: pca-article
title: "Principal Component Analysis"
description: Can one number describe a row with two columns? Rotate a line and see how much of the original spread it keeps.
searchDescription: "Rotate a line through a cloud of points to explore principal component analysis. Compare retained variance with the information lost in projection."
heroImage: /images/lessons/pca.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - decomposition
timeline:
  - year: 1901
    title: Closest lines and planes
    description: Karl Pearson
  - year: 1933
    title: Principal components
    description: Harold Hotelling
---

# Principal Component Analysis

## Prerequisites

[Vectors Matrices](/topic/vectors-matrices-article)

## Evolution

### 1901: Closest lines and planes

Pearson asked how to fit a line when the errors are measured perpendicular to the line. Project a cloud of points onto a line and add the squared distances they move.

### 1933: Principal components

Hotelling studied combinations of variables that keep as much variation as possible. The next direction must be perpendicular to the preceding ones.

## Intuition

\`\`\`learninglab
{"kind":"project"}
\`\`\`

### Fold the plot onto one line

Each teal point is a row with two measurements. The orange marks show where those rows land on a line. The dashed segments show what you lose.

Start at zero degrees. Only the horizontal coordinate survives. Rotate the line to 45°. The rows spread out along it. Try 135° and watch how many points land in the same place.

The first principal component gives each row one number. Read that number for the first row as you rotate the line. Compare this with [Feature Selection](/topic/feature-selection-article), which uses the same rows.

## Mathematics

\`\`\`learninglab
{"kind":"direction"}
\`\`\`

### Calculate a component

Subtract the column means. In our eight rows both means are zero. A unit vector $u$ gives a direction. Project a row $x$ onto it to get the score $z=x^Tu$.

At 45°, $u=(1,1)/\\sqrt2$. The first row is $(-3,-2)$. Its score is $-5/\\sqrt2$, about −3.54. Multiply the score by $u$ to reconstruct the point $(-2.5,-2.5)$.

### How much did we keep?

The two columns each have a sum of squares of 28. Their dot product is 24. The sum of squared scores at 45° is $(28+2(24)+28)/2=52$. We kept $52/56$, about 92.9% of the variation.

$$\\text{retained fraction}=\\frac{\\|Xu\\|^2}{\\|X\\|_F^2}$$

### Where SVD enters

A singular value decomposition writes the centered table as $X=U\\Sigma V^T$. The first column of $V$ gives the direction that maximizes the numerator. The squared singular values here are 52 and 4. Keeping the first column gives the best rank-one reconstruction in squared error.

With more columns, sort by decreasing singular value. The fraction explained by the first $k$ directions is the sum of their squared singular values divided by the sum over all directions.

### Reconstruct a point after dropping a direction

Take a centered point (3,1) and a unit direction (1,1)/√2. The dot product is 4/√2. That one number is the coordinate you would send to a model using just this component.

Multiply the coordinate by the unit direction to get (2,2). The missing displacement is (1,−1). Its squared length is 2. It points exactly along the perpendicular direction that we discarded.

Add the training mean back to undo centering. On a whole dataset the sum of squared reconstruction errors equals the energy in the discarded singular directions.

A small error does not guarantee that the discarded direction was irrelevant to a label.

## In Practice

### Decide what to preserve

If one feature uses millimeters and another uses kilometers, compare the scales before fitting PCA. Standardizing gives each nonconstant column unit variance. Sometimes the original variation is meaningful. Decide which units suit the task.

### Can a small component matter?

Imagine the target is the difference between the two columns. The second component carries exactly that difference. Dropping it preserves most of the overall variance and loses the target signal.

Fit scaling and PCA inside each validation fold. Compare the downstream score with the full model. For a large sparse word-count matrix, consider TruncatedSVD. It works without centering, so its directions can differ from PCA.

### Choose components inside the validation loop

Estimate the training mean, scales and directions afresh in each fold. Compare held-out task performance as well as retained variance. Fit a final projection only after choosing the number of components.

The direction with the most spread may mix two classes together. With labels available, try [a projection that separates the classes](/topic/lda-projection-article) and compare the result.

## Implementation

### Reconstruct the eight points

\`\`\`python
import numpy as np
X = np.array([[-3,-2],[-2,-3],[-1,0],[0,-1],[0,1],[1,0],[2,3],[3,2]], dtype=float)
from sklearn.decomposition import PCA
pca = PCA(n_components=1)
z = pca.fit_transform(X)
reconstructed = pca.inverse_transform(z)
print("Direction", pca.components_)
print("Fraction kept", pca.explained_variance_ratio_)
print("First row", reconstructed[0])
print("Squared error", np.sum((X-reconstructed)**2))
print("Squared singular values", np.linalg.svd(X, compute_uv=False)**2)
\`\`\`

If the fitted direction points the other way, the sign of every score flips. The reconstructed points stay in the same place.

## Test Yourself

\`\`\`quiz
{
  "id": "pca-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "pca-0",
      "type": "multiple-choice",
      "question": "At 45 degrees, where does (−3, −2) project?",
      "options": [
        "(-2.5, -2.5)",
        "(-3, 0)",
        "(0, -2)"
      ],
      "correctAnswer": 0,
      "explanation": "Both reconstructed coordinates equal their average."
    },
    {
      "id": "pca-1",
      "type": "multiple-choice",
      "question": "What fraction does the first direction keep?",
      "options": [
        "28/56",
        "52/56",
        "4/56"
      ],
      "correctAnswer": 1,
      "explanation": "The squared singular values are 52 and 4."
    },
    {
      "id": "pca-2",
      "type": "multiple-choice",
      "question": "What should you test before dropping the last component?",
      "options": [
        "The alphabetical order of columns",
        "The sign of the first component",
        "The downstream validation score"
      ],
      "correctAnswer": 2,
      "explanation": "A low-variance direction may predict the target."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Center the rows. Find perpendicular directions that preserve the most variance. Keep enough directions for the task and check reconstruction or prediction error.

## Glossary

- **Loading**. A feature’s coefficient in a component direction.
- **Score**. A row’s coordinate along a component.
- **Reconstruction**. Mapping retained scores back to the original features.

## References

[Scikit-learn guide to Principal Component Analysis](https://scikit-learn.org/stable/modules/decomposition.html)

## Related Concepts

Use [eigenvectors and SVD](/topic/eigenvectors-svd-article) to find the direction without rotating by hand. If you need to keep the original column names, try [feature selection](/topic/feature-selection-article).
`;export{e as default};
