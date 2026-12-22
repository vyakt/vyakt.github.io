const e=`---
id: lda-projection-article
title: "LDA for Dimensionality Reduction"
description: "Which direction separates two labelled groups?"
searchDescription: "Rotate a projection line and track Fisher’s ratio. See how linear discriminant analysis balances the distance between classes against variation within them."
heroImage: /images/lessons/lda-projection.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - dimensionality-reduction
timeline:
  - year: 1901
    title: Fit a line through a cloud
    description: Karl Pearson
  - year: 1936
    title: A discriminant direction
    description: Ronald Fisher
---

# LDA for Dimensionality Reduction

## Prerequisites

[Linear and Quadratic Discriminant Analysis](/topic/lda-qda-article)

## Evolution

### 1901: Fit a line through a cloud

Pearson studied lines and planes that minimize squared perpendicular distances. This geometric view leads to the principal directions of a centered dataset.

### 1936: A discriminant direction

Fisher used measurements of flowers to find a linear combination that separated species relative to the variation within each species. The labels determine which differences matter.

## Intuition

Two classes have noticeably different average widths. Width is also highly variable within each class. A smaller shift in a much steadier measurement might separate them more reliably.

\`\`\`learninglab
{"kind":"experiment","scene":"lda-projection","control":"Angle in degrees","output":"Fisher ratio","labels":["Squared gap","Within spread"],"rows":[[0,4,8,0.5],[15,4.79903811,7.53108891,0.637230308],[30,4.98205081,6.25,0.797128129],[45,4.5,4.5,1],[60,3.48205081,2.75,1.26620029],[75,2.20096189,1.46891109,1.49836291],[90,1.0,1,1.0]]}
\`\`\`

### Which direction separates two labelled groups?

The class means differ by two units horizontally and one vertically.

Horizontal measurements are much noisier. Rotate the projection to trade mean separation against within-class spread.

Imagine sorting parcels into two sizes. Their widths differ by 2 cm on average but vary by 5 cm within each size. Their heights differ by only 1 cm and vary by 0.2 cm. Height separates the sizes more cleanly. [PCA](/topic/pca-article) asks a different question about total variation.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Angle in degrees","output":"Fisher ratio","rows":[[0,0.5],[15,0.637230308],[30,0.797128129],[45,1],[60,1.26620029],[75,1.49836291],[90,1.0]],"calculation":"At {x}°, divide the squared projected gap by the within-class spread. Fisher ratio ≈ {y}."}
\`\`\`

### Compare the gap with the noise

At zero degrees the projected mean gap is 2 and the within-class spread is 8. Squaring the gap and dividing gives 0.5. At 90 degrees the gap is only 1 but the spread is 1, giving a ratio of 1.

With diagonal within-class scatter (8,1), divide the mean differences (2,1) by those entries. The resulting direction (0.25,1) is about 76 degrees above horizontal.

The scale of the direction cancels in the ratio. Using (0.25,1) directly gives 1.5² / 1.5 = 1.5. The nearby 75-degree setting nearly reaches that value.

The vector w picks a direction. The matrix S_B measures differences between class centers and S_W measures variation around those centers. Both are evaluated along w.

$$J(w)=\\frac{w^\\top S_B w}{w^\\top S_W w}$$

## In Practice

### LDA projection in practice

Fit the projection using training labels inside each fold. With K groups, expect at most K−1 discriminant directions. Compare with unsupervised [PCA](/topic/pca-article).

### Where it can go wrong

Very few observations relative to the feature count can make within-group scatter singular. Consider shrinkage or an SVD solver.

## Implementation

### Reproduce the chart

The input is **angle in degrees**. Each line prints the input, the measurements (Squared gap, Within spread) and the result (fisher ratio).

\`\`\`python
from math import cos, radians, sin

def experiment(x):
    u = cos(radians(x))
    v = sin(radians(x))
    bars = [(2 * u + v) ** 2, 8 * u * u + v * v]
    result = bars[0] / bars[1]
    return bars, result

for x in [0, 15, 30, 45, 60, 75, 90]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The flower dataset has three classes. Centering the three class means leaves at most two independent directions. Try the same fit on two classes with one component. Evaluate on held-out rows because the labels shaped the projection.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
model = LinearDiscriminantAnalysis(n_components=2)
Z = model.fit_transform(X, y)
print(X.shape, Z.shape)
print(Z[:4].round(3))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "lda-projection-quiz",
  "title": "LDA projection · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "lda-projection-1",
      "type": "multiple-choice",
      "question": "How many discriminant directions can two classes supply?",
      "options": [
        "Two",
        "One"
      ],
      "correctAnswer": 1,
      "explanation": "Two centered class means lie on a single line."
    },
    {
      "id": "lda-projection-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Angle in degrees” to 45. Which value do you get for “Fisher ratio” (rounded)?",
      "options": [
        "1",
        "0.5"
      ],
      "correctAnswer": 0,
      "explanation": "At 45 the calculation gives 1. The bars read squared gap = 4.5, within spread = 4.5."
    },
    {
      "id": "lda-projection-case",
      "type": "multiple-choice",
      "question": "How many discriminant directions are possible for two classes?",
      "options": [
        "One per input column",
        "At most one"
      ],
      "correctAnswer": 1,
      "explanation": "Two centered class means lie on a single line."
    }
  ]
}
\`\`\`

## Summary

Fisher’s criterion rewards a gap between class means and penalizes spread within each class. Two classes supply at most one discriminant direction.

## Glossary

- **Fisher ratio** — Between-class separation relative to within-class spread.

## References

[scikit-learn.org · LDA for Dimensionality Reduction](https://scikit-learn.org/stable/modules/lda_qda.html)

## Related Concepts

[PCA](/topic/pca-article) chooses a direction using total variance. See how the same class statistics used here also support [LDA and QDA classifiers](/topic/lda-qda-article).
`;export{e as default};
