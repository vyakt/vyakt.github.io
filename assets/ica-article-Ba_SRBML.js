const n=`---
id: ica-article
title: "Independent Component Analysis (ICA)"
description: "Can two microphones recover two speakers?"
searchDescription: "Two microphones record the same two voices. Rotate the mixed signals and explore how independent component analysis separates the underlying sources."
heroImage: /images/lessons/ica.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - dimensionality-reduction
timeline:
  - year: 1994
    title: Independent component analysis
    description: Pierre Comon
  - year: 1999
    title: Fixed-point ICA
    description: Aapo Hyvärinen
---

# Independent Component Analysis (ICA)

## Prerequisites

[Principal Component Analysis](/topic/pca-article)

## Evolution

### 1994: Independent component analysis

Comon formalized the separation of statistically independent components. Removing linear correlation alone can leave sources mixed together.

### 1999: Fixed-point ICA

A fixed-point approach used approximations to non-Gaussianity to find independent components efficiently. Different contrasts provide different trade-offs in sensitivity to extreme observations.

## Intuition

Two microphones each record two speakers. A rotation that merely makes the channels uncorrelated may still leave both voices in each channel. Independent component analysis looks for directions that recover separate sources.

\`\`\`learninglab
{"kind":"experiment","scene":"ica","control":"Rotation in degrees","output":"Absolute excess kurtosis","labels":["Both low","Low high","High low","Both high"],"rows":[[0,-1,-1,1,1,2],[10,-1.15845593,-0.811159575,0.811159575,1.15845593,1.88302222],[20,-1.28171276,-0.597672477,0.597672477,1.28171276,1.58682409],[30,-1.3660254,-0.366025404,0.366025404,1.3660254,1.25],[40,-1.40883205,-0.123256833,0.123256833,1.40883205,1.03015369],[45,-1.41421356,0,0,1.41421356,1.0],[50,-1.40883205,0.123256833,-0.123256833,1.40883205,1.03015369],[60,-1.3660254,0.366025404,-0.366025404,1.3660254,1.25],[70,-1.28171276,0.597672477,-0.597672477,1.28171276,1.58682409],[80,-1.15845593,0.811159575,-0.811159575,1.15845593,1.88302222],[90,-1,1.0,-1.0,1,2]]}
\`\`\`

### Can two microphones recover two speakers?

Two independent sources take the values −1 and 1 equally often. Rotate the whitened pair. The first output can have zero [correlation](/topic/covariance-article) with the second and still depend on it.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Rotation in degrees","output":"Absolute excess kurtosis","rows":[[0,2],[10,1.88302222],[20,1.58682409],[30,1.25],[40,1.03015369],[45,1.0],[50,1.03015369],[60,1.25],[70,1.58682409],[80,1.88302222],[90,2]],"calculation":"At {x}°, average the fourth powers, subtract 3 and take the absolute value. Result ≈ {y}."}
\`\`\`

### Rotate two independent signs

The sign pairs (−1,−1), (−1,1), (1,−1) and (1,1) each occur with probability one quarter. At zero degrees the output is always −1 or 1. Its fourth moment is 1.

At 45 degrees the outputs are −√2, 0, 0 and √2. Their fourth powers average 2. In both directions the variance is 1. The fourth moment distinguishes directions that variance cannot separate.

A standard normal variable has fourth moment 3. This example searches for departures from 3 after whitening. A practical ICA solver can use other measures of non-Gaussianity and enforce different directions for different sources.

After subtracting the mean and scaling the variance to one, excess kurtosis κ compares the fourth moment with the Gaussian value. The chart plots its magnitude.

$$\\kappa(z)=E[z^4]-3,\\qquad E[z]=0,\\quad E[z^2]=1$$

## In Practice

### ICA in practice

Center and whiten observations before estimating an unmixing rotation. Compare recovered signals after allowing for sign changes, rescaling and reordering.

### Where it can go wrong

Several Gaussian sources remain indistinguishable under rotation after whitening. The example uses a fourth moment. FastICA can use more robust contrasts.

## Implementation

### Reproduce the chart

The input is **rotation in degrees**. Each line prints the input, the measurements (Both low, Low high, High low, Both high) and the result (absolute excess kurtosis).

\`\`\`python
from math import cos, radians, sin

def experiment(x):
    a = radians(x)
    bars = [u * cos(a) + v * sin(a) for u in [-1, 1] for v in [-1, 1]]
    result = abs(sum((z ** 4 for z in bars)) / 4 - 3)
    return bars, result

for x in [0, 10, 20, 30, 40, 45, 50, 60, 70, 80, 90]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The flower example shows how to obtain transformed columns. Their order and signs can change between fits. To check recovery on known signals, mix two independent non-Gaussian sources and compare absolute correlations after separation.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.decomposition import FastICA
model = FastICA(n_components=2, random_state=42, max_iter=1000)
Z = model.fit_transform(X)
print(X.shape, Z.shape)
print(Z[:4].round(3))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "ica-quiz",
  "title": "ICA · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "ica-1",
      "type": "multiple-choice",
      "question": "Does zero correlation guarantee independence for these mixtures?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "At 45 degrees one output being far from zero forces the other to be zero."
    },
    {
      "id": "ica-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Rotation in degrees” to 45. Which value do you get for “Absolute excess kurtosis” (rounded)?",
      "options": [
        "1",
        "2"
      ],
      "correctAnswer": 0,
      "explanation": "At 45 the calculation gives 1. The bars read both low = -1.4142, low high = 0, high low = 0, both high = 1.4142."
    },
    {
      "id": "ica-case",
      "type": "multiple-choice",
      "question": "Two channels have zero correlation. Have you established independence?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "Higher-order dependencies can survive whitening."
    }
  ]
}
\`\`\`

## Summary

Whitening removes correlation. ICA then looks for a rotation that makes the recovered sources as independent as possible.

## Glossary

- **Whitening** — A linear transformation giving the retained coordinates identity covariance.

## References

[scikit-learn.org · Independent Component Analysis (ICA)](https://scikit-learn.org/stable/modules/decomposition.html)

## Related Concepts

[PCA](/topic/pca-article) can remove linear correlation. To see why independence asks more of a representation, revisit [covariance and correlation](/topic/covariance-article).
`;export{n as default};
