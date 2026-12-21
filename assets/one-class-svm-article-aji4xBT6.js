const e=`---
id: one-class-svm-article
title: "One-Class SVM"
description: "How far can a point move before it leaves the learned region?"
searchDescription: "Train on normal machine behavior and move a test point toward the boundary. Read the One-Class SVM decision score to see when it flags an anomaly."
heroImage: /images/lessons/one-class-svm.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - anomaly-detection
timeline:
  - year: 1995
    title: Kernel classification
    description: Corinna Cortes and Vladimir Vapnik
  - year: 1999
    title: A boundary for familiar data
    description: Schölkopf and colleagues
---

# One-Class SVM

## Prerequisites

[Support Vector Machines: A Visual Journey](/topic/svm-article)

## Evolution

### 1995: Kernel classification

Support-vector networks used similarities to construct separating surfaces in a transformed feature space. The model can evaluate those similarities without explicitly listing the transformed coordinates.

### 1999: A boundary for familiar data

Support Vector Method for Novelty Detection separated mapped observations from the origin. A new point could then be scored by which side of the learned boundary it occupied.

[Schölkopf and colleagues](https://papers.nips.cc/paper/1999/hash/8725fb777f25776ffa9076e44fcfd776-Abstract.html)

## Intuition

You have recordings of a machine running normally. Failures are too rare to supply a useful second class. Learn a region that contains familiar recordings, then rank new observations by how far their scores fall outside it.

\`\`\`learninglab
{"kind":"experiment","scene":"one-class-svm","control":"Test position","output":"Decision score","labels":["Left support","Right support"],"rows":[[-3,0.0676676416,0.000167731314,-0.282164627],[-2.5,0.162326234,0.00109374556,-0.186580021],[-2,0.30326533,0.00555449827,-0.0411801719],[-1.5,0.441248451,0.0219684668,0.113216918],[-1,0.5,0.0676676416,0.217667642],[-0.5,0.441248451,0.162326234,0.253574685],[0,0.30326533,0.30326533,0.25653066],[0.5,0.162326234,0.441248451,0.253574685],[1,0.0676676416,0.5,0.217667642],[1.5,0.0219684668,0.441248451,0.113216918],[2,0.00555449827,0.30326533,-0.0411801719],[2.5,0.00109374556,0.162326234,-0.186580021],[3,0.000167731314,0.0676676416,-0.282164627]]}
\`\`\`

### How far can a point move before it leaves the learned region?

Two support points sit at −1 and 1. Each contributes a weighted RBF similarity. Move a test point and subtract a fixed offset of 0.35.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Test position","output":"Decision score","rows":[[-3,-0.282164627],[-2.5,-0.186580021],[-2,-0.0411801719],[-1.5,0.113216918],[-1,0.217667642],[-0.5,0.253574685],[0,0.25653066],[0.5,0.253574685],[1,0.217667642],[1.5,0.113216918],[2,-0.0411801719],[2.5,-0.186580021],[3,-0.282164627]],"calculation":"At position {x}, add the two weighted kernel values and subtract 0.35. Score ≈ {y}."}
\`\`\`

### Build the boundary from two similarities

At position 0 each reference point is one unit away. Both Gaussian similarities are exp(−1/2), about 0.607. Weight each by one half and subtract 0.35. The result is about 0.257.

At position 3 the distances become 4 and 2. The weighted similarities sum to about 0.068. Subtracting the same offset gives a negative score. The boundary lies where this sum equals the offset.

Training finds a separating plane in kernel feature space using the origin as a reference. The parameter nu controls the trade-off between allowing exceptions and using more support vectors.

The kernel width determines how locally each point contributes.

The learned coefficients α weight similarities K to support observations. The offset ρ places the boundary. The graph fixes these terms so you can isolate the effect of moving the query.

$$f(x)=\\sum_i\\alpha_iK(x_i,x)-\\rho$$

## In Practice

### One-Class SVM in practice

Train on mostly ordinary observations for novelty detection. Scale features first. Tune the kernel width and nu using an evaluation set that resembles future inputs.

### Where it can go wrong

A very narrow kernel can draw separate regions around individual training points.

Nu constrains training errors and support fractions rather than fixing the future anomaly rate.

## Implementation

### Reproduce the chart

The input is **test position**. Each line prints the input, the measurements (Left support, Right support) and the result (decision score).

\`\`\`python
from math import exp

def experiment(x):
    bars = [0.5 * exp(-0.5 * (x - v) ** 2) for v in [-1, 1]]
    result = sum(bars) - 0.35
    return bars, result

for x in [-3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The synthetic example deliberately fits with an extreme point included. Repeat the fit without the last point and score it afterward. Compare the result across several gamma values after scaling the input features.

\`\`\`python
from sklearn.datasets import make_blobs
X, labels = make_blobs(n_samples=90, centers=3, cluster_std=0.5, random_state=42)
import numpy as np
from sklearn import svm
X = np.vstack([X, [30, 30]])
model = svm.OneClassSVM(nu=0.05)
flags = model.fit_predict(X)
print("Flagged rows", np.where(flags == -1)[0])
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "one-class-svm-quiz",
  "title": "One-Class SVM · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "one-class-svm-1",
      "type": "multiple-choice",
      "question": "Which score signals a point outside this region?",
      "options": [
        "Negative",
        "Positive"
      ],
      "correctAnswer": 0,
      "explanation": "The summed similarity has fallen below the learned offset."
    },
    {
      "id": "one-class-svm-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Test position” to 0. Which value do you get for “Decision score” (rounded)?",
      "options": [
        "-0.28216",
        "0.25653"
      ],
      "correctAnswer": 1,
      "explanation": "At 0 the calculation gives 0.25653. The bars read left support = 0.30327, right support = 0.30327."
    },
    {
      "id": "one-class-svm-case",
      "type": "multiple-choice",
      "question": "What score does a point extremely far from both supports approach?",
      "options": [
        "−0.35",
        "Zero"
      ],
      "correctAnswer": 0,
      "explanation": "Both kernel contributions vanish and the offset remains."
    }
  ]
}
\`\`\`

## Summary

A one-class SVM learns a boundary from examples of ordinary behavior. Use a separate set of known incidents to check which events fall outside it.

## Glossary

- **Novelty detection** — Checking new observations against a reference population.

## References

[scikit-learn.org · One-Class SVM](https://scikit-learn.org/stable/modules/outlier_detection.html)

## Related Concepts

Compare this learned boundary with the neighborhood scores in [Local Outlier Factor](/topic/local-outlier-factor-article) and the path lengths in [Isolation Forest](/topic/isolation-forest-article).
`;export{e as default};
