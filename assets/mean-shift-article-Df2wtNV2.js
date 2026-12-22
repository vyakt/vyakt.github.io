const e=`---
id: mean-shift-article
title: "Mean Shift"
description: "Which way should a point move to find a dense patch?"
searchDescription: "Move a window along a street and recalculate the meeting point from nearby locations. Follow mean shift as it moves toward a dense region."
heroImage: /images/lessons/mean-shift.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 1975
    title: Estimating a density gradient
    description: Keinosuke Fukunaga and Larry Hostetler
  - year: 2002
    title: Finding regions in images
    description: Dorin Comaniciu and Peter Meer
---

# Mean Shift

## Prerequisites

[K-Means Clustering](/topic/k-means-article)

## Evolution

### 1975: Estimating a density gradient

A local average displacement can indicate where sample density increases. Repeating those displacements offers a way to find peaks without first choosing a number of clusters.

### 2002: Finding regions in images

A widely used mean shift treatment showed how local modes in feature space could organize image pixels into coherent regions. The window size controls what counts as a local pattern.

## Intuition

Imagine picking a meeting place on a street. Each time you stop, ask the people within two blocks where they live. Move to their average address. Repeating that rule draws different starting places toward busy parts of the street.

\`\`\`learninglab
{"kind":"experiment","scene":"mean-shift","control":"Window center","output":"Next center","labels":["At 1","At 2","At 3","At 7","At 8"],"rows":[[0,1,1,0,0,0,1.5],[1,1,1,1,0,0,2],[1.5,1,1,1,0,0,2.0],[2,1,1,1,0,0,2],[2.5,1,1,1,0,0,2.0],[3,1,1,1,0,0,2],[4,0,1,1,0,0,2.5],[5,0,0,1,1,0,5],[6,0,0,0,1,1,7.5],[7,0,0,0,1,1,7.5],[7.5,0,0,0,1,1,7.5],[8,0,0,0,1,1,7.5],[9,0,0,0,1,1,7.5]]}
\`\`\`

### Which way should a point move to find a dense patch?

Place a window of radius two over the positions 1, 2, 3, 7 and 8. A lit bar means that location is inside. The readout gives the next center.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Window center","output":"Next center","rows":[[0,1.5],[1,2],[1.5,2.0],[2,2],[2.5,2.0],[3,2],[4,2.5],[5,5],[6,7.5],[7,7.5],[7.5,7.5],[8,7.5],[9,7.5]],"calculation":"Average the addresses lit inside [{x} − 2, {x} + 2]. Next center ≈ {y}."}
\`\`\`

### Follow a window to its resting place

At position 4 the window covers 2 through 6. Only addresses 2 and 3 qualify. Their average is 2.5, a displacement of −1.5.

The window around 2.5 now includes 1, 2 and 3. Their average is 2. Another step from 2 leaves the window in place. Starting at 7 finds the other group at 7.5.

A flat window gives every included address the same weight. A smooth kernel can give closer addresses more influence. Merge nearby resting places to obtain a set of cluster centers.

The weights here are ones inside the window and zeros outside. Their sum counts the selected addresses. If a proposed starting window is empty, move the starting point onto an observation.

$$x_{\\rm next}=\\frac{\\sum_i w_i x_i}{\\sum_i w_i}$$

## In Practice

### Mean Shift in practice

Start from several seeds and merge nearby converged modes. Tune bandwidth in the units of the scaled features.

### Where it can go wrong

A wide window can combine distinct peaks. A narrow one can turn isolated observations into separate groups.

## Implementation

### Reproduce the chart

The input is **window center**. Each line prints the input, the measurements (At 1, At 2, At 3, At 7, At 8) and the result (next center).

\`\`\`python
def experiment(x):
    points = [1, 2, 3, 7, 8]
    bars = [int(abs(p - x) <= 2) for p in points]
    result = sum((p * w for p, w in zip(points, bars))) / sum(bars)
    return bars, result

for x in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Change the bandwidth from 2 to 0.4 and count the resulting groups. A small window may give each local bump its own center. A very wide window can pull separate groups into one.

\`\`\`python
from sklearn.datasets import make_blobs
X, labels = make_blobs(n_samples=90, centers=3, cluster_std=0.5, random_state=42)
from sklearn.cluster import MeanShift
from collections import Counter
model = MeanShift(bandwidth=2)
print(Counter(model.fit_predict(X).tolist()))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "mean-shift-quiz",
  "title": "Mean Shift · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "mean-shift-1",
      "type": "multiple-choice",
      "question": "From a center of 8 where does this window move?",
      "options": [
        "7.5",
        "8"
      ],
      "correctAnswer": 0,
      "explanation": "The window contains 7 and 8. Their mean is (7 + 8) ÷ 2 = 7.5, so the center moves half a unit to the left."
    },
    {
      "id": "mean-shift-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Window center” to 5. Which value do you get for “Next center” (rounded)?",
      "options": [
        "1.5",
        "5"
      ],
      "correctAnswer": 1,
      "explanation": "At 5 the calculation gives 5. The bars read at 1 = 0, at 2 = 0, at 3 = 1, at 7 = 1, at 8 = 0."
    },
    {
      "id": "mean-shift-case",
      "type": "multiple-choice",
      "question": "With radius two and center five, which addresses enter the window?",
      "options": [
        "3 and 7",
        "2 and 8"
      ],
      "correctAnswer": 0,
      "explanation": "Both endpoints are included. This symmetric start stays at five."
    }
  ]
}
\`\`\`

## Summary

Mean shift repeatedly moves a window toward the local average. Starting windows that settle on the same peak form a cluster.

## Glossary

- **Bandwidth** — The distance scale that defines a local neighborhood.

## References

[scikit-learn.org · Mean Shift](https://scikit-learn.org/stable/modules/clustering.html)

## Related Concepts

Compare a moving window with the fixed number of centers in [K-means](/topic/k-means-article). Explore how a neighborhood radius affects a density estimate in [DBSCAN](/topic/dbscan-article).
`;export{e as default};
