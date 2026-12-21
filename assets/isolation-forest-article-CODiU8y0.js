const e=`---
id: isolation-forest-article
title: "Isolation Forest"
description: "Which observations are easiest to separate?"
searchDescription: "Trace how random splits isolate an unusual transaction. Change the average path length to see how an isolation forest calculates an anomaly score."
heroImage: /images/lessons/isolation-forest.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - anomaly-detection
timeline:
  - year: 2000
    title: Local outlier factors
    description: Breunig and colleagues
  - year: 2008
    title: Isolation Forest
    description: Liu, Ting and Zhou
---

# Isolation Forest

## Prerequisites

[Random Forests](/topic/random-forests-article)

## Evolution

### 2000: Local outlier factors

LOF compared the local reachability density of each observation with that of its neighbors. A sparse region could have a different standard of normality from a dense one.

### 2008: Isolation Forest

Isolation Forest ranked observations by how quickly random partitions separated them. A short path provided evidence of unusual behavior.

## Intuition

Picture five transactions of 10, 11, 12, 13 and 90 units. Pick a random threshold between the smallest and largest. Most choices leave the transaction of 90 all by itself. The forest uses the number of cuts it takes to do this.

\`\`\`learninglab
{"kind":"experiment","scene":"isolation-forest","control":"Mean path length","output":"Anomaly score","labels":["Observed path","Reference"],"rows":[[1,1,6,0.890898718],[2,2,6,0.793700526],[3,3,6,0.707106781],[4,4,6,0.629960525],[5,5,6,0.561231024],[6,6,6,0.5],[8,8,6,0.396850263],[10,10,6,0.314980262],[12,12,6,0.25]]}
\`\`\`

### Which observations are easiest to separate?

A forest repeatedly selects random features and random cuts. Change the mean number of cuts needed to isolate one row. Compare with a reference path length of six.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Mean path length","output":"Anomaly score","rows":[[1,0.890898718],[2,0.793700526],[3,0.707106781],[4,0.629960525],[5,0.561231024],[6,0.5],[8,0.396850263],[10,0.314980262],[12,0.25]],"calculation":"Paper score = 2 raised to (−{x}/6) ≈ {y}."}
\`\`\`

### From random cuts to a score

The interval between 13 and 90 occupies 77 of the 80 possible units. A uniform first cut isolates the largest transaction with probability 77/80. A middle transaction needs cuts on both sides.

In several dimensions each node first picks a feature and then a cut. Follow each transaction to a terminal node. Average the resulting path lengths over trees, allowing for unfinished isolation in leaves with multiple observations.

Divide by a reference path length for the subsample size. The example fixes that length at six. A path of six gives a score of 0.5. A path of three gives about 0.707. Shorter paths score higher.

The length h counts the cuts a point experiences. The reference c depends on the subsample size n. Some libraries reverse the score direction so that a larger value indicates a more typical point.

$$s(x,n)=2^{-E[h(x)]/c(n)}$$

## In Practice

### Isolation Forest in practice

Rank the highest original scores and review representative examples.

Set a threshold using your review capacity and known anomalies. Check the sign convention of your implementation.

### Where it can go wrong

A rare but valid customer segment may be easy to isolate. Feature choice can matter more than adding trees.

## Implementation

### Reproduce the chart

The input is **mean path length**. Each line prints the input, the measurements (Observed path, Reference) and the result (anomaly score).

\`\`\`python
def experiment(x):
    bars = [x, 6]
    result = 2 ** (-x / 6)
    return bars, result

for x in [1, 2, 3, 4, 5, 6, 8, 10, 12]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The code flags rows with −1. The library’s score_samples function uses the opposite direction from the positive anomaly score above. Sort the most negative library scores first and check where the inserted row lands.

\`\`\`python
from sklearn.datasets import make_blobs
X, labels = make_blobs(n_samples=90, centers=3, cluster_std=0.5, random_state=42)
import numpy as np
from sklearn import ensemble
X = np.vstack([X, [30, 30]])
model = ensemble.IsolationForest(random_state=42)
flags = model.fit_predict(X)
print("Flagged rows", np.where(flags == -1)[0])
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "isolation-forest-quiz",
  "title": "Isolation Forest · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "isolation-forest-1",
      "type": "multiple-choice",
      "question": "Which row scores higher in this formula?",
      "options": [
        "One isolated in two cuts",
        "One isolated in eight cuts"
      ],
      "correctAnswer": 0,
      "explanation": "The exponential decreases as path length rises."
    },
    {
      "id": "isolation-forest-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Mean path length” to 5. Which value do you get for “Anomaly score” (rounded)?",
      "options": [
        "0.8909",
        "0.56123"
      ],
      "correctAnswer": 1,
      "explanation": "At 5 the calculation gives 0.56123. The bars read observed path = 5, reference = 6."
    },
    {
      "id": "isolation-forest-case",
      "type": "multiple-choice",
      "question": "Which point is most likely to be isolated by one uniform cut among 10, 11, 12, 13 and 90?",
      "options": [
        "90",
        "12"
      ],
      "correctAnswer": 0,
      "explanation": "Most of the available interval lies between 13 and 90."
    }
  ]
}
\`\`\`

## Summary

Random cuts tend to separate unusual points early. Isolation Forest averages path lengths across many trees before scoring a row.

## Glossary

- **Path length** — The number of tree edges traversed before isolating an observation, with an adjustment for unresolved leaves.

## References

[scikit-learn.org · Isolation Forest](https://scikit-learn.org/stable/modules/outlier_detection.html)

## Related Concepts

If an observation is unusual only within its neighborhood, try [Local Outlier Factor](/topic/local-outlier-factor-article). To learn a boundary around normal data, see [One-Class SVM](/topic/one-class-svm-article).
`;export{e as default};
