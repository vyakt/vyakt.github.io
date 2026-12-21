const e=`---
id: cluster-metrics-article
title: "Clustering Metrics: Silhouette, ARI and Davies–Bouldin"
description: "Does a point fit the group it joined?"
searchDescription: "Calculate a point’s silhouette score and compare ways to evaluate clusters. Learn when to use the adjusted Rand index or the Davies–Bouldin score."
heroImage: /images/lessons/cluster-metrics.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1974
    title: A variance ratio for clusters
    description: Tadeusz Caliński and Jerzy Harabasz
  - year: 1987
    title: Silhouettes
    description: Peter Rousseeuw
---

# Clustering Metrics: Silhouette, ARI and Davies–Bouldin

## Prerequisites

[K-Means Clustering](/topic/k-means-article)

## Evolution

### 1974: A variance ratio for clusters

The authors used a ratio of between-group to within-group variation to evaluate partitions. A single score made different candidate cluster counts easier to compare.

### 1987: Silhouettes

Silhouette plots compared each observation with its own cluster and its nearest alternative. This made it possible to inspect poor individual assignments as well as the overall average.

## Intuition

A point near the edge of a cluster could fit either group. Compare how far it sits from its current neighbors with how far it sits from the nearest alternative group.

\`\`\`learninglab
{"kind":"experiment","scene":"cluster-metrics","control":"Other-group distance","output":"Silhouette","labels":["Within","Nearest other"],"rows":[[0.5,2,0.5,-0.75],[1,2,1,-0.5],[1.5,2,1.5,-0.25],[2,2,2,0],[3,2,3,0.333333333],[4,2,4,0.5],[5,2,5,0.6],[6,2,6,0.666666667],[8,2,8,0.75],[10,2,10,0.8]]}
\`\`\`

### Does a point fit the group it joined?

Its average distance to peers is two. Change the mean distance to the nearest other group. The sign of the silhouette tells you which group is closer on average.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Other-group distance","output":"Silhouette","rows":[[0.5,-0.75],[1,-0.5],[1.5,-0.25],[2,0],[3,0.333333333],[4,0.5],[5,0.6],[6,0.666666667],[8,0.75],[10,0.8]],"calculation":"Silhouette = ({x} − 2) / max(2, {x}) ≈ {y}."}
\`\`\`

### Score one assignment

Measure the distance from the point to every other member of its own group. Exclude the point itself. Suppose the mean is 2. Repeat for each other cluster and keep the smallest of their mean distances.

If the nearest alternative mean is 5, the gap is 3. Divide by the larger distance, 5, to get 0.6. If the alternative mean falls to 1, the score becomes −1/2.

Averaging these scores gives a silhouette for the partition. Plot the distribution within each group. A large tight group can mask a small group with many negative scores.

For point i, a is the mean distance within its group and b is the smallest mean distance to a different group. The usual convention assigns zero to a singleton.

$$s_i=\\frac{b_i-a_i}{\\max(a_i,b_i)}$$

## In Practice

### Cluster scores in practice

With reference labels use the adjusted Rand index (ARI), which compares pair agreements after chance correction.

Davies–Bouldin averages each group’s worst ratio of combined scatter to center separation. Lower is better for that ratio.

### Where it can go wrong

Compactness scores may penalize valid curved groups. Decide how to treat noise points. A silhouette score needs at least two groups and fewer groups than observations.

## Implementation

### Reproduce the chart

The input is **other-group distance**. Each line prints the input, the measurements (Within, Nearest other) and the result (silhouette).

\`\`\`python
def experiment(x):
    bars = [2, x]
    result = (x - 2) / max(bars)
    return bars, result

for x in [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Compare the silhouette at two, three and four centers. The synthetic points form compact clouds. Repeat with curved clusters before trusting a distance-based score to choose between shapes.

\`\`\`python
from sklearn.datasets import make_blobs
X, labels = make_blobs(n_samples=90, centers=3, cluster_std=0.5, random_state=42)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
for k in [2, 3, 4]:
    groups = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
    print(k, silhouette_score(X, groups))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "cluster-metrics-quiz",
  "title": "Cluster scores · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "cluster-metrics-1",
      "type": "multiple-choice",
      "question": "What does a negative silhouette suggest?",
      "options": [
        "The point must be noise",
        "Another group is closer on average"
      ],
      "correctAnswer": 1,
      "explanation": "It identifies a possible mismatch without establishing its cause."
    },
    {
      "id": "cluster-metrics-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Other-group distance” to 4. Which value do you get for “Silhouette” (rounded)?",
      "options": [
        "0.5",
        "-0.75"
      ],
      "correctAnswer": 0,
      "explanation": "At 4 the calculation gives 0.5. The bars read within = 2, nearest other = 4."
    },
    {
      "id": "cluster-metrics-case",
      "type": "multiple-choice",
      "question": "One point is closer on average to another cluster than its own. What sign does its silhouette have?",
      "options": [
        "Negative",
        "Positive"
      ],
      "correctAnswer": 0,
      "explanation": "The alternative distance minus the within-cluster distance is negative."
    }
  ]
}
\`\`\`

## Summary

A silhouette near zero means a point is about as close on average to another cluster as it is to its own. Inspect those points near the boundary.

## Glossary

- **Silhouette** — A normalized comparison of within-group and nearest-other-group distances.

## References

[scikit-learn.org · Clustering Metrics: Silhouette, ARI and Davies–Bouldin](https://scikit-learn.org/stable/modules/clustering.html)

## Related Concepts

Use the [clustering playground](/compare) to produce different partitions. Compare the compact groups of [K-means](/topic/k-means-article) with the curved groups that [DBSCAN](/topic/dbscan-article) can find.
`;export{e as default};
