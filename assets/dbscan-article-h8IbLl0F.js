const n=`---
id: dbscan-article
title: "DBSCAN"
description: Can you follow a curved group of points and leave isolated observations unassigned?
searchDescription: "Explore DBSCAN on a scatter plot. Adjust the neighborhood radius and minimum point count to see how dense groups form and which points become noise."
heroImage: /images/lessons/dbscan.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 1996
    title: Density-connected groups
    description: Ester, Kriegel, Sander and Xu
  - year: 1999
    title: Ordering by density
    description: Ankerst and colleagues
---

# DBSCAN

## Prerequisites

[Vectors Matrices](/topic/vectors-matrices-article) · [K Means](/topic/k-means-article)

## Evolution

### 1996: Density-connected groups

DBSCAN used local neighborhoods to trace irregular spatial clusters. It also gave isolated observations a noise label.

### 1999: Ordering by density

OPTICS records how easily observations can be reached across a range of neighborhood scales. It helps when a single radius hides useful structure.

## Intuition

\`\`\`learninglab
{"kind":"dbscan"}
\`\`\`

### Follow the circle

Click a point. Its dashed circle shows the search radius. The selected point counts as one of its own neighbors.

A **core point** has enough neighbors to start or extend a group. Solid dots mark these points. A hollow dot can join a nearby core point’s group. Growth stops there. A cross marks a point that remains outside every group.

### Find the two arcs

Switch to Two arcs. Set Minimum points to 3 and Radius to 0.8. Follow the two chains. Raise the radius until they join. Then try 0.5. Which points still have enough neighbors?

## Mathematics

\`\`\`learninglab
{"kind":"density"}
\`\`\`

### Count the neighbors

On the line above, start at 2. A radius of 1 reaches 1, 2 and no other point. At radius 2 you reach 0, 1, 2 and 4. With a minimum of four, 2 is now a core point.

The neighborhood of $p$ includes points on the edge of the circle.

$$N_\\varepsilon(p)=\\{q:d(p,q)\\le\\varepsilon\\}$$

A point is core when $|N_\\varepsilon(p)|\\ge m$. Connect core points within radius of each other. Each connected component becomes a cluster. Assign nearby border points to that cluster.

A border point can touch two clusters. Its assignment can depend on the order of the rows. It cannot connect the two clusters on its own.

### Why a border point cannot extend a cluster

Take seven positions at 0, 0.1, 0.2, 0.3, 0.55, 0.8 and 1.1. Use radius 0.26 and require four observations including the point itself. The point at 0.2 has four nearby observations and qualifies as a core.

The point at 0.3 also qualifies. Its neighbor at 0.55 sees only 0.3, itself and 0.8. It belongs to the cluster as a border point. Its own neighborhood is too small to extend the cluster.

The observation at 0.8 therefore stays outside. A path of short edges alone is insufficient. Each step that extends the group must start at a core point. Lowering the minimum count to three makes 0.55 a core.

## In Practice

### Choose a radius

Start with a useful minimum group density. For each point find the distance to its m-th neighbor, counting itself. Sort those distances. A sharp rise suggests a radius worth testing.

Track both the number of groups and the fraction marked as noise. A setting that rejects nearly every point can make the remaining groups look excellent.

### When one radius fails

A radius that joins a sparse group may also merge two dense groups. Try OPTICS or [HDBSCAN](/topic/hdbscan-article) when densities vary. In high dimensions, check whether the distance still separates neighbors from unrelated points.

### Treat noise as a decision to inspect

Report the percentage of unassigned rows next to the number of groups. If a setting achieves clean groups by rejecting most observations, examine the rejected examples before using the result for segmentation.

## Implementation

### Recreate the two arcs

\`\`\`python
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

a = np.linspace(0, np.pi, 13)
X = np.vstack([np.c_[3.6+2.6*np.cos(a), 3.1+2.6*np.sin(a)],
               np.c_[6.2-2.6*np.cos(a), 4-2.6*np.sin(a)]])
distances, _ = NearestNeighbors(n_neighbors=3).fit(X).kneighbors(X)
print("Third neighbor", np.sort(distances[:, 2]))
for radius in (0.5, 0.8, 2.5):
    model = DBSCAN(eps=radius, min_samples=3).fit(X)
    labels = model.labels_
    print(radius, "groups", len(set(labels) - {-1}),
          "core", len(model.core_sample_indices_), "noise", sum(labels == -1))
\`\`\`

The label −1 marks noise. Look at the two ends of each arc. At radius 0.8 they can join a group even though they lack enough neighbors to extend it.

## Test Yourself

\`\`\`quiz
{
  "id": "dbscan-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "dbscan-0",
      "type": "multiple-choice",
      "question": "At radius 2, how many points lie within reach of 2 in [0, 1, 2, 4, 7]?",
      "options": [
        "4",
        "3",
        "5"
      ],
      "correctAnswer": 0,
      "explanation": "The point counts itself. Both endpoints at distance 2 count too."
    },
    {
      "id": "dbscan-1",
      "type": "multiple-choice",
      "question": "Can a border point alone join two core components?",
      "options": [
        "Always",
        "No",
        "Only if the radius is zero"
      ],
      "correctAnswer": 1,
      "explanation": "A border point may be assigned to either cluster, but the search expands only from core points. It cannot bridge two core components."
    },
    {
      "id": "dbscan-2",
      "type": "multiple-choice",
      "question": "All rows have label −1. What should you check first?",
      "options": [
        "The number of centroids",
        "The target label",
        "The radius and minimum count"
      ],
      "correctAnswer": 2,
      "explanation": "No neighborhood reached the required density."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Count neighbors, connect dense regions and attach their border points. Inspect the unassigned observations before interpreting the clusters.

## Glossary

- **Radius**. The maximum neighbor distance, often called eps.
- **Core**. A point whose neighborhood reaches the required count.
- **Border**. A non-core neighbor of a core point.
- **Noise**. An observation left outside all clusters.

## References

[Scikit-learn guide to DBSCAN](https://scikit-learn.org/stable/modules/clustering.html)

## Related Concepts

If one radius breaks up a sparse group, inspect [OPTICS reachability plots](/topic/optics-article) or see how [HDBSCAN](/topic/hdbscan-article) compares groups across density levels.
`;export{n as default};
