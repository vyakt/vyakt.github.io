const e=`---
id: k-means-article
title: "K-Means Clustering"
description: Where would you put three pickup points? Move each one closer to the people who use it.
searchDescription: "Where should three pickup points go? Assign delivery addresses to their nearest centers and update the centroids to follow K-means clustering step by step."
heroImage: /images/lessons/k-means.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 1957
    title: Least squares quantization
    description: Stuart Lloyd
  - year: 1967
    title: The name k-means
    description: James MacQueen
---

# K-Means Clustering

## Prerequisites

[Vectors Matrices](/topic/vectors-matrices-article) · [Ml Concepts](/topic/ml-concepts-article)

## Evolution

### 1957: Least squares quantization

Lloyd worked on representing many signal levels with a few values. Assigning each level to its nearest representative and averaging the assignments gave a way to improve those values.

### 1967: The name k-means

MacQueen described a sequential procedure that updates a group mean when a new observation joins it. The experiment here updates the centers in batches.

## Intuition

\`\`\`learninglab
{"kind":"kmeans"}
\`\`\`

### Follow one delivery

Each dot is a delivery address. Each cross is a pickup point. A line connects an address to its nearest pickup point.

Click **Next step**. Each cross moves to the average location of its assigned addresses. A few addresses may now have a closer option. Watch their lines change.

Keep stepping until the centers settle. Record the sum of squared distances. Use **New start** and repeat. Did both runs finish at the same cost?

### What does k control?

Set Groups to 2. Now the upper island has to compete with the two lower groups for a center. Try 4 and see where the extra center goes. The faraway address at (9, 6) has a strong pull.

## Mathematics

\`\`\`learninglab
{"kind":"center"}
\`\`\`

### Why the average?

Start with addresses at 1, 2 and 3. A center at 1 costs $0+1+4=5$. A center at 2 costs $1+0+1=2$.

For one group, write the cost of putting its center at $c$.

$$J(c)=\\sum_i (x_i-c)^2$$

Its slope is $2\\sum_i(c-x_i)$. Set it to zero and you get $nc=\\sum_i x_i$. The best center is the mean. In two dimensions we take the mean of each coordinate.

### Why the cost falls

For each point $x_i$, let $z_i$ be its group and $c_j$ the center of group $j$.

$$J=\\sum_i\\|x_i-c_{z_i}\\|^2$$

Choosing the nearest center minimizes each term for fixed centers. Moving each center to its group mean minimizes the cost for fixed assignments. Either step can keep the cost unchanged. Neither can raise it.

This explains why the procedure settles. A different start can still find a better solution. The demo leaves an empty center where it is.

### How much does one distant address move a center?

One cluster has four addresses with horizontal average 3. Their coordinates sum to 12. Add an address at 13 and the average becomes 25/5 = 5. Four existing addresses must share a two-unit shift.

In general the new center equals the old center plus the displacement to the incoming point divided by the new count. A small group moves more than a large group in response to the same new address.

If two equally good centers are available, the assignment rule breaks ties. Empty groups have no mean. Implementations need a policy such as restarting an empty center at a poorly represented point.

## In Practice

### Pick a useful number of groups

Fit several values of k. Record the cost, the size of the smallest group and the stability across starting points. The cost can reach zero if every distinct address gets its own center. Would that be a useful delivery plan?

### Try two arcs

Select Two arcs and two groups. Try several starts. A nearest-center rule cuts the plane with a straight boundary between two centers. Switch to [DBSCAN](/topic/dbscan-article) and follow the bends.

Distances depend on the units. Standardize features with unrelated units. For a map in kilometers, keep both axes in kilometers. Check whether travel time would make more sense than straight-line distance.

### Check the proposed pickup locations

A centroid can fall across a river or inside a private building. Snap it to an actual candidate pickup site and recompute travel costs. If the representative must be an observed location, compare a medoid-based solution.

If you have a useful distance scale but no clear number of groups, compare [mean shift](/topic/mean-shift-article). Its bandwidth affects how many centers survive.

## Implementation

### Compare starts on the same addresses

\`\`\`python
import numpy as np
X = np.array([[1,1],[1,2],[2,1],[2,2],[3,1],[4,2],[5,1],[6,2],
              [7,1],[7,2],[8,1],[8,2],[4,5],[5,5],[4,6],[5,6],[9,6]])
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

for k in (2, 3, 4, 5):
    model = KMeans(n_clusters=k, n_init=20, random_state=7).fit(X)
    labels = model.labels_
    print(k, round(model.inertia_, 2), np.bincount(labels),
          round(silhouette_score(X, labels), 3))
    if k == 3:
        print(model.cluster_centers_)
        print("Group for (4, 5)", model.predict([[4, 5]]))
\`\`\`

The browser begins with consecutive addresses. This code samples several starts and keeps the lowest cost. Compare positions and memberships. The numbering of the clusters can change.

## Test Yourself

\`\`\`quiz
{
  "id": "k-means-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "k-means-0",
      "type": "multiple-choice",
      "question": "Which center minimizes squared distances for 1, 2 and 3?",
      "options": [
        "1",
        "2",
        "3"
      ],
      "correctAnswer": 1,
      "explanation": "The mean is 2. The squared distances add up to 2."
    },
    {
      "id": "k-means-1",
      "type": "multiple-choice",
      "question": "The cost stopped falling. What do you know?",
      "options": [
        "The chosen k is correct",
        "Every start gives this answer",
        "This run has settled"
      ],
      "correctAnswer": 2,
      "explanation": "A different initialization can reach a different local solution."
    },
    {
      "id": "k-means-2",
      "type": "multiple-choice",
      "question": "One input changes from meters to centimeters. What could change?",
      "options": [
        "The nearest center",
        "Only the axis label",
        "The number of observations"
      ],
      "correctAnswer": 0,
      "explanation": "That feature now contributes 10,000 times as much to squared distances if we keep the other units fixed."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Assign each point to the nearest center. Recompute the means. Repeat until the assignments settle. Check how the result changes with k, scale and initialization.

## Glossary

- **Centroid**. The mean of the points in a group.
- **Inertia**. The sum of squared distances to assigned centers.
- **Initialization**. The choice of centers before the first assignment.

## References

[Scikit-learn guide to K-Means Clustering](https://scikit-learn.org/stable/modules/clustering.html)

## Related Concepts

Try the same points with [DBSCAN](/topic/dbscan-article) and [hierarchical clustering](/topic/hierarchical-clustering-article) in the [comparison playground](/compare). Which groups still appear?
`;export{e as default};
