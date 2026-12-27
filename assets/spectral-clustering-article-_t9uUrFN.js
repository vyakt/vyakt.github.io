const e=`---
id: spectral-clustering-article
title: "Spectral Clustering"
description: "Can you separate two running tracks from GPS readings when both tracks share a center?"
searchDescription: "Explore spectral clustering on two running tracks. See why K-Means splits both loops, build a neighborhood graph and cluster the same GPS readings by their scores."
heroImage: /images/lessons/spectral-clustering.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 2000
    title: Normalized cuts
    description: Jianbo Shi and Jitendra Malik
  - year: 2002
    title: Clustering in spectral coordinates
    description: Ng, Jordan and Weiss
---

# Spectral Clustering

## Prerequisites

[K-Means](/topic/k-means-article) · [Eigenvalues, Eigenvectors and SVD](/topic/eigenvectors-svd-article)

## Evolution

### 2000: Normalized cuts

The authors cast image segmentation as a graph partition. Scaling the cut by the volume on either side reduces the temptation to split off a single weakly connected vertex.

### 2002: Clustering in spectral coordinates

Their algorithm used a set of eigenvectors of a normalized similarity matrix to represent observations. A familiar clustering algorithm could then group the transformed rows.

## Intuition

### Introduction

A park has an inner running track and an outer one. A fitness app has recorded 48 positions during a morning run. The park manager wants to know which readings came from each track.

The app saved the coordinates without the track names. We have converted them to meters on a local map.

![Each dot is a simulated GPS reading. A and B are 20 meters apart on the east side of the park.](/images/lessons/spectral-clustering-example.svg)

### K-Means

You can follow each loop by eye. Can [K-Means](/topic/k-means-article) do the same? Set the number of groups to two and press **Run K-Means**.

\`\`\`learninglab
{"kind":"track-map"}
\`\`\`

Look at the crosses. Each marks the center of a group. A runner on the north side of either track is closer to the northern cross. K-Means has split the park into two halves.

Both tracks circle the same spot. Even if we gave K-Means the correct groups, their means would sit almost on top of each other.

### Neighbors

Choose **Find neighbors**. Start at A. The readings just ahead and behind it are about 10 meters away. Follow those short steps and you can trace the inner loop.

There is a catch. The GPS reading at B drifted inward. It falls within 20 meters of A. If you keep following every short connection, you can reach the other track too.

### Similarity Graph

Choose **Connect points**. Each dot is a **node**. A line, or **edge**, joins two readings within 20 meters. Together they form a **similarity graph**.

Try separating the loops by erasing a single line. Now imagine separating the north and south halves. You would have to break both loops in two places each.

### Spectral Embedding

Give each reading a score. Ask neighboring readings to have similar scores, while keeping some spread across the park. The single link between the tracks gives the scores room to change from one loop to the other.

Choose **Show embedding**. Each dot moves horizontally to its score. Choose **Cluster scores**, then **Return to map**. The same K-Means algorithm can now follow both loops.

## Mathematics

### Distance

The map shows 24 readings on each of two running tracks. Coordinates are in meters from the park center. The outer reading at B has drifted 10 meters inward.

![Each dot is a simulated GPS reading. A and B are 20 meters apart on the east side of the park.](/images/lessons/spectral-clustering-example.svg)

A is at $(40,0)$ and B is at $(60,0)$. Their distance is

$$d(A,B)=\\sqrt{(60-40)^2+(0-0)^2}=20.$$

Connect distinct readings at most 20 meters apart. The link from A to B just qualifies. Each loop has 24 links. The extra link between them brings the total to 49.

### Normalized Cut

To separate the tracks, cut the link from A to B. To separate the two groups found by K-Means on the map, cut four links. Switch between the two groupings below. The red dashes mark the cuts.

\`\`\`learninglab
{"kind":"track-cut"}
\`\`\`

Counting broken links alone can favor a tiny group. To account for group size and connectivity, count the ends of links touching each group. This count is its **volume**.

Each track has 24 internal links and one end of the crossing link. Its volume is $2(24)+1=49$. If $c$ links cross between groups of volumes $v_1$ and $v_2$, the **normalized cut** is

$$\\operatorname{Ncut}=\\frac{c}{v_1}+\\frac{c}{v_2}.$$

| Grouping | Calculation | Cost |
| --- | --- | --- |
| Map coordinates | $4/50+4/48$ | 0.1633 |
| Running tracks | $1/49+1/49$ | 0.0408 |

### Graph Laplacian

How can we find a good split without trying every partition? Replace the two group labels with scores that can change gradually.

Write $W_{ij}=1$ when readings $i$ and $j$ share a link and zero otherwise. Put the number of neighbors of each reading on the diagonal of $D$. The **graph Laplacian** is $L=D-W$.

A has three neighbors. Its row of $L$ has a 3 on the diagonal and a $-1$ for each neighbor. For a vector of scores $f$, the quantity

$$f^T L f=\\sum_{\\{i,j\\}\\,\\in\\,E}(f_i-f_j)^2$$

adds the squared score difference across each link in the set $E$ once. A low value means most neighbors have similar scores.

### Spectral Embedding

Giving every reading the same score makes the sum zero. We need a score that varies. Set the degree-weighted mean to zero and fix the scale with $f^T D f=1$. Minimizing the sum under these conditions gives the first nonconstant solution of

$$Lf=\\lambda Df.$$

This graph is connected. Its smallest eigenvalue is zero and belongs to the constant vector. The next eigenvalue is about 0.0073. Its eigenvector gives one score per reading.

For display, scale the largest absolute score to 1. A and B score about $+0.12$ and $-0.12$. Farther around the loops the scores approach $+1$ and $-1$. K-Means on these scores separates the tracks. Reversing every sign gives the same split.

## In Practice

### Choosing a Radius

The park has 48 GPS readings. The slider controls how close two readings must be to share a link. Watch the outer track as you change the radius.

\`\`\`learninglab
{"kind":"track-radius"}
\`\`\`

- At **18 m**, the inner loop connects. Every outer reading is isolated.
- At **20 m**, both loops close. Only one link crosses between them.
- At **30 m**, the graph has 26 links between tracks. Many shortcuts now compete with the links along each loop.

### Limitations

If the park center is known and the tracks are circular, distance from the center is a simpler feature. The inner readings are 40 meters away. The outer readings are 60 or 70 meters away.

Spectral clustering becomes useful when paths bend and no single center describes them. Check the graph before trusting the groups. If the positions arrive at irregular intervals, a fixed radius may miss long gaps along a path.

## Implementation

### Python

Simulate 24 readings on each track at equal angles. Move the first outer reading from 70 to 60 meters to reproduce the GPS error. Fit K-Means to the map, then to the first nonconstant eigenvector.

\`\`\`python
import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans

angles = np.arange(24) * np.pi / 12
unit = np.c_[np.cos(angles), np.sin(angles)]
X = np.vstack([40 * unit, 70 * unit])
X[24] = [60, 0]

dist = np.linalg.norm(X[:, None] - X, axis=2)
W = ((dist <= 20 + 1e-9) & ~np.eye(len(X), dtype=bool)).astype(float)
D = np.diag(W.sum(axis=1))
values, vectors = eigh(D - W, D)
score = vectors[:, 1]
score = score / np.max(np.abs(score))
print("Eigenvalue", values[1], "A and B", score[[0, 24]])

for name, data in [("Map", X), ("Scores", score[:, None])]:
    labels = KMeans(2, init=data[:2].copy(), n_init=1).fit_predict(data)
    left = labels == 0
    crossing = W[left][:, ~left].sum()
    volumes = W[left].sum(), W[~left].sum()
    cost = sum(crossing / v for v in volumes)
    print(name, int(crossing), round(cost, 4))
\`\`\`

The map split cuts four links. The score split cuts one. Both runs start from the first two observations so you can reproduce the animation.

### Scikit-learn

Pass the neighborhood matrix to the estimator as a precomputed similarity matrix. The first and last 24 rows identify the simulated tracks. Use that information only to check the result.

\`\`\`python
import numpy as np
from sklearn.cluster import SpectralClustering

angles = np.arange(24) * np.pi / 12
unit = np.c_[np.cos(angles), np.sin(angles)]
X = np.vstack([40 * unit, 70 * unit])
X[24] = [60, 0]
dist = np.linalg.norm(X[:, None] - X, axis=2)
W = ((dist <= 20 + 1e-9) & ~np.eye(len(X), dtype=bool)).astype(float)
labels = SpectralClustering(
    n_clusters=2, affinity="precomputed", random_state=42
).fit_predict(W)
print("Inner", np.bincount(labels[:24], minlength=2))
print("Outer", np.bincount(labels[24:], minlength=2))
\`\`\`

Each track should occupy a different group. The two label numbers can swap.

## Test Yourself

### Quiz

\`\`\`quiz
{
  "id": "spectral-clustering-quiz",
  "title": "Check your reasoning",
  "passingScore": 100,
  "questions": [
    {
      "id": "spectral-tracks-1",
      "type": "multiple-choice",
      "question": "Why does K-Means struggle to separate two concentric tracks using map coordinates?",
      "options": [
        "The tracks share a center",
        "K-Means requires three groups",
        "The coordinates are in meters"
      ],
      "correctAnswer": 0,
      "explanation": "Both loops have nearly the same mean position. Distance to a group center cannot reliably distinguish them."
    },
    {
      "id": "spectral-tracks-2",
      "type": "multiple-choice",
      "question": "Readings A and B lie at (40, 0) and (60, 0). Does a radius of 20 m connect them?",
      "options": [
        "No",
        "Yes"
      ],
      "correctAnswer": 1,
      "explanation": "The distance is exactly 20 meters. The rule includes the boundary."
    },
    {
      "id": "spectral-tracks-3",
      "type": "multiple-choice",
      "question": "Why can following every link fail to recover the tracks?",
      "options": [
        "Every reading is isolated",
        "The graph contains too few points",
        "A single link connects the loops"
      ],
      "correctAnswer": 2,
      "explanation": "Following that link lets you move between tracks. Both loops belong to one connected component."
    },
    {
      "id": "spectral-tracks-4",
      "type": "multiple-choice",
      "question": "A track has 24 internal links and one link to the other track. What is its volume?",
      "options": [
        "25",
        "49",
        "50"
      ],
      "correctAnswer": 1,
      "explanation": "The internal links contribute 48 ends. The crossing link contributes one more."
    },
    {
      "id": "spectral-tracks-5",
      "type": "multiple-choice",
      "question": "Why skip the first eigenvector for this connected graph?",
      "options": [
        "It assigns the same score everywhere",
        "It separates the tracks too well",
        "It only contains GPS errors"
      ],
      "correctAnswer": 0,
      "explanation": "A constant score gives K-Means no information about the split."
    },
    {
      "id": "spectral-tracks-6",
      "type": "multiple-choice",
      "question": "What changes when K-Means runs a second time in the demo?",
      "options": [
        "The number of groups",
        "The observations are replaced",
        "Each reading is represented by its spectral score"
      ],
      "correctAnswer": 2,
      "explanation": "The positions stay in the dataset. Their new coordinates describe how they connect to other readings."
    },
    {
      "id": "spectral-tracks-7",
      "type": "multiple-choice",
      "question": "What can happen when the radius grows from 20 to 30 meters?",
      "options": [
        "Existing links disappear",
        "Shortcuts can connect the tracks in many places",
        "Each reading loses its neighbors"
      ],
      "correctAnswer": 1,
      "explanation": "A larger radius admits additional pairs. In this example the number of cross-track links grows from 1 to 26."
    }
  ]
}
\`\`\`

## Summary

K-Means splits the map into regions around centers. Spectral clustering uses nearby connections to give each reading a new coordinate. On the running tracks, K-Means on that coordinate separates the loops.

## Glossary

- **Degree** is the number of links at a reading in this unweighted graph.
- **Volume** is the sum of degrees in a group.
- **Normalized cut** measures crossing links relative to the volume of each group.
- **Spectral embedding** represents observations using coordinates from graph eigenvectors.

## References

[Scikit-learn guide to spectral clustering](https://scikit-learn.org/stable/modules/clustering.html#spectral-clustering)

## Related Concepts

Review [eigenvectors](/topic/eigenvectors-svd-article) for the score calculation and [K-Means](/topic/k-means-article) for the final grouping.
`;export{e as default};
