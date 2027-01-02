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

### Scores on a graph

Before you choose **Show embedding**, take a short path across the bridge. Keep one inner neighbor, the two ends of the bridge and one outer neighbor. Ignore the other readings for a moment. Label these four dots A, B, C and D from left to right **on this path only**. The bridge is now the middle link BC.

Try giving the dots scores. A link between scores 2 and 3 has a gap of 1. A link between 3 and 8 has a gap of 5. Square the gaps so that large jumps cost more. Where would you put a single jump to separate the two sides?

\`\`\`learninglab
{"kind":"graph-walk"}
\`\`\`

Choose **Scores**. Compare **Alternating** with **One cut**. Both give two dots a positive score and two a negative score. Alternating signs make all three links pay 4 each. A single change of sign costs just 4 in total.

### Where the scores come from

Try **Constant**. Every dot scores 1. The cost drops to zero, but K-Means now sees four identical points. We need the scores to vary while keeping linked dots close.

How does the computer pick those scores? At each dot, subtract the average score of its neighbors from its own score. This operation is called the **random-walk Laplacian**. It uses the links we drew.

Choose **Eigenvector**. Read the scores from left to right. Now do the subtraction for each dot.

| Dot | Score | Average of neighbors | Score minus average |
| --- | ---: | ---: | ---: |
| A | 1 | 0.5 | 0.5 |
| B | 0.5 | (1 − 0.5) / 2 = 0.25 | 0.25 |
| C | −0.5 | (0.5 − 1) / 2 = −0.25 | −0.25 |
| D | −1 | −0.5 | −0.5 |

Compare the first and last number in each row. Every score came back at **half its original value**. When a matrix multiplies a whole list of numbers by the same factor, that nonzero list is an **eigenvector** of the matrix. Here the factor, called the **eigenvalue**, is 0.5.

The computer finds these patterns from the links and orders them by eigenvalue. The first pattern is constant. Its eigenvalue is zero. For our connected graph and two groups, we take **the second eigenvector of the random-walk Laplacian**. It gives the smoothest varying pattern after accounting for scale and the number of neighbors.

### Spectral Embedding

Read the original scores down the table. A and B land on the positive side of a number line. C and D land on the negative side. The biggest gap lies between B and C, just where the path crosses the bridge.

Return to the map above. The computer repeats the calculation with all 48 readings. The second eigenvector now contains 48 numbers, one per reading. Each number becomes a new coordinate. This is the **spectral embedding**.

Choose **Show embedding**. Follow the ring around reading A on the inner track. Its map position $(40,0)$ becomes a single number, about $+0.12$. Choose **Cluster scores**. A lies closer to the positive center than to the negative one. Choose **Return to map** to see which other readings joined A.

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

### Adjacency matrix

How can we find a useful split without testing every partition? Start with a smaller graph that fits on paper. Keep the bridge and one neighbor on either side. Ignore links to the other readings. Use local letters **A — B — C — D** for this path. Here B and C are the two ends of the bridge.

Write a 1 when two dots share a link. Write a 0 otherwise. Read row B. It touches A and C. There is no link to itself or to D. The row is $[1,0,1,0]$. This table of connections is the **adjacency matrix** $W$. It records a simple yes or no measure of similarity.

$$W=\\begin{bmatrix}0&1&0&0\\\\1&0&1&0\\\\0&1&0&1\\\\0&0&1&0\\end{bmatrix}$$

Select a node below. Predict how many ones its row contains before choosing **Count links**.

\`\`\`learninglab
{"kind":"graph-walk"}
\`\`\`

### Degree matrix

Add the entries in each row. A has one neighbor. B has two. These counts are the **degrees**. Put them on the diagonal so multiplying by this matrix scales each score by its own count.

$$D=\\begin{bmatrix}1&0&0&0\\\\0&2&0&0\\\\0&0&2&0\\\\0&0&0&1\\end{bmatrix}$$

### Graph Laplacian

Give the dots trial scores $f=(2,3,8,9)^T$. How different is B from its neighbors? Compare B with A and then with C.

$$(3-2)+(3-8)=2\\times3-2-8=-4.$$

B contributes its own score twice because it has two neighbors. Row B of $Df$ gives $2\\times3$. Row B of $Wf$ gives the sum of the neighbor scores, $2+8$. Subtracting gives exactly the comparison we wanted.

Choose **Subtract W from D**. The matrix that makes this comparison at every dot is the **graph Laplacian**.

$$L=D-W=\\begin{bmatrix}1&-1&0&0\\\\-1&2&-1&0\\\\0&-1&2&-1\\\\0&0&-1&1\\end{bmatrix}$$

Choose **Try scores**. Change B to 5. Its two differences are now 3 and −3. They cancel. A zero in $Lf$ means this dot matches the average of its neighbors. Its neighbors can still disagree.

### Cost of a split

To prevent cancellation, square each difference before adding. Restore **Example**. Count each link once.

$$(2-3)^2+(3-8)^2+(8-9)^2=1+25+1=27.$$

The middle link accounts for 25 of the 27. The same total comes from multiplying each score by its entry in $Lf$ and adding. Each link contributes once from either end, giving $f_i(f_i-f_j)+f_j(f_j-f_i)=(f_i-f_j)^2$. In matrix form,

$$f^T L f=\\sum_{\\{i,j\\}\\in E}(f_i-f_j)^2.$$

Try **Alternating** and **One cut**. Their costs are 12 and 4. Both use scores of the same size. Halving every score would quarter the cost without improving the split. To compare different scales, divide by the degree-weighted sum of squared scores, $f^T D f$.

### Eigenvectors

Choose **Constant**. Every difference vanishes. The cost is zero, yet there is only one score. Exclude this solution by requiring the degree-weighted sum of scores to be zero. This keeps positive and negative scores in balance.

For a two-way split we could insist on a single score per group. If the group volumes are $u$ and $v$, give one side $1/u$ and the other $-1/v$. Their weighted sum is zero. Only crossing links contribute. With $c$ crossings the scaled cost is

$$\\frac{f^T L f}{f^T D f}=\\frac{c(1/u+1/v)^2}{1/u+1/v}=\\frac{c}{u}+\\frac{c}{v}.$$

That is the normalized cut from the map. Allowing each dot to take a real score gives us a continuous problem. Minimize $f^TLf$ with $f^TDf=1$ and degree-weighted mean zero. The first condition fixes the scale. The second removes the constant direction.

### Which Laplacian?

The matrix $L=D-W$ sums the differences from neighbors. On our path, B contributes two differences and A contributes one. Divide each row by its degree to get the **average** difference at each dot. All the dots here have at least one neighbor, so this division is defined.

$$L_{\\mathrm{rw}}=D^{-1}L=I-D^{-1}W=\\begin{bmatrix}1&-1&0&0\\\\-1/2&1&-1/2&0\\\\0&-1/2&1&-1/2\\\\0&0&-1&1\\end{bmatrix}$$

This is the **random-walk Laplacian**. The name comes from choosing a neighbor uniformly at random. Row B of $D^{-1}W$ gives equal probability to A and C.

**We take the second eigenvector of this matrix.** The Python code solves the same problem in a different form. Multiply the eigenvector equation by $D$ on the left.

$$L_{\\mathrm{rw}} f=\\lambda f \\quad\\Longleftrightarrow\\quad Lf=\\lambda Df.$$

The right side is the **generalized eigenvalue problem** for $L$ and $D$. In Python, \`eigh(L, D)\` solves it. Calling \`eigh(L)\` alone would solve $Lf=\\lambda f$, which gives each dot equal weight in the denominator.

### Choosing the second eigenvector

Why does this equation solve our minimization problem? Write $g=D^{1/2}f$. The denominator becomes $g^Tg$. The numerator becomes $g^T(D^{-1/2}LD^{-1/2})g$. The matrix in parentheses is symmetric, so it has perpendicular unit eigenvectors. In those coordinates the scaled cost is a weighted average of eigenvalues, with weights proportional to the squared coordinates. Removing the constant score direction removes the first term. The smallest remaining cost is the second eigenvalue.

For the path, \`eigh(L, D)\` returns these four solutions. We rescale each column so its first entry is 1. The column headings give the eigenvalues in increasing order.

| Dot | 0 | **0.5** | 1.5 | 2 |
| --- | ---: | ---: | ---: | ---: |
| A | 1 | **1** | 1 | 1 |
| B | 1 | **0.5** | −0.5 | −1 |
| C | 1 | **−0.5** | −0.5 | 1 |
| D | 1 | **−1** | −1 | −1 |

The first column puts every dot at 1. For two groups on this connected graph we take the **second column**, \`vectors[:, 1]\` in Python. The eigenvalue 0.5 tells us the cost. The four entries of the eigenvector tell us where to place the dots.

Choose **Eigenvector** in the score experiment above. Check row B by hand. Its score is 0.5 and its neighbors have scores 1 and −0.5.

$$(Lf)_B=2(0.5)-1-(-0.5)=0.5,\\qquad (Df)_B=2(0.5)=1.$$

Dividing by the degree gives $(L_{\\mathrm{rw}}f)_B=0.25=0.5 f_B$. The same factor works for the entire column.

$$Lf=\\begin{bmatrix}0.5\\\\0.5\\\\-0.5\\\\-0.5\\end{bmatrix}=0.5\\begin{bmatrix}1\\\\1\\\\-1\\\\-1\\end{bmatrix}=0.5Df.$$

### Spectral Embedding

Return to the 48 readings and restore the map labels. A and B now mark the bridge. Each has three neighbors. The second eigenvalue is about 0.0073. Its eigenvector has 48 entries. Scale the largest absolute entry to 1 and choose the sign that puts A on the positive side.

Follow A. Its score is 0.120135. Its two neighbors along the loop each score 0.238956. Across the bridge B scores −0.120135. Check A's row using the rounded scores.

$$3(0.120135)-0.238956-0.238956-(-0.120135)\\approx 0.00263.$$

This agrees with $\\lambda (Df)_A\\approx 0.0073\\times3\\times0.120135$. The coordinate we pass to K-Means is **A's eigenvector entry**, 0.120135.

\`\`\`learninglab
{"kind":"track-map"}
\`\`\`

Choose **Show embedding** after connecting the points, then **Cluster scores**. The fitted centers are about −0.684 and +0.684. A is about 0.804 from the negative center and 0.564 from the positive one. It joins the positive group. **Return to map** shows that group following the inner track. Reversing every sign preserves the split.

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

### Path calculation

Label the four dots A through D along a path. Enter the three links in both directions. Verify the trial scores and solve the same generalized eigenvalue problem used for the full map.

\`\`\`python
import numpy as np
from scipy.linalg import eigh

W = np.zeros((4, 4))
for i in range(3):
    W[i, i + 1] = W[i + 1, i] = 1
D = np.diag(W.sum(axis=1))
L = D - W
f = np.array([2, 3, 8, 9])
print(W, D, L, sep="\\n")
print(L @ f, f @ L @ f)
values, vectors = eigh(L, D)
print(values.round(3))
print((vectors[:, 1] / vectors[0, 1]).round(3))
\`\`\`

Check that the second entry of the product is −4 and the total is 27. Dividing the second eigenvector by its first entry sets the first score to 1.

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
      "id": "path-constant",
      "type": "multiple-choice",
      "question": "Why skip the constant eigenvector on a connected graph?",
      "options": [
        "Its cost is too high",
        "Every reading would have the same coordinate",
        "It has a negative eigenvalue"
      ],
      "correctAnswer": 1,
      "explanation": "The zero-cost solution puts all observations in one place. The next eigenvector separates their scores."
    },
    {
      "id": "path-row",
      "type": "multiple-choice",
      "question": "On the path A \\u2014 B \\u2014 C \\u2014 D, the scores are 2, 3, 8 and 9. What is the B entry of Lf?",
      "options": [
        "\\u22124",
        "6",
        "10"
      ],
      "correctAnswer": 0,
      "explanation": "B has two neighbors. Subtract their scores from twice its own score to get 6 \\u2212 2 \\u2212 8 = \\u22124."
    },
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

- **Graph Laplacian** subtracts the adjacency matrix from the degree matrix. Applied to scores, it sums the differences from neighbors at each node.
- **Degree** is the number of links at a reading in this unweighted graph.
- **Volume** is the sum of degrees in a group.
- **Normalized cut** measures crossing links relative to the volume of each group.
- **Spectral embedding** represents observations using coordinates from graph eigenvectors.

## References

[Scikit-learn guide to spectral clustering](https://scikit-learn.org/stable/modules/clustering.html#spectral-clustering)

## Related Concepts

Review [eigenvectors](/topic/eigenvectors-svd-article) for the score calculation and [K-Means](/topic/k-means-article) for the final grouping.
`;export{e as default};
