const e=`---
id: hierarchical-clustering-article
title: "Hierarchical Clustering"
description: Which towns would you join first? Change the distance rule and follow the branches of the merge tree.
searchDescription: "Build a hierarchy of nearby towns and trace each merge on a dendrogram. Change the linkage rule to see which groups join first."
heroImage: /images/lessons/hierarchical-clustering.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 1958
    title: Grouping by similarity
    description: Sokal and Michener
  - year: 1963
    title: Minimum variance
    description: Joe Ward
---

# Hierarchical Clustering

## Prerequisites

[Vectors Matrices](/topic/vectors-matrices-article) · [K Means](/topic/k-means-article)

## Evolution

### 1958: Grouping by similarity

Average linkage measures separation using all pairs across two groups. This gave researchers a way to organize observations into nested groups.

### 1963: Minimum variance

Ward proposed choosing the merge that adds the least within-group squared error. This connects the tree of merges to the objective used by k-means.

## Intuition

\`\`\`learninglab
{"kind":"hierarchy"}
\`\`\`

### Read the tree from the bottom

Start with the dots. Each one begins in its own group. The closest pair joins first. A horizontal branch records the distance at which two groups joined.

Set Groups to 6. Reduce it to 5. Find the two groups that now share a color. Keep going until two groups remain.

### What counts as close?

Select Single. One short connection can join two large groups. Try Complete on the same points. Look at the chain connecting the lower islands. Does it still bring them together?

The merge tree is a **dendrogram**. The chart colors the groups after a chosen number of merges. When distances tie, the demo uses the first pair in data order.

## Mathematics

\`\`\`learninglab
{"kind":"linkage"}
\`\`\`

### Work through one merge

Take $A=\\{1,2\\}$ and $B=\\{6,8\\}$. The four distances across groups are 5, 7, 4 and 6.

- **Single linkage** uses the smallest distance, 4.
- **Complete linkage** uses the largest, 7.
- **Average linkage** uses $(5+7+4+6)/4=5.5$.

Move the rightmost point from 8 to 12. The closest pair stays at 2 and 6. The largest distance rises to 11. Those two methods can now choose different merges.

### What Ward measures

For groups of sizes $n_A$ and $n_B$ with means $c_A$ and $c_B$, the increase in squared error is

$$\\Delta=\\frac{n_A n_B}{n_A+n_B}\\|c_A-c_B\\|^2.$$

Here both groups have size 2. Their means are 1.5 and 7. The increase is $5.5^2=30.25$. Ward chooses the smallest increase. Software may rescale it when drawing branch heights.

### Can one point join two distant groups?

Put observations at 0, 1, 4, 7 and 8. The pairs at each end merge first. The middle observation is three units from its nearest neighbor in either pair.

With single linkage, after joining one pair the new group is still three units from the other pair. All five observations can join at height three. With complete linkage the last merge must span the full eight units.

The same observations and the same distance metric can therefore produce different groups at a cut of five. The rule for measuring distances between groups decides whether a bridge can join them.

## In Practice

### Decide where to cut

Imagine organizing a product catalog. A high cut gives broad departments. Lower cuts divide them into smaller families. Check whether neighboring products really belong together.

A large jump between successive merge distances suggests a place to cut. Examine nearby cuts as well. Early merges are permanent, so a single bridge point can change most of the tree.

### Cost and distance

A full pairwise distance table grows quadratically with the row count. Try a sample first. Ward uses Euclidean geometry. For another distance, consider average or complete linkage.

### Check whether the hierarchy survives a missing row

Remove the middle observation and draw the tree again. Compare the last merge height with the original one. A hierarchy that depends heavily on one observation deserves an explanation before it becomes a permanent taxonomy.

## Implementation

### Compare three trees

\`\`\`python
import numpy as np
X = np.array([[1,1],[1,2],[2,1],[2,2],[3,1],[4,2],[5,1],[6,2],
              [7,1],[7,2],[8,1],[8,2],[4,5],[5,5],[4,6],[5,6],[9,6]])
from scipy.cluster.hierarchy import linkage, cut_tree

for method in ("single", "complete", "average"):
    tree = linkage(X, method=method)
    print(method, "last merge distances", tree[-3:, 2])
    print("Three groups", cut_tree(tree, n_clusters=3).ravel())
\`\`\`

Each row of the linkage matrix records two children, the merge height and the number of observations in the new group. Tied distances can produce a different valid merge order.

## Test Yourself

\`\`\`quiz
{
  "id": "hierarchical-clustering-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "hierarchical-clustering-0",
      "type": "multiple-choice",
      "question": "What is single linkage for groups [1, 2] and [6, 8]?",
      "options": [
        "7",
        "5.5",
        "4"
      ],
      "correctAnswer": 2,
      "explanation": "Single linkage takes the smallest distance across groups. The closest endpoints are 2 and 6, giving 6 − 2 = 4."
    },
    {
      "id": "hierarchical-clustering-1",
      "type": "multiple-choice",
      "question": "How many merges turn 17 singletons into 3 groups?",
      "options": [
        "14",
        "3",
        "15"
      ],
      "correctAnswer": 0,
      "explanation": "Each binary merge reduces the group count by one."
    },
    {
      "id": "hierarchical-clustering-2",
      "type": "multiple-choice",
      "question": "What can cause a chain under single linkage?",
      "options": [
        "A large gap with no observations",
        "A bridge of nearby points",
        "Changing the group names"
      ],
      "correctAnswer": 1,
      "explanation": "Only one close pair is needed at each merge."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

The distance rule determines which groups merge. A cut through the resulting tree gives a partition. Read the branch heights to see how far apart the merged groups were.

## Glossary

- **Linkage**. The rule for measuring distance between groups.
- **Dendrogram**. A tree that records the order and heights of merges.
- **Agglomeration**. Growing larger groups by merging smaller ones.

## References

[Scikit-learn guide to Hierarchical Clustering](https://scikit-learn.org/stable/modules/clustering.html)

## Related Concepts

Compare the resulting groups with [K-means](/topic/k-means-article) in the [algorithm playground](/compare). Check the assignments with a [silhouette score](/topic/cluster-metrics-article).
`;export{e as default};
