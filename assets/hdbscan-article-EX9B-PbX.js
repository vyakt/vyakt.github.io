const e=`---
id: hdbscan-article
title: "HDBSCAN"
description: "Which crash hotspots survive as the neighborhood gets smaller? Follow the branches and compare their stability."
searchDescription: "Build an HDBSCAN hierarchy from 18 crash locations. Watch groups split, calculate stability and see why a larger minimum cluster size changes the downtown result."
heroImage: /images/lessons/hdbscan.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 1996
    title: Density-connected regions
    description: Ester and colleagues
  - year: 1999
    title: Ordering by reachability
    description: Ankerst and colleagues
  - year: 2013
    title: A hierarchy of densities
    description: Campello, Moulavi and Sander
---

# HDBSCAN

## Prerequisites

[OPTICS](/topic/optics-article)

## Evolution

### 1996: Density-connected regions

DBSCAN linked observations through neighborhoods containing enough points. Sparse observations could remain outside every cluster.

### 1999: Ordering by reachability

OPTICS recorded an ordering and reachability values to expose density structure over a range of distances. Valleys in the ordering can reveal nested groups.

### 2013: A hierarchy of densities

Their hierarchical density method built clusters across density levels. Stability offered a way to choose groups that persist over a meaningful part of the hierarchy.

## Intuition

### Introduction

A city has five years of crash reports. At a radius of 200 m the two downtown stretches stand out. At 400 m the bypass appears, but the two downtown stretches have merged.

![The 18 simulated crash sites. A–J lie downtown, K–Q follow the bypass and R lies to the north.](/images/lessons/city-crashes.svg)

The [OPTICS plot](/topic/optics-article) lets the engineer inspect several scales. The city now needs one map for a site visit. Could we keep the bypass at one scale and the two downtown groups at another?

### Density Hierarchy

Imagine starting with a loose distance limit and tightening it. The isolated report R falls away. The bypass separates from downtown. Later, downtown itself splits.

Press **Play**. Watch K and Q at the ends of the bypass. Watch the branch counts change as the distance limit falls. Each unit is 100 m.

\`\`\`learninglab
{"kind":"city-hdbscan"}
\`\`\`

The branches record which reports stayed together. Even after the bypass branch ends, we can still choose it for the final map.

### Stability

A group earns credit for every report that stays with it as the density requirement rises. This credit is called **stability**. The longer a report stays, the more it contributes.

Choose **Result**. Compare the downtown branch with its two children together. At a minimum cluster size of three, the children earn more credit. The final map keeps both downtown groups and the bypass.

Change the minimum size to four. The two downtown branches now end sooner. Which grouping wins?

## Mathematics

### Core Distance

The city’s 18 reports lie on the map below. Use 100 m as one unit. Count three reports, including the starting report.

![The 18 simulated crash sites. A–J lie downtown, K–Q follow the bypass and R lies to the north.](/images/lessons/city-crashes.svg)

K is four units from L and eight from M. Its three nearest distances are 0, 4 and 8, so its core distance is 8. From L, the distances to K and M are both 4. Its core distance is 4.

### Mutual Reachability

A link must cover the gap and the core distances at both ends.

$$d_{\\rm mr}(K,L)=\\max\\{8,4,4\\}=8.$$

Reversing the link gives the same cost. This is why K drops away before L as the limit falls. A short direct gap alone cannot keep a sparse endpoint attached.

### Tree Construction

Give every pair this adjusted distance. A minimum spanning tree connects all reports with the least total cost. Removing links from largest to smallest reveals the groups at each level.

When a split leaves only one branch large enough, that branch keeps its identity. Smaller fragments drop out. When two branches qualify, both start as children. This gives the **condensed tree**.

\`\`\`learninglab
{"kind":"city-hdbscan-math"}
\`\`\`

### Stability

Use the reciprocal of the distance limit as the density level, $\\lambda=1/d$. A smaller distance means a higher level. The levels describe spatial density across the same five years.

Downtown separates from the bypass at distance 10 and splits at distance 3. All ten downtown reports stay until the split. Their total contribution is

$$S_{\\rm town}=10(1/3-1/10)\\approx2.33.$$

Focus on A–E. This branch begins at $1/3$. As the limit falls below 2, A and E leave. With a minimum size of three, B, C and D stay together until the limit falls below 1.

$$S_{A\\text{–}E}=2(1/2-1/3)+3(1-1/3)\\approx2.33.$$

F–J has the same stability. Together the two branches score about 4.67. That exceeds 2.33, so the default selection keeps the children.

### Minimum Cluster Size

Raise the minimum size to four. When A and E leave, only three reports remain. The branch ends at $1/2$. Its stability falls to $5(1/2-1/3)\\approx0.83$. Both children together score about 1.67. The parent now wins.

## In Practice

### Choosing Groups

The map shows ten downtown reports, seven bypass reports and one isolated report. Keep the minimum sample count at three so the neighborhood distances stay fixed.

![The 18 simulated crash sites. A–J lie downtown, K–Q follow the bypass and R lies to the north.](/images/lessons/city-crashes.svg)

| Minimum cluster size | Selected groups | Unassigned |
| --- | --- | --- |
| 3 | A–E, F–J, K–Q | R |
| 4 | A–J, K–Q | R |

The minimum sample count controls the core distances. The minimum cluster size controls which branches can survive a split. Change one setting at a time.

### Membership Strength

The bypass separates at distance 10. K and Q leave at 8. The other five reports stay until 4. The branch earns

$$2(1/8-1/10)+5(1/4-1/10)=0.80.$$

K and Q still belong to the selected bypass group. Their membership strengths are 0.5, compared with 1 for the other five. A lower strength means an earlier exit from the branch.

### Limitations

These groups summarize where reports concentrate. They do not measure how often a driver crashes per journey. Check traffic volumes, reporting coverage and road conditions before drawing that conclusion.

## Implementation

### Input Data

The rows are the 18 crash sites A through R in units of 100 m. Compute each report’s third distance, counting itself, and check the link between K and L. Then vary only the minimum cluster size.

### Scikit-learn

\`\`\`python
import numpy as np
from sklearn.cluster import HDBSCAN

X = np.array([
    [0,3], [1,3], [2,3], [3,3], [4,3],
    [7,3], [8,3], [9,3], [10,3], [11,3],
    [21,3], [21,7], [21,11], [25,11],
    [29,11], [29,7], [29,3], [1,18]
])
dist = np.linalg.norm(X[:, None] - X, axis=2)
core = np.sort(dist, axis=1)[:, 2]
print("K to L", max(core[10], core[11], dist[10, 11]))

for size in (3, 4):
    model = HDBSCAN(min_samples=3, min_cluster_size=size,
                    cluster_selection_method="eom", copy=True).fit(X)
    print(size, model.labels_)
    print("Bypass", model.probabilities_[10:17].round(2))
\`\`\`

The first ten labels form two groups at size three and one group at size four. The bypass keeps its own label in both runs. R gets −1. Compare group membership since the label numbers can change.

## Test Yourself

### Quiz

\`\`\`quiz
{
  "id": "hdbscan-crash-map",
  "title": "Check your reasoning",
  "passingScore": 80,
  "questions": [
    {
      "id": "hdbscan-map-1",
      "type": "multiple-choice",
      "question": "K and L are 4 units apart. Their core distances are 8 and 4. What is their mutual reachability distance?",
      "options": [
        "4",
        "8",
        "16"
      ],
      "correctAnswer": 1,
      "explanation": "The largest of the gap and the two core distances is 8."
    },
    {
      "id": "hdbscan-map-2",
      "type": "multiple-choice",
      "question": "What happens to the density level when the distance limit falls from 10 to 2?",
      "options": [
        "It rises from 0.1 to 0.5",
        "It falls from 0.5 to 0.1"
      ],
      "correctAnswer": 0,
      "explanation": "The level is the reciprocal of distance."
    },
    {
      "id": "hdbscan-map-3",
      "type": "multiple-choice",
      "question": "A branch splits into groups of three and two. The minimum size is three. What happens?",
      "options": [
        "Both start new branches",
        "The larger group continues the branch",
        "The entire group disappears"
      ],
      "correctAnswer": 1,
      "explanation": "Only one fragment reaches the minimum, so the smaller one drops away."
    },
    {
      "id": "hdbscan-map-4",
      "type": "multiple-choice",
      "question": "Downtown has stability 2.33. Its children together have 4.67. Which are selected by excess of mass?",
      "options": [
        "The children",
        "The parent",
        "Both generations"
      ],
      "correctAnswer": 0,
      "explanation": "The children have the higher combined stability."
    },
    {
      "id": "hdbscan-map-5",
      "type": "multiple-choice",
      "question": "Why does raising the minimum size to four change the downtown result?",
      "options": [
        "It changes all the GPS locations",
        "It makes three-member branches end earlier",
        "It increases every core distance"
      ],
      "correctAnswer": 1,
      "explanation": "The core distances are fixed. A three-member remnant can no longer continue a branch."
    },
    {
      "id": "hdbscan-map-6",
      "type": "multiple-choice",
      "question": "What does a membership strength of 0.5 for K indicate?",
      "options": [
        "Half the reports are wrong",
        "There is a 50% crash risk",
        "K leaves the bypass branch relatively early"
      ],
      "correctAnswer": 2,
      "explanation": "The value describes attachment to the selected group."
    }
  ]
}
\`\`\`

## Summary

HDBSCAN builds a hierarchy from density-adjusted distances. It compares a branch’s stability with the combined stability of its selected descendants. This lets different groups come from different levels.

## Glossary

- **Mutual reachability** uses the largest of two core distances and the direct gap.
- **Condensation** removes fragments below the minimum cluster size.
- **Stability** adds the density intervals contributed by members.
- **Excess of mass** is the default selection rule used in this example.

## References

[Scikit-learn guide to HDBSCAN](https://scikit-learn.org/stable/modules/clustering.html#hdbscan)

## Related Concepts

Compare the single radius in [DBSCAN](/topic/dbscan-article), the ordered valleys in [OPTICS](/topic/optics-article) and the merge tree in [Hierarchical Clustering](/topic/hierarchical-clustering-article).
`;export{e as default};
