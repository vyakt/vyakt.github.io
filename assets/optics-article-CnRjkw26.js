const e=`---
id: optics-article
title: "OPTICS"
description: "A radius that connects the bypass merges two downtown hotspots. Can one plot show both scales?"
searchDescription: "Follow OPTICS through 18 crash reports. Watch the reachability plot form and compare distance cuts for downtown streets and a more dispersed bypass."
heroImage: /images/lessons/optics.svg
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
---

# OPTICS

## Prerequisites

[DBSCAN](/topic/dbscan-article)

## Evolution

### 1996: Density-connected regions

DBSCAN linked observations through neighborhoods containing enough points. Sparse observations could remain outside every cluster.

### 1999: Ordering by reachability

OPTICS recorded an ordering and reachability values to expose density structure over a range of distances. Valleys in the ordering can reveal nested groups.

## Intuition

### Introduction

A traffic engineer has 18 crash reports from five years. Downtown, the city wants to distinguish two busy stretches. On the bypass, the reports are farther apart but follow the same bend.

![The 18 simulated crash sites. A–J lie downtown, K–Q follow the bypass and R lies to the north.](/images/lessons/city-crashes.svg)

[DBSCAN](/topic/dbscan-article) with a minimum count of three separates downtown at 200 m. The entire bypass is left out. At 400 m the bypass appears, but the downtown groups have already joined.

Could we keep a record of **how far we have to reach** as we move from one report to the next?

### Visit Order

Start at A. To count three reports, including A itself, we need to reach C, 200 m away. Even though B is just 100 m away, A needs the full 200 m to qualify as a starting point.

Press **Play**. Follow the ring on the map and watch the bars appear. Each unit represents 100 m.

\`\`\`learninglab
{"kind":"city-optics"}
\`\`\`

At B, a radius of 100 m covers A, B and C. B can now offer C a shorter connection. OPTICS keeps the best offer each waiting report has received and visits the report with the smallest one next.

### Reachability Plot

The height of each bar records that best offer at the time of the visit. Short bars in a row form a valley. Look for the rise at F, the start of the second downtown stretch.

The jump at K is larger. It takes 1 km to get there from J. The bars then drop along the bypass, though they stay higher than the downtown bars.

Choose **Result** and compare cuts at 200 m and 800 m. The plot keeps both scales visible even when a single horizontal cut cannot recover all three stretches.

## Mathematics

### Core Distance

The first three reports on the city map are A, B and C. Neighbors are 100 m apart along this stretch. Use 100 m as one unit and count three reports, including the report itself.

![The 18 simulated crash sites. A–J lie downtown, K–Q follow the bypass and R lies to the north.](/images/lessons/city-crashes.svg)

| Report | Three nearest distances | Core distance |
| --- | --- | --- |
| A | 0, 1, 2 | 2 |
| B | 0, 1, 1 | 1 |
| K | 0, 4, 8 | 8 |
| L | 0, 4, 4 | 4 |

The third distance is the smallest radius that makes a report core. Call it $c(p)$.

### Reachability

A proposal from $p$ to $q$ must cover both the source’s core distance and the gap between reports.

$$r(q\\mid p)=\\max\\{c(p),d(p,q)\\}$$

A offers B and C a value of 2. Break the tie in letter order and visit B. Its offer for C is $\\max(1,1)=1$. C now has the better offer. Select **Next** to see which value becomes its bar.

\`\`\`learninglab
{"kind":"city-optics-math"}
\`\`\`

### Direction

K and L are four units apart. From K to L the proposal is $\\max(8,4)=8$. From L to K it would be $\\max(4,4)=4$. The source changes the answer.

The first report has no predecessor. Its reachability is infinite, shown as ∞. A high bar can mark entry into a new group, even if the report itself sits in a dense neighborhood.

## In Practice

### Reading the Plot

The city has 18 reports. Each unit below represents 100 m. Read the bars in visit order. Each bar shows the best distance offered by an earlier core report.

![The downtown valleys A–E and F–J sit lower than the bypass valley K–Q. The last bar is R.](/images/lessons/city-order.svg)

### Distance Cuts

At 200 m, the two downtown groups remain separate. K through Q are unassigned. At 800 m the bypass forms a group and downtown is joined.

At 400 m, check K. It arrives with reachability 10 and core distance 8. It cannot start a group at 4. L can start one, but the extraction moves forward and leaves K behind. A direct DBSCAN run can include K as a border point.

### Limitations

A horizontal cut chooses one scale. Inspect the valleys to identify other scales worth checking. A steepness rule such as Xi can extract groups from changes in the plot. [HDBSCAN](/topic/hdbscan-article) offers another way to choose among nested groups.

## Implementation

### Input Data

Each row records one simulated crash, A through R, in units of 100 m. Fit OPTICS once. Read the reachability values in visit order and extract three different cuts.

### Scikit-learn

\`\`\`python
import numpy as np
from sklearn.cluster import OPTICS, cluster_optics_dbscan

X = np.array([
    [0,3], [1,3], [2,3], [3,3], [4,3],
    [7,3], [8,3], [9,3], [10,3], [11,3],
    [21,3], [21,7], [21,11], [25,11],
    [29,11], [29,7], [29,3], [1,18]
])
model = OPTICS(min_samples=3).fit(X)
for i in model.ordering_:
    print(chr(65 + i), model.reachability_[i])
for radius in (2, 4, 8):
    labels = cluster_optics_dbscan(
        reachability=model.reachability_,
        core_distances=model.core_distances_,
        ordering=model.ordering_, eps=radius
    )
    print(radius * 100, "m", labels)
\`\`\`

Compare the eleventh label, K, at 400 and 800 m. The label −1 means unassigned. Reordering tied observations can change which border reports are included.

## Test Yourself

### Quiz

\`\`\`quiz
{
  "id": "optics-crash-map",
  "title": "Check your reasoning",
  "passingScore": 80,
  "questions": [
    {
      "id": "optics-map-1",
      "type": "multiple-choice",
      "question": "Why is A’s reachability infinite when A is visited first?",
      "options": [
        "No earlier report has offered a connection",
        "A must be noise"
      ],
      "correctAnswer": 0,
      "explanation": "A starts the ordering and has no predecessor."
    },
    {
      "id": "optics-map-2",
      "type": "multiple-choice",
      "question": "A needs 200 m to be core. B is 100 m away. What does A offer B?",
      "options": [
        "100 m",
        "200 m",
        "300 m"
      ],
      "correctAnswer": 1,
      "explanation": "The offer must cover the source core distance and the direct gap."
    },
    {
      "id": "optics-map-3",
      "type": "multiple-choice",
      "question": "C has an offer of 2. B offers 1. Which value is kept?",
      "options": [
        "1",
        "2",
        "Their average"
      ],
      "correctAnswer": 0,
      "explanation": "Keep the smallest proposal until the report is visited."
    },
    {
      "id": "optics-map-4",
      "type": "multiple-choice",
      "question": "K and L are 4 units apart. Their core distances are 8 and 4. What does L offer K?",
      "options": [
        "8",
        "4",
        "12"
      ],
      "correctAnswer": 1,
      "explanation": "L is the source and has core distance 4."
    },
    {
      "id": "optics-map-5",
      "type": "multiple-choice",
      "question": "A bar jumps to 10 before a stretch of lower bars. What might it mark?",
      "options": [
        "Entry into another group",
        "A guaranteed recording error"
      ],
      "correctAnswer": 0,
      "explanation": "The next region can be dense even when entering it requires a long step."
    },
    {
      "id": "optics-map-6",
      "type": "multiple-choice",
      "question": "At a cut of 4, K arrives with reachability 10 and core distance 8. Can it start a cluster?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "Both values exceed the cut. The next report can still start a group."
    }
  ]
}
\`\`\`

## Summary

OPTICS records the best incoming distance for each report in visit order. The resulting valleys show where groups form at different scales.

## Glossary

- **Core distance** is the radius needed to reach the minimum count.
- **Reachability** is the best incoming proposal when a report is visited.
- **Ordering** is the sequence in which OPTICS visits reports.

## References

[Scikit-learn guide to OPTICS](https://scikit-learn.org/stable/modules/clustering.html#optics)

## Related Concepts

Start with [DBSCAN](/topic/dbscan-article) and compare the valleys with the hierarchy in [HDBSCAN](/topic/hdbscan-article).
`;export{e as default};
