const n=`---
id: dbscan-article
title: "DBSCAN"
description: "Where do crashes repeat? Follow groups along a road and leave isolated reports unassigned."
searchDescription: "Compare K-Means and DBSCAN on 18 crash locations. Change the radius and minimum count to see how core points, border points and noise shape each hotspot."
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

### Introduction

A city has five years of crash reports. A traffic engineer wants to mark stretches of road where crashes keep happening. The city has a location for each report. Nobody knows how many stretches to mark.

Here is a small simulated case. Look at the bend on the right. Would you mark the whole bend? What would you do with R?

![The 18 simulated crash sites. A–J lie downtown, K–Q follow the bypass and R lies to the north.](/images/lessons/city-crashes.svg)

### K-Means

Try **K-Means · 3**. One center goes to R alone. The two busy stretches downtown share a center. Now try **K-Means · 4**. With these starting locations the extra center divides the bypass.

\`\`\`learninglab
{"kind":"city-dbscan"}
\`\`\`

The engineer wants a group to follow the road as it bends. A single report can wait for separate review. How could we start with just one report and see where the nearby reports lead?

### Neighbors

Choose **DBSCAN**. Set the radius to 100 m and select B. The circle contains A, B and C. Count the report at the center too.

For this example, let a report extend a group if it has at least three reports in its circle. B qualifies. It is a **core point**. C and D qualify too, so the group grows along the road.

A sees only itself and B. It joins through B as a **border point**. R has no core neighbor. DBSCAN leaves it unassigned and calls it **noise**.

### Cluster Growth

Raise the radius to 400 m. Follow the solid dots around the bypass from L to P. The open dots at K and Q join at the ends. None of these reports needed a common center.

Look back at downtown. What happened to the gap between E and F?

## Mathematics

### Neighborhoods

The city recorded 18 crashes. Measure straight-line distance in units of 100 m. The first five downtown reports lie at horizontal positions 0, 1, 2, 3 and 4 on the same road.

![The 18 simulated crash sites. A–J lie downtown, K–Q follow the bypass and R lies to the north.](/images/lessons/city-crashes.svg)

At radius 1, B reaches A, B and C. A reaches only A and B. A neighbor exactly on the boundary counts.

$$N_\\varepsilon(p)=\\{q:d(p,q)\\leq\\varepsilon\\}$$

A report is core when $|N_\\varepsilon(p)|\\geq m$. Here $m=3$. Select A and B in turn to check their counts.

\`\`\`learninglab
{"kind":"city-dbscan-math"}
\`\`\`

### Border Points

Connect core reports within radius of each other. Each connected group of cores forms a cluster. Attach any nearby border reports. A border report cannot carry the group farther.

Try a radius of 400 m. K sees K and L. L sees K, L and M. The group reaches M through L even though K and M are 800 m apart.

If a border point touches two core groups, the order of the input rows can affect its assignment.

### Choosing a Radius

E and F are 300 m apart. Both are core at that radius, so their downtown groups join. The shortest step along the bypass is 400 m. Any radius large enough to connect the bypass has already joined downtown.

## In Practice

### Radius and Coverage

The map contains two downtown stretches, a bypass and one isolated report. Keep the minimum count at three.

![The 18 simulated crash sites. A–J lie downtown, K–Q follow the bypass and R lies to the north.](/images/lessons/city-crashes.svg)

| Radius | Downtown | Bypass | Unassigned |
| --- | --- | --- | --- |
| 100 m | Separate | Missing | 8 |
| 200 m | Separate | Missing | 8 |
| 300 m | Joined | Missing | 8 |
| 400 m | Joined | Connected | 1 |

Report the unassigned count alongside the number of groups. At 200 m and 400 m the algorithm returns two groups, yet the map tells a different story.

### Limitations

A noise label says only that a report lacks nearby support under this rule. Review R separately. Crash counts alone cannot tell the city which roads have the highest risk per journey.

The next lesson, [OPTICS](/topic/optics-article), uses the same reports to show several distance scales at once.

## Implementation

### Input Data

Each row is a crash location in units of 100 m. The rows run from A to R. The first ten are downtown, the next seven follow the bypass and the last is isolated.

### Scikit-learn

\`\`\`python
import numpy as np
from sklearn.cluster import DBSCAN, KMeans

X = np.array([
    [0,3], [1,3], [2,3], [3,3], [4,3],
    [7,3], [8,3], [9,3], [10,3], [11,3],
    [21,3], [21,7], [21,11], [25,11],
    [29,11], [29,7], [29,3], [1,18]
])

for seeds in ([0, 10, 17], [0, 10, 15, 17]):
    model = KMeans(len(seeds), init=X[seeds], n_init=1)
    print("K-Means", model.fit_predict(X))

for radius in (1, 2, 3, 4):
    model = DBSCAN(eps=radius, min_samples=3).fit(X)
    labels = model.labels_
    print(radius * 100, "m", labels)
    print("Core", len(model.core_sample_indices_),
          "Unassigned", sum(labels == -1))
\`\`\`

The label −1 marks an unassigned report. Compare E and F at positions five and six. Their labels first match at 300 m.

## Test Yourself

### Quiz

\`\`\`quiz
{
  "id": "dbscan-crash-map",
  "title": "Check your reasoning",
  "passingScore": 80,
  "questions": [
    {
      "id": "dbscan-map-1",
      "type": "multiple-choice",
      "question": "A reaches A and B. B reaches A, B and C. With a minimum count of three, what is A?",
      "options": [
        "Core",
        "Border",
        "Noise"
      ],
      "correctAnswer": 1,
      "explanation": "A is inside the neighborhood of core report B but has only two reports within reach."
    },
    {
      "id": "dbscan-map-2",
      "type": "multiple-choice",
      "question": "At radius 100 m, does a report exactly 100 m away count?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 0,
      "explanation": "The radius includes the boundary."
    },
    {
      "id": "dbscan-map-3",
      "type": "multiple-choice",
      "question": "Can a border point alone connect two separate groups of core points?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "Only a core point can extend a group."
    },
    {
      "id": "dbscan-map-4",
      "type": "multiple-choice",
      "question": "E and F are core and 300 m apart. At what radius do their groups first connect if this is the shortest gap?",
      "options": [
        "200 m",
        "300 m",
        "400 m"
      ],
      "correctAnswer": 1,
      "explanation": "The link appears when the radius reaches 300 m."
    },
    {
      "id": "dbscan-map-5",
      "type": "multiple-choice",
      "question": "The nearest bypass reports are 400 m apart. Downtown joins at 300 m. Which radius connects the bypass while keeping downtown separate?",
      "options": [
        "200 m",
        "400 m",
        "No single radius"
      ],
      "correctAnswer": 2,
      "explanation": "Every radius reaching the next bypass report already covers the downtown gap."
    },
    {
      "id": "dbscan-map-6",
      "type": "multiple-choice",
      "question": "What does the noise label on R establish?",
      "options": [
        "The report is incorrect",
        "The road is safe",
        "R lacks a nearby core under this rule"
      ],
      "correctAnswer": 2,
      "explanation": "The label describes local density under the chosen settings."
    }
  ]
}
\`\`\`

## Summary

DBSCAN grows a group through neighboring core points. The group can bend with the road. A single radius can miss sparse stretches or join dense ones.

## Glossary

- **Radius** is the maximum distance to a neighbor.
- **Core point** meets the minimum count, including itself.
- **Border point** lies near a core point and falls short of the count.
- **Noise** consists of unassigned reports.

## References

[Scikit-learn guide to DBSCAN](https://scikit-learn.org/stable/modules/clustering.html#dbscan)

## Related Concepts

Compare [K-Means](/topic/k-means-article) with [OPTICS](/topic/optics-article) and [HDBSCAN](/topic/hdbscan-article) on the city map.
`;export{n as default};
