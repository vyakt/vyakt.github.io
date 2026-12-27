const n=`---
id: mean-shift-article
title: "Mean Shift"
description: "Which way should a point move to find a dense patch?"
searchDescription: "Move a window along a street and recalculate the meeting point from nearby locations. Follow mean shift as it moves toward a dense region."
heroImage: /images/lessons/mean-shift.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 1975
    title: Estimating a density gradient
    description: Keinosuke Fukunaga and Larry Hostetler
  - year: 2002
    title: Finding regions in images
    description: Dorin Comaniciu and Peter Meer
---

# Mean Shift

## Prerequisites

[K-Means Clustering](/topic/k-means-article)

## Evolution

### 1975: Estimating a density gradient

A local average displacement can indicate where sample density increases. Repeating those displacements offers a way to find peaks without first choosing a number of clusters.

### 2002: Finding regions in images

A widely used mean shift treatment showed how local modes in feature space could organize image pixels into coherent regions. The window size controls what counts as a local pattern.

## Intuition

### Introduction

A library van needs places to stop along a street. Families live at blocks 1, 2, 3, 7 and 8. The driver starts at block 4 and asks families within two blocks to suggest a meeting place.

![Homes at blocks 1, 2, 3, 7 and 8. The window around block 4 covers blocks 2 through 6.](/images/lessons/mean-shift-example.svg)

### Moving the stop

Only the families at 2 and 3 can walk to the van. Their halfway point is 2.5. Move there and the family at 1 comes within reach. The average of all three addresses is now 2.

### Mean shift

Each move centers the window on the average of the homes inside it. The distance the driver looks in either direction is the **bandwidth**.

\`\`\`learninglab
{"kind":"experiment","scene":"mean-shift","control":"Window center","output":"Next center","labels":["At 1","At 2","At 3","At 7","At 8"],"rows":[[0,1,1,0,0,0,1.5],[1,1,1,1,0,0,2],[1.5,1,1,1,0,0,2.0],[2,1,1,1,0,0,2],[2.5,1,1,1,0,0,2.0],[3,1,1,1,0,0,2],[4,0,1,1,0,0,2.5],[5,0,0,1,1,0,5],[6,0,0,0,1,1,7.5],[7,0,0,0,1,1,7.5],[7.5,0,0,0,1,1,7.5],[8,0,0,0,1,1,7.5],[9,0,0,0,1,1,7.5]]}
\`\`\`

Set Window center to 4. Move it to each new value the chart gives you. Repeat from 7. The van settles between blocks 7 and 8 on the second run.

## Mathematics

### Window Average

A library van at block 4 can reach homes within two blocks. The green interval shows the part of the street used for the first move.

![Homes at blocks 1, 2, 3, 7 and 8. The window around block 4 covers blocks 2 through 6.](/images/lessons/mean-shift-example.svg)

Only 2 and 3 lie inside. The next stop is $(2+3)/2=2.5$. The shift is $2.5-4=-1.5$ blocks. The minus sign means the van moves left.

Give each address $x_i$ a weight $w_i$ of one inside the window and zero outside. Adding the weights counts the homes that contribute.

$$x_{\\rm next}=\\frac{\\sum_i w_i x_i}{\\sum_i w_i}$$

\`\`\`learninglab
{"kind":"experiment","control":"Window center","output":"Next center","rows":[[0,1.5],[1,2],[1.5,2.0],[2,2],[2.5,2.0],[3,2],[4,2.5],[5,5],[6,7.5],[7,7.5],[7.5,7.5],[8,7.5],[9,7.5]],"calculation":"Average the addresses lit inside [{x} − 2, {x} + 2]. Next center ≈ {y}."}
\`\`\`

### Convergence

At 2.5 the window includes 1, 2 and 3. The next average is 2. The same homes remain in reach at 2, so the shift is zero.

An empty window makes the denominator zero. Starting at a home avoids this problem. A smooth kernel can give nearby homes more influence.

## In Practice

### Starting Points

Try a stop at block 5 with homes at 1, 2, 3, 7 and 8. A radius of two includes only 3 and 7. Their average is 5. The van stays on an empty block even though both ends of the street are busy.

Start at each home and merge nearby final stops. This gives candidate centers near 2 and 7.5.

### Choosing a Bandwidth

A radius of 0.4 leaves each family alone. A radius of 7 covers the entire street from any home. Check whether families can actually walk to the proposed stops.

## Implementation

### Python

Trace the stops from block 4. Include homes exactly two blocks away.

\`\`\`python
homes = [1, 2, 3, 7, 8]
stop = 4
for _ in range(10):
    nearby = [x for x in homes if abs(x - stop) <= 2]
    if not nearby:
        break
    new = sum(nearby) / len(nearby)
    print(stop, nearby, new)
    if new == stop:
        break
    stop = new
\`\`\`

### Scikit-learn

Start at the homes and compare the resulting stops for three walking distances.

\`\`\`python
from sklearn.cluster import MeanShift

X = [[1], [2], [3], [7], [8]]
for radius in (0.4, 2, 7):
    model = MeanShift(bandwidth=radius).fit(X)
    print(radius, sorted(model.cluster_centers_.ravel()))
\`\`\`

## Test Yourself

### Quiz

\`\`\`quiz
{
  "id": "mean-shift-quiz",
  "title": "Mean Shift · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "mean-shift-1",
      "type": "multiple-choice",
      "question": "Homes are at 1, 2, 3, 7 and 8. Where does a radius-two window move from 8?",
      "options": [
        "7.5",
        "8"
      ],
      "correctAnswer": 0,
      "explanation": "The window contains 7 and 8. Their mean is (7 + 8) ÷ 2 = 7.5, so the center moves half a unit to the left."
    },
    {
      "id": "mean-shift-2",
      "type": "multiple-choice",
      "question": "Homes are at 1, 2, 3, 7 and 8. Where does a radius-two window move from 4?",
      "options": [
        "2",
        "2.5",
        "4"
      ],
      "correctAnswer": 1,
      "explanation": "Only 2 and 3 lie inside the window. Their average is 2.5."
    },
    {
      "id": "mean-shift-case",
      "type": "multiple-choice",
      "question": "Homes are at 1, 2, 3, 7 and 8. Which enter a radius-two window at 5?",
      "options": [
        "3 and 7",
        "2 and 8"
      ],
      "correctAnswer": 0,
      "explanation": "Both endpoints are included. This symmetric start stays at five."
    },
    {
      "id": "mean-shift-article-worked-0",
      "type": "multiple-choice",
      "question": "Why can a window stop where nobody lives?",
      "options": [
        "It must be empty",
        "Its starting position is always fixed",
        "The selected addresses can average to the current position"
      ],
      "correctAnswer": 2,
      "explanation": "A symmetric pair can balance around an empty block."
    },
    {
      "id": "mean-shift-article-worked-1",
      "type": "multiple-choice",
      "question": "Homes are at 1, 2, 3, 7 and 8. What happens with a radius of 0.4 starting at each home?",
      "options": [
        "Each home stays separate",
        "All homes merge"
      ],
      "correctAnswer": 0,
      "explanation": "Even the nearest distinct addresses are one block apart."
    }
  ]
}
\`\`\`

## Summary

Mean shift repeatedly moves a window toward the local average. Starting windows that settle on the same peak form a cluster.

## Glossary

- **Bandwidth** — The distance scale that defines a local neighborhood.

## References

[scikit-learn.org · Mean Shift](https://scikit-learn.org/stable/modules/clustering.html)

## Related Concepts

Compare a moving window with the fixed number of centers in [K-means](/topic/k-means-article). Explore how a neighborhood radius affects a density estimate in [DBSCAN](/topic/dbscan-article).
`;export{n as default};
