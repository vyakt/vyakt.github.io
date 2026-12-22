const e=`---
id: distance-measures-article
title: "Distance and Similarity Measures"
description: "Which is closer to the origin, a diagonal move or a straight one?"
searchDescription: "Choose a courier pickup point using straight-line distance or city blocks. Compare Euclidean and Manhattan distance as one address moves."
heroImage: /images/lessons/distance-measures.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - mathematical-foundations
timeline:
  - year: 1967
    title: Nearest-neighbor classification
    description: Thomas Cover and Peter Hart
  - year: 1999
    title: When is nearest meaningful?
    description: Kevin Beyer and colleagues
---

# Distance and Similarity Measures

## Prerequisites

[Vectors and Matrices: Data as Points, Models as Moves](/topic/vectors-matrices-article)

## Evolution

### 1967: Nearest-neighbor classification

Cover and Hart analyzed the error of assigning a query its nearest observation’s class. Their analysis highlighted the importance of the neighborhood around a query.

### 1999: When is nearest meaningful?

Beyer and colleagues studied conditions under which distances to nearby and distant points become similar. They showed why measuring the contrast between distances helps diagnose a neighbor search.

## Intuition

A courier can choose between two pickup points. A is three blocks east and four north. B is six blocks due north. Which one is closer depends on whether the courier walks along streets or flies a drone.

\`\`\`learninglab
{"kind":"experiment","scene":"distance-measures","control":"Blocks north","output":"Euclidean distance","labels":["Manhattan","Euclidean","Chebyshev"],"rows":[[0,3,3,3,3],[1,4,3.16227766,3,3.16227766],[2,5,3.60555128,3,3.60555128],[3,6,4.24264069,3,4.24264069],[4,7,5,4,5],[5,8,5.83095189,5,5.83095189],[6,9,6.70820393,6,6.70820393]]}
\`\`\`

### Which is closer to the origin, a diagonal move or a straight one?

Walk three blocks east and change how far north you go. Compare the walking distance along a street grid with the straight path across a park.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Blocks north","output":"Euclidean distance","rows":[[0,3],[1,3.16227766],[2,3.60555128],[3,4.24264069],[4,5],[5,5.83095189],[6,6.70820393]],"calculation":"Straight route = √(3² + {x}²) ≈ {y} blocks."}
\`\`\`

### When does the nearest point change?

Along streets A takes 3 + 4 = 7 blocks. B takes 6. Across open ground the two legs to A form a right triangle. The straight route has length √(9 + 16) = 5.

A move on a grid that allows simultaneous horizontal and vertical steps has another cost. Three diagonal steps and one vertical step reach A. The larger coordinate gap determines the number of moves.

If only the heading matters, divide the dot product by both lengths. That cosine similarity gives the same score to two nonzero arrows pointing the same way regardless of their lengths.

The exponent p sets the rule. Use 1 for the street distance and 2 for the straight line. As p grows, the largest absolute difference dominates. Its limit gives the Chebyshev distance.

$$d_p(a,b)=\\left(\\sum_j|a_j-b_j|^p\\right)^{1/p}$$

## In Practice

### Distances in practice

For text counts, compare direction with cosine similarity. Divide the dot product by both vector lengths. Two nonzero documents with proportional counts then score one.

### Where it can go wrong

Cosine similarity needs a convention for empty vectors. Distances in raw units can let a large numerical feature decide every neighbor.

## Implementation

### Reproduce the chart

The input is **blocks north**. Each line prints the input, the measurements (Manhattan, Euclidean, Chebyshev) and the result (euclidean distance).

\`\`\`python
from math import hypot

def experiment(x):
    bars = [3 + x, hypot(3, x), max(3, x)]
    result = bars[1]
    return bars, result

for x in [0, 1, 2, 3, 4, 5, 6]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The neighbor search reports the winning point for each rule. Multiply only the north coordinates by ten and compare the winners. That change gives travel north ten times the influence of travel east.

\`\`\`python
from sklearn.neighbors import NearestNeighbors
points = [[3, 4], [0, 6], [5, 5]]
for metric in ["manhattan", "euclidean", "chebyshev"]:
    model = NearestNeighbors(n_neighbors=1, metric=metric).fit(points)
    d, i = model.kneighbors([[0, 0]])
    print(metric, points[i[0, 0]], d[0, 0])
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "distance-measures-quiz",
  "title": "Distances · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "distance-measures-1",
      "type": "multiple-choice",
      "question": "Double every count in a nonempty document. How similar is it to its original by cosine?",
      "options": [
        "1",
        "0.5"
      ],
      "correctAnswer": 0,
      "explanation": "The numerator and denominator double together."
    },
    {
      "id": "distance-measures-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Blocks north” to 3. Which value do you get for “Euclidean distance” (rounded)?",
      "options": [
        "3",
        "4.2426"
      ],
      "correctAnswer": 1,
      "explanation": "At 3 the calculation gives 4.2426. The bars read manhattan = 6, euclidean = 4.2426, chebyshev = 3."
    },
    {
      "id": "distance-measures-case",
      "type": "multiple-choice",
      "question": "A is at (3,4) and B is at (0,6). Which is closer to the origin on a street grid?",
      "options": [
        "A",
        "B"
      ],
      "correctAnswer": 1,
      "explanation": "Street distance adds absolute coordinate changes. A takes 3 + 4 = 7 blocks and B takes 0 + 6 = 6, so B is closer."
    }
  ]
}
\`\`\`

## Summary

Two locations three blocks east and four north of one another are five units apart in a straight line. Following the street grid takes seven blocks. The choice of distance changes which locations count as neighbors.

## Glossary

- **Manhattan distance** — The sum of coordinate-wise absolute gaps.

## References

[scikit-learn.org · Distance and Similarity Measures](https://scikit-learn.org/stable/modules/metrics.html)

## Related Concepts

A different distance rule can change the vote in [KNN](/topic/knn-article). Even with a fixed rule, [feature scaling](/topic/feature-scaling-article) can change which example is closest.
`;export{e as default};
