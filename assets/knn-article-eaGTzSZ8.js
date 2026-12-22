const e=`---
id: knn-article
title: "K-Nearest Neighbors"
description: Classify a new point by asking the closest examples. Use those same neighbors to predict a number.
searchDescription: "Classify a point by its closest neighbors, then use the same idea to predict a number. Explore how the choice of K affects votes and averages."
heroImage: /images/lessons/knn.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - neighbors
timeline:
  - year: 1951
    title: Local classification
    description: Fix and Hodges
  - year: 1967
    title: Nearest neighbor error
    description: Cover and Hart
---

# K-Nearest Neighbors

## Prerequisites

[Vectors Matrices](/topic/vectors-matrices-article) · [Learning From Examples](/topic/learning-from-examples-article)

## Evolution

### 1951: Local classification

A local rule can classify an observation from nearby labeled examples without fitting a distribution to each class.

### 1967: Nearest neighbor error

Cover and Hart studied the limiting error of one-nearest-neighbor classification as the sample grows. Nearby examples can still disagree when the classes overlap.

## Intuition

\`\`\`learninglab
{"kind":"vote"}
\`\`\`

### A new point at 4.5

The closest observation is the orange point at 4. Set Neighbors to 1. The model chooses B.

Now use three neighbors. The other two votes come from 6 and 2. Both belong to A. At 4.5, the points at 2 and 7 tie for third place. The chart chooses the smaller coordinate. The majority changes.

For regression each location has a recorded value $2x+1$. At 4, 6 and 2 those values are 9, 13 and 5. The prediction is their average, 9. Change the query slowly and watch for jumps.

## Mathematics

\`\`\`learninglab
{"kind":"nearest"}
\`\`\`

### Find the nearest points

Between 4 and 6 the closest point changes at 5. At the midpoint there’s a tie. This chart takes the smaller coordinate first. Library results can depend on row order in a tie.

For several features we can measure Euclidean distance.

$$d(x,z)=\\sqrt{\\sum_j(x_j-z_j)^2}$$

Sort the distances and take the first $k$ observations. For a class, count how many labels match. For a number, use the mean.

$$\\hat y=\\frac1k\\sum_{i\\in N_k(x)} y_i$$

Distance weighting gives closer observations more say. If a distance is zero, use the exact matches directly to avoid division by zero.

### One slight movement changes the third voter

At 4.49 the three nearest inputs are 4, 6 and 2. Their labels are B, A and A. At 4.51 the third voter becomes 7, which carries label B. The majority changes.

The regression prediction also moves. Using the target rule 2x + 1, the first neighborhood averages 9, 13 and 5 to get 9. The second averages 9, 13 and 15 to get 12⅓.

Distance weighting can soften the effect of a distant third voter. With inverse distances, an exact match needs a separate rule to avoid division by zero. Check whether duplicate rows disagree before trusting an exact match.

## In Practice

### What counts as close?

Change kilometers to meters in one column. That column can now dominate the entire distance. Fit a scaler using training rows alone.

### How many neighbors?

Small k follows isolated labels. Large k can erase a small group. Choose k by [cross-validation](/topic/cross-validation-article). On imbalanced data, check each class separately.

The model stores the examples. Measure prediction time at the expected data volume. With many unrelated columns, distances can become similar. Try feature selection.

### Estimate the cost at prediction time

A direct search compares every query with every stored row. Time a batch of realistic queries as well as measuring accuracy. A useful index depends on the metric and how many dimensions the data actually occupy.

If nearly every pair of points seems equally far apart, investigate the [curse of dimensionality](/topic/curse-of-dimensionality-article) before tuning K again.

## Implementation

### Check the voters

\`\`\`python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
X = np.array([1, 2, 4, 6, 7, 9, 10])[:, None]
y = ["A","A","B","A","B","B","B"]
for k in (1, 3, 5):
    clf = KNeighborsClassifier(k).fit(X, y)
    reg = KNeighborsRegressor(k).fit(X, 2*X.ravel()+1)
    print(k, clf.predict([[4.5]]), reg.predict([[4.5]]))
    print("Nearest inputs", X[clf.kneighbors([[4.5]], return_distance=False)[0]].ravel())
\`\`\`

At 4.5 the points at 2 and 7 tie for third place. Set the query to 4.49 to break the tie in favor of 2. Check whether the predicted class changes.

## Test Yourself

\`\`\`quiz
{
  "id": "knn-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "knn-0",
      "type": "multiple-choice",
      "question": "At 4.5, which observation is closest?",
      "options": [
        "4",
        "6",
        "2"
      ],
      "correctAnswer": 0,
      "explanation": "Compare absolute differences. The distance from 4.5 to 4 is 0.5, while the distance to 6 is 1.5."
    },
    {
      "id": "knn-1",
      "type": "multiple-choice",
      "question": "What regression value do 5, 9 and 13 give with equal weights?",
      "options": [
        "13",
        "9",
        "27"
      ],
      "correctAnswer": 1,
      "explanation": "Equal weights give the arithmetic mean. The three targets sum to 27, so the prediction is 27 ÷ 3 = 9."
    },
    {
      "id": "knn-2",
      "type": "multiple-choice",
      "question": "When should you fit a scaler?",
      "options": [
        "Before splitting",
        "On the test set",
        "Within each training fold"
      ],
      "correctAnswer": 2,
      "explanation": "The validation rows must remain unseen when estimating scale."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Choose a distance, find the closest observations and combine their labels or values. Check the effect of k, units and ties.

## Glossary

- **Neighborhood**. The examples chosen for a query.
- **Distance weighting**. Giving closer examples larger contributions.
- **Lazy learning**. Delaying much of the computation until prediction time.

## References

[Scikit-learn guide to K-Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)

## Related Concepts

Try KNN on your own rows in the [ML Lab](/ml-lab). Change the [feature scale](/topic/feature-scaling-article) and check which examples become nearest under the [distance rule](/topic/distance-measures-article).
`;export{e as default};
