const e=`---
id: collaborative-filtering-article
title: "Collaborative Filtering"
description: "What rating would two similar viewers predict?"
searchDescription: "Predict a movie rating from two viewers with different tastes. Adjust their similarity scores to see how collaborative filtering weights each opinion."
heroImage: /images/lessons/collaborative-filtering.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - recommendation-systems
timeline:
  - year: 1994
    title: GroupLens
    description: Paul Resnick and colleagues
  - year: 2001
    title: Item-based recommendations
    description: Badrul Sarwar and colleagues
---

# Collaborative Filtering

## Prerequisites

[Distance and Similarity Measures](/topic/distance-measures-article)

## Evolution

### 1994: GroupLens

GroupLens used reader ratings to help people find relevant messages. Readers with similar histories could recommend items to one another.

### 2001: Item-based recommendations

The authors compared ways to estimate relationships between items from user ratings. A recommendation could start with the items a person had already rated.

## Intuition

Two viewers rate a film very differently. You share a taste for documentaries with one and comedies with the other. Their ratings help only if the earlier films give you a reliable way to decide whose tastes are closer.

\`\`\`learninglab
{"kind":"experiment","scene":"collaborative-filtering","control":"First similarity","output":"Predicted rating","labels":["First weight","Second weight"],"rows":[[0,0,0.5,2],[0.1,0.1,0.5,2.5],[0.2,0.2,0.5,2.85714286],[0.3,0.3,0.5,3.125],[0.4,0.4,0.5,3.33333333],[0.5,0.5,0.5,3.5],[0.6,0.6,0.5,3.63636364],[0.7,0.7,0.5,3.75],[0.8,0.8,0.5,3.84615385],[0.9,0.9,0.5,3.92857143],[1,1,0.5,4]]}
\`\`\`

### What rating would two similar viewers predict?

One neighbor rated a film 5 and another rated it 2. Keep the second similarity at 0.5 and adjust the first. See whose opinion carries more weight.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"First similarity","output":"Predicted rating","rows":[[0,2],[0.1,2.5],[0.2,2.85714286],[0.3,3.125],[0.4,3.33333333],[0.5,3.5],[0.6,3.63636364],[0.7,3.75],[0.8,3.84615385],[0.9,3.92857143],[1,4]],"calculation":"Estimated stars = (5 × {x} + 1) / ({x} + 0.5) ≈ {y}."}
\`\`\`

### Normalize the neighbors’ votes

At a similarity of 1 for the first neighbor and 0.5 for the second, the weighted total is 5 + 1 = 6. Divide by 1.5 to get a prediction of four stars.

The normalized shares are two thirds and one third. Multiplying both similarities by ten leaves the shares unchanged. If both similarities vanish you need a fallback, such as the average rating for the film.

Some viewers always score films generously. Subtract each neighbor’s usual rating before averaging their deviations. Add the target viewer’s usual rating back at the end to put the result on their scale.

For viewer u and film i, sum the ratings from neighbors v with similarity weights s. This version assumes nonnegative similarities and at least one positive weight.

$$\\hat r_{ui}=\\frac{\\sum_v s_{uv}r_{vi}}{\\sum_v s_{uv}}$$

## In Practice

### Collaborative filtering in practice

Build similarities only from past interactions. Compare with a popularity baseline on later choices. Center ratings if some viewers consistently give more stars.

### Where it can go wrong

A new viewer has no shared history. Similarities based on one jointly rated film can be unreliable.

## Implementation

### Reproduce the chart

The input is **first similarity**. Each line prints the input, the measurements (First weight, Second weight) and the result (predicted rating).

\`\`\`python
def experiment(x):
    bars = [x, 0.5]
    result = (5 * x + 2 * 0.5) / sum(bars)
    return bars, result

for x in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The first two films are rated by every viewer in this example. Hold back another known rating and predict it from the remaining overlap. A high similarity based on just one shared film deserves little confidence.

\`\`\`python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
ratings = np.array([[5, 1, 0], [5, 2, 5], [1, 5, 2], [4, 1, 4]])
# Compare only the two films rated by everyone.
w = cosine_similarity(ratings[:1, :2], ratings[1:, :2])[0]
print("Similarities", w)
print("Predicted third rating", np.average(ratings[1:, 2], weights=w))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "collaborative-filtering-quiz",
  "title": "Collaborative filtering · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "collaborative-filtering-1",
      "type": "multiple-choice",
      "question": "If the first similarity is zero, what rating remains?",
      "options": [
        "3.5",
        "2"
      ],
      "correctAnswer": 1,
      "explanation": "Zero similarity gives the first viewer zero weight. The remaining viewer supplies the entire prediction, a rating of 2."
    },
    {
      "id": "collaborative-filtering-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “First similarity” to 0.5. Which value do you get for “Predicted rating” (rounded)?",
      "options": [
        "3.5",
        "2"
      ],
      "correctAnswer": 0,
      "explanation": "At 0.5 the calculation gives 3.5. The bars read first weight = 0.5, second weight = 0.5."
    },
    {
      "id": "collaborative-filtering-case",
      "type": "multiple-choice",
      "question": "Both similarities double. How does the weighted rating change?",
      "options": [
        "It stays fixed",
        "It doubles"
      ],
      "correctAnswer": 0,
      "explanation": "The numerator and denominator grow by the same factor."
    }
  ]
}
\`\`\`

## Summary

A neighbor’s rating carries more weight when their preferences agree with the target user’s. Check how many shared ratings support that similarity.

## Glossary

- **Cold start** — A shortage of interaction history for a new user or item.

## References

[developers.google.com · Collaborative Filtering](https://developers.google.com/machine-learning/recommendation/collaborative/basics)

## Related Concepts

When a film has no ratings, try [content-based filtering](/topic/content-filtering-article). When the ratings table is large and sparse, see how [matrix factorization](/topic/matrix-factorization-article) estimates the missing entries.
`;export{e as default};
