const n=`---
id: matrix-factorization-article
title: "Matrix Factorization for Recommendations"
description: "How can a few numbers predict an unseen rating?"
searchDescription: "Estimate a missing movie rating from user and film factors. Change one factor and follow the dot product behind a recommendation."
heroImage: /images/lessons/matrix-factorization.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - recommendation-systems
timeline:
  - year: 1936
    title: A best low-rank approximation
    description: Carl Eckart and Gale Young
  - year: 2009
    title: Latent factors for recommendations
    description: Koren, Bell and Volinsky
---

# Matrix Factorization for Recommendations

## Prerequisites

[Collaborative Filtering](/topic/collaborative-filtering-article)

## Evolution

### 1936: A best low-rank approximation

Eckart and Young described the closest lower-rank matrix under squared error. Keeping the largest singular values gives a precise meaning to retaining the most information under that criterion.

### 2009: Latent factors for recommendations

The authors described matrix factorization techniques for ratings, including user and item biases. Short learned vectors could explain patterns in a large sparse table.

## Intuition

A ratings table can contain millions of empty cells. Filling them all with zero would say users disliked films they never saw. Learn a short vector per viewer and film from the entries that actually have ratings.

\`\`\`learninglab
{"kind":"experiment","scene":"matrix-factorization","control":"Second film factor","output":"Estimated rating","labels":["Baseline","First factor","Second factor"],"rows":[[-2,3,0.8,-1,2.8],[-1.5,3,0.8,-0.75,3.05],[-1,3,0.8,-0.5,3.3],[-0.5,3,0.8,-0.25,3.55],[0,3,0.8,0,3.8],[0.5,3,0.8,0.25,4.05],[1,3,0.8,0.5,4.3],[1.5,3,0.8,0.75,4.55],[2,3,0.8,1,4.8]]}
\`\`\`

### How can a few numbers predict an unseen rating?

A viewer has two learned factors [1, 0.5]. A film has factors [0.8, x]. Add their dot product to a baseline rating of 3.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Second film factor","output":"Estimated rating","rows":[[-2,2.8],[-1.5,3.05],[-1,3.3],[-0.5,3.55],[0,3.8],[0.5,4.05],[1,4.3],[1.5,4.55],[2,4.8]],"calculation":"Predicted stars = 3 + 0.8 + 0.5 × ({x}) = {y}."}
\`\`\`

### Learn from one rating error

At a second film factor of 1 the prediction is 3 + 0.8 + 0.5 = 4.3. A rating of 5 leaves an error of 0.7. We want a slightly larger dot product next time.

For half [squared error](/topic/loss-functions-article), increasing one viewer coordinate by a small amount changes the prediction in proportion to the matching film coordinate.

A step of size 0.1 adds 0.1 × 0.7 × 0.8 = 0.056 to the first viewer coordinate before regularization.

Update the film coordinates with the original viewer vector too. A penalty proportional to each squared length discourages unusually large factors. Shared films let one person’s rating influence other viewers indirectly.

The global average μ, viewer bias and film bias give the baseline. The vectors p and q contribute a personalized adjustment. The chart fixes both biases at zero.

$$\\hat r_{ui}=\\mu+b_u+b_i+p_u^\\top q_i$$

## In Practice

### Matrix factorization in practice

Separate earlier and later interactions.

Fit both sets of vectors using alternating least squares or gradient updates. For rankings, check how many later choices appear in the top suggestions.

### Where it can go wrong

An unobserved rating is usually unknown. Treating every blank as a zero can bury items that few people have seen.

## Implementation

### Reproduce the chart

The input is **second film factor**. Each line prints the input, the measurements (Baseline, First factor, Second factor) and the result (estimated rating).

\`\`\`python
def experiment(x):
    bars = [3, 0.8, 0.5 * x]
    result = sum(bars)
    return bars, result

for x in [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The small fit omits bias terms and uses zero as a marker for missing entries. Hold out a nonzero rating before fitting. Compare its prediction with the viewer’s mean on the remaining films.

\`\`\`python
import numpy as np
ratings = np.array([[5, 4, 0], [4, 0, 2], [1, 2, 5], [2, 1, 4]])
rng = np.random.default_rng(4)
P, Q = rng.random((4, 2)), rng.random((3, 2))
for _ in range(150):
    for i, j in zip(*ratings.nonzero()):
        error = ratings[i,j] - P[i] @ Q[j]
        old = P[i].copy()
        P[i] += 0.025*(error*Q[j] - 0.05*P[i])
        Q[j] += 0.025*(error*old - 0.05*Q[j])
print("Filled scores", (P @ Q.T).round(2))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "matrix-factorization-quiz",
  "title": "Matrix factorization · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "matrix-factorization-1",
      "type": "multiple-choice",
      "question": "Which ratings enter a standard explicit-feedback loss?",
      "options": [
        "Every unfilled cell as zero",
        "Observed ratings"
      ],
      "correctAnswer": 1,
      "explanation": "Only the observed entries supply explicit targets."
    },
    {
      "id": "matrix-factorization-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Second film factor” to 0. Which value do you get for “Estimated rating” (rounded)?",
      "options": [
        "3.8",
        "2.8"
      ],
      "correctAnswer": 0,
      "explanation": "At 0 the calculation gives 3.8. The bars read baseline = 3, first factor = 0.8, second factor = 0."
    },
    {
      "id": "matrix-factorization-case",
      "type": "multiple-choice",
      "question": "What does a blank entry in the explicit ratings table mean?",
      "options": [
        "The user rated the film zero",
        "The rating is unknown"
      ],
      "correctAnswer": 1,
      "explanation": "The training objective only uses observed ratings in this example."
    }
  ]
}
\`\`\`

## Summary

A dot product combines a user vector and an item vector. Training adjusts both vectors using the ratings or interactions you observed.

## Glossary

- **Latent factor** — A learned coordinate used to match users and items.

## References

[developers.google.com · Matrix Factorization for Recommendations](https://developers.google.com/machine-learning/recommendation/collaborative/matrix)

## Related Concepts

Compare the estimate with a neighbor vote from [collaborative filtering](/topic/collaborative-filtering-article). When the factors must add up from positive parts, explore [nonnegative matrix factorization](/topic/nmf-article).
`;export{n as default};
