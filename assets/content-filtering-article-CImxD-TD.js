const e=`---
id: content-filtering-article
title: "Content-Based Filtering"
description: "Can you recommend a new article before anyone clicks it?"
searchDescription: "Recommend a new article from its topics and a reader’s interests. Adjust the travel weight and calculate cosine similarity between the two profiles."
heroImage: /images/lessons/content-filtering.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - recommendation-systems
timeline:
  - year: 1975
    title: The vector space model
    description: Salton, Wong and Yang
  - year: 1994
    title: GroupLens
    description: Paul Resnick and colleagues
---

# Content-Based Filtering

## Prerequisites

[Distance and Similarity Measures](/topic/distance-measures-article)

## Evolution

### 1975: The vector space model

Representing documents and queries as weighted vectors made a geometric comparison possible. A reader profile can serve as a query built from earlier preferences.

### 1994: GroupLens

GroupLens used reader ratings to help people find relevant messages. Readers with similar histories could recommend items to one another.

## Intuition

A reader enjoys science writing and occasionally reads travel articles. A new article has no ratings yet. Its words and tags still tell us whether it resembles what the reader already likes.

\`\`\`learninglab
{"kind":"experiment","scene":"content-filtering","control":"Travel weight","output":"Cosine similarity","labels":["Science product","Travel product"],"rows":[[0,6,0,0.948683298],[0.25,6,0.25,0.980580676],[0.5,6,0.5,0.997054486],[0.667,6,0.667,0.999999989],[1,6,1,0.989949494],[2,6,2,0.894427191],[3,6,3,0.789352217],[4,6,4,0.707106781],[6,6,6,0.6]]}
\`\`\`

### Can you recommend a new article before anyone clicks it?

A reader profile gives science and travel weights of 3 and 1.

An article has two units of science and a changing travel weight. Compare directions rather than total word count.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Travel weight","output":"Cosine similarity","rows":[[0,0.948683298],[0.25,0.980580676],[0.5,0.997054486],[0.667,0.999999989],[1,0.989949494],[2,0.894427191],[3,0.789352217],[4,0.707106781],[6,0.6]],"calculation":"Cosine = (6 + {x}) / √(10 × (4 + {x}²)) ≈ {y}."}
\`\`\`

### Why divide by both lengths?

The profile (3,1) has length √10. At travel weight 2 the article (2,2) has length √8. Their dot product is 3 × 2 + 1 × 2 = 8.

Dividing gives 8/√80, about 0.894. Duplicating the article vector doubles the dot product and its length. The normalized score stays put.

The score reaches one when the two vectors point in the same direction. With a science weight of two that would require a travel weight of two thirds. A grid of integer settings may skip the exact peak.

The reader profile u and the item vector v must use the same feature order. A zero-length profile has no direction. Use a fallback until enough preference data are available.

$$s(u,i)=\\frac{u^\\top v_i}{\\|u\\|\\|v_i\\|}$$

## In Practice

### Content filtering in practice

Build profiles from previously liked items, score unseen candidates, then diversify the top results. Tags can score a new item immediately.

### Where it can go wrong

A narrow profile can keep showing near-duplicates. Missing or inconsistent metadata weakens comparisons.

## Implementation

### Reproduce the chart

The input is **travel weight**. Each line prints the input, the measurements (Science product, Travel product) and the result (cosine similarity).

\`\`\`python
from math import hypot

def experiment(x):
    bars = [3 * 2, 1 * x]
    result = sum(bars) / (hypot(3, 1) * hypot(2, x))
    return bars, result

for x in [0, 0.25, 0.5, 0.667, 1, 2, 3, 4, 6]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Term frequency and inverse document frequency give less influence to common words. Add a word to every document and check the ranking again. A book written with completely different vocabulary can remain invisible to this representation.

\`\`\`python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
books = ["travel train coast", "train routes travel", "bread baking", "coast hiking"]
X = TfidfVectorizer().fit_transform(books)
scores = cosine_similarity(X[0], X[1:])[0]
for i in scores.argsort()[::-1]:
    print(round(scores[i], 3), books[i+1])
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "content-filtering-quiz",
  "title": "Content filtering · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "content-filtering-1",
      "type": "multiple-choice",
      "question": "If both article weights double, what happens to cosine similarity?",
      "options": [
        "It stays fixed",
        "It doubles"
      ],
      "correctAnswer": 0,
      "explanation": "The numerator and article norm increase by the same factor."
    },
    {
      "id": "content-filtering-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Travel weight” to 1. Which value do you get for “Cosine similarity” (rounded)?",
      "options": [
        "0.94868",
        "0.98995"
      ],
      "correctAnswer": 1,
      "explanation": "At 1 the calculation gives 0.98995. The bars read science product = 6, travel product = 1."
    },
    {
      "id": "content-filtering-case",
      "type": "multiple-choice",
      "question": "An article vector doubles in length without changing direction. What happens to its cosine score?",
      "options": [
        "It stays fixed",
        "It doubles"
      ],
      "correctAnswer": 0,
      "explanation": "The dot product doubles, and so does the article norm in the denominator. The factor of two cancels, leaving the same cosine."
    }
  ]
}
\`\`\`

## Summary

A profile built from item attributes can score a new item as soon as its attributes are available. A new user still needs a starting profile.

## Glossary

- **User profile** — A vector summarizing attributes associated with a user’s past preferences.

## References

[developers.google.com · Content-Based Filtering](https://developers.google.com/machine-learning/recommendation/content-based/basics)

## Related Concepts

The profile comparison relies on a [similarity measure](/topic/distance-measures-article). Once readers have rated enough articles, [collaborative filtering](/topic/collaborative-filtering-article) can draw on shared preferences.
`;export{e as default};
