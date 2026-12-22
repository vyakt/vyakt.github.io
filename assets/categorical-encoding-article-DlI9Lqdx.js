const e=`---
id: categorical-encoding-article
title: "Categorical Encoding"
description: "Is a bicycle closer to a bus than to a train?"
searchDescription: "Compare integer codes and one-hot encoding for bus, train and bicycle trips. Change a code to see how arbitrary distances can alter a model’s input."
heroImage: /images/lessons/categorical-encoding.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - data-preparation
timeline:
  - year: 1972
    title: Generalized linear models
    description: John Nelder and Robert Wedderburn
  - year: 2018
    title: Ordered boosting
    description: Liudmila Prokhorenkova and colleagues
---

# Categorical Encoding

## Prerequisites

[From Real-World Data to Machine Learning](/topic/intro-to-data-article)

## Evolution

### 1972: Generalized linear models

A link function connected the expected response to a linear predictor. Count and binary outcomes could share a fitting framework while keeping distinct probability models.

### 2018: Ordered boosting

The CatBoost paper examined prediction shift caused by target leakage. Using permutations lets training examples receive statistics computed from earlier rows.

[Liudmila Prokhorenkova and colleagues](https://papers.nips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf)

## Intuition

A route planner sees three modes of travel. An integer fits neatly in one column, but a neighbor search will treat the difference between those integers as a physical distance.

\`\`\`learninglab
{"kind":"experiment","scene":"categorical-encoding","control":"Train code","output":"Integer-code distance","labels":["Integer codes","One-hot"],"rows":[[2,2,1.41421356,2],[3,3,1.41421356,3],[4,4,1.41421356,4],[5,5,1.41421356,5],[6,6,1.41421356,6],[7,7,1.41421356,7],[8,8,1.41421356,8]]}
\`\`\`

### Is a bicycle closer to a bus than to a train?

Give bicycle the code zero, bus one and train a changing code.

The first bar shows the artificial gap from bicycle to train. The other shows their distance after one-hot encoding.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Train code","output":"Integer-code distance","rows":[[2,2],[3,3],[4,4],[5,5],[6,6],[7,7],[8,8]],"calculation":"Integer gap = abs({x} − 0) = {y}. One-hot distance stays √2."}
\`\`\`

### Make the distance independent of spelling

With bike = 0, bus = 1 and train = 3, the code gap between bike and train is three times the gap between bike and bus. Renumbering the categories changes the ranking.

Give every mode its own coordinate. Bike becomes (1,0,0) and train becomes (0,0,1). Subtract to get (1,0,−1). The squared length is 2.

Every pair of different one-hot vectors differs in exactly two places. This makes the distance √2 for each pair. For ordered labels such as small, medium and large you may want the order to matter.

Each e is a vector with a single one. The indices i and j identify two different categories. Every remaining coordinate contributes zero to their distance.

$$\\|e_i-e_j\\|_2=\\sqrt{1^2+(-1)^2}=\\sqrt{2},\\quad i\\ne j$$

## In Practice

### Encoding in practice

Use ordinal codes when the order has meaning, such as small, medium and large.

For unordered values, learn indicator columns on the [training set](/topic/training-test-data-article) and define how an unseen value will appear.

### Where it can go wrong

A product ID with a million values creates a very wide table. Group rare values or use a sparse representation. Any target-based encoding needs out-of-fold estimates.

Some categories wrap around. For an hour of the day, [encoding time on a circle](/topic/feature-engineering-article) keeps midnight close to 11 pm.

## Implementation

### Reproduce the chart

The input is **train code**. Each line prints the input, the measurements (Integer codes, One-hot) and the result (integer-code distance).

\`\`\`python
from math import dist

def experiment(x):
    bike = [1, 0, 0]
    train = [0, 0, 1]
    bars = [abs(x - 0), dist(bike, train)]
    result = bars[0]
    return bars, result

for x in [2, 3, 4, 5, 6, 7, 8]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Find the row for the unseen color. Ignoring an unknown category produces all zeros. If you also drop a reference column, that all-zero pattern can match the reference group. Decide whether you need an explicit unknown category.

\`\`\`python
from sklearn.preprocessing import OneHotEncoder
encoder = OneHotEncoder(handle_unknown="ignore")
encoder.fit([["red"], ["blue"], ["green"]])
print(encoder.categories_)
print(encoder.transform([["red"], ["orange"]]).toarray())
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "categorical-encoding-quiz",
  "title": "Encoding · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "categorical-encoding-1",
      "type": "multiple-choice",
      "question": "What changes when two one-hot columns swap places for every row?",
      "options": [
        "Column order only",
        "Pairwise Euclidean distances"
      ],
      "correctAnswer": 0,
      "explanation": "A consistent swap moves the same two coordinates in every row. Pairwise distances and the represented categories are unchanged."
    },
    {
      "id": "categorical-encoding-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Train code” to 5. Which value do you get for “Integer-code distance” (rounded)?",
      "options": [
        "2",
        "5"
      ],
      "correctAnswer": 1,
      "explanation": "At 5 the calculation gives 5. The bars read integer codes = 5, one-hot = 1.4142."
    },
    {
      "id": "categorical-encoding-case",
      "type": "multiple-choice",
      "question": "What can an unseen category look like when an encoder ignores unknown values and drops a reference column?",
      "options": [
        "The reference category",
        "A new dedicated column"
      ],
      "correctAnswer": 0,
      "explanation": "Dropping the reference column gives that category all zeros. Ignoring an unseen category also yields all zeros, so the two become indistinguishable."
    }
  ]
}
\`\`\`

## Summary

Permuting arbitrary category codes should leave the meaning of a row unchanged. One-hot encoding gives each category its own column and removes the artificial order.

## Glossary

- **One-hot vector** — A row with one active position for its category.

## References

[scikit-learn.org · Categorical Encoding](https://scikit-learn.org/stable/modules/preprocessing.html)

## Related Concepts

Try [nearest neighbors](/topic/knn-article) to see why those distances matter. For a feature with many categories, examine how [CatBoost](/topic/catboost-article) uses earlier outcomes.
`;export{e as default};
