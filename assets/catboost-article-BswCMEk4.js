const e=`---
id: catboost-article
title: "CatBoost and Ordered Target Statistics"
description: "How do you encode a city without reading its own answer?"
searchDescription: "Encode a city using only earlier observations. See how CatBoost smooths rare categories and why including a row’s own target can distort training."
heroImage: /images/lessons/catboost.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - ensembles
timeline:
  - year: 2001
    title: Boosting as optimization
    description: Jerome Friedman
  - year: 2018
    title: Ordered boosting
    description: Liudmila Prokhorenkova and colleagues
---

# CatBoost and Ordered Target Statistics

## Prerequisites

[Categorical Encoding](/topic/categorical-encoding-article)

## Evolution

### 2001: Boosting as optimization

Gradient boosting fits successive corrections using the derivative of a loss. The same procedure can address different tasks by changing the loss and the resulting training targets.

### 2018: Ordered boosting

The CatBoost paper examined prediction shift caused by target leakage. Using permutations lets training examples receive statistics computed from earlier rows.

[Liudmila Prokhorenkova and colleagues](https://papers.nips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf)

## Intuition

A shop has a category that appears only once. Replacing that category with its average sale would hand the model the exact answer for that row. CatBoost uses a training order to keep the current answer out of the statistic.

\`\`\`learninglab
{"kind":"experiment","scene":"catboost","control":"Earlier visits","output":"Smoothed city rate","labels":["Earlier positives","Prior positives"],"rows":[[0,0,1,0.5],[1,1,1,0.666666667],[2,2,1,0.75],[3,2,1,0.6],[4,3,1,0.666666667],[5,3,1,0.571428571],[6,3,1,0.5]]}
\`\`\`

### How do you encode a city without reading its own answer?

A city appears repeatedly in a shuffled training table. Reveal earlier outcomes one at a time. Start with a prior rate of 0.5 carrying the weight of two examples.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Earlier visits","output":"Smoothed city rate","rows":[[0,0.5],[1,0.666666667],[2,0.75],[3,0.6],[4,0.666666667],[5,0.571428571],[6,0.5]],"calculation":"Add one prior success and divide by {x} + 2. Encoded rate ≈ {y}."}
\`\`\`

### Read the table one row at a time

Take the city outcomes in this order, 1, 1, 0, 1, 0, 0. Before the first visit there are no observations. A starting guess equivalent to one success and one failure gives 1/2.

Before visit three we have two earlier successes. Add one from the prior and divide by two visits plus two prior observations. The feature for visit three is 3/4. Only after encoding that visit may we use its zero.

Before visit four the feature becomes 3/5. The ordered encodings are one part of CatBoost. Its ordered boosting approach also estimates training gradients using models built from earlier examples in a permutation.

For row i, count earlier visits with category c and sum their labels. The weight a sets the number of virtual visits at prior rate p. Here two such visits contribute one success.

$$s_i=\\frac{\\sum_{j<i,\\ c_j=c_i}y_j+a p}{n_{<i}+a}$$

## In Practice

### CatBoost in practice

Pass categorical columns to the learner and validate on rows split by the real prediction setting. Use chronological splits for future events.

### Where it can go wrong

A target mean computed on all rows leaks the answer for a unique city. Even an ordered encoding cannot repair a feature recorded after the event.

## Implementation

### Reproduce the chart

The input is **earlier visits**. Each line prints the input, the measurements (Earlier positives, Prior positives) and the result (smoothed city rate).

\`\`\`python
def experiment(x):
    past = [1, 1, 0, 1, 0, 0][:x]
    bars = [sum(past), 1]
    result = sum(bars) / (x + 2)
    return bars, result

for x in [0, 1, 2, 3, 4, 5, 6]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Read the two outputs in original row order. The same city gets a different estimate when the permutation changes. For genuinely time-ordered data, make sure every feature would have been available at prediction time.

\`\`\`python
from collections import Counter
cities = ["A", "A", "B", "A", "B", "C"]
labels = [1, 0, 0, 1, 1, 0]
def encode(order):
    seen, hits = Counter(), Counter()
    result = [0.0]*len(labels)
    for i in order:
        key = cities[i]
        result[i] = (hits[key]+1)/(seen[key]+2)
        hits[key] += labels[i]
        seen[key] += 1
    return result
print(encode(range(6)))
print(encode([3, 1, 0, 4, 2, 5]))
\`\`\`

### Fit the full model locally

This example needs the catboost package in your local Python environment.

\`\`\`python:static
from catboost import CatBoostClassifier
X = [[city, day % 7] for day, city in enumerate(["A", "A", "B", "C"] * 30)]
y = [int(city == "A" or weekday >= 5) for city, weekday in X]
model = CatBoostClassifier(iterations=40, depth=3, random_seed=4,
                           verbose=False, allow_writing_files=False)
model.fit(X[:96], y[:96], cat_features=[0])
print(model.score(X[96:], y[96:]))
print(model.predict_proba([["D", 2]]))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "catboost-quiz",
  "title": "CatBoost · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "catboost-1",
      "type": "multiple-choice",
      "question": "What is the score for a completely new city here?",
      "options": [
        "0",
        "0.5"
      ],
      "correctAnswer": 1,
      "explanation": "With no history the prior sets the rate."
    },
    {
      "id": "catboost-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Earlier visits” to 3. Which value do you get for “Smoothed city rate” (rounded)?",
      "options": [
        "0.6",
        "0.5"
      ],
      "correctAnswer": 0,
      "explanation": "At 3 the calculation gives 0.6. The bars read earlier positives = 2, prior positives = 1."
    },
    {
      "id": "catboost-case",
      "type": "multiple-choice",
      "question": "A city appears for the first time in the permutation. What supplies its ordered rate?",
      "options": [
        "The label on that first row",
        "The prior"
      ],
      "correctAnswer": 1,
      "explanation": "The city has no earlier observations yet."
    }
  ]
}
\`\`\`

## Summary

Ordered target statistics use earlier examples in a permutation. A row cannot reveal its own target through its encoded category.

## Glossary

- **Prior weight** — The number of equivalent observations supplied by the baseline rate.

## References

[catboost.ai · CatBoost and Ordered Target Statistics](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic)

## Related Concepts

Compare this with [one-hot encoding](/topic/categorical-encoding-article). To spot other ways the answer can slip into a feature, work through [data leakage](/topic/data-leakage-article).
`;export{e as default};
