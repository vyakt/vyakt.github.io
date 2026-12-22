const e=`---
id: extra-trees-article
title: "Extremely Randomized Trees (Extra Trees)"
description: "What happens when a tree tries a random threshold?"
searchDescription: "Test random split thresholds in Extra Trees. Count the rows on each side, calculate the drop in Gini impurity and compare how trees choose a split."
heroImage: /images/lessons/extra-trees.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - ensembles
timeline:
  - year: 2001
    title: Random forests
    description: Leo Breiman
  - year: 2006
    title: Extremely randomized trees
    description: Geurts, Ernst and Wehenkel
---

# Extremely Randomized Trees (Extra Trees)

## Prerequisites

[Random Forests](/topic/random-forests-article)

## Evolution

### 2001: Random forests

Randomly limiting the features available at a split helps trees make different errors. Breiman also examined how prediction quality changed when a variable was scrambled.

### 2006: Extremely randomized trees

The authors studied randomizing the thresholds themselves. A node scores proposed cuts, which can give trees different structures even when trained on the same rows.

## Intuition

If two trees see the same dominant feature, both may split at the same place. Extra Trees gives each candidate feature a randomly chosen threshold at a node. The best of those candidates gets the split.

\`\`\`learninglab
{"kind":"experiment","scene":"extra-trees","control":"Rows on left","output":"Gini decrease","labels":["Left cost","Right cost"],"rows":[[1,0,0.4,0.1],[2,0,0.25,0.25],[3,0,0,0.5],[4,0.25,0,0.25],[5,0.4,0,0.1]]}
\`\`\`

### What happens when a tree tries a random threshold?

Six sorted rows have labels 0, 0, 0, 1, 1, 1. Move a candidate split. The bars show each child’s share of the remaining impurity.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Rows on left","output":"Gini decrease","rows":[[1,0.1],[2,0.25],[3,0.5],[4,0.25],[5,0.1]],"calculation":"After row {x}, subtract both weighted child costs from 0.5. Gain = {y}."}
\`\`\`

### Score one random proposal

Cut after the second row. The left child contains only zeros. The right child has one zero and three ones. Its Gini impurity is 1 − (1/4)² − (3/4)² = 0.375.

Four of six rows reach that child. It contributes 4/6 × 0.375 = 0.25 to the weighted cost. The left contributes zero. The decrease from the original 0.5 is 0.25.

A cut after row three would remove all impurity. A random proposal can miss it. Repeating the process across many trees trades some individual accuracy for less agreement between their errors.

G is Gini impurity. P denotes the parent, L and R its two children. Each child’s share of rows determines its weight. A large drop means the children mix fewer classes.

$$\\Delta G=G_P-\\frac{n_L}{n}G_L-\\frac{n_R}{n}G_R$$

## In Practice

### Extra Trees in practice

Compare with a [random forest](/topic/random-forests-article) using the same feature budget. Extra Trees often uses the full sample for each tree. Bootstrap sampling is optional.

### Where it can go wrong

Extra randomness can reduce correlation but miss a narrow useful split. Check several seeds and minimum leaf sizes.

## Implementation

### Reproduce the chart

The input is **rows on left**. Each line prints the input, the measurements (Left cost, Right cost) and the result (gini decrease).

\`\`\`python
def experiment(x):
    labels = [0, 0, 0, 1, 1, 1]
    cost = lambda r: len(r) / 6 * 2 * (sum(r) / len(r)) * (1 - sum(r) / len(r))
    bars = [cost(labels[:x]), cost(labels[x:])]
    result = 0.5 - sum(bars)
    return bars, result

for x in [1, 2, 3, 4, 5]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Repeat with a different seed. Compare a single tree and fifty trees on the same split. Then turn on bootstrap sampling to separate the effect of sampling rows from the effect of random thresholds.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.ensemble import ExtraTreesClassifier
model = ExtraTreesClassifier(n_estimators=50, random_state=42).fit(X, y)
print("Test accuracy", model.score(test, truth))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "extra-trees-quiz",
  "title": "Extra Trees · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "extra-trees-1",
      "type": "multiple-choice",
      "question": "Which split separates the labels completely?",
      "options": [
        "After row 3",
        "After row 2"
      ],
      "correctAnswer": 0,
      "explanation": "The first three labels are all zero and the rest belong to the other class. Splitting after row 3 leaves both children pure."
    },
    {
      "id": "extra-trees-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Rows on left” to 3. Which value do you get for “Gini decrease” (rounded)?",
      "options": [
        "0.1",
        "0.5"
      ],
      "correctAnswer": 1,
      "explanation": "At 3 the calculation gives 0.5. The bars read left cost = 0, right cost = 0."
    },
    {
      "id": "extra-trees-case",
      "type": "multiple-choice",
      "question": "Why can a tree miss a perfect split even if the feature was considered?",
      "options": [
        "The best threshold may never have been proposed",
        "The algorithm must choose the least pure child"
      ],
      "correctAnswer": 0,
      "explanation": "The search compares a random set of candidate thresholds."
    }
  ]
}
\`\`\`

## Summary

Extra Trees samples candidate thresholds and scores the resulting splits. Random thresholds give different trees a chance to find different partitions of the same data.

## Glossary

- **Impurity decrease** — The parent impurity minus the weighted child impurities.

## References

[scikit-learn.org · Extremely Randomized Trees (Extra Trees)](https://scikit-learn.org/stable/modules/ensemble.html)

## Related Concepts

Compare the threshold choice with a [decision tree](/topic/tree-based-methods-article). Then see how [random forests](/topic/random-forests-article) introduce variety by sampling rows and features.
`;export{e as default};
