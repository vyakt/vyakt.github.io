const e=`---
id: label-spreading-article
title: "Label Spreading"
description: "What happens when a labeled example disagrees with its neighbors?"
searchDescription: "What happens when a label disagrees with nearby points? Change the graph weight to see how label spreading balances the original label and its neighbors."
heroImage: /images/lessons/label-spreading.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - semi-supervised-learning
timeline:
  - year: 2002
    title: Learning with label propagation
    description: Xiaojin Zhu and Zoubin Ghahramani
  - year: 2004
    title: Local and global consistency
    description: Dengyong Zhou and colleagues
---

# Label Spreading

## Prerequisites

[Label Propagation](/topic/label-propagation-article)

## Evolution

### 2002: Learning with label propagation

Their report described passing labels through a similarity graph. Labeled examples act as fixed sources of information for their unlabeled neighbors.

### 2004: Local and global consistency

The authors balanced fidelity to the initial labels against smoothness across a normalized graph. Labels could be revised as neighborhood information propagated.

## Intuition

Suppose a reviewer labelled a point blue by mistake. Nearly all its close neighbors look red. Label spreading lets the graph revise the original evidence a little at a time.

\`\`\`learninglab
{"kind":"experiment","scene":"label-spreading","control":"Graph weight","output":"Updated blue score","labels":["Neighbor term","Seed term"],"rows":[[0,0,1,1],[0.1,0.02,0.9,0.92],[0.2,0.04,0.8,0.84],[0.3,0.06,0.7,0.76],[0.4,0.08,0.6,0.68],[0.5,0.1,0.5,0.6],[0.6,0.12,0.4,0.52],[0.7,0.14,0.3,0.44],[0.8,0.16,0.2,0.36],[0.9,0.18,0.1,0.28],[0.99,0.198,0.01,0.208]]}
\`\`\`

### What happens when a labeled example disagrees with its neighbors?

A blue seed starts with a blue score of one. Its normalized neighborhood message is 0.2. Control how strongly the update follows that message.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Graph weight","output":"Updated blue score","rows":[[0,1],[0.1,0.92],[0.2,0.84],[0.3,0.76],[0.4,0.68],[0.5,0.6],[0.6,0.52],[0.7,0.44],[0.8,0.36],[0.9,0.28],[0.99,0.208]],"calculation":"Updated blue score = 0.2 × {x} + (1 − {x}) ≈ {y}."}
\`\`\`

### Balance a seed with its neighbors

The initial blue score is one. The graph sends a blue message of 0.2. At graph weight 0.75 the neighbor term is 0.15 and the retained seed term is 0.25. The updated score is 0.40.

A second iteration uses new messages from updated neighbors. The original seed still contributes 0.25. Reintroducing that original information keeps it from vanishing as messages travel across the graph.

The symmetric normalization divides an edge weight by the square root of the product of the endpoint degrees. A heavily connected node then has less influence through any single edge. Final scores can be normalized across classes.

S is the normalized graph matrix, F contains current scores and Y contains the original seed labels. The graph weight α stays below one so some of the initial evidence enters every update.

$$F^{(t+1)}=\\alpha S F^{(t)}+(1-\\alpha)Y$$

## In Practice

### Label spreading in practice

Compare soft and hard clamping on held-out labeled examples. Tune graph scale and alpha together. Check which original labels change the most.

### Where it can go wrong

Large alpha can spread errors across weak links. Small alpha can leave distant unlabeled nodes with very little signal.

## Implementation

### Reproduce the chart

The input is **graph weight**. Each line prints the input, the measurements (Neighbor term, Seed term) and the result (updated blue score).

\`\`\`python
def experiment(x):
    bars = [0.2 * x, 1 - x]
    result = sum(bars)
    return bars, result

for x in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Compare alpha values while keeping the labelled rows fixed. Deliberately change one seed label and record how many predictions change. This reveals whether a single mistake spreads too far.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.semi_supervised import LabelSpreading
partial = y.copy()
partial[15:] = -1  # keep only 15 training labels
model = LabelSpreading(kernel="knn", n_neighbors=7).fit(X, partial)
print("Test accuracy", model.score(test, truth))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "label-spreading-quiz",
  "title": "Label spreading · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "label-spreading-1",
      "type": "multiple-choice",
      "question": "Which term preserves the original seed signal?",
      "options": [
        "The term containing S alone",
        "The term containing Y"
      ],
      "correctAnswer": 1,
      "explanation": "Y stores the supplied labels and its weight is 1−α."
    },
    {
      "id": "label-spreading-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Graph weight” to 0.5. Which value do you get for “Updated blue score” (rounded)?",
      "options": [
        "0.6",
        "1"
      ],
      "correctAnswer": 0,
      "explanation": "At 0.5 the calculation gives 0.6. The bars read neighbor term = 0.1, seed term = 0.5."
    },
    {
      "id": "label-spreading-case",
      "type": "multiple-choice",
      "question": "With a graph weight of 0.75, how much of the original seed score enters each update directly?",
      "options": [
        "25%",
        "75%"
      ],
      "correctAnswer": 0,
      "explanation": "The seed coefficient is one minus the graph weight."
    }
  ]
}
\`\`\`

## Summary

Label spreading blends graph evidence with the initial labels. Soft clamping lets neighbors influence even the points that began with a label.

## Glossary

- **Soft clamping** — Mixing the original seed signal with the graph message at each iteration.

## References

[scikit-learn.org · Label Spreading](https://scikit-learn.org/stable/modules/semi_supervised.html)

## Related Concepts

Compare this update with [label propagation](/topic/label-propagation-article), where known labels stay fixed. The [distance measure](/topic/distance-measures-article) also affects which neighbors have influence.
`;export{e as default};
