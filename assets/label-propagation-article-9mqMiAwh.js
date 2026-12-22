const e=`---
id: label-propagation-article
title: "Label Propagation"
description: "Can one unlabeled point inherit a label from nearby examples?"
searchDescription: "Give an unlabeled point two neighbors with different labels. Adjust the edge weights and see how label propagation combines their influence on a graph."
heroImage: /images/lessons/label-propagation.svg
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

# Label Propagation

## Prerequisites

[K-Nearest Neighbors](/topic/knn-article)

## Evolution

### 2002: Learning with label propagation

Their report described passing labels through a similarity graph. Labeled examples act as fixed sources of information for their unlabeled neighbors.

### 2004: Local and global consistency

The authors balanced fidelity to the initial labels against smoothness across a normalized graph. Labels could be revised as neighborhood information propagated.

## Intuition

Two labelled examples surround a new point. One looks red and the other looks blue. Similarity determines how much each one should influence the new label. A whole network of unknown points can pass this information onward.

\`\`\`learninglab
{"kind":"experiment","scene":"label-propagation","control":"Blue edge weight","output":"Blue score","labels":["Red vote","Blue vote"],"rows":[[0,2,0,0],[0.5,2,0.5,0.2],[1,2,1,0.333333333],[1.5,2,1.5,0.428571429],[2,2,2,0.5],[3,2,3,0.6],[4,2,4,0.666666667],[6,2,6,0.75],[8,2,8,0.8]]}
\`\`\`

### Can one unlabeled point inherit a label from nearby examples?

One unlabeled node connects to a red seed and a blue seed. The red edge has weight two. Increase the blue weight and follow the normalized blue score.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Blue edge weight","output":"Blue score","rows":[[0,0],[0.5,0.2],[1,0.333333333],[1.5,0.428571429],[2,0.5],[3,0.6],[4,0.666666667],[6,0.75],[8,0.8]],"calculation":"Blue share = {x} / (2 + {x}) ≈ {y}."}
\`\`\`

### Normalize a node’s incoming votes

Give red weight 2 and blue weight 6. The total is 8. Blue receives 6/8 = 0.75 and red receives 2/8 = 0.25. At weight two the scores tie.

An unknown neighbor can pass a mixture of votes. Suppose the weight-six neighbor is only 80% blue. It now contributes 4.8 units of blue evidence. The updated score becomes 4.8/8 = 0.6.

Repeat the weighted averages for the unknown nodes and restore the known labels after every step. At equilibrium each unlabeled node agrees with its neighbors’ weighted average. An isolated component needs a source of label information.

The vector F contains class scores. Each edge weight w scales a neighbor’s contribution. Dividing by the total edge weight keeps the result on the same scale. The update applies only to unlabelled points.

$$F_i^{(t+1)}=\\frac{\\sum_j w_{ij}F_j^{(t)}}{\\sum_jw_{ij}}$$

## In Practice

### Propagation in practice

Build a similarity graph on labeled and unlabeled examples. Check connected components for seeds before iterating. Inspect ambiguous scores instead of silently breaking ties.

### Where it can go wrong

Edges across a true class boundary transport the wrong labels. An isolated component without labels has no class evidence.

## Implementation

### Reproduce the chart

The input is **blue edge weight**. Each line prints the input, the measurements (Red vote, Blue vote) and the result (blue score).

\`\`\`python
def experiment(x):
    bars = [2, x]
    result = x / sum(bars)
    return bars, result

for x in [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Compare model.transduction_ with the hidden training labels. Then evaluate separate test rows. These checks answer different questions because the hidden training rows were already vertices in the graph.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.semi_supervised import LabelPropagation
partial = y.copy()
partial[15:] = -1  # keep only 15 training labels
model = LabelPropagation(kernel="knn", n_neighbors=7).fit(X, partial)
print("Test accuracy", model.score(test, truth))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "label-propagation-quiz",
  "title": "Propagation · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "label-propagation-1",
      "type": "multiple-choice",
      "question": "At equal edge weights what is the blue score?",
      "options": [
        "0.5",
        "1"
      ],
      "correctAnswer": 0,
      "explanation": "The two seeds have equal influence. Averaging a blue score of 1 with a blue score of 0 gives 0.5."
    },
    {
      "id": "label-propagation-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Blue edge weight” to 2. Which value do you get for “Blue score” (rounded)?",
      "options": [
        "0",
        "0.5"
      ],
      "correctAnswer": 1,
      "explanation": "At 2 the calculation gives 0.5. The bars read red vote = 2, blue vote = 2."
    },
    {
      "id": "label-propagation-case",
      "type": "multiple-choice",
      "question": "A connected component has no seed labels. What can you infer from propagation alone?",
      "options": [
        "The largest class must be correct",
        "No class evidence enters that component"
      ],
      "correctAnswer": 1,
      "explanation": "Messages cannot travel between disconnected components."
    }
  ]
}
\`\`\`

## Summary

Label propagation passes class information through weighted edges while keeping known labels fixed. Components without a labelled example need special attention.

## Glossary

- **Hard clamping** — Resetting every known node to its supplied label after each update.

## References

[scikit-learn.org · Label Propagation](https://scikit-learn.org/stable/modules/semi_supervised.html)

## Related Concepts

If a neighbor’s original label could be wrong, try [label spreading](/topic/label-spreading-article). For a model that accepts its own confident predictions as labels, see [self-training](/topic/self-training-article).
`;export{e as default};
