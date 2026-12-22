const e=`---
id: learning-curves-article
title: "Learning Curves and Validation Curves"
description: "Would more training examples help?"
searchDescription: "Would more training data help? Change the sample size, measure the gap between training and validation scores and learn to read both kinds of curve."
heroImage: /images/lessons/learning-curves.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1992
    title: The bias and variance dilemma
    description: Geman, Bienenstock and Doursat
  - year: 1995
    title: Resampling for model selection
    description: Ron Kohavi
---

# Learning Curves and Validation Curves

## Prerequisites

[Bias–Variance Tradeoff](/topic/bias-variance-article)

## Evolution

### 1992: The bias and variance dilemma

The authors analyzed why flexible predictors need enough observations to control variation across training samples. A model can fit an individual sample very well and still vary widely on the next sample.

### 1995: Resampling for model selection

Kohavi compared cross-validation and bootstrap estimates on classification problems. Fold construction and sample size affected the reliability of estimated accuracy.

## Intuition

Would another month of data help? Refit the same model using progressively larger training subsets. Reserve comparable validation rows at each size so that a change in the score has a clear meaning.

\`\`\`learninglab
{"kind":"experiment","scene":"learning-curves","control":"Training rows","output":"Generalization gap","labels":["Training error","Validation error"],"rows":[[25,0.03,0.35,0.32],[50,0.0651471863,0.291421356,0.22627417],[100,0.09,0.25,0.16],[200,0.107573593,0.220710678,0.113137085],[400,0.12,0.2,0.08],[800,0.128786797,0.185355339,0.0565685425],[1600,0.135,0.175,0.04]]}
\`\`\`

### Would more training examples help?

An illustrative learner fits small samples closely and struggles on fresh rows. Increase the training size and compare the two error rates.

A model misses 2% of training examples and 20% of validation examples. If doubling the data narrows the gap to 5% versus 11%, more data looks promising. If both errors settle near 20%, investigate the features or [model bias](/topic/bias-variance-article).

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Training rows","output":"Generalization gap","rows":[[25,0.32],[50,0.22627417],[100,0.16],[200,0.113137085],[400,0.08],[800,0.0565685425],[1600,0.04]],"calculation":"Illustrated validation gap = 1.6 / √{x} ≈ {y}."}
\`\`\`

### Read a gap in percentage points

The illustrative training error is 0.15 minus 0.6 divided by √n. The validation error is 0.15 plus 1 divided by √n. At 100 rows they are 9% and 25%.

Subtract the two expressions. The shared 0.15 disappears and the gap becomes 1.6/√n. Quadrupling the sample from 100 to 400 halves the gap from 16 to 8 percentage points.

This rate was chosen to illustrate the shape. Real curves can flatten early or jump when a rare class first appears. Repeat across several splits and report the variation.

Each E is an error measured at training size n. If you switch to a score where larger is better, reverse the subtraction to keep the usual positive sign for a training advantage.

$$\\operatorname{gap}(n)=E_{\\rm validation}(n)-E_{\\rm train}(n)$$

## In Practice

### Learning curves in practice

For a learning curve vary sample size. For a validation curve keep the data fixed and vary one setting such as tree depth. Plot the spread across folds.

### Where it can go wrong

When both errors stay high and close together, investigate features and model capacity. More data alone may have little effect.

## Implementation

### Reproduce the chart

The input is **training rows**. Each line prints the input, the measurements (Training error, Validation error) and the result (generalization gap).

\`\`\`python
from math import sqrt

def experiment(x):
    bars = [0.15 - 0.6 / sqrt(x), 0.15 + 1 / sqrt(x)]
    result = bars[1] - bars[0]
    return bars, result

for x in [25, 50, 100, 200, 400, 800, 1600]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The code returns accuracy, so higher is better. Convert it to error with one minus accuracy to compare with the diagram. Hold sample size fixed and vary depth for a separate validation curve.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.tree import DecisionTreeClassifier
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
from sklearn.model_selection import learning_curve
n, train, valid = learning_curve(tree, X, y, cv=4, shuffle=True, random_state=42)
for size, a, b in zip(n, train, valid):
    print(size, a.mean(), b.mean())
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "learning-curves-quiz",
  "title": "Learning curves · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "learning-curves-1",
      "type": "multiple-choice",
      "question": "Which plot would you use to compare tree depths?",
      "options": [
        "Validation curve",
        "Learning curve"
      ],
      "correctAnswer": 0,
      "explanation": "Depth is a setting, while the training size is held fixed."
    },
    {
      "id": "learning-curves-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Training rows” to 200. Which value do you get for “Generalization gap” (rounded)?",
      "options": [
        "0.32",
        "0.11314"
      ],
      "correctAnswer": 1,
      "explanation": "At 200 the calculation gives 0.11314. The bars read training error = 0.10757, validation error = 0.22071."
    },
    {
      "id": "learning-curves-case",
      "type": "multiple-choice",
      "question": "Which variable changes along the horizontal axis of a learning curve in this lesson?",
      "options": [
        "Tree depth",
        "Training sample size"
      ],
      "correctAnswer": 1,
      "explanation": "A curve that varies tree depth at fixed sample size is a validation curve."
    }
  ]
}
\`\`\`

## Summary

Plot training and validation performance against sample size. A persistent gap and a validation score that keeps improving suggest more rows could help.

## Glossary

- **Validation curve** — Training and validation scores traced across values of one hyperparameter.

## References

[scikit-learn.org · Learning Curves and Validation Curves](https://scikit-learn.org/stable/modules/learning_curve.html)

## Related Concepts

Connect the gap to the [bias–variance tradeoff](/topic/bias-variance-article). If both scores stay low, explore a wider range of model settings with [hyperparameter search](/topic/hyperparameter-search-article).
`;export{e as default};
