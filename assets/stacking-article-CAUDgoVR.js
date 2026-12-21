const e=`---
id: stacking-article
title: "Stacking with Out-of-Fold Predictions"
description: "How does a second model learn to combine two forecasts?"
searchDescription: "Combine a tree and a linear forecast for shop orders. Adjust their weights and see how out-of-fold predictions let a second model learn the combination."
heroImage: /images/lessons/stacking.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - ensembles
timeline:
  - year: 1992
    title: Stacked generalization
    description: David Wolpert
  - year: 1996
    title: Stacked regressions
    description: Leo Breiman
---

# Stacking with Out-of-Fold Predictions

## Prerequisites

[Cross-Validation](/topic/cross-validation-article)

## Evolution

### 1992: Stacked generalization

Wolpert proposed learning how to combine predictors from the way they generalize to held-out examples. Their predictions become the inputs for another learner.

### 1996: Stacked regressions

Breiman studied regression combinations learned from cross-validated predictions using nonnegative coefficients. The weights could favor different predictors according to their measured performance.

[Leo Breiman](https://statistics.berkeley.edu/tech-reports/367)

## Intuition

A linear model follows the trend in orders. A tree handles holiday peaks. Instead of fixing their weights in advance, learn how their predictions relate to actual sales on days neither model trained on.

\`\`\`learninglab
{"kind":"experiment","scene":"stacking","control":"Tree weight","output":"Combined orders","labels":["Tree contribution","Linear contribution"],"rows":[[0,0,50,50],[0.1,8,45,53],[0.2,16,40,56],[0.3,24,35,59],[0.4,32,30,62],[0.5,40,25,65],[0.6,48,20,68],[0.7,56,15.0,71],[0.8,64,10.0,74],[0.9,72,5.0,77],[1,80,0,80]]}
\`\`\`

### How does a second model learn to combine two forecasts?

A tree predicts 80 orders. A linear model predicts 50. Move the tree weight in a constrained second model trained on predictions for unseen rows.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Tree weight","output":"Combined orders","rows":[[0,50],[0.1,53],[0.2,56],[0.3,59],[0.4,62],[0.5,65],[0.6,68],[0.7,71],[0.8,74],[0.9,77],[1,80]],"calculation":"Combined orders = 50 + 30 × {x} = {y}."}
\`\`\`

### Where do the training columns come from?

Split historical rows into four folds. Hold one fold aside and fit both models on the other three. Write their forecasts into two new columns for the held-out rows.

Repeat until every row has two predictions. Train a final model using these columns and the original targets. For future days the base models can be refitted on all the historical rows.

In the constrained example a forecast of 68 requires 50 + 30w = 68, so the tree weight is 0.6. A learned stack can also use an intercept or weights that do not add to one.

Each input to g is a prediction from one of the m models. The example chooses a linear g. A classifier can instead learn how to combine vectors of class probabilities.

$$\\hat y=g(\\hat y_1,\\ldots,\\hat y_m)$$

## In Practice

### Stacking in practice

Refit base estimators on all training rows for deployment. Evaluate the entire stack on a separate [test set](/topic/training-test-data-article). Compare with equal weights.

### Where it can go wrong

If a tree predicts rows it memorized, the second model may learn to trust it almost completely. Out-of-fold predictions expose its real errors.

## Implementation

### Reproduce the chart

The input is **tree weight**. Each line prints the input, the measurements (Tree contribution, Linear contribution) and the result (combined orders).

\`\`\`python
def experiment(x):
    bars = [80 * x, 50 * (1 - x)]
    result = sum(bars)
    return bars, result

for x in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The fitted classifier uses out-of-fold predictions internally. Compare it with each individual model on the same test rows. A stack adds another training stage and may give little benefit when the models agree on every difficult case.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
members = [("linear", LogisticRegression(max_iter=500)),
           ("tree", DecisionTreeClassifier(max_depth=3, random_state=42))]
model = StackingClassifier(members, cv=4).fit(X, y)
print("Test accuracy", model.score(test, truth))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "stacking-quiz",
  "title": "Stacking · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "stacking-1",
      "type": "multiple-choice",
      "question": "Who should predict a row used to train the meta-model?",
      "options": [
        "A tree fitted on that row",
        "Base models trained without that row"
      ],
      "correctAnswer": 1,
      "explanation": "The second model needs realistic prediction errors."
    },
    {
      "id": "stacking-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Tree weight” to 0.5. Which value do you get for “Combined orders” (rounded)?",
      "options": [
        "65",
        "50"
      ],
      "correctAnswer": 0,
      "explanation": "At 0.5 the calculation gives 65. The bars read tree contribution = 40, linear contribution = 25."
    },
    {
      "id": "stacking-case",
      "type": "multiple-choice",
      "question": "Which forecast belongs in the stacker’s training row?",
      "options": [
        "One made while the row was held out",
        "One from a tree fitted to that same row"
      ],
      "correctAnswer": 0,
      "explanation": "Out-of-fold predictions represent performance on unseen observations."
    }
  ]
}
\`\`\`

## Summary

A stacking model learns how much to trust each base model. Every training prediction it sees should come from a fit that excluded that row.

## Glossary

- **Meta-model** — A model whose inputs are predictions from other models.

## References

[scikit-learn.org · Stacking with Out-of-Fold Predictions](https://scikit-learn.org/stable/modules/ensemble.html)

## Related Concepts

Use [cross-validation](/topic/cross-validation-article) to construct the training rows for the second model. Compare learned weights with the fixed rules in [voting ensembles](/topic/voting-article).
`;export{e as default};
