const e=`---
id: gradient-boosting-article
title: "Gradient Boosting"
description: Watch a small tree correct the errors left by earlier trees. Change how much of each correction you keep.
searchDescription: "Watch small decision trees correct earlier prediction errors. Adjust the learning rate and follow the contribution of each tree to the final prediction."
heroImage: /images/lessons/gradient-boosting.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - ensemble
timeline:
  - year: 1997
    title: AdaBoost
    description: Freund and Schapire
  - year: 2001
    title: Gradient boosting
    description: Jerome Friedman
---

# Gradient Boosting

## Prerequisites

[Decision Trees](/topic/tree-based-methods-article) · [Gradient Descent](/topic/gradient-descent-article)

## Evolution

### 1997: AdaBoost

AdaBoost emphasized observations missed by earlier classifiers. Each new learner depended on the current ensemble.

### 2001: Gradient boosting

Friedman described boosting as a search over functions. The loss tells each new learner which corrections to fit.

## Intuition

\`\`\`learninglab
{"kind":"stumps"}
\`\`\`

### Start with one number

Six observations have values 2, 3, 2, 6, 8 and 9. Their mean is 5. Before we train a tree, every prediction is 5.

Increase Stumps to 1. The dashed line separates the first three points from the last three. A stump is a tree with one split. It gives the points on each side the same correction.

Try five stumps. Watch the vertical gaps. Each new tree fits the gaps left by the current prediction.

## Mathematics

\`\`\`learninglab
{"kind":"shrink"}
\`\`\`

### Fit the first correction

Subtract 5 from each observation. The residuals are $-3,-2,-3,1,3,4$. Their means on the two sides are $-8/3$ and $8/3$.

With a learning rate of 0.5, the first three predictions become $5-4/3=3.667$. The last three become $5+4/3=6.333$.

$$F_t(x)=F_{t-1}(x)+\\eta h_t(x)$$

Here $h_t$ is a tree fitted to the negative loss gradient. With loss $\\tfrac12(y-F)^2$, the derivative with respect to the prediction is $F-y$. Its negative is the residual. Other losses give other correction targets.

### Why fitting a residual is a descent step

Consider a prediction of 5 for a target of 2. With half squared loss the slope with respect to the prediction is 5−2 = 3. Its negative is the residual −3.

A tree cannot usually give every row a separate answer. Within a leaf it fits one constant to the negative gradients. For the first three rows the mean of −3, −2 and −3 is −8/3.

With absolute loss the negative gradient away from a perfect prediction gives only the sign of the residual. A separate line search in each leaf can choose the median residual. Changing the loss changes what a useful correction looks like.

## In Practice

### How many trees?

Plot training and validation loss after each stage. Keep the stage with the lowest validation loss. A smaller learning rate usually needs more stages.

Shallow trees capture simple corrections. Deeper ones can learn interactions and fit noise. Compare against a forest on the same split. A forest trains independent trees. Boosting needs the current predictions before it can train the next tree.

For classification, use a classification loss and track log loss or the metric that drives your decision.

### Inspect a learning-rate trade-off

Compare fifty trees at rate 0.1 with ten at 0.5. Both schedules have the same sum of learning rates. Their later trees still see different errors, so compare the entire validation trajectory before deciding which schedule to use.

For a concrete leaf calculation, follow the [six-shop forecast in XGBoost](/topic/xgboost-article) and change the penalty on the correction.

## Implementation

### Check each round

\`\`\`python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
X = np.arange(1, 7)[:, None]
y = np.array([2, 3, 2, 6, 8, 9])
model = GradientBoostingRegressor(n_estimators=5, max_depth=1,
                                  learning_rate=0.5, random_state=0).fit(X, y)
for i, pred in enumerate(model.staged_predict(X), 1):
    print(i, pred.round(3), "training MSE", np.mean((pred-y)**2))
\`\`\`

The first split has the same correction as the plot. When later cuts tie, implementations may take different paths.

## Test Yourself

\`\`\`quiz
{
  "id": "gradient-boosting-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "gradient-boosting-0",
      "type": "multiple-choice",
      "question": "What is the initial constant under squared error here?",
      "options": [
        "2",
        "9",
        "5"
      ],
      "correctAnswer": 2,
      "explanation": "The mean minimizes the sum of squared errors for a constant prediction. The six values sum to 30, giving 30 ÷ 6 = 5."
    },
    {
      "id": "gradient-boosting-1",
      "type": "multiple-choice",
      "question": "What does the first regression stump fit?",
      "options": [
        "Residuals",
        "Row numbers",
        "Random labels"
      ],
      "correctAnswer": 0,
      "explanation": "The negative gradient of half squared error is the residual."
    },
    {
      "id": "gradient-boosting-2",
      "type": "multiple-choice",
      "question": "Validation loss begins to rise as training loss falls. What should you check?",
      "options": [
        "Only a larger tree count",
        "An earlier stage",
        "The test labels at each step"
      ],
      "correctAnswer": 1,
      "explanation": "Use validation loss to select a stopping point."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Start with a constant. Fit a tree to the remaining error signal. Scale its prediction and add it to the model. Choose the number of stages on validation data.

## Glossary

- **Stump**. A tree with one split.
- **Residual**. An observed value minus its current prediction.
- **Shrinkage**. Multiplying a correction by a learning rate.

## References

[Scikit-learn guide to Gradient Boosting](https://scikit-learn.org/stable/modules/ensemble.html)

## Related Concepts

See how [AdaBoost](/topic/adaboost-article) changes example weights and how [XGBoost](/topic/xgboost-article) uses gradients and curvature to calculate each leaf’s correction.
`;export{e as default};
