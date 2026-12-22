const e=`---
id: svr-article
title: "Support Vector Regression"
description: How close does a prediction need to be? Give a train arrival forecast a five-minute tolerance.
searchDescription: "How late can a train arrive before the prediction incurs a penalty? Change the error and trace the epsilon-insensitive loss in support vector regression."
heroImage: /images/lessons/svr.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - svm
timeline:
  - year: 1995
    title: Soft margins
    description: Cortes and Vapnik
  - year: 1997
    title: Support vector regression
    description: Drucker and colleagues
---

# Support Vector Regression

## Prerequisites

[Support Vector Machines](/topic/svm-article) · [Loss Functions](/topic/loss-functions-article)

## Evolution

### 1995: Soft margins

Soft margins let a classifier pay for points inside its margin. In regression, the allowance surrounds a numerical prediction.

### 1997: Support vector regression

Support vector regression combined a flatness penalty with a tolerance around a prediction function.

## Intuition

\`\`\`learninglab
{"kind":"tube"}
\`\`\`

### A forecast with some room

Suppose the train arrives three minutes early. The prediction is close enough for your five-minute tolerance. Move the error to eight minutes late. Only three minutes exceed the allowance.

Draw that allowance above and below every prediction. The result is a tube of width $2\\varepsilon$. Points strictly inside the tube contribute no loss.

Imagine a timetable app that promises accuracy within five minutes. A four-minute miss costs nothing under this rule. An eight-minute miss contributes three minutes of excess error. Compare that with [mean absolute error](/topic/regression-metrics-article), which counts all eight.

## Mathematics

\`\`\`learninglab
{"kind":"tolerance"}
\`\`\`

### Add the excess errors

The three absolute errors in the chart are 3, 8 and 6. With $\\varepsilon=5$ their losses are 0, 3 and 1. The total is 4.

$$L_\\varepsilon(y,f)=\\max(0,|y-f|-\\varepsilon)$$

For a linear score $f(x)=w^T x+b$, training minimizes

$$\\tfrac12\\|w\\|^2+C\\sum_i L_\\varepsilon(y_i,f(x_i)).$$

The first term favors a flatter line. C sets the cost of exceeding the tube. Points on or beyond the edges can become support vectors. A kernel lets the tube follow a curved function.

### What does one unit of tolerance buy?

At epsilon 5 the three absolute errors of 3, 8 and 6 cost 0, 3 and 1. Increase epsilon to 6. They now cost 0, 2 and 0. One extra unit of tolerance saves two units of total loss.

Below 3 all three observations lie outside the tube. Each extra unit then saves three units of loss. Above 8 there is no remaining saving for this fixed fit.

During training, C multiplies these losses. If a steeper fit adds 1 to the weight penalty and saves 2 in total loss, it wins when 2C exceeds 1. Refitting can change which observations determine the tube.

## In Practice

### Choose a meaningful tolerance

Set epsilon in the target’s units. If you standardize the target, convert the tolerance too. A tolerance of five minutes becomes 5 divided by the training [standard deviation](/topic/mean-variance-article).

Scale input features inside the pipeline. Compare C, epsilon and gamma on validation data. Track the fraction of errors within tolerance as well as the mean absolute error.

An RBF model may rely on many support vectors. Measure inference time and check predictions outside the training range.

### Translate a tolerance into original units

Suppose training targets have standard deviation 20 minutes. A standardized epsilon of 0.2 then means four minutes. Convert predictions back before computing service-level errors or comparing them with an unscaled baseline.

## Implementation

### Count support vectors

\`\`\`python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
rng = np.random.default_rng(7)
X = rng.uniform(0, 10, (160, 1))
y = 30 + 8*np.sin(X[:, 0]) + rng.normal(0, 2, 160)
for eps in (1, 3, 5):
    model = make_pipeline(StandardScaler(), SVR(C=15, epsilon=eps))
    model.fit(X[:120], y[:120])
    errors = abs(y[120:] - model.predict(X[120:]))
    print(eps, len(model[-1].support_), errors.mean(), (errors <= 5).mean())
\`\`\`

The evaluation tolerance stays at five minutes even as the training tube changes. That keeps the comparison fair.

## Test Yourself

\`\`\`quiz
{
  "id": "svr-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "svr-0",
      "type": "multiple-choice",
      "question": "At error −8 and tolerance 5, what is the loss?",
      "options": [
        "3",
        "8",
        "0"
      ],
      "correctAnswer": 0,
      "explanation": "Take the absolute error and subtract five."
    },
    {
      "id": "svr-1",
      "type": "multiple-choice",
      "question": "What is the full tube width at epsilon 5?",
      "options": [
        "5",
        "10",
        "25"
      ],
      "correctAnswer": 1,
      "explanation": "The tube extends five units on either side."
    },
    {
      "id": "svr-2",
      "type": "multiple-choice",
      "question": "What does C control?",
      "options": [
        "The number of examples",
        "The number of features",
        "The price of exceeding the tube"
      ],
      "correctAnswer": 2,
      "explanation": "Each unit of excess error contributes C to the objective."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Decide how much error matters. Fit a function that stays flat while limiting excess errors. Compare models using a fixed evaluation rule.

## Glossary

- **Epsilon**. The error allowance on each side of a prediction.
- **Support vector**. A training row with a nonzero contribution to the fitted kernel prediction.

## References

[Scikit-learn guide to Support Vector Regression](https://scikit-learn.org/stable/modules/svm.html)

## Related Concepts

Compare the tolerance band with the classification margin in [SVM](/topic/svm-article). Try [Huber loss](/topic/robust-regression-article) when small errors should still count.
`;export{e as default};
