const e=`---
id: regularized-regression-article
title: "Ridge, Lasso and Elastic Net"
description: Fit the same line three ways. Which penalty can remove a feature completely?
searchDescription: "Fit one line with ridge, lasso and elastic net. Increase the penalty and see why lasso can set a coefficient to zero while ridge shrinks it gradually."
heroImage: /images/lessons/regularized-regression.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - linear_model
timeline:
  - year: 1970
    title: Ridge regression
    description: Hoerl and Kennard
  - year: 1996
    title: Lasso
    description: Robert Tibshirani
  - year: 2005
    title: Elastic net
    description: Zou and Hastie
---

# Ridge, Lasso and Elastic Net

## Prerequisites

[Linear Regression](/topic/linear-regression-article) · [Regularization](/topic/regularization-article)

## Evolution

### 1970: Ridge regression

A squared penalty stabilized least squares when predictors carried similar information.

### 1996: Lasso

An absolute-value penalty allowed fitted coefficients to reach zero.

### 2005: Elastic net

A combination of the two penalties encouraged correlated variables to contribute together while still permitting selection.

## Intuition

\`\`\`learninglab
{"kind":"lasso"}
\`\`\`

### Look for a zero weight

The five observations in [Linear Regression](/topic/linear-regression-article) give an unpenalized slope of 0.6. Move the lasso penalty from 0 to 6. At 6 the slope reaches zero. Increasing the penalty keeps it there.

For ridge, the slope on these rows is $6/(10+\\lambda)$. At 6 it is still 0.375. If the cost of collecting a feature matters, a zero coefficient can be useful.

## Mathematics

\`\`\`learninglab
{"kind":"elastic"}
\`\`\`

### Mix the penalties

Center the data. The sum of input squares is 10 and the sum of input-output products is 6. Write the objective with half the **sum** of squared errors.

$$J=\\tfrac12\\sum_i(y_i-wx_i)^2+\\lambda r|w|+\\tfrac{\\lambda(1-r)}2w^2$$

For a positive weight the derivative is $10w-6+\\lambda r+\\lambda(1-r)w$. Set it to zero. Here the correlation is positive, so the solution stops at zero.

$$w=\\frac{\\max(0,6-\\lambda r)}{10+\\lambda(1-r)}$$

Set $\\lambda=8$ and $r=0.5$. The slope is $2/14$. At $r=0.75$ the numerator reaches zero. With a negative input-output product the same threshold acts on its magnitude and we restore the sign.

### When does a coefficient become exactly zero?

Use the centered example with a cross product of 6. With a pure absolute penalty, a tiny move to the right of zero has slope −6 + λ. A move evaluated just to the left has slope −6 − λ.

At λ = 6 the right slope reaches zero while the left slope remains negative. The corner at zero is now a minimum. Larger penalties hold the coefficient there.

For a half-and-half mixture the absolute term contributes only half of λ. The threshold moves to 12. The squared term shrinks nonzero weights but its slope at zero is zero.

## In Practice

### Choose a penalty

Ridge is useful when many inputs contribute a little. Lasso can remove columns. Elastic net helps when groups of predictors are strongly related.

Standardize the features inside each training fold before comparing penalties. Tune both the overall strength and the L1 share. Compare with an unpenalized model. Check which columns remain when the split changes.

### Read the path across penalties

Fit a sequence of penalties on the same folds. Track validation error and the number of nonzero weights together. When several settings perform similarly, test whether the smaller model keeps selecting the same columns on resampled rows.

## Implementation

### Match the normalization

Scikit-learn’s Lasso and ElasticNet divide the squared-error term by the sample size. For our five rows, use alpha equal to λ divided by five. Ridge uses a sum.

\`\`\`python
import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet
X = np.arange(1, 6)[:, None]
y = [2, 4, 5, 4, 5]
for model in [Ridge(alpha=8), Lasso(alpha=8/5),
              ElasticNet(alpha=8/5, l1_ratio=0.5)]:
    print(model, model.fit(X, y).coef_[0])
\`\`\`

The examples use the original feature units so you can check the slope by hand.

## Test Yourself

\`\`\`quiz
{
  "id": "regularized-regression-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "regularized-regression-0",
      "type": "multiple-choice",
      "question": "At penalty 8 and L1 share 0.5, what is the slope?",
      "options": [
        "6/10",
        "2/14",
        "0"
      ],
      "correctAnswer": 1,
      "explanation": "Subtract four from the numerator and add four to the denominator."
    },
    {
      "id": "regularized-regression-1",
      "type": "multiple-choice",
      "question": "Which endpoint is ridge?",
      "options": [
        "L1 share one",
        "Penalty zero with any share",
        "L1 share zero"
      ],
      "correctAnswer": 2,
      "explanation": "A zero L1 share leaves the squared penalty."
    },
    {
      "id": "regularized-regression-2",
      "type": "multiple-choice",
      "question": "Why scale before comparing coefficients?",
      "options": [
        "Feature units affect the penalty",
        "It guarantees every coefficient is positive",
        "It removes all label noise"
      ],
      "correctAnswer": 0,
      "explanation": "Expressing the same distance in different units changes the required weight."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Ridge shrinks weights through a squared penalty. Lasso can remove features. Elastic net interpolates between the two.

## Glossary

- **L1 penalty**. A cost proportional to absolute weight.
- **L2 penalty**. A cost proportional to squared weight.
- **L1 share**. The fraction of the combined penalty assigned to the absolute term.

## References

[Scikit-learn guide to Ridge, Lasso and Elastic Net](https://scikit-learn.org/stable/modules/linear_model.html)

## Related Concepts

Connect a zero coefficient to [feature selection](/topic/feature-selection-article). Check [feature scaling](/topic/feature-scaling-article) before comparing how strongly the penalty affects different columns.
`;export{e as default};
