const e=`---
id: polynomial-regression-article
title: "Polynomial Regression"
description: Fit a bend in a line by adding a column. How much does the new column change the error?
searchDescription: "Add a squared feature to a straight-line model and watch the fit bend. Measure the change in error and reproduce polynomial regression in Python."
heroImage: /images/lessons/polynomial-regression.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - preprocessing
timeline:
  - year: 1805
    title: Least squares
    description: Adrien-Marie Legendre
  - year: 1970
    title: Stabilizing the weights
    description: Hoerl and Kennard
---

# Polynomial Regression

## Prerequisites

[Linear Regression](/topic/linear-regression-article)

## Evolution

### 1805: Least squares

Least squares can fit coefficients for any fixed set of input columns. One column can be the square of another.

### 1970: Stabilizing the weights

Ridge regression helps when several powers of the same input produce strongly related columns.

## Intuition

\`\`\`learninglab
{"kind":"bend"}
\`\`\`

### What changes when x doubles?

Read the predictions at 1 and 2. They rise from 2 to 5. At −2 the prediction is also 5. A single straight line cannot go down to the center and rise again.

Add a column containing $x^2$. A linear regression on that column can fit this particular curve. With an additional x column, the lowest point can move away from zero.

## Mathematics

\`\`\`learninglab
{"kind":"curvature"}
\`\`\`

### Fit the bend by hand

For inputs −2, −1, 0, 1 and 2, the observations are 5, 2, 1, 2 and 5. Fix the intercept at 1. Try a model $1+cx^2$.

The errors are $(1-c)x^2$. Square and sum them.

$$\\text{SSE}=(1-c)^2(16+1+0+1+16)=34(1-c)^2$$

The minimum is at $c=1$. For a general quadratic we fit $b+w_1 x+w_2 x^2$. Each unknown weight still multiplies a known column. The usual least squares machinery works unchanged.

### Where the extra column comes from

For a quadratic model, the observation x = −2 becomes the row (1,−2,4). The observation x = 2 becomes (1,2,4). Both rows share the squared coordinate and differ in the sign of the linear coordinate.

Subtract their fitted values. Equal observed heights force the linear coefficient to zero for an exact fit. The observation at zero fixes the intercept at one. The value at two then gives 1 + 4c = 5.

The solution c = 1 predicts 10 at x = 3. A higher-degree model can agree on all five training points and disagree at three. Adding any multiple of x(x²−1)(x²−4) preserves the five observed values.

## In Practice

### Where a high degree hurts

Try predicting outside the training interval. A high power can produce extreme values there. Choose the degree on validation data and inspect the edges of the fitted curve.

With several features, a degree-two expansion includes interactions such as $x_1x_2$. Count the expanded columns before trying a high degree. Scale them before a ridge penalty.

### Test the edge of the range

Hold out the largest input values and compare the prediction there with an ordinary shuffled split. If large powers overwhelm the solver, center and scale the original column before constructing the powers.

## Implementation

### Inspect the expanded table

\`\`\`python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
X = np.arange(-2, 3)[:, None]
y = [5, 2, 1, 2, 5]
for degree in (1, 2, 4):
    model = make_pipeline(PolynomialFeatures(degree, include_bias=False),
                          LinearRegression()).fit(X, y)
    print(model[0].get_feature_names_out())
    print(model[1].coef_.round(3), model.predict([[3]]))
\`\`\`

Change the last observation to 6. Compare the predictions at 3 again.

## Test Yourself

\`\`\`quiz
{
  "id": "polynomial-regression-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "polynomial-regression-0",
      "type": "multiple-choice",
      "question": "At x = −2, what does 1 + x² predict?",
      "options": [
        "5",
        "−3",
        "3"
      ],
      "correctAnswer": 0,
      "explanation": "Squaring −2 gives 4 because both factors are negative. Add the intercept of 1 to get 5."
    },
    {
      "id": "polynomial-regression-1",
      "type": "multiple-choice",
      "question": "What is the fixed-intercept squared error at c = 0?",
      "options": [
        "0",
        "34",
        "5"
      ],
      "correctAnswer": 1,
      "explanation": "The squared residuals are 16, 1, 0, 1 and 16."
    },
    {
      "id": "polynomial-regression-2",
      "type": "multiple-choice",
      "question": "Where should you choose the degree?",
      "options": [
        "On final test labels",
        "From the largest coefficient",
        "On validation folds"
      ],
      "correctAnswer": 2,
      "explanation": "The degree controls flexibility and should be selected on unseen rows."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Build powers and interactions, then fit the coefficients. Check the predicted shape beyond the observed range.

## Glossary

- **Degree**. The largest total power in a polynomial.
- **Interaction**. A term formed by multiplying different inputs.
- **Extrapolation**. Predicting beyond the training range.

## References

[Scikit-learn guide to Polynomial Regression](https://scikit-learn.org/stable/modules/preprocessing.html)

## Related Concepts

Compare the fit against [linear regression](/topic/linear-regression-article) on the same points in the [playground](/compare). Check for [overfitting](/topic/overfitting-article) before raising the degree.
`;export{e as default};
