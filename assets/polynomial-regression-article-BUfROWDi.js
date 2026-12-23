const e=`---
id: polynomial-regression-article
title: "Polynomial Regression"
description: "An extra kilometre adds four minutes near the bakery and ten minutes near the far end of town. How should the dispatcher estimate the next trip?"
searchDescription: "Fit linear and quadratic models to delivery times. Calculate squared errors, compare validation results and explore extrapolation in Python."
heroImage: /images/lessons/polynomial-regression.svg
duration: 25
difficulty: intermediate
tags:
  - machine-learning
  - supervised-learning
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

A square is a number multiplied by itself. We will build the extra column of the model by hand.

## Evolution

### 1805: Least squares

Least squares can fit coefficients for any fixed set of input columns. One column can be the square of another.

### 1970: Stabilizing the weights

Ridge regression helps when several powers of the same input produce strongly related columns.

## Intuition

### Introduction

A bakery is deciding whether to accept orders six kilometres away. The dispatcher has times for five trial runs along the same road. The driver started at the bakery each time.

| Distance in km | Travel time in minutes | Extra time since the previous distance |
| ---: | ---: | ---: |
| 1 | 7 | — |
| 2 | 11 | 4 |
| 3 | 17 | 6 |
| 4 | 25 | 8 |
| 5 | 35 | 10 |

The driver spends four extra minutes getting from the first distance to the second. The last kilometre adds ten minutes. A straight line has to use the same increase for every kilometre.

### Linear fit

At setting zero, the line in the chart adds seven minutes per kilometre. Compare the estimate with the dots at the first, middle and last distances. Each orange segment is a miss.

\`\`\`learninglab
{"kind": "evaluation", "scene": "polynomial", "mode": "distance", "title": "Distance and travel time", "reading": "The fitted line predicts 5, 12, 19, 26 and 33 minutes. It underestimates both ends and overestimates the middle. At six kilometres the line predicts 40 minutes."}
\`\`\`

The first and last dots sit above the line. The middle three sit below it. The errors have an order. The dispatcher wonders whether the model needs a way to change the time it adds per kilometre.

Move the bend setting from zero to four. The two ends rise and the middle drops. The fitted curve now passes through all five dots. The estimate for a six-kilometre trip has changed too.

The trips are illustrative. A real curve might reflect traffic lights, a steep section or the time of day. The recorded distances alone cannot tell us the cause.

## Mathematics

### Squared features

Write the distance as $x$. Create a column by multiplying every distance by itself.

| Distance $x$ | Square $x^2$ | Minutes |
| ---: | ---: | ---: |
| 1 | 1 | 7 |
| 2 | 4 | 11 |
| 3 | 9 | 17 |
| 4 | 16 | 25 |
| 5 | 25 | 35 |

The first column increases by one each time. The second increases by three, five, seven and nine. Add those increases together and we recover the four, six, eight and ten minutes from the delivery log.

An intercept of five puts the first prediction at $5+1+1=7$. The fitted rule is

$$\\hat y=5+x+x^2.$$

The intercept gives the rule’s value at zero. The log starts at one kilometre. We have no direct evidence that a collection at the bakery takes five minutes.

### Quadratic coefficients

The general quadratic is $\\hat y=b+w_1x+w_2x^2$. The unknown numbers multiply known columns. This makes the model linear in its coefficients even though the plotted line bends with distance.

For this small table we can find the weights without a solver. The change from $x$ to $x+1$ is

$$\\hat y(x+1)-\\hat y(x)=w_1+w_2(2x+1).$$

Successive increases differ by $2w_2$. In the log they differ by two minutes, so $w_2=1$. The first increase gives $4=w_1+3$, hence $w_1=1$. The first observation supplies $b=7-1-1=5$.

Real timings rarely line up exactly. A least-squares fit chooses the coefficients that minimise the sum of squared differences between observed and estimated times.

### Least squares

The animation measures position relative to the middle distance. Put $z=x-3$. The five positions become $-2,-1,0,1,2$. Their average is zero and their squared values average two.

The fitted straight line is $19+7z$. The mean duration is 19. The slope comes from $\\sum z_i(y_i-19)/\\sum z_i^2=70/10=7$.

The slider adds a bend term. Subtracting two from $z^2$ keeps the mean prediction fixed at 19. Each slider step adds 0.25 to the coefficient $c$.

$$\\hat y=19+7z+c(z^2-2)$$

\`\`\`learninglab
{"kind": "evaluation", "scene": "polynomial", "mode": "fit", "title": "Curvature and squared error", "reading": "Setting four gives c = 1 and zero training error. Setting two gives c = 0.5 and a squared error total of 3.5. Setting six gives c = 1.5 and the same total of 3.5."}
\`\`\`

At $c=0$ the five actual times minus the predictions are $2,-1,-2,-1,2$. These are precisely the entries in the new column $z^2-2$. The bend accounts for a fraction $c$ of each miss.

$$\\mathrm{SSE}=(1-c)^2(4+1+4+1+4)=14(1-c)^2$$

At $c=1$ the error is zero. Substituting $z=x-3$ into the fitted equation gives $5+x+x^2$ again. We have described the same curve with a different origin.

## In Practice

### Extrapolation

The bakery wants a prediction at six kilometres. The line gives 40 minutes and the quadratic gives 47. Both have moved past the last observed point. Prediction outside the range of observed distances is called **extrapolation**.

The dispatcher tries a more flexible rule. Take the fitted quadratic and add the following term with an adjustable coefficient $k$.

$$\\frac{k}{20}(x-1)(x-2)(x-3)(x-4)(x-5)$$

At every observed distance, one factor is zero. The extra term leaves all five predictions unchanged. At six the product is $5\\times4\\times3\\times2\\times1=120$, so the extra term becomes $6k$.

\`\`\`learninglab
{"kind": "evaluation", "scene": "polynomial", "mode": "outside", "title": "Predictions beyond the data", "reading": "Curve numbers zero, one and two use k equal to −1, 0 and 1. They predict 41, 47 and 53 minutes at six kilometres. Every curve fits the five training times exactly."}
\`\`\`

All three curves tie on the training trips. The bakery cannot settle the delivery promise by looking at those errors again. A trial run at the new distance would be more informative.

### Validation at the boundary

Before the new route is available, pretend the five-kilometre trip has yet to happen. Fit the line and the quadratic on the first four distances. Predict the fifth and compare with 35.

The fitted line gives 30 minutes. The quadratic gives 35. This is one useful check on the direction of travel. It provides little evidence about performance at much greater distances or during a festival.

A random split can leave the test distances surrounded by training distances. That measures interpolation. When the business plans to expand the delivery radius, include checks near and beyond the training boundary.

### Feature interactions

Suppose $r$ records rainfall. A degree-two expansion of distance and rain can include $x$, $r$, $x^2$, $xr$ and $r^2$. The product allows the effect of distance to depend on rainfall.

Every new column needs data to support it. Large powers can also put columns on very different scales. Centre or scale the inputs within each training fold. Compare a small set of degrees before adding further interactions.

## Implementation

### Polynomial features in Python

Run these blocks in order. We use a column of distances. The transformer adds powers. The regression step supplies the intercept, so we leave the constant column out of the transformer.

\`\`\`python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

X = np.arange(1, 6).reshape(-1, 1)
y = np.array([7, 11, 17, 25, 35])
print(PolynomialFeatures(2, include_bias=False).fit_transform(X))

def planner(degree):
    return make_pipeline(PolynomialFeatures(degree, include_bias=False),
                         LinearRegression())
\`\`\`

### Model comparison

For the rehearsal, fit the entire pipeline on the first four rows only. Refit on all five before asking about kilometre six.

\`\`\`python
for degree in [1, 2]:
    model = planner(degree).fit(X[:4], y[:4])
    print("At five", model.predict([[5]]).round(3))
    model.fit(X, y)
    print("Training SSE", round(sum((y-model.predict(X))**2), 5))
    print("At six", model.predict([[6]]).round(3))

print(model[-1].intercept_, model[-1].coef_)
\`\`\`

The fitted intercept is approximately five. The two coefficients are both one, up to floating-point rounding.

### Higher-degree terms

The final calculation constructs three curves directly. Each must pass through the original five points.

\`\`\`python
from math import prod

def alternative(x, k):
    return 5 + x + x*x + k*prod(x-i for i in range(1, 6))/20

for k in [-1, 0, 1]:
    assert [alternative(x, k) for x in range(1, 6)] == y.tolist()
    print(k, alternative(6, k), alternative(7, k))
\`\`\`

At seven kilometres the extra term has grown to $36k$. A small change in the fitted rule can have a large consequence outside the observed region.

## Test Yourself

\`\`\`quiz
{
  "id": "polynomial-regression-quiz",
  "title": "Polynomial Regression",
  "passingScore": 75,
  "questions": [
    {
      "id": "polynomial-regression-1",
      "type": "multiple-choice",
      "question": "How much longer is the five-kilometre trip than the four-kilometre trip?",
      "options": [
        "Seven minutes",
        "Ten minutes",
        "Four minutes"
      ],
      "correctAnswer": 1,
      "explanation": "Subtract 25 from 35."
    },
    {
      "id": "polynomial-regression-2",
      "type": "multiple-choice",
      "question": "Which feature lets the increase per kilometre change in the quadratic?",
      "options": [
        "Squared distance",
        "A constant",
        "The row number alone"
      ],
      "correctAnswer": 0,
      "explanation": "The squared column has changing increments."
    },
    {
      "id": "polynomial-regression-3",
      "type": "multiple-choice",
      "question": "Why can least squares fit this curve?",
      "options": [
        "The curve is horizontal",
        "The response is squared",
        "The coefficients multiply known columns"
      ],
      "correctAnswer": 2,
      "explanation": "The weights enter linearly."
    },
    {
      "id": "polynomial-regression-4",
      "type": "multiple-choice",
      "question": "What is the prediction at three kilometres with c equal to one?",
      "options": [
        "19 minutes",
        "17 minutes",
        "21 minutes"
      ],
      "correctAnswer": 1,
      "explanation": "The middle position has z equal to zero, so the bend contributes minus two."
    },
    {
      "id": "polynomial-regression-5",
      "type": "multiple-choice",
      "question": "What is the training SSE at c equal to zero?",
      "options": [
        "14",
        "Zero",
        "Seven"
      ],
      "correctAnswer": 0,
      "explanation": "The squared misses add to 4 + 1 + 4 + 1 + 4."
    },
    {
      "id": "polynomial-regression-6",
      "type": "multiple-choice",
      "question": "Why does the fifth-degree term vanish at the observed distances?",
      "options": [
        "Its coefficient must be zero",
        "The data are centred",
        "A factor is zero at each distance"
      ],
      "correctAnswer": 2,
      "explanation": "Each observed distance appears as a root."
    },
    {
      "id": "polynomial-regression-7",
      "type": "multiple-choice",
      "question": "How many minutes does the original quadratic predict at six kilometres?",
      "options": [
        "40",
        "47",
        "53"
      ],
      "correctAnswer": 1,
      "explanation": "Add 5, 6 and 36."
    },
    {
      "id": "polynomial-regression-8",
      "type": "multiple-choice",
      "question": "Which rehearsal best matches expansion beyond the current routes?",
      "options": [
        "Hold out the longest distance",
        "Test the first row used to train",
        "Compare only training errors"
      ],
      "correctAnswer": 0,
      "explanation": "The longest held-out trip lies beyond the training range."
    }
  ]
}
\`\`\`

## Summary

A squared distance column lets the estimated time change by a different amount for each kilometre. The model still fits coefficients by least squares. Test the curve where the next prediction will be used.

## Glossary

- **Degree** is the largest power in a one-feature polynomial.
- **Interaction** is a product of features that lets their effects depend on each other.
- **Interpolation** predicts within the observed input range.
- **Extrapolation** predicts beyond it.

## References

- [Polynomial feature expansion](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html)

## Related Concepts

Compare the fit with [linear regression](/topic/linear-regression-article) and inspect [overfitting](/topic/overfitting-article) when the training sample is small.
`;export{e as default};
