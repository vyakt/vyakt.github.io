const e=`---
id: gradient-boosting-article
title: "Gradient Boosting"
description: "How does each new tree correct the errors left by earlier trees?"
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

### Introduction

A bakery supplies six shops in a simulated sales trial. In order of increasing foot traffic, they sold 2, 3, 2, 6, 8 and 9 loaves. The planner needs a forecast for each shop. A flat forecast of five loaves gets the total exactly right. It leaves the first three shops with leftovers and the last three short.

### A Single Cut

The planner knows each shop’s usual foot traffic before baking starts. Yesterday’s sales become available after closing. Assume each shop had enough stock to serve every customer. Otherwise sales put a lower bound on demand at shops that sold out.

| Shop in traffic order | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Loaves sold | 2 | 3 | 2 | 6 | 8 | 9 |
| Sales minus five | −3 | −2 | −3 | +1 | +3 | +4 |

The biggest shortage is at shop 6. Isolating it would fix that shop at once. Try a cut after shop 5, then compare it with a cut after shop 3.

\`\`\`learninglab
{"kind":"trial-bakery"}
\`\`\`

Separating shop 6 saves 19.2 units of squared error. Separating the quiet shops from the busy ones saves 42.67 across the chain. A tree with one split, called a **stump**, can help several shops at once.

Add the special order. Shop 6 now sells 21 loaves and the starting mean rises to seven. The best cut moves after shop 5. Even shop 5 gets a different forecast, although its sales stayed at eight. The planner needs to know whether that order will recur.

### Residuals

Teal dots show sales. Orange lines show forecasts. With zero stumps, every shop starts at five. The first tree splits the shops into two groups.

\`\`\`learninglab
{"kind":"stumps"}
\`\`\`

The first shop sold two loaves against a forecast of five. Its **residual** is −3. The last shop needs four more. A small tree fits these errors and offers one correction per group.

### Learning Rate

At a learning rate of 0.5, the planner takes half of each correction. The next tree starts with the errors that remain. As the gap closes, the best split can move.

This sequence is **gradient boosting**. The trees depend on one another. A [random forest](/topic/random-forests-article) can train its trees independently.

### Following a Shop

At the half step, shop 4 moves from 5 to 6.33. It sold six loaves, so it now needs a small downward correction. Shops 5 and 6 still need more. The next stump can put shop 4 on the quiet side even though the first stump grouped it with the busy shops.

The final forecast keeps both decisions. A new shop follows each tree separately according to its traffic and collects a correction from every tree.

## Mathematics

### Squared Error

The six shops sold 2, 3, 2, 6, 8 and 9 loaves, ordered by foot traffic. Their mean is 5. The first tree splits after shop 3. The curve shows how the size of its update changes mean squared error.

\`\`\`learninglab
{"kind":"shrink"}
\`\`\`

Each residual is sales minus 5. The residuals are $-3,-2,-3,1,3,4$. Their means on the two sides are $-8/3$ and $8/3$.

With a learning rate of 0.5, the first three predictions become $5-4/3=3.667$. The last three become $5+4/3=6.333$.

The new forecast adds a fraction $\\eta$ of the correction to the preceding forecast.

$$F_t(x)=F_{t-1}(x)+\\eta h_t(x)$$

Here $h_t$ is a tree fitted to the negative loss gradient. With loss $\\tfrac12(y-F)^2$, the derivative with respect to the prediction is $F-y$. Its negative is the residual. Other losses give other correction targets.

### Selecting a Cut

Why start at five? For a constant forecast $b$, the sum of squared errors is $\\sum_i(y_i-b)^2$. Its derivative is $2(6b-30)$. The slope vanishes at five and the second derivative is positive. The same argument gives the mean residual as the best correction for each leaf.

Before the first tree the squared errors sum to $9+4+9+1+9+16=48$. For any group of $n$ shops with residual sum $S$, a correction $c$ changes its squared error by

$$\\sum_i(r_i-c)^2-\\sum_i r_i^2=nc^2-2cS.$$

Substituting $c=S/n$ gives a reduction of $S^2/n$. The parent residuals sum to zero here. Add the reductions of both children.

| Cut after shop | Left sum | Right sum | Full reduction |
| --- | --- | --- | --- |
| Shop 1 | −3 | 3 | 10.80 |
| Shop 2 | −5 | 5 | 18.75 |
| Shop 3 | −8 | 8 | 42.67 |
| Shop 4 | −7 | 7 | 36.75 |
| Shop 5 | −4 | 4 | 19.20 |

For the winning cut, the full reduction is $64/3+64/3$. A half step keeps only part of that saving. Substituting $c=\\eta S/n$ gives a reduction factor $2\\eta-\\eta^2$. At $\\eta=0.5$ the factor is 0.75. The remaining squared error is $48-32=16$, so the mean is about 2.667.

### Accumulated Forecast

The half step leaves shop 4 with residual $6-19/3=-1/3$. The next stump groups shops 1–4 together. Their residuals sum to $-13/3$, so their common correction is $-13/12$. Shop 4 now receives

$$5+\\tfrac12(8/3)+\\tfrac12(-13/12)=139/24\\approx5.792.$$

This correction overshoots slightly. A split optimises the whole group. It cannot give each shop its own ideal correction.

### Loss Gradient

Consider a prediction of 5 for a target of 2. With half squared loss the slope with respect to the prediction is 5−2 = 3. Its negative is the residual −3.

A tree cannot usually give every row a separate answer. Within a leaf it fits one constant to the negative gradients. For the first three rows the mean of −3, −2 and −3 is −8/3.

With absolute loss the negative gradient away from a perfect prediction gives only the sign of the residual. A separate line search in each leaf can choose the median residual. Changing the loss changes what a useful correction looks like.

For example, hold the busy group fixed at shops 4–6 and the starting forecast at five. Their residuals are 1, 3 and 4. A special order raises the last residual to 16. The mean correction moves from 2.67 to 6.67. The median stays at three. This comparison holds the split fixed to isolate the effect of the loss. Refitting the tree could also change the split.

## In Practice

### Learning Rate

Teal marks show sales and orange bars show forecasts. The bakery compares forecasts against sales of 2, 3, 2, 6, 8 and 9 loaves. The controls change how many trees contribute and how much of each correction the forecast keeps.

\`\`\`learninglab
{"kind":"ensemble-sales"}
\`\`\`

At round 1, a full step gives forecasts of 2.33 and 7.67. A half step gives 3.67 and 6.33. In round 2, the full-step tree splits after shop 5. The half-step tree splits after shop 4. Changing the learning rate changes which tree gets fitted next.

### Early Stopping

The next day the same shops sell 3, 3, 4, 6, 7 and 7 loaves. The bakery keeps those counts out of training. It compares each new forecast against both days.

\`\`\`learninglab
{"kind":"ensemble-validation"}
\`\`\`

At a learning rate of 0.5, inspect round two. The first four residuals sum to −4⅓ and the last two sum to +4⅓. Dividing by group size gives corrections of −1.083 and +2.167. The tree applies half of each. The chart ranks all five cuts by the reduction in half the sum of squared errors before that half step.

Move to round three. Training MSE falls from 0.906 to 0.436, while validation MSE rises from 0.198 to 0.520. Shop 3 explains part of the gap. It sold two loaves on the training day and four the next day. Lowering its forecast from 3.125 to 2.729 helps on the first day and hurts on the second.

One day is a small sample. The planner reserves later days for validation and records the error after every tree. If validation error starts rising, the best earlier round is a candidate for deployment. A final untouched week tests that choice.

A smaller learning rate often needs more rounds. [XGBoost](/topic/xgboost-article) adds another control by penalising large leaf corrections.

### Order Quantities

A forecast of 5.79 is an estimate of demand. The bakery must still choose a whole number of loaves. Suppose an unsold loaf costs one unit and a shortage costs three. If demand is equally likely to be five or seven, ordering six has average cost (1 + 3)/2 = 2. Ordering seven costs (2 + 0)/2 = 1.

The planner can compare those costs on later days. With unequal costs, forecasting a higher demand quantile may serve the bakery better than rounding a mean. Keep special orders in a separate input when bookings are known before baking.

## Implementation

### Split Search

This independent example prints every cut for each of the first two trees. Change the last sale to 21 to reproduce the special order. A tie keeps the first cut encountered.

\`\`\`python
sales = [2, 3, 2, 6, 8, 9]
def mean(xs):
    return sum(xs)/len(xs)

p = [mean(sales)]*len(sales)
for step in range(2):
    r = [y-v for y,v in zip(sales,p)]
    options = []
    for k in range(1,len(r)):
        left, right = mean(r[:k]), mean(r[k:])
        h = [left]*k + [right]*(len(r)-k)
        saving = sum(a*a-(a-b)**2 for a,b in zip(r,h))
        options.append((saving,k,h))
        print("Cut", k, "saving", round(saving,3))
    _, cut, correction = max(options, key=lambda row: row[0])
    p = [v + 0.5*c for v,c in zip(p,correction)]
    print("Chosen", cut, "shop 4", round(p[3],3))
\`\`\`

With ordinary sales the cuts follow shops 3 and 4. Shop 4 receives forecasts of 6.333 and 5.792. The validation chart uses half squared loss for ranking splits, so its gain values are half the savings printed here. The order of the cuts is unchanged.

### Stage Predictions

The shop index represents increasing foot traffic. Each depth-one tree can cut the ordered list once.

\`\`\`python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
X = np.arange(1, 7)[:, None]
y = np.array([2, 3, 2, 6, 8, 9])
model = GradientBoostingRegressor(n_estimators=8, max_depth=1,
                                  learning_rate=0.5, random_state=0).fit(X, y)
later = np.array([3, 3, 4, 6, 7, 7])
for i, pred in enumerate(model.staged_predict(X), 1):
    print(i, pred.round(3), "training MSE", np.mean((pred-y)**2),
          "validation MSE", np.mean((pred-later)**2))
\`\`\`

The first split has the same correction as the plot. When later cuts tie, implementations may take different paths.

## Test Yourself

\`\`\`quiz
{
  "id": "gradient-boosting-review",
  "title": "Quiz",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "gradient-boosting-0",
      "type": "multiple-choice",
      "question": "The six sales are 2, 3, 2, 6, 8 and 9. Which constant minimises squared error?",
      "options": [
        "2",
        "5",
        "6"
      ],
      "correctAnswer": 1,
      "explanation": "The mean is 30/6 = 5."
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
      "id": "gradient-boosting-review-trial",
      "type": "multiple-choice",
      "question": "The third tree improves training MSE but worsens next-day MSE. What should the bakery do?",
      "options": [
        "Keep round two as a candidate and check more validation days",
        "Change the training targets to next-day sales",
        "Always stop at three trees"
      ],
      "correctAnswer": 0,
      "explanation": "A single day can be unusual. Compare rounds on several later days before testing the chosen model."
    },
    {
      "id": "gradient-boosting-review-worked-0",
      "type": "multiple-choice",
      "question": "Shop 6 sold nine loaves against a forecast of five. Which residual enters the first stump?",
      "options": [
        "−4",
        "4",
        "9"
      ],
      "correctAnswer": 1,
      "explanation": "Sales minus forecast gives 9 − 5 = 4."
    },
    {
      "id": "gradient-boosting-review-worked-1",
      "type": "multiple-choice",
      "question": "The left group has residual sum −8 over three shops. What is the full correction?",
      "options": [
        "−8",
        "−4/3",
        "−8/3"
      ],
      "correctAnswer": 2,
      "explanation": "The best constant for squared loss is the group mean."
    },
    {
      "id": "gradient-boosting-review-worked-2",
      "type": "multiple-choice",
      "question": "A cut saves 42.67 units of squared error at a full step. How much does a half step save for that same cut?",
      "options": [
        "32",
        "21.33",
        "42.67"
      ],
      "correctAnswer": 0,
      "explanation": "The saving is multiplied by twice the rate minus its square, or 0.75."
    },
    {
      "id": "gradient-boosting-review-worked-3",
      "type": "multiple-choice",
      "question": "Shop 4 receives full corrections of +8/3 and −13/12 at rate 0.5. Starting from five, where does it land?",
      "options": [
        "6.333",
        "5.792",
        "4.458"
      ],
      "correctAnswer": 1,
      "explanation": "Keep both half steps. The second tree adds to the first forecast."
    },
    {
      "id": "gradient-boosting-review-worked-4",
      "type": "multiple-choice",
      "question": "A special order changes residuals from 1, 3, 4 to 1, 3, 16. Which leaf correction stays fixed?",
      "options": [
        "The mean",
        "The largest value",
        "The median"
      ],
      "correctAnswer": 2,
      "explanation": "The middle residual stays at three. It minimises absolute error for the fixed group."
    },
    {
      "id": "gradient-boosting-review-worked-5",
      "type": "multiple-choice",
      "question": "A shop sells its last loaf at noon. What is known about demand?",
      "options": [
        "It was at least the number sold",
        "It was exactly the number sold",
        "It was zero after noon"
      ],
      "correctAnswer": 0,
      "explanation": "A stockout hides sales that might have occurred later."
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

- **Negative gradient**. The direction in which a small change in the current prediction reduces loss fastest.
- **Early stopping**. Selecting a shorter sequence of trees using held-out performance.

## References

[Scikit-learn guide to Gradient Boosting](https://scikit-learn.org/stable/modules/ensemble.html)

## Related Concepts

See how [AdaBoost](/topic/adaboost-article) changes example weights and how [XGBoost](/topic/xgboost-article) uses gradients and curvature to calculate each leaf’s correction.
`;export{e as default};
