const e=`---
id: xgboost-article
title: "XGBoost"
description: "How much should a tree improve a forecast before it earns another split?"
searchDescription: "Correct sales forecasts for six shops with XGBoost. Follow the gradients into each leaf and see how an L2 penalty changes the size of a correction."
heroImage: /images/lessons/xgboost.svg
duration: 35
difficulty: intermediate
tags:
  - machine-learning
  - ensembles
timeline:
  - year: 2001
    title: Gradient boosting
    description: Jerome Friedman
  - year: 2016
    title: XGBoost
    description: Tianqi Chen and Carlos Guestrin
---

# XGBoost

## Prerequisites

[Decision Trees](/topic/tree-based-methods-article) · [Gradient Boosting](/topic/gradient-boosting-article) · [Derivatives](/topic/derivatives-article)

## Evolution

### 2001: Gradient boosting

Friedman showed how to build an additive model by following the downhill direction of a loss function. For squared error that direction is the familiar residual.

### 2016: XGBoost

Chen and Guestrin described a system that could learn from sparse data and search for splits efficiently. The paper also laid out how penalties on leaf scores and tree size enter the split calculation.

## Intuition

### Introduction

A retailer orders stock for six shops in a simulated demand study. In order of foot traffic, they sold 2, 3, 4, 6, 7 and 8 units. The average of five minimises squared error for a single forecast. It overestimates every quiet shop and underestimates every busy one.

The planner could create a separate rule for every shop. How much improvement would justify another rule?

### Forecast Errors

| Shop in usual traffic order | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Units sold | 2 | 3 | 4 | 6 | 7 | 8 |
| Sales minus forecast | −3 | −2 | −1 | +1 | +2 | +3 |

Shop 6 needs three more units. Isolating it would make that forecast exact with a full correction. It would also leave the other five shops sharing one correction despite shortages at two of them. Compare the cuts after shops 5 and 3. Keep the learning rate fixed so the effect of the split is visible.

### Split Selection

\`\`\`learninglab
{"kind":"boosted-stumps"}
\`\`\`

With a cut after shop 3, the two groups average 3 and 7 units. Starting from 5, their corrections are −2 and +2. Each terminal box is a **leaf** that stores a correction.

### Learning Rate

At a learning rate of 0.5, the forecasts move from 5 to 4 and 6, halfway to the group means. In round 2, the grey marks start where the teal marks ended in round 1.

### Regularization

With the original settings a cut after shop 1 isolates a single shop. The cut after shop 3 improves the fit more. XGBoost also charges for large corrections and extra leaves.

In round 1, a **Leaf penalty** of 3 shrinks the two corrections to −1 and +1. A **Split cost** of 6 then cancels the entire gain. This example keeps a single leaf when the net gain is zero.

### Following a Shop

Track shop 3 at the original settings. It sold four units. The first tree takes its prediction from five to four. Its error is now zero. Does the next tree leave it alone?

In round two the selected cut follows shop 2. Shops 3–6 share a correction of +0.75 units. At a half step, shop 3 moves to 4.375. A good split can make one forecast worse while improving the group. The retailer can inspect which shops consistently pay that price.

**XGBoost** builds the forecast in stages. Before accepting an extra branch it compares the improvement with the cost of a larger tree. It can also limit the size of each correction.

### Leaf Weights

\`\`\`learninglab
{"kind":"experiment","control":"L2 penalty","output":"Optimal leaf weight","labels":["Curvature","Penalty"],"rows":[[0,3,0,2],[1,3,1,1.5],[2,3,2,1.2],[3,3,3,1],[5,3,5,0.75],[7,3,7,0.6],[9,3,9,0.5],[12,3,12,0.4]]}
\`\`\`

The three busy shops each contribute one unit of curvature. A larger penalty shrinks the correction even when their sales stay the same.

## Mathematics

### Leaf Weights

The three busiest shops sold 6, 7 and 8 units. The current forecast is 5 for each. The chart shows how the penalty changes their shared correction.

\`\`\`learninglab
{"kind":"experiment","control":"L2 penalty","output":"Optimal leaf weight","calculation":"Busy leaf weight = 6 / (3 + {x}) ≈ {y}.","rows":[[0,2],[1,1.5],[2,1.2],[3,1],[5,0.75],[7,0.6],[9,0.5],[12,0.4]]}
\`\`\`

A leaf adds the same correction $w$ to all three forecasts. The errors become $w-1$, $w-2$ and $w-3$. With an L2 penalty of $\\lambda$, the objective is

$$L(w)=\\tfrac12[(w-1)^2+(w-2)^2+(w-3)^2]+\\tfrac{\\lambda}{2}w^2$$

Expand the squares. Their constant terms add to 14. The linear terms add to −12w. Multiplying by one half gives the expression below.

$$L(w)=7-6w+\\tfrac12(3+\\lambda)w^2$$

The slope is zero at the minimum. Setting λ to 3 doubles the coefficient in the denominator, so the best correction falls from 2 to 1.

$$-6+(3+\\lambda)w=0 \\quad\\Rightarrow\\quad w=\\frac{6}{3+\\lambda}$$

### Gradient and Hessian

Let $p_i$ be the current prediction. For a single shop the half squared error is $\\ell_i=(p_i-y_i)^2/2$. Differentiate twice with respect to the prediction.

$$g_i=p_i-y_i,\\qquad h_i=1$$

The gradient indicates which direction raises the loss. The second derivative measures how quickly that slope changes. Add these quantities over one leaf to get G and H. The busy shops give G = −1 − 2 − 3 = −6 and H = 3.

For other smooth losses the algorithm approximates each loss near the current prediction by a quadratic. Dropping terms that stay fixed as w changes leaves the following objective for each leaf.

$$Q(w)=Gw+\\tfrac12(H+\\lambda)w^2,\\qquad w^*=-\\frac{G}{H+\\lambda}$$

For squared loss the quadratic is exact. For binary logistic loss the tree updates a log-odds score. With probability p the derivatives with respect to that score are $p-y$ and $p(1-p)$.

### Split Gain

Substitute the best weight back into Q. The minimum is $-G^2/[2(H+\\lambda)]$. Splitting replaces one leaf with two. Subtract their minimized losses from the parent's and charge γ for one extra leaf.

$$\\text{gain}=\\frac12\\left[\\frac{G_L^2}{H_L+\\lambda}+\\frac{G_R^2}{H_R+\\lambda}-\\frac{G^2}{H+\\lambda}\\right]-\\gamma$$

With both penalties at zero, the six shops have sales of 2, 3, 4, 6, 7 and 8 against a forecast of 5. The parent gradient sums to zero. Cutting after shop 3 gives half of (36/3 + 36/3), or 12. Cutting after shop 1 gives half of (9/1 + 9/5), or 5.4.

The comparison uses full weights. The learning rate scales them after the tree is chosen. With a half step the original half squared error falls from 14 to 5. The realized drop is 9.

### Parent Score

In round two the forecasts are 4, 4, 4, 6, 6 and 6. The gradients are 2, 1, 0, 0, −1 and −2. With zero penalties, cutting after shop 2 gives a gain of $(9/2+9/4)/2=3.375$. Cutting after shop 4 gives the same gain. This trainer scans left to right and retains the first maximum.

Now consider just the four shops on the right. Their gradients sum to −3. Their existing leaf already earns a score of $9/(2\\times4)=1.125$. A further cut between shops 4 and 5 would give child scores of zero and $9/(2\\times2)=2.25$. The extra improvement is only 1.125. Charging a split cost of 1.5 would rule it out. Forgetting the parent would incorrectly accept it.

### Classification Scores

Suppose the retailer now wants a warning when demand exceeds five units. The same sales give labels 0, 0, 0, 1, 1 and 1. Start every shop at probability 0.5. The score is the log of the odds, so the initial score is zero.

In the busy leaf the gradient sum is $3(0.5-1)=-1.5$. Its curvature is $3(0.5)(0.5)=0.75$. With no penalty the proposed score change is $1.5/0.75=2$. Taking a half step raises the score to one. Convert the score $z$ back to a probability with $1/(1+e^{-z})$. The result is about 0.731.

That distinction matters when a planner reads a leaf. A score change of one has no fixed meaning in units of probability. Its effect depends on the starting score.

## In Practice

### Split Cost

The six shops sold 2, 3, 4, 6, 7 and 8 units. With a leaf penalty of 3, the best first split has a gain of 6 before costs. A cost of 5 accepts the split. A cost of 6 leaves every forecast at 5.

\`\`\`learninglab
{"kind":"boosted-stumps"}
\`\`\`

### Equal First Forecasts

The retailer tries two ways to limit a correction. Start with a learning rate of 0.5, no penalty and no split cost. Then switch to a full step and set the L2 penalty to 3. Keep the split cost at zero. Both runs start with forecasts of 4, 4, 4, 6, 6 and 6 after one tree.

\`\`\`learninglab
{"kind":"ensemble-cost"}
\`\`\`

Why do they diverge in round two? Both runs now split after shop 2. On the left, the residuals sum to −3. The half step adds 0.5 × (−3/2) = −0.75. The penalised full step adds −3/(2 + 3) = −0.60. Shop 1 therefore gets 3.25 or 3.40. A fixed penalty has a stronger proportional effect on a smaller leaf.

The later day’s sales are 3, 3, 4, 6, 7 and 7. Compare validation error at round two. Then raise the split cost to 6 with the penalty still at 3. The first split breaks even and the trainer declines it. The parent correction is zero, so trying more rounds repeats the same decision.

### Validation

The retailer trains on earlier weeks, uses the next few weeks to select a stopping round and reserves the latest weeks for testing. Last week’s sales give a simple baseline. A planned promotion is available before opening. The day’s final foot traffic would leak information into a morning forecast.

### Curvature Threshold

Suppose the retailer issues an alert for sales above five. The six shops sold 2, 3, 4, 6, 7 and 8 units. Test a split between the three quiet shops and the three busy shops. The chart shows the proposed probabilities before the size check. The eligibility message reports whether the children clear that check.

\`\`\`learninglab
{"kind":"trial-stock"}
\`\`\`

Set the minimum child weight to 0.5. At a starting probability of 0.5 each child has curvature 0.75, so both qualify. Move the starting probability to 0.9. Each child still has three shops, yet its curvature falls to 3 × 0.9 × 0.1 = 0.27. The split is blocked.

The quiet shops are especially informative. The model starts out confident that they will cross the threshold. All three outcomes contradict it. Their gradient sum is 2.7. Dividing by 0.27 proposes a very large downward score change of −10. Adding a penalty of one shrinks that proposal to about −2.13. The minimum still blocks the split because the original curvature stays at 0.27.

The example isolates a single eligibility check. A real split must also offer enough gain. Check alert performance on later shops before treating these illustrative probabilities as reliable estimates.

### Model Complexity

If training error falls while validation error rises, the analyst checks shallower trees or a larger minimum child weight. That setting limits the Hessian sum required in a child. If both errors stay high, the analyst checks whether the inputs capture changes in demand.

Trees give the same prediction beyond the final threshold of a feature when other inputs stay fixed. A trend model is a useful comparison for shops with steadily growing sales.

## Implementation

### Tree Updates

This small trainer considers all five cuts. Change the three settings to match the playground. This trainer keeps the earliest cut on a tie and uses the half squared loss convention shown in Mathematics. The cost is measured in those units. Compare a library model by checking its actual predictions and splits before transferring a numerical cost.

\`\`\`python
y = [2, 3, 4, 6, 7, 8]
p = [5.0] * len(y)
penalty, cost, rate = 0, 0, 0.5

def leaf(g):
    weight = -sum(g) / (len(g) + penalty)
    return weight, -sum(g) * weight / 2

later = [3, 3, 4, 6, 7, 7]
for step in range(8):
    g = [a - b for a, b in zip(p, y)]
    base, parent = leaf(g)
    choices = []
    for k in range(1, len(y)):
        left, a = leaf(g[:k])
        right, b = leaf(g[k:])
        choices.append((a + b - parent - cost, k, left, right))
    gain, cut, left, right = max(choices, key=lambda row: row[0])
    if gain <= 0:
        left = right = base
    p = [v + rate * (left if i < cut else right) for i, v in enumerate(p)]
    mse = sum((v-t)**2 for v,t in zip(p,later)) / len(p)
    print(step + 1, p, "validation MSE", round(mse, 4))
\`\`\`

### Alert Probabilities

This calculation uses a common starting probability for all six shops. It prints both candidate children even when the proposed split fails the minimum. A rejected split would require a separate calculation for the unsplit parent.

\`\`\`python
from math import log, exp
sales = [2, 3, 4, 6, 7, 8]
for p, penalty in [(0.5, 0), (0.9, 0), (0.9, 1)]:
    for group in [sales[:3], sales[3:]]:
        g = sum(p - int(y > 5) for y in group)
        h = len(group)*p*(1-p)
        change = -g/(h+penalty)
        score = log(p/(1-p)) + 0.5*change
        print(group, "eligible", h >= 0.5, "change", round(change,3),
              "candidate", round(1/(1+exp(-score)),3))
\`\`\`

With a starting probability of 0.5 the proposed probabilities are 0.269 and 0.731. Changing the penalty affects the proposed score. Changing the eligibility threshold determines whether the split is available.

### Time-Based Validation

Run this second example locally with xgboost 3 and NumPy installed. The browser runner supports the pure Python trainer above. The example simulates 20 weeks of demand and reserves the last two weeks for testing.

\`\`\`python:static
import numpy as np
from xgboost import XGBRegressor

rng = np.random.default_rng(7)
day = np.arange(140)
promo = rng.integers(0, 2, len(day))
X = np.column_stack([day % 7, promo])
y = 20 + 8 * (day % 7 >= 5) + 4 * promo + rng.normal(size=140)
model = XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.1,
                     early_stopping_rounds=15, n_jobs=1, random_state=7)
model.fit(X[:98], y[:98], eval_set=[(X[98:126], y[98:126])], verbose=False)
pred = model.predict(X[126:])
print("Rounds", model.best_iteration + 1)
print("Model MAE", np.mean(abs(pred - y[126:])))
print("Last week MAE", np.mean(abs(y[119:133] - y[126:])))
\`\`\`

On this sample the selected model uses 135 rounds and misses by about 1.12 units on average. Repeating last week’s sales misses by about 2.57 units. The selected round can vary between library versions.

This benchmark uses a rolling forecast. Each test day can use the observation from seven days earlier. Try dropping the promotion column and compare the errors again.

## Test Yourself

\`\`\`quiz
{
  "id": "xgboost-quiz",
  "title": "Quiz",
  "passingScore": 100,
  "questions": [
    {
      "id": "xgboost-1",
      "type": "multiple-choice",
      "question": "If the gradient sum is zero and the denominator is positive, what is the weight?",
      "options": [
        "1",
        "0"
      ],
      "correctAnswer": 1,
      "explanation": "The local quadratic already has its minimum at zero."
    },
    {
      "id": "xgboost-2",
      "type": "multiple-choice",
      "question": "The busy leaf has gradient sum −6 and curvature 3. What is its weight with an L2 penalty of 5?",
      "options": [
        "0.75",
        "2",
        "−0.75"
      ],
      "correctAnswer": 0,
      "explanation": "The optimal correction is 6/(3+5) = 0.75."
    },
    {
      "id": "xgboost-case",
      "type": "multiple-choice",
      "question": "The best gain before the split cost is 6. The cost is 7. What happens?",
      "options": [
        "Keep the parent",
        "Split and halve the weight"
      ],
      "correctAnswer": 0,
      "explanation": "A gain of −1 rejects the split. The learning rate is applied after the structure is selected."
    },
    {
      "id": "xgboost-quiz-trial",
      "type": "multiple-choice",
      "question": "Which leaf loses more of its unpenalised correction when the L2 penalty is 3?",
      "options": [
        "A leaf with eight shops",
        "Both lose the same fraction",
        "A leaf with two shops"
      ],
      "correctAnswer": 2,
      "explanation": "The two-shop leaf keeps 2/5 of its correction. The eight-shop leaf keeps 8/11."
    },
    {
      "id": "xgboost-quiz-worked-0",
      "type": "multiple-choice",
      "question": "Two child scores total 2.25. The parent already earns 1.125. A split costs 1.5. What is the net gain?",
      "options": [
        "0.75",
        "−0.375",
        "2.25"
      ],
      "correctAnswer": 1,
      "explanation": "Subtract the parent score and the cost from the child total. The trainer keeps the parent."
    },
    {
      "id": "xgboost-quiz-worked-1",
      "type": "multiple-choice",
      "question": "Shop 3 is forecast exactly at four. Its next leaf adds 0.75 before a half step. What happens?",
      "options": [
        "It stays at four",
        "It moves to 4.75",
        "It moves to 4.375"
      ],
      "correctAnswer": 2,
      "explanation": "The leaf shares an update across shops, including any shop already predicted correctly."
    },
    {
      "id": "xgboost-quiz-worked-2",
      "type": "multiple-choice",
      "question": "The score starts at zero and a half step adds one to it. What is the new logistic probability?",
      "options": [
        "About 0.731",
        "Exactly one",
        "About 0.269"
      ],
      "correctAnswer": 0,
      "explanation": "The inverse log-odds transformation gives 1/(1 + exp(−1))."
    },
    {
      "id": "xgboost-quiz-worked-3",
      "type": "multiple-choice",
      "question": "A child has three shops at probability 0.9. Does it clear a minimum weight of 0.5?",
      "options": [
        "Yes, it contains three shops",
        "No, its curvature is 0.27",
        "Only if the learning rate is one"
      ],
      "correctAnswer": 1,
      "explanation": "Each observation contributes 0.9 × 0.1 to the curvature sum."
    },
    {
      "id": "xgboost-quiz-worked-4",
      "type": "multiple-choice",
      "question": "Which comparison isolates a change in the split cost?",
      "options": [
        "Change cost and the training weeks",
        "Change cost and the learning rate",
        "Hold the data, rate and leaf penalty fixed"
      ],
      "correctAnswer": 2,
      "explanation": "A controlled comparison changes one setting while keeping the scoring data and other parameters fixed."
    }
  ]
}
\`\`\`

## Summary

A larger penalty shrinks the score a leaf contributes. The next tree sees the errors that remain after the current update.

## Glossary

- **Gain** — Estimated reduction in the penalized objective after replacing one leaf with two.
- **Shrinkage** — Scaling a new tree’s contribution by the learning rate.
- **Hessian sum** — The sum of second derivatives of the loss in a leaf.

- **Log odds**. The natural logarithm of the probability of an event divided by the probability of its complement.
- **Minimum child weight**. The minimum sum of loss curvatures required in each child.

## References

[Chen and Guestrin, XGBoost](https://arxiv.org/abs/1603.02754) · [Using the estimator](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html)

[xgboost.readthedocs.io · XGBoost](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)

## Related Concepts

Review the correction step in [gradient boosting](/topic/gradient-boosting-article). Compare how [LightGBM](/topic/lightgbm-article) chooses a leaf and how [CatBoost](/topic/catboost-article) treats categories.
`;export{e as default};
