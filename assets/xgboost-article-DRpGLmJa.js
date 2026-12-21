const e=`---
id: xgboost-article
title: "XGBoost"
description: "Six shops share one sales forecast. Which shops need a correction, and how large should it be?"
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

\`\`\`learninglab
{"kind":"boosted-stumps"}
\`\`\`

### Why are all six forecasts wrong?

Six shops sold 2, 3, 4, 6, 7 and 8 units yesterday. We sorted them by foot traffic. If you had to give every shop the same forecast, the average of 5 would minimize squared error.

Look at the orange dots. The three quieter shops all sold fewer than five units. The other three sold more. A single question about foot traffic could improve all six forecasts.

Choose **3** under the chart. The first group averaged 3 units. The second averaged 7. Starting from 5, the corrections are −2 and +2. Each terminal box in the tree is a *leaf* that stores one correction.

### How much of that correction should we use?

At a learning rate of 0.5 we take half the correction. The new forecasts are 4 and 6. Move **Round** to 2. The grey marks now sit exactly where the teal marks ended up in round 1.

Each new tree sees the errors left by the whole ensemble. At prediction time we start at 5, follow the new shop through each tree and add up its scaled corrections.

### When is a split too expensive?

Reset. Inspect cuts 1 and 3. A leaf containing one shop can explain that shop perfectly. Would you trust its correction for every new shop that lands there?

Raise **Leaf penalty** to 3. The winning weights shrink to −1 and +1. Raise **Split cost** to 6. The improvement just covers the cost. Our example keeps a single leaf when the net gain is zero.

Ordinary gradient boosting already corrects errors in stages. XGBoost puts a price on large corrections and extra leaves while it searches for a split. It also uses the curvature of the loss to size the update.

### Inspect the busy leaf

\`\`\`learninglab
{"kind":"experiment","control":"L2 penalty","output":"Optimal leaf weight","labels":["Curvature","Penalty"],"rows":[[0,3,0,2],[1,3,1,1.5],[2,3,2,1.2],[3,3,3,1],[5,3,5,0.75],[7,3,7,0.6],[9,3,9,0.5],[12,3,12,0.4]]}
\`\`\`

Each busy shop contributes one unit of curvature. Keep that total fixed at three and increase the penalty. The correction shrinks as you move right.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"L2 penalty","output":"Optimal leaf weight","calculation":"Busy leaf weight = 6 / (3 + {x}) ≈ {y}.","rows":[[0,2],[1,1.5],[2,1.2],[3,1],[5,0.75],[7,0.6],[9,0.5],[12,0.4]]}
\`\`\`

### Start with the busy shops

The three shops on the right sold 6, 7 and 8. We forecast 5 for each. Give all three the same correction $w$. The chart shows which correction gives the smallest penalized loss.

$$L(w)=\\tfrac12[(w-1)^2+(w-2)^2+(w-3)^2]+\\tfrac{\\lambda}{2}w^2$$

Expand the squares. Their constant terms add to 14. The linear terms add to −12w. Multiplying by one half gives the expression below.

$$L(w)=7-6w+\\tfrac12(3+\\lambda)w^2$$

The slope is zero at the minimum. Setting λ to 3 doubles the coefficient in the denominator, so the best correction falls from 2 to 1.

$$-6+(3+\\lambda)w=0 \\quad\\Rightarrow\\quad w=\\frac{6}{3+\\lambda}$$

### Where do the gradient and Hessian come from?

Let $p_i$ be the current prediction. For a single shop the half squared error is $\\ell_i=(p_i-y_i)^2/2$. Differentiate twice with respect to the prediction.

$$g_i=p_i-y_i,\\qquad h_i=1$$

The gradient tells us which direction raises the loss. The second derivative measures how quickly that slope changes. Add these quantities over one leaf to get G and H. The busy shops give G = −1 − 2 − 3 = −6 and H = 3.

For other smooth losses we approximate each loss near the current prediction by a quadratic. Dropping terms that stay fixed as we change w leaves the following objective for each leaf.

$$Q(w)=Gw+\\tfrac12(H+\\lambda)w^2,\\qquad w^*=-\\frac{G}{H+\\lambda}$$

For squared loss the quadratic is exact. For binary logistic loss the tree updates a log-odds score. With probability p the derivatives with respect to that score are $p-y$ and $p(1-p)$.

### Compare two cuts

Substitute the best weight back into Q. The minimum is $-G^2/[2(H+\\lambda)]$. Splitting replaces one leaf with two. Subtract their minimized losses from the parent's and charge γ for one extra leaf.

$$\\text{gain}=\\frac12\\left[\\frac{G_L^2}{H_L+\\lambda}+\\frac{G_R^2}{H_R+\\lambda}-\\frac{G^2}{H+\\lambda}\\right]-\\gamma$$

Start with both penalties at zero. The parent gradient sums to zero. Cutting after shop 3 gives half of (36/3 + 36/3), or 12. Cutting after shop 1 gives half of (9/1 + 9/5), or 5.4.

The comparison uses full weights. The learning rate scales them after the tree is chosen. With a half step the original half squared error falls from 14 to 5. The realized drop is 9.

## In Practice

### Forecast next week's sales

Build one row per shop per day. Include weekday, planned promotions and sales from seven days ago. Yesterday's final foot traffic would leak information if you used it to predict yesterday's sales before opening.

Train on earlier weeks. Use the next few weeks to pick the number of rounds. Keep the latest weeks untouched for one final comparison against a simple forecast that repeats last week's sales.

### Decide what to tune

If training error keeps falling while validation error rises, stop at the best validation round. Try shallower trees or increase the minimum child weight. That setting limits the Hessian sum required in a child.

If both errors stay high, check that the features describe the demand you care about. A smaller learning rate usually needs more trees. Compare configurations with similar opportunities to train.

### Where it can go wrong

A tree gives the same answer to every value beyond its last threshold on a feature, with other features held fixed. If sales keep trending upward, compare against a trend model and inspect errors on the newest shops.

Check that each feature would be available when you issue the forecast. The [weather example](/topic/data-leakage-article) shows how even a scaling step can introduce future information.

## Implementation

### Recreate the first three rounds

This small trainer considers all five cuts. Change the three settings to match the playground.

\`\`\`python
y = [2, 3, 4, 6, 7, 8]
p = [5.0] * len(y)
penalty, cost, rate = 0, 0, 0.5

def leaf(g):
    weight = -sum(g) / (len(g) + penalty)
    return weight, -sum(g) * weight / 2

for step in range(3):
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
    print(step + 1, p)
\`\`\`

### Train XGBoost on held-out weeks

Run this second example locally with xgboost 3 and NumPy installed. The browser runner supports the pure Python trainer above. We simulate 20 weeks of demand and reserve the last two weeks for testing.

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
  "title": "XGBoost · Check your understanding",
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
      "question": "In the experiment, set “L2 penalty” to 5. Which value do you get for “Optimal leaf weight” (rounded)?",
      "options": [
        "0.75",
        "2"
      ],
      "correctAnswer": 0,
      "explanation": "At 5 the calculation gives 0.75. The bars read curvature = 3, penalty = 5."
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

## References

[Chen and Guestrin, XGBoost](https://arxiv.org/abs/1603.02754) · [Using the estimator](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html)

[xgboost.readthedocs.io · XGBoost](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)

## Related Concepts

Review the correction step in [gradient boosting](/topic/gradient-boosting-article). Compare how [LightGBM](/topic/lightgbm-article) chooses a leaf and how [CatBoost](/topic/catboost-article) treats categories.
`;export{e as default};
