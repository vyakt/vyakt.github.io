const e=`---
id: lightgbm-article
title: "LightGBM"
description: "Which leaf should split next when the tree has room for only one more split?"
searchDescription: "Which leaf should LightGBM split next? Change the gain on a deep branch and see how leaf-wise growth allocates a limited number of splits."
heroImage: /images/lessons/lightgbm.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - ensembles
timeline:
  - year: 2001
    title: Boosting as optimization
    description: Jerome Friedman
  - year: 2017
    title: Efficient boosted trees
    description: Guolin Ke and colleagues
---

# LightGBM

## Prerequisites

[Gradient Boosting](/topic/gradient-boosting-article)

## Evolution

### 2001: Boosting as optimization

Gradient boosting fits successive corrections using the derivative of a loss. The same procedure can address different tasks by changing the loss and the resulting training targets.

### 2017: Efficient boosted trees

The LightGBM paper described sampling based on gradient size and bundling features that rarely take nonzero values together. Both address the cost of searching large tables for good splits.

[Guolin Ke and colleagues](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)

## Intuition

### Introduction

A retailer forecasts daily sales in a simulated chain of shops. A tree already separates some groups of shops, but it has room for just one more split. A large branch has small errors. A smaller branch still misses the busiest shops by a wide margin.

Where should the next split go?

### Leaf-Wise Growth

Each group at the end of a branch is a **leaf**. Its best available split offers a reduction in the training objective, called **gain**. The diagram compares three candidates. Left offers 3 units and Right offers 5. The gain for Deep varies.

\`\`\`learninglab
{"kind":"experiment","scene":"lightgbm","control":"Deep leaf gain","output":"Chosen gain","labels":["Left","Right","Deep"],"rows":[[0,3,5,0,5],[1,3,5,1,5],[2,3,5,2,5],[3,3,5,3,5],[4,3,5,4,5],[5,3,5,5,5],[6,3,5,6,6],[7,3,5,7,7],[8,3,5,8,8]]}
\`\`\`

At a gain of 4, Deep has to wait. At 7, it wins. **LightGBM** can extend one branch several times while another stays shallow. Each split replaces one leaf with two, increasing the leaf count by one.

### A Limited Budget

Suppose Left is at depth one. The other side of the root has already split into Right and Deep at depth two. The retailer allows four leaves in total. The tree currently has three. Only one split remains.

A policy that visits the shallowest unfinished level first would work on Left. Set Deep to 7. A policy that picks the largest gain spends the last split on Deep instead. Training loss falls by four more units than it would with Left. The longest route from the root now has three decisions.

A leaf budget controls how many groups the tree can describe. A depth limit controls how many decisions can appear along one route. With a maximum depth of two, both Right and Deep must stop even if the leaf budget has room.

### The Next Tree

Suppose a shop usually sells eight units and the current model predicts six. Its residual is +2. If its new leaf offers +1.5 and the learning rate is 0.5, the forecast becomes 6.75. The next tree starts with a residual of +1.25 at this shop.

The gain contest chooses branches within a tree. Boosting starts a fresh tree after the current tree updates the forecasts. The new tree can group the same shops differently.

### Histograms

Checking every sales feature at every distinct value is expensive. LightGBM groups nearby values into bins, adds up the statistics in each bin and compares cuts at their boundaries. A wider bin can hide a useful cut.

## Mathematics

### Split Gain

A sales tree has three leaves. The best splits in Left and Right save 3 and 5 units of loss. The curve gives the largest available gain as the Deep candidate changes.

\`\`\`learninglab
{"kind":"experiment","control":"Deep leaf gain","output":"Chosen gain","rows":[[0,5],[1,5],[2,5],[3,5],[4,5],[5,5],[6,6],[7,7],[8,8]],"calculation":"Largest available gain = max(3, 5, {x}) = {y}."}
\`\`\`

With squared error, a simple example uses the reduction in the sum of squared residuals. In the Deep leaf, four shops have residuals −2, −1, 0 and 1. The best shared correction is their mean, −0.5. The resulting squared errors sum to 5.

| Group | Residuals | Mean correction | Squared error |
| --- | --- | --- | --- |
| First pair | −2, −1 | −1.5 | 0.5 |
| Second pair | 0, 1 | 0.5 | 0.5 |

The split saves 5 − 1 = 4 units. The Right candidate still wins with 5.

### Leaf Selection

For each eligible leaf $j$, the algorithm keeps the best gain $\\Delta L_j$ it can achieve. The winning leaf is

$$j^*=\\arg\\max_{j\\in\\mathcal L}\\Delta L_j.$$

The identity of the winner changes as Deep passes 5. The maximum stays flat until that point. Even the best candidate must clear the required minimum gain.

### Histogram Bins

For a general smooth loss, each bin stores sums of gradients and curvatures. Adding bins from left to right gives the totals for one proposed child. Subtracting those totals from the parent gives the other child. The [XGBoost example](/topic/xgboost-article) works through a gain calculation using those sums.

### Running Totals

In the four-shop example the shops are ordered by traffic. A bin groups **traffic values**. The entries below are the sales residuals contributed by shops in those bins. The algorithm does not sort by the answer it is trying to predict.

| Traffic bin | Residuals | Count | Residual sum |
| --- | --- | --- | --- |
| Low | −2 | 1 | −2 |
| Middle | −1, 0 | 2 | −1 |
| High | 1 | 1 | 1 |

The parent has count four and sum −2. After the first bin the left child has count one and sum −2. Subtraction gives count three and sum zero on the right. No shop needs to be revisited for that calculation.

For a group with residual sum $S$ and count $n$, expanding the squared errors around its mean leaves $\\sum r_i^2-S^2/n$. The sum of the individual squares cancels when comparing parent and children. The reduction is

$$\\Delta=\\frac{S_L^2}{n_L}+\\frac{S_R^2}{n_R}-\\frac{S^2}{n}.$$

The first boundary saves $4/1+0/3-4/4=3$. Add the middle bin. The left totals become three shops and −3. The right totals become one shop and +1. The second boundary saves $9/3+1/1-4/4=3$ as well. Either cut is equally good on these training rows.

This example counts whole squared errors. A convention that halves the loss also halves these gains. The ranking stays the same when all terms use the same units.

### Lost Boundaries

Return to the four shops in Deep, in order of foot traffic. Start with a separate bin for each shop. Merge the middle two shops into one bin and watch the cut between them disappear.

\`\`\`learninglab
{"kind":"ensemble-bins"}
\`\`\`

With the middle pair together, a cut after shop 1 isolates −2. The remaining residuals −1, 0 and 1 have mean zero and squared error 2. The gain falls from 4 to 5 − 2 = 3. The cut after shop 3 ties it.

Now require two shops per child. Both remaining cuts would leave one shop alone. Separating the middle pair brings back the only legal cut. This example uses fixed bin boundaries so you can see the effect of grouping values independently of the leaf-size rule.

## In Practice

### Minimum Leaf Size

The retailer has a split budget of one. Deep offers a gain of 7, but one child would contain a single shop. Right offers 5 and leaves at least six shops on each side.

\`\`\`learninglab
{"kind":"ensemble-leaves"}
\`\`\`

A minimum of two shops excludes the deep split. At seven, the right split also becomes ineligible. In this example the larger minimum child breaks a tie in gain.

### A Temporary Spike

The previous panel starts from three quoted gains. Now compute the gain inside one branch. The four shops are in traffic order. Their forecast errors on an ordinary day are −2, −1, 0 and +1 units. A temporary order changes the last training error to +3. The later day stays ordinary. Allow a boundary between every pair of shops.

\`\`\`learninglab
{"kind":"trial-deep"}
\`\`\`

With a minimum of one, the tree isolates shop 4. The first group receives the correction −1 and shop 4 receives +3. The squared training errors total 2. On the later day, the correction at shop 4 overshoots by two units. That alone adds four units of squared error and brings the total to 6.

Raise the minimum to two. The cut after shop 2 remains legal. The fitted corrections become −1.5 and +1.5. The training error rises to 5, yet the later error falls to 3. The tree searched again and found a different cut in the same branch. Rejecting the most attractive cut need not eliminate the branch.

Remove the spike. The balanced cut wins even with a minimum of one. A larger minimum helped when the surge disappeared. If it repeated, isolating shop 4 could be the better choice.

### Validation

A deep branch can memorise unusual sales at one shop. The retailer compares leaf budgets on later weeks, keeping the same training period and recording both forecast error and fitting time. The maximum leaf count limits tree size. The minimum child size controls how small a group can become.

### Choosing a Constraint

A tree with long paths and tiny leaves suggests checking the leaf budget, depth and minimum child size. If an important cut disappeared when values were grouped, increasing the leaf budget alone cannot put a boundary inside a bin. Try finer bins while holding the training dates and tree limits fixed.

The panels apply an exact count threshold to make the choices visible. For a library model, inspect the actual leaf counts and the objective used. Compare more than one validation week. A promotion that happens every Friday deserves a feature known before Friday’s orders are placed.

## Implementation

### Leaf Selection

The input is **deep leaf gain**. Each line prints the input, the measurements (Left, Right, Deep) and the result (chosen gain).

\`\`\`python
def experiment(x):
    bars = [3, 5, x]
    result = max(bars)
    return bars, result

for x in [0, 1, 2, 3, 4, 5, 6, 7, 8]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

\`\`\`python
for minimum in [1, 2, 7]:
    options = [(3,12,"Left"), (5,6,"Right"), (7,1,"Deep")]
    gain, size, name = max(row for row in options if row[1] >= minimum)
    print(minimum, name, gain)
\`\`\`

### Bin Boundaries

Compare the available cuts as the middle shops share a bin. Each cut must be a bin boundary and leave enough shops on both sides.

\`\`\`python
r = [-2, -1, 0, 1]
def loss(group):
    mean = sum(group) / len(group)
    return sum((v - mean)**2 for v in group)

for boundaries in [[1, 2, 3], [1, 3]]:
    for minimum in [1, 2]:
        gains = {k: loss(r) - loss(r[:k]) - loss(r[k:])
                 for k in boundaries if min(k, len(r)-k) >= minimum}
        print(boundaries, minimum, gains or "No legal split")
\`\`\`

### Later Sales

This independent check fits each available cut on the training day. It carries the fitted corrections unchanged to the later day. Changing the last training residual from 3 to 1 removes the spike.

\`\`\`python
train, later = [-2, -1, 0, 3], [-2, -1, 0, 1]
def mean(xs):
    return sum(xs)/len(xs)

def error(rows, fitted):
    return sum((r-f)**2 for r,f in zip(rows,fitted))

for minimum in [1, 2]:
    choices = []
    for k in range(minimum, len(train)-minimum+1):
        fit = [mean(train[:k])]*k + [mean(train[k:])]*(len(train)-k)
        choices.append((error(train,fit), k, fit))
    loss, cut, fit = min(choices)
    print("Cut", cut, "training", loss, "later", error(later,fit))
\`\`\`

The first run selects the cut after shop 3. The second selects shop 2. The later day never enters the choice of cut. It helps the retailer choose between the two minimum sizes.

### Histogram Boosting

The browser exercise uses scikit-learn’s histogram booster to study leaf budgets. It shares the binning and best-first ideas. Compare held-out errors at 2, 8 and 30 leaves. More leaves can fit noise in the small training sample.

\`\`\`python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
rng = np.random.default_rng(9)
X = rng.random((500, 2))
y = 4*(X[:, 0] > 0.4) + X[:, 1]**2 + rng.normal(0, 0.2, len(X))
for leaves in [2, 8, 30]:
    model = HistGradientBoostingRegressor(max_leaf_nodes=leaves, random_state=9)
    model.fit(X[:400], y[:400])
    print(leaves, mean_absolute_error(y[400:], model.predict(X[400:])))
\`\`\`

### LightGBM

The same simulated data can also be passed to LightGBM. This example needs the lightgbm package in a local Python environment.

\`\`\`python:static
import numpy as np
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor
rng = np.random.default_rng(9)
X = rng.random((500, 2))
y = 4*(X[:, 0] > 0.4) + X[:, 1]**2 + rng.normal(0, 0.2, len(X))
for leaves in [2, 8, 30]:
    tree = LGBMRegressor(num_leaves=leaves, n_estimators=100, verbosity=-1,
                         random_state=9, n_jobs=1)
    tree.fit(X[:400], y[:400])
    print(leaves, mean_absolute_error(y[400:], tree.predict(X[400:])))
\`\`\`

On this simulated sample, LightGBM gives mean absolute errors of about 0.160, 0.172 and 0.174 for the three budgets. The target contains one sharp jump. Even a two-leaf tree can capture it. Try moving the jump or reducing the noise before choosing a larger budget.

## Test Yourself

\`\`\`quiz
{
  "id": "lightgbm-quiz",
  "title": "Quiz",
  "passingScore": 100,
  "questions": [
    {
      "id": "lightgbm-1",
      "type": "multiple-choice",
      "question": "Does every leaf at the same depth split together?",
      "options": [
        "No",
        "Yes"
      ],
      "correctAnswer": 0,
      "explanation": "Only the best eligible proposal wins each step."
    },
    {
      "id": "lightgbm-2",
      "type": "multiple-choice",
      "question": "Left offers 3, Right offers 5 and Deep offers 7. Deep would isolate one shop. Both other splits meet a minimum child size of two. Which wins?",
      "options": [
        "Left",
        "Right",
        "Deep"
      ],
      "correctAnswer": 1,
      "explanation": "The minimum excludes Deep. Right has the largest remaining gain."
    },
    {
      "id": "lightgbm-case",
      "type": "multiple-choice",
      "question": "A promising split leaves one observation in a child. Which setting directly limits this behavior?",
      "options": [
        "Minimum rows per leaf",
        "Number of histogram bins alone"
      ],
      "correctAnswer": 0,
      "explanation": "A leaf-size constraint rejects the candidate even if its estimated gain is high."
    },
    {
      "id": "lightgbm-quiz-trial",
      "type": "multiple-choice",
      "question": "Four shops occupy bins with counts 1, 2 and 1. Each child needs two shops. Which split is legal?",
      "options": [
        "After the first bin",
        "Neither boundary",
        "After the second bin"
      ],
      "correctAnswer": 1,
      "explanation": "The available partitions are 1 versus 3 and 3 versus 1. A 2 versus 2 split would divide the middle bin."
    },
    {
      "id": "lightgbm-quiz-worked-0",
      "type": "multiple-choice",
      "question": "A tree has three leaves and a budget of five. How many binary splits remain?",
      "options": [
        "Two",
        "One",
        "Five"
      ],
      "correctAnswer": 0,
      "explanation": "Each split removes a leaf and creates two. The net increase is one."
    },
    {
      "id": "lightgbm-quiz-worked-1",
      "type": "multiple-choice",
      "question": "Left is at depth one. Right and Deep are at depth two. A maximum depth of two applies. Which leaf can split?",
      "options": [
        "Deep",
        "Right",
        "Left"
      ],
      "correctAnswer": 2,
      "explanation": "Only Left can add children without exceeding the depth limit."
    },
    {
      "id": "lightgbm-quiz-worked-2",
      "type": "multiple-choice",
      "question": "A parent has four rows with residual sum −2. The left child has one row with sum −2. What remains on the right?",
      "options": [
        "Three rows with sum −2",
        "Three rows with sum zero",
        "Four rows with sum zero"
      ],
      "correctAnswer": 1,
      "explanation": "Subtract both the count and the residual sum from the parent totals."
    },
    {
      "id": "lightgbm-quiz-worked-3",
      "type": "multiple-choice",
      "question": "A spike makes the fitted correction +3. The next residual at that shop is +1. What squared error results?",
      "options": [
        "4",
        "2",
        "9"
      ],
      "correctAnswer": 0,
      "explanation": "The error is 1 − 3. Squaring gives four."
    },
    {
      "id": "lightgbm-quiz-worked-4",
      "type": "multiple-choice",
      "question": "The best cut isolates a shop and fails the minimum size. What should the search consider?",
      "options": [
        "Always close the entire branch",
        "Keep the cut and reduce its weight",
        "Other legal cuts in the same branch"
      ],
      "correctAnswer": 2,
      "explanation": "A balanced alternative may still give enough gain. Compare it with the other eligible leaves."
    }
  ]
}
\`\`\`

## Summary

LightGBM can split a deep leaf while a shallow one waits. A minimum leaf size prevents tiny groups from growing into long chains of rules.

## Glossary

- **Leaf-wise growth** — Expanding the eligible leaf offering the largest improvement.

- **Bin**. A group of feature values treated as a unit when searching for a cut.
- **Leaf budget**. The maximum number of terminal groups in one tree.
- **Depth**. The number of decisions from the root to a node.

## References

[lightgbm.readthedocs.io · LightGBM](https://lightgbm.readthedocs.io/en/latest/Features.html)

## Related Concepts

Review [gradient boosting](/topic/gradient-boosting-article) to see what each new tree learns. Then compare the split gain with the calculation in [XGBoost](/topic/xgboost-article).
`;export{e as default};
