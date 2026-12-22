const e=`---
id: lightgbm-article
title: "LightGBM"
description: "Which branch gets the next split?"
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

Your tree has room for one more split. A shallow branch contains thousands of easy cases. A deeper branch still makes large errors. Which branch should get the remaining budget?

\`\`\`learninglab
{"kind":"experiment","scene":"lightgbm","control":"Deep leaf gain","output":"Chosen gain","labels":["Left","Right","Deep"],"rows":[[0,3,5,0,5],[1,3,5,1,5],[2,3,5,2,5],[3,3,5,3,5],[4,3,5,4,5],[5,3,5,5,5],[6,3,5,6,6],[7,3,5,7,7],[8,3,5,8,8]]}
\`\`\`

### Which branch gets the next split?

Three leaves offer different reductions in loss. Change the best candidate on the deepest branch. The largest bar gets the next split.

Suppose two possible splits reduce loss by 12 and 20. The second wins even if it sits three levels deeper. That freedom makes a small leaf easy to fit too closely. Watch the [validation curve](/topic/learning-curves-article) as you allow more leaves.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Deep leaf gain","output":"Chosen gain","rows":[[0,5],[1,5],[2,5],[3,5],[4,5],[5,5],[6,6],[7,7],[8,8]],"calculation":"Largest available gain = max(3, 5, {x}) = {y}."}
\`\`\`

### Spend one split where it helps most

Sort each numerical feature into a limited set of bins. For the rows reaching one leaf, add up the gradients and curvatures inside each bin. A running total then gives the statistics to the left of every bin boundary.

For each boundary, compare the score of two children with the score of their parent. Keep the largest valid gain for that leaf. The bars show three such winners, one per leaf.

At a deep gain of 4, the right branch wins with 5. Raise it to 7 and the deep branch wins. Only the chosen leaf needs replacing. The other candidate gains stay available for the next decision.

For each eligible leaf j, ΔL is the best reduction it can offer. The argmax returns the identity of the winning leaf. The graph displays the size of that reduction.

$$j^*=\\arg\\max_{j\\in\\mathcal L}\\Delta L_j$$

## In Practice

### LightGBM in practice

Control the number of leaves and the minimum examples per leaf. Compare validation loss at a fixed training time against another boosting implementation.

### Where it can go wrong

Leaf-wise growth can make a long, fragile branch on a small sample. Coarse bins may merge nearby values with different outcomes.

## Implementation

### Reproduce the chart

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

### Work with a dataset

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

### Fit the full model locally

Run the preceding dataset example first in the same Python session. This example needs the lightgbm package in your local Python environment.

\`\`\`python:static
from lightgbm import LGBMRegressor
for leaves in [2, 8, 30]:
    tree = LGBMRegressor(num_leaves=leaves, n_estimators=100, verbosity=-1,
                         random_state=9, n_jobs=1)
    tree.fit(X[:400], y[:400])
    print(leaves, mean_absolute_error(y[400:], tree.predict(X[400:])))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "lightgbm-quiz",
  "title": "LightGBM · Check your understanding",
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
      "question": "In the experiment, set “Deep leaf gain” to 4. Which value do you get for “Chosen gain” (rounded)?",
      "options": [
        "6",
        "5"
      ],
      "correctAnswer": 1,
      "explanation": "At 4 the calculation gives 5. The bars read left = 3, right = 5, deep = 4."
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
    }
  ]
}
\`\`\`

## Summary

LightGBM can split a deep leaf while a shallow one waits. A minimum leaf size prevents tiny groups from growing into long chains of rules.

## Glossary

- **Leaf-wise growth** — Expanding the eligible leaf offering the largest improvement.

## References

[lightgbm.readthedocs.io · LightGBM](https://lightgbm.readthedocs.io/en/latest/Features.html)

## Related Concepts

Review [gradient boosting](/topic/gradient-boosting-article) to see what each new tree learns. Then compare the split gain with the calculation in [XGBoost](/topic/xgboost-article).
`;export{e as default};
