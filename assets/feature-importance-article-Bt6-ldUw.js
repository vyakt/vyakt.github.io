const e=`---
id: feature-importance-article
title: "Feature Importance in Trees"
description: "How much credit should a split get?"
searchDescription: "Follow a fruit grader’s decisions to see how tree splits earn credit. Change the number of rows reaching a branch and recompute feature importance."
heroImage: /images/lessons/feature-importance.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - explainable-ml
timeline:
  - year: 1984
    title: Classification and regression trees
    description: Breiman and colleagues
  - year: 2001
    title: Random forests
    description: Leo Breiman
  - year: 2008
    title: Conditional variable importance
    description: Carolin Strobl and colleagues
---

# Feature Importance in Trees

## Prerequisites

[Decision Trees](/topic/tree-based-methods-article)

## Evolution

### 1984: Classification and regression trees

CART systematized recursive binary splits for labels and numerical targets. Each split sends rows into smaller regions where a simple prediction may work better.

### 2001: Random forests

Randomly limiting the features available at a split helps trees make different errors. Breiman also examined how prediction quality changed when a variable was scrambled.

### 2008: Conditional variable importance

The authors studied permutation importance when predictors are correlated. Permuting within suitable groups changes which information the shuffle removes.

[Carolin Strobl and colleagues](https://link.springer.com/article/10.1186/1471-2105-9-307)

## Intuition

A fruit grader asks about size at the root and checks color only on the smallest fruit. The color question makes a very pure group. Which question contributed more across the whole batch?

\`\`\`learninglab
{"kind":"experiment","scene":"feature-importance","control":"Branch rows","output":"Branch share of credit","labels":["Root credit","Branch credit"],"rows":[[5,12,1.5,0.111111111],[10,12,3,0.2],[20,12,6,0.333333333],[30,12,9,0.428571429],[40,12,12,0.5],[50,12,15,0.555555556],[60,12,18,0.6],[80,12,24,0.666666667],[100,12,30,0.714285714]]}
\`\`\`

### How much credit should a split get?

A split near the root lowers impurity by 0.12 across 100 rows. Another feature lowers it by 0.30 in a branch you can resize. Compare their weighted contributions.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Branch rows","output":"Branch share of credit","rows":[[5,0.111111111],[10,0.2],[20,0.333333333],[30,0.428571429],[40,0.5],[50,0.555555556],[60,0.6],[80,0.666666667],[100,0.714285714]],"calculation":"Branch share = 0.30 × {x} / (12 + 0.30 × {x}) ≈ {y}."}
\`\`\`

### Put both reductions on the same scale

The root reduces impurity by 0.12 for each of 100 rows. Its total credit is 12. A branch reducing impurity by 0.30 on 20 rows earns 6.

If those are the only two credited features, the branch gets 6/(12+6) = 1/3. Solve 0.30n = 12 to see when they tie. The branch needs 40 rows.

In a fitted tree, add credit over all nodes that use the same feature. Dividing by total credit turns the result into a share. The share describes how this particular tree split its training rows.

The sum includes nodes t that split on column j. Each term multiplies the row count n by the impurity decrease ΔG. With sample weights, use the total weight reaching the node.

$$I_j\\propto\\sum_{t:\\,f_t=j}n_t\\Delta G_t$$

## In Practice

### Tree importance in practice

Inspect the distribution of importance across trees. Compare the ranking with performance drops after permuting each column on held-out data.

### Where it can go wrong

A feature with many possible cut points has more chances to win a split by accident. A high score does not establish a causal effect.

## Implementation

### Reproduce the chart

The input is **branch rows**. Each line prints the input, the measurements (Root credit, Branch credit) and the result (branch share of credit).

\`\`\`python
def experiment(x):
    bars = [100 * 0.12, x * 0.3]
    result = bars[1] / sum(bars)
    return bars, result

for x in [5, 10, 20, 30, 40, 50, 60, 80, 100]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Pair the importance array with the flower column names. Fit with only one level and inspect which shares fall to zero. A column the tree never chose can still be useful to another model.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.tree import DecisionTreeClassifier
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X, y)
print(tree.feature_importances_)
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "feature-importance-quiz",
  "title": "Tree importance · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "feature-importance-1",
      "type": "multiple-choice",
      "question": "Can a smaller local reduction earn more total credit?",
      "options": [
        "No",
        "Yes"
      ],
      "correctAnswer": 1,
      "explanation": "A split near the root can affect many more rows."
    },
    {
      "id": "feature-importance-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Branch rows” to 40. Which value do you get for “Branch share of credit” (rounded)?",
      "options": [
        "0.5",
        "0.11111"
      ],
      "correctAnswer": 0,
      "explanation": "At 40 the calculation gives 0.5. The bars read root credit = 12, branch credit = 12."
    },
    {
      "id": "feature-importance-case",
      "type": "multiple-choice",
      "question": "What branch size gives a reduction of 0.30 the same credit as 0.12 over 100 rows?",
      "options": [
        "12 rows",
        "40 rows"
      ],
      "correctAnswer": 1,
      "explanation": "The first branch earns 100 × 0.12 = 12 units of credit. To match it with 0.30 per row, use 12 ÷ 0.30 = 40 rows."
    }
  ]
}
\`\`\`

## Summary

A split near the root can matter to many more predictions than an equally pure split deep in the tree. Weight impurity reductions by the share of rows reaching the node.

## Glossary

- **Mean decrease in impurity** — A tree-based importance measure aggregating weighted impurity reductions.

## References

[scikit-learn.org · Feature Importance in Trees](https://scikit-learn.org/stable/modules/ensemble.html)

## Related Concepts

Check the ranking by [shuffling a feature](/topic/permutation-importance-article) on held-out rows. To explain the grade of one fruit, look at [SHAP values](/topic/shap-article).
`;export{e as default};
