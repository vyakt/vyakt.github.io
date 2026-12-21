const e=`---
id: permutation-importance-article
title: "Permutation Importance"
description: "Which column does a trained model rely on?"
searchDescription: "Shuffle one input column and measure the drop in accuracy. Repeat the experiment to see how permutation importance varies across shuffles."
heroImage: /images/lessons/permutation-importance.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - explainable-ml
timeline:
  - year: 2001
    title: Random forests
    description: Leo Breiman
  - year: 2008
    title: Conditional variable importance
    description: Carolin Strobl and colleagues
---

# Permutation Importance

## Prerequisites

[Feature Importance in Trees](/topic/feature-importance-article)

## Evolution

### 2001: Random forests

Randomly limiting the features available at a split helps trees make different errors. Breiman also examined how prediction quality changed when a variable was scrambled.

### 2008: Conditional variable importance

The authors studied permutation importance when predictors are correlated. Permuting within suitable groups changes which information the shuffle removes.

[Carolin Strobl and colleagues](https://link.springer.com/article/10.1186/1471-2105-9-307)

## Intuition

A fitted model already uses twenty features. To see how much it relies on one column, keep its values and scramble which row gets which value. Compare the score before and after the scramble.

\`\`\`learninglab
{"kind":"experiment","scene":"permutation-importance","control":"Third shuffled score","output":"Mean accuracy drop","labels":["Repeat 1","Repeat 2","Repeat 3"],"rows":[[0.5,0.15,0.1,0.35,0.2],[0.6,0.15,0.1,0.25,0.166666667],[0.65,0.15,0.1,0.2,0.15],[0.7,0.15,0.1,0.15,0.133333333],[0.75,0.15,0.1,0.1,0.116666667],[0.8,0.15,0.1,0.05,0.1],[0.85,0.15,0.1,0,0.0833333333],[0.9,0.15,0.1,-0.05,0.0666666667],[1,0.15,0.1,-0.15,0.0333333333]]}
\`\`\`

### Which column does a trained model rely on?

The model scores 0.85 on held-out rows. Shuffle one feature while keeping the model fixed. Two shuffled scores are 0.70 and 0.75. Change the third.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Third shuffled score","output":"Mean accuracy drop","rows":[[0.5,0.2],[0.6,0.166666667],[0.65,0.15],[0.7,0.133333333],[0.75,0.116666667],[0.8,0.1],[0.85,0.0833333333],[0.9,0.0666666667],[1,0.0333333333]],"calculation":"Mean drop = (0.15 + 0.10 + 0.85 − {x}) / 3 ≈ {y}."}
\`\`\`

### Estimate the damage across repeated shuffles

The original accuracy is 0.85. Two shuffles produce 0.70 and 0.75. The drops are 0.15 and 0.10. At a third score of 0.80 the final drop is 0.05.

The mean drop is 0.10, or ten percentage points. Set the third score to 0.90. A negative drop on that repeat means the model did better after the shuffle. It can happen by chance.

Use a score where higher is better. For an error such as MAE measure shuffled error minus original error. If two columns duplicate each other, shuffle them together to measure how much their shared information matters.

The score function s uses a fixed fitted model. Each of the R repeats rearranges column j and keeps all other columns and the labels in their original order.

$$I_j=s(X,y)-\\frac{1}{R}\\sum_r s(X^{\\pi_j,r},y)$$

## In Practice

### Permutation in practice

Use a metric aligned with your decision, repeat the shuffle and report the spread. For a loss, measure the increase instead of the decrease.

### Where it can go wrong

Correlated columns can substitute for one another. Shuffling a group together can reveal reliance hidden by individual shuffles.

## Implementation

### Reproduce the chart

The input is **third shuffled score**. Each line prints the input, the measurements (Repeat 1, Repeat 2, Repeat 3) and the result (mean accuracy drop).

\`\`\`python
def experiment(x):
    bars = [0.85 - v for v in [0.7, 0.75, x]]
    result = sum(bars) / 3
    return bars, result

for x in [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Compare the reported standard deviations with the average drops. Repeated shuffles describe sensitivity to the random permutation. Repeat the whole fit to study sensitivity to training data.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.tree import DecisionTreeClassifier
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
from sklearn.inspection import permutation_importance
tree.fit(X, y)
r = permutation_importance(tree, test, truth, n_repeats=20, random_state=42)
print(r.importances_mean, r.importances_std)
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "permutation-importance-quiz",
  "title": "Permutation · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "permutation-importance-1",
      "type": "multiple-choice",
      "question": "Do you refit after each shuffle?",
      "options": [
        "No",
        "Yes"
      ],
      "correctAnswer": 0,
      "explanation": "The experiment measures reliance of the already fitted model."
    },
    {
      "id": "permutation-importance-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Third shuffled score” to 0.75. Which value do you get for “Mean accuracy drop” (rounded)?",
      "options": [
        "0.2",
        "0.11667"
      ],
      "correctAnswer": 1,
      "explanation": "At 0.75 the calculation gives 0.11667. The bars read repeat 1 = 0.15, repeat 2 = 0.1, repeat 3 = 0.1."
    },
    {
      "id": "permutation-importance-case",
      "type": "multiple-choice",
      "question": "A duplicate column remains untouched during a shuffle. What can happen?",
      "options": [
        "The original score must fall to zero",
        "The measured importance looks small"
      ],
      "correctAnswer": 1,
      "explanation": "The duplicate can supply the missing information."
    }
  ]
}
\`\`\`

## Summary

Shuffling breaks a column’s link to the outcome. The change in held-out performance measures how much this fitted model relies on that link.

## Glossary

- **Permutation** — A rearrangement of values among rows that preserves the column’s observed values.

## References

[scikit-learn.org · Permutation Importance](https://scikit-learn.org/stable/modules/permutation_importance.html)

## Related Concepts

Compare the drop with [tree split importance](/topic/feature-importance-article). To see how the model responds as the feature changes, inspect [partial dependence plots](/topic/partial-dependence-article).
`;export{e as default};
