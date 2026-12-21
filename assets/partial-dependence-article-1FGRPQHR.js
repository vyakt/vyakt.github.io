const e=`---
id: partial-dependence-article
title: "Partial Dependence and ICE Plots"
description: "How can an average effect hide two opposite responses?"
searchDescription: "Two stores respond differently to a discount. Compare partial dependence with individual conditional expectation plots to see what an average can hide."
heroImage: /images/lessons/partial-dependence.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - explainable-ml
timeline:
  - year: 2001
    title: Boosting as optimization
    description: Jerome Friedman
  - year: 2015
    title: Individual conditional expectation
    description: Goldstein and colleagues
---

# Partial Dependence and ICE Plots

## Prerequisites

[Feature Importance in Trees](/topic/feature-importance-article)

## Evolution

### 2001: Boosting as optimization

Gradient boosting fits successive corrections using the derivative of a loss. The same procedure can address different tasks by changing the loss and the resulting training targets.

### 2015: Individual conditional expectation

ICE plots displayed a separate response curve for each observation. Seeing individual curves exposed effects that cancelled in the average.

## Intuition

Two stores run the same discount. Bargain shoppers buy more. Customers who usually buy premium goods buy less. The average number of orders stays constant. What would a single summary curve tell the manager?

\`\`\`learninglab
{"kind":"experiment","scene":"partial-dependence","control":"Discount points","output":"Mean predicted orders","labels":["Group A","Group B"],"rows":[[0,10,20,15],[1,11,19,15],[2,12,18,15],[3,13,17,15],[4,14,16,15],[5,15,15,15],[6,16,14,15],[7,17,13,15],[8,18,12,15],[9,19,11,15],[10,20,10,15]]}
\`\`\`

### How can an average effect hide two opposite responses?

Two customer groups respond differently to a discount. One group buys more as it grows. The other buys less. Trace their predicted orders before averaging.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Discount points","output":"Mean predicted orders","rows":[[0,15],[1,15],[2,15],[3,15],[4,15],[5,15],[6,15],[7,15],[8,15],[9,15],[10,15]],"calculation":"At {x} points the predictions sum to 30. Half of that is {y} orders."}
\`\`\`

### Average the curves point by point

At zero discount the two predictions are 10 and 20. At a discount of five they are 15 and 15. At ten they are 20 and 10. All three averages equal 15.

Give the first group three quarters of the population instead. The new average is 0.75(10+x) + 0.25(20−x) = 12.5 + 0.5x. Changing the population changes the apparent effect.

Subtract each row’s prediction at zero from its whole curve. The resulting changes are +x and −x. Centering makes the opposing slopes easy to see even when the groups have different baselines.

Set column j to z in each row. Keep the remaining measurements of row i fixed, predict with f, then average over all n rows. Repeating for several z values draws the curve.

$$PD_j(z)=\\frac1n\\sum_i f(z,x_{i,-j})$$

## In Practice

### Partial dependence in practice

Plot individual conditional expectation (ICE) curves alongside the average. Separate groups when the individual curves move in opposite directions.

### Where it can go wrong

Replacing a feature independently can create unlikely combinations. Inspect the observed feature ranges before interpreting a curve.

## Implementation

### Reproduce the chart

The input is **discount points**. Each line prints the input, the measurements (Group A, Group B) and the result (mean predicted orders).

\`\`\`python
def experiment(x):
    bars = [10 + x, 20 - x]
    result = sum(bars) / 2
    return bars, result

for x in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The example averages the predicted probability of the first class as petal length varies. Inspect a few individual flowers as well. Look for combinations of petal length and width that scarcely occur in the training rows.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.tree import DecisionTreeClassifier
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
from sklearn.inspection import partial_dependence
tree.fit(X, y)
r = partial_dependence(tree, X, features=[2])
print(r["average"][0])  # average probability for class 0
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "partial-dependence-quiz",
  "title": "Partial dependence · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "partial-dependence-1",
      "type": "multiple-choice",
      "question": "Does a flat average imply every prediction stays fixed?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "Opposing individual effects can cancel exactly."
    },
    {
      "id": "partial-dependence-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Discount points” to 5. Which value do you get for “Mean predicted orders” (rounded)?",
      "options": [
        "15",
        "16"
      ],
      "correctAnswer": 0,
      "explanation": "At 5 the calculation gives 15. The bars read group a = 15, group b = 15."
    },
    {
      "id": "partial-dependence-case",
      "type": "multiple-choice",
      "question": "The first group now accounts for 75% of customers. What happens to the average as the discount grows?",
      "options": [
        "It stays at fifteen",
        "It rises"
      ],
      "correctAnswer": 1,
      "explanation": "The positive slope has three times the weight of the negative slope."
    }
  ]
}
\`\`\`

## Summary

Each ICE curve follows one row as a feature changes. Averaging the curves gives partial dependence and can hide opposite responses in different groups.

## Glossary

- **ICE curve** — Predictions for one observation as a single input varies.

## References

[scikit-learn.org · Partial Dependence and ICE Plots](https://scikit-learn.org/stable/modules/partial_dependence.html)

## Related Concepts

For one customer’s prediction, examine [SHAP contributions](/topic/shap-article). To check whether a feature matters for accuracy across the dataset, try [permutation importance](/topic/permutation-importance-article).
`;export{e as default};
