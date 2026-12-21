const e=`---
id: hyperparameter-search-article
title: "Hyperparameter Tuning: Grid, Random and Bayesian Search"
description: "How likely is a search to try a useful setting?"
searchDescription: "How many settings can you test with a fixed budget? Compare grid, random and Bayesian search and calculate the chance of finding a useful setting."
heroImage: /images/lessons/hyperparameter-search.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1995
    title: Resampling for model selection
    description: Ron Kohavi
  - year: 2012
    title: Random search
    description: James Bergstra and Yoshua Bengio
---

# Hyperparameter Tuning: Grid, Random and Bayesian Search

## Prerequisites

[Cross-Validation](/topic/cross-validation-article)

## Evolution

### 1995: Resampling for model selection

Kohavi compared cross-validation and bootstrap estimates on classification problems. Fold construction and sample size affected the reliability of estimated accuracy.

### 2012: Random search

Bergstra and Bengio examined why random trials can use a small tuning budget well. A grid may spend most of its budget repeating the same few values of an important setting.

[James Bergstra and Yoshua Bengio](https://jmlr.csail.mit.edu/papers/volume13/bergstra12a/bergstra12a.pdf)

## Intuition

You have time for twenty fits. A fine grid over one parameter may leave no budget to try another. Decide what one trial is likely to teach you before choosing where to spend it.

\`\`\`learninglab
{"kind":"experiment","scene":"hyperparameter-search","control":"Trials","output":"Chance of a hit","labels":["All miss","At least one hit"],"rows":[[1,0.9,0.1,0.1],[2,0.81,0.19,0.19],[3,0.729,0.271,0.271],[5,0.59049,0.40951,0.40951],[8,0.43046721,0.56953279,0.56953279],[10,0.34867844,0.65132156,0.65132156],[15,0.205891132,0.794108868,0.794108868],[20,0.121576655,0.878423345,0.878423345],[30,0.0423911583,0.957608842,0.957608842],[50,0.00515377521,0.994846225,0.994846225]]}
\`\`\`

### How likely is a search to try a useful setting?

Suppose 10% of a search space works well. Add independent random trials. Watch the chance that every trial misses fall.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Trials","output":"Chance of a hit","rows":[[1,0.1],[2,0.19],[3,0.271],[5,0.40951],[8,0.56953279],[10,0.65132156],[15,0.794108868],[20,0.878423345],[30,0.957608842],[50,0.994846225]],"calculation":"Chance of at least one hit = 1 − 0.9 raised to {x} ≈ {y}."}
\`\`\`

### How likely is a useful draw?

A single random draw misses the useful region with probability 0.9. If the next draw is independent, missing twice has probability 0.81. The complement is the chance of at least one hit.

After ten draws the hit probability is about 65%. To reach 95%, solve 0.9 raised to n ≤ 0.05. Taking logs gives n ≥ log(0.05)/log(0.9). Round up to 29.

A grid deliberately covers listed combinations. Bayesian search fits a model to past results and selects the next trial by weighing promise against uncertainty. Those dependent choices no longer follow the calculation above.

The useful region has probability p under the chosen sampling rule. Trial count n enters as an exponent because each independent miss multiplies the remaining miss probability by the same factor.

$$P(\\text{hit by }n)=1-(1-p)^n$$

## In Practice

### Tuning in practice

Use a grid for a few meaningful combinations.

Random search covers more distinct values along important dimensions. Bayesian search fits a surrogate to earlier trials and balances promising values against uncertain regions.

### Where it can go wrong

The winning validation score benefits from repeated comparisons. Report performance on a separate [test set](/topic/training-test-data-article) or use nested cross-validation.

## Implementation

### Reproduce the chart

The input is **trials**. Each line prints the input, the measurements (All miss, At least one hit) and the result (chance of a hit).

\`\`\`python
def experiment(x):
    miss = 0.9 ** x
    bars = [miss, 1 - miss]
    result = bars[1]
    return bars, result

for x in [1, 2, 3, 5, 8, 10, 15, 20, 30, 50]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Four depths across four folds require sixteen fits plus the final refit. Compare the fold spread in search.cv_results_ before picking a deeper tree for a small improvement.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.tree import DecisionTreeClassifier
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
from sklearn.model_selection import GridSearchCV
search = GridSearchCV(tree, {"max_depth": [1, 2, 3, 4]}, cv=4).fit(X, y)
print(search.best_params_, search.score(test, truth))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "hyperparameter-search-quiz",
  "title": "Tuning · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "hyperparameter-search-1",
      "type": "multiple-choice",
      "question": "Is success guaranteed after ten random trials here?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "The probability of ten consecutive misses remains positive."
    },
    {
      "id": "hyperparameter-search-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Trials” to 10. Which value do you get for “Chance of a hit” (rounded)?",
      "options": [
        "0.65132",
        "0.1"
      ],
      "correctAnswer": 0,
      "explanation": "At 10 the calculation gives 0.65132. The bars read all miss = 0.34868, at least one hit = 0.65132."
    },
    {
      "id": "hyperparameter-search-case",
      "type": "multiple-choice",
      "question": "A search compares four depths in four folds. How many fits are needed before the final refit?",
      "options": [
        "16",
        "8"
      ],
      "correctAnswer": 0,
      "explanation": "Each candidate is trained separately in every fold."
    }
  ]
}
\`\`\`

## Summary

Each search trial spends part of the validation budget. Freeze the final settings before using the held-out test set.

## Glossary

- **Hyperparameter** — A setting selected outside the ordinary parameter fit.

## References

[scikit-learn.org · Hyperparameter Tuning: Grid, Random and Bayesian Search](https://scikit-learn.org/stable/modules/grid_search.html)

## Related Concepts

Use [cross-validation](/topic/cross-validation-article) to score each setting, then reserve [test data](/topic/training-test-data-article) for one final evaluation after tuning.
`;export{e as default};
