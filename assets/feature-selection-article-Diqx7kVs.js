const e=`---
id: feature-selection-article
title: "Feature Selection"
description: Which measurements are worth collecting? Keep one original column and check how well it tracks a target.
searchDescription: "Which columns are worth keeping? Measure how an original feature tracks the target and compare selecting variables with combining them into components."
heroImage: /images/lessons/feature-selection.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - feature_selection
timeline:
  - year: 1996
    title: Sparse regression
    description: Robert Tibshirani
  - year: 1997
    title: Searching subsets
    description: Kohavi and John
---

# Feature Selection

## Prerequisites

[Vectors Matrices](/topic/vectors-matrices-article) · [Training Test Data](/topic/training-test-data-article)

## Evolution

### 1996: Sparse regression

The lasso estimates regression weights and can set some of them to zero. The retained features are selected during fitting.

### 1997: Searching subsets

Wrapper methods compare feature subsets through the performance of a chosen prediction algorithm. The search itself needs validation.

## Intuition

\`\`\`learninglab
{"kind":"select"}
\`\`\`

### Keep one measurement

These are the eight rows from [PCA](/topic/pca-article). Imagine you can afford one sensor. For this exercise the target is the x reading. Keep x, then keep y.

Either choice preserves half of the total feature variation. Look at the correlation with the target. Why does keeping x win?

A selection method returns column names. You can drop the unused sensor. A principal component can use both sensors to produce one output. You may still need to collect both measurements.

## Mathematics

\`\`\`learninglab
{"kind":"selection"}
\`\`\`

### A filter you can calculate

For centered columns $x$ and $y$, Pearson correlation is

$$r=\\frac{\\sum_i x_i y_i}{\\sqrt{\\sum_i x_i^2\\sum_i y_i^2}}.$$

The numerator here is 24. Each sum of squares is 28. If the target equals y, x has correlation $24/28=0.857$ with it. If the target equals x, that score is 1.

Move the target slider halfway. The target is now $(x+y)/2$. The two columns tie. A filter that ranks them one at a time has no reason to prefer either one.

### What the filter misses

Suppose the target is 1 when two independent fair bits differ. Each bit alone gives a 50% chance of a positive answer. Both bits together give the answer every time. A univariate ranking can miss this interaction.

### Why two weak features can be strong together

Consider four rows with binary inputs (0,0), (0,1), (1,0) and (1,1). Assign a positive label exactly when the two inputs differ. Each individual input is one equally often among positive and negative rows.

A filter using only marginal correlation sees a score of zero for both inputs. Their absolute difference, however, reproduces the label exactly. A tree with two levels can also represent this interaction.

A wrapper that starts with no features and demands an immediate improvement can stop before testing the pair. Include plausible interactions in the candidate set or compare with a model that can use pairs directly.

## In Practice

### Three ways to choose

- **Filter**. Rank each column by a statistic such as absolute correlation. This works well as a quick first pass on wide tables.
- **Wrapper**. Add or remove columns and measure the change in validation score. Recursive feature elimination repeatedly refits a model after removing weak features.
- **Embedded selection**. Fit a lasso or a tree model and use its learned weights or importances to choose features.

### Guard against leakage

Keep the final test split aside. Fit the selector inside [cross-validation](/topic/cross-validation-article). Tune the number of features on those folds. Check how often each column survives when you resample the training rows.

Two interchangeable columns may take turns. Compare small subsets on cost, availability at prediction time and accuracy. A field recorded after the event should never enter the candidate list.

### Measure the cost of collecting a column

For each candidate subset record validation error, acquisition cost and how often the data arrive late. A model that loses a fraction of a point in accuracy may still be preferable if it works before an expensive measurement arrives.

## Implementation

### Compare feature names with component directions

\`\`\`python
import numpy as np
X = np.array([[-3,-2],[-2,-3],[-1,0],[0,-1],[0,1],[1,0],[2,3],[3,2]], dtype=float)
target = X[:, 0]
print("Correlations", np.corrcoef(X.T, target)[-1, :2])
\`\`\`

### Choose the number of features within each fold

\`\`\`python
from sklearn.datasets import load_diabetes
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
X, y = load_diabetes(as_frame=True, scaled=False, return_X_y=True)
train, test, labels, truth = train_test_split(X, y, random_state=7)
pipe = make_pipeline(SelectKBest(f_regression), StandardScaler(), Ridge())
search = GridSearchCV(pipe, {"selectkbest__k": [2, 5, "all"]},
                      cv=5, scoring="neg_mean_absolute_error")
search.fit(train, labels)
keep = search.best_estimator_[0].get_support()
print(train.columns[keep].tolist())
print("Test MAE", -search.score(test, truth))
\`\`\`

The all-columns setting is your baseline. Repeat with a different split to see whether the same measurements survive.

## Test Yourself

\`\`\`quiz
{
  "id": "feature-selection-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "feature-selection-0",
      "type": "multiple-choice",
      "question": "What does a selector return?",
      "options": [
        "Only rotated coordinates",
        "New labels",
        "Original columns"
      ],
      "correctAnswer": 2,
      "explanation": "The selected features keep their original meanings."
    },
    {
      "id": "feature-selection-1",
      "type": "multiple-choice",
      "question": "Where does a supervised selector belong?",
      "options": [
        "Inside each training fold",
        "Before making the split",
        "On the test set"
      ],
      "correctAnswer": 0,
      "explanation": "Ranking features can use the target. The validation answers must stay hidden."
    },
    {
      "id": "feature-selection-2",
      "type": "multiple-choice",
      "question": "Two columns are near copies. What might happen?",
      "options": [
        "Both must always be selected",
        "Their ranks can swap across samples",
        "Neither can predict anything"
      ],
      "correctAnswer": 1,
      "explanation": "Small sample differences can break a near tie."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Choose features inside the training process. Compare with all columns and check that the selected measurements will be available when predictions are made.

## Glossary

- **Filter**. A score used to rank input columns.
- **Wrapper**. A search that evaluates subsets using a fitted model.
- **Embedded selection**. Selecting variables as part of model fitting.

## References

[Scikit-learn guide to Feature Selection](https://scikit-learn.org/stable/modules/feature_selection.html)

## Related Concepts

[Lasso regression](/topic/regularized-regression-article) can drop a column by setting its coefficient to zero. [PCA](/topic/pca-article) keeps directions built from combinations of columns.
`;export{e as default};
