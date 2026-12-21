const e=`---
id: lda-qda-article
title: "Linear and Quadratic Discriminant Analysis"
description: Two production lines make parts of different sizes. Which line most likely made the part you measured?
searchDescription: "Classify parts from two production lines. Compare the boundaries produced by linear and quadratic discriminant analysis when the classes have different spreads."
heroImage: /images/lessons/lda-qda.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - lda_qda
timeline:
  - year: 1936
    title: Discriminating between groups
    description: Ronald Fisher
  - year: 1989
    title: Regularizing the covariance
    description: Jerome Friedman
---

# Linear and Quadratic Discriminant Analysis

## Prerequisites

[Probability](/topic/probability-article) · [Vectors Matrices](/topic/vectors-matrices-article)

## Evolution

### 1936: Discriminating between groups

Fisher looked for a projection that separated species relative to the spread within each species. The iris measurements in the Python example come from this setting.

### 1989: Regularizing the covariance

Regularized discriminant analysis explored compromises between a common covariance and a separate estimate for each group.

## Intuition

\`\`\`learninglab
{"kind":"sharedcov"}
\`\`\`

### Which curve fits this measurement?

Imagine equal numbers of parts from two lines. A averages −1 on a centered scale. B averages +1. Both have a standard deviation of 1.

At zero, either source is equally plausible. Move right. B becomes more likely. Move left and A wins. A single cut at zero separates the two decisions.

Linear discriminant analysis (LDA) uses the same spread for both classes. What if B sometimes produces unusually small parts too? Open Mathematics and try −6.

## Mathematics

\`\`\`learninglab
{"kind":"separatecov"}
\`\`\`

### Two ways to estimate the spread

Quadratic discriminant analysis (QDA) lets each class have its own covariance. In one dimension this is the variance. We doubled B’s standard deviation to 2 in the second chart.

With equal priors, take the natural log of the ratio of the two normal densities. The result is the log odds for B.

$$s(x)=\\frac{(x+1)^2}{2}-\\frac{(x-1)^2}{8}-\\log 2$$

At zero we get about −0.318. A wins. At −6 we get about 5.68. B wins because its wider distribution gives more weight to extreme readings.

Set both standard deviations to 1. The squared terms cancel, leaving $s(x)=2x$. In several dimensions a shared covariance cancels the quadratic terms in the same way.

### Why equal variances give one crossing

Take class means of −1 and 1 with a common variance of one. Equal priors give a log density ratio of ((x+1)²−(x−1)²)/2. Expanding cancels both squared terms and leaves 2x.

The classes tie at zero. If the class centered at 1 is three times as common, add log 3 to its score. The crossing shifts left to −log(3)/2. A change of prior moves the threshold.

With unequal variances the squared terms have different coefficients. They survive subtraction. A broader class can win in both tails while the narrow class wins near its mean. This explains the second boundary in a quadratic fit.

## In Practice

### How much data do you have per class?

With ten features a symmetric [covariance](/topic/covariance-article) has 55 distinct entries. QDA estimates those entries for each class. A rare class may have too few examples to estimate them reliably.

Compare LDA with a shrinkage estimate and QDA with regularized covariances. Inspect class-specific errors. A highly correlated copy of an existing column can make the covariance singular.

### Diagnose a singular covariance

Print the number of observations in each class and the rank of its centered matrix. Duplicate measurements can make a covariance singular even with plenty of rows.

Compare shrinkage, feature removal and a shared covariance on identical folds.

## Implementation

### Fit both rules to flower measurements

\`\`\`python
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
from sklearn.model_selection import cross_val_score
X, y = load_iris(return_X_y=True)
for model in [LDA(), LDA(solver="lsqr", shrinkage="auto"), QDA(reg_param=0.1)]:
    scores = cross_val_score(model, X, y, cv=5)
    print(model, scores.round(3), scores.mean().round(3))
\`\`\`

Look at the spread across folds. One flower can change a small fold’s score noticeably.

## Test Yourself

\`\`\`quiz
{
  "id": "lda-qda-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "lda-qda-0",
      "type": "multiple-choice",
      "question": "What does LDA share across classes?",
      "options": [
        "Class means",
        "Covariance",
        "Class names"
      ],
      "correctAnswer": 1,
      "explanation": "Each class has its own mean and uses a common covariance."
    },
    {
      "id": "lda-qda-1",
      "type": "multiple-choice",
      "question": "Which model allows a wider distribution for B?",
      "options": [
        "Only LDA",
        "Neither",
        "QDA"
      ],
      "correctAnswer": 2,
      "explanation": "QDA estimates a covariance for each class."
    },
    {
      "id": "lda-qda-2",
      "type": "multiple-choice",
      "question": "What makes QDA fragile?",
      "options": [
        "Few samples per class",
        "Many independent test rows",
        "A common unit of measurement"
      ],
      "correctAnswer": 0,
      "explanation": "Each class must supply enough observations to estimate its own covariance."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Estimate class distributions and compare their scores. Shared covariance gives a linear boundary. Separate covariances can give curved boundaries.

## Glossary

- **Discriminant score**. A number used to choose between classes.
- **Covariance matrix**. The variances and pairwise covariances of the features.
- **Shrinkage**. Moving an estimate toward a simpler, more stable one.

## References

[Scikit-learn guide to Linear and Quadratic Discriminant Analysis](https://scikit-learn.org/stable/modules/lda_qda.html)

## Related Concepts

Study [covariance](/topic/covariance-article) to understand the shape of each class. Compare the resulting rule with [logistic regression](/topic/logistic-regression-article), which estimates the class probability directly.
`;export{e as default};
