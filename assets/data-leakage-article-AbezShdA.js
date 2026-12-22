const e=`---
id: data-leakage-article
title: "Data Leakage"
description: "Can tomorrow’s reading change yesterday’s feature?"
searchDescription: "Can Wednesday’s weather change Monday’s training data? Adjust a future reading to expose data leakage during scaling and learn how to prevent it."
heroImage: /images/lessons/data-leakage.svg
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
    title: Leakage in data mining
    description: Kaufman and colleagues
---

# Data Leakage

## Prerequisites

[Cross-Validation](/topic/cross-validation-article)

## Evolution

### 1995: Resampling for model selection

Kohavi compared cross-validation and bootstrap estimates on classification problems. Fold construction and sample size affected the reliability of estimated accuracy.

### 2012: Leakage in data mining

The authors described how information about a target can enter a modelling process in ways that fail at prediction time. The time at which a field becomes available is often decisive.

[Kaufman and colleagues](https://cris.tau.ac.il/en/publications/leakage-in-data-mining-formulation-detection-and-avoidance-2/)

## Intuition

Imagine rebuilding a weather model on Monday. If Wednesday’s reading changes the inputs you feed the model on Monday, something in the pipeline has seen the future.

\`\`\`learninglab
{"kind":"experiment","scene":"data-leakage","control":"Future maximum","output":"Leaked value of 20","labels":["Training only","All rows"],"rows":[[20,1,1,1],[25,1,0.666666667,0.666666667],[30,1,0.5,0.5],[40,1,0.333333333,0.333333333],[50,1,0.25,0.25],[60,1,0.2,0.2],[80,1,0.142857143,0.142857143]]}
\`\`\`

### Can tomorrow’s reading change yesterday’s feature?

Training temperatures are 10 and 20 degrees. A later test observation sets a new high. Watch where 20 lands if you let that future value set the scale.

Using the training range of 10 to 20 maps 20 to 1. If tomorrow brings 30 and you refit on all three days, yesterday’s 20 becomes 0.5. Fit [the scaler](/topic/feature-scaling-article) once on the training dates and let future observations fall outside that range.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Future maximum","output":"Leaked value of 20","rows":[[20,1],[25,0.666666667],[30,0.5],[40,0.333333333],[50,0.25],[60,0.2],[80,0.142857143]],"calculation":"Leaked value for the training maximum = 10 / ({x} − 10) ≈ {y}."}
\`\`\`

### Rewind the scaler to training day

The training range is 10 to 20. Subtract 10 and divide by 10. The warmest training day maps to one. A later reading of 50 should map to four under this rule.

If we include that future reading while fitting the scaler, the range becomes 40. The very same training observation of 20 now maps to 0.25. Its representation depends on the [test set](/topic/training-test-data-article).

This is a useful audit. Freeze the training rows and perturb only the test rows. The fitted parameters, selected columns and transformed training matrix should stay fixed.

M denotes the largest value seen after training. Its appearance in the second denominator is the telltale sign. The training-only result has no dependence on M.

$$u_{\\rm train}=\\frac{20-10}{20-10},\\qquad u_{\\rm leaked}=\\frac{20-10}{M-10}$$

## In Practice

### Leakage in practice

Write the prediction timestamp next to each feature.

Split before fitting imputers, selectors and scalers. Ensure every record for a customer stays on the correct side of a group split.

### Where it can go wrong

A field created after an outcome can reveal the answer even when the split is perfect. Audit unusually strong features with the people producing the data.

## Implementation

### Reproduce the chart

The input is **future maximum**. Each line prints the input, the measurements (Training only, All rows) and the result (leaked value of 20).

\`\`\`python
def experiment(x):
    bars = [1, 10 / (x - 10)]
    result = bars[1]
    return bars, result

for x in [20, 25, 30, 40, 50, 60, 80]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The pipeline fits a new scaler inside each fold. Try adding feature selection inside the same pipeline. Even a transformation that never reads the labels can leak information about the future distribution.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
model = make_pipeline(StandardScaler(), KNeighborsClassifier())
print(cross_val_score(model, X, y, cv=5))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "data-leakage-quiz",
  "title": "Leakage · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "data-leakage-1",
      "type": "multiple-choice",
      "question": "Does a scaler need labels to leak information?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "Even the feature range can disclose information about the test period."
    },
    {
      "id": "data-leakage-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Future maximum” to 40. Which value do you get for “Leaked value of 20” (rounded)?",
      "options": [
        "0.33333",
        "1"
      ],
      "correctAnswer": 0,
      "explanation": "At 40 the calculation gives 0.33333. The bars read training only = 1, all rows = 0.33333."
    },
    {
      "id": "data-leakage-case",
      "type": "multiple-choice",
      "question": "What should happen to the training representation if only future test rows change?",
      "options": [
        "It should follow the new test maximum",
        "It should stay fixed"
      ],
      "correctAnswer": 1,
      "explanation": "Training transformations should depend only on the training fold."
    }
  ]
}
\`\`\`

## Summary

Decide when a prediction would be made. Then reconstruct every input using only information available at that moment.

## Glossary

- **Leakage** — Information reaching training or evaluation that would be unavailable at prediction time.

## References

[scikit-learn.org · Data Leakage](https://scikit-learn.org/stable/common_pitfalls.html)

## Related Concepts

Make the [train and test split](/topic/training-test-data-article) first. Then fit [scaling](/topic/feature-scaling-article) on the training rows and apply the same transformation to held-out rows in the [ML Lab](/ml-lab).
`;export{e as default};
