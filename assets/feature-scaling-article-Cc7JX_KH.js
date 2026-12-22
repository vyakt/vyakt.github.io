const n=`---
id: feature-scaling-article
title: "Normalization and Standardization"
description: "What does a score of 65 mean on two scales?"
searchDescription: "Compare min-max normalization and standardization. Change a score, calculate its z-score and see how different units affect nearest neighbors."
heroImage: /images/lessons/feature-scaling.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - data-preparation
timeline:
  - year: 1967
    title: Nearest-neighbor classification
    description: Thomas Cover and Peter Hart
  - year: 2011
    title: A common modelling interface
    description: Fabian Pedregosa and colleagues
---

# Normalization and Standardization

## Prerequisites

[Mean, Variance and Standard Deviation](/topic/mean-variance-article)

## Evolution

### 1967: Nearest-neighbor classification

Cover and Hart analyzed the error of assigning a query its nearest observation’s class. Their analysis highlighted the importance of the neighborhood around a query.

### 2011: A common modelling interface

The scikit-learn paper described a shared Python interface for fitting estimators and transforming arrays. A fitted preprocessing step could travel with the model that needed it.

[Fabian Pedregosa and colleagues](https://scikit-learn.org/1.4/about.html)

## Intuition

A neighbor model compares salary in rupees and age in years. A difference of ₹500 can outweigh a difference of twenty years. Rescaling is one way to decide how much each column contributes.

\`\`\`learninglab
{"kind":"experiment","scene":"feature-scaling","control":"Score","output":"Z-score","labels":["Min–max","Z-score"],"rows":[[5,-0.25,-3,-3],[20,0,-2,-2],[35,0.25,-1,-1],[50,0.5,0,0],[65,0.75,1,1],[80,1,2,2],[95,1.25,3,3]]}
\`\`\`

### What does a score of 65 mean on two scales?

The training scores have minimum 20, maximum 80, mean 50 and standard deviation 15. Compare a score’s position within the range with its distance from the mean.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Score","output":"Z-score","rows":[[5,-3],[20,-2],[35,-1],[50,0],[65,1],[80,2],[95,3]],"calculation":"z = ({x} − 50) / 15 ≈ {y}."}
\`\`\`

### Choose a reference point and a unit

Subtract the minimum of 20 from a score of 65. The remaining 45 spans three quarters of the observed range of 60. The min–max score is 0.75.

Now use 50 as the origin and 15 as one unit. The same score sits one standard deviation above the mean. A score of 35 has a z-score of −1.

Try 95. The min–max score is 1.25. The training maximum has stayed at 80. A value above one is useful evidence that a future observation exceeded the fitted range.

The training minimum a and maximum b determine the first scale. The mean μ and standard deviation σ determine the second. A constant column has a zero denominator in both rules.

$$u=\\frac{x-a}{b-a},\\qquad z=\\frac{x-\\mu}{\\sigma}$$

## In Practice

### Scaling in practice

Scale columns before comparing distances with [KNN](/topic/knn-article). For documents, normalizing a whole row to unit length serves a different purpose. It removes the effect of document length.

### Where it can go wrong

Handle constant columns explicitly. Even a single extreme observation can compress most min–max values into a narrow band.

## Implementation

### Reproduce the chart

The input is **score**. Each line prints the input, the measurements (Min–max, Z-score) and the result (z-score).

\`\`\`python
def experiment(x):
    bars = [(x - 20) / 60, (x - 50) / 15]
    result = bars[1]
    return bars, result

for x in [5, 20, 35, 50, 65, 80, 95]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The code learns its own spread from four observations. Its mean and range agree with the chart. Its standard deviation is √500, so the z-score differs. Inspect the fitted scales before applying the transformation to new data.

\`\`\`python
from sklearn.preprocessing import StandardScaler, MinMaxScaler
for scaler in [StandardScaler(), MinMaxScaler()]:
    scaler.fit([[20], [40], [60], [80]])
    print(scaler.transform([[65], [95]]))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "feature-scaling-quiz",
  "title": "Scaling · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "feature-scaling-1",
      "type": "multiple-choice",
      "question": "Which score has z equal to zero?",
      "options": [
        "20",
        "50"
      ],
      "correctAnswer": 1,
      "explanation": "The mean is 50. A score of 50 has a deviation of 50 − 50 = 0, so dividing by the standard deviation gives zero."
    },
    {
      "id": "feature-scaling-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Score” to 50. Which value do you get for “Z-score” (rounded)?",
      "options": [
        "0",
        "-3"
      ],
      "correctAnswer": 0,
      "explanation": "At 50 the calculation gives 0. The bars read min–max = 0.5, z-score = 0."
    },
    {
      "id": "feature-scaling-case",
      "type": "multiple-choice",
      "question": "A future score exceeds the training maximum. What should you usually do at prediction time?",
      "options": [
        "Apply the saved scaler and inspect the unusual value",
        "Refit on that observation"
      ],
      "correctAnswer": 0,
      "explanation": "Refitting changes the coordinate system the model learned."
    }
  ]
}
\`\`\`

## Summary

A z-score of 1 places a value one training standard deviation above the mean. A min–max score of 1 puts it at the training maximum.

## Glossary

- **Z-score** — The signed number of standard deviations from the training mean.

## References

[scikit-learn.org · Normalization and Standardization](https://scikit-learn.org/stable/modules/preprocessing.html)

## Related Concepts

Run the same data with different scaling settings in the [ML Lab](/ml-lab). Compare the [nearest neighbors](/topic/knn-article) and check that the scaler avoids [data leakage](/topic/data-leakage-article).
`;export{n as default};
