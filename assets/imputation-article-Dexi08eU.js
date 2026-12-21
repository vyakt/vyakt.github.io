const e=`---
id: imputation-article
title: "Missing Values and Imputation"
description: "A sensor drops one reading. What should fill the gap?"
searchDescription: "Fill a missing sensor reading with a mean or median. Change the largest reading and see which imputation method is more sensitive to an extreme value."
heroImage: /images/lessons/imputation.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - data-preparation
timeline:
  - year: 1976
    title: Why a value went missing
    description: Donald Rubin
  - year: 1987
    title: Several plausible completions
    description: Donald Rubin
---

# Missing Values and Imputation

## Prerequisites

[Exploratory Data Analysis](/topic/eda-article)

## Evolution

### 1976: Why a value went missing

Rubin distinguished different mechanisms that make observations go missing. Whether the probability of a blank depends on the unseen value changes what an analyst can infer.

### 1987: Several plausible completions

Multiple Imputation for Nonresponse in Surveys developed a way to carry uncertainty about the blanks into the final estimates by comparing several completed datasets.

[Donald Rubin](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316696)

## Intuition

A sensor log has a blank reading. Deleting the row would also discard a timestamp and a valid pressure measurement. Filling the gap keeps them, at the cost of making an assumption about the missing value.

\`\`\`learninglab
{"kind":"experiment","scene":"imputation","control":"Largest reading","output":"Mean replacement","labels":["Mean fill","Median fill"],"rows":[[12,11.3333333,12,11.3333333],[14,12,12,12],[16,12.6666667,12,12.6666667],[20,14,12,14],[30,17.3333333,12,17.3333333],[50,24,12,24],[100,40.6666667,12,40.6666667]]}
\`\`\`

### A sensor drops one reading. What should fill the gap?

The observed readings are 10, 12 and a changing high value. Estimate a fourth reading from their mean or median. Compare the replacements as the highest reading rises.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Largest reading","output":"Mean replacement","rows":[[12,11.3333333],[14,12],[16,12.6666667],[20,14],[30,17.3333333],[50,24],[100,40.6666667]],"calculation":"Mean fill = (10 + 12 + {x}) / 3 ≈ {y}."}
\`\`\`

### A replacement can shrink the spread

Set the largest reading to 20. The three observations sum to 42. Filling with 14 leaves the mean unchanged. The gap of the inserted value from the mean is zero.

The original squared gaps add to 16 + 4 + 36 = 56. Population variance falls from 56/3 to 56/4 when you insert the mean. The extra row makes the readings look more consistent.

A median fill gives 12 instead. That choice resists a single extreme reading. Neither method can recover the true peaks if the sensor systematically switches off above a threshold.

O is the set of observed training rows. Its size is the number of readings available to estimate the fill. A completely blank training column needs a separate policy.

$$\\hat x_{\\rm missing}=\\frac{1}{|O|}\\sum_{i\\in O}x_i$$

## In Practice

### Imputation in practice

Fit the replacement inside each training fold. Keep a binary missingness flag when a failed measurement may carry useful information. Compare with a neighbor-based imputer.

### Where it can go wrong

A sensor that fails only during extreme heat leaves a biased sample. Neither simple replacement recovers those extremes.

## Implementation

### Reproduce the chart

The input is **largest reading**. Each line prints the input, the measurements (Mean fill, Median fill) and the result (mean replacement).

\`\`\`python
def experiment(x):
    observed = [10, 12, x]
    bars = [sum(observed) / 3, sorted(observed)[1]]
    result = bars[0]
    return bars, result

for x in [12, 14, 16, 20, 30, 50, 100]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The indicator column marks the rows that received a replacement. Hide a few known training values and measure the recovery error. Use separate checks for outages caused by high readings.

\`\`\`python
from sklearn.impute import SimpleImputer
fill = SimpleImputer(strategy="median", add_indicator=True)
fill.fit([[1], [3], [20], [float("nan")]])
print(fill.transform([[float("nan")], [4]]))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "imputation-quiz",
  "title": "Imputation · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "imputation-1",
      "type": "multiple-choice",
      "question": "Where should a validation row get its fill value?",
      "options": [
        "From all validation rows",
        "From the training fold"
      ],
      "correctAnswer": 1,
      "explanation": "The validation fold represents unseen data."
    },
    {
      "id": "imputation-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Largest reading” to 20. Which value do you get for “Mean replacement” (rounded)?",
      "options": [
        "14",
        "11.333"
      ],
      "correctAnswer": 0,
      "explanation": "At 20 the calculation gives 14. The bars read mean fill = 14, median fill = 12."
    },
    {
      "id": "imputation-case",
      "type": "multiple-choice",
      "question": "Why does a mean-filled column look more consistent?",
      "options": [
        "The inserted rows contribute zero squared deviation",
        "The sensor measured more accurately"
      ],
      "correctAnswer": 0,
      "explanation": "The sum of squared deviations stays fixed while the denominator grows."
    }
  ]
}
\`\`\`

## Summary

A missing reading can carry information. Compare a model that uses the filled column alone with one that also knows which readings were missing.

## Glossary

- **Missingness indicator** — A feature set to one when the original cell was empty.

## References

[scikit-learn.org · Missing Values and Imputation](https://scikit-learn.org/stable/modules/impute.html)

## Related Concepts

Inspect the [outliers](/topic/outliers-article) that move the mean. In the [ML Lab](/ml-lab), fit the replacement value on training data to avoid [leakage](/topic/data-leakage-article).
`;export{e as default};
