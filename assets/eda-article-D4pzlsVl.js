const e=`---
id: eda-article
title: "Exploratory Data Analysis"
description: "Did customers really spend more this week?"
searchDescription: "One large purchase can change a shop’s average basket size. Explore the mean, median and raw rows to decide what changed before fitting a model."
heroImage: /images/lessons/eda.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - data-preparation
timeline:
  - year: 1962
    title: The future of data analysis
    description: John Tukey
  - year: 1977
    title: Exploring before modelling
    description: John Tukey
---

# Exploratory Data Analysis

## Prerequisites

[From Real-World Data to Machine Learning](/topic/intro-to-data-article)

## Evolution

### 1962: The future of data analysis

Tukey argued for treating data analysis as an empirical discipline. Finding structure and checking assumptions deserved attention alongside testing formal hypotheses.

### 1977: Exploring before modelling

Exploratory Data Analysis collected practical ways to inspect shape, spread and unusual values. A resistant summary can keep one extreme measurement from dominating the first description.

## Intuition

A shop reports a sudden increase in average basket size. Before announcing a change in customer habits, check how many customers are responsible for it.

\`\`\`learninglab
{"kind":"experiment","scene":"eda","control":"Last basket","output":"Mean minus median","labels":["Mean","Median"],"rows":[[12,10,10,0],[15,10.6,10,0.6],[20,11.6,10,1.6],[30,13.6,10,3.6],[50,17.6,10,7.6],[80,23.6,10,13.6],[120,31.6,10,21.6]]}
\`\`\`

### Did customers really spend more this week?

Basket totals are 8, 9, 10, 11 and one changing amount. Move the last purchase upward. Compare the mean with the middle purchase before choosing a headline.

Try 12 as the last purchase, then 112. The mean jumps from 10 to 30, while the median remains 10. Check the receipt before excluding that [outlier](/topic/outliers-article). A genuine bulk sale and a typing error call for different decisions.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Last basket","output":"Mean minus median","rows":[[12,0],[15,0.6],[20,1.6],[30,3.6],[50,7.6],[80,13.6],[120,21.6]],"calculation":"Mean minus median = (38 + {x}) / 5 − 10 ≈ {y}."}
\`\`\`

### Measure one purchase’s influence

Start with a final basket of 12. The total is 50, the mean is 10 and the third sorted value is 10. That third position determines the median.

Replace 12 with 120. The mean rises by (120−12)/5 = 21.6. The new mean is 31.6. Four of the five customers spent less than a third of that amount.

The median stays put because the new basket still occupies the last position. Plot the individual amounts and label that row by store. A second business process may be hiding in the same column.

The four fixed baskets contribute 38. With x at least 12 the middle value stays ten. Every five extra units spent on the last basket add one unit to the gap.

$$\\bar x-\\operatorname{median}(x)=\\frac{38+x}{5}-10$$

## In Practice

### EDA in practice

Start with row counts, column types, missing counts and duplicates. Draw the distribution of each measurement. Then compare it across customer segments and dates.

### Where it can go wrong

A jump in the average might reflect a wholesale order mixed into a retail file. Check the record against its source before excluding it.

## Implementation

### Reproduce the chart

The input is **last basket**. Each line prints the input, the measurements (Mean, Median) and the result (mean minus median).

\`\`\`python
def experiment(x):
    data = [8, 9, 10, 11, x]
    bars = [sum(data) / 5, sorted(data)[2]]
    result = bars[0] - bars[1]
    return bars, result

for x in [12, 15, 20, 30, 50, 80, 120]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Read the missing counts first. One store has fewer usable transactions. Compare the two largest purchases with the store summaries, then decide whether you need a separate report for bulk orders.

\`\`\`python
import pandas as pd
baskets = pd.DataFrame({"store":["A","A","A","B","B","B"],
                        "total":[8, 9, 10, 11, None, 120]})
print(baskets.isna().sum())
print(baskets.groupby("store").total.agg(["count","mean","median"]))
print(baskets.nlargest(2, "total"))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "eda-quiz",
  "title": "EDA · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "eda-1",
      "type": "multiple-choice",
      "question": "Which statistic resists a single large basket here?",
      "options": [
        "Median",
        "Mean"
      ],
      "correctAnswer": 0,
      "explanation": "The third value stays fixed when the largest value grows."
    },
    {
      "id": "eda-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Last basket” to 30. Which value do you get for “Mean minus median” (rounded)?",
      "options": [
        "0",
        "3.6"
      ],
      "correctAnswer": 1,
      "explanation": "At 30 the calculation gives 3.6. The bars read mean = 13.6, median = 10."
    },
    {
      "id": "eda-case",
      "type": "multiple-choice",
      "question": "The mean rises while four of five purchases remain fixed. Which row should you inspect first?",
      "options": [
        "The changed purchase and its receipt",
        "The observation closest to the mean"
      ],
      "correctAnswer": 0,
      "explanation": "A single bulk order can change the reported mean considerably."
    }
  ]
}
\`\`\`

## Summary

Sort the largest baskets and open the original transactions. A wholesale order and a misplaced decimal can look identical on a histogram.

## Glossary

- **EDA** — Inspecting the structure, distributions and relationships in a dataset before modelling.

## References

[itl.nist.gov · Exploratory Data Analysis](https://www.itl.nist.gov/div898/handbook/eda/eda.htm)

## Related Concepts

Inspect [outliers](/topic/outliers-article) before changing unusual purchases. When a value is missing entirely, compare [imputation methods](/topic/imputation-article) and their effect on the distribution.
`;export{e as default};
