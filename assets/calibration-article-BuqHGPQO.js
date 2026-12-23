const e=`---
id: calibration-article
title: "Probability Calibration"
description: "A weather app forecasts an 80% chance of rain. The café owner has saved ten such forecasts. How should she check them?"
searchDescription: "Group rain forecasts, build a reliability diagram and calculate a Brier score. Fit a probability correction on one set of days and check it on fresh observations."
heroImage: /images/lessons/calibration.svg
duration: 25
difficulty: intermediate
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1950
    title: Scoring probability forecasts
    description: Glenn Brier
  - year: 2005
    title: Comparing calibrated classifiers
    description: Alexandru Niculescu-Mizil and Rich Caruana
---

# Probability Calibration

## Prerequisites

You need percentages and averages. We will score forecasts using a record of rainy and dry days.

## Evolution

### 1950: Scoring probability forecasts

Brier proposed scoring forecasts by squared differences between probabilities and observed events. It gave forecasters a way to assess more than the final yes-or-no decision.

[Glenn Brier](https://library.virginia.edu/data/articles/a-brief-on-brier-scores)

### 2005: Comparing calibrated classifiers

The authors compared the probability estimates produced by several learning algorithms and studied how calibration changed their quality.

## Intuition

### Introduction

A café has tables on a terrace. At eight each morning the owner checks a weather app before deciding whether to move the cushions inside.

On Monday the app gives an 80% chance of rain. The terrace stays dry. On Tuesday the same forecast appears and it rains before lunch.

The owner opens her notebook. She has recorded the probability shown at eight, before the staff set the tables. She also recorded whether it rained at the café between eight in the morning and six in the evening.

The event matters. A shower at the airport after midnight would tell her little about a forecast for the café during business hours. We will assume the app forecasts precisely the event in her notebook.

### Observed frequency

The owner finds ten days with an 80% forecast. She counts six rainy days. Use the slider to see how each additional rainy day changes the fraction.

\`\`\`learninglab
{"kind": "evaluation", "scene": "rain", "mode": "rain", "title": "Forecast and observed frequency", "reading": "Rain on six of ten days gives an observed rate of 60%. The forecast exceeds that rate by 20 percentage points. With eight rainy days the gap is zero."}
\`\`\`

The app gave the same probability to all ten days. Across those days the observed rain rate is 60%. The gap is 20 percentage points. Would the owner be justified in replacing the next 80% forecast with 60%?

Think about a second notebook. If the next ten such forecasts contain nine rainy days, the combined record would contain 15 rainy days out of 20. The rate would move from 60% to 75%.

A probability describes a pattern across comparable occasions. A dry Monday is compatible with an 80% forecast. A persistent gap across many comparable mornings gives us a reason to investigate.

### Forecast groups

The app in this example issues only three probabilities. The owner collects ten examples of each. These are illustrative observations.

| App forecast | Days | Rain | Dry | Observed rain |
| --- | ---: | ---: | ---: | ---: |
| 20% | 10 | 4 | 6 | 40% |
| 50% | 10 | 5 | 5 | 50% |
| 80% | 10 | 6 | 4 | 60% |

On average, the app forecasts rain half the time. It rained on 15 of the 30 days. The overall numbers agree. Look at the first and last rows separately. The app puts the two groups farther apart than the outcomes suggest.

We call a forecast **calibrated** when the event occurs at about its stated probability over many comparable cases at each forecast level.

## Mathematics

### Reliability diagram

Read the app probability across the horizontal axis. Read the observed fraction of rainy days up the vertical axis. The first row of the notebook gives a point at $(0.20,0.40)$. It lies above the diagonal.

\`\`\`learninglab
{"kind": "evaluation", "scene": "rain", "mode": "diagram", "title": "Reliability diagram", "reading": "The points are (0.2, 0.4), (0.5, 0.5) and (0.8, 0.6). Only the middle point is on the line of agreement. Each group contains ten days."}
\`\`\`

The diagonal marks exact agreement. Above the line the event occurs more frequently than forecast. Below it the event occurs less frequently. The distance up or down records the size of the gap.

This plot is a **reliability diagram**. Move the rainy-day count in the 80% group. Only the rightmost point moves. Its horizontal coordinate stays at 0.8 because the forecast was issued before the outcome.

Let $Y$ equal one when it rains and zero when it stays dry. Let $\\hat p$ be the forecast. In a population with a calibrated forecast, the conditional probability satisfies

$$P(Y=1\\mid\\hat p=p)=p.$$

The vertical line inside the expression means “among days with this forecast”. We estimate the probability on the left by counting rainy days in that group and dividing by the group size.

### Sampling variation

Suppose ten days are independent and the true probability on each is 0.8. We expect eight rainy days. The standard deviation of the count under these assumptions is

$$\\sqrt{np(1-p)}=\\sqrt{10\\times0.8\\times0.2}\\approx1.26\\text{ days}.$$

For the observed fraction, divide by ten. The resulting standard deviation is about 12.6 percentage points. A change of one day alone moves the plotted rate by ten points.

The probability of six or fewer rainy days under that simple model is about 12.1%. The Python section calculates it. Seeing six rain days gives a reason to collect more records before changing the app.

Rainy weather can last for days. If the outcomes are correlated, the independent-day calculation can understate the uncertainty. Keep the dates so you can check whether many observations came from the same weather system.

### Brier score

The café owner would like one number for all 30 forecasts. For each day subtract the outcome from the probability and square the difference.

On a rainy day with an 80% forecast the loss is $(0.8-1)^2=0.04$. On a dry day it is $(0.8-0)^2=0.64$. A confident forecast pays a large penalty when the other outcome occurs.

In the group with six rainy days and four dry days the total is $6\\times0.04+4\\times0.64=2.80$. The group’s mean is 0.28.

The **Brier score** for a binary event averages those squared differences across all the days. Lower is better.

$$BS=\\frac{1}{N}\\sum_{i=1}^{N}(\\hat p_i-y_i)^2=\\frac{2.8+2.5+2.8}{30}=0.27$$

The middle group contributes 2.5 because either outcome is half a unit from 0.5 and each squared error is 0.25.

### Expected Brier loss

Suppose the true chance of rain is $q$. A forecast of $p$ incurs loss $(1-p)^2$ when it rains and $p^2$ otherwise. Weight the losses by their true probabilities.

$$q(1-p)^2+(1-q)p^2=q(1-q)+(p-q)^2$$

The first term is the variation in the outcome at that true probability. The second is the penalty for reporting a different probability. It vanishes when the forecast equals $q$.

Across different groups, a model can also improve its Brier score by separating days with genuinely different chances of rain. A reliability diagram and a Brier score answer different questions.

## In Practice

### Recalibration

The owner writes a small lookup table. She replaces 20% with 40%, leaves 50% unchanged and replaces 80% with 60%. These are the rain rates in the first notebook. We will call this rule **Recalibrated**.

Select **First 30 days**. Switch between Original and Recalibrated. The corrected points sit on the diagonal. The Brier score falls from 0.2700 to about 0.2433.

\`\`\`learninglab
{"kind": "evaluation", "scene": "rain", "mode": "test", "title": "Calibration on fresh data", "reading": "The next 30 days contain three, five and seven rainy days per ten. Both the original and corrected forecasts score 0.23. A constant 50% forecast scores 0.25."}
\`\`\`

The correction used the answers from the first notebook. Agreement there follows from how we built the rule. Freeze the lookup table and choose **Fresh 30 days**.

The new notebook has three rainy days in the low group, five in the middle and seven in the high group. The original 80% forecast is ten points too high. The corrected 60% forecast is ten points too low.

The same pattern appears at the low end. Both rules now have a Brier score of 0.23. The improvement on the first notebook did not survive this check. A tie on 30 further days is still limited evidence.

### Constant forecasts

Select **Constant**. The owner issues 50% every morning. The table keeps the original groups visible for accounting. The chart combines all mornings with this one forecast into a single point.

It rained on half the days. That single point is perfectly aligned with the diagonal. Yet the forecast gives the owner no way to distinguish a relatively dry morning from a relatively wet one.

In the fresh notebook the 20% group has three rain days and the 80% group has seven. The original app preserved that ordering. The constant forecast lost it. Its Brier score is 0.25.

### Probability bins

A real app might issue 71%, 74% and 78%. There may be too few exact repeats to estimate a rate for each. Put similar predictions into intervals and show the number of observations in each interval.

Use the average forecast in the interval for the horizontal coordinate. Use the observed fraction for the vertical coordinate. Wide intervals can hide opposing gaps. Narrow intervals can contain only a handful of examples.

For a general classifier, train the predictor on one set of observations. Use a separate set to learn a correction.

A sigmoid fits a smooth curve. Isotonic regression fits a nondecreasing sequence and can follow local variation when enough data are available.

Keep an untouched period for the final evaluation. If the app changes its underlying model or the café moves, revisit the correction. A calibration map belongs to a particular forecasting process and population.

### Decision thresholds

Suppose moving the cushions costs ₹60 and leaving them outside in rain costs ₹100. Assume moving them avoids the entire loss. The expected cost of leaving them outside is ₹100 times the rain probability.

Above 60% the cheaper choice is to move them. At exactly 60% the costs tie. The original high forecast and the corrected high forecast can therefore lead to different actions even though their ranking of days is identical.

## Implementation

### Forecast data

Each group contains ten days. Keep a group identifier so that a correction learned on the first set can be applied unchanged to the next.

\`\`\`python
from statistics import mean
from math import comb

def notebook(counts):
    groups, rain = [], []
    for k, n in enumerate(counts):
        groups.extend([k]*10)
        rain.extend([1]*n + [0]*(10-n))
    return groups, rain

first = notebook([4, 5, 6])
fresh = notebook([3, 5, 7])
original = [0.2, 0.5, 0.8]
chance = sum(comb(10, k)*0.8**k*0.2**(10-k) for k in range(7))
print(round(chance, 4))
\`\`\`

The count calculation gives 0.1209. It assumes independent days with probability 0.8. The notebook reconstruction is for grouping and scoring, so the order of days inside each group is immaterial.

### Fitting a calibration map

Estimate the rain rate for each original group using only the first notebook. The correction is a table with three entries. It needs a separate rule for a forecast value that never appeared during fitting.

\`\`\`python
groups, rain = first
corrected = [mean(y for g, y in zip(groups, rain) if g == k)
             for k in range(3)]
print(corrected)

def score(data, rule):
    group, outcomes = data
    predictions = [rule[g] for g in group]
    return mean((p-y)**2 for p, y in zip(predictions, outcomes))

for data in [first, fresh]:
    for rule in [original, corrected, [0.5]*3]:
        print(rule, round(score(data, rule), 4))
\`\`\`

### Calibration curves in Python

The library returns the observed fractions first. Use the average predictions for the horizontal axis. The three bins below separate the three original probabilities.

\`\`\`python
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from math import isclose

for data in [first, fresh]:
    group, outcomes = data
    for rule in [original, corrected, [0.5]*3]:
        p = [rule[g] for g in group]
        assert isclose(score(data, rule), brier_score_loss(outcomes, p))
    p = [original[g] for g in group]
    observed, predicted = calibration_curve(outcomes, p, n_bins=3)
    print(list(zip(predicted, observed)))
\`\`\`

Try replacing the fresh counts with four, five and six. Which rule wins now? Make that change only in the second notebook so the fitted correction stays fixed.

## Test Yourself

\`\`\`quiz
{
  "id": "calibration-quiz",
  "title": "Probability Calibration",
  "passingScore": 75,
  "questions": [
    {
      "id": "calibration-1",
      "type": "multiple-choice",
      "question": "The café stays dry after an 80% forecast. What can we conclude?",
      "options": [
        "The forecast must be wrong",
        "A dry day was possible",
        "The probability should have been zero"
      ],
      "correctAnswer": 1,
      "explanation": "An 80% forecast still assigns 20% probability to a dry day."
    },
    {
      "id": "calibration-2",
      "type": "multiple-choice",
      "question": "Rain occurs six times on ten days with an 80% forecast. What is forecast minus observed?",
      "options": [
        "20 percentage points",
        "Two percentage points",
        "Negative 20 percentage points"
      ],
      "correctAnswer": 0,
      "explanation": "The observed fraction is 60%."
    },
    {
      "id": "calibration-3",
      "type": "multiple-choice",
      "question": "Which point represents the low group in the first notebook?",
      "options": [
        "(0.4, 0.2)",
        "(0.2, 0.2)",
        "(0.2, 0.4)"
      ],
      "correctAnswer": 2,
      "explanation": "The horizontal coordinate is the forecast and the vertical coordinate is the observed rate."
    },
    {
      "id": "calibration-4",
      "type": "multiple-choice",
      "question": "What is the Brier loss on a dry day with an 80% forecast?",
      "options": [
        "0.04",
        "0.64",
        "0.8"
      ],
      "correctAnswer": 1,
      "explanation": "Square the distance from 0.8 to zero."
    },
    {
      "id": "calibration-5",
      "type": "multiple-choice",
      "question": "Why does the lookup table fit the first notebook perfectly on the diagram?",
      "options": [
        "It uses that notebook’s own rates",
        "The original app was perfect",
        "Every day had the same forecast"
      ],
      "correctAnswer": 0,
      "explanation": "The fitted values were calculated from those outcomes."
    },
    {
      "id": "calibration-6",
      "type": "multiple-choice",
      "question": "What is the Brier score of the original app on the fresh days?",
      "options": [
        "0.27",
        "0.25",
        "0.23"
      ],
      "correctAnswer": 2,
      "explanation": "The fresh low and high groups each contribute 2.2 and the middle group contributes 2.5."
    },
    {
      "id": "calibration-7",
      "type": "multiple-choice",
      "question": "Why does the constant rule produce one point?",
      "options": [
        "There was only one rainy day",
        "All days receive 50%",
        "It removes all dry days"
      ],
      "correctAnswer": 1,
      "explanation": "All 30 forecasts share one probability."
    },
    {
      "id": "calibration-8",
      "type": "multiple-choice",
      "question": "What might a very wide probability interval conceal?",
      "options": [
        "Opposing errors inside the interval",
        "The number of calendar months",
        "The numerical definition of rain"
      ],
      "correctAnswer": 0,
      "explanation": "Forecasts that are too high and too low can cancel in a group average."
    },
    {
      "id": "calibration-9",
      "type": "multiple-choice",
      "question": "At a rain probability of 60%, which action has lower expected cost?",
      "options": [
        "Move the cushions",
        "Leave them outside",
        "The costs tie"
      ],
      "correctAnswer": 2,
      "explanation": "The expected damage is 0.60 times ₹100, the same as moving them."
    }
  ]
}
\`\`\`

## Summary

The café checks a probability across comparable mornings. A reliability diagram locates the gaps. A Brier score counts the size of probability errors across individual outcomes.

Use different observations to fit and evaluate a correction. A probability can agree with the overall rain rate yet offer no help in choosing which mornings need attention.

## Glossary

- **Calibration** is agreement between forecast probabilities and event frequencies across comparable cases.
- **Reliability diagram** plots observed rates against average forecasts.
- **Bin** is a group of similar forecast probabilities.
- **Brier score** averages squared errors between probabilities and binary outcomes.
- **Recalibration** learns a mapping from model outputs to revised probabilities.

## References

- [Scikit-learn guide to probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [Brier score loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)

## Related Concepts

Compare the ranking measured by [ROC AUC](/topic/classification-metrics-article#roc-curve) with the probabilities used in [self-training](/topic/self-training-article).
`;export{e as default};
