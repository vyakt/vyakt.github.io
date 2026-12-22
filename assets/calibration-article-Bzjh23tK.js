const e=`---
id: calibration-article
title: "Probability Calibration"
description: "Do eight out of ten likely events happen?"
searchDescription: "An 80% rain forecast comes true six times in ten. Measure the calibration gap and learn how to check predicted probabilities against observed frequencies."
heroImage: /images/lessons/calibration.svg
duration: 20
difficulty: beginner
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

[Logistic Regression: From Probability to Prediction](/topic/logistic-regression-article)

## Evolution

### 1950: Scoring probability forecasts

Brier proposed scoring forecasts by squared differences between probabilities and observed events. It gave forecasters a way to assess more than the final yes-or-no decision.

[Glenn Brier](https://library.virginia.edu/data/articles/a-brief-on-brier-scores)

### 2005: Comparing calibrated classifiers

The authors compared the probability estimates produced by several learning algorithms and studied how calibration changed their quality.

## Intuition

A weather app issues ten forecasts with an 80% chance of rain. It rains six times. The app sounds too confident. How much can ten observations really tell us?

\`\`\`learninglab
{"kind":"experiment","scene":"calibration","control":"Observed events","output":"Forecast minus frequency","labels":["Forecast","Observed"],"rows":[[0,0.8,0,0.8],[1,0.8,0.1,0.7],[2,0.8,0.2,0.6],[3,0.8,0.3,0.5],[4,0.8,0.4,0.4],[5,0.8,0.5,0.3],[6,0.8,0.6,0.2],[7,0.8,0.7,0.1],[8,0.8,0.8,0],[9,0.8,0.9,-0.1],[10,0.8,1,-0.2]]}
\`\`\`

### Do eight out of ten likely events happen?

Ten forecasts each give a probability of 0.8. Change the number of events that actually happen. The signed gap separates overconfidence from underprediction.

Six rainy days out of ten give an observed frequency of 0.6. The forecasts overshoot by 0.2, or 20 percentage points. Ten days offer limited evidence. Repeat this check on [held-out forecasts](/topic/training-test-data-article) from more dates.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Observed events","output":"Forecast minus frequency","rows":[[0,0.8],[1,0.7],[2,0.6],[3,0.5],[4,0.4],[5,0.3],[6,0.2],[7,0.1],[8,0],[9,-0.1],[10,-0.2]],"calculation":"Forecast minus observed frequency = 0.8 − {x}/10 ≈ {y}."}
\`\`\`

### Turn a forecast into a frequency

Group forecasts with similar probabilities. In this group the average prediction is 0.8. Six rainy days give an observed frequency of 0.6. The signed gap is +0.2.

Even a perfectly calibrated forecast has sampling variation. With independent days and probability 0.8, the count has standard deviation √(10 × 0.8 × 0.2), about 1.26 days.

Repeat with many groups and plot average prediction against observed frequency. Points near the diagonal indicate agreement. Show the group sizes so readers can judge the amount of evidence.

Among cases assigned probability p, the positive fraction should approach p. With continuous forecasts, group nearby scores to estimate this relationship.

$$P(Y=1\\mid\\hat p=p)=p$$

## In Practice

### Calibration in practice

Fit a sigmoid or isotonic calibration map using predictions held out from base-model fitting. Check calibration and [log loss](/topic/loss-functions-article) on a separate set.

### Where it can go wrong

Small bins fluctuate. A constant forecast equal to prevalence can be calibrated while giving no useful ranking.

## Implementation

### Reproduce the chart

The input is **observed events**. Each line prints the input, the measurements (Forecast, Observed) and the result (forecast minus frequency).

\`\`\`python
def experiment(x):
    bars = [0.8, x / 10]
    result = bars[0] - bars[1]
    return bars, result

for x in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The returned arrays put observed fractions first and average predictions second. Empty bins disappear. Fit any recalibration map on predictions from held-out folds, then check it on fresh examples.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
model = LogisticRegression().fit(X, y == 1)
score = model.predict_proba(test)[:, 1]
print(calibration_curve(truth == 1, score))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "calibration-quiz",
  "title": "Calibration · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "calibration-1",
      "type": "multiple-choice",
      "question": "When is this bin exactly calibrated in the sample?",
      "options": [
        "Eight events",
        "Ten events"
      ],
      "correctAnswer": 0,
      "explanation": "A forecast of 0.8 predicts eight events per ten cases. With eight observed events the measured frequency is 8/10 = 0.8."
    },
    {
      "id": "calibration-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Observed events” to 5. Which value do you get for “Forecast minus frequency” (rounded)?",
      "options": [
        "0.8",
        "0.3"
      ],
      "correctAnswer": 1,
      "explanation": "At 5 the calculation gives 0.3. The bars read forecast = 0.8, observed = 0.5."
    },
    {
      "id": "calibration-case",
      "type": "multiple-choice",
      "question": "Do six rainy days among ten forecasts of 80% prove the model is miscalibrated?",
      "options": [
        "No, examine more forecasts",
        "Yes, every group of ten must contain eight rainy days"
      ],
      "correctAnswer": 0,
      "explanation": "A well-calibrated forecast can show sampling variation."
    }
  ]
}
\`\`\`

## Summary

Among many cases assigned a probability close to 0.8, about eight in ten should be positive. Check several probability ranges separately.

## Glossary

- **Reliability diagram** — A graph of observed frequency against average predicted probability.

## References

[scikit-learn.org · Probability Calibration](https://scikit-learn.org/stable/modules/calibration.html)

## Related Concepts

A model can rank cases well by [ROC AUC](/topic/classification-metrics-article#roc-curve) and still give unreliable probabilities. That matters when [self-training](/topic/self-training-article) accepts labels based on confidence.
`;export{e as default};
