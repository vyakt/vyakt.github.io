const e=`---
id: cross-validation-article
title: "Cross-Validation"
description: "A dispatcher tests a delivery estimate on two trips. Would a different pair give the same verdict?"
searchDescription: "Follow ten deliveries through five training and validation rounds. Compare mean and median forecasts, then test grouped and time-ordered splits for leakage."
heroImage: /images/lessons/cross-validation.svg
duration: 25
difficulty: intermediate
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1974
    title: Cross-validatory choice
    description: Mervyn Stone
  - year: 1995
    title: Resampling for model selection
    description: Ron Kohavi
---

# Cross-Validation

## Prerequisites

You need an average, a median and the size of a difference. We will fit a small forecasting rule by hand.

## Evolution

### 1974: Cross-validatory choice

Stone studied how predictions on omitted observations could guide the choice and assessment of statistical procedures.

### 1995: Resampling for model selection

Kohavi compared cross-validation and bootstrap estimates on classification problems. Fold construction and sample size affected the reliability of estimated accuracy.

## Intuition

### Introduction

A dispatcher has ten completed deliveries. The booking screen needs a default travel time before a driver accepts a job. The dispatcher is considering two rules.

The first rule uses the mean duration of past trips. The second sorts the durations and takes the middle value. With an even number of trips, it averages the middle two. That value is the median.

The dispatcher has already taken care of a separate final test. The next week’s deliveries will stay out of the comparison until a rule has been chosen. Here are the ten earlier trips in time order.

| Trip | Customer | Minutes |
| ---: | --- | ---: |
| 1 | A | 10 |
| 2 | B | 12 |
| 3 | C | 14 |
| 4 | D | 16 |
| 5 | E | 40 |
| 6 | A | 11 |
| 7 | B | 13 |
| 8 | C | 15 |
| 9 | D | 17 |
| 10 | E | 42 |

Customer E lives beyond a toll plaza. Both journeys to E took much longer than the trips into town.

### Training and validation sets

Imagine putting the first two trip records in an envelope. The dispatcher can inspect the other eight. The mean of those eight durations is 21 minutes. Write 21 on both predictions before opening the envelope.

The real times were ten and twelve minutes. The estimates missed by eleven and nine minutes. The average size of a miss was ten minutes.

Switch to **Training median**. The two middle times in the remaining records are 15 and 16. The estimate is 15.5 minutes. This time the misses average 4.5 minutes.

\`\`\`learninglab
{"kind": "evaluation", "scene": "rotation", "mode": "rotate", "title": "Training and validation folds", "reading": "Round one checks rows 1 and 2. The other eight values sum to 168. Their mean of 21 misses by 11 and 9 minutes. In round two, rows 3 and 4 are checked and the training mean changes to 20."}
\`\`\`

Move to round five. The envelope now holds 17 and 42. The mean rule predicts 16.375. The median rule predicts 13.5. The first rule has the smaller error on this pair.

The choice of envelope changed the apparent winner. Before trusting either result, the dispatcher decides to try every envelope in a fixed set.

### K-fold cross-validation

Divide the ten rows into five pairs. Each pair becomes the validation set once. We call each part a **fold**. In every round the other eight trips form the training set.

Select **Play**. Follow row one. It is checked in the first round, then returns to the training data for each remaining round. The estimate must be recalculated every time the training data change.

This procedure is **five-fold cross-validation**. Each of the ten trips gets a prediction from a rule fitted without that trip. We will compare both rules using exactly the same folds.

## Mathematics

### Validation error

Use the mean rule. In round three we put trips five and six aside. The remaining times add up to 139 minutes. The fitted prediction is $139/8=17.375$ minutes.

The held-out times are 40 and 11. The two absolute errors are $|40-17.375|=22.625$ and $|11-17.375|=6.375$. Their mean is 14.5 minutes.

\`\`\`learninglab
{"kind": "evaluation", "scene": "rotation", "mode": "scores", "title": "Error by fold", "reading": "The training mean produces fold errors of 10, 5, 14.5, 6.25 and 13.125 minutes. The corresponding median errors are 4.5, 1, 14.5, 1 and 16 minutes."}
\`\`\`

Let $V_k$ contain the row numbers in fold $k$. Let $\\hat y_i^{(-k)}$ be the prediction for trip $i$ after fitting on all the other folds. The superscript reminds us which observations were left out.

$$E_k=\\frac{1}{|V_k|}\\sum_{i\\in V_k}|y_i-\\hat y_i^{(-k)}|$$

This is the **mean absolute error** for the fold. It measures the size of an error in minutes. The signs disappear before the errors are added.

### Mean validation error

Read down the estimates first. The mean changes sharply in rounds three and five. Each of those training sets has lost one of the long trips to customer E.

| Round | Held-out rows | Fitted mean | Mean rule MAE | Median rule MAE |
| ---: | --- | ---: | ---: | ---: |
| 1 | 1, 2 | 21 | 10 | 4.5 |
| 2 | 3, 4 | 20 | 5 | 1 |
| 3 | 5, 6 | 17.375 | 14.5 | 14.5 |
| 4 | 7, 8 | 20.25 | 6.25 | 1 |
| 5 | 9, 10 | 16.375 | 13.125 | 16 |

Every fold contains two trips. Giving each fold equal weight therefore gives each delivery equal weight. The cross-validation result for the mean rule is

$$\\bar E=\\frac{10+5+14.5+6.25+13.125}{5}=9.775\\text{ minutes}.$$

For the median rule the total of the five fold scores is 37 minutes. Dividing by five gives 7.4 minutes. The median wins this comparison on average, although its worst fold is worse than the mean’s worst fold.

### Out-of-fold predictions

Collect the two estimates from each round and place them beside the corresponding original records. Every row now has one **out-of-fold prediction**. The mean rule repeats 21 twice, then 20 twice, and so on.

If the folds have different sizes, averaging those individual absolute errors gives the pooled error per trip. Weight each fold’s MAE by its size.

$$E_{\\mathrm{pooled}}=\\frac{\\sum_k |V_k| E_k}{\\sum_k |V_k|}$$

For example, suppose a weekday fold has eight trips with average error two and a weekend fold has two trips with average error ten. The unweighted mean of the two scores is six. The pooled error per trip is $(8\\times2+2\\times10)/10=3.6$.

The formula works here because MAE is an average of individual losses. For a score such as F1, adding predictions across folds and calculating a single F1 can give a different answer from averaging fold scores.

### Variation across folds

A fold containing a long trip can change the result substantially. Look at the individual errors before quoting the mean. If the dispatcher may have to cover the toll road, those large misses matter.

Any two training sets in this five-fold example share six of their eight rows.

That overlap makes the fold scores dependent. Their spread describes these splits. Treating them as independent experiments can give misleading uncertainty estimates.

## In Practice

### Grouped cross-validation

Suppose the booking screen is intended for customers the dispatcher has never served. In our first split, trip one is hidden but trip six remains visible. Both belong to customer A.

The simple mean rule never looks up a customer identifier. A more elaborate model might memorise a customer’s usual route. Testing it on a second delivery to the same address could make the task much easier.

Select **By customer**. Both trips from a customer now leave the training set together. Go to round five. The dispatcher must estimate both toll-road trips using only the shorter journeys.

\`\`\`learninglab
{"kind": "evaluation", "scene": "rotation", "mode": "split", "title": "Split strategies", "reading": "Customer E’s two trips are 40 and 42 minutes. Leaving both out gives a training mean of 13.5 and MAE of 27.5. In forward evaluation the first two trips provide the initial history."}
\`\`\`

The remaining trips average 13.5 minutes. The two errors are 26.5 and 28.5 minutes. Their average is 27.5. Across all five customer groups the mean rule scores 11 minutes and the median rule scores 7.8.

The grouped split measures performance on unseen customers. It may be the wrong design for a service that mainly forecasts repeat deliveries to known locations. Decide which experience the next customer will have.

### Time series splits

A dispatcher working on Tuesday cannot use a journey completed on Friday. The first animation allowed later trips to help predict earlier ones. That is a problem when the intended task is forecasting forward in time.

Select **Forward in time**. The first two trips now provide the initial history. Fit on those two, predict the next two, then add the completed pair to the history. The grey records are still in the future.

The first estimate is eleven minutes. The next trips take 14 and 16 minutes. The mean absolute error is four. There are four rounds because we needed a first pair to get started.

| Design | Mean rule MAE | Median rule MAE |
| --- | ---: | ---: |
| Five pairs by row | 9.775 | 7.400 |
| Five customers | 11.000 | 7.800 |
| Four forward rounds | 8.698 | 8.875 |

The mean rule narrowly wins the forward comparison. It would be risky to draw a firm conclusion from eight evaluated deliveries.

Each row of this table asks a different question. Choose the design before inspecting which score is smallest.

### Data leakage

Suppose some distances are missing. Filling those gaps with the mean distance across all ten trips lets the validation records influence a training decision. This is **data leakage**.

In each round, calculate replacement values using the training rows. Apply those same values to the validation rows. Fit scaling, feature selection and any other learned preparation inside that round too.

For classification, a stratified split can keep roughly the same proportion of each class in each fold. It cannot keep a customer together or keep the future hidden by itself. Start with the constraint that matters for deployment.

### Model selection

The dispatcher used the cross-validation results to choose a rule. The winner benefited from that selection. Keep the next week untouched while comparing choices, including any settings tried after studying the errors.

Once the dispatcher decides, fit the chosen procedure on all ten available trips. Score it once on the reserved week. This checks the full decision process on journeys that had no say in it.

If the data cannot support a separate test period, nested cross-validation can separate the two jobs.

An inner set of folds selects a setting. An outer fold checks the selected procedure. Both levels must respect time and customer boundaries.

## Implementation

### Fold construction

Run these blocks in order. We will work with row numbers starting at zero in Python. Add one when printing them to match the animation.

\`\`\`python
from statistics import mean, median
from math import isclose

times = [10, 12, 14, 16, 40, 11, 13, 15, 17, 42]
customers = list("ABCDEABCDE")
indices = list(range(len(times)))

def evaluate(splits, rule):
    scores = []
    for train, check in splits:
        assert set(train).isdisjoint(check)
        estimate = rule([times[i] for i in train])
        error = mean(abs(times[i]-estimate) for i in check)
        print([i+1 for i in check], estimate, error)
        scores.append(error)
    return mean(scores)

pairs = []
for i in range(0, 10, 2):
    check = [i, i+1]
    pairs.append(([j for j in indices if j not in check], check))

print(evaluate(pairs, mean))
print(evaluate(pairs, median))
\`\`\`

### Grouped and forward splits

The first loop holds out a customer’s entire history. The second uses only a prefix of the log. Each check still covers two deliveries.

\`\`\`python
grouped = []
for name in "ABCDE":
    train = [i for i in indices if customers[i] != name]
    check = [i for i in indices if customers[i] == name]
    grouped.append((train, check))

forward = [(indices[:i], indices[i:i+2]) for i in range(2, 10, 2)]
for train, check in forward:
    assert max(train) < min(check)

for splits in [grouped, forward]:
    for rule in [mean, median]:
        print(round(evaluate(splits, rule), 4))
\`\`\`

### Verification with scikit-learn

A dummy regressor can fit a constant using the training mean or median. The input column is a placeholder because the rule ignores features. The library negates MAE for its scoring interface. Change the sign back to report minutes.

\`\`\`python
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold, GroupKFold, TimeSeriesSplit
from sklearn.model_selection import cross_val_score

X = [[i] for i in indices]
designs = [
    (pairs, KFold(5).split(X)),
    (grouped, GroupKFold(5).split(X, groups=customers)),
    (forward, TimeSeriesSplit(n_splits=4, test_size=2).split(X)),
]
for manual, generated in designs:
    folds = list(generated)
    for name, rule in [("mean", mean), ("median", median)]:
        model = DummyRegressor(strategy=name)
        errors = -cross_val_score(model, X, times, cv=folds,
                                  scoring="neg_mean_absolute_error")
        assert isclose(errors.mean(), evaluate(manual, rule))
        print(name, errors, errors.mean())
\`\`\`

The library can list customers in a different order. Check which rows travel together and compare the means. The order of the forward rounds must still follow the dates.

## Test Yourself

\`\`\`quiz
{
  "id": "cross-validation-quiz",
  "title": "Cross-Validation",
  "passingScore": 75,
  "questions": [
    {
      "id": "cross-validation-1",
      "type": "multiple-choice",
      "question": "How many trips train the rule in an ordinary round here?",
      "options": [
        "Two",
        "Eight",
        "Ten"
      ],
      "correctAnswer": 1,
      "explanation": "The held-out pair leaves eight training trips."
    },
    {
      "id": "cross-validation-2",
      "type": "multiple-choice",
      "question": "Why does the fitted mean change between rounds?",
      "options": [
        "The training records change",
        "The error formula changes",
        "The model sees validation outcomes"
      ],
      "correctAnswer": 0,
      "explanation": "Each estimate uses only the current training set."
    },
    {
      "id": "cross-validation-3",
      "type": "multiple-choice",
      "question": "What is the first mean prediction?",
      "options": [
        "11 minutes",
        "15.5 minutes",
        "21 minutes"
      ],
      "correctAnswer": 2,
      "explanation": "The eight training times sum to 168."
    },
    {
      "id": "cross-validation-4",
      "type": "multiple-choice",
      "question": "The actual times are 10 and 12 with a forecast of 21. What is the MAE?",
      "options": [
        "21 minutes",
        "10 minutes",
        "20 minutes"
      ],
      "correctAnswer": 1,
      "explanation": "The misses are eleven and nine. Their mean is ten."
    },
    {
      "id": "cross-validation-5",
      "type": "multiple-choice",
      "question": "Who wins the ordinary five-fold comparison?",
      "options": [
        "The median rule",
        "The mean rule",
        "They tie"
      ],
      "correctAnswer": 0,
      "explanation": "The median scores 7.4 minutes against 9.775."
    },
    {
      "id": "cross-validation-6",
      "type": "multiple-choice",
      "question": "What should be held out together to test a new address?",
      "options": [
        "Every fifth minute",
        "Only the most recent trip",
        "All trips for that customer"
      ],
      "correctAnswer": 2,
      "explanation": "The same address should be absent from the training set."
    },
    {
      "id": "cross-validation-7",
      "type": "multiple-choice",
      "question": "Why are there four forward rounds?",
      "options": [
        "One customer is removed",
        "The first pair provides history",
        "The last fold is always discarded"
      ],
      "correctAnswer": 1,
      "explanation": "The remaining eight records form four future pairs."
    },
    {
      "id": "cross-validation-8",
      "type": "multiple-choice",
      "question": "Where should a missing-value replacement be learned?",
      "options": [
        "On the training rows of each fold",
        "On all rows before splitting",
        "On the validation rows"
      ],
      "correctAnswer": 0,
      "explanation": "Preparation learned from validation rows leaks information."
    },
    {
      "id": "cross-validation-9",
      "type": "multiple-choice",
      "question": "When should the dispatcher inspect next week’s final test?",
      "options": [
        "After every change",
        "Before choosing the splits",
        "After choosing and refitting the procedure"
      ],
      "correctAnswer": 2,
      "explanation": "An untouched week checks the chosen procedure independently."
    }
  ]
}
\`\`\`

## Summary

A validation score belongs to a particular fitted rule and a particular set of held-out records. Rotate the records and refit each time. Compare models on identical splits.

A new trip, a new customer and a future week call for different boundaries. Match the split to the forecast the dispatcher must actually make.

## Glossary

- **Fold** is one part of the data used for validation.
- **Out-of-fold prediction** comes from a model that did not train on the row being predicted.
- **Grouped split** keeps related records on the same side of the boundary.
- **Forward split** restricts training to the available past.
- **Leakage** lets information enter training that would be unavailable at prediction time.
- **Nested cross-validation** uses separate rounds for selection and evaluation.

## References

- [Scikit-learn guide to cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Time series splits](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)

## Related Concepts

Check for [data leakage](/topic/data-leakage-article) when comparing settings in [hyperparameter search](/topic/hyperparameter-search-article). Use [regression metrics](/topic/regression-metrics-article) to choose an error measure. For a routing model, compare [per-class scores and their averages](/topic/multiclass-metrics-article).
`;export{e as default};
