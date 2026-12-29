const e=`---
id: catboost-article
title: "CatBoost and Ordered Target Statistics"
description: "How can a model learn from a city’s purchase history without seeing the current outcome?"
searchDescription: "Encode a city using only earlier observations. See how CatBoost smooths rare categories and why including a row’s own target can distort training."
heroImage: /images/lessons/catboost.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - ensembles
timeline:
  - year: 2001
    title: Boosting as optimization
    description: Jerome Friedman
  - year: 2018
    title: Ordered boosting
    description: Liudmila Prokhorenkova and colleagues
---

# CatBoost and Ordered Target Statistics

## Prerequisites

[Categorical Encoding](/topic/categorical-encoding-article)

## Evolution

### 2001: Boosting as optimization

Gradient boosting fits successive corrections using the derivative of a loss. The same procedure can address different tasks by changing the loss and the resulting training targets.

### 2018: Ordered boosting

The CatBoost paper examined prediction shift caused by target leakage. Using permutations lets training examples receive statistics computed from earlier rows.

[Liudmila Prokhorenkova and colleagues](https://papers.nips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf)

## Intuition

### Introduction

An online shop predicts whether a visit will end in a purchase. The analyst starts with simulated visits. The analyst wants to use the visitor’s city. For a city with only one visit, the historical purchase rate is either zero or one. It gives away exactly what happened on that visit.

How can the model use the city without seeing the answer it must predict?

### A Rare City

Suppose the shop has just one visit from each of four small cities. A purchase is recorded as 1 and a visit without a purchase as 0.

| City | Outcome | City average using the whole file |
| --- | --- | --- |
| A | Buy | 1 |
| B | Pass | 0 |
| C | Pass | 0 |
| D | Buy | 1 |

A rule that predicts a purchase above 0.5 gets every training row right. Try applying it to the first visitor from city E. There is no average. Even worse, the first visitor from city A could never have had a score of one before the purchase.

The city itself was available at arrival. Its average used information that arrived later. This is **target leakage**. The analyst needs a way to calculate a score for each training visit using information that could have existed before its answer was revealed.

### Earlier Visits

The analyst shuffles the training visits. For each visit, the model sees only earlier outcomes from the same city. The example starts with one virtual purchase and one virtual non-purchase. A new city therefore starts at 0.5.

\`\`\`learninglab
{"kind":"ensemble-city"}
\`\`\`

The third visit follows two purchases. Its score is 0.75. Changing its own outcome moves the orange bar. The teal score stays fixed. This is an **ordered target statistic**.

### Smoothing

For a single city, the six outcomes in training order are 1, 1, 0, 1, 0 and 0. The chart shows the estimate available after each prefix, including the score for a future visit after all six.

\`\`\`learninglab
{"kind":"experiment","scene":"catboost","control":"Earlier visits","output":"Smoothed city rate","labels":["Earlier positives","Prior positives"],"rows":[[0,0,1,0.5],[1,1,1,0.666666667],[2,2,1,0.75],[3,2,1,0.6],[4,3,1,0.666666667],[5,3,1,0.571428571],[6,3,1,0.5]]}
\`\`\`

The two virtual visits pull early estimates towards 0.5. Their influence fades as more outcomes arrive.

### A Future Visit

Imagine the shop has finished training. A new visitor arrives from the city with six visits. The analyst now has three purchases and six completed visits. With the prior, the rate is (3 + 1)/(6 + 2) = 0.5. For an unseen city the rate is also 0.5. The evidence behind those two numbers is very different.

Suppose the next completed visit in each city is a purchase. After refreshing the counts, the familiar city moves to 5/9. The new city moves to 2/3. A single outcome has more influence when the history is short.

A tree can use a category statistic alongside known features such as the day of the week. The statistic is an input. The model still has to learn what prediction to make from that input.

## Mathematics

### Ordered Target Statistics

The six visits to one city produce two purchases, a non-purchase, a purchase and two non-purchases. The horizontal axis counts outcomes already available. The prior contributes one purchase in two virtual visits.

\`\`\`learninglab
{"kind":"experiment","control":"Earlier visits","output":"Smoothed city rate","rows":[[0,0.5],[1,0.666666667],[2,0.75],[3,0.6],[4,0.666666667],[5,0.571428571],[6,0.5]],"calculation":"Add one prior success and divide by {x} + 2. Encoded rate ≈ {y}."}
\`\`\`

| Visit | Earlier outcomes | Feature before the visit | Outcome |
| --- | --- | --- | --- |
| First | None | 1/2 | 1 |
| Second | 1 | 2/3 | 1 |
| Third | 1, 1 | 3/4 | 0 |
| Fourth | 1, 1, 0 | 3/5 | 1 |

The third visit enters the history only after its feature is recorded. Its zero increases the denominator by one and leaves the numerator unchanged.

For row i, count earlier visits with category c and sum their labels. The weight a sets the number of virtual visits at prior rate p. Here two such visits contribute one success.

$$s_i=\\frac{\\sum_{j<i,\\ c_j=c_i}y_j+a p}{n_{<i}+a}$$

### Strength of the Prior

Let $n$ denote the earlier visits to this city and $k$ the earlier purchases. For $n>0$, rearrange the rate into a weighted average.

$$\\frac{k+ap}{n+a}=\\frac{n}{n+a}\\frac{k}{n}+\\frac{a}{n+a}p.$$

After two purchases the observed rate is one. With prior rate 0.5 and weight two, the history and prior each get half of the influence. With weight ten, the history gets only 2/12. The rate becomes 7/12. For an empty history, use the original fraction with a positive prior weight. It returns the prior rate directly.

If the current outcome is included, changing it from zero to one adds $1/(n+1+a)$ to the feature. With two earlier visits and prior weight two, that change is 1/5. More smoothing reduces the leak. Only leaving the current outcome out removes this direct dependence.

### Ordered Boosting

The encoding controls what enters a feature. Ordered boosting addresses a related issue in training. It can compute a row’s error using a model trained on an earlier part of the permutation. These are separate mechanisms. The simple rate above illustrates the encoding step.

### A Tree Fitted in Order

Keep the six city outcomes 1, 1, 0, 1, 0, 0. Visits 2 and 4 are on weekends. All others are weekdays. Consider a fixed tree that splits on weekend status. Start at 0.5, use squared loss and take half the mean residual in each leaf. An empty leaf keeps the starting prediction.

\`\`\`learninglab
{"kind":"trial-visit"}
\`\`\`

Visit 3 falls on a weekday. Only visit 1 precedes it in that leaf. Its residual is $1-0.5=0.5$. The tree predicts $0.5+0.5(0.5)=0.75$ for visit 3. The observed outcome is zero. The next tree therefore sees a negative gradient of −0.75 for squared loss.

A tree trained on all four weekday visits sees outcomes 1, 0, 0, 0. Their mean residual is −0.25. Its half step predicts 0.375 for visit 3. That smaller error partly reflects information the model already received about this row.

Flip the outcome of visit 3. The all-row prediction rises to 0.5. The earlier prediction stays at 0.75. The earlier **residual** changes because its target changed. The prediction used to compute it remains independent of that label.

### Separate Histories

Move to visit 2. The city feature can use visit 1, giving a rate of 2/3. The weekend leaf has no earlier visits, so its prediction stays at 0.5. The two histories answer different questions. The category selects rows that share a city. The tree selects rows that follow the same branch.

The fixed split isolates the choice of training rows. It illustrates the principle of [ordered boosting](https://arxiv.org/abs/1706.09516). An actual CatBoost fit also learns the tree structure and can work with multiple permutations and category statistics.

## In Practice

### Target Leakage

The analyst compares a city score based on earlier purchases with a score that also includes the current purchase. At zero earlier visits, the prior has rate 0.5 and weight two.

\`\`\`learninglab
{"kind":"ensemble-city"}
\`\`\`

Flipping the first outcome moves the score that includes it between 1/3 and 2/3. The earlier-only score stays at 1/2. At two earlier purchases a prior weight of ten lowers the ordered estimate from 3/4 to 7/12.

### Visit Order

Track the third visit in the same six visits. The outcomes in their original order are buy, buy, pass, buy, pass and pass. The bar for each visit uses only the outcomes before it in the selected training order.

\`\`\`learninglab
{"kind":"ensemble-order"}
\`\`\`

Flip visit 3 from pass to buy. Its own feature stays at 3/4. The feature for visit 4 moves from 3/5 to 4/5 because its history now contains another purchase. Undo the flip and reverse the order. Visit 3 now follows two passes and a purchase, so its feature becomes 2/5.

### Prediction Before Update

Imagine a simple model that predicts the earlier smoothed rate for every visitor in this city. In the original order it predicts 0.75 for visit 3. The observed outcome is zero, so the residual is −0.75. A model allowed to include this visit would predict 0.60 and report a smaller error on the same row.

The feature calculation asks which labels can enter a category statistic. Ordered boosting asks which rows trained the model that supplies the prediction for a gradient. The constant predictor illustrates that second question. A fitted CatBoost model can combine many features and trees. Reversing the order here illustrates a permutation of independent examples. Keep chronological order when later information would be unavailable.

### Validation

The analyst fits category statistics inside each training fold. For a future visit, all eligible training history can contribute. If the shop expects new cities, validation should include cities absent from training. For forecasts of future visits, a time split keeps later outcomes out of the past.

### Validation Design

Suppose a visitor opens two sessions before paying. A random row split could place one session on each side of the evaluation. If the question is how well the model handles new customers, keep all sessions from a customer together. If the question is next week’s performance, train on earlier weeks and wait for outcomes to mature.

Compare a model with only the day of the week against one that also knows the city. Report results separately for familiar and new cities. A city feature that helps repeat visitors may offer little for a launch in a new region. Choose a baseline rate from training data alone and leave the final period untouched.

## Implementation

### Smoothed Rates

The input is **earlier visits**. Each line prints the input, the measurements (Earlier positives, Prior positives) and the result (smoothed city rate).

\`\`\`python
def experiment(x):
    past = [1, 1, 0, 1, 0, 0][:x]
    bars = [sum(past), 1]
    result = sum(bars) / (x + 2)
    return bars, result

for x in [0, 1, 2, 3, 4, 5, 6]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Visit Residuals

The output follows the selected training order. Change the third label and check which later rates move.

\`\`\`python
labels = [1, 1, 0, 1, 0, 0]
for order in [range(6), reversed(range(6))]:
    hits = 0
    for n, i in enumerate(order):
        rate = (hits + 1) / (n + 2)
        hits += labels[i]
        print(i+1, "rate", round(rate, 3),
              "residual", round(labels[i]-rate, 3))
\`\`\`

### Training Order

Now mix three cities. Only earlier visits to the same city enter its count. Read the two outputs in original row order. The same city gets a different estimate when the permutation changes. For genuinely time-ordered data, make sure every feature would have been available at prediction time.

\`\`\`python
from collections import Counter
cities = ["A", "A", "B", "A", "B", "C"]
labels = [1, 0, 0, 1, 1, 0]
def encode(order):
    seen, hits = Counter(), Counter()
    result = [0.0]*len(labels)
    for i in order:
        key = cities[i]
        result[i] = (hits[key]+1)/(seen[key]+2)
        hits[key] += labels[i]
        seen[key] += 1
    return result
print(encode(range(6)))
print(encode([3, 1, 0, 4, 2, 5]))
\`\`\`

### Weekday Tree

This calculation reproduces the fixed tree in Mathematics. The rows stay in their training order. Change the third outcome to one and compare the predictions made before observing that visit.

\`\`\`python
y = [1, 1, 0, 1, 0, 0]
weekend = [False, True, False, True, False, False]
def predict(i, stop):
    errors = [y[j]-0.5 for j in range(stop) if weekend[j] == weekend[i]]
    correction = sum(errors)/len(errors) if errors else 0
    return 0.5 + 0.5*correction

for i, outcome in enumerate(y):
    early, full = predict(i,i), predict(i,len(y))
    print(i+1, "earlier", early, "all", full, "residual", outcome-early)
\`\`\`

The earlier prediction for visit 3 is 0.75. Visit 5 uses visits 1 and 3, so its original prediction is 0.5. Correcting the third outcome changes that later prediction to 0.75.

### CatBoost

The following local example uses the catboost package. The larger simulated sample lets a model learn the split. The outcome follows a simple rule based on city and weekday. The held-out visits use familiar cities. The final call separately asks about an unseen city D.

\`\`\`python:static
from catboost import CatBoostClassifier
X = [[city, day % 7] for day, city in enumerate(["A", "A", "B", "C"] * 30)]
y = [int(city == "A" or weekday >= 5) for city, weekday in X]
model = CatBoostClassifier(iterations=40, boosting_type="Ordered", depth=3, random_seed=4,
                           verbose=False, allow_writing_files=False)
model.fit(X[:96], y[:96], cat_features=[0])
print(model.score(X[96:], y[96:]))
print(model.predict_proba([["D", 2]]))
\`\`\`

A perfect score on the familiar cities is possible here because the outcome rule has no noise. The last line gives probabilities for both classes at city D. It cannot establish accuracy for that city. That requires actual outcomes from held-out cities.

## Test Yourself

\`\`\`quiz
{
  "id": "catboost-quiz",
  "title": "Quiz",
  "passingScore": 100,
  "questions": [
    {
      "id": "catboost-1",
      "type": "multiple-choice",
      "question": "A city has no earlier visits. The prior stands for one purchase in two virtual visits. What score does the first visit receive?",
      "options": [
        "0",
        "0.5",
        "1"
      ],
      "correctAnswer": 1,
      "explanation": "Only the prior contributes, giving 1/2."
    },
    {
      "id": "catboost-2",
      "type": "multiple-choice",
      "question": "The earlier outcomes are 1, 1 and 0. The prior adds one purchase in two visits. What is the next score?",
      "options": [
        "2/3",
        "3/5",
        "3/4"
      ],
      "correctAnswer": 1,
      "explanation": "The numerator is 2+1 and the denominator is 3+2."
    },
    {
      "id": "catboost-quiz-trial",
      "type": "multiple-choice",
      "question": "Visit 3 changes from pass to buy. Which ordered feature changes in the original sequence?",
      "options": [
        "Visit 3 only",
        "Visit 2 only",
        "Visit 4"
      ],
      "correctAnswer": 2,
      "explanation": "Visit 4 has visit 3 in its history. Visits 2 and 3 cannot yet use the changed outcome."
    },
    {
      "id": "catboost-quiz-worked-0",
      "type": "multiple-choice",
      "question": "A city has a single purchase. Its training feature uses the whole city average. Why is a perfect prediction suspect?",
      "options": [
        "The feature equals the label",
        "The city name is long",
        "The model needs more trees"
      ],
      "correctAnswer": 0,
      "explanation": "A singleton group average copies its single outcome."
    },
    {
      "id": "catboost-quiz-worked-1",
      "type": "multiple-choice",
      "question": "The prior has weight ten and rate 0.5. The earlier history contains two purchases in two visits. What is the rate?",
      "options": [
        "2/12",
        "3/4",
        "7/12"
      ],
      "correctAnswer": 2,
      "explanation": "Add five virtual successes to two observed purchases and divide by twelve."
    },
    {
      "id": "catboost-quiz-worked-2",
      "type": "multiple-choice",
      "question": "Visit 2 is the first weekend visit. Visit 1 was a weekday purchase in the same city. Which history can use visit 1?",
      "options": [
        "Both the city count and the weekend leaf",
        "Only the city count",
        "Only the weekend leaf"
      ],
      "correctAnswer": 1,
      "explanation": "The earlier visit matches the city but follows a different branch."
    },
    {
      "id": "catboost-quiz-worked-3",
      "type": "multiple-choice",
      "question": "The weekday leaf has one earlier purchase. Starting at 0.5 with a half step on its residual, what is the prediction?",
      "options": [
        "0.75",
        "1",
        "0.25"
      ],
      "correctAnswer": 0,
      "explanation": "The residual is 0.5. Adding half of it to 0.5 gives 0.75."
    },
    {
      "id": "catboost-quiz-worked-4",
      "type": "multiple-choice",
      "question": "The outcome for visit 3 changes. What changes for that visit under the fixed earlier-only tree?",
      "options": [
        "Its prediction alone",
        "Neither quantity",
        "Its residual alone"
      ],
      "correctAnswer": 2,
      "explanation": "The prediction was made from earlier rows. The residual subtracts that prediction from the changed label."
    },
    {
      "id": "catboost-quiz-worked-5",
      "type": "multiple-choice",
      "question": "The shop will open in cities absent from training. Which validation set tests this directly?",
      "options": [
        "Repeated sessions from familiar cities",
        "Whole cities withheld from training",
        "A random subset of visits from every city"
      ],
      "correctAnswer": 1,
      "explanation": "Only withholding entire cities guarantees that their labels are absent from the training history."
    }
  ]
}
\`\`\`

## Summary

Ordered target statistics use earlier examples in a permutation. A row cannot reveal its own target through its encoded category.

## Glossary

- **Prior weight** — The number of equivalent observations supplied by the baseline rate.

- **Permutation**. The order used to reveal training labels in this example.
- **Ordered boosting**. Computing training signals using predictions from models fitted on earlier rows.
- **Target leakage**. Information about the answer entering a predictor that should be available before the answer.

## References

[catboost.ai · CatBoost and Ordered Target Statistics](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic)

[Prokhorenkova and colleagues, CatBoost](https://arxiv.org/abs/1706.09516)

## Related Concepts

Compare this with [one-hot encoding](/topic/categorical-encoding-article). To spot other ways the answer can slip into a feature, work through [data leakage](/topic/data-leakage-article).
`;export{e as default};
