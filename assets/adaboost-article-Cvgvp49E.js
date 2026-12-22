const e=`---
id: adaboost-article
title: "AdaBoost"
description: Four of twenty examples fooled the first tree. How much influence should they have on the next tree?
searchDescription: "Follow 20 training examples through AdaBoost. See how the first tree’s mistakes change the weights for the next round and how each tree earns its vote."
heroImage: /images/lessons/adaboost.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - ensemble
timeline:
  - year: 1990
    title: Combining weak rules
    description: Robert Schapire
  - year: 1997
    title: Adaptive boosting
    description: Freund and Schapire
---

# AdaBoost

## Prerequisites

[Decision Trees](/topic/tree-based-methods-article) · [Loss Functions](/topic/loss-functions-article)

## Evolution

### 1990: Combining weak rules

Boosting began with a question about whether several rules that barely beat chance could form an accurate classifier.

### 1997: Adaptive boosting

AdaBoost adjusted the importance of training examples after each classifier. A new learner could concentrate on recurring errors.

## Intuition

\`\`\`learninglab
{"kind":"adarow"}
\`\`\`

### Train a second stump

Give twenty examples equal weight. Each starts at 0.05. A tree with one split gets four wrong. Those four carry 0.2 of the total weight.

In the textbook binary update with full learning rate, the four errors share half the new weight. Each gets 0.125. The sixteen correct rows share the other half, about 0.031 each.

Change the error count to one. A single row now carries as much weight as all nineteen others together. What if its label is wrong?

## Mathematics

\`\`\`learninglab
{"kind":"adavote"}
\`\`\`

### How much should one stump count?

Encode both answers as $-1$ and $+1$. Let $e$ be the total normalized weight of the errors. For $0<e<0.5$ the signed binary vote weight is

$$a=\\tfrac12\\log((1-e)/e).$$

At $e=0.2$ the weight is about 0.693. A correct row gets multiplied by $e^{-a}=0.5$ where the exponential uses Euler’s number. A wrong row gets multiplied by $e^a=2$.

The two totals are now $0.8(0.5)=0.4$ and $0.2(2)=0.4$. Normalize them to sum to one. That explains the equal halves in Intuition.

Add the weighted predictions and take the sign. A perfect learner can stop training. A chance-level binary learner gets zero weight.

### Derive the vote from its effect on the loss

For a proposed vote of size a, the correctly classified weight is 1−e and the incorrect weight is e. The exponential loss after the update is (1−e) exp(−a) + e exp(a).

At the minimum the downward slope of the first term balances the upward slope of the second. Rearranging gives exp(2a) = (1−e)/e. Taking the logarithm and halving recovers the plotted vote.

At e = 0.2 the minimized loss factor is 0.8. A learner that misses half the current weight cannot reduce this loss at all. A later weak learner faces a different distribution even though the rows stay the same.

## In Practice

### Watch the hard examples

Inspect rows that keep attracting weight. They may represent a rare group or a labeling error. Compare performance across boosting rounds on validation data.

Try depth-one trees first. Reduce the learning rate if the predictions become unstable. The exact half-weight calculation above uses the full binary update. Multiclass implementations can report different weight scales.

### Inspect the disagreements between rounds

Log the row identifiers that the first three stumps miss. Persistent errors can expose a feature the model needs or a mislabeled observation. Correct only verified labelling mistakes and evaluate subsequent rounds on untouched data.

A noisy label can keep attracting weight even after most predictions are correct. Watch the gap between training and validation scores for signs of [overfitting](/topic/overfitting-article).

## Implementation

### Follow the validation score

\`\`\`python
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
X, y = make_moons(n_samples=500, noise=0.25, random_state=7)
Xtr, Xv, ytr, yv = train_test_split(X, y, random_state=7)
model = AdaBoostClassifier(n_estimators=60, learning_rate=0.5, random_state=7)
model.fit(Xtr, ytr)
for i, accuracy in enumerate(model.staged_score(Xv, yv), 1):
    if i == 1 or i % 10 == 0:
        print(i, round(accuracy, 3))
\`\`\`

Find a stopping round on validation data. Reserve a separate set for reporting final performance.

## Test Yourself

\`\`\`quiz
{
  "id": "adaboost-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "adaboost-0",
      "type": "multiple-choice",
      "question": "Four of twenty equally weighted points are wrong. What is the error weight?",
      "options": [
        "0.5",
        "4",
        "0.2"
      ],
      "correctAnswer": 2,
      "explanation": "Each row carries 1/20 of the weight. The four mistakes contribute 4 × 1/20 = 0.20."
    },
    {
      "id": "adaboost-1",
      "type": "multiple-choice",
      "question": "Which rows gain relative weight?",
      "options": [
        "Misclassified rows",
        "Only correctly classified rows",
        "Rows with larger IDs"
      ],
      "correctAnswer": 0,
      "explanation": "The update increases the relative cost of repeated mistakes."
    },
    {
      "id": "adaboost-2",
      "type": "multiple-choice",
      "question": "What happens at binary error 0.5?",
      "options": [
        "The next vote is infinite",
        "The vote weight is zero",
        "Training accuracy becomes one"
      ],
      "correctAnswer": 1,
      "explanation": "At error 0.5 the odds of a correct prediction are 0.5/0.5 = 1. The logarithm of 1 is zero, so the vote has no weight."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

AdaBoost trains a sequence of classifiers. Each update shifts weight toward previous mistakes. The final classifier combines weighted votes.

## Glossary

- **Stump**. A decision tree with a single split.
- **Weighted error**. The fraction of total weight assigned to mistakes.
- **Ensemble**. A prediction formed from several models.

## References

[Scikit-learn guide to AdaBoost](https://scikit-learn.org/stable/modules/ensemble.html)

## Related Concepts

In [gradient boosting](/topic/gradient-boosting-article), the next tree learns a correction. In a [random forest](/topic/random-forests-article), trees train independently. Which approach would keep revisiting a mislabeled row?
`;export{e as default};
