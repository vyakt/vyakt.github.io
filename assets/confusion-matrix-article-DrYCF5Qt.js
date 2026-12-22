const e=`---
id: confusion-matrix-article
title: "The Confusion Matrix"
description: "Which mistakes change when a spam filter gets stricter?"
searchDescription: "Move a spam filter’s threshold and track true positives, false positives, true negatives and false negatives. See which emails each decision puts at risk."
heroImage: /images/lessons/confusion-matrix.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1982
    title: What an ROC area means
    description: James Hanley and Barbara McNeil
  - year: 2006
    title: ROC and precision–recall curves
    description: Jesse Davis and Mark Goadrich
---

# The Confusion Matrix

## Prerequisites

[Logistic Regression: From Probability to Prediction](/topic/logistic-regression-article)

## Evolution

### 1982: What an ROC area means

The authors explained area under the ROC curve in terms of ranking a randomly chosen positive and negative example. The interpretation is useful even when no threshold has been selected.

### 2006: ROC and precision–recall curves

The authors related points and dominance in the two spaces. A false-positive rate that looks small can still translate into many unwanted alerts when negatives are abundant.

[Jesse Davis and Mark Goadrich](https://pages.cs.wisc.edu/~shavlik/abstracts/davis.icml06.abstract.html)

## Intuition

A spam filter makes two kinds of mistakes. Junk can reach the inbox and an important message can go missing. Each complaint points to a different cell of the confusion matrix.

\`\`\`learninglab
{"kind":"experiment","scene":"confusion-matrix","control":"Threshold","output":"Correct decisions","labels":["True positives","False positives","False negatives","True negatives"],"rows":[[0,3,3,0,0,3],[0.2,3,2,0,1,4],[0.35,3,1,0,2,5],[0.5,2,1,1,2,4],[0.7,1,1,2,2,3],[0.85,1,0,2,3,4],[1,0,0,3,3,3]]}
\`\`\`

### Which mistakes change when a spam filter gets stricter?

Six messages receive scores 0.1, 0.3, 0.4, 0.6, 0.8 and 0.9. The actual spam messages are the third, fourth and sixth. Raise the threshold to let more mail through.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Threshold","output":"Correct decisions","rows":[[0,3],[0.2,4],[0.35,5],[0.5,4],[0.7,3],[0.85,4],[1,3]],"calculation":"At cutoff {x}, add the true positives and true negatives. Correct decisions = {y} of 6."}
\`\`\`

### Sort the six messages by hand

At a threshold of 0.5 the scores 0.6, 0.8 and 0.9 trigger the filter. The first and last are spam. The middle one is legitimate. That gives two true positives and one false positive.

Of the remaining messages the one at 0.4 is spam. It is the only false negative. The scores 0.1 and 0.3 contribute two true negatives. The diagonal contains four correct decisions.

Raise the threshold to 0.85. Now only the 0.9 message is flagged. There are still four correct decisions. The false alarm disappears and the number of missed messages grows to two.

Every example contributes to exactly one cell. TP and TN count the two kinds of correct decision. FP counts false alarms and FN counts missed cases. The four counts must add to the dataset size.

$$N=TP+FP+FN+TN$$

## In Practice

### Confusion matrix in practice

Put actual classes on the rows and predicted classes on the columns. Read along the actual spam row to find missed messages. Confirm the class order in your library.

### Where it can go wrong

A filter can improve accuracy while blocking important mail. Attach a cost to each kind of error and inspect examples.

## Implementation

### Reproduce the chart

The input is **threshold**. Each line prints the input, the measurements (True positives, False positives, False negatives, True negatives) and the result (correct decisions).

\`\`\`python
def experiment(x):
    scores = [0.1, 0.3, 0.4, 0.6, 0.8, 0.9]
    truth = [0, 0, 1, 1, 0, 1]
    pairs = list(zip(truth, [int(s >= x) for s in scores]))
    bars = [pairs.count(p) for p in [(1, 1), (0, 1), (1, 0), (0, 0)]]
    result = bars[0] + bars[3]
    return bars, result

for x in [0, 0.2, 0.35, 0.5, 0.7, 0.85, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The code uses three flower classes. Read each row as the true class and each column as a prediction. For any chosen class, sum the off-diagonal entries in its row to find how often it was missed.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.tree import DecisionTreeClassifier
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
from sklearn.metrics import confusion_matrix
print(confusion_matrix(truth, tree.fit(X, y).predict(test)))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "confusion-matrix-quiz",
  "title": "Confusion matrix · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "confusion-matrix-1",
      "type": "multiple-choice",
      "question": "Which count includes legitimate mail marked as spam?",
      "options": [
        "False positives",
        "False negatives"
      ],
      "correctAnswer": 0,
      "explanation": "Spam is the positive class in this example."
    },
    {
      "id": "confusion-matrix-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Threshold” to 0.5. Which value do you get for “Correct decisions” (rounded)?",
      "options": [
        "3",
        "4"
      ],
      "correctAnswer": 1,
      "explanation": "At 0.5 the calculation gives 4. The bars read true positives = 2, false positives = 1, false negatives = 1, true negatives = 2."
    },
    {
      "id": "confusion-matrix-case",
      "type": "multiple-choice",
      "question": "Can two thresholds get four messages right but miss different numbers of spam messages?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 0,
      "explanation": "An extra missed message can be offset by one fewer false alarm."
    }
  ]
}
\`\`\`

## Summary

A confusion matrix keeps false alarms separate from missed cases. Moving the threshold changes which mistakes you make.

## Glossary

- **False positive** — A negative observation that receives a positive prediction.

## References

[scikit-learn.org · The Confusion Matrix](https://scikit-learn.org/stable/modules/model_evaluation.html)

## Related Concepts

Turn the counts into [precision, recall and F1](/topic/classification-metrics-article). To compare many thresholds on a single plot, follow the [ROC curve](/topic/classification-metrics-article#roc-curve).
`;export{e as default};
