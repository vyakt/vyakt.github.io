const e=`---
id: self-training-article
title: "Self-Training and Pseudo-Labels"
description: "Which unlabeled examples should a classifier teach itself?"
searchDescription: "Set a confidence threshold for a classifier that labels its own examples. Count the pseudo-labels accepted and see how early errors can spread."
heroImage: /images/lessons/self-training.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - semi-supervised-learning
timeline:
  - year: 1995
    title: Learning from a few word senses
    description: David Yarowsky
  - year: 2002
    title: Learning with label propagation
    description: Xiaojin Zhu and Zoubin Ghahramani
---

# Self-Training and Pseudo-Labels

## Prerequisites

[Probability Calibration](/topic/calibration-article)

## Evolution

### 1995: Learning from a few word senses

Yarowsky used reliable initial cues to label word occurrences and then learned additional cues from those assignments. This illustrates the feedback loop behind self-training.

[David Yarowsky](https://aclanthology.org/P95-1026/)

### 2002: Learning with label propagation

Their report described passing labels through a similarity graph. Labeled examples act as fixed sources of information for their unlabeled neighbors.

## Intuition

A small set of labelled photos can train a first classifier. It can then propose labels for the rest. A wrong proposal that gets accepted becomes part of the evidence used in the next fit.

\`\`\`learninglab
{"kind":"experiment","scene":"self-training","control":"Confidence cutoff","output":"Rows accepted","labels":["Row A","Row B","Row C","Row D","Row E"],"rows":[[0.5,1,1,1,1,1,5],[0.6,0,1,1,1,1,4],[0.7,0,0,1,1,1,3],[0.75,0,0,1,1,1,3],[0.8,0,0,0,1,1,2],[0.85,0,0,0,1,1,2],[0.9,0,0,0,1,1,2],[0.95,0,0,0,0,1,1],[0.99,0,0,0,0,0,0]]}
\`\`\`

### Which unlabeled examples should a classifier teach itself?

The largest class probabilities for five rows are 0.52, 0.64, 0.78, 0.91 and 0.98. Raise the cutoff. A bar of one means the row joins the next training round.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Confidence cutoff","output":"Rows accepted","rows":[[0.5,5],[0.6,4],[0.7,3],[0.75,3],[0.8,2],[0.85,2],[0.9,2],[0.95,1],[0.99,0]],"calculation":"Count scores strictly above {x}. This round accepts {y} of five."}
\`\`\`

### Count which predictions become labels

At a cutoff of 0.8, only probabilities 0.91 and 0.98 qualify. Assign each row its highest-scoring class and move it into the [training set](/topic/training-test-data-article). Refit before considering the remaining rows.

If those probabilities are reliable, the expected number of wrong labels in the pair is 0.09 + 0.02 = 0.11. Accepting the 0.78 row adds another 0.22 in expected mistakes.

The chart uses a strict greater-than test. A score equal to the cutoff stays unlabeled. Stop when no more cases qualify, all rows have labels or the iteration budget runs out.

The argmax picks a class label. The maximum is the probability assigned to it. Only the second quantity is compared with the cutoff τ.

$$\\hat y_i=\\arg\\max_c p(c\\mid x_i),\\qquad \\max_c p(c\\mid x_i)>\\tau$$

## In Practice

### Self-training in practice

Reserve a genuinely labeled validation set. Track confidence and error by class. Compare with the same model trained only on original labels.

### Where it can go wrong

Confident mistakes can reinforce themselves. A model that favors the majority class may keep adding mostly majority examples.

## Implementation

### Reproduce the chart

The input is **confidence cutoff**. Each line prints the input, the measurements (Row A, Row B, Row C, Row D, Row E) and the result (rows accepted).

\`\`\`python
def experiment(x):
    scores = [0.52, 0.64, 0.78, 0.91, 0.98]
    bars = [int(p > x) for p in scores]
    result = sum(bars)
    return bars, result

for x in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The code hides all but fifteen training labels. A shallow tree can give very confident scores from tiny leaves. Compare the first model with the final one on the untouched test rows and inspect which classes gained labels.

\`\`\`python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
from sklearn.model_selection import train_test_split
X, test, y, truth = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.tree import DecisionTreeClassifier
partial = y.copy()
partial[15:] = -1  # keep only 15 training labels
model = SelfTrainingClassifier(DecisionTreeClassifier(max_depth=3, random_state=42)).fit(X, partial)
print("Test accuracy", model.score(test, truth))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "self-training-quiz",
  "title": "Self-training · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "self-training-1",
      "type": "multiple-choice",
      "question": "At a cutoff of 0.95 how many rows enter?",
      "options": [
        "Two",
        "One"
      ],
      "correctAnswer": 1,
      "explanation": "Only the row scored 0.98 clears the 0.95 cutoff. Lowering the cutoff would admit less confident predictions."
    },
    {
      "id": "self-training-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Confidence cutoff” to 0.8. Which value do you get for “Rows accepted” (rounded)?",
      "options": [
        "2",
        "5"
      ],
      "correctAnswer": 0,
      "explanation": "At 0.8 the calculation gives 2. The bars read row a = 0, row b = 0, row c = 0, row d = 1, row e = 1."
    },
    {
      "id": "self-training-case",
      "type": "multiple-choice",
      "question": "A confidence equals the cutoff exactly. Does this example accept the row?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "The selection rule uses a strict greater-than comparison."
    }
  ]
}
\`\`\`

## Summary

Self-training adds confident predictions to the labelled set and fits again. Check the quality of the accepted labels at several cutoffs.

## Glossary

- **Pseudo-label** — A training target supplied by a model prediction.

## References

[scikit-learn.org · Self-Training and Pseudo-Labels](https://scikit-learn.org/stable/modules/semi_supervised.html)

## Related Concepts

Check [probability calibration](/topic/calibration-article) before trusting high confidence. To use similarities between unlabeled examples, try [label propagation](/topic/label-propagation-article).
`;export{e as default};
