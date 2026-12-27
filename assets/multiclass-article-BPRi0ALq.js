const e=`---
id: multiclass-article
title: "Multiclass Classification: OvR and OvO"
description: "How can a set of yes-or-no decisions route a support ticket to the right team?"
searchDescription: "Compare one-vs-rest scores and one-vs-one votes for the same support ticket. Count the classifiers and fit both strategies in Python."
heroImage: /images/lessons/multiclass.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - supervised-learning
timeline:
  - year: 1997
    title: Pairwise coupling
    description: Trevor Hastie and Robert Tibshirani
  - year: 2004
    title: Revisiting one against all
    description: Ryan Rifkin and Aldebaro Klautau
---

# Multiclass Classification: OvR and OvO

## Prerequisites

[Logistic Regression: From Probability to Prediction](/topic/logistic-regression-article)

## Evolution

### 1997: Pairwise coupling

Pairwise coupling combined probabilities from two-class comparisons to estimate a distribution over several classes. Pairwise decisions need a rule that brings the separate answers together.

[Trevor Hastie and Robert Tibshirani](https://proceedings.neurips.cc/paper/1997/file/70feb62b69f16e0238f741fab228fec2-Paper.pdf)

### 2004: Revisiting one against all

The authors compared multiclass strategies using well-tuned binary classifiers. Their results made a case for keeping one-vs-rest as a serious baseline.

[Ryan Rifkin and Aldebaro Klautau](https://www.jmlr.org/papers/v5/rifkin04a.html)

## Intuition

### Introduction

A customer writes to an online shop.

> Someone changed my address. I never asked for that.

A support agent sees two clues. A delivery address sounds like a job for **Orders**. An unauthorised change sounds like a job for **Security**. A third team, **Returns**, handles refunds.

Only one team can open the ticket first. How can a classifier trained to answer a yes-or-no question make that choice?

### One vs Rest

The first version of the ticket contains only the opening sentence. What changes when the agent includes the second sentence with **Add denial**?

\`\`\`learninglab
{"kind":"ticket-start"}
\`\`\`

Each team has its own classifier. The Orders classifier learns from Orders tickets on one side and all other tickets on the other. The Returns and Security classifiers do the same for their teams.

The highest score wins. With just the first sentence, Orders leads with **0.61**. After the denial, Security leads with **0.34**. These are decision scores. A score of 0.34 does not mean a 34% chance.

### One vs One

The second approach asks a narrower question. If the only choices were Orders and Returns, which team should handle the ticket?

Each pair gets a separate classifier. With the denial included, Orders beats Returns. Security beats both. The ticket goes to Security with **two votes**.

### Disagreement

The customer adds a final sentence. **Can I get a refund?**

With both additions selected, the highest score belongs to Security, but Returns wins two pairwise contests. The two strategies learned from different combinations of tickets.

Which mistake would matter more to the shop, a delayed refund or a missed account takeover?

### Model Counts

With three teams, both approaches train three classifiers. The difference becomes visible when the shop adds a fourth team.

\`\`\`learninglab
{"kind":"experiment","scene":"multiclass","control":"Classes","output":"Pairwise models","labels":["One vs rest","One vs one"],"rows":[[3,3,3,3],[4,4,6,6],[5,5,10,10],[6,6,15,15],[8,8,28,28],[10,10,45,45],[12,12,66,66]]}
\`\`\`

A new team needs one more team score. It also needs a contest against every existing team. With six teams the shop needs six scores or fifteen pairwise votes.

## Mathematics

### The Ticket

The shop assigns each ticket to Orders, Returns or Security. In this simulated example, each ticket has three binary features. They record an address reference, a refund request and a denial of authorisation, in that order.

The message “Someone changed my address. I never asked for that.” has features **(1, 0, 1)**.

\`\`\`learninglab
{"kind":"ticket-math"}
\`\`\`

### Scores

Each one-vs-rest model fits a binary logistic regression. Its score is an intercept plus the weights of the clues present. For the Security model, the rounded coefficients are

| Intercept | Address | Refund | Denial |
| --- | --- | --- | --- |
| −1.115 | −0.210 | −0.848 | +1.660 |

The refund feature is zero. The other two weights contribute.

$$s_{\\text{Security}}=-1.115-0.210+1.660=0.335$$

The full scores round to −0.75 for Orders, −2.16 for Returns and 0.34 for Security. The winning class is the index of the largest score.

$$\\hat c=\\arg\\max_c s_c(x)$$

### Votes

For each pair the first team has label 0 and the second has label 1. A positive score gives the vote to the second team. In this example a zero score goes to the first.

| Pair | Score | Vote |
| --- | --- | --- |
| Orders vs Returns | −0.85 | Orders |
| Orders vs Security | +0.60 | Security |
| Returns vs Security | +1.20 | Security |

Security wins two contests. Orders wins one. The winning margin in a contest does not change its vote.

### Counting Pairs

For K teams, each team has K − 1 opponents. The product counts every pair twice. Orders against Security and Security against Orders share a single model.

$$\\binom{K}{2}=\\frac{K(K-1)}{2}$$

\`\`\`learninglab
{"kind":"experiment","control":"Classes","output":"Pairwise models","rows":[[3,3],[4,6],[5,10],[6,15],[8,28],[10,45],[12,66]],"calculation":"For {x} classes there are {x} × ({x} − 1) / 2 = {y} pairs."}
\`\`\`

With four teams, there are 4 × 3 / 2 = 6 pairs. A fifth team adds four more. For K ≥ 3, one-vs-rest uses K models. With just two teams a single binary model is enough for either strategy.

## In Practice

### Conflicting Signals

The customer mentions an address, denies requesting the change and asks for a refund. Which team should see the ticket first?

\`\`\`learninglab
{"kind":"ticket-compare"}
\`\`\`

All three one-vs-rest scores are negative. Security still wins because −0.51 is higher than −0.56 and −1.60. In the direct Returns versus Security contest, the score is about −0.06. That narrow win gives Returns its second vote.

An experienced agent could review cases where the two methods disagree. The shop can measure the extra workload and the number of missed Security tickets on a fresh batch.

### Ties

A different ticket could give Orders a win over Returns, Returns a win over Security and Security a win over Orders. Each team would have one vote.

The shop needs a tie rule before evaluation. A manual review queue is one option. Some implementations use the underlying scores to break ties.

### Training Data

Each team contributes six examples here. A one-vs-rest model sees all 18 tickets. A pairwise model sees just 12. With many teams, the smaller [training sets](/topic/training-test-data-article) can partly offset the larger number of models.

A [confusion matrix](/topic/confusion-matrix-article) shows which tickets get misrouted. The [multiclass metrics lesson](/topic/multiclass-metrics-article) follows the consequences for the same three teams.

## Implementation

### Training Tickets

The shop has 18 simulated training tickets. Each three-digit code describes a ticket. For example, 101 means address and denial, with no refund request. Different messages can share a code.

The first loop fits one model per team. The second fits each pair using only its own rows. The four queries match the combinations in the figure.

\`\`\`python
import numpy as np
from itertools import combinations
from sklearn.linear_model import LogisticRegression

teams = ["Orders", "Returns", "Security"]
# Each digit marks a clue: address, refund, unauthorised activity.
groups = ["100 100 100 100 110 000",
          "010 010 010 110 011 011",
          "001 001 001 101 101 011"]
X = np.array([list(map(int, row)) for group in groups for row in group.split()])
y = np.repeat(np.arange(3), 6)
cases = np.array([[1, 0, 0], [1, 0, 1], [1, 1, 0], [1,1,1]])

def fit(rows, target):
    model = LogisticRegression(tol=1e-10).fit(X[rows], y[rows] == target)
    return model.decision_function(cases)

scores = np.column_stack([fit(y >= 0, j) for j in range(3)])
votes = np.zeros_like(scores, dtype=int)
for i, j in combinations(range(3), 2):
    margin = fit((y == i) | (y == j), j)
    winners = np.where(margin > 0, j, i)
    votes[np.arange(len(cases)), winners] += 1

for clues, row, tally in zip(cases, scores, votes):
    print(clues, row.round(2), tally)
    winners = np.flatnonzero(tally == tally.max())
    route = teams[winners[0]] if len(winners) == 1 else "Manual review"
    print("OvR", teams[row.argmax()], "OvO", route)
\`\`\`

### Results

| Clues | Highest score | Most votes |
| --- | --- | --- |
| Address | Orders | Orders |
| Address and denial | Security | Security |
| Address and refund | Returns | Returns |
| All three | Security | Returns |

The code prints the raw scores and vote counts before selecting a team. The rows check how the two methods combine evidence. Measuring accuracy would require separate labelled tickets.

## Test Yourself

\`\`\`quiz
{
  "id": "multiclass-quiz",
  "title": "Ticket routing",
  "description": "Each answer includes a worked explanation.",
  "questions": [
    {
      "id": "multiclass-1",
      "type": "multiple-choice",
      "question": "The scores for Orders, Returns and Security are −1.60, −0.56 and −0.51. Which team wins one-vs-rest?",
      "options": [
        "Returns",
        "Security",
        "No team"
      ],
      "correctAnswer": 1,
      "explanation": "Security has the largest score, even though every score is negative."
    },
    {
      "id": "multiclass-2",
      "type": "multiple-choice",
      "question": "A fifth team joins four existing teams. How many extra pairwise models are needed?",
      "options": [
        "One",
        "Four",
        "Ten"
      ],
      "correctAnswer": 1,
      "explanation": "The fifth team faces each of the four existing teams once."
    },
    {
      "id": "multiclass-case",
      "type": "multiple-choice",
      "question": "Orders beats Returns, Returns beats Security and Security beats Orders. What do the votes establish?",
      "options": [
        "Orders wins",
        "Each team wins once",
        "Security wins"
      ],
      "correctAnswer": 1,
      "explanation": "The votes are tied. A separate rule is needed to route the ticket."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "The examples in Mathematics show how the decisions change.",
  "feedbackOnFail": "The worked examples in Mathematics cover each step."
}
\`\`\`

## Summary

One-vs-rest compares a score for each team. One-vs-one counts wins between pairs. Even when both approaches train three classifiers, they can send the same ticket to different teams.

## Glossary

- **One-vs-rest (OvR)**. Each classifier distinguishes one class from the remaining classes.
- **One-vs-one (OvO)**. Each classifier distinguishes a pair of classes.

## References

[scikit-learn.org · Multiclass Classification: OvR and OvO](https://scikit-learn.org/stable/modules/multiclass.html)

## Related Concepts

The same strategies appear in [support vector machines](/topic/svm-article). Misrouted cases appear in the [confusion matrix](/topic/confusion-matrix-article).
`;export{e as default};
