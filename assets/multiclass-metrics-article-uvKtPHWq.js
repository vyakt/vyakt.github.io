const e=`---
id: multiclass-metrics-article
title: "Metrics: Multiclass Classification"
description: "A support desk routes 82 out of 100 tickets correctly. What happens to the customers who need help with account security?"
searchDescription: "Follow 100 support tickets through a multiclass confusion matrix. Calculate per-class precision, recall and F1, then compare micro, macro and weighted averages."
heroImage: /images/lessons/multiclass.svg
duration: 25
difficulty: intermediate
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1997
    title: Pairwise coupling
    description: Trevor Hastie and Robert Tibshirani
  - year: 2004
    title: Revisiting one against all
    description: Ryan Rifkin and Aldebaro Klautau
---

# Metrics: Multiclass Classification

## Prerequisites

You need fractions and percentages. We will count every decision before calculating a score.

## Evolution

### 1997: Pairwise coupling

Pairwise coupling combined probabilities from two-class comparisons to estimate a distribution over several classes. Pairwise decisions need a rule that brings the separate answers together.

[Trevor Hastie and Robert Tibshirani](https://proceedings.neurips.cc/paper/1997/file/70feb62b69f16e0238f741fab228fec2-Paper.pdf)

### 2004: Revisiting one against all

The authors compared multiclass strategies using well-tuned binary classifiers. Their results made a case for keeping one-vs-rest as a serious baseline.

[Ryan Rifkin and Aldebaro Klautau](https://www.jmlr.org/papers/v5/rifkin04a.html)

## Intuition

### Introduction

A customer writes, “Someone changed my address. I never asked for that.”

The message goes to Orders. An agent checks the delivery address, reads the last sentence again and passes the ticket to Security. The customer has already waited in the wrong queue.

The shop uses a model to choose the first team that reads each message. Orders handles deliveries. Returns handles refunds. Security handles account access. Every ticket gets exactly one destination.

The shop has saved 100 tickets that the model never saw during training. An experienced agent has read each message and recorded the team that should have handled it first. We will use those decisions as our reference.

### Accuracy

Select **Replay**. Each ticket carries its correct team’s colour. The letter shows where the model sent it. Watch for a Security ticket carrying an O.

\`\`\`learninglab
{"kind": "evaluation", "scene": "tickets", "mode": "sort", "title": "Ticket classification", "reading": "Of the 60 Orders tickets, 54 went to Orders, five to Returns and one to Security. The corresponding counts are 3, 24, 3 for Returns and 4, 2, 4 for Security."}
\`\`\`

The model gets 82 tickets right. If the manager picked a ticket at random, the chance of finding the right first assignment would be 82%. This is the model’s **accuracy** on these tickets.

Now read the bottom queue in the table. Security should have handled ten tickets. It received only four of those ten. The other six customers had to rely on someone passing their messages along.

The manager has a second concern. How many tickets in the Security inbox really belong there? The team received eight. Only four needed its help.

These questions start from different lists. One starts with the ten customers who needed Security. The other starts with the eight messages that reached Security. The same four messages appear on both lists.

### Confusion matrix

We can put all three teams’ lists into one table. Read across a row to follow the tickets that belong to a team. Read down a column to inspect the inbox the model created.

| Actual team | Orders | Returns | Security | Total |
| --- | ---: | ---: | ---: | ---: |
| Orders | 54 | 5 | 1 | 60 |
| Returns | 3 | 24 | 3 | 30 |
| Security | 4 | 2 | 4 | 10 |
| Received | 61 | 31 | 8 | 100 |

The diagonal runs from the top left to the bottom right. Its entries are the correct assignments. Everything off that diagonal is a transfer somebody may have to make.

The table is called a **confusion matrix**. The cell containing four in the Security row and Orders column includes messages like the one about the changed address.

## Mathematics

### Class counts

Select **Security**. Treat Security as the positive class and combine the other two teams into a single negative class. This is a way to count decisions. We can do it with the predictions we already have.

\`\`\`learninglab
{"kind": "evaluation", "scene": "tickets", "mode": "inbox", "title": "Counts by class", "reading": "Security has four true positives, six false negatives, four false positives and 86 true negatives. Orders has 54, six, seven and 33. Returns has 24, six, seven and 63."}
\`\`\`

The diagonal cell gives us four **true positives** (TP). The other entries on that row are the four tickets sent to Orders and the two sent to Returns. They give us six **false negatives** (FN).

The remaining entries in the Security column give us four **false positives** (FP). The model sent one Orders ticket and three Returns tickets to Security.

The rest of the table contains 86 **true negatives** (TN) for Security. An Orders ticket sent to Returns belongs here. The model made a routing mistake, but it correctly kept that message out of Security.

### Precision and recall

A team that receives messages from other queues spends time reading them. **Precision** measures the share of its inbox that belongs there.

$$P=\\frac{TP}{TP+FP}=\\frac{4}{4+4}=0.50$$

A customer who goes to the wrong team may wait longer. **Recall** measures the share of all tickets needing that team that reached it directly.

$$R=\\frac{TP}{TP+FN}=\\frac{4}{4+6}=0.40$$

The number of tickets that actually belong to a class is its **support**. Security has support ten, even though eight messages arrive in its inbox.

### Per-class F1

Think of keeping both lists on the desk. The inbox contains eight tickets. The reference list contains ten. Each correct ticket appears twice across the two lists.

The **F1 score** counts the copies of the matching tickets and divides by the combined length of the lists. This is also the harmonic mean of precision and recall.

$$F_1=\\frac{2TP}{2TP+FP+FN}=\\frac{2\\times4}{8+10}=\\frac{8}{18}\\approx0.4444$$

Choose Orders in the animation. Orders receives 61 messages, needs 60 and gets 54 of those. Its F1 is $108/121$. Repeating the calculation for Returns gives $48/61$.

| Team | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Orders | 60 | 88.52% | 90% | 89.26% |
| Returns | 30 | 77.42% | 80% | 78.69% |
| Security | 10 | 50% | 40% | 44.44% |

### Macro average

Suppose each team sends a representative to the weekly review. Each representative brings one F1 score. Give all three representatives an equal vote.

$$F_{1,\\mathrm{macro}}=\\frac{1}{3}\\left(\\frac{108}{121}+\\frac{48}{61}+\\frac{8}{18}\\right)\\approx0.7080$$

This **macro average** gives Security one third of the influence. Calculate each team’s F1 first. Averaging precision and recall separately and then taking their harmonic mean generally gives a different result.

### Weighted average

Now imagine that every ticket carries the F1 score of the team it actually needed. The Orders score appears 60 times. The Security score appears ten times.

$$F_{1,\\mathrm{weighted}}=\\frac{60F_{1,O}+30F_{1,R}+10F_{1,S}}{100}\\approx0.8160$$

The weights come from the row totals. A team cannot increase its weight simply by receiving more predictions. A change in the mix of incoming requests, however, changes the weights.

### Micro average

Follow the address-change ticket again. Security recorded one missed ticket. Orders recorded one unwanted ticket. The same wrong assignment contributes one FN to its real team and one FP to its predicted team.

The **micro average** adds the counts before computing a score. The 82 correct tickets produce 82 true positives. The 18 errors contribute 18 false positives and 18 false negatives.

$$F_{1,\\mathrm{micro}}=\\frac{2\\times82}{2\\times82+18+18}=0.82$$

Micro precision and micro recall also equal 82%. The equality with accuracy follows because every ticket has exactly one true team and one predicted team, and we counted all teams.

If a ticket can carry several labels, one ticket can contribute several correct labels and a missed label. The counting argument changes. The same warning applies if the report includes only a subset of classes.

## In Practice

### Model comparison

The shop tests another model on the same messages. Select **Model B**. Follow the Security row, then check the Orders row. The diagonal total stays at 82.

\`\`\`learninglab
{"kind": "evaluation", "scene": "tickets", "mode": "compare", "title": "F1 scores by model", "reading": "Model B routes the three rows as 50, 8, 2 and 3, 24, 3 and 1, 1, 8. Both models have 82% accuracy. Macro F1 rises from 70.80% to 77.82%."}
\`\`\`

Security now gets eight of the ten tickets it needs. It also receives five false alarms. Its precision rises to $8/13$ and recall rises to $8/10$. The team has to read 13 messages instead of eight.

Orders gets 50 of its 60 tickets directly. It used to get 54. The shop has traded four correct Orders assignments for four correct Security assignments in the totals.

### Capacity and recall

Suppose the shop can process 14 Security tickets in this batch. The team requires at least 75% recall. Model B meets both conditions. Model A fits the workload but misses the recall requirement.

If the team can process only 12, neither model meets both conditions. Changing the averaging method cannot create room in the queue. The shop needs a different routing rule, another reviewer or a revised service target.

The matrix can reveal which transfers to investigate. Read the four Security tickets that Model A sent to Orders. Do they mention addresses, deliveries or changed phone numbers? The table tells us where to look. The messages tell us why.

### Small samples and missing classes

Security has only ten examples. Moving one correct ticket changes its measured recall by ten percentage points. Report the count beside the percentage and repeat the comparison on more messages before changing the service.

Suppose a later batch contains Security tickets but the model never chooses Security. Precision would divide by zero. Recall would be zero. In the count formula, F1 is zero because there are misses and no matches.

If the batch contains no Security requests either, the F1 denominator vanishes. Decide which teams the report covers and how to mark undefined scores. State that policy whenever you compare monthly averages.

## Implementation

### Actual and predicted labels

The rows below hold counts in the order Orders, Returns, Security. Run the blocks in order. The first function expands each cell into the corresponding number of actual and predicted labels.

\`\`\`python
teams = ["Orders", "Returns", "Security"]
A = [[54, 5, 1], [3, 24, 3], [4, 2, 4]]
B = [[50, 8, 2], [3, 24, 3], [1, 1, 8]]

def ticket_log(matrix):
    actual, sent = [], []
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            actual.extend([teams[i]] * count)
            sent.extend([teams[j]] * count)
    return actual, sent

actual, sent = ticket_log(A)
print(len(actual), sum(a == b for a, b in zip(actual, sent)))
\`\`\`

This reconstruction preserves every count. It cannot tell us which individual customers would receive different decisions under the two models. We would need their ticket identifiers for that.

### Per-class metrics

Keep the row and column order fixed. The following code prints support, inbox size and F1. Each team in this example appears in both lists.

\`\`\`python
def report(matrix):
    scores, weights = [], []
    for i, row in enumerate(matrix):
        hits = row[i]
        support = sum(row)
        inbox = sum(r[i] for r in matrix)
        f1 = 2 * hits / (support + inbox)
        scores.append(f1)
        weights.append(support)
        print(teams[i], support, inbox, round(f1, 4))
    micro = sum(row[i] for i, row in enumerate(matrix)) / sum(weights)
    macro = sum(scores) / len(scores)
    weighted = sum(s*w for s, w in zip(scores, weights)) / sum(weights)
    return micro, macro, weighted

for model in [A, B]:
    print([round(s, 4) for s in report(model)])
\`\`\`

Model A gives 0.82, 0.7080 and 0.8160. Model B gives 0.82, 0.7782 and 0.8245. Keep full precision until the final display.

### Verification with scikit-learn

The library accepts the individual labels. We explicitly list the teams and choose zero for any undefined score in this report.

\`\`\`python
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from math import isclose

for model in [A, B]:
    y, pred = ticket_log(model)
    assert confusion_matrix(y, pred, labels=teams).tolist() == model
    print(classification_report(y, pred, labels=teams, digits=4, zero_division=0))
    for method, value in zip(["micro", "macro", "weighted"], report(model)):
        assert isclose(value, f1_score(y, pred, labels=teams,
                                      average=method, zero_division=0))
\`\`\`

Try moving one Security ticket from the Orders column to the Security column in a copy of Model A. Which teams gain F1? Which team keeps exactly the same score?

## Test Yourself

\`\`\`quiz
{
  "id": "multiclass-metrics-quiz",
  "title": "Metrics: Multiclass Classification",
  "passingScore": 75,
  "questions": [
    {
      "id": "multiclass-metrics-1",
      "type": "multiple-choice",
      "question": "A Security request goes to Orders. Which counts increase?",
      "options": [
        "Security FP and Orders FN",
        "Security FN and Orders FP",
        "Security TP and Orders TN"
      ],
      "correctAnswer": 1,
      "explanation": "The intended team missed it and the receiving team got an unwanted ticket."
    },
    {
      "id": "multiclass-metrics-2",
      "type": "multiple-choice",
      "question": "What is the support of Security under Model A?",
      "options": [
        "10",
        "8",
        "4"
      ],
      "correctAnswer": 0,
      "explanation": "Support is the total of the actual Security row."
    },
    {
      "id": "multiclass-metrics-3",
      "type": "multiple-choice",
      "question": "Which fraction measures Security precision for Model A?",
      "options": [
        "4/10",
        "8/10",
        "4/8"
      ],
      "correctAnswer": 2,
      "explanation": "Four of the eight tickets in its inbox belong there."
    },
    {
      "id": "multiclass-metrics-4",
      "type": "multiple-choice",
      "question": "What happens to Security when an Orders ticket goes to Returns?",
      "options": [
        "It records a false negative",
        "It records a true negative",
        "It records a false positive"
      ],
      "correctAnswer": 1,
      "explanation": "The ticket neither needed nor reached Security."
    },
    {
      "id": "multiclass-metrics-5",
      "type": "multiple-choice",
      "question": "Which F1 average gives every team an equal vote?",
      "options": [
        "Macro",
        "Micro",
        "Support-weighted"
      ],
      "correctAnswer": 0,
      "explanation": "Macro F1 gives every class one term in the mean."
    },
    {
      "id": "multiclass-metrics-6",
      "type": "multiple-choice",
      "question": "How many false positives enter the micro calculation for Model A?",
      "options": [
        "36",
        "82",
        "18"
      ],
      "correctAnswer": 2,
      "explanation": "Each wrong assignment adds exactly one FP to the receiving class."
    },
    {
      "id": "multiclass-metrics-7",
      "type": "multiple-choice",
      "question": "Which score stays fixed when switching from A to B?",
      "options": [
        "Macro F1",
        "Micro F1",
        "Security recall"
      ],
      "correctAnswer": 1,
      "explanation": "With all classes included and one label per ticket, micro F1 equals accuracy."
    },
    {
      "id": "multiclass-metrics-8",
      "type": "multiple-choice",
      "question": "Which model meets a 12-ticket Security limit and 75% Security recall?",
      "options": [
        "Neither",
        "A",
        "B"
      ],
      "correctAnswer": 0,
      "explanation": "Model A misses the recall target. Model B sends 13 tickets."
    },
    {
      "id": "multiclass-metrics-9",
      "type": "multiple-choice",
      "question": "What is precision if no ticket is sent to Security?",
      "options": [
        "Always zero",
        "Always one",
        "Undefined"
      ],
      "correctAnswer": 2,
      "explanation": "The inbox is empty, so its precision has a zero denominator."
    }
  ]
}
\`\`\`

## Summary

The support desk can count a single assignment in several ways. A row describes the customers who needed a team. A column describes the work that arrived there. The diagonal links the two.

Micro F1 pools decisions. Macro F1 gives teams equal weight. Weighted F1 follows the observed mix of tickets. Keep individual team counts visible when a missed request matters.

## Glossary

- **Class** is one of the possible destinations.
- **Support** counts the actual examples of a class.
- **Precision** is the fraction of a team’s inbox that belongs there.
- **Recall** is the fraction of the team’s actual tickets that reached it.
- **F1** is twice the number of matches divided by the total length of both lists.
- **Micro, macro and weighted** describe how the class results are combined.

## References

- [Scikit-learn guide to classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
- [Precision, recall, F-score and support](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html)

## Related Concepts

Explore how [multiclass classifiers](/topic/multiclass-article) choose a team. Follow one positive class through a changing threshold in [Metrics: Binary Classification](/topic/classification-metrics-article).
`;export{e as default};
