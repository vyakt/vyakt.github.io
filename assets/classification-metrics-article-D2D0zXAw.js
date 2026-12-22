const e=`---
id: classification-metrics-article
title: "Metrics: Binary Classification"
description: "A bank flags a genuine train ticket and clears a gift card bought with a stolen card. How well does its model work?"
searchDescription: "Use a bank’s fraud alerts to calculate accuracy, precision, recall and F1. Move the threshold and see why a bank can miss every fraud and still score 99%."
heroImage: /images/lessons/classification-metrics.svg
duration: 30
difficulty: beginner
tags:
  - machine-learning
  - model-evaluation
  - classification
timeline:
  - year: 2006
    title: Precision, recall and ROC curves
    description: Jesse Davis and Mark Goadrich
  - year: 2015
    title: Rare events
    description: Takaya Saito and Marc Rehmsmeier
---

# Metrics: Binary Classification

## Prerequisites

You only need fractions and percentages. We will build a [confusion matrix](/topic/confusion-matrix-article) from the bank’s decisions.

## Evolution

### 2006: Precision, recall and ROC curves

The bank can ask two questions about its false alarms. What share of genuine payments did it flag? What share of its alerts were wrong? The answers use different totals.

Jesse Davis and Mark Goadrich studied the link between two ways to plot a model’s performance. An ROC curve compares recall with the false positive rate. A precision–recall curve compares precision with recall.

### 2015: Rare events

A bank may flag only a small share of genuine payments. That can still mean thousands of false alarms. Takaya Saito and Marc Rehmsmeier showed why precision–recall plots help when the event of interest is rare.

## Intuition

### Introduction

A bank uses a model to flag payments it suspects are fraudulent. It clears the rest.

Let's see how well it works on 100 past payments. The bank knows which payments were genuine and which were frauds. It kept these payments out of the training data.

Watch the train ticket. The customer bought it with her own card. Where does the model send it?

\`\`\`learninglab
{"kind":"payment-scene"}
\`\`\`

The model flagged the train ticket. A genuine customer had to wait while the bank checked her payment.

The gift card went through. Someone bought it with a stolen card.

### Predictions and actual outcomes

The bank's records show **50 frauds and 50 genuine payments**. We chose equal groups for this example.

The model flagged 47 payments. Were all 47 frauds? Look at the first four payments again.

| Payment | What actually happened | Model's decision |
| --- | --- | --- |
| Train ticket | Genuine | Flagged |
| Phone | Fraud | Flagged |
| Groceries | Genuine | Cleared |
| Gift card | Fraud | Cleared |

The model flagged 2 genuine payments, including the train ticket. It also cleared 5 frauds, including the gift card.

### Confusion matrix

The bank wants to find fraud. We call fraud the **positive** class and genuine payments the **negative** class.

The **confusion matrix** groups the payments by what happened and what the model decided. Read across a row to follow one type of payment. Read down a column to check one decision.

\`\`\`learninglab
{"kind":"payment-matrix"}
\`\`\`

Start with the train ticket. It was genuine, so find the genuine row. The model flagged it, so look in the flagged column. The ticket is one of the two **false positives (FP)**.

The word **false** tells us the model was wrong. The word **positive** tells us it predicted fraud.

Now find the gift card. It was a fraud, but the model cleared it. That puts it in the fraud row and the cleared column. It was a **false negative (FN)**.

### Accuracy

How often was the model right?

Read the diagonal of the matrix. The model caught 45 frauds. These are the **true positives (TP)**. It cleared 48 genuine payments. These are the **true negatives (TN)**.

**Accuracy** is the share of all payments the model classified correctly. Add TP and TN to count the correct decisions. Add all four cells to count every payment.

$$\\text{Accuracy}=\\frac{\\mathrm{TP}+\\mathrm{TN}}{\\mathrm{TP}+\\mathrm{TN}+\\mathrm{FP}+\\mathrm{FN}}$$

$$\\text{Accuracy}=\\frac{45+48}{100}=93\\%$$

That leaves seven mistakes. How many of them sent a genuine payment to the review desk?

### Precision

Imagine you work at the bank's review desk. You have 47 alerts to check. **How many of those alerts are actually frauds?**

Read down the **Flagged** column. The model caught 45 frauds (TP). The other 2 alerts were false alarms (FP), including the train ticket.

**Precision** is the share of flagged payments that were fraudulent. We divide by TP + FP because both kinds of alerts reach the review desk.

$$\\text{Precision}=\\frac{\\mathrm{TP}}{\\mathrm{TP}+\\mathrm{FP}}$$

$$\\text{Precision}=\\frac{45}{45+2}=\\frac{45}{47}\\approx95.74\\%$$

If the model had cleared the train ticket, you would have had one fewer false alarm. The same 45 frauds would now be among 46 alerts. Precision would rise to 97.83%.

### Recall

Now imagine you are investigating the stolen card. The gift card purchase never reached the review desk. **How many of the actual frauds did the model catch?**

Read across the **Fraud** row. The bank confirmed 50 frauds. The model caught 45 (TP) and missed 5 (FN), including the gift card.

**Recall** is the share of actual frauds the model caught. We divide by TP + FN because the bank counts every fraud, including the ones the model missed.

$$\\text{Recall}=\\frac{\\mathrm{TP}}{\\mathrm{TP}+\\mathrm{FN}}$$

$$\\text{Recall}=\\frac{45}{45+5}=\\frac{45}{50}=90\\%$$

If the model had flagged the gift card too, it would have caught 46 of the 50 frauds. Recall would have risen to 92%.

Both calculations start with the same 45 frauds. **Precision** compares them with all 47 alerts. **Recall** compares them with all 50 frauds.

### F1 score

Suppose the model flagged every payment. It would catch every fraud. Recall would be 100%, but only half the alerts would be right.

Now suppose it flagged only the phone purchase. The one alert would be right. Precision would be 100%, but the model would catch just 1 of the 50 frauds.

How can the bank compare models when it cares about both?

The **F1 score** combines precision and recall into one number. It gives them equal weight. A low value for either pulls the score down.

Go back to the original model. Imagine putting two lists side by side. The first contains the 47 alerts. The second contains the 50 confirmed frauds.

The model caught 45 frauds. They appear on both lists. Each one accounts for two entries. The train ticket appears only on the alert list. The gift card appears only on the fraud list.

F1 measures the share of all the entries that belong to payments on both lists. Each true positive appears twice. Each false positive and each false negative appears once.

$$F_1=\\frac{2\\,\\mathrm{TP}}{2\\,\\mathrm{TP}+\\mathrm{FP}+\\mathrm{FN}}$$

$$F_1=\\frac{2\\times45}{47+50}=\\frac{90}{97}\\approx92.78\\%$$

This is the **harmonic mean** of precision and recall. If we write precision as P and recall as R, the same calculation takes this form.

$$F_1=\\frac{2PR}{P+R}$$

F1 tells us how well the two lists agree. It cannot tell the bank whether delaying a train ticket costs more than missing a gift card fraud. That decision still belongs to the bank.

The bank missed five frauds. Could it catch more of them? What would happen to genuine customers if it tried?

## Mathematics

### How the model makes a decision

So far, we have seen the model flag some payments and clear others. How does it decide which payments to flag?

The model gives each payment a score from 0 to 100. A higher score means the model suspects fraud more strongly.

The bank flags any payment with a score of 50 or more. It clears the rest. Let's revisit the first four payments.

| Payment | Score | Decision | Actual |
| --- | ---: | --- | --- |
| Train ticket | 55 | Flagged | Genuine |
| Phone | 85 | Flagged | Fraud |
| Groceries | 15 | Cleared | Genuine |
| Gift card | 45 | Cleared | Fraud |

The bank chose 50 as its cutoff. We call this the **decision threshold**.

Could the bank have caught the gift card fraud by choosing a different threshold? Lower the threshold until the gift card moves to **Flagged**.

\`\`\`learninglab
{"kind":"payment-scene","showScores":true}
\`\`\`

The gift card moves at 45. Its score stays the same. The bank changed the rule.

Can you catch the gift card fraud and clear the train ticket at the same time? The train ticket scored 55. Any threshold low enough to flag the gift card will also flag the ticket.

### A change in the confusion matrix

Now apply the rule to all 100 payments. Start at 50. Each filled circle represents a flagged payment. Each outline represents a payment the bank cleared.

\`\`\`learninglab
{"kind":"experiment","control":"Minimum score to flag","calculation":"The bank flags payments with a score of {x} or higher. F1 is {y}%.","output":"F1 (%)","scene":"classification-metrics","labels":["Accuracy","Precision*","Recall","F1"],"rows":[[0,50.0,50.0,100.0,66.666666667,66.666666667],[10,72.0,64.473684211,98.0,77.777777778,77.777777778],[20,88.0,82.75862069,96.0,88.888888889,88.888888889],[30,92.0,90.384615385,94.0,92.156862745,92.156862745],[40,93.0,93.87755102,92.0,92.929292929,92.929292929],[50,93.0,95.744680851,90.0,92.783505155,92.783505155],[60,91.0,97.674418605,84.0,90.322580645,90.322580645],[70,86.0,97.368421053,74.0,84.090909091,84.090909091],[80,79.0,96.774193548,60.0,74.074074074,74.074074074],[90,68.0,100.0,36.0,52.941176471,52.941176471],[100,50.0,0,0.0,0.0,0.0]]}
\`\`\`

Select **Pin to compare** at 50. Move the slider one step left to 40. Only two payments change columns. Both scored 45.

- The gift card moves from **FN to TP**. The bank catches a fraud it missed.
- A genuine payment moves from **TN to FP**. Another customer has to wait.

| Result | Cutoff 50 | Cutoff 40 |
| --- | ---: | ---: |
| Frauds caught (TP) | 45 | 46 |
| False alarms (FP) | 2 | 3 |
| Frauds missed (FN) | 5 | 4 |
| Genuine payments cleared (TN) | 48 | 47 |

The bank corrects one mistake and makes another. It still gets 93 decisions right.

The review desk now sees 49 alerts. Of those, 46 are frauds. **Precision falls** because the new pair of alerts is only half right. **Recall rises** because the bank catches one more of the same 50 frauds.

| Metric | Cutoff 50 | Cutoff 40 |
| --- | ---: | ---: |
| Accuracy | 93% | 93% |
| Precision | 95.74% | 93.88% |
| Recall | 90% | 92% |
| F1 | 92.78% | 92.93% |

### F1 and the two lists

The list of confirmed frauds still has 50 entries. The alert list grows from 47 to 49. The gift card now appears on both lists. The new false alarm appears only on the alert list.

At 50, the lists shared 45 payments. At 40, they share 46.

$$F_1(50)=\\frac{2\\times45}{47+50}=\\frac{90}{97}$$

$$F_1(40)=\\frac{2\\times46}{49+50}=\\frac{92}{99}$$

F1 rises slightly even though accuracy stays the same. The bank has to check two extra payments to catch one more fraud.

\`\`\`learninglab
{"kind":"experiment","control":"Threshold","output":"F1 (%)","calculation":"At a threshold of {x}, F1 is {y}%. Pin 50 and compare it with 40.","rows":[[0,66.666666667],[10,77.777777778],[20,88.888888889],[30,92.156862745],[40,92.929292929],[50,92.783505155],[60,90.322580645],[70,84.090909091],[80,74.074074074],[90,52.941176471],[100,0.0]]}
\`\`\`

### Precision and recall at the extremes

Try to catch every fraud in the panel with all 100 payments. Then try to make every alert correct.

- At 0, the model flags all 100 payments. Recall reaches 100%, but precision is only 50%.
- At 90, all 18 alerts are correct. Precision reaches 100%, but the bank misses 32 frauds. Recall falls to 36%.
- At 100, the bank gets no alerts. **Precision is undefined** because its denominator is zero. The panel marks precision with an asterisk and displays zero in this case.

### The harmonic mean

Think back to the model that flagged only the phone. Its precision was 100% and its recall was 2%. Their ordinary average is 51%. Yet the model missed 49 of the 50 frauds.

The alert list has one entry. The fraud list has 50. Only the phone appears on both. Its two entries give an F1 score of just 2/51, or 3.92%.

Here is how the two lists lead to the harmonic mean. Let $A$ be the number of alerts and $B$ the number of actual frauds. Suppose the model caught at least one fraud.

Precision is $P=\\mathrm{TP}/A$. Recall is $R=\\mathrm{TP}/B$. Divide the top and bottom of the list formula by the number of true positives.

$$F_1=\\frac{2\\,\\mathrm{TP}}{A+B}=\\frac{2}{A/\\mathrm{TP}+B/\\mathrm{TP}}$$

The terms in the denominator are the reciprocals of precision and recall.

$$F_1=\\frac{2}{1/P+1/R}=\\frac{2PR}{P+R}$$

If the lists have no payments in common, use the count formula. F1 is zero if at least one list has entries. If both lists are empty, F1 is undefined.

## In Practice

### Class imbalance

Our first sample contained equal numbers of frauds and genuine payments. The review team found fraud in 45 of its 47 alerts. Would a day at the bank look like that?

Let's use a second dataset. The bank processed **10,000 payments**. Its records show **9,900 genuine payments and 100 frauds**. Only 1% of payments were fraudulent. We call this share the **prevalence** of fraud.

Suppose the bank clears every payment. How accurate would this simple rule be?

Start with **Clear all**. Follow the orange path from the 100 frauds. Find them in the confusion matrix. Then switch to **Bank model** and watch the four counts change before the metrics appear.

\`\`\`learninglab
{"kind":"payment-scene","study":"baseline"}
\`\`\`

The **Clear all** rule gets 9,900 decisions right. Its accuracy is **99%**, yet it misses every fraud. Recall and F1 are zero. Precision is undefined because there are no alerts.

The bank’s model catches 90 frauds. Its accuracy is lower, at **95.94%**. Why?

### Fraud prevalence and precision

For this example, we kept the same mix of scores within each group as in the first sample. The bank still flags scores of 50 or more. It catches 90% of frauds and flags 4% of genuine payments.

| Actual payment | Flagged | Cleared |
| --- | ---: | ---: |
| Fraud | 90 | 10 |
| Genuine | 396 | 9,504 |

The model catches 90 frauds that the simple rule missed. It also stops 396 genuine payments. Each false alarm counts as a mistake in accuracy, just like a missed fraud.

The review team now has 486 alerts. Only 90 are frauds.

$$\\text{Precision}=\\frac{90}{90+396}\\approx18.52\\%$$

Set the slider to 50% to recreate the original mix. Select **Pin to compare**. Move to 1%. The total stays at 10,000 payments. Watch what happens to the alert list.

\`\`\`learninglab
{"kind":"experiment","control":"Fraud prevalence (%)","output":"Precision (%)","scene":"fraud-prevalence","labels":["Accuracy","Precision","Recall","F1"],"rows":[[1,95.94,18.518518519,90,30.716723549,18.518518519],[2,95.88,31.468531469,90,46.632124352,31.468531469],[3,95.82,41.03343465,90,56.36743215,41.03343465],[4,95.76,48.387096774,90,62.937062937,48.387096774],[5,95.7,54.21686747,90,67.669172932,54.21686747],[10,95.4,71.428571429,90,79.646017699,71.428571429],[15,95.1,79.881656805,90,84.639498433,79.881656805],[20,94.8,84.905660377,90,87.378640777,84.905660377],[30,94.2,90.604026846,90,90.301003344,90.604026846],[40,93.6,93.75,90,91.836734694,93.75],[50,93.0,95.744680851,90,92.783505155,95.744680851]]}
\`\`\`

Precision falls from 95.74% to 18.52%. Recall stays at 90%. The model behaves the same way within each group. There are now many more genuine payments that can trigger false alarms.

### True positive rate and false positive rate

The bank wants fewer false alarms. If it raises the cutoff, how many frauds will it miss?

Read the **fraud row**. Of 100 frauds, the model caught 90. This is recall, also called the **true positive rate (TPR)**.

$$\\mathrm{TPR}=\\frac{\\mathrm{TP}}{\\mathrm{TP}+\\mathrm{FN}}=\\frac{90}{100}=90\\%$$

Read the **genuine row**. Of 9,900 genuine payments, the model flagged 396. This is the **false positive rate (FPR)**.

$$\\mathrm{FPR}=\\frac{\\mathrm{FP}}{\\mathrm{FP}+\\mathrm{TN}}=\\frac{396}{9900}=4\\%$$

The remaining 96% of genuine payments went through. That share is called **specificity**.

Notice the denominator. The review team sees 396 false alarms among 486 alerts. The false positive rate asks about those same 396 payments among **all 9,900 genuine payments**.

### ROC curve

Place the false positive rate on the horizontal axis and the true positive rate on the vertical axis. At a cutoff of 50, the point sits 4% across and 90% up.

Move the cutoff to 60. The bank flags 198 genuine payments and catches 84 frauds. The point moves left to 2% and down to 84%.

Select **Trace curve**. The cutoff starts at 100 and falls one step at a time. Watch the two rows of the matrix change as each point appears.

\`\`\`learninglab
{"kind":"payment-scene","study":"roc"}
\`\`\`

The line joining these points is the **receiver operating characteristic (ROC) curve**. At the bottom left the model flags nothing. At the top right it flags everything.

The bank would like to reach the top left. There it would catch every fraud without stopping a genuine payment. The dashed diagonal shows what we would expect from random ranking.

### Area under the ROC curve (AUC)

Go back to the gift card and the train ticket. The fraud scored 45. The genuine payment scored 55. The model put the genuine payment first.

Now compare the phone with the groceries. The fraud scored 85. The genuine payment scored 15. This time the fraud ranked higher.

Choose one fraud and one genuine payment. Give the model a point when the fraud scores higher, half a point for a tie and zero otherwise. Select **Next pair** to try all three cases.

\`\`\`learninglab
{"kind":"payment-scene","study":"auc"}
\`\`\`

Each of the 100 frauds can be paired with each of the 9,900 genuine payments. That gives us 990,000 pairs. The model wins 940,500 comparisons and ties 24,948.

$$\\mathrm{AUC}=\\frac{940500+24948/2}{990000}=0.9626$$

The average score across all pairs equals the shaded **area under the ROC curve (AUC)**. It measures how well the model ranks frauds above genuine payments.

Switch to **Clear all**. We give every payment the same score of zero. Every pair ties, so AUC is 0.5. This is the rule that achieved 99% accuracy.

Change the cutoff and you move along the ROC curve. The scores keep their order, so AUC stays the same.

Can AUC improve while accuracy stays the same? Consider just four payments. The frauds score 90 and 20. The genuine payments score 70 and 30. At a cutoff of 50, the bank flags the 90 and the 70. It gets two decisions right.

The fraud at 90 beats both genuine payments. The fraud at 20 beats neither. The model wins two of four pairs, so AUC is 0.50.

Now raise the second fraud’s score from 20 to 40. It moves ahead of the genuine payment at 30 but stays below the cutoff. The model wins three of four pairs. AUC rises to 0.75 while accuracy stays at 50%.

### Precision–recall curve

The bank has an AUC of 0.9626. The review team still finds fraud in only 18.52% of its alerts at a cutoff of 50. How can both be true?

AUC describes the order of the scores. The team cares about the mix of payments on its desk. To see that mix, plot **recall** across and **precision** up.

Select **Trace curve**. We begin at 90, the highest cutoff in our experiment that produces alerts. At 100 precision is undefined.

\`\`\`learninglab
{"kind":"payment-scene","study":"pr"}
\`\`\`

At 90 the model flags 36 payments. Every alert is right, but 64 frauds go through. At 50 it catches 90 frauds and sends 486 alerts. At zero it flags everything, so precision equals the fraud rate of 1%.

The dots show the choices available at the tested cutoffs. The lines help you follow the dots. Payments with the same score move together.

### Average precision

At a cutoff of 90, the bank finds 36 frauds in 36 alerts. Lower the cutoff to 80 and the bank finds 60 frauds in 258 alerts. How much credit should the model get for finding those extra 24 frauds?

Select **Build area**. Each time the bank catches more frauds, a rectangle appears. Its width is the gain in recall. Its height is the precision of the whole alert list at the new cutoff.

\`\`\`learninglab
{"kind":"payment-scene","study":"ap"}
\`\`\`

The first rectangle covers 36% of the frauds at 100% precision. It contributes $0.36 \\times 1 = 0.36$.

The next rectangle covers another 24% of the frauds. Precision has fallen to $60/258$, so this rectangle contributes only $0.24 \\times 60/258 \\approx 0.0558$. Together they contribute 0.4158.

Add the rectangles across all cutoffs to get **average precision (AP)**. If $R_k$ and $P_k$ are recall and precision after adding the next score group, start with $R_0=0$ and calculate

$$\\mathrm{AP}=\\sum_{k=1}^{n}(R_k-R_{k-1})P_k.$$

For the bank, AP is **0.5007**. A cutoff that adds no frauds adds no area, even if it changes precision.

Switch to **Trapezoids** and set the cutoff to 80. The sloping line joins 100% precision to 23.26%. Its average height is 61.63%. The area for this step is $0.24 \\times 0.6163 \\approx 0.1479$.

All the payments in that group have the same score. The bank cannot choose a cutoff halfway through them. The straight line estimates precision between the points. AP uses the precision after the whole group joins the list.

Across all groups, **trapezoidal PR-AUC** is **0.5939**. A falling line gives more area than the AP rectangle. A rising line gives less. When comparing models, check which calculation each report uses.

### Threshold selection and review costs

Suppose the team can check 300 alerts a day. Each review costs ₹20. Each missed fraud costs ₹5,000. Assume reviewers catch every fraud they see.

At 50 the team would need to check 486 alerts. At 60 it can handle all 282. It pays ₹5,640 for reviews and loses ₹80,000 on 16 missed frauds.

| Cutoff | Reviews | Missed frauds | Total cost |
| --- | ---: | ---: | ---: |
| 40 | 686 | 8 | ₹53,720 |
| 50 | 486 | 10 | ₹59,720 |
| 60 | 282 | 16 | ₹85,640 |
| 80 | 258 | 40 | ₹205,160 |
| Clear all | 0 | 100 | ₹500,000 |

The first two rows assume the bank could check every alert. Both exceed the limit. Among the choices that fit, the bank chooses **60**. Moving from 80 to 60 adds 24 reviews. All 24 catch frauds in this dataset.

These costs and the score distributions are illustrative. Before adopting a cutoff, check it on recent payments the bank has kept aside.

## Implementation

### The original payments

Can we reproduce the four cells from the animation? Start with the same 100 payments. Each row below groups payments with the same score.

The train ticket is the genuine payment at 55. The gift card is the fraud at 45. Look for the other payment at 45. It explains why lowering the cutoff creates a new false alarm.

| Score | Fraud | Genuine |
| ---: | ---: | ---: |
| 95 | 18 | 0 |
| 85 | 12 | 1 |
| 75 | 7 | 0 |
| 65 | 5 | 0 |
| 55 | 3 | 1 |
| 45 | 1 | 1 |
| 35 | 1 | 2 |
| 25 | 1 | 5 |
| 15 | 1 | 17 |
| 5 | 1 | 23 |

Run the blocks in order. The first two need only Python. Each payment has two labels. The first records what happened. The second records what the model predicted.

For the actual label, 1 means fraud and 0 means genuine. For the prediction, 1 means flagged and 0 means cleared. The train ticket gives the pair (0, 1). The gift card gives (1, 0).

\`\`\`python
# Each row gives the score, fraud count and genuine count.
groups = [
    (95, 18, 0), (85, 12, 1), (75, 7, 0), (65, 5, 0),
    (55, 3, 1), (45, 1, 1), (35, 1, 2), (25, 1, 5),
    (15, 1, 17), (5, 1, 23)
]
scores, truth = [], []
for score, fraud, genuine in groups:
    scores.extend([score] * (fraud + genuine))
    truth.extend([1] * fraud + [0] * genuine)

def decisions(cutoff):
    return [int(score >= cutoff) for score in scores]

def counts(cutoff):
    pairs = list(zip(truth, decisions(cutoff)))
    tp = pairs.count((1, 1))
    fp = pairs.count((0, 1))
    fn = pairs.count((1, 0))
    tn = pairs.count((0, 0))
    return tp, fp, fn, tn

# Report the counts in the order TP, FP, FN, TN.
print(counts(50))  # (45, 2, 5, 48)
print(counts(40))  # (46, 3, 4, 47)
\`\`\`

### Metrics from the four cells

The function returns TP, FP, FN and TN in that order. At 50 you should see (45, 2, 5, 48). At 40 you should see (46, 3, 4, 47).

The next block converts those counts into the four metrics. We display zero if a denominator is zero. This is a reporting choice. At 100, for example, precision is undefined because there are no alerts.

\`\`\`python
def ratio(a, b):
    return a / b if b else 0.0

def metrics(tp, fp, fn, tn):
    accuracy = ratio(tp + tn, tp + fp + fn + tn)
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    return accuracy, precision, recall, f1

for cutoff in range(0, 101, 10):
    values = metrics(*counts(cutoff))
    names = ("Accuracy", "Precision", "Recall", "F1")
    print(cutoff, {k: f"{v:.2%}" for k, v in zip(names, values)})
\`\`\`

Compare 50 with 40. Accuracy stays at 93%. Now compare 60 with 70. Raising the cutoff removes five frauds from the alert list. The same false alarm remains. Precision falls from 42/43 to 37/38.

### A check with scikit-learn

This block checks all four metrics at every cutoff. The library normally puts label 0 first. We ask for label 1 first so the top row shows frauds, just as it did in the animation.

\`\`\`python
from math import isclose
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score,
    recall_score, f1_score
)

for cutoff in range(0, 101, 10):
    predicted = decisions(cutoff)
    expected = (
        accuracy_score(truth, predicted),
        precision_score(truth, predicted, zero_division=0),
        recall_score(truth, predicted, zero_division=0),
        f1_score(truth, predicted, zero_division=0)
    )
    actual = metrics(*counts(cutoff))
    assert all(isclose(a, b) for a, b in zip(actual, expected))

print(confusion_matrix(truth, decisions(50), labels=[1, 0]))
\`\`\`

Read the printed matrix by row. The fraud row shows 45 caught and 5 missed. The genuine row shows 2 flagged and 48 cleared. The train ticket belongs in the bottom left cell.

### The second dataset

Keep each group’s score distribution fixed. Each fraud in the first sample contributes two payments to the second dataset. Each genuine payment contributes 198. This gives us 100 frauds and 9,900 genuine payments.

\`\`\`python
day_truth, day_scores = [], []
for score, fraud, genuine in groups:
    day_truth.extend([1] * (2 * fraud) + [0] * (198 * genuine))
    day_scores.extend([score] * (2 * fraud + 198 * genuine))

def full_day(cutoff):
    flags = [int(score >= cutoff) for score in day_scores]
    matrix = confusion_matrix(day_truth, flags, labels=[1, 0])
    (tp, fn), (fp, tn) = matrix
    return tp, fp, fn, tn

print(full_day(50))  # TP, FP, FN, TN
print(metrics(*full_day(50)))
\`\`\`

The four cells are 90, 396, 10 and 9,504 in that order. Precision is about 18.52%.

### ROC, AUC and precision–recall in Python

Give the functions the original scores so they can compare different cutoffs. Use a constant score for the rule that clears every payment.

\`\`\`python
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from sklearn.metrics import average_precision_score, auc

fpr, tpr, cutoffs = roc_curve(day_truth, day_scores, drop_intermediate=False)
precision, recall, limits = precision_recall_curve(day_truth, day_scores)
print("Average precision", round(average_precision_score(day_truth, day_scores), 4))
print("Trapezoidal PR-AUC", round(auc(recall, precision), 4))
print("Model AUC", roc_auc_score(day_truth, day_scores))
print("Constant AUC", roc_auc_score(day_truth, [0] * len(day_truth)))

for cutoff, x, y in zip(cutoffs, fpr, tpr):
    print(f"Score >= {cutoff:g}: FPR {x:.0%}, TPR {y:.0%}")
for cutoff, r, p in zip(limits, recall, precision):
    print(f"Score >= {cutoff}: recall {r:.0%}, precision {p:.2%}")
\`\`\`

The first two lines print 0.5007 and 0.5939. For the area calculation, keep the endpoint at zero recall and precision one. This plotting convention closes the curve. Precision is still undefined when there are no alerts.

The library uses the scores it finds in the data. It reports 55 where our slider uses 50. The two cutoffs flag the same payments because no payment scored between 50 and 54. The precision–recall loop prints only points with a score threshold.

### The review limit

The team can check 300 alerts. Keep the cutoffs that fit, then choose the least expensive one.

\`\`\`python
options = []
for cutoff in range(0, 101, 10):
    tp, fp, fn, tn = full_day(cutoff)
    reviews = tp + fp
    cost = 20 * reviews + 5000 * fn
    if reviews <= 300:
        options.append((cost, cutoff, reviews, fn))

cost, cutoff, reviews, missed = min(options)
print(f"Cutoff {cutoff}, {reviews:,} reviews, {missed} missed")
print(f"Total cost: ₹{cost:,}")
\`\`\`

The lowest feasible cost is ₹85,640 at a cutoff of 60. Try lowering the limit to 260. How many extra frauds does the bank miss?

## Test Yourself

\`\`\`quiz
{
  "id": "classification-metrics-quiz",
  "title": "A day at the bank",
  "passingScore": 80,
  "questions": [
    {
      "id": "bank-1",
      "type": "multiple-choice",
      "question": "The model flagged the genuine train ticket and cleared the fraudulent gift card. Which cells do they occupy, in that order?",
      "options": [
        "TP and TN",
        "FP and FN",
        "FN and FP"
      ],
      "correctAnswer": 1,
      "explanation": "The train ticket was a false alarm. The gift card was a missed fraud."
    },
    {
      "id": "bank-2",
      "type": "multiple-choice",
      "question": "The model caught 45 frauds. The review desk received 47 alerts. The bank confirmed 50 frauds. Which fractions give precision and recall?",
      "options": [
        "Precision 45/47, recall 45/50",
        "Precision 45/50, recall 45/47",
        "Precision 47/50, recall 45/47"
      ],
      "correctAnswer": 0,
      "explanation": "Read down the flagged column for precision. Read across the fraud row for recall."
    },
    {
      "id": "bank-3",
      "type": "multiple-choice",
      "question": "Suppose the model clears the train ticket. All other decisions stay the same. What changes?",
      "options": [
        "Recall rises and precision stays the same",
        "Both fall",
        "Precision rises and recall stays the same"
      ],
      "correctAnswer": 2,
      "explanation": "The review desk gets 46 alerts instead of 47. The model still catches 45 of 50 frauds."
    },
    {
      "id": "bank-4",
      "type": "multiple-choice",
      "question": "The gift card and a genuine payment both scored 45. What happens when the cutoff drops from 50 to 40?",
      "options": [
        "Accuracy and recall both rise",
        "Accuracy stays at 93% and recall rises",
        "Accuracy falls and recall stays the same"
      ],
      "correctAnswer": 1,
      "explanation": "The model corrects one mistake and makes another. It now catches 46 of the 50 frauds."
    },
    {
      "id": "bank-5",
      "type": "multiple-choice",
      "question": "The bank adds 100 genuine payments. The model clears all of them. What happens to accuracy and F1?",
      "options": [
        "Accuracy rises and F1 stays the same",
        "Both rise",
        "Accuracy stays the same and F1 rises"
      ],
      "correctAnswer": 0,
      "explanation": "The model now gets 193 of 200 decisions right. The extra true negatives appear on neither list used for F1."
    },
    {
      "id": "bank-6",
      "type": "multiple-choice",
      "question": "The bank clears every payment on a day with 100 frauds and 9,900 genuine payments. Which result is correct?",
      "options": [
        "Accuracy is 100%",
        "Recall is 99%",
        "Accuracy is 99% and recall is zero"
      ],
      "correctAnswer": 2,
      "explanation": "The bank clears all 9,900 genuine payments and misses every fraud. With no alerts, precision is undefined."
    },
    {
      "id": "bank-7",
      "type": "multiple-choice",
      "question": "The model still catches 90% of frauds and flags 4% of genuine payments. Why does precision fall when fraud becomes rare?",
      "options": [
        "The model catches a smaller share of frauds",
        "False alarms make up a larger share of alerts",
        "The bank raises the cutoff"
      ],
      "correctAnswer": 1,
      "explanation": "The same 4% applied to 9,900 genuine payments produces 396 false alarms. Only 90 of the 486 alerts are right."
    },
    {
      "id": "bank-9",
      "type": "multiple-choice",
      "question": "The bank flags 90 frauds and 396 genuine payments. Which point belongs on the ROC curve?",
      "options": [
        "4% across and 90% up",
        "90% across and 4% up",
        "18.52% across and 90% up"
      ],
      "correctAnswer": 0,
      "explanation": "The horizontal coordinate is 396/9,900. The vertical coordinate is 90/100."
    },
    {
      "id": "bank-10",
      "type": "multiple-choice",
      "question": "A rule gives every payment the same score. What is its ROC AUC?",
      "options": [
        "0.99",
        "0.5",
        "0"
      ],
      "correctAnswer": 1,
      "explanation": "All pairs tie. Each earns half a point."
    },
    {
      "id": "bank-11",
      "type": "multiple-choice",
      "question": "The bank changes only its cutoff. What stays the same?",
      "options": [
        "The number of alerts",
        "Precision",
        "ROC AUC"
      ],
      "correctAnswer": 2,
      "explanation": "AUC uses the ranking of all the scores. The bank has kept that ranking."
    },
    {
      "id": "bank-12",
      "type": "multiple-choice",
      "question": "The desk receives 486 alerts and 90 are frauds. The bank confirmed 100 frauds. Which point belongs on the precision–recall curve?",
      "options": [
        "Recall 90%, precision 18.52%",
        "Recall 4%, precision 90%",
        "Recall 90%, precision 4%"
      ],
      "correctAnswer": 0,
      "explanation": "Recall is 90/100. Precision is 90/486. The 4% figure is the false positive rate."
    },
    {
      "id": "bank-13",
      "type": "multiple-choice",
      "question": "Recall rises from 36% to 60%. Precision falls from 100% to 23.26%. How much does this step add to average precision?",
      "options": ["0.1479", "0.0558", "0.2326"],
      "correctAnswer": 1,
      "explanation": "Multiply the gain in recall, 0.24, by the new precision, 0.2326. The trapezoid uses the average of both heights and gives 0.1479."
    },
    {
      "id": "bank-8",
      "type": "multiple-choice",
      "question": "The team can check 300 alerts. Each review costs ₹20 and each missed fraud costs ₹5,000. Which option fits the limit at the lowest cost?",
      "options": [
        "Cutoff 50 with 486 alerts and 10 misses",
        "Cutoff 80 with 258 alerts and 40 misses",
        "Cutoff 60 with 282 alerts and 16 misses"
      ],
      "correctAnswer": 2,
      "explanation": "The cutoff of 50 produces too many alerts. At 60 the team checks 24 more payments than at 80 and catches 24 more frauds. It saves ₹119,520."
    }
  ]
}
\`\`\`

## Summary

The model flagged a genuine train ticket and cleared a fraudulent gift card. Both count as mistakes in **accuracy**. They affect the other metrics differently.

- **Precision** starts with the alerts. The train ticket is a false alarm.
- **Recall** starts with the frauds. The gift card is a missed fraud.
- **F1** compares the two lists. Both mistakes lower the score.

At the same cutoff, the model caught 90% of frauds in both datasets. When fraud fell to 1% of payments, precision fell from 95.74% to 18.52%.

The **ROC curve** shows how many genuine payments the bank flags as it catches more frauds. **AUC** measures ranking across all cutoffs. The **precision–recall curve** shows how many alerts are right at each level of recall. **Average precision** weights each precision by the gain in recall. The bank still needs its review limit and costs to choose a cutoff.

## Glossary

- **Positive class** means the event the model tries to find. Here it is fraud.
- **True positive (TP)** means a fraud the model flagged.
- **False positive (FP)** means a genuine payment the model flagged.
- **False negative (FN)** means a fraud the model cleared.
- **True negative (TN)** means a genuine payment the model cleared.
- **Accuracy** is the share of all decisions that were right.
- **Precision** is the share of alerts that were frauds.
- **Recall**, also called **sensitivity**, is the share of frauds the model caught.
- **F1** is the harmonic mean of precision and recall.
- **Threshold** is the lowest score that triggers an alert.
- **Prevalence** is the share of payments that are fraudulent.
- **Specificity** is the share of genuine payments the model cleared.
- **False positive rate** is the share of genuine payments the model flagged.
- **True positive rate (TPR)** is another name for recall.
- **ROC curve** plots the true positive rate against the false positive rate as the threshold changes.
- **ROC AUC** is the area under the ROC curve. It gives the share of fraud–genuine pairs ranked correctly, counting ties as half.
- **Precision–recall curve** plots precision against recall as the threshold changes.
- **Average precision (AP)** sums each gain in recall multiplied by precision at the new cutoff.

## References

- [Davis and Goadrich on ROC and precision–recall curves](https://pages.cs.wisc.edu/~shavlik/abstracts/davis.icml06.abstract.html)
- [Saito and Rehmsmeier on rare events](https://doi.org/10.1371/journal.pone.0118432)
- [Scikit-learn guide to classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)

## Related Concepts

Explore how [class imbalance](/topic/class-imbalance-article) affects training and why the test set should reflect the fraud rate the bank expects.
`;export{e as default};
