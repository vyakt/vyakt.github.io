const e=`---
id: adaboost-article
title: "AdaBoost"
description: "Why can a rule that makes more mistakes win the next round?"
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

### Introduction

An inspector checks a simulated batch of 20 parts. The factory has separate rules for width, weight and surface finish. Each rule predicts pass or fail. The inspector knows the correct result for every part.

| Rule | Measurement | Parts classified incorrectly |
| --- | --- | --- |
| A | Width | 1–4 |
| B | Weight | 5–10 |
| C | Finish | 11–17 |

Width makes the fewest mistakes. Running the same contest again would pick width every time. How can the next rule help with the four mistakes?

### Majority Vote

Consider part 5. The weight rule gets it wrong. The width and finish rules both get it right. The inspector can simply take the answer backed by two rules. Check the table for a part that would defeat that plan.

The error lists never overlap. A majority of all three rules already classifies the entire batch correctly. If those rules were known in advance and kept working on new batches, a majority would be enough.

Now suppose the inspector has to select rules one at a time from a large collection. Checking every possible combination would be expensive. The factory can instead keep a running account of which parts still give it trouble. The small table lets the inspector check each choice by hand.

### Sample Weights

Each part starts with 5% of the total weight. Orange circles mark the mistakes of the winning rule. **Apply update** shows how much influence each part gets in the next round.

\`\`\`learninglab
{"kind":"ensemble-ada"}
\`\`\`

After round 1, the four missed parts carry half the weight. Rule A still misses just four parts, but its weighted error has risen to 50%. Rule B misses six parts that now carry only 18.75% together. It wins round 2.

This is **AdaBoost**. Each round changes the weights of the training examples. The final prediction combines the rules, giving a stronger vote to a rule with a lower weighted error.

### Error Count

The figure varies the number of mistakes in the first round. With four mistakes each missed part gets 12.5%. With just one, it gets half of all the weight.

\`\`\`learninglab
{"kind":"adarow"}
\`\`\`

### Combining Rules

A rule gets a vote when it joins the team. On part 5, A votes correctly and B votes incorrectly. B has the stronger vote because its mistakes mattered less at the time it was selected. Which decision survives?

\`\`\`learninglab
{"kind":"trial-vote"}
\`\`\`

With A alone, the batch has four mistakes. With A and B, it has six. The second vote repairs parts 1 through 4, then overturns the correct decisions on parts 5 through 10. Include C. Its vote tips those six decisions back, and the first two votes together protect the parts that C misses.

The tally shows how far the correct answer is ahead. This **margin** distinguishes a narrow win from a comfortable one. The training procedure cares about the size of that lead.

## Mathematics

### Weighted Error

The inspector starts with 20 equally weighted parts. Rule A misses parts 1 through 4. Its weighted error is the sum of their weights, or 4 × 0.05 = 0.20. The curve gives the vote earned at each error rate.

\`\`\`learninglab
{"kind":"adavote"}
\`\`\`

Encode both answers as $-1$ and $+1$. Let $\\epsilon$ be the total normalized weight of the errors. For $0<\\epsilon<0.5$ the signed binary vote weight is

$$a=\\tfrac12\\log((1-\\epsilon)/\\epsilon).$$

At $\\epsilon=0.2$ the weight is about 0.693. A correct row gets multiplied by $e^{-a}=0.5$. A wrong row gets multiplied by $e^a=2$.

The two totals are now $0.8(0.5)=0.4$ and $0.2(2)=0.4$. Dividing both by 0.8 gives each group half of the new weight.

Each missed part now carries 0.10/0.80 = 0.125. Each correct part carries 0.025/0.80 = 0.03125. The final classifier adds the signed votes and takes the sign. A perfect learner can stop training. A chance-level binary learner gets zero weight.

### From Rows to Rules

Rule B misses parts 5 through 10. Each now has weight 1/32. Its weighted error is 6/32, so its vote is half the natural log of 26/6, about 0.733. Rule C misses parts 11 through 17. Before round two each also has weight 1/32.

After the second update, the parts B gets right share half the weight in proportion to their previous weights. The previous total for that group was 26/32. Each of C’s seven mistakes now carries $(1/32)\\times(1/2)/(26/32)=1/52$. This gives C an error of 7/52 and a vote of about 0.930.

| Part | A | B | C | Final margin |
| --- | --- | --- | --- | --- |
| Part 1 | −0.693 | +0.733 | +0.930 | +0.970 |
| Part 5 | +0.693 | −0.733 | +0.930 | +0.890 |
| Part 11 | +0.693 | +0.733 | −0.930 | +0.496 |

For a new part, each rule supplies its predicted sign $h_t(x)$. Add the votes to get $F(x)=\\sum_t a_t h_t(x)$. Positive scores predict the positive class. The factory can send exact ties for inspection. A known label $y$ lets the inspector calculate the margin $m=yF(x)$. Multiplying by the true sign makes a correct vote positive for either class.

### Training Weights

Starting from equal weights, every correct vote multiplies a part’s weight by $e^{-a_t}$ and every wrong vote multiplies it by $e^{a_t}$. Multiplying those factors adds their exponents. Normalising across the batch gives

$$D_{t+1}(i)=\\frac{\\exp(-m_i)}{\\sum_j\\exp(-m_j)}.$$

A part that is barely correct still carries more weight than an easy one. A part with a large negative margin can dominate the next round.

### Exponential Loss

For a proposed vote of size a, the correctly classified weight is 1−ε and the incorrect weight is ε. The factor multiplying total exponential loss is (1−ε) exp(−a) + ε exp(a).

At the minimum the downward slope of the first term balances the upward slope of the second. Rearranging gives exp(2a) = (1−ε)/ε. Taking the logarithm and halving recovers the plotted vote.

At ε = 0.2 the minimized loss factor is 0.8. A learner that misses half the current weight cannot reduce this loss at all. A later weak learner faces a different distribution even though the rows stay the same.

For B the factor is $2\\sqrt{(6/32)(26/32)}\\approx0.781$. Total loss falls even as the count of mistakes rises. The six new mistakes each have a margin near −0.040. The four old mistakes had margins near −0.693. Counting mistakes alone hides the difference.

## In Practice

### Label Errors

In a batch of 20 parts, the width rule A misses parts 1–4, the weight rule B misses 5–10 and the finish rule C misses 11–17. The inspector checks part 20. All three rules agree with its original label. Imagine someone reverses that label in the inspection log. Every rule now misses the same part. Compare two runs that differ only in this one entry.

\`\`\`learninglab
{"kind":"ensemble-inspection"}
\`\`\`

By round three, part 20 carries 25% of the weight in the altered log, compared with 1.11% in the original. No combination of these rules can recover the altered label. The inspector should check the part against its inspection record before changing the model.

### Vote Margin

The recording error even changes the decision on part 1. A correct vote adds its weight to the **margin** and a wrong vote subtracts it. With the original labels, A gets part 1 wrong and B gets it right. After two rounds the margin is −0.693 + 0.733 = +0.040. The combined vote just gets it right.

Switch to round two. With the altered label, the margin is −0.549 + 0.424 ≈ −0.126. Part 1 now loses the vote even though its own label never changed. Move to round three to see whether C repairs that mistake.

### Validation

The three rules originally miss disjoint sets of parts. Real rules can all miss the same damaged part. A separate inspection batch reveals whether extra rounds help. A smaller learning rate reduces each update and usually requires more rounds. The equal halves above assume a full binary update.

### Inspection Policy

Keep the original batch together if its parts came from the same production run. Evaluate on later runs and compare width alone, an equal vote and the learned vote. Record how many defective parts passed and how many sound parts were rejected. A lower total error might still let more defects through.

If all rules miss part 20 because the photograph hides a crack, the recorded failure could be correct. Repeating the same measurements offers no way to separate it. The factory could add a different camera angle. Automatically discarding difficult cases would remove exactly the defects the inspector needs to find.

## Implementation

### Weight Updates

The sets list the errors of three fixed inspection rules. Each round chooses the rule with the smallest weighted error.

\`\`\`python
from math import exp, log
flip = False  # Run again with True
margin = 0
errors = [set(range(1,5)), set(range(5,11)), set(range(11,18))]
if flip:
    for ids in errors:
        ids.add(20)
weights = [1/20]*20
for step in range(4):
    scores = [sum(weights[i-1] for i in ids) for ids in errors]
    k = scores.index(min(scores))
    e = scores[k]
    alpha = log((1-e)/e)/2
    raw = [w*exp(alpha if i in errors[k] else -alpha)
           for i,w in enumerate(weights,1)]
    weights = [w/sum(raw) for w in raw]
    margin += -alpha if 1 in errors[k] else alpha
    print("ABC"[k], "part 20", round(weights[19], 5),
          "part 1 margin", round(margin, 5))
\`\`\`

### Margin Audit

This independent check compares the signed vote with equal voting. A value of +1 means agreement with the inspection. The supplied rule errors make it possible to check margins without inventing pass and fail labels.

\`\`\`python
from math import log, exp
miss = [range(1,5), range(5,11), range(11,18)]
parts = range(1,21)
signs = [[-1 if i in ids else 1 for i in parts] for ids in miss]
margin = [0.0]*20
for votes, error in zip(signs, [4/20, 6/32, 7/52]):
    a = log((1-error)/error)/2
    margin = [m+a*v for m,v in zip(margin,votes)]
    print("Mistakes", sum(m < 0 for m in margin),
          "mean loss", round(sum(exp(-m) for m in margin)/20, 4))
    print("Part 5", round(margin[4], 3))
print("Majority mistakes", sum(sum(v) < 0 for v in zip(*signs)))
\`\`\`

The mistake counts are 4, 6 and 0. The mean exponential loss falls each time. Both final votes make zero mistakes on this particular training batch.

### Validation Accuracy

The factory table records only mistakes. Fitting a new split needs the underlying measurements. The next exercise uses simulated points with two coordinates so the learner can fit a fresh stump in each round. The learning rate here is 0.5.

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
  "title": "Quiz",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "adaboost-0",
      "type": "multiple-choice",
      "question": "Rule A misses four of 20 equally weighted parts. What is its weighted error?",
      "options": [
        "0.20",
        "0.50",
        "0.80"
      ],
      "correctAnswer": 0,
      "explanation": "Each part starts at 1/20. Four mistakes carry 4/20 of the weight."
    },
    {
      "id": "adaboost-1",
      "type": "multiple-choice",
      "question": "After the full first update, the 16 correct parts share half the weight. Rule B misses six of these and no others. What is its weighted error?",
      "options": [
        "30%",
        "18.75%",
        "50%"
      ],
      "correctAnswer": 1,
      "explanation": "Each of those parts carries 0.5/16. The six weights sum to 0.1875."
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
    },
    {
      "id": "adaboost-review-trial",
      "type": "multiple-choice",
      "question": "Why can flipping part 20 change the vote for part 1?",
      "options": [
        "Part 1 inherits the new label",
        "Weighted errors change the strength of each rule",
        "All three rules change their predictions"
      ],
      "correctAnswer": 1,
      "explanation": "The rules stay fixed. Their vote weights change when the training errors change."
    },
    {
      "id": "adaboost-review-worked-0",
      "type": "multiple-choice",
      "question": "B misses six parts of weight 1/32 each. A misses four of weight 1/8 each. Which rule wins?",
      "options": [
        "A",
        "B",
        "They tie"
      ],
      "correctAnswer": 1,
      "explanation": "B has weighted error 6/32. A has error 4/8 despite making fewer mistakes."
    },
    {
      "id": "adaboost-review-worked-1",
      "type": "multiple-choice",
      "question": "Part 5 gets a correct vote of 0.693 and a wrong vote of 0.733. What is its margin?",
      "options": [
        "−0.040",
        "+0.040",
        "+1.426"
      ],
      "correctAnswer": 0,
      "explanation": "The wrong vote subtracts from the correct vote. The resulting decision is wrong by a small amount."
    },
    {
      "id": "adaboost-review-worked-2",
      "type": "multiple-choice",
      "question": "C disagrees with the inspector and has vote 0.930. A and B agree with the inspector and have votes 0.693 and 0.733. Who wins?",
      "options": [
        "C because it has the largest single vote",
        "A and B together",
        "The result is a tie"
      ],
      "correctAnswer": 1,
      "explanation": "The two correct votes add to 1.426, leaving a positive margin of 0.496."
    },
    {
      "id": "adaboost-review-worked-3",
      "type": "multiple-choice",
      "question": "Why can exponential loss fall as the count of mistakes rises?",
      "options": [
        "All mistakes have the same cost",
        "The labels are reassigned",
        "The loss also measures the margin"
      ],
      "correctAnswer": 2,
      "explanation": "Repairing large negative margins can outweigh a few more narrow losses."
    },
    {
      "id": "adaboost-review-worked-4",
      "type": "multiple-choice",
      "question": "All rules miss a verified crack hidden by the camera angle. What could help?",
      "options": [
        "Another view of the part",
        "Deleting the example",
        "Repeating the same vote"
      ],
      "correctAnswer": 0,
      "explanation": "A different view adds evidence that the existing measurements lack."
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

- **Margin**. The signed lead of the correct class over the decision boundary.
- **Exponential loss**. A cost that grows rapidly as the correct class falls further behind.

## References

[Scikit-learn guide to AdaBoost](https://scikit-learn.org/stable/modules/ensemble.html)

## Related Concepts

In [gradient boosting](/topic/gradient-boosting-article), the next tree learns a correction. In a [random forest](/topic/random-forests-article), trees train independently. Which approach would keep revisiting a mislabeled row?
`;export{e as default};
