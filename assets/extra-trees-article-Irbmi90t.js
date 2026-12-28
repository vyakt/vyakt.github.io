const e=`---
id: extra-trees-article
title: "Extremely Randomized Trees (Extra Trees)"
description: "Why can a forest make fewer mistakes when its individual trees make more? Compare three models on the same factory inspection."
searchDescription: "Test random split thresholds in Extra Trees. Count the rows on each side, calculate the drop in Gini impurity and compare how trees choose a split."
heroImage: /images/lessons/extra-trees.svg
duration: 35
difficulty: intermediate
tags:
  - machine-learning
  - ensembles
timeline:
  - year: 2001
    title: Random forests
    description: Leo Breiman
  - year: 2006
    title: Extremely randomized trees
    description: Geurts, Ernst and Wehenkel
---

# Extremely Randomized Trees (Extra Trees)

## Prerequisites

[Random Forests](/topic/random-forests-article)

## Evolution

### 2001: Random forests

Randomly limiting the features available at a split helps trees make different errors. Breiman also examined how prediction quality changed when a variable was scrambled.

### 2006: Extremely randomized trees

The authors studied randomizing the thresholds themselves. A node scores proposed cuts, which can give trees different structures even when trained on the same rows.

## Intuition

### Introduction

A factory bends metal strips into U-shaped clips. Each clip has two arms of equal width and a back that runs along its length. A gauge checks whether the clip fits. The inspector wants to predict the result from the two measurements.

Start with six clips. The narrowest three pass and the widest three fail. A [decision tree](/topic/tree-based-methods-article) can separate them perfectly with one question. Is the width at most 12.5 mm?

Now a clip arrives that is 12.55 mm wide and 22.75 mm long. The tree rejects it. The gauge passes it. If every tree learns the same rule, will adding more trees help?

### Random Thresholds

The inspector lays out the same six clips twice, once in order of width and once in order of length. Move **Parts left of width cut** to 3. Look for a mix of passes and failures on either side of the dashed line.

\`\`\`learninglab
{"kind":"ensemble-cuts"}
\`\`\`

At 12.5 mm, width separates the groups perfectly. The tree has no reason to ask about length.

Move the slider back to 2. Suppose the only proposals are width at 11.5 mm and length at 22.5 mm. Width still wins. But one passing clip now sits among three failures. The tree has a reason to ask another question. It could use length.

This is the idea behind **Extremely Randomized Trees**, usually called **Extra Trees**. At each split, the tree draws a threshold for each candidate measurement. It scores the proposed cuts and keeps the best valid one. The proposals are random. The inspection results determine their scores.

### Impurity

A group containing only passes or only failures is **pure**. A mixed group has higher **impurity**. A useful cut reduces mixing. The larger child carries more weight.

\`\`\`learninglab
{"kind":"experiment","scene":"extra-trees","control":"Rows on left","output":"Gini decrease","labels":["Left cost","Right cost"],"rows":[[1,0,0.4,0.1],[2,0,0.25,0.25],[3,0,0,0.5],[4,0.25,0,0.25],[5,0.4,0,0.1]]}
\`\`\`

Move from two rows to three. The right child’s cost falls from 0.25 to zero. A tree searching every gap would choose 12.5 mm. Could a forest do better on new clips even if some of its trees miss that cut?

### Forest Comparison

The factory now has 36 labelled clips. Width runs from 10 to 15 mm and length from 20 to 25 mm, both in steps of 1 mm. Every combination appears once. The six clips you just saw come from this batch.

The inspector sets aside another 100 clips with measurements between the training values. The models never see their gauge results during training. Each tree can ask up to four questions along a path.

| Model | Training rows | Cuts at each split |
| --- | --- | --- |
| Decision tree | All 36 | Every gap in both measurements |
| Random Forest | A fresh sample of 36 per tree, with repeats | Every gap in both measurements |
| Extra Trees | The same sample as its matching forest tree | A random cut per varying measurement |

A [random forest](/topic/random-forests-article) can also choose a subset of features at each split. Here both forests see both measurements. We want to isolate the effect of changing the threshold search.

Select **Decision tree**. The ring marks the clip that fooled the first rule. Crosses show mistakes on new clips. Switch to **Random Forest**, then **Extra Trees**. Watch the ring and the edges of the coloured regions.

\`\`\`learninglab
{"kind":"factory-forest"}
\`\`\`

### Shared Errors

Keep **Both dimensions**, seed 1 and 31 trees. In the Random Forest, a tree makes about 11 errors out of 100 on average. In Extra Trees, a tree makes about 14. Yet the Random Forest makes eight errors and Extra Trees makes four.

Follow **part 56**, the 12.55 mm clip. In the Random Forest, 24 of 31 trees reject it. In Extra Trees, only 14 reject it.

Each tree reports the fraction of training clips that failed in the leaf where part 56 landed. The forest averages these failure scores. The Random Forest gives 76.3%. Extra Trees gives 36.7%. The decision changes because the score crosses the 50% cutoff.

Select **One tree** and move **Inspect tree**. Watch where each tree puts its first cut and which mistakes move with it. Switch back to **Forest**. A mistake that moves around can disappear when the scores are averaged. A mistake that keeps recurring on the same clip is harder to remove.

### Decision Boundaries

Here is what the simulated gauge checks. It adds twice the width to the length. A clip fails if the total exceeds 48.5 mm. For part 56 the total is 25.10 + 22.75 = 47.85 mm. Its shorter back makes up for its width.

A wider clip needs a shorter back to pass. The true boundary slopes down. Each tree can cut only across or down, so it builds a staircase. Searching the same gaps often puts the steps in the same places. Random thresholds move the steps around.

Switch to **Width only**. This gauge rejects everything wider than 12.5 mm. The best cut follows the true boundary exactly. Randomising it can spoil a good answer. On this run Extra Trees misses ten clips and the Random Forest misses none.

## Mathematics

### Gini Decrease

The simulated gauge rejects a clip when twice its width plus its length exceeds 48.5 mm. Here are six of the 36 training records.

| Clip | Width in mm | Length in mm | Gauge |
| --- | --- | --- | --- |
| A | 10 | 20 | Pass |
| B | 11 | 21 | Pass |
| C | 12 | 23 | Pass |
| D | 13 | 24 | Fail |
| E | 14 | 22 | Fail |
| F | 15 | 25 | Fail |

In width order the outcomes are P, P, P, F, F, F. Move the cut after the second row. The left group is pure. The right group contains one pass and three failures.

\`\`\`learninglab
{"kind":"experiment","control":"Rows on left","output":"Gini decrease","rows":[[1,0.1],[2,0.25],[3,0.5],[4,0.25],[5,0.1]],"calculation":"After row {x}, subtract both weighted child costs from 0.5. Gain = {y}."}
\`\`\`

Imagine drawing a label twice from a group, replacing it each time. If the fraction of failures is $p$, the chance of drawing two different labels is the **Gini impurity**.

$$G=1-p^2-(1-p)^2=2p(1-p)$$

The parent has three failures among six rows, so its impurity is 0.5. At 11.5 mm the right child has impurity $2(3/4)(1/4)=0.375$. It holds four of the six rows. The left child contributes zero.

$$\\Delta G_{\\text{width}}=0.5-\\frac{2}{6}(0)-\\frac{4}{6}(0.375)=0.25$$

Sort by length instead. The first three clips are A, B and E. The last three are C, D and F. At 22.5 mm the failure fractions are one third and two thirds. Both children have impurity $4/9$.

$$\\Delta G_{\\text{length}}=0.5-\\frac{3}{6}\\frac{4}{9}-\\frac{3}{6}\\frac{4}{9}=\\frac{1}{18}\\approx0.056$$

Width wins among these proposals. A search over all gaps would find 12.5 mm and a gain of 0.5.

### Threshold Probability

Draw a width threshold uniformly between 10 and 15 mm. Every cut between 12 and 13 mm separates the six records perfectly. That interval occupies one fifth of the available range.

$$P(\\text{perfect width proposal})=\\frac{13-12}{15-10}=0.2$$

With five independent draws from this same range, the chance of seeing at least one perfect proposal is $1-0.8^5\\approx0.672$. This calculation holds the node and its candidate features fixed. Resampling and earlier splits can change both the range and the rows at a node.

### Failure Scores

A leaf containing one failure among four clips gives a failure score of 0.25. Suppose a new clip reaches leaves with scores 0.25, 0.60 and 0.60. The average is $1.45/3\\approx0.483$. At a threshold of 0.5 the forest passes it, even though two trees separately predict failure.

### Error Overlap

The factory tests 100 fresh clips. A forest of 31 trees has $31\\times30/2=465$ distinct pairs. If both trees in a pair misclassify a clip, we count one shared error for that pair.

\`\`\`learninglab
{"kind":"factory-forest"}
\`\`\`

At seed 1 under **Both dimensions**, 24 Random Forest trees miss part 56. This clip alone contributes $24\\times23/2=276$ pairs. In Extra Trees, only 14 miss it, contributing $14\\times13/2=91$. Add these counts across all clips and divide by 465 to get the average number of shared errors per pair.

### Correlation

Now hold one clip fixed and imagine retraining the forest on fresh batches. How much will its average score move?

Let each tree score have variance $\\sigma^2$ and each pair have correlation $\\rho$ across repeated fits. When we expand the variance of the sum of $T$ scores, we get $T$ variance terms and $T(T-1)$ ordered covariance terms. Dividing the sum by $T$ divides its variance by $T^2$.

$$\\operatorname{Var}(\\bar S)=\\frac{T\\sigma^2+T(T-1)\\rho\\sigma^2}{T^2}$$

$$=\\sigma^2\\left(\\rho+\\frac{1-\\rho}{T}\\right)$$

If all scores move together, $\\rho=1$ and averaging removes no variation. If $\\rho=0$, averaging divides the variance by $T$. The shared error count describes mistakes on one batch. It does not estimate this correlation.

### Bias and Variance

**Bias** is the difference between the expected score over repeated fits and the true failure probability for a given clip. **Variance** measures how much the scores move around that average.

Random cuts can increase bias near a sharp width limit. They can also reduce how closely the trees move together. The variance formula explains one possible benefit of averaging. It cannot guarantee fewer classification errors because the final decision also depends on which side of 0.5 the average lands.

## In Practice

### Minimum Leaf Size

An inspector compares two proposals on six clips. The width cut is at 11.5 mm. The length cut is at 22.5 mm. Keep two clips to the left of the width cut and raise **Minimum per leaf** from 1 to 3.

\`\`\`learninglab
{"kind":"ensemble-cuts"}
\`\`\`

Width gives the larger impurity decrease, 0.250 against 0.056. It leaves only two clips on the left, so it becomes ineligible. Length leaves three on each side. Move the width cut to 12.5 mm to make it eligible again.

### Search Cost

With six distinct measurements there are five gaps per feature. Searching width and length scores ten partitions. Proposing one cut per feature scores two. Each proposal still requires counting the labels on both sides. Training time also depends on how deep the trees grow, how many trees you need and how the software evaluates the cuts.

### Controlled Comparison

Train on 36 clips and check the same 100 unseen clips. Each tree can ask at most four questions along a path. Both forests use matching bootstrap samples and both features. Only the threshold search changes. An orange region predicts failure. A cross marks a wrong decision.

**Both dimensions** rejects clips when twice the width plus the length exceeds 48.5 mm. **Width only** rejects clips wider than 12.5 mm. Change the rule, then compare seeds 1 and 4.

\`\`\`learninglab
{"kind":"factory-forest"}
\`\`\`

At seed 1 under **Both dimensions**, each pair of Random Forest trees misses 5.71 of the same parts on average. For Extra Trees this drops to 5.10 even though its individual trees make more mistakes. Try reducing the number of trees. Does the same forest always win?

### Repeated Fits

The table averages final error counts over seeds 1 through 10. Each fit uses 31 trees per forest. We deliberately include clips at widths 12.45 and 12.55 mm to test the boundary closely.

| Gauge | Decision tree | Random Forest | Extra Trees |
| --- | --- | --- | --- |
| Both dimensions | 8 | 8 | 3.5 |
| Width only | 0 | 0 | 7.8 |

The second rule exposes a weakness. All ten clips at 12.55 mm should fail. At seed 1 Extra Trees passes them all. At seed 4 it gets them all right. The model has no training widths between 12 and 13 mm to tell it exactly where the limit lies.

### Model Selection

These are constructed examples. Changing the seed repeats the sampling on the same records. It tells us little about what happens when a different machine starts making clips.

For a real comparison, set aside later production batches. Give each method the same tuning budget. Record missed defects, rejected good parts and training time separately. Compare the cost of shipping a defective clip with the cost of sending a good one for another inspection.

If the factory already knows the exact gauge rule and can measure both dimensions reliably, it can apply that rule directly. We hid it from the trees here so we could see exactly where they went wrong.

## Implementation

### Training Data

A factory measures clip width and length in millimetres. Under the first inspection rule, a clip fails when twice its width plus its length exceeds 48.5 mm. Under the second, width alone must exceed 12.5 mm to fail.

The training grid contains every whole millimetre combination from 10 to 15 in width and 20 to 25 in length. The test grid uses different values. The rows are ordered by width, then length. Part 56 is the sixth length at the sixth width, 12.55 by 22.75 mm.

### Threshold Search

Run this example to reproduce the browser comparison in plain Python. A leaf returns the fraction of failed clips. An internal node stores the feature, cut and two children. The search either tries every midpoint or draws one threshold per varying feature. Both forests use the same samples. A score of 0.5 or higher means failure.

Each printed row gives mean errors per tree, shared errors per pair, final errors and the failure score for part 56 as a percentage. The last line for each rule averages the final errors over ten seeds.

\`\`\`python
from itertools import product
from statistics import mean
from itertools import combinations


def parts(width_only):
    def part(w, l):
        fail = w > 12.5 if width_only else 2 * w + l > 48.5
        return (w, l, int(fail))

    train = [part(w, l) for w, l in product(range(10, 16), range(20, 26))]
    widths = [
        10.25,
        10.75,
        11.25,
        11.75,
        12.45,
        12.55,
        13.25,
        13.75,
        14.25,
        14.75,
    ]
    test = [part(w, 20.25 + j / 2) for w in widths for j in range(10)]
    return train, test


def gini(rows):
    p = sum(r[2] for r in rows) / len(rows)
    return 2 * p * (1 - p)


def grow(rows, depth, draw):
    if not depth or gini(rows) == 0:
        return sum(r[2] for r in rows) / len(rows)
    # Prefer width, then the smaller cut, in a tie.
    best = -1
    for j in (0, 1):
        v = sorted(set(r[j] for r in rows))
        if len(v) < 2:
            continue
        cuts = [(a + b) / 2 for a, b in zip(v, v[1:])]
        if draw:
            cuts = [v[0] + draw() * (v[-1] - v[0])]
        for t in cuts:
            a = [r for r in rows if r[j] <= t]
            b = [r for r in rows if r[j] > t]
            gain = gini(rows) - (len(a) * gini(a) + len(b) * gini(b)) / len(
                rows
            )
            if gain > best + 1e-12:
                best = gain
                split = j, t, a, b
    j, t, a, b = split
    return j, t, grow(a, depth - 1, draw), grow(b, depth - 1, draw)


def predict(tree, x):
    while isinstance(tree, tuple):
        j, t, a, b = tree
        tree = a if x[j] <= t else b
    return tree


def run(width_only, seed=1, n=31, depth=4):
    train, test = parts(width_only)

    # Reproduce the browser’s sequence of draws.
    def draw():
        nonlocal seed
        seed = (1664525 * seed + 1013904223) % 2**32
        return seed / 2**32

    single = grow(train, depth, None)
    rf, et = [], []
    # Take the same bootstrap sample for each pair.
    samples = [[train[int(draw() * 36)] for _ in train] for _ in range(31)]
    for sample in samples[:n]:
        rf.append(grow(sample, depth, None))
        et.append(grow(sample, depth, draw))
    for forest in ([single], rf, et):
        scores = [[predict(tree, x) for x in test] for tree in forest]
        misses = [
            [int((p >= 0.5) != x[2]) for p, x in zip(row, test)]
            for row in scores
        ]
        final = [mean(col) for col in zip(*scores)]
        errors = sum((p >= 0.5) != x[2] for p, x in zip(final, test))
        shared = [
            sum(a * b for a, b in zip(i, j)) for i, j in combinations(misses, 2)
        ]
        yield (
            round(mean(map(sum, misses)), 2),
            round(mean(shared), 2) if shared else None,
            errors,
            round(100 * final[55], 1),
        )


names = ["Decision tree", "Random Forest", "Extra Trees"]
for rule in (False, True):
    print("Width only" if rule else "Both dimensions")
    for name, row in zip(names, run(rule)):
        print(name, row)
    runs = [list(run(rule, seed)) for seed in range(1, 11)]
    print("Mean errors", [mean(r[2] for r in model) for model in zip(*runs)])
\`\`\`

The first run gives 10.90 errors per Random Forest tree and 14.45 per Extra Trees member. The combined models make eight and four mistakes respectively. Change run(rule) to run(rule, seed=4) to check the width-only example again.

### Scikit-learn

The library uses its own random draws and tie rules. This separate experiment fits the same data. Here both forests use bootstrap sampling and both features. To try the usual full training sample for Extra Trees, set bootstrap to False for that model alone. Compare it with the matched run.

\`\`\`python
from itertools import product
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def parts(width_only):
    def part(w, l):
        fail = w > 12.5 if width_only else 2 * w + l > 48.5
        return (w, l, int(fail))

    train = [part(w, l) for w, l in product(range(10, 16), range(20, 26))]
    widths = [
        10.25,
        10.75,
        11.25,
        11.75,
        12.45,
        12.55,
        13.25,
        13.75,
        14.25,
        14.75,
    ]
    test = [part(w, 20.25 + j / 2) for w in widths for j in range(10)]
    return train, test


for rule in (False, True):
    train, test = parts(rule)
    X = [r[:2] for r in train]
    y = [r[2] for r in train]
    check = [r[:2] for r in test]
    truth = [r[2] for r in test]
    print("Width only" if rule else "Both dimensions")
    options = dict(
        n_estimators=31,
        max_depth=4,
        max_features=2,
        bootstrap=True,
        random_state=1,
    )
    models = [
        DecisionTreeClassifier(max_depth=4, random_state=1),
        RandomForestClassifier(**options),
        ExtraTreesClassifier(**options),
    ]
    for model in models:
        model.fit(X, y)
        predictions = model.predict_proba(check)[:, 1] >= 0.5
        print(type(model).__name__, sum(predictions != truth), "errors")
\`\`\`

Keep the test set fixed when you change the sampling setting. Count how many times the predicted label for part 56 changes as you try different seeds.

## Test Yourself

\`\`\`quiz
{
  "id": "extra-trees-quiz",
  "title": "Thresholds and ensemble errors",
  "passingScore": 100,
  "questions": [
    {
      "id": "extra-trees-1",
      "type": "multiple-choice",
      "question": "The narrowest three parts pass. The next three fail. Which split produces two pure leaves?",
      "options": [
        "After part two",
        "After part three",
        "After part four"
      ],
      "correctAnswer": 1,
      "explanation": "The boundary between parts three and four separates all passes from all failures."
    },
    {
      "id": "extra-trees-2",
      "type": "multiple-choice",
      "question": "A proposal puts two parts on the left and four on the right. The minimum leaf size is three. What happens?",
      "options": [
        "The proposal is excluded",
        "It wins if its gain is high"
      ],
      "correctAnswer": 0,
      "explanation": "Both children must meet the minimum size."
    },
    {
      "id": "extra-trees-case",
      "type": "multiple-choice",
      "question": "Why can a tree miss a perfect split even if the feature was considered?",
      "options": [
        "The best threshold may never have been proposed",
        "The algorithm must choose the least pure child"
      ],
      "correctAnswer": 0,
      "explanation": "The search compares a random set of candidate thresholds."
    },
    {
      "id": "extra-factory-0",
      "type": "multiple-choice",
      "question": "A width proposal gives a gain of 0.250 and a length proposal gives 0.056. Both meet the leaf minimum. What happens?",
      "options": [
        "The winner is chosen at random",
        "Width wins",
        "The tree searches for a third proposal"
      ],
      "correctAnswer": 1,
      "explanation": "The threshold draws are random. The tree chooses the valid proposal with the larger gain."
    },
    {
      "id": "extra-factory-1",
      "type": "multiple-choice",
      "question": "A uniform cut is drawn from 10 to 15 mm. Only the gap from 12 to 13 mm is perfect. What is the chance of landing there?",
      "options": [
        "20%",
        "50%",
        "80%"
      ],
      "correctAnswer": 0,
      "explanation": "The useful gap occupies one millimetre of a five-millimetre range."
    },
    {
      "id": "extra-factory-2",
      "type": "multiple-choice",
      "question": "A clip reaches leaves with failure scores 0.25, 0.60 and 0.60. What does a forest using the mean score and a 0.5 cutoff predict?",
      "options": [
        "Fail because two trees vote for failure",
        "Pass because the mean is about 0.483"
      ],
      "correctAnswer": 1,
      "explanation": "The forest averages the scores before applying the cutoff."
    },
    {
      "id": "extra-factory-3",
      "type": "multiple-choice",
      "question": "Individual Extra Trees make more errors than individual Random Forest trees. How can Extra Trees still win?",
      "options": [
        "Adding trees always removes bias",
        "The extra mistakes can fall on different clips and cancel in the average",
        "Each tree sees the test labels"
      ],
      "correctAnswer": 1,
      "explanation": "An error shared by many trees on one clip is more likely to survive averaging."
    },
    {
      "id": "extra-factory-4",
      "type": "multiple-choice",
      "question": "The true rule is width above 12.5 mm. Why could random thresholds hurt?",
      "options": [
        "A midpoint search can already find the exact limit",
        "Random thresholds always produce identical trees"
      ],
      "correctAnswer": 0,
      "explanation": "Moving a correct boundary can cause systematic errors close to the limit."
    },
    {
      "id": "extra-factory-5",
      "type": "multiple-choice",
      "question": "How can the inspector isolate the effect of the threshold search?",
      "options": [
        "Change both the sample and the test set",
        "Use the same samples, features, depth and test clips for both forests"
      ],
      "correctAnswer": 1,
      "explanation": "Changing one choice at a time makes the comparison easier to interpret."
    }
  ]
}
\`\`\`

## Summary

Extra Trees draws candidate thresholds and keeps the best valid split. Moving the cuts can help when many trees make the same mistake at the same place. It can hurt when the best split already follows the true limit. Compare the combined predictions on fresh production batches.

## Glossary

- **Threshold** is the measurement at which a tree divides its rows.
- **Impurity decrease** is the parent impurity minus the weighted child impurities.
- **Bootstrap sample** is a collection of training rows drawn with replacement.
- **Shared errors** count the test cases that two trees both misclassify.

## References

- [Geurts, Ernst and Wehenkel, Extremely randomized trees](https://doi.org/10.1007/s10994-006-6226-1)
- [Scikit-learn guide to forests of randomized trees](https://scikit-learn.org/stable/modules/ensemble.html#forest)
- [Scikit-learn ExtraTreesClassifier settings](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html)

## Related Concepts

Compare the threshold choice with a [decision tree](/topic/tree-based-methods-article). Then see how [random forests](/topic/random-forests-article) introduce variety by sampling rows and features.
`;export{e as default};
