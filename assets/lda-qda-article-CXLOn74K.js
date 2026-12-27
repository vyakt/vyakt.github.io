const e=`---
id: lda-qda-article
title: "Linear and Quadratic Discriminant Analysis"
description: How can the machine that makes thicker rods on average also be the likely source of the thinnest rods?
searchDescription: "Classify parts from two production lines. Compare the boundaries produced by linear and quadratic discriminant analysis when the classes have different spreads."
heroImage: /images/lessons/lda-qda.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - lda_qda
timeline:
  - year: 1936
    title: Discriminating between groups
    description: Ronald Fisher
  - year: 1989
    title: Regularizing the covariance
    description: Jerome Friedman
---

# Linear and Quadratic Discriminant Analysis

## Prerequisites

[Probability](/topic/probability-article) · [Vectors Matrices](/topic/vectors-matrices-article)

## Evolution

### 1936: Discriminating between groups

Fisher looked for a projection that separated species relative to the spread within each species.

### 1989: Regularizing the covariance

Regularized discriminant analysis explored compromises between a common covariance and a separate estimate for each group.

## Intuition

### Introduction

During a shift change, steel rods from two machines end up in the same tray. A quality inspector needs to trace a rod back to the machine that made it.

He measures its diameter. **9.96 mm**.

The machines produce equal numbers of rods. In this simulated example, Machine A averages **9.99 mm** and Machine B averages **10.01 mm**. Which machine would the inspector suspect first?

### Class Distributions

A is closer. The inspector checks the production records before committing to that answer.

| Diameter | Machine A | Machine B |
| --- | --- | --- |
| Average | 9.99 mm | 10.01 mm |
| Standard deviation | 0.01 mm | 0.02 mm |

Machine A produces remarkably similar rods. Machine B varies more. Could B produce more of the very thin rods, even though it makes thicker rods on average?

The first model gives both machines the same spread. Each bell shows where a machine’s diameters tend to fall.

\`\`\`learninglab
{"kind":"rod"}
\`\`\`

### Decision Boundaries

The dashed marker follows the rod’s diameter. With equal production, the taller curve at that marker points to the more likely machine.

At **10.00 mm**, the curves meet. A wins on the left and B on the right. The colour change in the strip marks the **decision boundary**.

### Linear Discriminant Analysis

**LDA** pools the variation within the two machines. Both bells have the same width, so the nearer average wins here. At 9.96 mm, LDA gives Machine B just **3.9%**.

What happens to the thin end of the strip when the inspector switches to **QDA · Separate**?

### Quadratic Discriminant Analysis

**QDA** gives each machine its own spread. A’s bell narrows and B’s widens. At 9.96 mm both curves sit close to the baseline. Their heights are about 0.0044 for A and 0.0088 for B. B now gets **66.4%**.

The rod is three standard deviations below A’s average. It is only two and a half below B’s.

The strip now changes colour twice. B wins at both extremes. A wins in the middle.

### Multiple Features

The inspector measures the rod’s length as well. A averages **99.90 mm** and B averages **100.10 mm**. Both have a standard deviation of **0.20 mm**.

At a length of 100.00 mm, neither machine gains an advantage. What changes when the length falls to **99.80 mm**?

\`\`\`learninglab
{"kind":"rod-length"}
\`\`\`

Each ellipse joins combinations of diameter and length that are equally likely under one machine’s model. The dot represents the measured rod.

By 99.80 mm, the dot has crossed into A’s region. B’s estimate falls to **42.1%**. Switching to LDA straightens the boundary. Switching back to QDA bends it again.

### Limitations

Very thin rods are rare on both machines. A prediction of B says which source fits better among the two candidates. It cannot establish that the rod meets a quality standard.

## Mathematics

### Measurements

A quality inspector measures a rod with a diameter of **9.96 mm**. Machines A and B contribute equally to the tray. Their average diameters are 9.99 and 10.01 mm. Their standard deviations are 0.01 and 0.02 mm.

The figure starts with separate spreads. The strip shows the machine with the higher score at each diameter.

\`\`\`learninglab
{"kind":"rod-math"}
\`\`\`

### Units

The calculation is easier in hundredths of a millimetre from 10 mm. The figure measures density in these units. A diameter d in millimetres becomes x.

$$x=\\frac{d-10}{0.01}$$

| Quantity | Machine A | Machine B |
| --- | --- | --- |
| Mean | −1 | +1 |
| Standard deviation | 1 | 2 |
| Variance | 1 | 4 |

The measured rod has x = −4. Its distances from the two means are 3 and 5.

### Comparing Scores

The model uses a normal distribution for each machine. With equal prior probabilities, the odds for B are the height of B’s bell divided by the height of A’s bell. Taking the natural logarithm turns this ratio into a difference.

$$s(x)=\\log\\frac{f_B(x)}{f_A(x)}$$

A positive score favours B. A negative score favours A. The bells cross wherever the score is zero.

### Shared Variance

The samples are equally large. LDA pools their variances to get (1 + 4) / 2 = 2.5. The bells now have the same height at their peaks. Only the squared distances from the means enter the comparison.

$$s(x)=\\frac{(x+1)^2-(x-1)^2}{2(2.5)}=0.8x$$

The squared terms cancel. This leaves a linear score with a single crossing at x = 0, or **10.00 mm**. At x = −4, the score is −3.2.

### Separate Variances

QDA keeps both variances. Each squared distance is divided by twice its own variance. B’s bell is twice as wide and half as tall at its peak, which contributes the final term.

$$s(x)=\\frac{(x+1)^2}{2}-\\frac{(x-1)^2}{8}-\\log 2$$

The squared terms now have different coefficients. Their difference leaves a quadratic. At the inspector’s measurement the score is positive.

$$s(-4)=\\frac{9}{2}-\\frac{25}{8}-\\log 2\\approx0.682$$

Converting log odds to a probability gives the reading in the figure.

$$P(B\\mid x)=\\frac{1}{1+e^{-s(x)}}\\approx0.664$$

Solving s(x) = 0 gives two boundaries, near **9.9643 mm** and **10.0024 mm**. The narrow bell wins between them.

### Length

With **Include length** selected, the vertical axis shows length in millimetres. The example assumes that diameter and length are independent within each machine.

Subtracting 100 mm from the length and dividing by 0.20 mm gives a second coordinate y. The two means become −0.5 and +0.5. Both variances are 1.

$$s_{\\text{length}}(y)=\\frac{(y+0.5)^2-(y-0.5)^2}{2}=y$$

The combined score is s(x) + y. At 99.80 mm, y = −1. The QDA score falls from 0.682 to −0.318, so A wins. Along the boundary, y = −s(x). That gives a straight line for LDA and a parabola for this QDA model.

## In Practice

### Production Volumes

At 9.96 mm, the diameter alone gives B roughly twice the odds of A with equal production. What if A supplies three quarters of the tray?

The prior odds for B are now 1 to 3. Multiplying by the density ratio gives odds of about 2 to 3. The inspector would favour A. The production records matter as much as the measurements here.

### Sample Size

Each additional measurement makes the spread harder to estimate. With ten features, a symmetric [covariance matrix](/topic/covariance-article) has 55 distinct entries. LDA estimates one such matrix. QDA estimates one per machine.

If B has only a handful of labelled rods, its estimated curve can change sharply with one new reading. A useful comparison tests both models on the same later shifts and counts errors for each machine separately.

### Redundant Measurements

Recording diameter in both inches and millimetres adds a column without adding information. The covariance matrix becomes singular. Removing the duplicate fixes that problem. When measurements are strongly correlated, shrinkage can also stabilise the estimate.

## Implementation

### Factory Records

The Python example builds five simulated rods per machine. Each group has one rod at its centre and a pair of rods on either side along each axis. The spacing makes the sample standard deviations match the factory records exactly.

\`\`\`python
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA

# Each row holds diameter and length in millimetres.
offsets = np.sqrt(2) * np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
a = [9.99, 99.90] + offsets * [0.01, 0.20]
b = [10.01, 100.10] + offsets * [0.02, 0.20]
# Centre and scale both measurements as in the equations.
def units(mm):
    return (np.asarray(mm) - [10, 100]) / [0.01, 0.20]

rods = units(np.vstack([a, b]))
labels = ["A"] * len(a) + ["B"] * len(b)

for model in (LDA(), QDA()):
    print(type(model).__name__)
    model.fit(rods[:, :1], labels)
    for diameter in (9.96, 9.99, 10.00, 10.01):
        p = model.predict_proba(units([[diameter, 100]])[:, :1])[0, 1]
        print(f"{diameter:.2f} mm, B {p:.1%}")

    model.fit(rods, labels)
    for length in (100.00, 99.80):
        p = model.predict_proba(units([[9.96, length]]))[0, 1]
        print(f"9.96 by {length:.2f} mm, B {p:.1%}")
\`\`\`

### Results

The second probability column belongs to B. For the 9.96 mm rod, LDA gives B **3.9%** and QDA gives B **66.4%**. Adding a length of 99.80 mm brings QDA down to **42.1%**.

These constructed records check the calculations. Estimating error rates requires a separate sample of labelled rods.

## Test Yourself

\`\`\`quiz
{
  "id": "lda-qda-review",
  "title": "Machine identification",
  "description": "Both machines contribute equally unless stated otherwise.",
  "questions": [
    {
      "id": "lda-qda-0",
      "type": "multiple-choice",
      "question": "The mean diameters are 9.99 and 10.01 mm. With a shared spread and equal priors, where do the machines tie?",
      "options": ["9.99 mm", "10.00 mm", "10.01 mm"],
      "correctAnswer": 1,
      "explanation": "The shared spread puts the crossing halfway between the two means."
    },
    {
      "id": "lda-qda-1",
      "type": "multiple-choice",
      "question": "Why can QDA favour Machine B for a thin rod even though B has the larger mean diameter?",
      "options": ["B always wins when its mean is larger", "QDA ignores the mean", "B’s wider distribution can have a higher density in both tails"],
      "correctAnswer": 2,
      "explanation": "The narrow distribution for A falls away more quickly. A sufficiently small diameter can be more likely under B."
    },
    {
      "id": "lda-qda-2",
      "type": "multiple-choice",
      "question": "The log odds for B from diameter are 0.682. Length contributes −1. Which machine wins?",
      "options": ["Machine A", "Machine B", "They tie"],
      "correctAnswer": 0,
      "explanation": "The combined score is −0.318. Negative log odds for B favour A."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Changing the production volumes can also change the prediction.",
  "feedbackOnFail": "The score changes sign where the two models of the machines give equal density."
}
\`\`\`

## Summary

LDA shares a covariance matrix across classes, giving a linear decision boundary. QDA estimates a separate matrix for each class. In the factory example, the wider spread of Machine B lets it account for both very thin and very thick rods.

## Glossary

- **Discriminant score**. A number used to choose between classes.
- **Covariance matrix**. The variances and pairwise covariances of the features.
- **Shrinkage**. Moving an estimate toward a simpler, more stable one.

## References

[Scikit-learn guide to Linear and Quadratic Discriminant Analysis](https://scikit-learn.org/stable/modules/lda_qda.html)

## Related Concepts

[Covariance](/topic/covariance-article) describes how measurements vary together. [Logistic regression](/topic/logistic-regression-article) estimates the class probability directly.
`;export{e as default};
