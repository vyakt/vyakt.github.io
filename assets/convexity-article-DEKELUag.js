const e=`---
id: convexity-article
title: "Convex and Non-convex Optimization"
description: "Can two starting points lead to different answers?"
searchDescription: "Compare convex and nonconvex loss curves. Move along a double well to see why the starting position can change where an optimizer stops."
heroImage: /images/lessons/convexity.svg
duration: 20
difficulty: beginner
tags:
  - machine-learning
  - mathematical-foundations
timeline:
  - year: 1847
    title: Following a slope
    description: Augustin-Louis Cauchy
  - year: 2004
    title: Convex optimization in practice
    description: Stephen Boyd and Lieven Vandenberghe
---

# Convex and Non-convex Optimization

## Prerequisites

[Gradient Descent: Finding the Bottom by Feel](/topic/gradient-descent-article)

## Evolution

### 1847: Following a slope

Cauchy described successive steps along a direction of steep decrease to solve systems of equations. The local slope gives a direction even when a direct solution is difficult.

### 2004: Convex optimization in practice

Their textbook showed how recognizing a convex objective and feasible set can turn an unfamiliar application into a problem with a reliable global optimality test.

[Stephen Boyd and Lieven Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/)

## Intuition

A learner changes one weight until the loss stops falling. How much does the starting weight matter? Compare a smooth bowl with a shape that has a hill in the middle.

\`\`\`learninglab
{"kind":"experiment","scene":"convexity","control":"Position","output":"Double-well loss","labels":["Bowl","Double well"],"rows":[[-2,4,9,9],[-1.5,2.25,1.5625,1.5625],[-1,1,0,0],[-0.5,0.25,0.5625,0.5625],[0,0,1,1],[0.5,0.25,0.5625,0.5625],[1,1,0,0],[1.5,2.25,1.5625,1.5625],[2,4,9,9]]}
\`\`\`

### Can two starting points lead to different answers?

Slide along two loss surfaces.

The bowl has a single low point. The double well has a low point on each side of a hill. Start just left of zero and ask which way downhill goes.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Position","output":"Double-well loss","rows":[[-2,9],[-1.5,1.5625],[-1,0],[-0.5,0.5625],[0,1],[0.5,0.5625],[1,0],[1.5,1.5625],[2,9]],"calculation":"Double well = (({x})² − 1)² ≈ {y}."}
\`\`\`

### Why a zero slope can mislead

The double well has loss 1 at zero. At both −1 and 1 the loss is zero. A straight segment joining the two minima lies below the curve in the middle, which violates convexity.

Differentiate the loss to get 4x(x²−1). Its slope vanishes at all three positions. The second [derivative](/topic/derivatives-article) is 12x²−4. At zero it is negative, so the stationary point is a local maximum.

At 0.1 the slope is −0.396. A descent step of size 0.05 moves the weight to 0.1198. At −0.1 the step goes the other way. At exactly zero the update stalls.

Choose any two positions x and y. The number t moves from one to the other. The left side follows the curve and the right side follows the chord. The condition must hold for every such choice.

$$f(tx+(1-t)y)\\leq tf(x)+(1-t)f(y),\\quad 0\\leq t\\leq1$$

## In Practice

### Convexity in practice

Try several initial values and compare final losses.

For the double well, the slope is 4x(x²−1). At zero the slope vanishes even though both nearby directions improve the loss.

### Where it can go wrong

Convexity makes every local minimum global. A flat bottom can still contain many equally good solutions.

## Implementation

### Reproduce the chart

The input is **position**. Each line prints the input, the measurements (Bowl, Double well) and the result (double-well loss).

\`\`\`python
def experiment(x):
    bars = [x * x, (x * x - 1) ** 2]
    result = bars[1]
    return bars, result

for x in [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

Compare the three runs after 60 updates. The two outer starts reach different weights with the same loss. Change the step size as a separate experiment. Even a convex bowl can cause overshooting when steps are too large.

\`\`\`python
for start in [-0.1, 0, 0.1]:
    x = start
    for _ in range(60):
        slope = 4*x*(x*x - 1)
        x -= 0.05*slope
    print("Start", start, "end", round(x, 4), "loss", (x*x-1)**2)
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "convexity-quiz",
  "title": "Convexity · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "convexity-1",
      "type": "multiple-choice",
      "question": "Does a zero gradient certify a minimum here?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "At zero the double well has a local maximum."
    },
    {
      "id": "convexity-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Position” to 0. Which value do you get for “Double-well loss” (rounded)?",
      "options": [
        "1",
        "9"
      ],
      "correctAnswer": 0,
      "explanation": "At 0 the calculation gives 1. The bars read bowl = 0, double well = 1."
    },
    {
      "id": "convexity-case",
      "type": "multiple-choice",
      "question": "A descent run stops at zero in the double well. How could you detect the problem?",
      "options": [
        "Check that the gradient is zero again",
        "Compare the loss at small positive and negative offsets"
      ],
      "correctAnswer": 1,
      "explanation": "Both nearby losses are lower. The current point is a local maximum."
    }
  ]
}
\`\`\`

## Summary

On a convex loss surface a local minimum is also a global minimum. A flat bottom can contain many equally good solutions.

## Glossary

- **Stationary point** — A differentiable point with zero gradient.

## References

[web.stanford.edu · Convex and Non-convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)

## Related Concepts

Check the local slope with [derivatives](/topic/derivatives-article), then use [gradient descent](/topic/gradient-descent-article) from two starting points to compare where the steps lead.
`;export{e as default};
