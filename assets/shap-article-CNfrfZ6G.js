const e=`---
id: shap-article
title: "SHAP and Shapley Values"
description: "How should two features share an interaction?"
searchDescription: "A balcony and a view earn an extra premium together. Change that bonus and calculate how Shapley values divide credit for one apartment’s prediction."
heroImage: /images/lessons/shap.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - explainable-ml
timeline:
  - year: 1953
    title: Sharing a coalition’s value
    description: Lloyd Shapley
  - year: 2017
    title: Additive feature attributions
    description: Scott Lundberg and Su-In Lee
---

# SHAP and Shapley Values

## Prerequisites

[Feature Importance in Trees](/topic/feature-importance-article)

## Evolution

### 1953: Sharing a coalition’s value

Shapley assigned a player the average value they add across different orders of joining a coalition. The same idea can allocate credit among features.

### 2017: Additive feature attributions

SHAP connected several local explanation methods to a common additive framework. The baseline and the feature contributions reconstruct the explained output.

[Scott Lundberg and Su-In Lee](https://arxiv.org/abs/1705.07874)

## Intuition

A flat has a balcony and a view. The combination commands an extra premium. If you add the balcony first it gets no credit for the combination. If you add it last it gets all the credit. Shapley values average over both stories.

\`\`\`learninglab
{"kind":"experiment","scene":"shap","control":"Interaction bonus","output":"Balcony attribution","labels":["Balcony","View"],"rows":[[-20,10,30,10],[-10,15,35,15],[0,20,40,20],[10,25,45,25],[20,30,50,30],[30,35,55,35],[40,40,60,40],[50,45,65,45]]}
\`\`\`

### How should two features share an interaction?

A baseline quote is 100. A balcony alone adds 20 and a view alone adds 40. Move the extra amount earned when both occur. Compare the two assigned contributions.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Interaction bonus","output":"Balcony attribution","rows":[[-20,10],[-10,15],[0,20],[10,25],[20,30],[30,35],[40,40],[50,45]],"calculation":"Balcony contribution = 20 + ({x}) / 2 = {y}."}
\`\`\`

### Allocate a premium of 20

The baseline is 100. Balcony alone gives 120. View alone gives 140. Together with the interaction they give 180. We need to allocate the increase of 80.

Add the balcony before the view and its contribution is 20. Add it after the view and its contribution is 180−140 = 40. The mean is 30. The view gets (40+60)/2 = 50.

The baseline plus both shares recovers 180. In a fitted model, the value of a partial feature set depends on how omitted features are filled or averaged. Changing the background population changes the question.

The value v of a feature set is the prediction available with those features known. The empty set gives the baseline. The two differences isolate the contribution of feature A in each possible order.

$$\\phi_A=\\tfrac12[v(A)-v(\\varnothing)]+\\tfrac12[v(A,B)-v(B)]$$

## In Practice

### SHAP in practice

Choose a background population and output scale before comparing explanations. For larger feature sets, SHAP methods compute or approximate averages across coalitions.

### Where it can go wrong

Different rules for treating absent features can assign different credit to correlated inputs. A contribution describes the chosen prediction game.

## Implementation

### Reproduce the chart

The input is **interaction bonus**. Each line prints the input, the measurements (Balcony, View) and the result (balcony attribution).

\`\`\`python
def experiment(x):
    bars = [20 + x / 2, 40 + x / 2]
    result = bars[0]
    return bars, result

for x in [-20, -10, 0, 10, 20, 30, 40, 50]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The code enumerates all six feature orders for a three-feature game. The extra feature subtracts five independently. Check that adding it leaves the other two contributions unchanged for a fixed interaction bonus.

\`\`\`python
from itertools import permutations
from math import factorial
def value(known):
    a, b, c = [k in known for k in "ABC"]
    return 100 + 20*a + 40*b + 12*a*b - 5*c
credits = dict.fromkeys("ABC", 0.)
for order in permutations(credits):
    known = set()
    for name in order:
        before = value(known)
        known.add(name)
        credits[name] += (value(known) - before) / factorial(3)
print(credits)
print(value(set()) + sum(credits.values()), value(set(credits)))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "shap-quiz",
  "title": "SHAP · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "shap-1",
      "type": "multiple-choice",
      "question": "Who gets a bonus of 30 in this symmetric interaction?",
      "options": [
        "The balcony gets all 30",
        "Each gets 15"
      ],
      "correctAnswer": 1,
      "explanation": "Both features receive the benefit of arriving second in half the orderings."
    },
    {
      "id": "shap-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Interaction bonus” to 20. Which value do you get for “Balcony attribution” (rounded)?",
      "options": [
        "30",
        "10"
      ],
      "correctAnswer": 0,
      "explanation": "At 20 the calculation gives 30. The bars read balcony = 30, view = 50."
    },
    {
      "id": "shap-case",
      "type": "multiple-choice",
      "question": "A balcony contributes 20 when added first and 40 when added last. What is its Shapley value in this two-feature game?",
      "options": [
        "30",
        "60"
      ],
      "correctAnswer": 0,
      "explanation": "Each feature order is equally likely. Average the two marginal contributions to get (20 + 40) ÷ 2 = 30."
    }
  ]
}
\`\`\`

## Summary

A Shapley value averages a feature’s marginal contribution over different orders of arrival. The contributions add up to the prediction minus its baseline.

## Glossary

- **Coalition** — A subset of features whose information is available when evaluating the model.

## References

[shap.readthedocs.io · SHAP and Shapley Values](https://shap.readthedocs.io/en/latest/)

## Related Concepts

Compare the attribution with a [local explanation from LIME](/topic/lime-article). For a dataset-wide measure of reliance on a feature, use [permutation importance](/topic/permutation-importance-article).
`;export{e as default};
