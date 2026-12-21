const n=`---
id: apriori-article
title: "Apriori and Association Rules"
description: "Does buying bread tell you much about buying milk?"
searchDescription: "Use bread and milk receipts to calculate support, confidence and lift. See how Apriori finds frequent itemsets and why a popular item can mislead you."
heroImage: /images/lessons/apriori.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - association-rules
timeline:
  - year: 1993
    title: Association rules in baskets
    description: Agrawal, Imieliński and Swami
  - year: 1994
    title: Pruning candidate itemsets
    description: Rakesh Agrawal and Ramakrishnan Srikant
---

# Apriori and Association Rules

## Prerequisites

[Probability: Putting Numbers on What You Don't Know](/topic/probability-article)

## Evolution

### 1993: Association rules in baskets

Mining large transaction tables raised a practical question. How can an analyst find useful item combinations without listing every possible basket?

### 1994: Pruning candidate itemsets

Apriori used the fact that an infrequent subset cannot have a frequent superset. This lets a search discard entire families of candidates.

## Intuition

Bread and milk often appear on the same receipt. Milk may simply be popular with everyone. Compare the chance of finding milk in a bread basket with its chance in the store as a whole.

\`\`\`learninglab
{"kind":"experiment","scene":"apriori","control":"Baskets with both","output":"Lift","labels":["Confidence","Base rate"],"rows":[[0,0,0.5,0],[5,0.125,0.5,0.25],[10,0.25,0.5,0.5],[15,0.375,0.5,0.75],[20,0.5,0.5,1],[25,0.625,0.5,1.25],[30,0.75,0.5,1.5],[35,0.875,0.5,1.75],[40,1,0.5,2]]}
\`\`\`

### Does buying bread tell you much about buying milk?

Of 100 baskets, 40 contain bread and 50 contain milk. Vary the number containing both. Compare milk frequency among bread buyers with milk frequency overall.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Baskets with both","output":"Lift","rows":[[0,0],[5,0.25],[10,0.5],[15,0.75],[20,1],[25,1.25],[30,1.5],[35,1.75],[40,2]],"calculation":"Lift = ({x} / 40) / 0.5 = {y}."}
\`\`\`

### Build a rule from frequent sets

Suppose a store keeps itemsets with support of at least 25%. Bread occurs in 40 baskets and milk in 50. Both pass the first round. If only 20 baskets contain both, drop the pair and every larger candidate containing it.

At 30 shared baskets the pair survives. Of 40 bread buyers, 30 also bought milk. The confidence of bread to milk is 0.75. Reversing the rule gives 30/50 = 0.60.

Divide the first confidence by the milk base rate of 0.5. Lift is 1.5. Reversing the direction gives 0.60/0.40, also 1.5. The association has no built-in ordering in time.

The numerator measures support for both products. The denominator is the joint frequency expected under independence. Lift above one indicates more shared baskets than this reference predicts.

$$\\operatorname{lift}(A\\to B)=\\frac{P(A\\cap B)}{P(A)P(B)}$$

## In Practice

### Apriori in practice

Count frequent singletons, join candidates, then prune any set with an infrequent subset. Generate rules and check support and lift on later transactions.

### Where it can go wrong

High confidence is easy for a common item. A striking lift from two baskets can disappear on the next day.

## Implementation

### Reproduce the chart

The input is **baskets with both**. Each line prints the input, the measurements (Confidence, Base rate) and the result (lift).

\`\`\`python
def experiment(x):
    bars = [x / 40, 50 / 100]
    result = bars[0] / bars[1]
    return bars, result

for x in [0, 5, 10, 15, 20, 25, 30, 35, 40]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The example enumerates small combinations and tests their subsets before counting. Raise the minimum count from two to three in both places. Track how many candidates never need a scan because a subset failed.

\`\`\`python
from itertools import combinations
baskets = list(map(set, ["ABC", "AB", "AC", "ABC", "BC", "AD"]))
def count(items):
    return sum(set(items) <= b for b in baskets)
level = {(a,) for a in "ABCD" if count(a) >= 2}
size = 1
while level:
    print([(p, count(p)) for p in sorted(level)])
    candidates = combinations("ABCD", size+1)
    level = {p for p in candidates
             if all(s in level for s in combinations(p, size)) and count(p) >= 2}
    size += 1
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "apriori-quiz",
  "title": "Apriori · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "apriori-1",
      "type": "multiple-choice",
      "question": "At how many shared baskets is lift one?",
      "options": [
        "40",
        "20"
      ],
      "correctAnswer": 1,
      "explanation": "Independence predicts 0.4 times 0.5 times 100 shared baskets."
    },
    {
      "id": "apriori-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Baskets with both” to 20. Which value do you get for “Lift” (rounded)?",
      "options": [
        "1",
        "0"
      ],
      "correctAnswer": 0,
      "explanation": "At 20 the calculation gives 1. The bars read confidence = 0.5, base rate = 0.5."
    },
    {
      "id": "apriori-case",
      "type": "multiple-choice",
      "question": "A pair occurs in twenty baskets. Could a triple containing it occur in thirty?",
      "options": [
        "No",
        "Yes"
      ],
      "correctAnswer": 0,
      "explanation": "Every basket containing the triple must also contain the pair."
    }
  ]
}
\`\`\`

## Summary

Apriori can skip a candidate as soon as one subset is too rare. Adding another item can only maintain or reduce the number of matching baskets.

## Glossary

- **Support** — The fraction of transactions containing every item in a set.

## References

[rasbt.github.io · Apriori and Association Rules](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/apriori/)

## Related Concepts

Try [FP-Growth](/topic/fp-growth-article) on baskets that share many items. To predict an individual shopper’s next choice from other shoppers’ ratings, see [collaborative filtering](/topic/collaborative-filtering-article).
`;export{n as default};
