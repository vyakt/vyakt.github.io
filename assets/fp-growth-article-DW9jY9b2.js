const e=`---
id: fp-growth-article
title: "FP-Growth"
description: "How much work can a shared basket prefix save?"
searchDescription: "Build a compact tree from repeated shopping baskets. Change how often a bundle occurs and see how FP-Growth shares prefixes to count frequent itemsets."
heroImage: /images/lessons/fp-growth.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - association-rules
timeline:
  - year: 1994
    title: Pruning candidate itemsets
    description: Rakesh Agrawal and Ramakrishnan Srikant
  - year: 2000
    title: Frequent pattern growth
    description: Han, Pei and Yin
---

# FP-Growth

## Prerequisites

[Apriori and Association Rules](/topic/apriori-article)

## Evolution

### 1994: Pruning candidate itemsets

Apriori used the fact that an infrequent subset cannot have a frequent superset. This lets a search discard entire families of candidates.

### 2000: Frequent pattern growth

FP-growth compressed ordered baskets into a prefix tree and mined conditional paths. Repeated prefixes could be counted once and reused during the search.

## Intuition

A store sells the same bundle several thousand times a week. Scanning those receipts for every proposed combination repeats a lot of work. A counted tree lets shared purchases reuse part of a path.

\`\`\`learninglab
{"kind":"experiment","scene":"fp-growth","control":"ABC transactions","output":"Item occurrences per node","labels":["Raw occurrences","Tree nodes"],"rows":[[1,8,5,1.6],[2,11,5,2.2],[3,14,5,2.8],[4,17,5,3.4],[5,20,5,4],[8,29,5,5.8],[10,35,5,7],[15,50,5,10]]}
\`\`\`

### How much work can a shared basket prefix save?

Three transaction types are ABC, ABD and AE in a fixed global item order. Repeat the first type. Compare storing each item occurrence with storing a counted prefix tree.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"ABC transactions","output":"Item occurrences per node","rows":[[1,1.6],[2,2.2],[3,2.8],[4,3.4],[5,4],[8,5.8],[10,7],[15,10]],"calculation":"Average occurrences per node = (3 × {x} + 5) / 5 = {y}."}
\`\`\`

### Mine a pattern ending in C

Set ABC transactions to three. The five baskets are ABC, ABC, ABC, ABD and AE. The prefix A has count five. Its child B has count four. Under B the children C and D have counts three and one.

Follow C back toward the root. Its prefix AB carries a count of three. That one path supplies the counts of AC, BC and ABC. At minimum count three all of them qualify.

With more branches, collect every path that leads to C, each weighted by the count at C. Drop infrequent prefix items and grow a smaller tree. Repeat with a longer suffix until no qualifying extension remains.

Each ABC transaction contributes three item occurrences. ABD adds three more and AE adds two. The denominator is the five distinct item nodes, excluding the empty root.

$$\\text{Occurrences per node}=\\frac{3n_{ABC}+3+2}{5}$$

## In Practice

### FP-Growth in practice

Remove infrequent items, order the rest by global frequency and insert counted paths.

To mine patterns ending in C, collect the prefixes leading to C with their counts and mine that conditional tree.

### Where it can go wrong

This example fixes item order. With little prefix sharing, compression is weaker. A low support cutoff can still produce an enormous output.

## Implementation

### Reproduce the chart

The input is **abc transactions**. Each line prints the input, the measurements (Raw occurrences, Tree nodes) and the result (item occurrences per node).

\`\`\`python
def experiment(x):
    bars = [3 * x + 3 + 2, 5]
    result = bars[0] / bars[1]
    return bars, result

for x in [1, 2, 3, 4, 5, 8, 10, 15]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The program stores each counted prefix as a string so you can inspect it. Add a basket AC and compare the paths leading to C. A full implementation links nodes for the same item to avoid searching the tree for each suffix.

\`\`\`python
from collections import Counter
paths = Counter()
for basket in ["ABC", "ABD", "AE", "ABC", "ABC"]:
    for end in range(1, len(basket)+1):
        paths[basket[:end]] += 1
print("Prefix tree", paths)
base = {path[:-1]: n for path, n in paths.items() if path.endswith("C")}
print("Conditional paths for C", base)
print("AC support", sum(n for path, n in base.items() if "A" in path)/5)
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "fp-growth-quiz",
  "title": "FP-Growth · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "fp-growth-1",
      "type": "multiple-choice",
      "question": "What changes when one identical basket is inserted again?",
      "options": [
        "Counts on its path",
        "A fresh copy of every node"
      ],
      "correctAnswer": 0,
      "explanation": "The basket follows an existing sequence of items. Each node on that path gains one count without creating a new branch."
    },
    {
      "id": "fp-growth-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “ABC transactions” to 5. Which value do you get for “Item occurrences per node” (rounded)?",
      "options": [
        "1.6",
        "4"
      ],
      "correctAnswer": 1,
      "explanation": "At 5 the calculation gives 4. The bars read raw occurrences = 20, tree nodes = 5."
    },
    {
      "id": "fp-growth-case",
      "type": "multiple-choice",
      "question": "What happens to the prefix count at A when another ABC basket arrives?",
      "options": [
        "It increases by one",
        "It stays fixed"
      ],
      "correctAnswer": 0,
      "explanation": "Every occurrence of ABC passes through A."
    }
  ]
}
\`\`\`

## Summary

Identical baskets reuse the same prefix path. Counts grow while the shape of the tree stays fixed.

## Glossary

- **Conditional pattern base** — The counted prefix paths associated with a particular suffix.

## References

[rasbt.github.io · FP-Growth](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/fpgrowth/)

## Related Concepts

Compare the tree with the candidate sets used by [Apriori](/topic/apriori-article). For personalized suggestions based on many shoppers’ preferences, see [collaborative filtering](/topic/collaborative-filtering-article).
`;export{e as default};
