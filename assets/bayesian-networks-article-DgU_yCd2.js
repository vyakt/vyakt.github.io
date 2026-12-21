const n=`---
id: bayesian-networks-article
title: "Bayesian Networks"
description: "If a lawn is wet, was it the sprinkler or the rain?"
searchDescription: "Did rain or a sprinkler wet the grass? Change the sprinkler probability and use a Bayesian network to update the chance of rain from the evidence."
heroImage: /images/lessons/bayesian-networks.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - probabilistic-models
timeline:
  - year: 1763
    title: Reasoning back from observations
    description: Thomas Bayes and Richard Price
  - year: 1988
    title: Probabilistic reasoning in networks
    description: Judea Pearl
---

# Bayesian Networks

## Prerequisites

[Probability: Putting Numbers on What You Don't Know](/topic/probability-article)

## Evolution

### 1763: Reasoning back from observations

The published essay considered how observing repeated outcomes changes a distribution over an unknown probability. The same update principle applies to uncertain model parameters.

### 1988: Probabilistic reasoning in networks

Pearl’s book developed graphical approaches to reasoning under uncertainty. A directed graph can express how local conditional distributions combine to describe a system.

## Intuition

You wake up to wet grass. The rain and sprinkler were initially independent possibilities. Once you learn that the sprinkler ran, how much evidence for rain does the wet grass still provide?

\`\`\`learninglab
{"kind":"experiment","scene":"bayesian-networks","control":"Sprinkler probability","output":"Rain given wet","labels":["Rain","Sprinkler alone"],"rows":[[0,0.3,0,1],[0.1,0.3,0.07,0.810810811],[0.2,0.3,0.14,0.681818182],[0.3,0.3,0.21,0.588235294],[0.4,0.3,0.28,0.517241379],[0.5,0.3,0.35,0.461538462],[0.6,0.3,0.42,0.416666667],[0.7,0.3,0.49,0.379746835],[0.8,0.3,0.56,0.348837209],[0.9,0.3,0.63,0.322580645],[1,0.3,0.7,0.3]]}
\`\`\`

### If a lawn is wet, was it the sprinkler or the rain?

Rain and sprinkler use are independent causes in this simplified network. Either one makes the lawn wet. Rain has probability 0.3. Change how often the sprinkler runs.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Sprinkler probability","output":"Rain given wet","rows":[[0,1],[0.1,0.810810811],[0.2,0.681818182],[0.3,0.588235294],[0.4,0.517241379],[0.5,0.461538462],[0.6,0.416666667],[0.7,0.379746835],[0.8,0.348837209],[0.9,0.322580645],[1,0.3]],"calculation":"Rain given wet grass = 0.3 / (0.3 + 0.7 × {x}) ≈ {y}."}
\`\`\`

### List every way the lawn can get wet

Rain has probability 0.3. Whenever it rains the lawn is wet, regardless of the sprinkler. On the remaining 70% of mornings the lawn is wet only if the sprinkler runs.

At a sprinkler probability of 0.5, the wet mornings split into 0.30 with rain and 0.35 without. The fraction with rain is 0.30/0.65, about 0.462.

If you also know the sprinkler ran, wet grass adds no further information in this model. The rain probability returns to 0.3. Learning one cause can reduce belief in another after their common effect has been observed.

The two parent probabilities multiply because the causes are independent before we see the lawn. The last factor is the [conditional probability](/topic/probability-article) of wet grass W given rain R and sprinkler S.

$$P(R,S,W)=P(R)P(S)P(W\\mid R,S)$$

## In Practice

### Bayesian networks in practice

List parents for each variable and specify a conditional distribution for each parent configuration. Condition on observations and sum over unobserved variables.

### Where it can go wrong

The graph must be acyclic. An observational factorization alone cannot justify a causal intervention. Conditional tables grow quickly with the number of parents.

## Implementation

### Reproduce the chart

The input is **sprinkler probability**. Each line prints the input, the measurements (Rain, Sprinkler alone) and the result (rain given wet).

\`\`\`python
def experiment(x):
    bars = [0.3, 0.7 * x]
    result = 0.3 / sum(bars)
    return bars, result

for x in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The loop explicitly lists all four cause combinations. Change the wet-grass rule to require both causes and recalculate. A graph states dependencies. The conditional tables determine the numerical answer.

\`\`\`python
from itertools import product
posterior = [0., 0.]
for rain, sprinkler in product([0, 1], repeat=2):
    p = (0.3 if rain else 0.7)*(0.4 if sprinkler else 0.6)
    if rain or sprinkler:
        posterior[rain] += p
print("P(rain given wet)", posterior[1]/sum(posterior))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "bayesian-networks-quiz",
  "title": "Bayesian networks · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "bayesian-networks-1",
      "type": "multiple-choice",
      "question": "If the sprinkler never runs, what does wet grass imply here?",
      "options": [
        "Rain still has probability 0.3",
        "It rained"
      ],
      "correctAnswer": 1,
      "explanation": "Rain is the only remaining cause in the stated model."
    },
    {
      "id": "bayesian-networks-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Sprinkler probability” to 0.5. Which value do you get for “Rain given wet” (rounded)?",
      "options": [
        "0.46154",
        "1"
      ],
      "correctAnswer": 0,
      "explanation": "At 0.5 the calculation gives 0.46154. The bars read rain = 0.3, sprinkler alone = 0.35."
    },
    {
      "id": "bayesian-networks-case",
      "type": "multiple-choice",
      "question": "You know the sprinkler ran. Does wet grass add evidence for rain in this deterministic example?",
      "options": [
        "No",
        "Yes"
      ],
      "correctAnswer": 0,
      "explanation": "Sprinkler use already guarantees wet grass."
    }
  ]
}
\`\`\`

## Summary

A Bayesian network factors a joint distribution into local conditional probabilities. Summing over unseen causes lets you answer questions about an observed event.

## Glossary

- **Collider** — A node where two incoming arrows meet.

## References

[pgmpy.org · Bayesian Networks](https://pgmpy.org/examples/Parameter_Learning_Discrete_BN.html)

## Related Concepts

Revisit [conditional probability](/topic/probability-article) to check the calculation. To infer the weather over several days from a sequence of observations, try a [hidden Markov model](/topic/hidden-markov-models-article).
`;export{n as default};
