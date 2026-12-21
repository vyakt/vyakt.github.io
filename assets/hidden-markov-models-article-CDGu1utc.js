const e=`---
id: hidden-markov-models-article
title: "Hidden Markov Models"
description: "Can an umbrella tell you whether it rained?"
searchDescription: "Infer the weather from umbrellas at the door. Update the probability of a hidden state as evidence arrives and follow the steps of a hidden Markov model."
heroImage: /images/lessons/hidden-markov-models.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - probabilistic-models
timeline:
  - year: 1966
    title: Probabilistic functions of chains
    description: Leonard Baum and Ted Petrie
  - year: 1989
    title: A tutorial for speech recognition
    description: Lawrence Rabiner
---

# Hidden Markov Models

## Prerequisites

[Probability: Putting Numbers on What You Don't Know](/topic/probability-article)

## Evolution

### 1966: Probabilistic functions of chains

Baum and Petrie studied inference for observations generated from a hidden finite-state Markov chain. Observing a signal gives indirect information about the state.

### 1989: A tutorial for speech recognition

Rabiner showed how to score observation sequences, infer hidden paths and estimate model parameters. Speech recognition provided concrete examples of all three problems.

## Intuition

You work in a room without windows. Umbrellas arriving at the door are evidence about the weather. Yesterday’s weather is useful, too. A hidden Markov model combines both sources while keeping the weather state unobserved.

\`\`\`learninglab
{"kind":"experiment","scene":"hidden-markov-models","control":"Umbrella given wet","output":"Wet probability after umbrella","labels":["Wet joint","Dry joint"],"rows":[[0.1,0.06,0.08,0.428571429],[0.2,0.12,0.08,0.6],[0.3,0.18,0.08,0.692307692],[0.4,0.24,0.08,0.75],[0.5,0.3,0.08,0.789473684],[0.6,0.36,0.08,0.818181818],[0.7,0.42,0.08,0.84],[0.8,0.48,0.08,0.857142857],[0.9,0.54,0.08,0.870967742],[1,0.6,0.08,0.882352941]]}
\`\`\`

### Can an umbrella tell you whether it rained?

Yesterday’s hidden state was wet with probability 0.6.

Wet persists with probability 0.8 and dry turns wet with probability 0.3. Change how often people carry umbrellas on wet days.

## Mathematics

\`\`\`learninglab
{"kind":"experiment","control":"Umbrella given wet","output":"Wet probability after umbrella","rows":[[0.1,0.428571429],[0.2,0.6],[0.3,0.692307692],[0.4,0.75],[0.5,0.789473684],[0.6,0.818181818],[0.7,0.84],[0.8,0.857142857],[0.9,0.870967742],[1,0.882352941]],"calculation":"Wet given umbrella = 0.6 × {x} / (0.6 × {x} + 0.08) ≈ {y}."}
\`\`\`

### Update a belief after one umbrella

Wet weather persists with probability 0.8. Dry weather turns wet with probability 0.3. Starting with a 0.6 chance of wet weather yesterday gives 0.6 × 0.8 + 0.4 × 0.3 = 0.6 today.

Suppose an umbrella appears on 90% of wet days and 20% of dry days. The two routes to seeing one carry probabilities 0.54 and 0.08. Their sum is the total probability of the observation.

Of all days with umbrellas, the wet fraction is 0.54/0.62, about 0.871. Carry this updated probability into the next transition. Filtering repeats this calculation as observations arrive.

The previous belief α and transition probabilities A supply a prediction for each state j. Multiply by the likelihood of the new observation o, then divide by the sum across states.

$$\\alpha_t(j)\\propto P(o_t\\mid j)\\sum_i\\alpha_{t-1}(i)A_{ij}$$

## In Practice

### Hidden Markov in practice

Repeat the forward step over the sequence. Use Viterbi decoding for a single most probable state path. Use forward-backward smoothing when later evidence is available.

### Where it can go wrong

The basic model assumes observations depend only on the current state. Persistent personal umbrella habits can violate that assumption.

## Implementation

### Reproduce the chart

The input is **umbrella given wet**. Each line prints the input, the measurements (Wet joint, Dry joint) and the result (wet probability after umbrella).

\`\`\`python
def experiment(x):
    wet = 0.6 * 0.8 + 0.4 * 0.3
    bars = [wet * x, (1 - wet) * 0.2]
    result = bars[0] / sum(bars)
    return bars, result

for x in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
    bars, result = experiment(x)
    print(x, [round(v, 5) for v in bars], round(result, 5))
\`\`\`

### Work with a dataset

The loop processes two umbrella days followed by two days without one. Compare each prior with the updated probability. Inferring a complete most likely sequence is a separate task handled by the Viterbi algorithm.

\`\`\`python
wet = 0.6
for umbrella in [True, True, False, False]:
    prior = 0.8*wet + 0.3*(1-wet)
    a = prior*(0.9 if umbrella else 0.1)
    b = (1-prior)*(0.2 if umbrella else 0.8)
    wet = a/(a+b)
    print(umbrella, "Predicted", prior, "Updated", wet)
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "hidden-markov-models-quiz",
  "title": "Hidden Markov · Check your understanding",
  "passingScore": 100,
  "questions": [
    {
      "id": "hidden-markov-models-1",
      "type": "multiple-choice",
      "question": "What if both states emit umbrellas with probability 0.2?",
      "options": [
        "The posterior equals the predicted wet probability",
        "Wet becomes certain"
      ],
      "correctAnswer": 0,
      "explanation": "The observation gives the same likelihood to both states."
    },
    {
      "id": "hidden-markov-models-2",
      "type": "multiple-choice",
      "question": "In the experiment, set “Umbrella given wet” to 0.6. Which value do you get for “Wet probability after umbrella” (rounded)?",
      "options": [
        "0.42857",
        "0.81818"
      ],
      "correctAnswer": 1,
      "explanation": "At 0.6 the calculation gives 0.81818. The bars read wet joint = 0.36, dry joint = 0.08."
    },
    {
      "id": "hidden-markov-models-case",
      "type": "multiple-choice",
      "question": "Which probability enters tomorrow’s transition after today’s observation?",
      "options": [
        "Today’s updated state probability",
        "The umbrella likelihood alone"
      ],
      "correctAnswer": 0,
      "explanation": "The filtered state combines the previous belief and the current evidence."
    }
  ]
}
\`\`\`

## Summary

A hidden Markov filter alternates two steps. First predict the next state from the previous one. Then update its probability using the new observation.

## Glossary

- **Emission probability** — The probability of an observation given a hidden state.

## References

[hmmlearn.readthedocs.io · Hidden Markov Models](https://hmmlearn.readthedocs.io/en/stable/tutorial.html)

## Related Concepts

Use a [Bayesian network](/topic/bayesian-networks-article) to study evidence at one instant. For a series of observed values that depend on earlier values, try [ARIMA](/topic/arima-article).
`;export{e as default};
