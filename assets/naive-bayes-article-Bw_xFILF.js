const e=`---
id: naive-bayes-article
title: "Naive Bayes"
description: How much does one word change a spam prediction? Build a message and follow the counts.
searchDescription: "Build a message and see how each word changes a spam prediction. Follow class counts and conditional probabilities through a Naive Bayes classifier."
heroImage: /images/lessons/naive-bayes.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - naive_bayes
timeline:
  - year: 1763
    title: Updating a probability
    description: Thomas Bayes and Richard Price
  - year: 1961
    title: Indexing documents
    description: M. E. Maron
---

# Naive Bayes

## Prerequisites

[Probability](/topic/probability-article) · [Learning From Examples](/topic/learning-from-examples-article)

## Evolution

### 1763: Updating a probability

Bayes’ work provided a way to update a probability after seeing evidence. The class frequency supplies our starting point.

### 1961: Indexing documents

Maron used word occurrences to assign subject categories to documents. A similar idea lets us classify a short message from token counts.

## Intuition

\`\`\`learninglab
{"kind":"mail"}
\`\`\`

### Read the training counts

The bars show ten spam tokens and ten regular tokens. Seven of the spam tokens say **offer**. The same word appears once in regular mail.

Start with one offer. Add meeting. The regular score rises relative to the spam score. Add today. The scores get smaller together. Why does the probability stay the same?

Both classes give today the same probability. Its contribution cancels when we compare the scores. The diagram uses equal class priors.

## Mathematics

\`\`\`learninglab
{"kind":"smoothing"}
\`\`\`

### How do we handle an unseen word?

Meeting never appeared in the spam sample. A zero factor would erase the evidence from every other word. Add $\\alpha$ to each count and add $3\\alpha$ to the total for our three-word vocabulary.

$$P(w\\mid c)=\\frac{N_{wc}+\\alpha}{N_c+\\alpha V}$$

At $\\alpha=1$, the spam probabilities for offer and meeting are $8/13$ and $1/13$. In regular mail they are $2/13$ and $7/13$.

### Score the whole message

Multinomial Naive Bayes treats the token draws as independent once the class is known. Multiply their probabilities by the class prior. The common count factor cancels.

$$s_c=P(c)\\prod_w P(w\\mid c)^{n_w}$$

For “offer meeting”, the common denominator and equal priors cancel. Spam gets 8 and regular gets 14. The spam probability is $8/(8+14)=0.364$. For long documents, add log probabilities to avoid rounding tiny products to zero.

### Why a repeated word counts twice

Take two classes with equal priors. Suppose the probability of a particular word is 0.4 in spam and 0.1 in regular mail. Seeing it once multiplies the prior odds by four.

In the multinomial model two occurrences contribute a factor of sixteen. The posterior probability is 16/17 if no other tokens are present. In a presence-only model the repeated word contributes no second vote.

In long messages the product of many tiny probabilities can underflow. Add their logarithms instead. Subtract the largest log score before exponentiating if you need normalized probabilities.

## In Practice

### Choose a version

Use Multinomial NB for token counts. Bernoulli NB records whether each word appears and accounts for absent words. Gaussian NB estimates a mean and variance for each continuous feature within each class.

### What goes wrong?

Repeated phrases can count the same clue several times. Check predicted probabilities against observed frequencies. For a spam filter, measure how many genuine messages land in the spam folder.

Split before fitting a vocabulary. Keep replies to the same conversation together. Compare smoothing values using validation messages.

### Test phrases and duplicate evidence

Compare the predictions for a short message and a version that repeats a slogan ten times. If confidence rises sharply while the meaning stays the same, try binary word indicators and assess calibration on held-out messages.

## Implementation

### Recreate the bars

\`\`\`python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

docs = ["offer " * 7 + "today " * 3,
        "offer " + "meeting " * 6 + "today " * 3]
model = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1))
model.fit(docs, ["spam", "regular"])
print(model.classes_)
print(model.predict_proba(["offer", "offer meeting", "offer meeting today"]))
\`\`\`

Read the column labeled spam. The last two rows have the same probability. These two training documents are enough to check the arithmetic. Use separate messages to measure performance.

## Test Yourself

\`\`\`quiz
{
  "id": "naive-bayes-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "naive-bayes-0",
      "type": "multiple-choice",
      "question": "How many tokens are in the smoothed denominator for spam at α = 1?",
      "options": [
        "10",
        "11",
        "13"
      ],
      "correctAnswer": 2,
      "explanation": "Add one count for each of three vocabulary words."
    },
    {
      "id": "naive-bayes-1",
      "type": "multiple-choice",
      "question": "What happens when you add today to this message?",
      "options": [
        "The class probabilities stay the same",
        "Spam becomes certain",
        "Regular becomes certain"
      ],
      "correctAnswer": 0,
      "explanation": "The word “today” multiplies both class scores by the same positive factor. Dividing each by their sum cancels that factor."
    },
    {
      "id": "naive-bayes-2",
      "type": "multiple-choice",
      "question": "What does the independence assumption condition on?",
      "options": [
        "The document ID",
        "The class",
        "The vocabulary size"
      ],
      "correctAnswer": 1,
      "explanation": "After choosing a class, the model treats token draws as independent."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

Count tokens per class. Smooth the counts and combine the evidence with the class prior. Normalize the scores to compare classes.

## Glossary

- **Prior**. The starting probability of a class.
- **Likelihood**. How probable the observed evidence is under a class.
- **Smoothing**. Adding a small count to keep unseen tokens possible.

## References

[Scikit-learn guide to Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)

## Related Concepts

Review [conditional probability](/topic/probability-article) to check how the evidence combines. Use a [confusion matrix](/topic/confusion-matrix-article) to count genuine messages sent to spam.
`;export{e as default};
