const e=`---
id: naive-bayes-article
title: "Naive Bayes"
description: How does each word in an email change the probability that it’s spam?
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

Bayes’ work provided a way to update a probability after seeing evidence. The class frequency supplies the starting point.

### 1961: Indexing documents

Maron used word occurrences to assign subject categories to documents. A spam filter can use word counts to classify a short message.

## Intuition

### Introduction

A job applicant has been waiting for a job offer. An email arrives with the subject **Meeting today to discuss the offer**.

Will it reach his inbox or disappear into spam?

A simple filter recognises just three words in the subject. What would it decide if the only word it saw was **offer**?

\`\`\`learninglab
{"kind":"mail"}
\`\`\`

### Word Frequencies

The bars count words in a small, simulated collection of mail. Of the ten words counted in spam, seven are **offer**. In regular mail, the same word appears just once in ten.

The filter has a good reason to suspect spam. What might it miss if it stopped there?

### Prior Probability

Before the filter reads a word, the meter starts at **50%**. Half the training messages were spam. That starting estimate is the **prior**.

The number of messages sets the prior. The word counts determine how much each clue changes it.

### Combining Evidence

The filter can consider the words in any order. Starting with **offer** makes it easier to see why a genuine invitation might land in spam.

| Words counted | Spam probability | Decision |
| --- | --- | --- |
| None | 50% | Tied |
| offer | 80% | Spam |
| offer, meeting | 36.4% | Inbox |
| offer, meeting, today | 36.4% | Inbox |

Here the filter sends a message to spam when the estimate exceeds 50%. **Meeting** changes its decision. **Today** appears equally often in both groups, so it gives neither side an advantage.

### Independence

Why is the method called **naive**? Someone writing a meeting invitation might be especially likely to mention a day. The words can be related even among regular emails.

Naive Bayes assumes that once the class is known, each word is drawn independently. In this example, the filter gives **today** the same weight whether **meeting** has appeared or not.

### Smoothing

There’s a puzzle in the bars. **Meeting** never appeared in spam. Why does the filter still give spam a 36.4% chance?

With **meeting** included, moving **Smoothing** to zero brings the spam estimate down to zero. A single missing word wipes out every other clue.

At the default setting of 1, the filter adds one to every word count in each class. That leaves room for a spammer to use **meeting** for the first time.

### Limitations

What if the sender accidentally types **offer** twice? The last step, **Add offer again**, raises the estimate to **69.6%**. The invitation lands in spam.

The model counts another occurrence as fresh evidence. A typing mistake can carry as much weight as the original word.

## Mathematics

### Word Counts

A recruiter sends a job applicant an email with the subject **Meeting today to discuss the offer**. The filter recognises only **offer**, **meeting** and **today**. The training sample contains one simulated spam message and one regular message. Each contributes ten recognised words.

The figure begins with **offer** and **meeting** counted. Which class gets the higher score?

\`\`\`learninglab
{"kind":"mail-math"}
\`\`\`

| Training counts | offer | meeting | today | Total |
| --- | --- | --- | --- | --- |
| Spam | 7 | 0 | 3 | 10 |
| Regular | 1 | 6 | 3 | 10 |

### Smoothing

The spam row contains no occurrences of **meeting**. Adding one to each count changes that row to 8, 1 and 4. The new total is 13. The estimated probability of drawing **meeting** from spam is now 1/13.

In general, the model adds α to each of V words. Here V = 3. The numerator starts with the count of word w in class c. The denominator starts with the total word count for that class.

$$P(w\\mid c)=\\frac{N_{wc}+\\alpha}{N_c+\\alpha V}$$

### Class Scores

Each class starts with a prior of ½. For **offer** alone, the scores are ½ × 8/13 for spam and ½ × 2/13 for regular mail. Spam gets 8 out of 10 equal parts, or **80%**.

Adding **meeting** multiplies each score by its own probability for that word.

$$s_{\\text{spam}}=\\frac12\\times\\frac8{13}\\times\\frac1{13}=\\frac8{338}$$

$$s_{\\text{regular}}=\\frac12\\times\\frac2{13}\\times\\frac7{13}=\\frac{14}{338}$$

The spam probability is its share of the combined score.

$$P(\\text{spam}\\mid\\text{offer, meeting})=\\frac{8}{8+14}\\approx 36.4\\%$$

Adding **today** multiplies both scores by 4/13. That factor cancels when the filter divides the spam score by the total.

### Repeated Words

In **Multinomial Naive Bayes**, a word that occurs twice contributes its probability twice. The exponent below counts how often word w appears in the new message.

$$s_c=P(c)\\prod_w P(w\\mid c)^{n_w}$$

An extra **offer** multiplies the spam score by 8/13 and the regular score by 2/13. The common factors cancel again.

$$\\frac{8\\times8}{8\\times8+14\\times2}=\\frac{64}{92}\\approx69.6\\%$$

## In Practice

### Word Counts

Repeating **offer** sends a genuine invitation to spam. Would it help to record only whether a word appears?

**Bernoulli Naive Bayes** does that. It also accounts for words that are absent. Repeating **offer** leaves its prediction unchanged. **Multinomial Naive Bayes** can use repetition when it carries useful information.

For continuous measurements such as message length, **Gaussian Naive Bayes** models each feature with a separate mean and variance in each class.

### Evaluation

For a job applicant, missing an offer can be far more costly than seeing an unwanted advertisement. A useful check counts how many genuine messages go to spam at different thresholds.

The evaluation needs fresh messages. Keeping replies from the same thread together prevents near copies from appearing on both sides of the split. The training set supplies the vocabulary. A separate validation set helps choose the smoothing level and threshold.

### Long Messages

Multiplying many small probabilities can produce a number too small for a computer to store. Implementations add log probabilities instead. The class with the larger log score still wins.

## Implementation

### Training Data

The two strings below reproduce the simulated word counts. The vocabulary leaves out **to**, **discuss** and **the**, just as the filter does in the job invitation.

\`\`\`python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

docs = ["offer " * 7 + "today " * 3,
        "offer " + "meeting " * 6 + "today " * 3]
model = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1))
model.fit(docs, ["spam", "regular"])

subject = "Meeting today to discuss the offer"
steps = ["", "offer", "offer meeting", subject, subject + " offer"]
spam = list(model.classes_).index("spam")
for text, probability in zip(steps, model.predict_proba(steps)[:, spam]):
    print(f"{probability:.1%}  {text or '(prior)'}")
\`\`\`

### Results

The estimates are **50.0%, 80.0%, 36.4%, 36.4% and 69.6%**. The full subject and the shorter phrase **offer meeting** give the same result. Only the repeated **offer** pushes the full message above the spam threshold.

These two training messages are enough to check the arithmetic. They cannot establish how well the filter handles real mail.

## Test Yourself

\`\`\`quiz
{
  "id": "naive-bayes-review",
  "title": "The job invitation",
  "description": "The filter recognises offer, meeting and today.",
  "questions": [
    {
      "id": "naive-bayes-0",
      "type": "multiple-choice",
      "question": "The ten words in spam contain no instances of meeting. With three vocabulary words and add-one smoothing, what probability does meeting get in spam?",
      "options": ["0", "1/10", "1/13"],
      "correctAnswer": 2,
      "explanation": "The count rises from zero to one. Adding one to each of the three words raises the total from ten to thirteen."
    },
    {
      "id": "naive-bayes-1",
      "type": "multiple-choice",
      "question": "The spam estimate is 36.4%. Adding today multiplies both scores by 4/13. What is the new estimate?",
      "options": ["36.4%", "50%", "11.2%"],
      "correctAnswer": 0,
      "explanation": "The spam score and the total score shrink by the same factor. Their ratio stays the same."
    },
    {
      "id": "naive-bayes-2",
      "type": "multiple-choice",
      "question": "Even within regular mail, today often follows meeting. Which assumption does this challenge?",
      "options": ["Both classes have equal priors", "Word draws are independent given the class", "Every word occurs once"],
      "correctAnswer": 1,
      "explanation": "If seeing meeting changes the chance of today within regular mail, the words are dependent even after the class is known."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "The final step shows how a repeated word can change the decision.",
  "feedbackOnFail": "The word counts and class scores in Mathematics show how each estimate changes."
}
\`\`\`

## Summary

The invitation reaches the applicant’s inbox because **meeting** outweighs **offer**. The filter combines a prior with word probabilities learned separately for each class. Smoothing keeps an unseen combination from ruling out a class.

## Glossary

- **Prior**. The starting probability of a class.
- **Likelihood**. How probable the observed evidence is under a class.
- **Smoothing**. Adding a small count to keep unseen tokens possible.

## References

[Scikit-learn guide to Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)

## Related Concepts

The filter uses [conditional probability](/topic/probability-article) to combine evidence. A [confusion matrix](/topic/confusion-matrix-article) shows how many genuine messages land in spam.
`;export{e as default};
