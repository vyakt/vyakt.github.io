const e=`---
id: poisson-regression-article
title: "Poisson Regression"
description: "The café received more orders during its longer shift. Did customers arrive at a faster rate?"
searchDescription: "Fit hourly order rates with unequal opening times. Calculate a Poisson rate ratio, use a log exposure offset and estimate the chance of exceeding capacity."
heroImage: /images/lessons/poisson-regression.svg
duration: 25
difficulty: intermediate
tags:
  - machine-learning
  - supervised-learning
timeline:
  - year: 1922
    title: A theory of estimation
    description: Ronald Fisher
  - year: 1972
    title: Generalized linear models
    description: John Nelder and Robert Wedderburn
---

# Poisson Regression

## Prerequisites

You need a rate per hour and an average. We will introduce the logarithm through multiplication of rates.

## Evolution

### 1922: A theory of estimation

Fisher organized a theory of estimation around the likelihood of the observed sample. The data stay fixed while different parameter values compete to explain them.

### 1972: Generalized linear models

A link function connected the expected response to a linear predictor. Count and binary outcomes could share a fitting framework while keeping distinct probability models.

## Intuition

### Introduction

A café takes advance orders for lunch. The kitchen records the number of orders it accepts while the order window is open. The owner wants to plan staffing for a three-hour window on Saturday.

On a weekday the café accepted seven orders in three hours. On Saturday it accepted four in two hours. The weekday count is larger, but the café had an extra hour in which to receive orders.

Here is the complete trial log. Each row represents a separate shift. We will treat orders as arrivals and assume the café accepted every request in these windows.

| Shift | Day type | Hours open | Orders |
| --- | --- | ---: | ---: |
| A | Weekday | 1 | 1 |
| B | Weekday | 3 | 7 |
| C | Weekend | 2 | 4 |
| D | Weekend | 4 | 11 |

### Exposure

The first two shifts cover four hours and eight orders. That gives two orders per hour. The weekend shifts cover six hours and 15 orders. That gives 2.5 orders per hour.

The time for which orders could arrive is the **exposure**. In this example it is measured in hours. Exposure can also mean kilometres driven, devices operating or other opportunities for an event.

\`\`\`learninglab
{"kind": "evaluation", "scene": "orders", "mode": "window", "title": "Order rates and exposure", "reading": "The weekday rate is two orders per hour. The weekend rate is 2.5. A three-hour weekend window has expected count 7.5. A four-hour window has expected count ten."}
\`\`\`

Select Weekend and move the slider from one to three hours. The expected count increases from 2.5 to 7.5. Each bar shows the accumulated forecast by the end of that hour.

The kitchen cannot receive half an order. The forecast is an average across comparable windows.

If the café repeatedly opened for three hours under these conditions, we would expect the average count to be close to 7.5 under the fitted model.

### Pooled rates

It is tempting to calculate the rate in each weekday shift and average the two answers. The first rate is one. The second is $7/3$. Their simple mean is about 1.67.

That calculation gives the one-hour shift the same influence as the three-hour shift. To estimate the rate for an hour of operation, pool the counts and the hours. The resulting rate is $(1+7)/(1+3)=2$.

The difference matters most when windows have very different lengths. Preserve the original counts and exposure in the log so you can reconstruct the totals.

## Mathematics

### Expected counts

Let $t$ be the time open and $\\lambda$ the expected orders per hour. Write $\\mu$ for the expected number of orders during that particular window.

$$\\mu=t\\lambda$$

At the weekend rate, the three-hour forecast is $3\\times2.5=7.5$. We have assumed the rate is stable during that window. If lunchtime and the quiet afternoon have different rates, model those periods separately.

### Rate ratios and the log link

Use $x=0$ for weekdays and $x=1$ for weekends. The ratio of weekend to weekday rates is $2.5/2=1.25$. A weekend hour has a fitted rate 25% higher than a weekday hour.

Start at two and multiply by 1.25 when the indicator is one. Raising the multiplier to the power zero gives one, so the same expression also handles a weekday.

$$\\lambda(x)=2\\times1.25^x$$

\`\`\`learninglab
{"kind": "evaluation", "scene": "orders", "mode": "link", "title": "Log link and offset", "reading": "For a three-hour weekday period the log mean is log 3 plus log 2. At the weekend we add log 1.25. Exponentiating gives expected counts of six and 7.5 respectively."}
\`\`\`

A logarithm turns a product into a sum. Take natural logarithms on both sides, including the opening time, to obtain the model used in **Poisson regression** with a log link.

$$\\log\\mu_i=\\log t_i+\\beta_0+\\beta_1x_i$$

Here $\\beta_0=\\log 2\\approx0.6931$ and $\\beta_1=\\log 1.25\\approx0.2231$. Exponentiating the linear expression gives a positive expected count. The coefficient itself is on the log scale. Exponentiate it to recover the **rate ratio**.

The term $\\log t_i$ is an **offset**. Its coefficient is fixed at one because the expected count doubles when the time doubles at a fixed rate. An ordinary fitted coefficient on log time would allow a different relationship.

### Poisson distribution

The fitted mean is only part of the model. A Poisson distribution assigns probabilities to each possible count $k=0,1,2,\\ldots$ given the expected count $\\mu$.

$$P(Y=k\\mid\\mu)=e^{-\\mu}\\frac{\\mu^k}{k!}$$

The factorial $k!$ multiplies the integers from one through $k$, with $0!=1$. For zero orders the probability simplifies to $e^{-\\mu}$. At an expected count of two, an empty hour has probability about 13.53%.

A Poisson count has conditional mean and variance both equal to $\\mu$. For the Saturday window the standard deviation is $\\sqrt{7.5}\\approx2.74$ orders. The forecast alone is not a guarantee about how many staff will be needed.

### Maximum likelihood estimation

Consider just the weekday shifts. For each shift $i$ the expected count is $t_i\\lambda$. Under independent Poisson counts, multiply the observed-count probabilities to measure how well a candidate rate fits all the observations.

Taking logarithms turns that product into a sum. Collect the terms that depend on the rate. The remaining terms are constant while we change $\\lambda$.

$$\\ell(\\lambda)=\\left(\\sum_i y_i\\right)\\log\\lambda-\\lambda\\sum_i t_i+\\mathrm{constant}$$

The slope with respect to the rate is $\\sum_i y_i/\\lambda-\\sum_i t_i$. Setting it to zero gives

$$\\hat\\lambda=\\frac{\\sum_i y_i}{\\sum_i t_i}.$$

The pooled estimate from the order book is the maximum likelihood estimate. With an intercept and just one binary indicator, the model can fit one rate per day type. Additional features generally require a numerical fit.

## In Practice

### Capacity planning

Suppose the kitchen can prepare eight orders in a window. Choose Weekend, three hours and a capacity of eight. The expected count is below capacity. The owner wants the probability of receiving at least nine orders.

\`\`\`learninglab
{"kind": "evaluation", "scene": "orders", "mode": "capacity", "title": "Probability of exceeding capacity", "reading": "For a three-hour window, a weekend mean of 7.5 gives about a 33.80% chance of more than eight orders. The corresponding weekday probability is about 15.28%."}
\`\`\`

The green bars cover counts the kitchen can handle. The orange bars mark the counts above the limit. The calculation includes the very small probability of orders beyond the last visible bar.

Add the probabilities for zero through eight orders. Subtract that result from one to include every larger count.

$$P(Y>8)=1-\\sum_{k=0}^{8}e^{-7.5}\\frac{7.5^k}{k!}\\approx0.3380$$

A kitchen staffed for eight orders would face excess demand in roughly one out of three such windows if the model held. Compare that with the cost of adding a worker. The choice depends on what an unfilled order costs.

### Zero exposure and missing orders

If the window never opened, exposure is zero. The logarithm of zero is undefined. A closed shift provides no information about the arrival rate while open. Record the closure separately and investigate any orders attributed to that period.

A positive exposure with zero orders is different. The café was available and no one ordered. That row belongs in the rate calculation.

The kitchen may also close the order window when it reaches capacity. The log would then record accepted orders only. Track requests that arrive after the cutoff before interpreting the fitted rate as unconstrained demand.

### Overdispersion

A tour group can place several orders together. A local event can bring an unexpected rush. Either can produce more variation than the Poisson model allows for similar shifts.

Compare counts among shifts with similar predicted means and exposures. Pooling quiet hours with busy ones inflates the overall variance even when each group individually follows a Poisson model.

If extra variation persists, examine omitted features, dependence between orders and alternatives such as a negative binomial model. Compare predicted overflow probabilities with the frequency of actual overflows on later weekends.

Our four illustrative shifts determine the arithmetic. They cannot establish whether the Poisson assumptions are adequate or whether weekends themselves cause the difference.

## Implementation

### Hourly rates in Python

Keep counts and exposure separate. Run the blocks in order. A weekend indicator of one identifies the last two rows.

\`\`\`python
import numpy as np
from math import log, exp, factorial, isclose

weekend = np.array([0, 0, 1, 1])
hours = np.array([1., 3., 2., 4.])
orders = np.array([1, 7, 4, 11])
assert np.all(hours > 0)

rates = []
for value in [0, 1]:
    mask = weekend == value
    rates.append(orders[mask].sum()/hours[mask].sum())
print(rates, log(rates[0]), log(rates[1]/rates[0]))
\`\`\`

### Exposure weights

Fit the hourly rates and weight each row by its hours. Without a penalty this gives the same coefficient estimates as fitting Poisson counts with a log exposure offset. The exposure multiplies each rate contribution to the objective.

\`\`\`python
from sklearn.linear_model import PoissonRegressor

X = weekend.reshape(-1, 1)
model = PoissonRegressor(alpha=0, tol=1e-10, max_iter=500)
model.fit(X, orders/hours, sample_weight=hours)
hourly = model.predict([[0], [1]])
print(hourly, exp(model.coef_[0]))
assert np.allclose(hourly, rates, atol=1e-6)
print("Expected counts", model.predict(X)*hours)
\`\`\`

The fitted counts are two, six, five and ten. Within each day type their totals reproduce the observed totals. That does not mean the model predicted each shift correctly.

### Overflow probability

Compute the probability below the limit first. Compare with the survival function in SciPy, which evaluates the probability above the specified count.

\`\`\`python
from scipy.stats import poisson

def overflow(mu, capacity):
    covered = sum(exp(-mu)*mu**k/factorial(k)
                  for k in range(capacity+1))
    return 1-covered

for rate in rates:
    mu = 3*rate
    risk = overflow(mu, 8)
    assert isclose(risk, poisson.sf(8, mu))
    print(mu, round(risk, 4))
\`\`\`

Try increasing the capacity one order at a time. Find the smallest capacity that makes the Saturday overflow probability less than 10%. The calculation still assumes the fitted rate is known.

## Test Yourself

\`\`\`quiz
{
  "id": "poisson-regression-quiz",
  "title": "Poisson Regression",
  "passingScore": 75,
  "questions": [
    {
      "id": "poisson-regression-1",
      "type": "multiple-choice",
      "question": "Which quantity is exposure in the café log?",
      "options": [
        "Orders accepted",
        "Hours open",
        "Day type"
      ],
      "correctAnswer": 1,
      "explanation": "Exposure measures the time during which orders could arrive."
    },
    {
      "id": "poisson-regression-2",
      "type": "multiple-choice",
      "question": "What is the pooled weekday rate?",
      "options": [
        "Two orders per hour",
        "Four orders per hour",
        "Eight orders per hour"
      ],
      "correctAnswer": 0,
      "explanation": "The café took eight orders in four hours."
    },
    {
      "id": "poisson-regression-3",
      "type": "multiple-choice",
      "question": "Why can the forecast be 7.5 orders?",
      "options": [
        "The café sells half orders",
        "The observed count was rounded",
        "It is an expected count"
      ],
      "correctAnswer": 2,
      "explanation": "An average can be fractional even when every count is whole."
    },
    {
      "id": "poisson-regression-4",
      "type": "multiple-choice",
      "question": "What does a weekend rate ratio of 1.25 mean?",
      "options": [
        "An extra 1.25 orders every hour",
        "A 25% higher fitted rate",
        "A 125% increase"
      ],
      "correctAnswer": 1,
      "explanation": "The multiplier is one plus 0.25."
    },
    {
      "id": "poisson-regression-5",
      "type": "multiple-choice",
      "question": "What coefficient multiplies log exposure in the offset?",
      "options": [
        "One",
        "Zero",
        "The weekend coefficient"
      ],
      "correctAnswer": 0,
      "explanation": "Doubling exposure doubles expected count at fixed rate."
    },
    {
      "id": "poisson-regression-6",
      "type": "multiple-choice",
      "question": "Which observation belongs in the fit?",
      "options": [
        "A closed window with zero exposure",
        "A shift with unknown hours treated as zero",
        "An open hour with zero orders"
      ],
      "correctAnswer": 2,
      "explanation": "An open hour with no arrivals provides information about the rate."
    },
    {
      "id": "poisson-regression-7",
      "type": "multiple-choice",
      "question": "Which event exceeds a capacity of eight?",
      "options": [
        "Eight or more orders",
        "Nine or more orders",
        "Exactly eight orders"
      ],
      "correctAnswer": 1,
      "explanation": "The kitchen can serve eight, so the excess starts at nine."
    },
    {
      "id": "poisson-regression-8",
      "type": "multiple-choice",
      "question": "What should be checked before concluding there is excess variation?",
      "options": [
        "Counts at comparable conditional means",
        "Only the overall variance",
        "The largest order alone"
      ],
      "correctAnswer": 0,
      "explanation": "Different mean rates can inflate variation across the pooled records."
    }
  ]
}
\`\`\`

## Summary

The café’s rate describes orders per hour. Exposure turns that rate into an expected count.

The log link turns rate multipliers into additive coefficients. The Poisson distribution lets the owner calculate a probability of exceeding capacity.

## Glossary

- **Exposure** measures opportunities for events.
- **Rate** is the expected number of events per unit of exposure.
- **Offset** is a known contribution to the linear predictor with a fixed coefficient.
- **Rate ratio** compares rates by division.
- **Overdispersion** means conditional variation exceeds the assumed model variance.

## References

- [Generalised linear models in scikit-learn](https://scikit-learn.org/stable/modules/linear_model.html#generalized-linear-models)
- [Poisson regression estimator](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.PoissonRegressor.html)

## Related Concepts

Explore [maximum likelihood](/topic/maximum-likelihood-article) or model a curved relationship with [generalised additive models](/topic/additive-models-article).
`;export{e as default};
