const e=`---
id: svr-article
title: "Support Vector Regression"
description: "A passenger allows the timetable a five-minute margin. How much should a forecast lose when the train is eight minutes late?"
searchDescription: "Move a tolerance band around three train times, calculate excess errors and refit a linear support vector regression model at different values of C."
heroImage: /images/lessons/svr.svg
duration: 25
difficulty: intermediate
tags:
  - machine-learning
  - supervised-learning
timeline:
  - year: 1995
    title: Soft margins
    description: Cortes and Vapnik
  - year: 1997
    title: Support vector regression
    description: Drucker and colleagues
---

# Support Vector Regression

## Prerequisites

You need the difference between an estimate and an observation. We will use minutes since departure throughout.

## Evolution

### 1995: Soft margins

Soft margins let a classifier pay for points inside its margin. In regression, the allowance surrounds a numerical prediction.

### 1997: Support vector regression

Support vector regression combined a flatness penalty with a tolerance around a prediction function.

## Intuition

### Introduction

A passenger checks a rail app before leaving home. The train is due at the station in twenty minutes. It arrives after 28. The app missed by eight minutes.

The operator gives its timetable a five-minute margin either way. For this service measure, the first five minutes of the miss are allowed. The train went three minutes beyond the allowance.

A colleague asks about the previous stop. The app gave ten minutes and the train arrived after seven. The three-minute miss is inside the allowance. The passenger still saw a difference, but the service measure charges nothing for it.

### Prediction tolerance

The operator has saved the predictions for three stops on one route. Every time is measured from the same departure. We use the stop number as a deliberately simple input.

| Stop | Predicted minutes | Actual minutes | Absolute error |
| ---: | ---: | ---: | ---: |
| 1 | 10 | 7 | 3 |
| 2 | 20 | 28 | 8 |
| 3 | 30 | 36 | 6 |

\`\`\`learninglab
{"kind": "evaluation", "scene": "tube", "mode": "band", "title": "Prediction band", "reading": "At a five-minute tolerance the allowed intervals are 5 to 15, 15 to 25 and 25 to 35. The actual times are 7, 28 and 36. Only the latter two lie beyond the band."}
\`\`\`

The line joins the estimates. Each point shows an observed arrival. The tinted band reaches five minutes above and five minutes below the line. The orange segments show what the operator counts.

Move the tolerance to zero. Every minute of error now counts. Increase the tolerance to eight. All three observations now fit inside or on the band. The original time estimates have stayed exactly the same.

The operator can widen the allowance and improve this particular score without improving any prediction. We need to agree on the allowance before comparing timetables.

## Mathematics

### Epsilon-insensitive loss

Write $\\varepsilon$ for the number of minutes allowed on each side. The whole band is $2\\varepsilon$ minutes wide. For an actual time $y$ and an estimate $f(x)$, begin with the absolute error.

Subtract the allowance. If the result is negative, replace it with zero. This gives the **epsilon-insensitive loss**.

$$L_\\varepsilon(y,f(x))=\\max(0,|y-f(x)|-\\varepsilon)$$

\`\`\`learninglab
{"kind": "evaluation", "scene": "tube", "mode": "loss", "title": "Excess error by stop", "reading": "At five minutes the excess errors are zero, three and one. At six they are zero, two and zero. At eight they are all zero. The line stays fixed throughout."}
\`\`\`

Bring the tolerance back to five. The first stop contributes $\\max(0,3-5)=0$. The second contributes $8-5=3$ and the third contributes $6-5=1$. The sum is four minutes.

For this line we can write the total as a function of the allowance alone.

$$E(\\varepsilon)=\\max(0,3-\\varepsilon)+\\max(0,8-\\varepsilon)+\\max(0,6-\\varepsilon)$$

Between zero and three, every extra minute of tolerance removes three minutes from the total. Between three and six, only two stops contribute. Between six and eight, only the second stop contributes.

At exactly six the last train lies on the boundary and contributes zero. Remember that point when we look at which observations help determine a fitted line.

### Linear SVR

So far the timetable supplied the predictions. **Support vector regression**, or SVR, learns a rule that produces predictions.

Start with a line $f(x)=wx+b$. The slope $w$ describes the extra minutes per stop. The intercept $b$ moves the line up or down.

We could search for the line with the smallest total excess. Several lines may fit inside the same band. The standard linear SVR objective also puts a cost on the size of the slope.

$$J(w,b)=\\frac{1}{2}w^2+C\\sum_{i=1}^{n}\\max(0,|y_i-(wx_i+b)|-\\varepsilon)$$

The first term favours a flatter line. The second charges for every minute outside the allowance. The positive constant $C$ controls the cost of those excess minutes relative to the slope penalty.

The original timetable has $w=10$ and $b=0$. At a tolerance of five the objective is $50+4C$. Try another line, $f(x)=8x+7$. It predicts 15, 23 and 31. The absolute misses are eight, five and five minutes.

Only the first stop exceeds the allowance, by three minutes. This second line has objective $32+3C$. Its slope penalty and its excess loss are both smaller. The original timetable cannot be the best linear SVR fit for these data.

### The penalty parameter C

A third possibility is $f(x)=11x+1$. It predicts 12, 23 and 34. All three stops lie inside or on the band. The objective is $11^2/2=60.5$.

Compare the last two lines at $C=4$. The line with slope eight costs $32+12=44$. The steeper line costs 60.5. At $C=20$ the first cost rises to 92 while the second stays at 60.5.

A switch between these two candidates occurs when $32+3C=60.5$. That comparison alone cannot identify the optimum for every value of $C$. The fitting algorithm can consider other slopes and intercepts as well.

## In Practice

### Model fitting

Keep the allowance at five. Choose each value of **C** in the next animation. The diagram uses fitted values from the Python example. The points stay where they were. The estimated arrival times move.

\`\`\`learninglab
{"kind": "evaluation", "scene": "tube", "mode": "refit", "title": "SVR fits at different values of C", "reading": "With C equal to one, the fitted line is 2x + 22. With C equal to four it is 8x + 7. With C equal to twenty it is 11x + 1. The excess totals are 15, three and zero."}
\`\`\`

At $C=1$ the line is quite flat. It predicts 24, 26 and 28. The first estimate misses by 17 minutes. The fit accepts 12 minutes of excess at that stop in exchange for a small slope penalty.

At $C=20$ the first two observations touch opposite sides of the band. The third lies strictly inside. Look for the circles around the first two observations.

### Support vectors

A point strictly inside the band can move a little without affecting its zero loss. In a fitted SVR, the observations with nonzero coefficients in the model’s weighted representation are called **support vectors**.

Points outside the band can influence the fit. Points exactly on the edge can also hold it in place while contributing zero excess. An edge point need not have a nonzero coefficient.

At $C=4$ stops two and three both touch the band. In the fit shown here, only stop three of those two appears in the support list. The first stop is outside and also appears in the list.

The algorithm can be written as a weighted sum of comparisons between the new input and these support inputs.

A kernel changes how the comparisons are made. A radial basis function kernel can fit a curved relation between input and arrival time.

### Units and scaling

The tolerance has the units of the prediction target. If the training times have standard deviation 20 minutes and we divide centred times by 20, a five-minute tolerance becomes $5/20=0.25$ in the new units.

Changing the input units changes the numerical slope. That changes its penalty.

Scale the input features using only the training data and tune $C$ on the scaled problem. The demonstration keeps the raw stop numbers so we can check the slopes by hand.

### Model evaluation

None of these three stops is a fresh test. Check the proposed timetable on later journeys. Report the share of arrivals within five minutes, their mean absolute error and the excess minutes among severe delays.

A very early train can leave a passenger stranded. A symmetric band treats a ten-minute early arrival and a ten-minute late arrival alike. Review the two sides separately when their consequences differ.

## Implementation

### Excess error in Python

Run the blocks in order. The first function reproduces the fixed timetable. Notice that the prediction array stays outside the tolerance loop.

\`\`\`python
import numpy as np

X = np.array([[1.], [2.], [3.]])
actual = np.array([7., 28., 36.])
scheduled = np.array([10., 20., 30.])

def excess(predicted, epsilon):
    return np.maximum(0, np.abs(actual-predicted)-epsilon)

for epsilon in range(11):
    loss = excess(scheduled, epsilon)
    print(epsilon, loss, loss.sum())
\`\`\`

### Linear SVR in Python

Use the linear kernel and leave the inputs in the units shown on the chart. The library stores support indices starting at zero. Add one to recover the stop numbers.

\`\`\`python
from sklearn.svm import SVR

for c in [1, 4, 20]:
    model = SVR(kernel="linear", C=c, epsilon=5).fit(X, actual)
    pred = model.predict(X)
    w, b = model.coef_[0, 0], model.intercept_[0]
    loss = excess(pred, 5).sum()
    print("C", c, "slope", w, "intercept", b)
    print("Times", pred, "support stops", model.support_+1)
    print("Excess", loss, "objective", w*w/2+c*loss)
\`\`\`

The fitted objectives are 17, 44 and 60.5. The value of $C$ changes the objective itself, so comparing those three objective numbers is not a way to select $C$.

### Validation metrics

Calculate the fraction inside the band and the average absolute error. Try a second set of observed times from a later run before making a decision.

\`\`\`python
def service_report(y, pred, epsilon):
    misses = np.abs(y-pred)
    return {
        "within_band": float(np.mean(misses <= epsilon + 1e-9)),
        "mae": float(misses.mean()),
        "total_excess": float(np.maximum(0, misses-epsilon).sum())
    }

print(service_report(actual, scheduled, 5))
print(service_report(actual, model.predict(X), 5))
\`\`\`

The last fitted line places all three stops within five minutes. It still misses the arrivals by five, five and two minutes. Its mean absolute error is four minutes.

## Test Yourself

\`\`\`quiz
{
  "id": "svr-quiz",
  "title": "Support Vector Regression",
  "passingScore": 75,
  "questions": [
    {
      "id": "svr-1",
      "type": "multiple-choice",
      "question": "An arrival misses by eight minutes. The allowance is five. What is the loss?",
      "options": [
        "Eight minutes",
        "Three minutes",
        "Five minutes"
      ],
      "correctAnswer": 1,
      "explanation": "Only the excess counts."
    },
    {
      "id": "svr-2",
      "type": "multiple-choice",
      "question": "What is the full width of a band with epsilon five?",
      "options": [
        "Ten minutes",
        "Five minutes",
        "Twenty minutes"
      ],
      "correctAnswer": 0,
      "explanation": "Allow five minutes on each side."
    },
    {
      "id": "svr-3",
      "type": "multiple-choice",
      "question": "What is the total excess for the fixed timetable at epsilon six?",
      "options": [
        "Four minutes",
        "Zero",
        "Two minutes"
      ],
      "correctAnswer": 2,
      "explanation": "Only the eight-minute miss contributes."
    },
    {
      "id": "svr-4",
      "type": "multiple-choice",
      "question": "Which term favours a flatter linear prediction?",
      "options": [
        "The intercept",
        "Half the squared slope",
        "The number of stops"
      ],
      "correctAnswer": 1,
      "explanation": "The objective penalises large slope magnitude."
    },
    {
      "id": "svr-5",
      "type": "multiple-choice",
      "question": "What does increasing C do at fixed epsilon?",
      "options": [
        "Raises the relative cost of excess errors",
        "Widens the band",
        "Changes the observed times"
      ],
      "correctAnswer": 0,
      "explanation": "C multiplies the loss term."
    },
    {
      "id": "svr-6",
      "type": "multiple-choice",
      "question": "Can a support vector contribute zero excess?",
      "options": [
        "No, never",
        "Only at the centre",
        "Yes, on the boundary"
      ],
      "correctAnswer": 2,
      "explanation": "A boundary point can constrain the fit."
    },
    {
      "id": "svr-7",
      "type": "multiple-choice",
      "question": "What is five minutes in units of a 20-minute standard deviation?",
      "options": [
        "Four",
        "0.25",
        "100"
      ],
      "correctAnswer": 1,
      "explanation": "Divide the tolerance by the target scale."
    },
    {
      "id": "svr-8",
      "type": "multiple-choice",
      "question": "What should guide the final choice of C?",
      "options": [
        "Performance on held-out journeys",
        "The smallest training objective across different C values",
        "The largest support set"
      ],
      "correctAnswer": 0,
      "explanation": "The objective changes with C. Use a common validation measure."
    }
  ]
}
\`\`\`

## Summary

The margin describes how much error the operator accepts. Excess loss counts the part beyond it. SVR balances that loss against the complexity of the fitted rule. A wider margin and a newly fitted forecast are separate changes.

## Glossary

- **Epsilon** is the allowed error on either side of a prediction.
- **Excess loss** is the absolute error beyond that allowance.
- **C** weights the training loss in the objective.
- **Support vector** is a training observation with a nonzero coefficient in the fitted kernel representation.

## References

- [Scikit-learn guide to support vector regression](https://scikit-learn.org/stable/modules/svm.html#regression)
- [SVR parameters and fitted attributes](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)

## Related Concepts

Compare the band with the classification margin in [support vector machines](/topic/svm-article). Explore [Huber loss](/topic/robust-regression-article) when small misses should also count.
`;export{e as default};
