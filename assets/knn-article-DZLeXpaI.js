const e=`---
id: knn-article
title: "K-Nearest Neighbors"
description: How do nearby examples help predict a class or estimate a number?
searchDescription: "How K-nearest neighbors works for classification and regression. A mountain road example shows how K, distance and ties affect predictions."
heroImage: /images/lessons/knn.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - neighbors
timeline:
  - year: 1951
    title: Local classification
    description: Fix and Hodges
  - year: 1967
    title: Nearest neighbor error
    description: Cover and Hart
---

# K-Nearest Neighbors

## Prerequisites

[Vectors Matrices](/topic/vectors-matrices-article) · [Learning From Examples](/topic/learning-from-examples-article)

## Evolution

### 1951: Local classification

A local rule can classify an observation from nearby labeled examples without fitting a distribution to each class.

### 1967: Nearest neighbor error

Cover and Hart studied the limiting error of one-nearest-neighbor classification as the sample grows. Nearby examples can still disagree when the classes overlap.

## Intuition

### Introduction

A traveller pulls over at the 4.50 km marker on a mountain road. His video meeting starts in a minute. Will the call stay connected here?

Other travellers on his network have made calls at seven stops along the road. In this simulated example, calls held at km 1, 2 and 6. They dropped at km 4, 7, 9 and 10.

Which report should he trust?

### The Nearest Neighbor

The closest traveller was just half a kilometre away, at km 4. Their call dropped. That report alone suggests the next call will drop too.

What happens if he considers the three closest reports? The **Neighbors** slider changes how many count.

\`\`\`learninglab
{"kind":"vote"}
\`\`\`

### Voting

The calls at km 6 and km 2 both held. Together they outvote the closest traveller.

That’s **K-Nearest Neighbors**. The number K tells the model how many nearby reports to include. Each gets a vote. The most common answer becomes the prediction.

### Choosing K

When all seven travellers vote, **Dropped** wins again. A traveller 5.5 km away now has as much say as the person just down the road.

With K = 1, a single faulty phone could decide the outcome. With K = 7, the prediction stays the same wherever he parks.

### Distance

With **Neighbors** set to 3, which ring moves when the car goes from **4.49 km** to **4.51 km**?

The traveller at km 7 takes the last vote from the traveller at km 2. The prediction flips after just 20 metres. Does the signal really cut out there?

No traveller tested that stretch. The change reveals where the two reports swap places in the distance ranking.

### Regression

The traveller also needs to upload his slides. Each traveller recorded an upload speed in megabits per second (Mbps). What speed can he expect?

\`\`\`learninglab
{"kind":"road-speed"}
\`\`\`

At 4.50 km the three selected speeds are 3, 9 and 15 Mbps. Their average is **9 Mbps**. That’s KNN regression. Which speed drops out of the average at 4.51 km?

### Limitations

A bend in the road could put a ridge between his parking spot and the nearest reported stop. A quick test on his phone would tell him more about the connection there.

## Mathematics

### Distance

A traveller has parked at 4.50 km on a mountain road. Each marker shows whether a traveller’s call held or dropped. Which three reports are closest to his car?

\`\`\`learninglab
{"kind":"road-math"}
\`\`\`

The car’s position is q and a traveller’s position is x, both in kilometres. The distance between them along the road is the absolute difference.

$$d(q,x)=|q-x|$$

The report at km 4 is 4.50 − 4 = 0.50 km away. The next closest is at km 6. Which report gets the last vote?

| Stop (km) | Distance (km) | Call |
| --- | --- | --- |
| 4 | 0.50 | Dropped |
| 6 | 1.50 | Held |
| 2 | 2.50 | Held |
| 7 | 2.50 | Dropped |

### Ties

The figure gives the lower marker priority when distances are equal. That gives km 2 the last vote. **Held** wins by two votes to one. An odd K prevents a tied vote between two classes. Travellers can still tie for the last place.

The two distances are equal halfway between km 2 and km 7.

$$q=\\frac{2+7}{2}=4.50$$

At **4.51 km**, the distances to km 2 and km 7 are 2.51 and 2.49 km. The last vote goes to km 7, so **Dropped** wins.

### Regression

The set Nₖ(q) contains the selected neighbours. Each neighbour i recorded an upload speed yᵢ. The model estimates the upload speed at the parked car by averaging those readings.

$$\\hat y(q)=\\frac{1}{K}\\sum_{i\\in N_K(q)}y_i$$

At 4.49 km the estimate is (3 + 9 + 15) / 3 = 9 Mbps. At 4.51 km it falls to (3 + 9 + 6) / 3 = 6 Mbps. Only the last term changed.

### More Features

What if each report also includes the time of day? For p features, Euclidean distance combines the differences by squaring each one, adding the squares and taking the square root.

$$d(q,x)=\\sqrt{\\sum_{j=1}^{p}(q_j-x_j)^2}$$

The units now matter. Should a difference of one hour count as much as one kilometre?

## In Practice

### Choosing K

The call at km 6 held. Could the model have predicted that outcome without seeing the report? The nearest remaining call, at km 7, dropped. So did the calls at km 4 and km 9.

Here K = 1 and K = 3 make the same mistake. Repeating this check with each stop hidden in turn gives an error count for each K. This is leave-one-out [cross-validation](/topic/cross-validation-article).

For an unexplored stretch of road, a more realistic test holds out the whole stretch. Reports on both sides of every gap can make the task look easier than it is.

### Scaling

With location alone, changing kilometres to metres preserves the ranking. When the model also uses time of day, the location differences grow a thousandfold while the time differences stay fixed. Each training fold needs its own scaler to keep validation data out of the fit.

### Distance Weighting

At 4.50 km the nearest call dropped. What if closer reports carry more weight? With a weight of one divided by distance, the dropped call gets 1 / 0.5 = 2. The two held calls together get 1 / 1.5 + 1 / 2.5 ≈ 1.07. The closest report now wins.

At zero distance, the model uses only exact matches. If repeated calls at that stop disagree, the fraction that dropped gives the traveller a better sense of the risk.

### Prediction Time

A direct search measures the distance to every stored report for each prediction. Timing a realistic batch helps determine whether an index would save time. With many irrelevant features, even the nearest examples can seem far away. This is one effect of the [curse of dimensionality](/topic/curse-of-dimensionality-article).

## Implementation

### The Road

The Python example uses NumPy and scikit-learn. Each position in the three arrays refers to the same traveller’s location, call outcome and upload speed. Which traveller gets the last vote at 4.50 km?

\`\`\`python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

km = np.array([1, 2, 4, 6, 7, 9, 10])
calls = np.array(["Held", "Held", "Dropped", "Held", "Dropped", "Dropped", "Dropped"])
speed = np.array([12, 15, 3, 9, 6, 2, 4])

def predict(stop, k):
    # Sort by distance first, then by the lower kilometre marker.
    voters = np.lexsort((km, abs(km - stop)))[:k]
    held = np.count_nonzero(calls[voters] == "Held")
    outcome = "Held" if held > k / 2 else "Dropped"  # odd k
    print(stop, km[voters], outcome, speed[voters].mean(), "Mbps")

for k in (1, 3, 5, 7):
    predict(4.50, k)

X = km[:, None]
classifier = KNeighborsClassifier(n_neighbors=3).fit(X, calls)
regressor = KNeighborsRegressor(n_neighbors=3).fit(X, speed)
for stop in (4.49, 4.51):
    predict(stop, 3)
    print(classifier.predict([[stop]])[0], regressor.predict([[stop]])[0])
\`\`\`

### Results

At 4.49 km both methods give **Held** and **9 Mbps**. At 4.51 km both give **Dropped** and **6 Mbps**.

At exactly 4.50 km the library can select a different neighbour depending on row order. The explicit sort reproduces the figure’s tie rule.

## Test Yourself

\`\`\`quiz
{
  "id": "knn-review",
  "title": "Predictions on the road",
  "description": "Each answer includes the reasoning behind the prediction.",
  "questions": [
    {
      "id": "knn-0",
      "type": "multiple-choice",
      "question": "A traveller stops at 4.50 km. Calls at km 2 and 6 held. The call at km 4 dropped. How does the prediction change as K goes from 1 to 3?",
      "options": [
        "Dropped becomes Held",
        "Held becomes Dropped",
        "The prediction stays the same"
      ],
      "correctAnswer": 0,
      "explanation": "The nearest report is at km 4. The other two reports outvote it when K reaches 3."
    },
    {
      "id": "knn-1",
      "type": "multiple-choice",
      "question": "The selected speeds are 3, 9 and 15 Mbps. The last speed changes to 6 Mbps. What is the new unweighted prediction?",
      "options": [
        "9 Mbps",
        "6 Mbps",
        "3 Mbps"
      ],
      "correctAnswer": 1,
      "explanation": "The new mean is (3 + 9 + 6) ÷ 3 = 6 Mbps."
    },
    {
      "id": "knn-2",
      "type": "multiple-choice",
      "question": "The last vote switches from Held to Dropped when the car moves 20 metres. What does that change establish?",
      "options": [
        "A tower is exactly 20 metres away",
        "The call will definitely drop",
        "The set of nearest reports changed"
      ],
      "correctAnswer": 2,
      "explanation": "The model crossed a distance boundary. The signal at the new stop is still unknown."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "The road experiment also shows what happens when all seven travellers vote.",
  "feedbackOnFail": "The rings on the road show which reports count towards each prediction."
}
\`\`\`

## Summary

KNN finds the K closest reports. Their votes predict whether the traveller’s call will hold. Their average upload speed estimates how fast he can send his slides.

## Glossary

- **Neighborhood**. The examples chosen for a query.
- **Distance weighting**. Giving closer examples larger contributions.
- **Lazy learning**. Delaying much of the computation until prediction time.

## References

[Scikit-learn guide to K-Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)

## Related Concepts

The [ML Lab](/ml-lab) shows how changes to the [feature scale](/topic/feature-scaling-article) affect which examples count as nearest under a given [distance rule](/topic/distance-measures-article).
`;export{e as default};
