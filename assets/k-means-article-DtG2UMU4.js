const e=`---
id: k-means-article
title: "K-Means Clustering"
description: "A delivery company serves 17 households. Where should it put three pickup points?"
searchDescription: "Place pickup points for 17 homes. Follow one K-means update, calculate the centroid and compare cluster counts with the elbow method and silhouette score."
heroImage: /images/lessons/k-means.svg
duration: 30
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 1957
    title: Least squares quantization
    description: Stuart Lloyd
  - year: 1967
    title: The name k-means
    description: James MacQueen
---

# K-Means Clustering

## Prerequisites

You will need averages, squares and the coordinates of a point. You can review [vectors and matrices](/topic/vectors-matrices-article) and [machine learning concepts](/topic/ml-concepts-article).

## Evolution

### 1957: Least squares quantization

Stuart Lloyd studied how to represent many signal levels with a few values. His 1957 procedure alternated between choosing the nearest value and updating each value.

### 1967: The name k-means

James MacQueen used the name k-means in 1967. His procedure could update a mean as each observation arrived. Here we update the centers after assigning all the observations.

## Intuition

### Introduction

A delivery company serves 17 households in a neighbourhood. Every evening, a driver stops at each home to deliver parcels.

The company wants to reduce the number of stops. It can afford to open three pickup points. The driver will leave the parcels there. Each household will collect its parcels from the nearest pickup point.

Where would you put the three pickup points?

![The neighbourhood. Each house marks one address. The grid lines are one kilometre apart.](/images/lessons/pickup-homes.svg)

Look at the house in the top right corner. Would you put a pickup point near it? That would save one family a long walk. It would also leave just two pickup points for the other 16 families.

For now, assume every household makes one trip. Measure the distance in a straight line. We will worry about roads and available buildings later.

### Assignment

Suppose the company tries three locations near the bottom left of the map. Call them A, B and C. Read the horizontal coordinate first.

Follow the family at **(1, 2)**. Pickup point B is right outside their home.

| Pickup point | Location | Distance from the family |
| --- | --- | --- |
| A | (1, 1) | 1 km |
| B | (1, 2) | 0 km |
| C | (2, 1) | About 1.41 km |

The family chooses B. Repeat this for every home. The homes using the same pickup point form a **cluster**.

The family at (2, 2) is equally close to B and C. We will choose the first of the tied points in alphabetical order. With this rule, A serves one home, B serves six and C serves ten.

### Updating the Centers

Most of the families using B live well to the north. Where could the company move B? Here are their addresses.

| | Home 1 | Home 2 | Home 3 | Home 4 | Home 5 | Home 6 | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Across | 1 | 2 | 4 | 5 | 4 | 5 | 21 |
| Up | 2 | 2 | 5 | 5 | 6 | 6 | 26 |

Divide each total by six. The average location is **(3.50, 4.33)**, rounded to two decimal places. This location is the **centroid** of the group. Move B there. Do the same for A and C using their own groups.

What happens to the family that had B right outside its home? A is still just one kilometre away.

To compare plans, square each household’s distance and add the results. A walk of 1 km adds 1 to the score. A walk of 3 km adds 9. This gives long trips more weight. We want a smaller score.

### Reassignment

Start with the ring around **(1, 2)**. Select **Find minimum**. B wins at 0 km. Select **Assign** to give the home its group colour. Try **Next home** or select **Finish assignments** to see all the groups.

Select **Calculate means**, then **Move centers**. Keep watching the home at (1, 2). It still belongs to B. Is B still the nearest pickup point?

\`\`\`learninglab
{"kind":"pickup-round"}
\`\`\`

Select **Compare again**. The family would walk 1.00 km to A, 3.42 km to B or 4.90 km to C. Select **Find minimum**. A wins. Only when you select **Reassign** does the family switch from B to A.

Try **Next home**. The family at (1, 1) already uses A. Its shortest distance is still zero. Checking every home matters even when most families stay with the same pickup point.

Select **Finish assignments**. Four homes switch and thirteen stay. Moving the centers brought the score down from 331 to 100.63. Reassigning the homes reduces it again to 64.00.

The family that started at B now travels farther than it did at the start. The total score can improve even when one household loses out.

### Convergence

The groups have changed. Should we move the pickup points again?

Repeat the same two actions. Find the average location of each group. Then let every family choose its nearest pickup point again. Use **Play** to follow each home or **Finish assignments** to complete the current round.

This is **K-means**. The letter **k** stands for the number of groups we ask for. Here, k is 3. The **means** are the average locations.

After each full round the score falls from 331.00 to 64.00, then to 42.00 and finally to 40.05. At that point, taking the averages again leaves every center in place. The run has **converged**.

### Initialization

Select **New start** after the first run. The addresses have stayed the same. Only the starting pickup points have changed.

Repeat the rounds until the centers settle. This time the score stops at **75.17**. We already know a plan that costs less.

The starting locations determine who joins each group first. Those groups determine where the centers move. A poor start can lead to a plan that the two steps cannot improve. This is why we try several starts for the same k and keep the best result we find.

## Mathematics

### Distance

The map shows the 17 homes and the three starting pickup points. The orange rings mark the six homes assigned to B.

![The home at B is one kilometre west and one kilometre north of C. The lower diagram shows the same trip in detail.](/images/lessons/pickup-distance.svg)

Find the home at **(1, 2)**. Pickup point B is right there. How far away is C?

Follow the dashed lines in the lower diagram. Move 1 km to the right and 1 km down to reach **C at (2, 1)**. These two sides form a right angle. The solid diagonal is the direct route.

The straight-line distance is $\\sqrt{1^2+1^2}=\\sqrt{2}$ km. Its square is 2 km².

For a home at $(x,y)$ and a center at $(u,v)$, the squared distance is

$$d^2=(x-u)^2+(y-v)^2.$$

Now find the home at **(9, 6)** in the top right of the map. Compare its distance to each pickup point.

| Pickup point | Across (km) | Up (km) | Squared distance (km²) |
| --- | --- | --- | --- |
| A (1, 1) | 8 | 5 | 64 + 25 = 89 |
| B (1, 2) | 8 | 4 | 64 + 16 = 80 |
| C (2, 1) | 7 | 5 | 49 + 25 = 74 |

The smallest squared distance is 74, so this home chooses C. Taking square roots would leave the order unchanged.

### Centroid

Look at the six orange rings on the map. The horizontal coordinates add up to $1+2+4+5+4+5=21$. The vertical coordinates add up to $2+2+5+5+6+6=26$.

Suppose a group has $n$ homes. Average the horizontal coordinates to find how far across to go. Average the vertical coordinates to find how far up to go.

$$c=\\left(\\frac{1}{n}\\sum_{i=1}^{n}x_i,\\frac{1}{n}\\sum_{i=1}^{n}y_i\\right).$$

For the original group at B, this gives $(21/6,26/6)$. We keep the full values for the next calculation.

### Objective Function

The distant home contributes 74 to C’s total. Repeat the calculation for every home and group the results by pickup point.

| Pickup point | Homes | Sum of squared distances (km²) |
| --- | --- | --- |
| A | 1 | 0 |
| B | 6 | 101 |
| C | 10 | 230 |
| **Total** | **17** | **331** |

Let $p_i$ be the position of home $i$. Let $z_i$ tell us which center it uses. Then $c_{z_i}$ is the position of that center.

$$J=\\sum_{i=1}^{17}\\lVert p_i-c_{z_i}\\rVert^2.$$

The double bars mean straight-line distance. This sum is the **objective function** we want to minimize. Scikit-learn calls the sum **inertia**. On our map its unit is km². It does not tell us how many kilometres people walk in total.

### Minimization

Why did we use the mean? Imagine three homes on one street at positions 1, 2 and 3. Move the pickup point from 2 to 1 and look at the change in the score.

\`\`\`learninglab
{"kind":"center"}
\`\`\`

At position 2 the score is $1+0+1=2$. At position 1 it is $0+1+4=5$. Could a point between them do better?

Move the center a distance $t$ from the mean, so its position is $2+t$. The score becomes

$$(-1-t)^2+(-t)^2+(1-t)^2=2+3t^2.$$

Every move away from 2 adds a positive amount. The same argument works for any group. Write its mean as $\\bar{x}$. When we expand the squares, the terms involving $\\sum_i(x_i-\\bar{x})$ disappear because deviations from the mean sum to zero.

$$\\sum_i (x_i-c)^2=\\sum_i(x_i-\\bar{x})^2+n(c-\\bar{x})^2.$$

The first term stays fixed. The second is smallest when $c=\\bar{x}$. On a map we can do this separately for each coordinate.

With the assignments fixed, moving to the means cannot raise the score. With the centers fixed, switching to the nearest center cannot raise it either. Neither step checks every possible grouping.

## In Practice

### Choosing K

The company can afford three pickup points. Suppose it can negotiate a lower rent and open a fourth. How much would the extra location help?

Here are results from the Python example below. For each k we tried several starts. The best of those runs with three centers scored 35.07, lower than either run we tried by hand.

| Pickup points | Squared distances (km²) | Homes in the smallest group |
| --- | --- | --- |
| 1 | 162.59 | 17 |
| 2 | 86.52 | 6 |
| 3 | 35.07 | 5 |
| 4 | 18.67 | 1 |
| 5 | 10.67 | 1 |

### Elbow Method

Choose 3 and then 4. Watch the home at (9, 6) and the change in the line below the controls.

\`\`\`learninglab
{"kind":"pickup-plans"}
\`\`\`

Adding the third point reduces the score by about 51.45. The fourth saves about 16.40. The fifth saves 8.00.

The bend where the reductions become smaller is called the **elbow**. Here three pickup points are worth investigating. Some datasets have no clear bend.

A pickup point for every home would bring the score to zero. The driver would be back to making 17 stops.

### Silhouette Score

The company also wants to know whether the families in each group live close to one another. Consider the family at (1, 1) in the three-site plan.

- Find its average distance to the other five homes in its own group. Call this $a$. It is about 1.72 km.
- Find its average distance to the homes in each of the other groups. The averages are 5.88 km and 6.46 km. Call the smaller one $b$.

The **silhouette score** for this home compares those two distances. Here we use ordinary distances between homes.

$$s=\\frac{b-a}{\\max(a,b)}\\approx\\frac{5.88-1.72}{5.88}\\approx0.71.$$

A score near 1 means the home is much closer on average to its own group. A score near 0 means the averages are similar. A negative score means the home is closer on average to another group. A home in a group by itself gets 0 by convention.

Average the scores across all homes to compare plans.

| Pickup points | Mean silhouette |
| --- | --- |
| 2 | 0.402 |
| 3 | 0.559 |
| 4 | 0.583 |
| 5 | 0.505 |

The four-site plan scores highest here. It gives the distant family a site of its own. If every site must serve at least three families, that plan fails the requirement. If the priority is to shorten the longest trip, the company might welcome it.

### Feature Scaling

Suppose we write horizontal distances in metres and leave vertical distances in kilometres. A gap of 1 km across now contributes $1000^2$ to the score. The same gap upwards contributes only $1^2$.

Keep both axes in kilometres. For a different task, such as grouping customers by income and visits, decide how much each feature should influence distance. Standardizing each feature by subtracting its mean and dividing by its standard deviation is one possible starting point.

### Limitations

A pickup point could land in a river. Choose a nearby building and recalculate the trips. If the center must be one of the observed locations, consider a **medoid**, a member of the group chosen to minimize the sum of distances to the others.

A distant home can pull a mean a long way. The four northern homes around (4.5, 5.5) have a horizontal mean of 4.5. Add the home at (9, 6) and it rises to $(18+9)/5=5.4$.

Shape matters too. In the map below, **Next step** moves the centers and reassigns all homes together.

\`\`\`learninglab
{"kind":"kmeans"}
\`\`\`

Select **Two arcs** and set Groups to 2. The boundary between two nearest centers is a straight line. It cannot follow both bends. Compare [DBSCAN](/topic/dbscan-article) on the same points. If you know a useful distance scale, also explore [mean shift](/topic/mean-shift-article).

## Implementation

### Python

Use the same addresses in the same order. The first three rows give us the starting points A, B and C. The code prints the score after each assignment.

\`\`\`python
import numpy as np

X = np.array([[1,1],[1,2],[2,1],[2,2],[3,1],[4,2],[5,1],[6,2],
              [7,1],[7,2],[8,1],[8,2],[4,5],[5,5],[4,6],[5,6],[9,6]])

def run(points, start):
    centers = points[start:start+3].astype(float)
    for step in range(100):
        gaps = points[:, None, :] - centers
        squared = (gaps ** 2).sum(axis=2)
        labels = squared.argmin(axis=1)
        cost = squared.min(axis=1).sum()
        print(step, round(cost, 2))

        updated = centers.copy()
        for j in range(len(centers)):
            group = points[labels == j]
            if len(group):
                updated[j] = group.mean(axis=0)
        if np.allclose(centers, updated):
            return centers
        centers = updated
    raise RuntimeError("The centers have not settled")

print(run(X, 0))
print(run(X, 3))
\`\`\`

Each row in \`squared\` holds the squared distances from one home to all three centers. The function \`argmin\` picks the first minimum, which settles ties. If a center has no homes, we leave it in place because there is no mean to compute.

The two runs finish at 40.05 and 75.17. Try changing the starting row to 6.

### Scikit-learn

Use **Run All Above** to include the addresses from the first block. For each k, the model tries 20 initializations and keeps the result with the lowest inertia. The starting method, **k-means++**, favours homes far from the centers already chosen.

\`\`\`python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

for k in range(1, 6):
    model = KMeans(n_clusters=k, init="k-means++",
                   n_init=20, random_state=7).fit(X)
    labels = model.labels_
    sizes = np.bincount(labels)
    score = "—" if k == 1 else round(silhouette_score(X, labels), 3)
    print(k, round(model.inertia_, 2), sizes, score)
    if k == 3:
        print(model.cluster_centers_.round(2))
    if k == 4:
        print("Homes using the site for (9, 6):", sizes[labels[-1]])
\`\`\`

With one group there is no other group to compare against, so we skip the silhouette score. With four groups the extra line prints 1. Compare group sizes and positions when you repeat the experiment. Group numbers can change between runs.

## Test Yourself

### Quiz

\`\`\`quiz
{
  "id": "k-means-review",
  "title": "K-Means Clustering",
  "description": "Use the pickup points to check your reasoning.",
  "questions": [
    {
      "id": "k-means-0",
      "type": "multiple-choice",
      "question": "A home at (1, 2) can use A at (1, 1) or B at (1, 2). Which does it choose?",
      "options": [
        "A",
        "B",
        "Either is equally close"
      ],
      "correctAnswer": 1,
      "explanation": "B is at the same address. Its distance is zero."
    },
    {
      "id": "k-means-1",
      "type": "multiple-choice",
      "question": "A home at (2, 2) is equally close to B and C. Which center gets it under our rule?",
      "options": [
        "B",
        "C",
        "Both"
      ],
      "correctAnswer": 0,
      "explanation": "We take the first tied center in alphabetical order. Each home belongs to one group."
    },
    {
      "id": "k-means-2",
      "type": "multiple-choice",
      "question": "The horizontal coordinates of six homes add up to 21. Where should their center sit horizontally?",
      "options": [
        "21",
        "6",
        "3.5"
      ],
      "correctAnswer": 2,
      "explanation": "Divide the sum by the number of homes. The result is 21 ÷ 6 = 3.5."
    },
    {
      "id": "k-means-3",
      "type": "multiple-choice",
      "question": "During the move to the means, what stays fixed?",
      "options": [
        "The centers",
        "The assignments",
        "The total score"
      ],
      "correctAnswer": 1,
      "explanation": "Keep each group together while finding its mean. Only then reconsider the assignments."
    },
    {
      "id": "k-means-4",
      "type": "multiple-choice",
      "question": "A home is 3 km from its pickup point. How much does it add to inertia?",
      "options": [
        "3 km",
        "6 km²",
        "9 km²"
      ],
      "correctAnswer": 2,
      "explanation": "Its contribution is 3 × 3 = 9 km²."
    },
    {
      "id": "k-means-5",
      "type": "multiple-choice",
      "question": "A run settles at 75.17. A second run with the same k settles at 40.05. What can we conclude?",
      "options": [
        "The second plan has lower inertia",
        "The second plan is the best possible plan",
        "The first run needs more groups"
      ],
      "correctAnswer": 0,
      "explanation": "A lower score wins this comparison. A different start might do even better."
    },
    {
      "id": "k-means-6",
      "type": "multiple-choice",
      "question": "The mean silhouette is highest with four sites. One serves a single home. Every site must serve at least three homes. What follows?",
      "options": [
        "Open four sites because silhouette is highest",
        "Reject this four-site assignment",
        "The household must be a data error"
      ],
      "correctAnswer": 1,
      "explanation": "The assignment fails the minimum size rule. Another arrangement might be feasible."
    },
    {
      "id": "k-means-7",
      "type": "multiple-choice",
      "question": "Only the horizontal coordinate changes from kilometres to metres. What happens to its squared contribution?",
      "options": [
        "It stays the same",
        "It grows by 1,000",
        "It grows by 1,000,000"
      ],
      "correctAnswer": 2,
      "explanation": "Each horizontal gap is multiplied by 1,000. Squaring multiplies its contribution by 1,000,000."
    },
    {
      "id": "k-means-8",
      "type": "multiple-choice",
      "question": "A home has a mean distance of 2 km to its own group and 5 km to the nearest other group. What is its silhouette?",
      "options": [
        "0.6",
        "0.4",
        "1.5"
      ],
      "correctAnswer": 0,
      "explanation": "Subtract 2 from 5, then divide by the larger distance, 5."
    },
    {
      "id": "k-means-9",
      "type": "multiple-choice",
      "question": "A centroid lies in a river. What should the company check next?",
      "options": [
        "Whether the sum of squared distances is zero",
        "Whether another run gives the same group numbers",
        "Which available sites give reasonable travel distances"
      ],
      "correctAnswer": 2,
      "explanation": "The mean solves a geometric problem. The company still needs a usable building and routes that people can walk."
    }
  ],
  "passingScore": 70,
  "feedbackOnPass": "Try a different starting point on the map.",
  "feedbackOnFail": "Repeat the first round and watch which homes change groups."
}
\`\`\`

## Summary

Choose how many pickup points to try. Assign homes to the nearest point, move each point to its group’s mean and repeat. Compare several starts. Before choosing a plan, check the cost of an extra stop and which families benefit.

## Glossary

- **Cluster**. Homes assigned to the same pickup point.
- **Centroid**. The mean position of a group.
- **Inertia**. The sum of squared distances to assigned centers.
- **Initialization**. The starting positions of the centers.
- **Silhouette**. A comparison of distances within a group and to the nearest other group on average.

## References

[Scikit-learn guide to K-means](https://scikit-learn.org/stable/modules/clustering.html#k-means) · [KMeans parameters](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) · [Silhouette score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)

## Related Concepts

Try the same points with [DBSCAN](/topic/dbscan-article) and [hierarchical clustering](/topic/hierarchical-clustering-article) in the [comparison playground](/compare). Which groups still appear?
`;export{e as default};
