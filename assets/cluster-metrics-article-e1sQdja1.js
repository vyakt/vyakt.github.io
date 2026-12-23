const e=`---
id: cluster-metrics-article
title: "Metrics: Clustering"
description: "A courier has six pickups along one road. Which depot should serve the stop near the boundary?"
searchDescription: "Move a pickup between courier zones. Calculate silhouette and Davies–Bouldin from distances, then use the adjusted Rand index to compare reference assignments."
heroImage: /images/lessons/cluster-metrics.svg
duration: 25
difficulty: intermediate
tags:
  - machine-learning
  - model-evaluation
timeline:
  - year: 1974
    title: A variance ratio for clusters
    description: Tadeusz Caliński and Jerzy Harabasz
  - year: 1987
    title: Silhouettes
    description: Peter Rousseeuw
---

# Metrics: Clustering

## Prerequisites

You need a mean and the distance between two numbers. We will use kilometres along a straight road.

## Evolution

### 1974: A variance ratio for clusters

The authors used a ratio of between-group to within-group variation to evaluate partitions. A single score made different candidate cluster counts easier to compare.

### 1987: Silhouettes

Silhouette plots compared each observation with its own cluster and its nearest alternative. This made it possible to inspect poor individual assignments as well as the overall average.

## Intuition

### Introduction

A courier operates two vans along a nine-kilometre road. One starts at the west end and one at the east end. Each morning the dispatcher divides the pickups into two groups so that each van can take a short route.

Today the pickup list contains six stops. The numbers give the distance from the west end.

| Pickup | A | B | C | D | E | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kilometre | 0 | 1 | 3 | 7 | 8 | 9 |
| Proposed zone | West | West | West | East | East | East |

The dispatcher can see two groups of stops. There is no answer sheet giving the correct van for each pickup. How can we check the proposed grouping before sending either van?

### Cluster membership

Select **C** and keep it in West. The arcs join C to all the other stops. Follow the two short arcs to A and B. The distances are three and two kilometres.

Now look east. The distances from C to D, E and F are four, five and six kilometres. C seems to have more in common with its neighbours in West.

\`\`\`learninglab
{"kind": "evaluation", "scene": "pickups", "mode": "neighbors", "title": "Distances within and between clusters", "reading": "With C at kilometre 3 in West, its mean distance to A and B is 2.5 km. Its mean distance to East is 5 km. Assign C to East at the same location and these means exchange places."}
\`\`\`

Select **C in East**. We have changed the assignment without moving the customer. The neighbours that used to be nearby now belong to the other van. The dispatcher wants a way to flag assignments like this.

Return C to West and move it to kilometre five. Now the neighbouring stops have stayed put but the location has changed. You can change the grouping and the geography separately.

## Mathematics

### Mean distances

Return C to kilometre three in West. Its distances to its own neighbours are three and two. We leave out the distance from C to itself. Including that zero would make small groups look particularly close.

Write $a$ for the average distance from C to the other members of its own group.

$$a=\\frac{|3-0|+|3-1|}{2}=2.5$$

Write $b$ for the average distance to the closest alternative group. Here there is only one alternative.

$$b=\\frac{|3-7|+|3-8|+|3-9|}{3}=5$$

With several other groups, calculate the mean distance to each group separately and keep the smallest mean. A single nearby pickup from a distant group need not make that group a good alternative.

### Silhouette score

The difference $b-a$ is positive when the pickup is closer to its own neighbours on average. Measured in kilometres the difference is 2.5. Measured in metres it would be 2,500. We want the judgement to survive a change of units.

Divide by the larger of the two distances. The **silhouette** of C becomes

$$s_C=\\frac{b-a}{\\max(a,b)}=\\frac{5-2.5}{5}=0.5.$$

Select C in East at the same location. Now $a=5$ and $b=2.5$. The denominator stays at five and the score becomes $-0.5$.

A value near one means the alternative group is much farther away. A value near zero means the means are similar. A negative value invites a closer look at the assignment.

For a pickup alone in its group, there are no peers to average. The usual convention assigns it a silhouette of zero. The score for the whole partition requires at least two groups and fewer groups than pickups.

### Mean silhouette score

Repeat the calculation with each pickup as the starting point. When C is at kilometre three in West, the scores look like this.

| Pickup | A | B | C | D | E | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Silhouette | 0.750 | 0.786 | 0.500 | 0.735 | 0.850 | 0.804 |

Use the unrounded values and divide their sum by six. The mean silhouette is about 0.7376. With C assigned to East it falls to 0.5258.

The move changes the averages for A and B as well. They lose a neighbour. D, E and F gain one. Recalculate every pickup after a move, even when only one label changes.

### Davies–Bouldin score

The dispatcher could also describe each zone by a centre and a typical distance from that centre. Set C to kilometre three in West in the next view. The dashed marks show the centres.

\`\`\`learninglab
{"kind": "evaluation", "scene": "pickups", "mode": "spread", "title": "Cluster centres and scatter", "reading": "At kilometre 3 with C in West the centres are 4/3 and 8. The mean distances to those centres are 10/9 and 2/3. The Davies–Bouldin score is 0.2667."}
\`\`\`

The West centre is $(0+1+3)/3=4/3$. It does not have to be an actual pickup. Measure each West stop’s absolute distance to that centre. Their average is the group’s **scatter**.

$$S_W=\\frac{4/3+1/3+5/3}{3}=\\frac{10}{9}$$

The East centre is eight. Its scatter is $(1+0+1)/3=2/3$. The distance between centres is $8-4/3=20/3$.

The **Davies–Bouldin** comparison adds the two scatters and divides by the distance between centres. A smaller value indicates tighter groups relative to the gap between them.

$$D_{WE}=\\frac{S_W+S_E}{|\\mu_W-\\mu_E|}=\\frac{10/9+2/3}{20/3}\\approx0.2667$$

With two zones, both see the same comparison. With more zones, each zone keeps its largest ratio against another zone. The Davies–Bouldin score averages those worst ratios, giving each zone equal weight.

$$DB=\\frac{1}{K}\\sum_{i=1}^K\\max_{j\\ne i}\\frac{S_i+S_j}{\\lVert\\mu_i-\\mu_j\\rVert}$$

Here $K$ counts the zones and $\\mu_i$ is the centre of zone $i$. Inspect coincident centres separately. A zero distance between centres leaves the ratio without a meaningful denominator.

## In Practice

### Comparing partitions

Move C to kilometre four. Switch its assignment between West and East. Keep the road fixed while comparing the results.

| Assignment at kilometre four | Mean silhouette | Davies–Bouldin |
| --- | ---: | ---: |
| C in West | 0.6472 | 0.3509 |
| C in East | 0.6129 | 0.3077 |

The higher silhouette favours West. The lower Davies–Bouldin score favours East. The first calculation follows each pickup to its neighbours. The second reduces each zone to a centre and a scatter.

The dispatcher also knows the East van can take only three parcels. Assigning C to East creates a fourth pickup. That constraint can settle a question the geometry leaves open.

### Reference labels

Suppose the courier now receives the contractual service map. The reference puts A, B and C together, and D, E and F together. We have a new question. How closely does a proposed assignment follow the contract?

The software calls its groups zero and one. The contract calls them West and East. Swapping the names of two groups leaves the routes intact. Compare which pickups travel together instead.

\`\`\`learninglab
{"kind": "evaluation", "scene": "pickups", "mode": "pairs", "title": "Pairwise agreement", "reading": "The contract has six pairs together. With C in East the proposal has seven pairs together. Four pairs are together in both partitions. Five pairs change status."}
\`\`\`

Choose C in East. The pair AB travels together in both plans. AC used to travel together and now splits. CD used to travel separately and now shares a van.

Each of six pickups can pair with five others. Dividing by two removes duplicate orders such as AB and BA. We have 15 distinct pairs.

| Pair status | Together in proposal | Apart in proposal |
| --- | ---: | ---: |
| Together in contract | 4 | 2 |
| Apart in contract | 3 | 6 |

The plans agree on four pairs that travel together and six pairs that stay apart. The simple agreement rate, called the **Rand index**, is $10/15$.

### Adjusted Rand index

Even a random reassignment can put some of the same pairs together. Keep each plan’s group sizes fixed. Under random matching, a pair together in the contract has a $7/15$ chance of being together in the proposal.

The contract has six such pairs. The expected overlap is $6\\times7/15=2.8$. The observed overlap is four. The **adjusted Rand index** subtracts that expectation and scales the remainder using the mean of the two together-counts.

$$\\mathrm{ARI}=\\frac{4-2.8}{(6+7)/2-2.8}=\\frac{1.2}{3.7}\\approx0.3243$$

Choose C in West. Every pair agrees and ARI is one. An ARI near zero indicates agreement close to the chance baseline. A negative ARI indicates less agreement than that baseline.

Moving a pickup along the road while keeping both sets of labels fixed cannot change ARI. Changing a label can. The calculation uses no distances.

### Distance measures

On a straight road a kilometre is a reasonable measure of separation. Add a river with a single bridge and nearby addresses may be a long drive apart. A silhouette based on travel time may answer the dispatch question better.

The centre calculation needs coordinates and a meaningful centre. Curved routes, unequal densities or a poor choice of units can give a poor score to a useful grouping.

Inspect the route and the individual pickups before trusting a single average.

## Implementation

### Pairwise distances

Use a single coordinate for each pickup. A list of six single-coordinate rows gives the shape scikit-learn expects. We will build the distances by hand first.

\`\`\`python
from statistics import mean

road = [0, 1, 3, 7, 8, 9]
contract = [0, 0, 0, 1, 1, 1]
other = [0, 0, 1, 1, 1, 1]

def silhouette_at(i, xs, groups):
    same = [abs(x-xs[i]) for j, x in enumerate(xs)
            if i != j and groups[j] == groups[i]]
    if not same:
        return 0
    a = mean(same)
    b = min(mean(abs(x-xs[i]) for x, g in zip(xs, groups) if g == k)
            for k in set(groups) if k != groups[i])
    return (b-a)/max(a, b) if max(a, b) else 0

for groups in [contract, other]:
    print([round(silhouette_at(i, road, groups), 3) for i in range(6)])
\`\`\`

### Cluster scores in Python

Check the hand calculation for every pickup and every slider position. Look at the two rows for kilometre four.

\`\`\`python
from math import isclose
from sklearn.metrics import silhouette_score, davies_bouldin_score

for c in range(2, 7):
    xs = [0, 1, c, 7, 8, 9]
    X = [[x] for x in xs]
    for g in [contract, other]:
        hand = mean(silhouette_at(i, xs, g) for i in range(6))
        assert isclose(hand, silhouette_score(X, g))
        print(c, g[2], round(hand, 4), round(davies_bouldin_score(X, g), 4))
\`\`\`

### Pair counts and ARI

Generate the pairs once. The last check renames the two reference zones. No pickup switches companions.

\`\`\`python
from itertools import combinations
from sklearn.metrics import adjusted_rand_score

def together(labels):
    return {(i, j) for i, j in combinations(range(6), 2)
            if labels[i] == labels[j]}

a, b = together(contract), together(other)
expected = len(a)*len(b)/15
ari = (len(a & b)-expected)/((len(a)+len(b))/2-expected)
print(len(a), len(b), len(a & b), ari)
assert isclose(ari, adjusted_rand_score(contract, other))
assert adjusted_rand_score(contract, [1-x for x in contract]) == 1
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "cluster-metrics-quiz",
  "title": "Metrics: Clustering",
  "passingScore": 75,
  "questions": [
    {
      "id": "cluster-metrics-1",
      "type": "multiple-choice",
      "question": "Which stops enter C’s own-group mean when C is in West?",
      "options": [
        "A, B and C",
        "A and B",
        "D, E and F"
      ],
      "correctAnswer": 1,
      "explanation": "Exclude the pickup being scored."
    },
    {
      "id": "cluster-metrics-2",
      "type": "multiple-choice",
      "question": "What is C’s silhouette when a is 2.5 and b is 5?",
      "options": [
        "0.5",
        "2.5",
        "−0.5"
      ],
      "correctAnswer": 0,
      "explanation": "Divide the difference by the larger distance."
    },
    {
      "id": "cluster-metrics-3",
      "type": "multiple-choice",
      "question": "What does a negative silhouette suggest?",
      "options": [
        "The distance is negative",
        "The reference labels are wrong",
        "Another group is closer on average"
      ],
      "correctAnswer": 2,
      "explanation": "The mean distance to another group is smaller than the own-group mean."
    },
    {
      "id": "cluster-metrics-4",
      "type": "multiple-choice",
      "question": "Which direction usually indicates more compact and separated groups under Davies–Bouldin?",
      "options": [
        "Higher",
        "Lower",
        "Closer to one"
      ],
      "correctAnswer": 1,
      "explanation": "Scatter is in the numerator and separation in the denominator."
    },
    {
      "id": "cluster-metrics-5",
      "type": "multiple-choice",
      "question": "How many unordered pairs can we form from six pickups?",
      "options": [
        "15",
        "30",
        "6"
      ],
      "correctAnswer": 0,
      "explanation": "There are six choices followed by five, with each pair counted twice."
    },
    {
      "id": "cluster-metrics-6",
      "type": "multiple-choice",
      "question": "What happens to ARI if the group names swap everywhere in one plan?",
      "options": [
        "It changes sign",
        "It becomes zero",
        "It stays the same"
      ],
      "correctAnswer": 2,
      "explanation": "Pair membership survives a change of names."
    },
    {
      "id": "cluster-metrics-7",
      "type": "multiple-choice",
      "question": "Which score needs a second partition in this lesson?",
      "options": [
        "Silhouette",
        "ARI",
        "Davies–Bouldin"
      ],
      "correctAnswer": 1,
      "explanation": "ARI measures agreement with a second set of labels."
    },
    {
      "id": "cluster-metrics-8",
      "type": "multiple-choice",
      "question": "What changes when only C’s location changes?",
      "options": [
        "Distance-based scores can change",
        "ARI must change",
        "Group sizes must change"
      ],
      "correctAnswer": 0,
      "explanation": "The same pickup pairs remain together if the labels are unchanged."
    },
    {
      "id": "cluster-metrics-9",
      "type": "multiple-choice",
      "question": "Why might the dispatcher reject a lower Davies–Bouldin score?",
      "options": [
        "The score uses the contract",
        "A lower value always means a longer journey",
        "The van may lack capacity"
      ],
      "correctAnswer": 2,
      "explanation": "Geometry does not measure parcel capacity."
    }
  ]
}
\`\`\`

## Summary

A silhouette starts at one pickup and compares its neighbours. Davies–Bouldin starts at a zone centre and compares scatter with separation. ARI starts with pairs of pickups and compares two assignments.

Choose the question first. The contract, van capacity and road network may each have a bearing on the final route.

## Glossary

- **Partition** assigns each pickup to one group.
- **Silhouette** is a scaled comparison of two mean distances.
- **Centre** is the mean position of a group here.
- **Scatter** is the mean distance to that centre.
- **Davies–Bouldin score** averages the largest scatter-to-separation ratio of each group.
- **Adjusted Rand index** measures pair agreement after correcting for chance.

## References

- [Scikit-learn guide to clustering evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-evaluation)
- [Adjusted Rand score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html)

## Related Concepts

Compare the groups formed by [K-means](/topic/k-means-article) with the shapes that [DBSCAN](/topic/dbscan-article) can follow.
`;export{e as default};
