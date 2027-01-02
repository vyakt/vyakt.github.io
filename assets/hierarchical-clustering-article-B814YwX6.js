const e=`---
id: hierarchical-clustering-article
title: "Hierarchical Clustering"
description: Group holiday photos into moments, outings and days using the time between shots.
searchDescription: "Explore hierarchical clustering with twelve Goa photos. Drag a cut through a dendrogram and compare seven linkage methods."
heroImage: /images/lessons/hierarchical-clustering.svg
duration: 20
difficulty: intermediate
tags:
  - machine-learning
  - clustering
timeline:
  - year: 1958
    title: Grouping by similarity
    description: Sokal and Michener
  - year: 1963
    title: Minimum variance
    description: Joe Ward
---

# Hierarchical Clustering

## Prerequisites

[Vectors Matrices](/topic/vectors-matrices-article) · [K Means](/topic/k-means-article)

## Evolution

### 1958: Grouping by similarity

Average linkage measures separation using all pairs across two groups. This gave researchers a way to organize observations into nested groups.

### 1963: Minimum variance

Ward proposed choosing the merge that adds the least within-group squared error. This connects the tree of merges to the objective used by k-means.

## Intuition

### Introduction

You come home from a week in Goa with 800 photos. You want to pick the best shot of a fishing boat. Later, you want to share the whole morning at the beach. Your family wants to see everything you did on Friday.

How could your phone organize the same photos so you can browse at all three levels?

Take a dozen photos from the trip. The first two rows are from Friday. The last row is from Saturday.

![Goa, Friday and Saturday. Read each row from left to right, starting with the fishing boat.](/images/lessons/goa.webp)

### Distance matrix

Take just the Friday morning photos. Label the boat shots A and B and the palm shots C and D. They were taken at minutes 1, 2, 6 and 8 after 08:00. Start with a separate album for each shot.

How far apart are A and C? Subtract the earlier time from the later one. The gap is $6-1=5$ minutes. Put 5 in row A, column C. The reverse comparison gives the same answer. Repeat for each pair to build a **distance matrix**.

| Minutes | A | B | C | D |
| --- | --- | --- | --- | --- |
| A | 0 | 1 | 5 | 7 |
| B | 1 | 0 | 4 | 6 |
| C | 5 | 4 | 0 | 2 |
| D | 7 | 6 | 2 | 0 |

The zeros compare each photo with itself. Ignore them. Which two different photos are closest?

### Merging

Keep **Single** selected. Choose **Find minimum**, then **Merge pair**. Watch the two rows collapse into one. The first fork joins the same photos at a height of one minute.

\`\`\`learninglab
{"kind":"merge-walk"}
\`\`\`

Now AB is an album. How far is it from C? Photo A is five minutes away and B is four minutes away. Use the shorter gap. This rule is **single linkage**.

| Minutes | AB | C | D |
| --- | --- | --- | --- |
| AB | 0 | 4 | 6 |
| C | 4 | 0 | 2 |
| D | 6 | 2 | 0 |

Look for the smallest gap again. C and D are two minutes apart. Merge them. The remaining albums AB and CD have four cross-album gaps, 5, 7, 4 and 6. The smallest is 4. Draw the last fork there.

Switch to **Complete**. It uses the longest gap, so the last fork rises to 7. Try **Average**. The fork moves to $(5+7+4+6)/4=5.5$. Imagine cutting each tree at five minutes. Which rule has already joined the boat and palm photos?

This process of starting with individual observations and joining groups is **agglomerative clustering**. A divisive method starts with one group and splits it.

### The full album

Bring back all twelve photos. Can you still expect the boat photos to merge first?

Your phone knows when you took each photo. The church photos were taken just 20 seconds apart. That is the shortest gap in the collection, so the phone puts them together first.

The coconut photos come next, 30 seconds apart. Keep joining the closest groups and each pair of shots becomes a **moment**. Join the boat and palm moments and you have the morning outing. Join that outing with the evening one and you have Friday.

### Merge tree

Press **Play**. Watch the branches light up as the albums grow. Each fork records a merge. The height of the fork shows how far apart the groups were under the selected rule.

\`\`\`learninglab
{"kind":"hierarchy"}
\`\`\`

The tree is called a **dendrogram**. Drag the dashed line up. Photos joined below the line belong to the same album. Moving the line lets you browse the same tree at different levels.

### Linkage Methods

Choose **5 min** and watch the boat and palm photos. **Single** joins them because the closest shots are four minutes apart. **Complete** leaves them separate because the first and last shots are seven minutes apart.

The rule for measuring the distance between albums is called **linkage**. Change it in the menu and watch the branch heights move.

| Method | What determines the next merge? |
| --- | --- |
| Single | Closest pair of photos |
| Complete | Farthest pair |
| Average | Mean gap across all pairs |
| Weighted | Equal weight for the two branches at each merge |
| Centroid | Gap between mean photo times |
| Median | Gap between centers updated by taking midpoints |
| Ward | Smallest increase in squared error |

### Unequal groups

Select **Average**, tick **Hide 08:08** and choose **9 h 17 min**. Switch to **Weighted**. Look at Friday’s merge height.

The morning now has two boat shots and one palm shot. Average gives each photo an equal say. Weighted gives the boat and palm branches half each. The palm shot gets more influence, pulling the morning closer to the evening.

## Mathematics

### Distance

Here are twelve photos taken over two days in Goa. Use the time on the camera as the only measurement. Start with the boat and palm photos in the first row.

![Goa, Friday and Saturday. Read each row from left to right, starting with the fishing boat.](/images/lessons/goa.webp)

The boat photos were taken at 08:01 and 08:02. The palm photos followed at 08:06 and 08:08. Count minutes from 08:00.

![The last boat photo and the first palm photo are four minutes apart. The full sequence spans seven minutes.](/images/lessons/hierarchical-clustering-example.svg)

### Matrix updates

Label the shots A, B, C and D in time order. The entry in row $i$, column $j$ is $|t_i-t_j|$. Ignore the diagonal when searching for a minimum. A and B merge at minute gap 1. Replace their rows and columns with AB. Try each rule and check the new distance to C before the next merge.

\`\`\`learninglab
{"kind":"merge-walk"}
\`\`\`

The distances to C are 4, 5 and 4.5 minutes under single, complete and average linkage. The C to D gap stays at 2 in all three cases. That is why the second fork stays fixed.

### Linkage

The boat album contains minutes 1 and 2. The palm album contains minutes 6 and 8. Compare each boat photo with each palm photo.

| Boat | Palm at 6 | Palm at 8 |
| --- | --- | --- |
| Minute 1 | 5 min | 7 min |
| Minute 2 | 4 min | 6 min |

- **Single linkage** uses the shortest gap, 4 minutes.
- **Complete linkage** uses the longest gap, 7 minutes.
- **Average linkage** uses $(5+7+4+6)/4=5.5$ minutes.

A cut at five minutes accepts a merge at height 4. It leaves the groups separate at heights 5.5 and 7.

\`\`\`learninglab
{"kind":"linkage"}
\`\`\`

Move the last palm photo to minute 12. The nearest pair still sits at 2 and 6. The full span grows to 11 minutes. This chart measures the distance between the two fixed pairs.

### Weighted Linkage

Restore the palm shot to minute 8. The gaps from the first boat photo to the palm pair average $(5+7)/2=6$. From the second they average $(4+6)/2=5$. Giving the two branches equal weight gives $(6+5)/2=5.5$ minutes.

Now leave out the photo at minute 8. Here are the remaining Friday shots in minutes after 08:00.

| Album | Photo times |
| --- | --- |
| Boat | 1, 2 |
| Palm | 6 |
| Coconut | 510, 510.5 |
| Sunset | 610, 611.5 |

The evening photos average 560.5. Each comes after every morning shot, so the mean gap from the boat pair is $560.5-1.5=559$ minutes. From the palm shot it is $560.5-6=554.5$.

**Average** counts both boat photos. **Weighted** counts the boat pair as one branch.

$$d_{\\text{average}}=\\frac{2(559)+554.5}{3}=557.5$$

$$d_{\\text{weighted}}=\\frac{559+554.5}{2}=556.75$$

A cut at 557 minutes falls between them. That is why hiding a single photo can change Friday’s albums.

### Cluster Centers

**Centroid** uses the mean of every photo time in an album. The three morning photos have center $(1+2+6)/3=3$. The distance to the evening center is $560.5-3=557.5$ minutes.

**Median** takes the midpoint of the two child centers at each merge. The boat center is 1.5. Merging it with the palm shot gives $(1.5+6)/2=3.75$. The distance to the evening center is $560.5-3.75=556.75$ minutes.

The name can be misleading. The ordinary median of 1, 2 and 6 is 2. The center here depends on the order of merges.

These results match Average and Weighted because the morning and evening occupy separate stretches of a line. With locations on a map, the distance between centers can differ from the average distance between photos.

### Ward’s Method

Bring back the 08:08 photo. Suppose each album has a representative time. Use its mean and measure how far each photo falls from it. Square those differences and add them.

The boat mean is 1.5 and the palm mean is 7. Merging the pairs puts the new mean at 4.25. Each mean moves 2.75 minutes and represents two photos. The increase in squared error is $4(2.75)^2=30.25$ square minutes.

For groups of sizes $n_A$ and $n_B$ with means $c_A$ and $c_B$, the increase is

$$\\Delta=\\frac{n_A n_B}{n_A+n_B}\\lVert c_A-c_B\\rVert^2.$$

Ward’s method chooses the merge with the smallest increase. The demo follows SciPy and plots the height $h=\\sqrt{2\\Delta}$. For the boat and palm pairs this gives $\\sqrt{60.5}\\approx7.78$ minutes. The height accounts for group sizes, so it can exceed the full seven-minute span.

## In Practice

### Choosing a Cut

A Goa trip produced these six pairs of photos. Each row records one moment.

| Subject | First shot | Next shot |
| --- | --- | --- |
| Fri · Boat | 08:01 | 08:02 |
| Fri · Palm | 08:06 | 08:08 |
| Fri · Coconut | 16:30 | 16:30:30 |
| Fri · Sunset | 18:10 | 18:11:30 |
| Sat · Church | 09:00 | 09:00:20 |
| Sat · House | 09:14 | 09:14:40 |

With single linkage, a cut at two minutes gives six moments. A cut at two hours gives three outings. The gap from the last palm photo to the first coconut is over eight hours, so the morning and evening stay separate.

Raise the cut to twelve hours. Friday becomes one album. The overnight gap is nearly fifteen hours, so Saturday stays separate. The algorithm has no idea what midnight means. A late dinner and an early breakfast could land in the same album.

### Comparing Methods

With all twelve photos, Ward joins the morning and evening at a height of about 18 h 33 min. A twelve-hour cut leaves Friday split. The **Days** preset uses a height of 20 hours for Ward and 12 hours for the other methods. Use the slider to compare methods at a fixed height.

### Chaining

Imagine taking a photo every four minutes throughout Friday. At a five-minute cut, each shot connects to the next. Single linkage can now put the entire day in one album. This is **chaining**.

Choose complete linkage if every album must span at most five minutes. If the phone should also distinguish a beach from a market, add location or image features and decide how much each should count.

## Implementation

### Input Data

Build the tree from the camera times below. The first eight photos are from Friday. Add 24 hours to the Saturday times so they follow Friday on the same timeline.

| Subject | First shot | Next shot |
| --- | --- | --- |
| Fri · Boat | 08:01 | 08:02 |
| Fri · Palm | 08:06 | 08:08 |
| Fri · Coconut | 16:30 | 16:30:30 |
| Fri · Sunset | 18:10 | 18:11:30 |
| Sat · Church | 09:00 | 09:00:20 |
| Sat · House | 09:14 | 09:14:40 |

### Morning merges

Calculate the six gaps above the diagonal. SciPy takes these in row order. The third column of its merge record gives the height of each fork.

\`\`\`python
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform

gaps = pdist(np.array([1, 2, 6, 8])[:, None])
print(squareform(gaps))
for rule in ["single", "complete", "average"]:
    print(rule, linkage(gaps, method=rule)[:, 2])
\`\`\`

The first two heights are 1 and 2. Check that the final heights are 4, 7 and 5.5 before adding the remaining shots.

### SciPy

\`\`\`python
from scipy.cluster.hierarchy import linkage, fcluster

times = [
    "08:01:00", "08:02:00", "08:06:00", "08:08:00",
    "16:30:00", "16:30:30", "18:10:00", "18:11:30",
    "09:00:00", "09:00:20", "09:14:00", "09:14:40",
]
photos = []
for i, stamp in enumerate(times):
    h, m, s = map(int, stamp.split(":"))
    day = 0 if i < 8 else 1
    photos.append([day * 86400 + h * 3600 + m * 60 + s])

methods = ("single", "complete", "average", "weighted",
           "centroid", "median", "ward")
for method in methods:
    tree = linkage(photos, method=method)
    for minutes in (2, 5, 120, 720, 1200):
        labels = fcluster(tree, 60 * minutes, criterion="distance")
        print(method, minutes, len(set(labels)), labels[:4])

# Hide the second palm shot and compare Friday's merge heights.
friday = photos[:3] + photos[4:8]
for method in ("average", "weighted", "centroid", "median"):
    tree = linkage(friday, method=method)
    print(method, "Friday merge in minutes", tree[-1, 2] / 60)
\`\`\`

In the first loop, read the last four labels on each line as the boat and palm assignments. At five minutes, single linkage gives all four the same label. Complete and average linkage keep the two pairs separate. The label numbers themselves can change between trees.

## Test Yourself

### Quiz

\`\`\`quiz
{
  "id": "hierarchical-clustering-review",
  "title": "Check your reasoning",
  "description": "Choose an answer and check the calculation.",
  "questions": [
    {
      "id": "morning-update",
      "type": "multiple-choice",
      "question": "Photos A, B, C and D are at minutes 1, 2, 6 and 8. After A and B merge, what is the single-linkage distance from AB to C?",
      "options": [
        "1 minute",
        "4 minutes",
        "5 minutes"
      ],
      "correctAnswer": 1,
      "explanation": "Compare C with both members. The smaller of 5 and 4 is 4. The old A to B gap is now inside the album."
    },
    {
      "id": "hierarchical-clustering-0",
      "type": "multiple-choice",
      "question": "Which photos merge first if the church shots are 20 seconds apart and every other gap is longer?",
      "options": [
        "The first photos taken",
        "The church photos",
        "The last photos taken"
      ],
      "correctAnswer": 1,
      "explanation": "The smallest time difference wins regardless of the date."
    },
    {
      "id": "hierarchical-clustering-1",
      "type": "multiple-choice",
      "question": "How many merges turn twelve individual photos into three albums?",
      "options": [
        "3",
        "6",
        "9"
      ],
      "correctAnswer": 2,
      "explanation": "Each merge removes one group. Subtract three from twelve."
    },
    {
      "id": "hierarchical-clustering-2",
      "type": "multiple-choice",
      "question": "Boat photos are at minutes 1 and 2. Palm photos are at 6 and 8. What is their single-linkage distance?",
      "options": [
        "4 minutes",
        "5.5 minutes",
        "7 minutes"
      ],
      "correctAnswer": 0,
      "explanation": "The closest photos are at 2 and 6."
    },
    {
      "id": "hierarchical-clustering-3",
      "type": "multiple-choice",
      "question": "The gaps between two groups are 4, 5, 6 and 7 minutes. Of single, complete and average linkage, which join them at a five-minute cut?",
      "options": [
        "All three",
        "Single only",
        "Single and average"
      ],
      "correctAnswer": 1,
      "explanation": "The minimum is 4, the average is 5.5 and the maximum is 7."
    },
    {
      "id": "hierarchical-clustering-4",
      "type": "multiple-choice",
      "question": "A photo arrives every four minutes for an hour. How many albums does single linkage make at a five-minute cut?",
      "options": [
        "One",
        "Twelve",
        "Fifteen"
      ],
      "correctAnswer": 0,
      "explanation": "Each consecutive gap is small enough to keep the chain going."
    },
    {
      "id": "hierarchical-clustering-5",
      "type": "multiple-choice",
      "question": "A pair of photos spans midnight but the shots are just a minute apart. Will a two-minute single-linkage cut separate the pair?",
      "options": [
        "Yes",
        "No"
      ],
      "correctAnswer": 1,
      "explanation": "Only elapsed time enters the calculation. The date boundary has no special role."
    },
    {
      "id": "hierarchical-clustering-weight",
      "type": "multiple-choice",
      "question": "A pair of boat photos merges with a single palm shot. Under weighted linkage, how much influence does the palm branch get in the next distance update?",
      "options": [
        "One third",
        "One half",
        "Two thirds"
      ],
      "correctAnswer": 1,
      "explanation": "Each child branch contributes half, even when one contains more photos."
    },
    {
      "id": "hierarchical-clustering-median",
      "type": "multiple-choice",
      "question": "Photos at minutes 1 and 2 merge before the photo at 6 joins. What center does median linkage use?",
      "options": [
        "2",
        "3",
        "3.75"
      ],
      "correctAnswer": 2,
      "explanation": "The first midpoint is 1.5. The midpoint of 1.5 and 6 is 3.75."
    },
    {
      "id": "hierarchical-clustering-ward",
      "type": "multiple-choice",
      "question": "Why can a Ward merge height exceed the whole time span of the photos?",
      "options": [
        "It also accounts for group sizes",
        "It always uses the longest gap",
        "It adds the overnight gap"
      ],
      "correctAnswer": 0,
      "explanation": "Ward measures how much squared error increases when the groups share a mean. The plotted height is the square root of twice that increase."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "Try another setting in the experiment.",
  "feedbackOnFail": "Review the explanations and try the experiment again."
}
\`\`\`

## Summary

The distance rule determines which groups merge. A cut through the resulting tree gives a partition. Read the branch heights to see how far apart the merged groups were.

## Glossary

- **Linkage**. The rule for measuring distance between groups.
- **Dendrogram**. A tree that records the order and heights of merges.
- **Agglomeration**. Growing larger groups by merging smaller ones.

## References

[SciPy linkage methods and merge heights](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html)

[Scikit-learn guide to Hierarchical Clustering](https://scikit-learn.org/stable/modules/clustering.html)

## Related Concepts

Compare the resulting groups with [K-means](/topic/k-means-article) in the [algorithm playground](/compare). Check the assignments with a [silhouette score](/topic/cluster-metrics-article).
`;export{e as default};
