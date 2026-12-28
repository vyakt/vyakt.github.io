const e=`---
id: clustering-article
title: "Introduction to Clustering"
description: "How would you group a gallery of holiday photos? See what makes a group useful and how to choose a clustering method."
searchDescription: "Learn what clustering means, when to use it and how to choose among nine methods with examples from banking, defence and logistics."
heroImage: /images/lessons/hierarchical-clustering.svg
duration: 6
difficulty: beginner
tags:
  - machine-learning
  - clustering
---

# Introduction to Clustering

## Introduction

### What is a cluster?

You come back from Goa with a phone full of photos. You want to keep the best shot of the fishing boat and delete the nearly identical ones. Which photos would you put together?

![Photos from Goa in time order. The first two rows show Friday and the last row shows Saturday.](/images/lessons/goa.webp)

You probably picked the boat photos. Now suppose a friend asks for the pictures from Friday morning at the beach. Would you include the palm tree?

Both answers make sense. To pick the best shot, you grouped photos of the same subject. To share an outing, you grouped photos taken around the same time. The photos stayed the same. What counted as **similar** changed.

A **cluster** is a group of observations that belong together under some measure of similarity. **Clustering** is the process of finding such groups in data. It is a form of **unsupervised learning** because we give the algorithm observations without telling it which group each one belongs to.

Your phone records the time of every shot. That alone might be enough to find outings. To find similar shots of the boat taken on different days, the phone needs information about what appears in each picture. Choosing what to measure is the first step.

### When clustering helps

Each tab shows a decision an operations team has to make. Look for a pattern in the data before reading how the team uses it. All figures use illustrative data.

#### ATM cash replenishment

A bank manages 2,000 ATMs. Customers withdraw ₹14 lakh a week from each of the six machines shown here. Should the bank refill them all on the same day?

![Darker cells show larger withdrawals. Machines A to C peak early in the week. Machines D to F peak at the weekend.](/images/lessons/clustering-banking.svg)

Compare A and D. By Tuesday evening, customers have withdrawn ₹8 lakh from A and just ₹2 lakh from D. Their weekly totals hide that difference.

The bank can group ATMs by **when customers withdraw cash**. If the pattern repeats over several weeks, the team could test refilling the first group before Monday and the second before Saturday. It can track how often machines run out of cash and how many extra trips the crews make.

#### Fleet maintenance

A defence logistics unit runs workshops for a fleet of transport trucks. The purchasing team sends the same spare parts kit to every workshop. Why do some workshops keep requesting extra hoses while others need electrical connectors?

![Each row shows 100 repair orders. Cooling jobs dominate at workshops A to C. Electrical jobs dominate at D to F.](/images/lessons/clustering-defence.svg)

Workshop A recorded 65 cooling jobs for every 100 repairs. Workshop D recorded only 15. Comparing the **mix of repairs** lets the team group workshops of different sizes.

The team can check which parts each group actually used, then test different kits. It can measure success by counting how many repairs have to wait for parts.

#### Payment app incidents

After a payment app update, the support centre receives thousands of messages. Which reports should the team investigate together?

![Messages about paying twice form one group. Messages about a missing login code form another.](/images/lessons/clustering-support.svg)

The first and third customers use different words for the same problem. Grouping reports by meaning lets the payments team check for duplicate charges while the login team checks code delivery. Comparing each group’s size before and after the release can help the teams spot a surge.

#### Electricity demand

A power distributor wants to reduce demand during the evening peak. Each line shows a day of electricity use at one commercial site. Which sites should the team invite to a trial of lower prices after the peak?

![Demand peaks in the morning at three sites and in the evening at the other three.](/images/lessons/clustering-power.svg)

Group sites by the shape of their daily demand curves. The distributor can ask the evening group which loads it could move to later hours, then check whether peak demand falls during the trial.

#### Production defects

A manufacturer receives photos of scratched panels from several production lines. The quality team aligns the photos so that the same edge always appears on the left. Which panels might share a cause?

![A diagonal scratch recurs near the left edge of four panels. The other two have a horizontal scratch near the bottom.](/images/lessons/clustering-factory.svg)

Group scratches by position and direction. If most panels with the diagonal mark came from the same line, the team could inspect where the left edge touches that conveyor. It can track whether the mark recurs after an adjustment.

#### Parcel collection

A courier company wants to replace some doorstep deliveries with pickup points. Its network planning team has a budget for three sites in this neighbourhood. How should it divide the 17 addresses among them?

![The proposed groups serve six, six and five homes. The house at the top right has the longest trip.](/images/lessons/clustering-pickup.svg)

The company knows how many groups it wants. Grouping addresses by distance suggests where to look for partner shops. Before signing agreements, the team can compare the longest walk under each plan and check how many parcels each shop can handle.

#### Road inspections

A regional roads authority has a backlog of crash reports. The map shows 18 reports from one district. Which stretches should an inspection crew examine together?

![The reports form two groups of five downtown and a chain of seven around the bypass. A single report lies farther north.](/images/lessons/clustering-roads.svg)

Follow the bend on the bypass. Each report is close to the next, even though the ends are far apart. The authority can assign the whole bend to one crew and review the isolated report separately. Comparing risk per journey would also require traffic counts.

### When to use something else

Suppose the support team already has a list of departments and thousands of messages labelled with the correct department. The job is to route each new message to one of those departments. That is **classification**. Clustering could still help the team discover new issues within a department.

If you simply want every photo taken on Friday, filter by date. The phone already has the information needed to answer that question.

### Choosing a method

Start with what you expect a useful group to look like. Each link opens a worked example.

#### Groups around a center

Try [K-Means](/topic/k-means-article) when you know how many groups you want and each group can be represented by a center. The pickup points are an example.

Try [Mean Shift](/topic/mean-shift-article) when you want to find busy spots without fixing their number in advance. For a library van, you might know how far families can walk. That gives you a starting point for the size of the neighborhood to examine.

#### Groups within groups

Try [Hierarchical Clustering](/topic/hierarchical-clustering-article) when you want to browse the same data at different levels. A burst of photos belongs to an outing, and the outing belongs to a day.

#### Dense regions and isolated points

Try [DBSCAN](/topic/dbscan-article) when nearby observations form a chain and you want to leave isolated points unassigned. It works well when the same neighborhood radius makes sense across the map.

What if downtown reports are close together but reports on the bypass are farther apart? A radius large enough to follow the bypass might join two distinct downtown stretches.

Use [OPTICS](/topic/optics-article) to explore how the groups change across distance scales. Try [HDBSCAN](/topic/hdbscan-article) when you want the algorithm to select groups that persist across a range of scales.

#### Overlapping groups

Try [Gaussian Mixture Models](/topic/gaussian-mixtures-article) when different sources can produce similar readings. If a part came from one of two machines, the model can estimate how likely each machine was to have produced it.

Try [Fuzzy C-Means](/topic/fuzzy-c-means-article) when degrees of membership are useful. A shopper can be interested in both camping gear and kitchen tools. A membership score describes how closely the shopper resembles each group.

#### Groups connected by paths

Try [Spectral Clustering](/topic/spectral-clustering-article) when connections between neighbors reveal a shape that a center misses. Imagine two running tracks that share a center. Following links between nearby GPS readings can trace each loop.

### Checking the result

Go back to the photo gallery. A phone that groups all of Friday together makes it easy to share the day. It still leaves you searching for nearly identical boat shots.

Pick a few examples you understand well. Which ones should stay together? Which should be separate? Check the result against those examples, then change the settings slightly and see which groups survive. A clustering algorithm can divide even a smooth spread of points into groups. The real test is whether those groups help you do the job you started with.
`;export{e as default};
