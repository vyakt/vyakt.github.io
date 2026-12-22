const e=`---
id: intro-to-data-article
title: "From Real-World Data to Machine Learning"
heroImage: /images/lessons/rows.svg
description: Pick a customer, a purchase or a factory batch. Follow one row through encoding and scaling until you can plot it as a point.
searchDescription: "Follow a spreadsheet row from raw customer data to a point on a graph. Encode categories, scale features and explore how a model sees the result."
duration: 25
difficulty: beginner
authors:
  - name: Arun Ayyar
    github: oldmonkABA
date: 2024-01-15
tags:
  - machine-learning
  - data-preprocessing
  - feature-engineering
timeline:
  - year: 1979
    title: An electronic worksheet
    description: VisiCalc
  - year: 2005
    title: A common CSV format
    description: RFC 4180
---

# From Real-World Data to Machine Learning

## Evolution

### 1979: An electronic worksheet

VisiCalc brought an interactive spreadsheet to the Apple II. Changing one input could recalculate dependent cells. A column of numbers became something people could experiment with.

### 2005: A common CSV format

RFC 4180 documented how to handle fields, quotation marks, commas and line breaks. A comma inside a quoted name is part of the value. Splitting every line at every comma can silently shift a whole row.

[RFC 4180](https://www.rfc-editor.org/rfc/rfc4180)

## Intuition

\`\`\`learninglab
{"kind":"spreadsheet"}
\`\`\`

### 1. Industry data

Start with **Banking & Credit**. Look at C001. Each cell tells you something about the same person. This customer is 28, earns 45,000 and works as an engineer.

What would you like to predict? Suppose the bank wants to estimate a risk category. The last column contains the answer for each example. We call that answer the **label**. We’ll use age and income as the two **features** for our first graph.

Keep the customer ID so you can find the person again. If we used the ID as a measurement, C001 would look closer to C002 than to C010 just because of the order in which the bank issued those IDs.

### 2. Data encoding

Open **Data Encoding**. The two tables show different operations.

The first table gives each job a code. Engineer gets 0, Manager gets 1 and Student gets 2. Subtract those codes and you’ll see the problem. Is a student really twice as far from an engineer as a manager is?

Try the question “Is this customer an engineer?” C001 and C009 get 1. Everyone else gets 0. Repeat this for each job and you have **one-hot encoding**.

The second table rescales income. The sample uses 25,000 as the lower end of the axis and 120,000 as the upper end. An income of 45,000 lands about 21% of the way across that range.

### 3. Feature space

Select **Feature Space**. Find C001 in the original table and read across to the encoded table. Age becomes 0.16. Income becomes about 0.21.

Start in the bottom left of the graph. Move right to 0.16. Move up to 0.21. The point where the guides meet represents C001. Every other customer gets a point by the same rule.

Click C002. Which coordinates changed? Now switch the vertical axis to Credit Score. The customer is the same person. You’ve changed what the height of the dot means.

For a different view, choose Employment as the vertical feature and Engineer as the category. You’ll see two bands. The top band contains engineers. The bottom band contains everyone else.

### 4. ML algorithms

Open **ML Algorithms**. The question you ask determines what you do with these rows.

- **Classification** predicts a category. Which risk group fits a customer?
- **Regression** predicts a number. How much might a customer borrow?
- **Clustering** looks for groups of customers with similar features. You can do this without the risk labels.

Try **Manufacturing**. A row now describes a batch. Temperature and pressure take the place of age and income. You can follow exactly the same steps.

## Mathematics

\`\`\`learninglab
{"kind":"coordinates"}
\`\`\`

### Where did the coordinates come from?

Choose **Banking & Credit** and select C001. Check that the axes show age and income, with scaling turned on.

Age runs from 20 to 70 in this example. That gives us a span of 50 years. C001 is 8 years above the lower end. Divide 8 by 50 to get the horizontal coordinate.

$$x_1=\\frac{28-20}{70-20}=0.16$$

Income runs from 25,000 to 120,000. C001 earns 20,000 above the lower end. The full span is 95,000.

$$x_2=\\frac{45000-25000}{120000-25000}\\approx 0.2105$$

Both calculations follow the same rule. Subtract the lower bound and divide by the span.

$$u=\\frac{v-a}{b-a}$$

If the whole column is constant, its observed span is zero. The demo maps a constant column with no reference range to zero.

### What goes into the algorithm?

Put the two numbers next to each other. That pair is C001’s **feature vector**. Stack the first three customers’ vectors to get a **feature matrix**.

$$X\\approx\\begin{bmatrix}0.16&0.2105\\\\0.50&0.6316\\\\0.06&0.0316\\end{bmatrix}$$

The graph shows the same information as this matrix. A model can work directly with the numbers. For classification, we also supply the three risk labels in the same row order.

$$\\mathbf{y}=\\begin{bmatrix}\\text{Low}\\\\\\text{Low}\\\\\\text{Medium}\\end{bmatrix}$$

The vertical coordinate is the second feature. The label is separate. Add credit score and each customer gets a third coordinate. The graph can still show any two columns at a time.

### Trace an unfamiliar row through the same axes

Suppose a new file contains an engineer earning 72,500. Subtract the training minimum of 25,000 and divide by the original range of 95,000. The income coordinate is 0.5.

Set the engineer indicator to one and the other known job indicators to zero. The model uses the same column order it saw in training. Swapping two columns would silently change the meaning of these coordinates.

The picture shows two selected coordinates. The row can have many more. Changing which two appear on the axes changes the view of a point. It leaves the other features available to a model trained on the full table.

## In Practice

### Try your own table

Choose **Open CSV or Excel**. Put a unique column name in each cell of the first row. Put one example in every following row. The demo reads the first sheet of an .xlsx workbook or a CSV, up to 2,000 rows, 60 columns and 2 MB.

Choose the two measurements you want to plot in Feature Space. For an uploaded sheet, the smallest and largest observed values set the range. The demo fills blanks in numerical columns with the median. If a column contains text, you can choose a category to turn into a 0 or 1 feature.

### Before training a model

The five industry examples use fixed reference ranges so you can repeat the calculations by hand. With your own data, split off the test rows first. Learn any missing-value replacements, category lists and scaling limits from the training rows. Apply those same rules to future examples.

Think about when the prediction happens. If you want to predict how much a customer will borrow, remove Loan Amount from the inputs. A model that can read the answer has little reason to learn anything else.

### Test the next spreadsheet

Make a second file with reordered headers, a blank income and a new occupation. Match columns by name. Record which values need a fallback. For a real prediction, keep the training ranges and category dictionary fixed across files.

## Implementation

### Recreate the banking example

The code includes the same ten rows as the banking spreadsheet. You can also download the sample and read it in a notebook with \`pd.read_csv("Banking & Credit.csv")\`. For an Excel workbook, use \`pd.read_excel("customers.xlsx")\`.

\`\`\`python
from io import StringIO
import pandas as pd

csv = """Customer ID,Age,Income,Credit Score,Employment,Loan Amount,Default Risk
C001,28,45000,720,Engineer,15000,Low
C002,45,85000,780,Manager,35000,Low
C003,23,28000,650,Student,8000,Medium
C004,52,120000,820,Director,50000,Low
C005,35,55000,680,Teacher,20000,Medium
C006,29,32000,590,Freelancer,12000,High
C007,41,75000,740,Analyst,25000,Low
C008,26,38000,610,Sales,10000,High
C009,48,95000,790,Engineer,40000,Low
C010,33,48000,700,Nurse,18000,Medium"""
customers = pd.read_csv(StringIO(csv)).set_index("Customer ID")
jobs = pd.get_dummies(customers["Employment"], dtype=int)
print(jobs[["Engineer", "Manager"]].head())

X = customers[["Age", "Income"]].copy()
X["Age"] = (X["Age"] - 20) / (70 - 20)
X["Income"] = (X["Income"] - 25000) / (120000 - 25000)
y = customers["Default Risk"]

print(X.round(4))
print("C001:", X.loc["C001"].round(4).tolist(), y.loc["C001"])
print("Two features:", X.shape)
print("With job indicators:", X.join(jobs).shape)
\`\`\`

Compare the first printed point with C001 in the graph. The last line adds one column per job. The number of customers stays the same.

## Test Yourself

\`\`\`quiz
{
  "id":"industry-rows",
  "title":"From a record to a point",
  "description":"Use the banking example with age and income as features.",
  "passingScore":65,
  "feedbackOnPass":"Try a different industry and follow one record.",
  "feedbackOnFail":"Compare the original and encoded tables in Feature Space.",
  "questions":[
    {"id":"position","type":"multiple-choice","question":"C002 is 45. The age axis spans 20 to 70. What is the horizontal coordinate?","options":["0.45","0.50","0.70"],"correctAnswer":1,"explanation":"The scaled age is (45 − 20) ÷ 50 = 0.50."},
    {"id":"category","type":"multiple-choice","question":"What does a 1 in the Engineer indicator mean?","options":["The customer is an engineer","The job ranks first","The customer has one job"],"correctAnswer":0,"explanation":"A binary indicator records whether a category applies."},
    {"id":"features","type":"multiple-choice","question":"If you plot income against age and predict a risk category, what does the colour represent?","options":["Income","Age","Risk category"],"correctAnswer":2,"explanation":"The two measurements set the position. The colour shows the label."},
    {"id":"groups","type":"multiple-choice","question":"You want to discover groups of similar customers without risk labels. Which task fits?","options":["Classification","Clustering","Regression"],"correctAnswer":1,"explanation":"Clustering uses similarities between examples to find groups."}
  ]
}
\`\`\`

## Summary

Each row describes one example. Each numerical feature supplies a coordinate. A graph lets you see two coordinates at a time. The model can use the whole feature vector.

## Glossary

- **Feature** — one input to the model.
- **Label** — the answer associated with an example.
- **Encoding** — representing categories as numbers.
- **Scaling** — changing the numerical range of a measurement.
- **Feature space** — a coordinate system with one axis per feature.

## References

[Reading CSV files with pandas](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html) · [Preprocessing data in scikit-learn](https://scikit-learn.org/stable/modules/preprocessing.html)

## Related Concepts

Take your own spreadsheet through the [ML Lab](/ml-lab). Use [vectors](/topic/vectors-matrices-article) to represent each row and [KNN](/topic/knn-article) to predict from nearby rows.

Before fitting a model, [inspect unusual rows](/topic/eda-article) and decide how to [handle missing measurements](/topic/imputation-article).
`;export{e as default};
