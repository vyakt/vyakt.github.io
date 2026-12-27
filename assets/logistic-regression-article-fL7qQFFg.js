const e=`---
id: logistic-regression-article
title: "Logistic Regression: From Probability to Prediction"
heroImage: /images/lessons/odds.svg
description: How does a model estimate the probability of fraud, and when should a bank review a payment?
searchDescription: "Follow a payment from failed attempts to odds, a sigmoid probability and a review threshold. Fit logistic regression to the same records in Python."
duration: 40
difficulty: beginner
authors:
  - name: Arun Ayyar
    github: oldmonkABA
date: 2024-01-10
tags:
  - machine-learning
  - classification
  - probability
timeline:
  - year: 1838
    title: Logistic Function
    description: Introduction of the logistic curve for population growth
    authors:
      - Pierre François Verhulst
  - year: 1944
    title: The Logit
    description: Logistic curve applied to bioassay, and the word "logit" coined
    authors:
      - Joseph Berkson
  - year: 1958
    title: Modern Formulation
    description: Statistical framework for binary outcomes
    authors:
      - David Cox
    highlight: true
  - year: 1972
    title: Generalized Linear Models
    description: Places linear and logistic regression in one family
    authors:
      - Nelder
      - Wedderburn
  - year: 1978
    title: Conditional Logistic
    description: Extension for matched case-control studies
    authors:
      - Breslow
      - Day
  - year: 2004
    title: L1 Regularization
    description: Sparse logistic regression via LASSO penalty
    authors:
      - Andrew Ng
---

# Logistic Regression: From Probability to Prediction

## Prerequisites

[Linear Regression](/topic/linear-regression-article) · [Probability](/topic/probability-article)

## Evolution

### 1838: Logistic Function

The S-curve at the heart of logistic regression began as a model of population. Malthus had described populations that grow by the same percentage every year.

The Belgian statistician Adolphe Quetelet knew that this could not go on forever, and asked his pupil Pierre-François Verhulst to look into it.

Verhulst let growth slow down as the population $P$ approaches a ceiling $K$:

$$\\frac{dP}{dt} = r\\,P\\left(1 - \\frac{P}{K}\\right)$$

Write $p = P/K$ for the fraction of the ceiling reached. The solution is exactly the sigmoid, $p = 1/(1 + e^{-(a + rt)})$.

He published it in a short note in 1838, and in 1845 he named the curve *logistique*, without saying why.

#### Population Growth

Verhulst's work was forgotten. In 1920 Raymond Pearl and Lowell Reed, studying the population of the United States, arrived at the same curve on their own. They drew it through three censuses.

The figure compares the fitted curve with the recorded counts.

\`\`\`d3
{
  "width": 760,
  "height": 430,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst Y=[3.93,5.31,7.24,9.64,12.87,17.07,23.19,31.44,38.56,50.19,62.95,76.21,92.23,106.02,122.78,132.16,150.70,179.32,203.21,226.55,248.71,281.42,308.75,331.45],P=Y.map((v,i)=>[1790+10*i,v]);\\nconst s=svg(box,720,400),x=d3.scaleLinear([1780,2100],[50,692]),y=d3.scaleLinear([0,400],[345,15]),say=status(),c=row(),u=slider(c,'Last census used',1850,2010,20,1910);\\nfunction draw(){const L=u.v,h=(L-1790)/2,at=t=>Y[(t-1790)/10],a=at(1790),m=at(1790+h),z=at(L),den=a*z-m*m,K=(2*a*m*z-m*m*(a+z))/den;s.selectAll('*').remove();frame(s,x,y,'year','US population (millions)',8,5);s.selectAll('text').filter(function(){return /^[12],\\\\d{3}$/.test(this.textContent);}).each(function(){this.textContent=this.textContent.replace(',','');});\\n  const g=clipTo(s,x,y),r=Math.log(m/a)/h,k=-Math.log((K-m)/m/((K-a)/a))/h,A=(K-a)/a,f=t=>K/(1+A*Math.exp(-k*(t-1790))),T=d3.range(1790,2101,2),ln=q=>d3.line().x(t=>x(t)).y(t=>y(Math.min(q(t),900)))(T);\\n  g.append('path').attr('d',ln(t=>a*Math.exp(r*(t-1790)))).attr('fill','none').attr('stroke',soft).attr('stroke-width',2).attr('stroke-dasharray','6 5');\\n  g.append('line').attr('x1',x(1780)).attr('x2',x(2100)).attr('y1',y(K)).attr('y2',y(K)).attr('stroke',teal).attr('stroke-dasharray','2 5');\\n  g.append('path').attr('d',ln(f)).attr('fill','none').attr('stroke',teal).attr('stroke-width',3.5);\\n  P.forEach(([t,v])=>{const on=t===1790||t===1790+h||t===L;g.append('circle').attr('cx',x(t)).attr('cy',y(v)).attr('r',on?7:4.5).attr('fill',on?warm:t<=L?ink:'var(--background)').attr('stroke',on?warm:ink).attr('stroke-width',1.5);});\\n  u.o.text(L);say.text('A logistic curve through the three orange censuses levels off at '+K.toFixed(0)+' million. The 2020 census counted 331 million. The dashed line is growth with no limit.');}\\nu.i.on('input',draw);draw();\\n"
}
\`\`\`

Their fit up to 1910 looked excellent, and its ceiling was far too low. A curve can match the past closely and still be wrong about the limit. [sidenote: The chart solves for the curve through the first, middle and last census in your range, which is the three-point method they used. The census figures are later official ones, so the ceiling differs slightly from theirs.]

### 1944: The Logit

Meanwhile, biologists had a different question: at a given dose, what fraction of insects dies? In 1934 Chester Bliss named his tool the **probit**. It used the cumulative bell curve to turn a dose into a probability.

Joseph Berkson had earlier worked with Reed on S-curves in chemistry. In 1944 he proposed using the logistic curve in place of the bell curve, and called it the **logit**, by analogy with Bliss's word. The two curves are nearly the same shape:

\`\`\`d3
{
  "width": 760,
  "height": 380,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst s=svg(box,720,330),x=d3.scaleLinear([-6,6],[45,700]),y=d3.scaleLinear([0,1],[280,15]),say=status(),c=row(),k=slider(c,'Stretch the bell curve',1,2.4,.01,1),b=button(c,'Closest match',1);\\nconst erf=z=>{const t=1/(1+.3275911*Math.abs(z)),v=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-z*z);return z<0?-v:v;},Phi=z=>(1+erf(z/Math.SQRT2))/2,sig=z=>1/(1+Math.exp(-z)),T=d3.range(-6,6.01,.05);\\nfunction draw(){const v=k.v;s.selectAll('*').remove();frame(s,x,y,'z','probability',7,5);const p=(f,col,w,d)=>s.append('path').attr('d',d3.line().x(t=>x(t)).y(t=>y(f(t)))(T)).attr('fill','none').attr('stroke',col).attr('stroke-width',w).attr('stroke-dasharray',d);\\n  s.append('path').attr('d',d3.area().x(t=>x(t)).y0(t=>y(sig(t))).y1(t=>y(Phi(t/v)))(T)).attr('fill',warm).attr('fill-opacity',.2);p(sig,teal,4,null);p(t=>Phi(t/v),warm,2.5,'7 5');\\n  k.o.text(v.toFixed(2));const g=d3.max(T,t=>Math.abs(sig(t)-Phi(t/v)));say.text('Teal is the logistic curve, orange is the curve behind the probit. Their largest gap is '+(g*100).toFixed(1)+' percentage points.');}\\nk.i.on('input',draw);b.on('click',()=>{k.i.node().value=1.7;draw();});draw();\\n"
}
\`\`\`

So why argue? Supporters of the probit said it had a theory behind it: each insect has its own tolerance, and tolerances follow a bell curve. The logit was seen as a convenient stand-in.

But it was much easier to calculate by hand, and its log-odds have a direct meaning. The debate went on for decades.

### 1958: Modern Formulation

David Cox turned the idea into a general method. In *The Regression Analysis of Binary Sequences* he studied how the probability of a yes-or-no outcome depends on other variables.

The same approach now works for any mix of features, not only a dose.

In 1972 John Nelder and Robert Wedderburn showed that linear, logistic and several other regressions are members of one family, the **generalized linear models**, and can all be fitted by one procedure. By 1970, the word "logit" had caught up with "probit" in statistics journals. Afterwards it pulled far ahead.

#### Extensions

| Problem left over | What came next |
|---|---|
| Patients compared in matched pairs or groups | Conditional logistic regression, 1978 |
| Thousands of features, most of them useless | L1 penalty, analysed by Andrew Ng in 2004 |
| More than two classes | Softmax regression |
| Boundaries that are not straight | Kernels, trees and neural networks |

The last row has a twist. A neural network classifier usually ends in a logistic or softmax layer, so this model sits at the end of networks many times its size.

Related topics include [Entropy](/topic/entropy-article), where the loss comes from, or [Support Vector Machines](/topic/svm-article), a different answer to the same problem.

### 1972: Generalized Linear Models

Generalized linear models connected linear and logistic regression. The response distribution and link function determine how to interpret the linear score.

### 1978: Conditional Logistic

Conditional logistic regression compares alternatives within a group. This is useful for matched observations.

### 2004: L1 Regularization

An absolute-value penalty can give some coefficients a value of zero. This lets a logistic model select features as it trains.

## Intuition

### Introduction

A customer is trying to buy a gift card. The bank has seen three failed payment attempts on the same card in the last ten minutes.

Should the bank let the purchase through or hold it for review?

A payment analyst checks 100 past purchases whose outcomes are known. This simulated sample contains 20 payments at each attempt count.

| Earlier failures | Confirmed frauds | Fraud rate |
| --- | --- | --- |
| 0 | 2 of 20 | 10% |
| 1 | 5 of 20 | 25% |
| 2 | 10 of 20 | 50% |
| 3 | 15 of 20 | 75% |
| 4 | 18 of 20 | 90% |

### A Straight Line

The fraud rate rises with the number of failures. A straight line comes close to all five dots. What would it predict after **five** failed attempts?

\`\`\`learninglab
{"kind":"payment-fit"}
\`\`\`

The line reaches **113%**. Extending it by a single step has taken the estimate outside the range of possible probabilities.

### The Logistic Curve

The **Logistic curve** follows the same dots and flattens near 100%. At five failures it gives **96.4%**. That value is possible, though the bank has no observations at five failures to check it against.

At **three** failures the curve passes through **75%**. Why does it bend just enough to match every dot in this example?

### Odds

Among payments with two earlier failures, the analyst finds ten frauds and ten genuine purchases. The odds of fraud are **1 to 1**.

After three failures the split is fifteen to five, or **3 to 1**. After four it is eighteen to two, or **9 to 1**.

Each extra failure triples the odds in these deliberately simple records. The probability rises by 25 percentage points in the first step and only 15 in the next. A constant change in the log of the odds gives the S-shaped curve.

### The Decision

The gift card has an estimated fraud probability of 75%. At an 80% review cutoff, the bank clears it. At 70%, the bank holds it.

The model gives the same answer both times. The bank has changed how it acts on that answer.

## Mathematics

### The Payment

A bank recorded 20 payments at each of five failure counts, from zero to four. The numbers of confirmed frauds were 2, 5, 10, 15 and 18. The highlighted gift card follows three failures in ten minutes.

\`\`\`learninglab
{"kind":"payment-odds"}
\`\`\`

### From Odds to a Score

For the highlighted group, the estimated probability p is 15/20. The odds compare the number of frauds with the number of genuine payments.

$$\\frac{p}{1-p}=\\frac{0.75}{0.25}=3$$

The natural logarithm of the odds is the **logit**. Logistic regression makes this score a linear function of the inputs. With x earlier failures, the intercept is b and the weight is w.

$$z=\\log\\frac{p}{1-p}=b+wx$$

The odds triple with each step, so w = ln(3). At two failures the odds are even and the score is zero. This fixes b at −2 ln(3).

$$z=(x-2)\\log 3$$

### The Sigmoid

Exponentiating the score recovers the odds. Dividing those odds by one plus the odds gives the probability.

$$p=\\frac{e^z}{1+e^z}=\\frac{1}{1+e^{-z}}$$

At x = 3 the score is about 1.099. The odds are 3 to 1 and the probability is 3/4. This conversion is the **sigmoid**.

### Fitting the Curve

Real payment records rarely follow such a neat progression. How does a model choose the weights when no curve hits every dot?

A confirmed fraud gets label y = 1. A genuine purchase gets y = 0. The model assigns probability p to fraud and 1 − p to a genuine payment. The loss is the negative log of the probability assigned to the actual outcome.

$$\\ell(y,p)=-y\\log p-(1-y)\\log(1-p)$$

| Outcome at a 75% estimate | Probability assigned to the outcome | Loss |
| --- | --- | --- |
| Fraud | 0.75 | 0.288 |
| Genuine | 0.25 | 1.386 |

A confident mistake costs more. Minimising the average of these losses fits the model. This is binary cross-entropy, closely related to [entropy](/topic/entropy-article).

### Updating the Weight

For a payment with input x, the derivative of the loss with respect to w is (p − y)x. The average derivative across n payments is

$$\\frac{\\partial L}{\\partial w}=\\frac{1}{n}\\sum_{i=1}^{n}(p_i-y_i)x_i$$

At three failures, each of the 15 frauds contributes −0.75. Each of the five genuine payments contributes 2.25. Their sum is zero. The same cancellation happens in every group because the fitted probabilities equal the observed rates here.

Gradient descent subtracts a small multiple of the average derivative from the weight. The intercept follows the same rule with x replaced by 1.

### Multiple Features

A second input might record whether the payment comes from a new device. Each coefficient describes a change in log odds with the other inputs held fixed.

$$z=b+w_1 x_1+w_2 x_2$$

At a 50% cutoff, the boundary is the line where z = 0. At 80% it moves to z = ln(4). The fitted weights stay fixed.

## In Practice

### Review Cutoffs

The bank reviews a payment when the estimated probability reaches its cutoff. What changes for the gift card if the review team moves from 80% to 70%?

\`\`\`learninglab
{"kind":"payment-cutoff"}
\`\`\`

The group with three failed attempts now joins the queue. Among those 20 historical payments, the bank would catch 15 more frauds and delay five more genuine purchases.

A [confusion matrix](/topic/confusion-matrix-article) counts both consequences. A cutoff chosen on validation payments still needs a check on a fresh batch.

### Calibration

Half the payments in this teaching sample are frauds. The bank’s everyday traffic could have a much lower fraud rate. The analyst needs a representative sample before treating the displayed probabilities as real risks.

Among new payments scored near 75%, what fraction actually turn out to be frauds? A persistent gap suggests a calibration problem.

### Regularisation

A feature that separates every training payment perfectly can push the fitted weights ever higher. With many weak features the model can also [overfit](/topic/overfitting-article).

An L2 penalty discourages large weights. An L1 penalty can set some weights to zero. The penalty strength is another choice for validation.

### More Classes

A bank might need to choose between clearing, reviewing and declining a payment. A policy can apply two cutoffs to a fraud estimate. Learning three separate outcome labels is a different task, covered in [multiclass classification](/topic/multiclass-article).

## Implementation

### Payment Records

The code reconstructs the 100 labelled payments from the five counts. The straight line and the unpenalised logistic model see exactly the same rows. The gift card is a new query.

\`\`\`python
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

frauds = [2, 5, 10, 15, 18]
X = np.repeat(np.arange(5), 20).reshape(-1, 1)
y = np.array([int(i < n) for n in frauds for i in range(20)])

line = LinearRegression().fit(X, y)
model = LogisticRegression(C=float("inf"), tol=1e-10).fit(X, y)
print("Intercept and weight", model.intercept_, model.coef_[0])
for x in range(6):
    p = model.predict_proba([[x]])[0, 1]
    print(x, f"line {line.predict([[x]])[0]:.1%}, logistic {p:.1%}")

gift_card = model.predict_proba([[3]])[0, 1]
for cutoff in (0.80, 0.70):
    print(cutoff, "Review" if gift_card >= cutoff else "Clear")
\`\`\`

### Results

The fitted intercept is about −2.197 and the weight is 1.099. The straight line predicts 113% at five failures. The logistic model predicts 96.4%. The gift card stays at 75% for both cutoffs.

These calculations check the example. Training performance alone cannot tell the bank how many future frauds it will catch.

## Test Yourself

\`\`\`quiz
{
  "id": "logistic-regression-comprehensive",
  "title": "Payment review",
  "description": "Each answer includes a worked explanation.",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "The gift card has three prior failures and a 75% estimate. The bank reviews at 80% or above. What happens?",
      "options": [
        "Review",
        "Clear",
        "The model must be retrained"
      ],
      "correctAnswer": 1,
      "explanation": "The estimate is below the cutoff. A lower cutoff could change the decision."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "Each extra failure adds ln(3) to the score. What triples?",
      "options": [
        "Probability",
        "Odds",
        "Cutoff"
      ],
      "correctAnswer": 1,
      "explanation": "Exponentiating the score turns an increase of ln(3) into an odds multiplier of three."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "A genuine purchase receives a fraud probability of 0.75. What is its log loss?",
      "options": [
        "0.288",
        "1.386",
        "0.75"
      ],
      "correctAnswer": 1,
      "explanation": "The probability of the true outcome is 0.25. Its negative natural log is about 1.386."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "Which penalty can set a weak coefficient exactly to zero?",
      "options": [
        "L2",
        "L1",
        "A lower review cutoff"
      ],
      "correctAnswer": 1,
      "explanation": "The absolute-value penalty in L1 can give a zero coefficient."
    },
    {
      "id": "q5",
      "type": "multiple-choice",
      "question": "The bank lowers the cutoff from 80% to 70%. Which quantity stays fixed for a given payment?",
      "options": [
        "Its fitted probability",
        "The number of historical payments flagged",
        "The number of historical frauds caught"
      ],
      "correctAnswer": 0,
      "explanation": "The policy changes while the fitted weights stay fixed."
    },
    {
      "id": "odds-calculation",
      "type": "multiple-choice",
      "question": "The odds of fraud are 9 to 1. What probability does that imply?",
      "options": [
        "9%",
        "99%",
        "90%"
      ],
      "correctAnswer": 2,
      "explanation": "Fraud accounts for nine parts out of ten."
    }
  ],
  "passingScore": 66,
  "feedbackOnPass": "The examples in Mathematics show how the decisions change.",
  "feedbackOnFail": "The worked examples in Mathematics cover each step."
}
\`\`\`

## Summary

Logistic regression fits a linear score to the log odds. The sigmoid turns the score into a probability. A cutoff turns that probability into a decision.

## Glossary

- **Odds**. The probability of an event divided by the probability of its complement.
- **Logit**. The natural logarithm of the odds.

## References

### The Originals

- Cox, D. R. (1958). [The Regression Analysis of Binary Sequences](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x). *Journal of the Royal Statistical Society, Series B*, 20(2), 215-232.

- Berkson, J. (1944). [Application of the Logistic Function to Bio-Assay](https://doi.org/10.1080/01621459.1944.10500699). *Journal of the American Statistical Association*, 39(227), 357-365. The paper that introduced the word "logit".

- Bliss, C. I. (1934). [The Method of Probits](https://doi.org/10.1126/science.79.2037.38). *Science*, 79(2037), 38-39. The rival.

### What Came After

- Nelder, J. A., & Wedderburn, R. W. M. (1972). [Generalized Linear Models](https://doi.org/10.2307/2344614). *Journal of the Royal Statistical Society, Series A*, 135(3), 370-384.

- Breslow, N. E., Day, N. E., Halvorsen, K. T., Prentice, R. L., & Sabai, C. (1978). [Estimation of Multiple Relative Risk Functions in Matched Case-Control Studies](https://doi.org/10.1093/oxfordjournals.aje.a112623). *American Journal of Epidemiology*, 108(4), 299-307.

- Ng, A. Y. (2004). [Feature Selection, L1 vs. L2 Regularization, and Rotational Invariance (PDF)](https://ai.stanford.edu/~ang/papers/icml04-l1l2.pdf). *Proceedings of the 21st International Conference on Machine Learning*. Shows that with an L1 penalty, the data needed grows only with the logarithm of the number of useless features.

### The History

- Cramer, J. S. (2002). [The Origins of Logistic Regression (PDF)](https://papers.tinbergen.nl/02119.pdf). Tinbergen Institute Discussion Paper 2002-119. **Start here:** short, readable, and the main source for the timeline.

## Related Concepts

See the cost of each threshold in a [confusion matrix](/topic/confusion-matrix-article). Then [compare classifiers](/compare) to see how an [SVM](/topic/svm-article) places its boundary.
`;export{e as default};
