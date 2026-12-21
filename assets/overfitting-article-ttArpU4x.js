const t=`---
id: overfitting-article
title: "Overfitting: Learning the Noise by Heart"
heroImage: /images/lessons/variance.svg
description: Fit a model twice on two samples. How much do its predictions change at the same input?
searchDescription: "Fit a nearest-neighbor model to noisy data. Change K and compare predictions on separate samples to see when a close training fit hurts validation performance."
duration: 45
difficulty: intermediate
estimatedReadTime: 45
authors:
  - name: Arun Ayyar
    github: oldmonkABA
    affiliation: Pratyaksha
date: 2026-12-13
tags:
  - machine-learning
  - overfitting
  - bias-variance
timeline:
  - year: 1953
    title: The Elephant
    description: Fermi turns down a theory with four free parameters
    authors:
      - Enrico Fermi
      - Freeman Dyson
  - year: 1971
    title: Counting What a Model Can Do
    description: When training error can be trusted, for a whole family of models
    authors:
      - Vladimir Vapnik
      - Alexey Chervonenkis
  - year: 1974
    title: AIC
    description: Puts a price on every extra parameter
    authors:
      - Hirotugu Akaike
  - year: 1989
    title: An Odd Second Descent
    description: Error peaks, then falls again, and few people notice
    authors:
      - F. Vallet
      - et al.
  - year: 1992
    title: The Bias/Variance Dilemma
    description: The two sources of error, explained for neural networks
    authors:
      - Stuart Geman
      - Elie Bienenstock
      - René Doursat
    highlight: true
  - year: 2016
    title: Networks Memorize Random Labels
    description: The usual explanations stop working
    authors:
      - Chiyuan Zhang
      - et al.
  - year: 2019
    title: Double Descent
    description: One curve for the classic story and the modern one
    authors:
      - Mikhail Belkin
      - et al.
---

# Overfitting: Learning the Noise by Heart

## Prerequisites

[Training and Test Data](/topic/training-test-data-article)

## Evolution

### 1953: The Elephant

People have distrusted complicated explanations for centuries.

The best-known rule, Occam's razor, carries the name of the 14th-century philosopher William of Ockham, although its modern versions have little to do with what he wrote.

Physicists have a sharper version. In the spring of 1953 Freeman Dyson showed Enrico Fermi some calculations that matched Fermi's measurements well. Fermi asked how many free parameters had gone into them.

Four, said Dyson. Fermi replied:

> "I remember my friend Johnny von Neumann used to say, with four parameters I can fit an elephant, and with five I can make him wiggle his trunk." (recalled by Dyson, 2004)

Dyson took the next bus home to tell his students the bad news. A good fit proves little if the model could have fitted anything.

### 1971: Counting What a Model Can Do

Vladimir Vapnik and Alexey Chervonenkis turned "could have fitted anything" into mathematics. Take a family of yes-or-no models and a set of $r$ points. In how many different ways can the family label them?

There are $2^r$ possible labelings.

They proved that only two things can happen. Either the family can produce *all* $2^r$ labelings for every $r$, or from some point on, the number grows only like a power of $r$.

In the second case the training error closes in on the true error for every model in the family at once. In the first case you have no such promise.

A straight line in the plane is of the second kind. It can separate three points in every possible way, but never four. That count of three is now called the **VC dimension**, after the authors.

### 1974: AIC

Hirotugu Akaike proposed something a working scientist could use. For each candidate model, compute

$$\\text{AIC} = -2\\log(\\text{maximum likelihood}) + 2 \\times (\\text{number of parameters})$$

and keep the model with the smallest value. The first term rewards fit. The second charges a fixed price for each parameter.

No test set is needed, though the price is only right for large samples and reasonable models. Mathematics shows where the 2 comes from.

### 1989: An Odd Second Descent

A model can start improving again after it has enough parameters to fit the training data exactly. Look for a second drop in the test error curve.

### 1992: The Bias/Variance Dilemma

When neural networks became popular in the 1980s, Stuart Geman, Elie Bienenstock and René Doursat asked what statistics had to say about them. Their answer was a trade-off between two kinds of error. In their words:

> "incorrect models lead to high bias, truly model-free inference suffers from high variance." (Geman, Bienenstock and Doursat, 1992)

Mathematics shows how these sources of error add up. The authors also questioned whether neural networks could handle difficult tasks with the small datasets available at the time.

### 2016: Networks Memorize Random Labels

#### 2016 and 2019: The Rules Bend

Modern networks have far more weights than training examples. By the classic picture they should fail.

In 2016 Chiyuan Zhang and colleagues gave the training images *random* labels, and the networks learned them anyway.

They clearly had room to memorize everything, yet with real labels the same networks did well on new images.

In 2019 Mikhail Belkin and colleagues offered a single picture covering both worlds. As a model grows, the error on new data falls, rises to a peak, and then **falls again**. They called it **double descent**. [sidenote: They were not the first to see it. Marco Loog and colleagues traced the shape back to a 1989 paper by Vallet and others, on a much simpler kind of model.]

\`\`\`d3
{
  "width": 760,
  "height": 345,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst N=[1,2,3,4,5,6,8,10,12,14,16,17,18,19,20,21,22,23,24,26,28,32,36,40,50,65,80,120,200,400,1000],T=[0.585,0.213,0.21,0.0748,0.0716,0.0606,0.0489,0.0409,0.031,0.0231,0.0147,0.00978,0.00554,0.00197,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09,1e-09],E=[0.591,0.238,0.242,0.115,0.12,0.117,0.126,0.135,0.148,0.166,0.184,0.201,0.215,0.245,0.297,0.286,0.259,0.241,0.229,0.212,0.201,0.187,0.178,0.173,0.165,0.158,0.155,0.151,0.149,0.148,0.147],X=[-0.937,-0.81,-0.722,-0.677,-0.57,-0.413,-0.399,-0.218,-0.12,-0.053,0.03,0.128,0.225,0.345,0.45,0.555,0.7,0.779,0.862,0.999],Y=[-0.748,-0.632,-1.146,-0.767,-0.929,-1.019,-1.706,-0.794,-0.384,-0.132,-0.364,0.248,0.357,0.64,1.306,0.743,0.8,0.905,0.244,-0.03],H=[[-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17,-0.17],[-1.11,-1.11,-1.11,-1.1,-1.1,-1.09,-1.09,-1.08,-1.07,-1.05,-1.04,-1.02,-1.01,-0.99,-0.97,-0.95,-0.93,-0.91,-0.89,-0.86,-0.84,-0.81,-0.78,-0.75,-0.72,-0.69,-0.66,-0.63,-0.6,-0.56,-0.53,-0.5,-0.46,-0.43,-0.39,-0.35,-0.32,-0.28,-0.25,-0.21,-0.17,-0.13,-0.1,-0.06,-0.02,0.01,0.05,0.08,0.12,0.15,0.19,0.22,0.26,0.29,0.32,0.35,0.38,0.41,0.44,0.47,0.49,0.52,0.54,0.57,0.59,0.61,0.63,0.65,0.67,0.68,0.7,0.71,0.72,0.73,0.74,0.75,0.76,0.76,0.77,0.77,0.77],[-1.12,-1.12,-1.12,-1.12,-1.11,-1.1,-1.1,-1.09,-1.08,-1.06,-1.05,-1.03,-1.02,-1.0,-0.98,-0.96,-0.94,-0.91,-0.89,-0.86,-0.84,-0.81,-0.78,-0.75,-0.72,-0.69,-0.66,-0.62,-0.59,-0.56,-0.52,-0.49,-0.45,-0.42,-0.38,-0.34,-0.31,-0.27,-0.23,-0.2,-0.16,-0.12,-0.09,-0.05,-0.01,0.02,0.06,0.09,0.13,0.16,0.2,0.23,0.26,0.29,0.33,0.36,0.39,0.41,0.44,0.47,0.49,0.52,0.54,0.56,0.59,0.61,0.62,0.64,0.66,0.67,0.69,0.7,0.71,0.72,0.73,0.74,0.75,0.75,0.75,0.76,0.76],[-0.62,-0.62,-0.63,-0.64,-0.66,-0.68,-0.71,-0.74,-0.78,-0.81,-0.85,-0.89,-0.93,-0.97,-1.01,-1.05,-1.08,-1.11,-1.14,-1.17,-1.18,-1.19,-1.2,-1.2,-1.19,-1.18,-1.15,-1.12,-1.08,-1.04,-0.99,-0.93,-0.86,-0.79,-0.71,-0.63,-0.54,-0.45,-0.36,-0.26,-0.17,-0.07,0.02,0.11,0.2,0.29,0.37,0.45,0.53,0.59,0.65,0.71,0.76,0.79,0.83,0.85,0.87,0.88,0.88,0.88,0.87,0.85,0.83,0.81,0.78,0.74,0.71,0.67,0.63,0.59,0.55,0.52,0.48,0.45,0.42,0.39,0.37,0.35,0.34,0.33,0.33],[-0.69,-0.7,-0.7,-0.71,-0.72,-0.74,-0.76,-0.78,-0.8,-0.83,-0.86,-0.89,-0.92,-0.95,-0.98,-1.0,-1.03,-1.06,-1.08,-1.1,-1.12,-1.13,-1.14,-1.14,-1.13,-1.12,-1.11,-1.09,-1.06,-1.02,-0.98,-0.93,-0.87,-0.81,-0.74,-0.67,-0.59,-0.5,-0.41,-0.32,-0.23,-0.13,-0.04,0.06,0.16,0.25,0.34,0.43,0.51,0.59,0.66,0.72,0.78,0.83,0.87,0.9,0.93,0.94,0.95,0.95,0.94,0.92,0.9,0.87,0.83,0.79,0.75,0.71,0.66,0.61,0.56,0.51,0.47,0.43,0.39,0.35,0.32,0.3,0.29,0.28,0.27],[-0.54,-0.55,-0.56,-0.58,-0.61,-0.65,-0.69,-0.73,-0.79,-0.84,-0.89,-0.94,-0.99,-1.04,-1.08,-1.12,-1.15,-1.18,-1.19,-1.2,-1.2,-1.2,-1.18,-1.16,-1.13,-1.1,-1.06,-1.01,-0.96,-0.91,-0.86,-0.8,-0.74,-0.68,-0.62,-0.56,-0.5,-0.43,-0.37,-0.3,-0.23,-0.16,-0.09,-0.01,0.06,0.14,0.22,0.3,0.38,0.46,0.54,0.61,0.69,0.76,0.82,0.88,0.93,0.97,1.0,1.03,1.04,1.04,1.03,1.01,0.97,0.93,0.88,0.82,0.76,0.69,0.62,0.55,0.48,0.41,0.35,0.29,0.25,0.21,0.18,0.16,0.15],[-0.76,-0.76,-0.76,-0.75,-0.75,-0.74,-0.74,-0.74,-0.75,-0.76,-0.78,-0.81,-0.85,-0.89,-0.94,-0.99,-1.04,-1.1,-1.15,-1.2,-1.24,-1.27,-1.28,-1.29,-1.28,-1.25,-1.22,-1.16,-1.1,-1.02,-0.94,-0.85,-0.76,-0.67,-0.58,-0.49,-0.4,-0.33,-0.25,-0.19,-0.13,-0.07,-0.02,0.03,0.07,0.12,0.18,0.23,0.29,0.35,0.42,0.5,0.57,0.65,0.73,0.8,0.88,0.94,1.0,1.04,1.08,1.1,1.1,1.09,1.07,1.03,0.98,0.92,0.84,0.76,0.68,0.59,0.5,0.41,0.33,0.26,0.2,0.15,0.11,0.09,0.08],[-0.64,-0.65,-0.67,-0.7,-0.73,-0.77,-0.8,-0.83,-0.85,-0.87,-0.87,-0.87,-0.87,-0.87,-0.87,-0.88,-0.91,-0.95,-1.0,-1.06,-1.13,-1.2,-1.27,-1.32,-1.35,-1.36,-1.35,-1.3,-1.22,-1.12,-1.0,-0.87,-0.74,-0.61,-0.49,-0.39,-0.31,-0.25,-0.2,-0.18,-0.16,-0.14,-0.13,-0.1,-0.06,0.0,0.08,0.17,0.28,0.4,0.51,0.62,0.73,0.81,0.88,0.93,0.96,0.97,0.97,0.96,0.95,0.94,0.93,0.92,0.92,0.92,0.91,0.9,0.88,0.84,0.79,0.71,0.62,0.52,0.41,0.3,0.19,0.1,0.02,-0.02,-0.04],[-0.62,-0.63,-0.65,-0.69,-0.74,-0.79,-0.83,-0.86,-0.88,-0.89,-0.88,-0.87,-0.85,-0.85,-0.85,-0.87,-0.9,-0.96,-1.03,-1.1,-1.18,-1.25,-1.3,-1.34,-1.35,-1.34,-1.29,-1.23,-1.15,-1.05,-0.94,-0.83,-0.72,-0.61,-0.52,-0.43,-0.35,-0.29,-0.23,-0.18,-0.14,-0.11,-0.08,-0.04,-0.01,0.04,0.09,0.16,0.25,0.34,0.45,0.56,0.68,0.78,0.88,0.95,1.0,1.03,1.03,1.02,0.98,0.94,0.9,0.87,0.85,0.83,0.83,0.83,0.83,0.82,0.8,0.75,0.68,0.58,0.46,0.34,0.21,0.09,-0.0,-0.06,-0.08],[-0.84,-0.83,-0.78,-0.72,-0.65,-0.61,-0.6,-0.62,-0.68,-0.77,-0.87,-0.95,-1.0,-1.01,-0.99,-0.93,-0.87,-0.81,-0.78,-0.8,-0.87,-0.99,-1.13,-1.29,-1.42,-1.5,-1.53,-1.48,-1.37,-1.21,-1.02,-0.83,-0.66,-0.51,-0.41,-0.35,-0.32,-0.31,-0.29,-0.27,-0.23,-0.18,-0.1,-0.02,0.06,0.13,0.19,0.24,0.29,0.34,0.4,0.48,0.58,0.69,0.81,0.92,1.01,1.08,1.11,1.1,1.05,0.99,0.91,0.84,0.78,0.74,0.73,0.74,0.77,0.79,0.8,0.78,0.73,0.64,0.52,0.38,0.23,0.09,-0.02,-0.09,-0.12],[-0.87,-0.84,-0.78,-0.7,-0.62,-0.57,-0.58,-0.63,-0.72,-0.83,-0.91,-0.97,-0.97,-0.94,-0.89,-0.85,-0.83,-0.85,-0.91,-1.0,-1.11,-1.21,-1.3,-1.35,-1.37,-1.36,-1.33,-1.29,-1.22,-1.13,-1.02,-0.89,-0.73,-0.57,-0.42,-0.31,-0.24,-0.22,-0.24,-0.28,-0.31,-0.3,-0.24,-0.12,0.03,0.18,0.31,0.39,0.41,0.39,0.35,0.33,0.37,0.48,0.66,0.88,1.09,1.26,1.33,1.3,1.17,0.97,0.76,0.59,0.49,0.49,0.57,0.7,0.84,0.93,0.94,0.88,0.74,0.55,0.36,0.2,0.08,0.0,-0.03,-0.04,-0.04],[-0.88,-0.86,-0.78,-0.69,-0.61,-0.56,-0.57,-0.63,-0.73,-0.83,-0.92,-0.97,-0.97,-0.94,-0.88,-0.83,-0.82,-0.84,-0.92,-1.02,-1.14,-1.24,-1.32,-1.36,-1.37,-1.35,-1.31,-1.26,-1.2,-1.12,-1.02,-0.89,-0.73,-0.57,-0.42,-0.31,-0.24,-0.22,-0.24,-0.28,-0.31,-0.3,-0.24,-0.12,0.03,0.19,0.32,0.39,0.41,0.39,0.35,0.33,0.37,0.48,0.66,0.88,1.1,1.26,1.33,1.3,1.16,0.97,0.76,0.59,0.5,0.5,0.58,0.71,0.84,0.93,0.94,0.87,0.73,0.55,0.37,0.2,0.08,0.01,-0.03,-0.04,-0.04],[-0.98,-0.94,-0.82,-0.66,-0.53,-0.46,-0.48,-0.58,-0.73,-0.88,-0.98,-1.01,-0.98,-0.9,-0.81,-0.77,-0.78,-0.85,-0.96,-1.09,-1.21,-1.29,-1.34,-1.36,-1.37,-1.37,-1.36,-1.35,-1.31,-1.22,-1.09,-0.91,-0.71,-0.52,-0.37,-0.27,-0.23,-0.24,-0.28,-0.32,-0.32,-0.29,-0.2,-0.08,0.05,0.18,0.29,0.36,0.38,0.38,0.37,0.38,0.42,0.51,0.67,0.86,1.05,1.22,1.31,1.31,1.2,1.01,0.79,0.58,0.45,0.42,0.49,0.64,0.8,0.93,0.98,0.93,0.77,0.56,0.34,0.15,0.03,-0.03,-0.05,-0.04,-0.03],[-1.15,-1.08,-0.87,-0.62,-0.4,-0.31,-0.36,-0.53,-0.75,-0.95,-1.05,-1.06,-0.97,-0.86,-0.77,-0.74,-0.78,-0.86,-0.95,-1.02,-1.05,-1.09,-1.14,-1.25,-1.4,-1.59,-1.74,-1.81,-1.75,-1.57,-1.28,-0.95,-0.64,-0.41,-0.28,-0.23,-0.25,-0.29,-0.33,-0.33,-0.3,-0.24,-0.16,-0.07,0.03,0.14,0.24,0.33,0.39,0.42,0.42,0.41,0.42,0.49,0.63,0.83,1.05,1.24,1.34,1.33,1.21,1.0,0.76,0.56,0.45,0.45,0.54,0.69,0.84,0.94,0.95,0.88,0.73,0.55,0.36,0.2,0.08,0.01,-0.02,-0.04,-0.04],[-2.29,-1.99,-1.22,-0.29,0.42,0.65,0.37,-0.24,-0.88,-1.3,-1.37,-1.17,-0.91,-0.76,-0.82,-1.01,-1.13,-1.0,-0.54,0.12,0.7,0.91,0.53,-0.41,-1.68,-2.89,-3.7,-3.87,-3.44,-2.61,-1.7,-0.95,-0.52,-0.36,-0.37,-0.39,-0.34,-0.22,-0.12,-0.11,-0.2,-0.34,-0.42,-0.35,-0.12,0.21,0.51,0.65,0.59,0.36,0.11,-0.04,0.04,0.32,0.73,1.13,1.38,1.43,1.31,1.1,0.9,0.77,0.74,0.76,0.79,0.8,0.78,0.77,0.8,0.86,0.91,0.91,0.82,0.62,0.37,0.13,-0.04,-0.11,-0.1,-0.05,-0.03],[-2.29,-1.99,-1.22,-0.29,0.42,0.65,0.37,-0.24,-0.88,-1.3,-1.37,-1.17,-0.91,-0.76,-0.82,-1.01,-1.13,-1.0,-0.54,0.12,0.71,0.91,0.53,-0.41,-1.68,-2.89,-3.69,-3.87,-3.44,-2.61,-1.69,-0.95,-0.52,-0.37,-0.37,-0.39,-0.33,-0.22,-0.12,-0.11,-0.2,-0.34,-0.42,-0.35,-0.12,0.21,0.51,0.65,0.58,0.36,0.11,-0.03,0.04,0.32,0.73,1.13,1.38,1.43,1.31,1.1,0.9,0.78,0.74,0.76,0.79,0.79,0.78,0.77,0.8,0.86,0.91,0.91,0.82,0.62,0.37,0.13,-0.04,-0.11,-0.09,-0.05,-0.03],[-1.5,-1.35,-0.98,-0.51,-0.12,0.05,-0.06,-0.39,-0.8,-1.13,-1.26,-1.16,-0.95,-0.75,-0.7,-0.8,-0.94,-0.95,-0.71,-0.23,0.29,0.58,0.36,-0.44,-1.68,-2.98,-3.93,-4.24,-3.84,-2.94,-1.87,-0.98,-0.46,-0.29,-0.33,-0.38,-0.35,-0.23,-0.12,-0.1,-0.2,-0.34,-0.41,-0.33,-0.09,0.21,0.47,0.57,0.51,0.36,0.22,0.19,0.28,0.47,0.69,0.89,1.06,1.2,1.3,1.35,1.29,1.11,0.81,0.48,0.23,0.14,0.25,0.51,0.8,1.01,1.05,0.94,0.72,0.49,0.31,0.19,0.12,0.07,0.03,-0.01,-0.03],[-0.64,-0.67,-0.73,-0.75,-0.67,-0.54,-0.46,-0.52,-0.73,-1.0,-1.18,-1.16,-0.97,-0.75,-0.66,-0.75,-0.92,-0.96,-0.69,-0.13,0.48,0.79,0.5,-0.41,-1.68,-2.85,-3.51,-3.48,-2.87,-2.03,-1.3,-0.86,-0.71,-0.67,-0.59,-0.42,-0.22,-0.11,-0.14,-0.28,-0.4,-0.39,-0.23,-0.0,0.18,0.25,0.22,0.17,0.21,0.35,0.54,0.68,0.71,0.67,0.64,0.71,0.9,1.14,1.3,1.31,1.16,0.94,0.76,0.71,0.76,0.85,0.88,0.85,0.8,0.79,0.84,0.9,0.88,0.72,0.42,0.07,-0.19,-0.27,-0.21,-0.09,-0.03],[-0.42,-0.5,-0.67,-0.8,-0.8,-0.67,-0.54,-0.54,-0.72,-0.99,-1.17,-1.16,-0.97,-0.75,-0.68,-0.79,-0.97,-0.97,-0.62,0.03,0.69,0.97,0.6,-0.39,-1.68,-2.78,-3.32,-3.17,-2.52,-1.74,-1.13,-0.83,-0.76,-0.74,-0.63,-0.43,-0.21,-0.1,-0.14,-0.28,-0.39,-0.38,-0.25,-0.05,0.13,0.24,0.28,0.28,0.31,0.36,0.41,0.46,0.49,0.55,0.67,0.86,1.07,1.24,1.31,1.25,1.1,0.91,0.77,0.68,0.65,0.67,0.69,0.74,0.8,0.87,0.92,0.91,0.81,0.62,0.37,0.13,-0.04,-0.1,-0.09,-0.05,-0.03],[-0.63,-0.66,-0.72,-0.76,-0.73,-0.64,-0.55,-0.56,-0.71,-0.94,-1.13,-1.15,-0.99,-0.74,-0.58,-0.61,-0.8,-0.93,-0.79,-0.3,0.33,0.71,0.49,-0.41,-1.68,-2.81,-3.33,-3.11,-2.36,-1.53,-0.96,-0.79,-0.85,-0.89,-0.74,-0.44,-0.17,-0.06,-0.15,-0.33,-0.44,-0.39,-0.21,0.0,0.16,0.24,0.27,0.3,0.33,0.36,0.36,0.36,0.39,0.5,0.69,0.93,1.14,1.28,1.31,1.24,1.1,0.93,0.77,0.65,0.58,0.58,0.63,0.71,0.8,0.88,0.93,0.91,0.82,0.63,0.37,0.12,-0.07,-0.14,-0.12,-0.06,-0.03],[-0.86,-0.83,-0.77,-0.73,-0.73,-0.72,-0.68,-0.63,-0.66,-0.81,-1.03,-1.15,-1.04,-0.73,-0.45,-0.4,-0.63,-0.9,-0.88,-0.41,0.3,0.76,0.55,-0.39,-1.68,-2.73,-3.12,-2.8,-2.08,-1.37,-0.94,-0.8,-0.79,-0.75,-0.62,-0.42,-0.24,-0.15,-0.14,-0.2,-0.29,-0.36,-0.34,-0.2,0.01,0.23,0.36,0.39,0.36,0.36,0.41,0.49,0.56,0.6,0.66,0.78,0.99,1.2,1.31,1.25,1.07,0.87,0.75,0.74,0.78,0.8,0.78,0.76,0.8,0.89,0.96,0.92,0.76,0.53,0.32,0.19,0.13,0.09,0.04,-0.01,-0.03],[-0.71,-0.72,-0.74,-0.75,-0.71,-0.62,-0.53,-0.55,-0.72,-0.97,-1.16,-1.16,-0.98,-0.75,-0.58,-0.57,-0.71,-0.9,-0.95,-0.67,-0.11,0.41,0.38,-0.41,-1.68,-2.73,-3.0,-2.5,-1.71,-1.14,-0.92,-0.83,-0.67,-0.45,-0.34,-0.37,-0.4,-0.29,-0.11,-0.06,-0.19,-0.35,-0.33,-0.1,0.15,0.25,0.2,0.17,0.24,0.36,0.41,0.39,0.4,0.5,0.68,0.86,1.01,1.17,1.3,1.33,1.19,0.94,0.76,0.75,0.84,0.88,0.83,0.76,0.8,0.93,1.01,0.93,0.72,0.48,0.31,0.19,0.1,0.02,-0.03,-0.03,-0.03],[-0.78,-0.78,-0.76,-0.74,-0.74,-0.73,-0.68,-0.62,-0.68,-0.9,-1.13,-1.16,-0.95,-0.76,-0.77,-0.91,-0.97,-0.94,-0.91,-0.84,-0.52,-0.01,0.19,-0.43,-1.68,-2.67,-2.75,-2.12,-1.49,-1.25,-1.16,-0.9,-0.54,-0.36,-0.39,-0.4,-0.25,-0.1,-0.15,-0.34,-0.44,-0.39,-0.27,-0.15,0.02,0.23,0.37,0.37,0.32,0.36,0.48,0.55,0.54,0.55,0.68,0.89,1.07,1.21,1.31,1.3,1.15,0.92,0.76,0.75,0.8,0.79,0.73,0.73,0.8,0.9,0.94,0.91,0.82,0.62,0.36,0.16,0.12,0.17,0.15,0.04,-0.03],[-0.8,-0.77,-0.74,-0.76,-0.75,-0.67,-0.6,-0.6,-0.67,-0.81,-1.02,-1.15,-1.02,-0.74,-0.67,-0.89,-1.07,-0.97,-0.81,-0.81,-0.69,-0.23,0.1,-0.44,-1.68,-2.58,-2.49,-1.88,-1.51,-1.42,-1.23,-0.88,-0.67,-0.66,-0.61,-0.42,-0.25,-0.17,-0.13,-0.13,-0.23,-0.36,-0.3,-0.07,0.16,0.24,0.28,0.33,0.37,0.36,0.39,0.48,0.56,0.59,0.66,0.84,1.06,1.23,1.31,1.27,1.1,0.88,0.75,0.74,0.76,0.74,0.74,0.77,0.8,0.82,0.87,0.91,0.81,0.55,0.31,0.21,0.18,0.12,0.02,-0.02,-0.03],[-0.74,-0.76,-0.77,-0.73,-0.71,-0.69,-0.61,-0.6,-0.66,-0.78,-1.02,-1.15,-0.96,-0.76,-0.79,-0.82,-0.83,-0.92,-0.85,-0.66,-0.67,-0.58,-0.2,-0.47,-1.68,-2.42,-2.05,-1.57,-1.5,-1.29,-0.94,-0.81,-0.71,-0.53,-0.45,-0.41,-0.25,-0.13,-0.13,-0.16,-0.26,-0.36,-0.27,-0.05,0.1,0.23,0.33,0.31,0.29,0.36,0.4,0.44,0.52,0.59,0.66,0.82,1.02,1.2,1.31,1.25,1.03,0.84,0.76,0.69,0.69,0.75,0.76,0.75,0.8,0.85,0.88,0.91,0.8,0.52,0.29,0.21,0.15,0.1,0.09,0.03,-0.03],[-0.75,-0.79,-0.76,-0.76,-0.75,-0.68,-0.7,-0.63,-0.69,-0.85,-0.97,-1.14,-0.96,-0.77,-0.84,-0.83,-0.94,-0.95,-0.9,-0.87,-0.69,-0.75,-0.53,-0.52,-1.68,-2.19,-1.72,-1.59,-1.4,-1.17,-1.06,-0.84,-0.73,-0.63,-0.49,-0.4,-0.28,-0.18,-0.13,-0.18,-0.31,-0.37,-0.28,-0.09,0.09,0.23,0.3,0.3,0.33,0.36,0.4,0.47,0.52,0.58,0.66,0.82,0.98,1.16,1.31,1.2,1.03,0.91,0.76,0.74,0.75,0.75,0.77,0.77,0.8,0.83,0.87,0.92,0.76,0.53,0.33,0.19,0.17,0.12,0.07,0.02,-0.03],[-0.75,-0.74,-0.76,-0.73,-0.71,-0.68,-0.66,-0.62,-0.68,-0.84,-1.0,-1.14,-0.98,-0.76,-0.81,-0.83,-0.9,-0.92,-0.92,-0.84,-0.83,-0.74,-0.76,-0.6,-1.68,-1.97,-1.61,-1.51,-1.27,-1.16,-0.96,-0.85,-0.7,-0.62,-0.49,-0.41,-0.3,-0.22,-0.14,-0.22,-0.28,-0.37,-0.25,-0.09,0.09,0.23,0.29,0.3,0.34,0.36,0.42,0.46,0.53,0.57,0.66,0.81,0.98,1.15,1.31,1.18,1.03,0.88,0.76,0.72,0.74,0.74,0.76,0.77,0.8,0.83,0.88,0.91,0.77,0.53,0.33,0.19,0.18,0.11,0.08,-0.0,-0.03],[-0.74,-0.74,-0.75,-0.74,-0.71,-0.69,-0.66,-0.63,-0.68,-0.84,-0.99,-1.15,-0.96,-0.76,-0.8,-0.83,-0.87,-0.93,-0.92,-0.89,-0.89,-0.9,-0.86,-0.78,-1.68,-1.66,-1.53,-1.37,-1.2,-1.07,-0.95,-0.83,-0.7,-0.6,-0.51,-0.4,-0.29,-0.2,-0.13,-0.21,-0.28,-0.37,-0.26,-0.1,0.07,0.23,0.27,0.29,0.33,0.36,0.41,0.47,0.53,0.59,0.67,0.82,0.98,1.14,1.31,1.17,1.04,0.9,0.76,0.74,0.75,0.75,0.76,0.78,0.8,0.83,0.86,0.92,0.75,0.54,0.33,0.21,0.17,0.12,0.07,0.02,-0.03],[-0.74,-0.74,-0.75,-0.74,-0.71,-0.69,-0.67,-0.64,-0.68,-0.83,-0.99,-1.15,-0.96,-0.76,-0.8,-0.84,-0.88,-0.92,-0.93,-0.94,-0.94,-0.94,-0.96,-0.98,-1.69,-1.6,-1.43,-1.29,-1.17,-1.05,-0.93,-0.82,-0.72,-0.61,-0.51,-0.4,-0.31,-0.21,-0.13,-0.21,-0.28,-0.36,-0.24,-0.08,0.08,0.24,0.27,0.3,0.33,0.36,0.41,0.47,0.53,0.59,0.67,0.82,0.97,1.14,1.31,1.17,1.03,0.89,0.76,0.74,0.75,0.75,0.77,0.78,0.8,0.83,0.86,0.91,0.74,0.54,0.34,0.22,0.18,0.13,0.08,0.02,-0.03],[-0.74,-0.74,-0.75,-0.74,-0.71,-0.69,-0.67,-0.64,-0.69,-0.83,-0.98,-1.14,-0.96,-0.76,-0.81,-0.84,-0.88,-0.92,-0.93,-0.94,-0.95,-0.96,-0.97,-0.98,-1.69,-1.57,-1.41,-1.28,-1.15,-1.04,-0.93,-0.82,-0.72,-0.61,-0.51,-0.4,-0.31,-0.21,-0.14,-0.21,-0.28,-0.35,-0.24,-0.08,0.07,0.23,0.27,0.29,0.32,0.36,0.41,0.47,0.53,0.59,0.67,0.82,0.97,1.13,1.31,1.16,1.02,0.89,0.77,0.74,0.75,0.76,0.77,0.78,0.8,0.83,0.86,0.9,0.74,0.54,0.34,0.22,0.18,0.13,0.08,0.03,-0.03],[-0.74,-0.74,-0.75,-0.74,-0.71,-0.69,-0.67,-0.65,-0.69,-0.83,-0.98,-1.13,-0.95,-0.77,-0.81,-0.84,-0.88,-0.92,-0.93,-0.94,-0.96,-0.97,-0.99,-1.0,-1.69,-1.55,-1.4,-1.27,-1.15,-1.03,-0.92,-0.82,-0.72,-0.61,-0.51,-0.4,-0.31,-0.22,-0.14,-0.21,-0.28,-0.35,-0.24,-0.08,0.07,0.23,0.27,0.29,0.32,0.36,0.41,0.47,0.53,0.59,0.67,0.82,0.97,1.13,1.31,1.16,1.02,0.89,0.77,0.75,0.75,0.76,0.77,0.78,0.8,0.83,0.86,0.9,0.73,0.54,0.34,0.22,0.18,0.13,0.08,0.03,-0.03]];\\nconst two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','12px'),panel=t=>{const f=two.append('div').style('flex','1 1 270px');f.append('div').style('font-weight','600').text(t);return svg(f,440,340);};\\nconst a=panel('The fit to 20 points'),e=panel('The error, for every size'),G2=d3.range(81).map(i=>-1+i/40),x=d3.scaleLinear([-1,1],[40,428]),y=d3.scaleLinear([-2,2],[290,12]),z=d3.scaleLog([1,1000],[50,412]),L=d3.scaleLinear([0,.65],[290,12]),say=status(),c=row(),q=slider(c,'Waves',0,N.length-1,1,0),bs=[['Classic best',5],['Just enough',N.indexOf(20)],['Far too many',N.length-1]].map(([t,i])=>button(c,t).on('click',()=>{q.i.node().value=i;draw();}));\\nfunction draw(){const k=q.v,n=N[k];q.o.text(n);a.selectAll('*').remove();e.selectAll('*').remove();frame(a,x,y,'x','y',5,5);const g=clipTo(a,x,y),P=d3.line().x((v,i)=>x(G2[i])).y(v=>y(v));\\n  g.append('path').attr('d',P(G2.map(t=>Math.sin(Math.PI*t)))).attr('fill','none').attr('stroke',soft).attr('stroke-width',2.5).attr('stroke-dasharray','7 5');g.append('path').attr('d',P(H[k])).attr('fill','none').attr('stroke',teal).attr('stroke-width',3);X.forEach((t,i)=>a.append('circle').attr('cx',x(t)).attr('cy',y(Y[i])).attr('r',5.5).attr('fill',ink));\\n  e.append('line').attr('x1',z(20)).attr('x2',z(20)).attr('y1',12).attr('y2',290).attr('stroke',soft).attr('stroke-dasharray','4 5');e.append('text').attr('x',z(20)+7).attr('y',80).attr('fill',soft).attr('font-size',14).text('20 waves, 20 points');\\n  e.append('g').attr('transform','translate(0,290)').call(d3.axisBottom(z).tickValues([1,10,100,1000]).tickFormat(d3.format(','))).style('color',soft).style('font-size','13px');e.append('g').attr('transform','translate(50,0)').call(d3.axisLeft(L).ticks(6)).style('color',soft).style('font-size','13px');e.append('text').attr('x',428).attr('y',328).attr('text-anchor','end').attr('fill',soft).text('waves in the model');\\n  [[E,warm,'new data',30],[T,teal,'training',52]].forEach(([V,col,t,Y0])=>{e.append('path').attr('d',d3.line().x((v,i)=>z(N[i])).y(v=>L(v))(V)).attr('fill','none').attr('stroke',col).attr('stroke-width',3);e.append('circle').attr('cx',z(n)).attr('cy',L(V[k])).attr('r',7).attr('fill',col);e.append('text').attr('x',300).attr('y',Y0).attr('fill',col).attr('font-size',16).attr('font-weight',600).text(t);});\\n  say.text(n+(n>1?' waves':' wave')+'. Typical error on training data '+T[k].toFixed(2)+', on new data '+E[k].toFixed(2)+' (median of 400 datasets). '+(n<20?'':n===20?'The curve now passes through every point, and only one such curve exists.':'Many curves pass through every point. Training picks the one with the smallest weights.'));}\\nq.i.on('input',draw);draw();\\n"
}
\`\`\`

Here the model is a sum of waves, from slow to fast, fitted to 20 points. With 20 waves there is exactly one way to hit every point, however ugly, and the error peaks.

With 1,000 waves there are endlessly many ways to hit every point, and training picks the one with the smallest weights, which tends to be smooth.

Notice two things before celebrating. In this example the small model with 4 to 6 waves is still the best. And the escape depends on *which* perfect fit is chosen, not on size alone.

### 2019: Double Descent

The term double descent describes the second drop in test error that can occur as a model grows beyond the point of interpolation.

## Intuition

### Can Your Model Survive a New Sample?

Predict a value by averaging the **k nearest training points** along the horizontal axis. The orange line shows the predictions. Click anywhere on the plot to see which observations vote there.

\`\`\`learninglab
{"kind":"overfitting"}
\`\`\`

**Try to fool yourself.** Set k to 1. Training error drops to zero because each observation is its own nearest neighbour. Save that fit, draw a new sample and compare the two lines. The underlying wave stayed the same. How much did the predictions change?

Raise k to average away some noise. If you use every point, every prediction becomes the same mean. Look for the middle ground using the fixed validation sample.

The next experiment changes flexibility with polynomial degree instead.

### Fit the Curve Yourself

The 12 points come from a smooth curve plus some random noise. You choose how bendy the model may be: a polynomial of degree 1 is a line, degree 2 a parabola, and so on.

Raise the degree slowly and watch both error curves on the right.

\`\`\`d3
{
  "width": 760,
  "height": 350,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst truth=t=>Math.sin(Math.PI*t),rng=sd=>{const u=d3.randomLcg(sd);return {u,n:d3.randomNormal.source(u)(0,1)};},sample=(m,r)=>{const X=d3.range(m).map(i=>-1+2*(i+r.u())/m);return [X,X.map(t=>truth(t)+.3*r.n())];};\\nconst poly=(X,Y,d)=>{let q=X.map(()=>0),p=X.map(()=>1),nq=1;const A=[],B=[],C=[];for(let j=0;j<=d;j++){const n=d3.sum(p,v=>v*v),b=j?n/nq:0;C.push(d3.sum(p,(v,i)=>v*Y[i])/n);const a=d3.sum(p,(v,i)=>v*v*X[i])/n;A.push(a);B.push(b);const r=p.map((v,i)=>(X[i]-a)*v-b*q[i]);q=p;p=r;nq=n;}return t=>{let u=0,v=1,s=0;for(let j=0;j<=d;j++){s+=C[j]*v;const w=(t-A[j])*v-B[j]*u;u=v;v=w;}return s;};};\\nconst G=d3.range(-1,1.0001,.02),two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','12px'),panel=t=>{const f=two.append('div').style('flex','1 1 270px');f.append('div').style('font-weight','600').text(t);return svg(f,440,340);};\\nconst [X,Y]=sample(12,rng(.47)),a=panel('The fit'),e=panel('The error, for every degree'),x=d3.scaleLinear([-1,1],[40,428]),y=d3.scaleLinear([-2,2],[290,12]),z=d3.scaleLinear([0,11],[50,425]),L=d3.scaleLog([.005,30],[290,12]).clamp(true);\\nconst M=d3.range(12).map(d=>{const h=poly(X,Y,d);return {h,tr:d3.mean(X,(t,i)=>(h(t)-Y[i])**2),te:d3.mean(G,t=>(h(t)-truth(t))**2)+.09};});\\nconst say=status(),c=row(),q=slider(c,'Degree of the curve',0,11,1,1),lab=c.append('label').style('display','flex').style('gap','6px').style('align-items','center'),tick=lab.append('input').attr('type','checkbox').style('accent-color',teal).on('change',draw);lab.append('span').text('Show the true curve');\\nconst f2=v=>v<.005?'less than 0.01':v>=10?Math.round(v).toLocaleString('en-US'):v.toFixed(2);\\nfunction draw(){const d=q.v;q.o.text(d);a.selectAll('*').remove();e.selectAll('*').remove();frame(a,x,y,'x','y',5,5);const g=clipTo(a,x,y),p=h=>d3.line().x(t=>x(t)).y(t=>y(Math.max(-9,Math.min(9,h(t)))))(d3.range(-1,1.0001,.008));\\n  if(tick.property('checked'))g.append('path').attr('d',p(truth)).attr('fill','none').attr('stroke',soft).attr('stroke-width',2.5).attr('stroke-dasharray','7 5');g.append('path').attr('d',p(M[d].h)).attr('fill','none').attr('stroke',teal).attr('stroke-width',3.5);X.forEach((t,i)=>a.append('circle').attr('cx',x(t)).attr('cy',y(Y[i])).attr('r',6).attr('fill',ink));\\n  e.append('g').attr('transform','translate(0,290)').call(d3.axisBottom(z).ticks(11)).style('color',soft).style('font-size','13px');e.append('g').attr('transform','translate(50,0)').call(d3.axisLeft(L).tickValues([.01,.1,1,10]).tickFormat(String)).style('color',soft).style('font-size','13px');e.append('text').attr('x',428).attr('y',328).attr('text-anchor','end').attr('fill',soft).text('degree');\\n  [['tr',teal,'training'],['te',warm,'new data']].forEach(([k,col,t],j)=>{e.append('path').attr('d',d3.line().x((v,i)=>z(i)).y(v=>L(v[k]))(M)).attr('fill','none').attr('stroke',col).attr('stroke-width',2.5).attr('stroke-opacity',.55);M.forEach((v,i)=>e.append('circle').attr('cx',z(i)).attr('cy',L(v[k])).attr('r',i===d?8:3.5).attr('fill',col));e.append('text').attr('x',66).attr('y',j?28:270).attr('fill',col).attr('font-weight',600).attr('font-size',16).text(t);});\\n  say.text('Degree '+d+' has '+(d+1)+(d?' weights':' weight')+'. Mean squared miss on the 12 points: '+f2(M[d].tr)+'. On new data: '+f2(M[d].te)+'.');}\\nq.i.on('input',draw);draw();\\n"
}
\`\`\`

There are three stages:

- **Too simple.** A straight line misses the shape of the data. Both errors are high. This is **underfitting**.
- **About right.** At degree 3 or 4 the curve follows the pattern and ignores the noise. The error on new data is 0.12.
- **Too flexible.** At degree 11 the curve passes through every point. The training error is zero, and the error on new data is above 1,000.

Tick the box to see the true curve. At degree 11 the model agrees with it almost nowhere, except near the points it was shown.

### What to Look For

The training error never goes up as the model becomes more flexible. A degree 5 curve can always copy a degree 4 curve by setting one weight to zero, so it can only do as well or better. That makes the training error useless for choosing. The sign of overfitting is a **gap**:

| Training error | Error on new data | Diagnosis |
|---|---|---|
| High | High | Underfitting |
| Low | Low | Good fit |
| Low | High | Overfitting |

To see the gap you need data that the model never trained on. How to hold it back properly is the subject of [Training and Test Data](/topic/training-test-data-article).

## Mathematics

\`\`\`learninglab
{
  "kind": "variance"
}
\`\`\`

### Read the graph

Imagine training many models and asking each for a prediction at the same point. Their average misses the true mean by one unit.

The squared bias contributes 1 to expected squared error. The noise contributes 0.25. With a prediction standard deviation of 1, the variance adds another 1. The total is 2.25.

### The Setup

Suppose the data follows a true function plus noise:

$$y = f(x) + \\varepsilon, \\qquad \\mathbb{E}[\\varepsilon] = 0, \\qquad \\mathrm{Var}(\\varepsilon) = \\sigma^2$$

You draw a training set $D$ and fit a model, which gives predictions $\\hat{y}_D(x)$. A different training set would have given different predictions.

So $\\hat{y}_D(x)$ is itself random, and it has an average over all the training sets you might have drawn:

$$\\bar{y}(x) = \\mathbb{E}_D\\big[\\hat{y}_D(x)\\big]$$

### Two Ways to Be Wrong

Each thin curve below is the same kind of model fitted to a different set of 12 points. Change the degree:

\`\`\`d3
{
  "width": 760,
  "height": 350,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst truth=t=>Math.sin(Math.PI*t),rng=sd=>{const u=d3.randomLcg(sd);return {u,n:d3.randomNormal.source(u)(0,1)};},sample=(m,r)=>{const X=d3.range(m).map(i=>-1+2*(i+r.u())/m);return [X,X.map(t=>truth(t)+.3*r.n())];};\\nconst poly=(X,Y,d)=>{let q=X.map(()=>0),p=X.map(()=>1),nq=1;const A=[],B=[],C=[];for(let j=0;j<=d;j++){const n=d3.sum(p,v=>v*v),b=j?n/nq:0;C.push(d3.sum(p,(v,i)=>v*Y[i])/n);const a=d3.sum(p,(v,i)=>v*v*X[i])/n;A.push(a);B.push(b);const r=p.map((v,i)=>(X[i]-a)*v-b*q[i]);q=p;p=r;nq=n;}return t=>{let u=0,v=1,s=0;for(let j=0;j<=d;j++){s+=C[j]*v;const w=(t-A[j])*v-B[j]*u;u=v;v=w;}return s;};};\\nconst G=d3.range(-1,1.0001,.02),two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','12px'),panel=t=>{const f=two.append('div').style('flex','1 1 270px');f.append('div').style('font-weight','600').text(t);return svg(f,440,340);};\\nconst R=rng(.28),SETS=d3.range(200).map(()=>sample(12,R)),a=panel('Fits to 25 different datasets'),e=panel('Where the error comes from'),x=d3.scaleLinear([-1,1],[40,428]),y=d3.scaleLinear([-2,2],[290,12]),z=d3.scaleBand([0,1,2,3,4,5,6,7,8],[50,428]).padding(.25),L=d3.scaleLinear([0,.8],[290,12]);\\nconst M=d3.range(9).map(d=>{const V=SETS.map(([X,Y])=>{const h=poly(X,Y,d);return G.map(h);}),av=G.map((t,i)=>d3.mean(V,v=>v[i]));return {V,av,b:d3.mean(G,(t,i)=>(av[i]-truth(t))**2),v:d3.mean(G,(t,i)=>d3.mean(V,r=>(r[i]-av[i])**2))};});\\nconst say=status(),c=row(),q=slider(c,'Degree of the curve',0,8,1,1),P=d3.line().x((v,i)=>x(G[i])).y(v=>y(Math.max(-9,Math.min(9,v))));\\nfunction draw(){const d=q.v,m=M[d];q.o.text(d);a.selectAll('*').remove();e.selectAll('*').remove();frame(a,x,y,'x','y',5,5);const g=clipTo(a,x,y);m.V.slice(0,25).forEach(v=>g.append('path').attr('d',P(v)).attr('fill','none').attr('stroke',ink).attr('stroke-opacity',.22));\\n  g.append('path').attr('d',P(G.map(truth))).attr('fill','none').attr('stroke',teal).attr('stroke-width',4);g.append('path').attr('d',P(m.av)).attr('fill','none').attr('stroke',warm).attr('stroke-width',4).attr('stroke-dasharray','9 5');\\n  [['the truth',teal],['average fit',warm]].forEach((t,i)=>a.append('text').attr('x',420).attr('y',250+i*22).attr('text-anchor','end').attr('font-size',16).attr('font-weight',600).attr('fill',t[1]).text(t[0]));\\n  e.append('g').attr('transform','translate(0,290)').call(d3.axisBottom(z)).style('color',soft).style('font-size','13px');e.append('g').attr('transform','translate(50,0)').call(d3.axisLeft(L).ticks(5)).style('color',soft).style('font-size','13px');e.append('text').attr('x',428).attr('y',328).attr('text-anchor','end').attr('fill',soft).text('degree');\\n  const cl=clipTo(e,d3.scaleLinear([0,1],[50,428]),L);M.forEach((r,i)=>{let s=0;[[.09,soft],[r.b,teal],[r.v,warm]].forEach(([v,col])=>{const t=Math.min(s+v,5);cl.append('rect').attr('x',z(i)).attr('width',z.bandwidth()).attr('y',L(t)).attr('height',Math.max(0,L(s)-L(t))).attr('fill',col).attr('fill-opacity',i===d?1:.35);s=t;});});\\n  [['variance',warm],['bias squared',teal],['noise',soft]].forEach((t,i)=>e.append('text').attr('x',215).attr('y',30+i*22).attr('font-size',16).attr('font-weight',600).attr('fill',t[1]).text(t[0]));\\n  say.text('Degree '+d+': noise 0.09 + bias squared '+m.b.toFixed(2)+' + variance '+m.v.toFixed(2)+' = '+(.09+m.b+m.v).toFixed(2)+'. Averaged over 200 datasets of 12 points.');}\\nq.i.on('input',draw);draw();\\n"
}
\`\`\`

At degree 1, the lines cluster far from the true curve. Their average misses the target. That gap is **bias**.

At degree 6, the average follows the true curve closely. Look at the spread between individual curves. That spread reflects **variance**.

### The Decomposition

For squared error the two add up exactly. At any input $x$, for a new example $y$:

$$\\boxed{\\;\\mathbb{E}\\big[(y - \\hat{y}_D)^2\\big] = \\underbrace{\\sigma^2}_{\\text{noise}} + \\underbrace{\\big(f - \\bar{y}\\big)^2}_{\\text{bias}^2} + \\underbrace{\\mathbb{E}_D\\big[(\\hat{y}_D - \\bar{y})^2\\big]}_{\\text{variance}}\\;}$$

**Proof.** Start from $y = f + \\varepsilon$, then add and subtract $\\bar{y}$:

$$y - \\hat{y}_D = \\varepsilon + (f - \\bar{y}) + (\\bar{y} - \\hat{y}_D)$$

Square it. There are three squares and three cross terms:

$$(y - \\hat{y}_D)^2 = \\varepsilon^2 + (f - \\bar{y})^2 + (\\bar{y} - \\hat{y}_D)^2 + 2\\varepsilon(f - \\bar{y}) + 2\\varepsilon(\\bar{y} - \\hat{y}_D) + 2(f - \\bar{y})(\\bar{y} - \\hat{y}_D)$$

Take the average of each cross term.

- **First:** $f - \\bar{y}$ is a fixed number and $\\mathbb{E}[\\varepsilon] = 0$, so it vanishes.
- **Second:** the noise in a *new* example is independent of the training set. The average of the product is the product of the averages, and $\\mathbb{E}[\\varepsilon] = 0$ again.
- **Third:** $f - \\bar{y}$ is fixed, and $\\mathbb{E}_D[\\bar{y} - \\hat{y}_D] = \\bar{y} - \\bar{y} = 0$.

Only the squares survive, and their averages are the three terms in the box. $\\blacksquare$

Even a perfect estimate of the true mean leaves some noise in each observation. This sets a lower bound on the expected squared error. Other losses may need a different decomposition.

### How Variance Grows With Weights

For least squares with $p$ weights, the variance can be computed exactly. From [linear regression](/topic/linear-regression-article), the predictions at the training inputs are $\\hat{y} = Py$, where $P$ is a projection. With independent noise,

$$\\mathrm{Var}(\\hat{y}) = \\sigma^2 P P^T = \\sigma^2 P$$

The variance of prediction $i$ is the diagonal entry $\\sigma^2 P_{ii}$. The diagonal of a projection onto $p$ dimensions adds up to $p$, so the average over the training inputs is

$$\\frac{1}{m}\\sum_{i=1}^m \\sigma^2 P_{ii} = \\frac{\\sigma^2\\,p}{m}$$

Each weight adds the same amount of variance, whether or not it helps. Twice the weights need twice the data.

### How Much the Training Error Lies

Now compare two errors at the same input: one on the training target $y_i$, and one on a fresh target $y_i'$ with new noise. Both targets have the same average and the same spread.

The only difference is that $\\hat{y}_i$ was fitted to $y_i$, so the two move together. Expanding the squares leaves

$$\\mathbb{E}\\big[(y_i' - \\hat{y}_i)^2\\big] - \\mathbb{E}\\big[(y_i - \\hat{y}_i)^2\\big] = 2\\,\\mathrm{Cov}(y_i, \\hat{y}_i)$$

This says something useful in words: **the training error flatters you by exactly as much as your predictions chase their own targets**. For least squares the covariance is $\\sigma^2 P_{ii}$, so on average

$$\\text{new error} = \\text{training error} + \\frac{2\\sigma^2 p}{m}$$

That is Akaike's idea in its simplest form: a penalty of 2 for each parameter, in units of the noise. [sidenote: This compares fresh targets at the same inputs. At new inputs the gap is usually somewhat larger, especially near the edges of the data.]

### What More Data Does

A **learning curve** shows both errors as the training set grows. Start with degree 1, then try 3 and 9:

\`\`\`d3
{
  "width": 760,
  "height": 420,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst truth=t=>Math.sin(Math.PI*t),rng=sd=>{const u=d3.randomLcg(sd);return {u,n:d3.randomNormal.source(u)(0,1)};},sample=(m,r)=>{const X=d3.range(m).map(i=>-1+2*(i+r.u())/m);return [X,X.map(t=>truth(t)+.3*r.n())];};\\nconst poly=(X,Y,d)=>{let q=X.map(()=>0),p=X.map(()=>1),nq=1;const A=[],B=[],C=[];for(let j=0;j<=d;j++){const n=d3.sum(p,v=>v*v),b=j?n/nq:0;C.push(d3.sum(p,(v,i)=>v*Y[i])/n);const a=d3.sum(p,(v,i)=>v*v*X[i])/n;A.push(a);B.push(b);const r=p.map((v,i)=>(X[i]-a)*v-b*q[i]);q=p;p=r;nq=n;}return t=>{let u=0,v=1,s=0;for(let j=0;j<=d;j++){s+=C[j]*v;const w=(t-A[j])*v-B[j]*u;u=v;v=w;}return s;};};\\nconst G=d3.range(-1,1.0001,.02),two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','12px'),panel=t=>{const f=two.append('div').style('flex','1 1 270px');f.append('div').style('font-weight','600').text(t);return svg(f,440,340);};\\ntwo.remove();const S=[12,15,20,25,32,40,55,75,100,140,200],R=rng(.77),SETS=S.map(m=>d3.range(60).map(()=>sample(m,R))),T=G.map(truth),cache={},get=d=>cache[d]??=S.map((m,i)=>{const r=SETS[i].map(([X,Y])=>{const h=poly(X,Y,d);return [d3.mean(X,(t,j)=>(h(t)-Y[j])**2),d3.mean(G,(t,j)=>(h(t)-T[j])**2)+.09];});return {m,tr:d3.median(r,v=>v[0]),te:d3.median(r,v=>v[1])};});\\nconst s=svg(box,720,370),x=d3.scaleLog([12,200],[50,700]),y=d3.scaleLinear([0,.6],[320,15]),say=status(),c=row(),q=slider(c,'Degree of the curve',1,9,1,1);\\nfunction draw(){const d=q.v,D=get(d);q.o.text(d);s.selectAll('*').remove();s.append('g').attr('transform','translate(0,320)').call(d3.axisBottom(x).tickValues([12,20,40,75,140,200]).tickFormat(String)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate(50,0)').call(d3.axisLeft(y).ticks(6)).style('color',soft).style('font-size','13px');s.append('text').attr('x',700).attr('y',358).attr('text-anchor','end').attr('fill',soft).text('training examples');s.append('text').attr('x',58).attr('y',21).attr('fill',soft).text('mean squared miss');\\n  const g=clipTo(s,x,y);g.append('path').attr('d',d3.area().x(v=>x(v.m)).y0(v=>y(v.tr)).y1(v=>y(Math.min(5,v.te)))(D)).attr('fill',warm).attr('fill-opacity',.1);s.append('line').attr('x1',50).attr('x2',700).attr('y1',y(.09)).attr('y2',y(.09)).attr('stroke',soft).attr('stroke-width',2).attr('stroke-dasharray','6 5');\\n  [['te',warm],['tr',teal]].forEach(([k,col])=>{g.append('path').attr('d',d3.line().x(v=>x(v.m)).y(v=>y(Math.min(5,v[k])))(D)).attr('fill','none').attr('stroke',col).attr('stroke-width',3.5);D.forEach(v=>g.append('circle').attr('cx',x(v.m)).attr('cy',y(Math.min(5,v[k]))).attr('r',4.5).attr('fill',col));});\\n  [['new data',warm],['training',teal],['dashed: noise, the best possible',soft]].forEach((t,i)=>s.append('text').attr('x',695).attr('y',35+i*22).attr('text-anchor','end').attr('font-weight',600).attr('font-size',16).attr('fill',t[1]).text(t[0]));\\n  const f=D[0],l=D[10];say.text('With 12 examples: '+f.tr.toFixed(2)+' on training data, '+f.te.toFixed(2)+' on new data. With 200: '+l.tr.toFixed(2)+' and '+l.te.toFixed(2)+'.');}\\nq.i.on('input',draw);draw();\\n"
}
\`\`\`

Two shapes, two lessons:

- **Degree 1:** the curves meet quickly, near 0.28, far above the noise. This model has a bias problem, and more data will not fix it.
- **Degree 9:** the gap is huge at 12 examples and almost gone at 200, where both curves sit on the noise floor. This model had a variance problem, and more data fixed it.

Notice that the training error goes *up* with more data. Twelve points are easy to memorize. Two hundred are not.

### Why Very Large Models Can Escape

With $p > m$ weights there are many exact fits, and least squares alone cannot choose. Most solvers return the one with the smallest $\\|w\\|$. [Gradient descent](/topic/gradient-descent-article) started from zero finds the same one, because every step it takes is a combination of the training examples.

Adding more features then gives the solver *more choice*. The smallest solution with 1,000 features can never be larger than the smallest with 100, since it could always leave the extra 900 at zero.

When small weights mean smooth curves, as in the wave model above, extra size makes the perfect fit calmer.

At $p = m$ there is no choice at all. The single exact fit has to bend however the noise demands, and the weights are at their largest. That is the peak. So counting parameters was never quite the right measure. What matters is which of the possible fits your training method prefers, and choosing that preference on purpose is the subject of [regularization](/topic/regularization-article).

### Work it out by hand

Four points, two models, all by hand.

**The truth.** Let $f(x) = x$. At $x = 0, 1, 2, 3$ the noise happens to be $+0.5, -0.5, +0.5, -0.5$.

**Data.** $(0, 0.5),\\ (1, 0.5),\\ (2, 2.5),\\ (3, 2.5)$

**Step 1: fit a line.** The averages are $\\bar{x} = 1.5$ and $\\bar{y} = 1.5$. The slope is

$$w = \\frac{(-1.5)(-1) + (-0.5)(-1) + (0.5)(1) + (1.5)(1)}{1.5^2 + 0.5^2 + 0.5^2 + 1.5^2} = \\frac{4}{5} = 0.8$$

and $b = 1.5 - 0.8 \\times 1.5 = 0.3$. So $\\hat{y} = 0.3 + 0.8\\,x$. The misses are $0.2, -0.6, 0.6, -0.2$, with a mean square of $0.8/4 = 0.2$.

**Step 2: fit a cubic.** A cubic has four weights, so it can pass through all four points:

$$\\hat{y} = 0.5 - \\tfrac{7}{3}x + 3x^2 - \\tfrac{2}{3}x^3$$

Check it at $x = 2$: $0.5 - 4.67 + 12 - 5.33 = 2.5$. Every miss is zero, so the training error is **0**. On training error alone, the cubic wins easily.

**Step 3: grade both on new inputs.** For simplicity, compare with the true values $f(x) = x$.

| x | Truth | Line | Cubic |
|---|---|---|---|
| 0.5 | 0.5 | 0.7 | 0.0 |
| 1.5 | 1.5 | 1.5 | 1.5 |
| 2.5 | 2.5 | 2.3 | 3.0 |
| 4 | 4 | 3.5 | −3.5 |

The line's squared misses are $0.04, 0, 0.04, 0.25$, with a mean of **0.08**. The cubic's are $0.25, 0, 0.25, 56.25$, with a mean of **14.19**. One step outside the data, the cubic predicts $-3.5$ where the truth is $4$.

**Step 4: was that bad luck?** No. A prediction from least squares is a weighted sum of the targets. At $x = 4$ the weights work out to

$$\\text{line: } -0.5\\,y_1 + 0\\,y_2 + 0.5\\,y_3 + 1\\,y_4$$

$$\\text{cubic: } -1\\,y_1 + 4\\,y_2 - 6\\,y_3 + 4\\,y_4$$

If each target has noise with variance $\\sigma^2$, the variance of the prediction is $\\sigma^2$ times the sum of the squared weights:

$$\\text{line: } 0.25 + 0 + 0.25 + 1 = 1.5, \\qquad \\text{cubic: } 1 + 16 + 36 + 16 = 69$$

**Step 5: bias and variance.** The truth is a line, and both models can represent a line, so neither has any bias. The whole difference is variance: $1.5\\,\\sigma^2$ against $69\\,\\sigma^2$. The cubic takes a small error in one target and multiplies it by up to 6.

### Why the best validation run can look too good

Suppose each candidate has an independent one-in-ten chance of looking unusually good on a small validation set. With one candidate the risk is 10%.

Try twenty candidates. The chance that none gets lucky is 0.9 raised to 20, about 12%. So there is about an 88% chance that at least one result is unusually flattering.

Real candidates share data and often make similar mistakes. Their errors are correlated, so the exact percentage changes. The winner still benefits from being selected on the same evidence you report.

## In Practice

### Diagnose First

The cure for one problem makes the other one worse, so find out which you have.

| What you see | Problem | What helps |
|---|---|---|
| Both errors high and close together | Bias | More features, a more flexible model, longer training |
| Low training error, much higher validation error | Variance | More data, a simpler model, a penalty, early stopping |
| Both errors low, but failure in real use | The data changed, or a leak | Check how the data was split and collected |
| Both errors near the noise level | Nothing | Stop |

If you do not know the noise level, ask how well a careful person does, or how often two people agree.

### Cure 1: More Data

It is the only cure with no side effects, because it cuts variance without adding bias. If collecting more is too expensive, you can sometimes make more: flip, crop or shift an image and its label stays the same.

### Cure 2: A Simpler Model

Use fewer features, a lower degree, or a shallower [tree](/topic/tree-based-methods-article). Choose the size with validation data, not by taste.

### Cure 3: Keep the Model, Charge for Complexity

Add a penalty on the weights to the loss, so the model bends only when the data pays for it. This often works better than removing features, and it has [its own lesson](/topic/regularization-article).

### Cure 4: Stop Early

[Gradient descent](/topic/gradient-descent-article) learns the broad shape first and the fussy details later. If you stop in between, you keep the first and skip the second. This curve has 15 weights and 16 points:

\`\`\`d3
{
  "width": 760,
  "height": 350,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst truth=t=>Math.sin(Math.PI*t),rng=sd=>{const u=d3.randomLcg(sd);return {u,n:d3.randomNormal.source(u)(0,1)};},sample=(m,r)=>{const X=d3.range(m).map(i=>-1+2*(i+r.u())/m);return [X,X.map(t=>truth(t)+.3*r.n())];};\\nconst poly=(X,Y,d)=>{let q=X.map(()=>0),p=X.map(()=>1),nq=1;const A=[],B=[],C=[];for(let j=0;j<=d;j++){const n=d3.sum(p,v=>v*v),b=j?n/nq:0;C.push(d3.sum(p,(v,i)=>v*Y[i])/n);const a=d3.sum(p,(v,i)=>v*v*X[i])/n;A.push(a);B.push(b);const r=p.map((v,i)=>(X[i]-a)*v-b*q[i]);q=p;p=r;nq=n;}return t=>{let u=0,v=1,s=0;for(let j=0;j<=d;j++){s+=C[j]*v;const w=(t-A[j])*v-B[j]*u;u=v;v=w;}return s;};};\\nconst G=d3.range(-1,1.0001,.02),two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','12px'),panel=t=>{const f=two.append('div').style('flex','1 1 270px');f.append('div').style('font-weight','600').text(t);return svg(f,440,340);};\\nconst [X,Y]=sample(16,rng(.36)),K=15,B=t=>{const p=[1,t];for(let j=1;j<K-1;j++)p.push(((2*j+1)*t*p[j]-j*p[j-1])/(j+1));return p;},PX=X.map(B),PG=G.map(B),dot=(p,w)=>{let s=0;for(let j=0;j<K;j++)s+=p[j]*w[j];return s;},w=Array(K).fill(0),Q=[],marks=d3.range(0,5.01,.1).map(v=>Math.round(10**v));\\n{let t=0;for(const goal of [0,...marks]){for(;t<goal;t++){const g=Array(K).fill(0);PX.forEach((p,i)=>{const r=dot(p,w)-Y[i];for(let j=0;j<K;j++)g[j]+=r*p[j];});for(let j=0;j<K;j++)w[j]-=.06*2*g[j]/16;}Q.push({t:goal,h:PG.map(p=>dot(p,w)),tr:d3.mean(PX,(p,i)=>(dot(p,w)-Y[i])**2)});}}\\nQ.forEach(r=>r.te=d3.mean(G,(t,i)=>(r.h[i]-truth(t))**2)+.09);const best=d3.minIndex(Q,r=>r.te);\\nconst a=panel('The curve so far'),e=panel('The error, step by step'),x=d3.scaleLinear([-1,1],[40,428]),y=d3.scaleLinear([-2,2],[290,12]),z=d3.scaleLinear([0,51],[50,412]),L=d3.scaleLinear([0,.6],[290,12]).clamp(true),say=status(),c=row(),q=slider(c,'Gradient steps',0,51,1,0),b=button(c,'Stop at the best point',1);\\nfunction draw(){const k=q.v,r=Q[k];q.o.text(r.t.toLocaleString('en-US')).style('min-width','60px');a.selectAll('*').remove();e.selectAll('*').remove();frame(a,x,y,'x','y',5,5);const g=clipTo(a,x,y),P=d3.line().x((v,i)=>x(G[i])).y(v=>y(Math.max(-9,Math.min(9,v))));\\n  g.append('path').attr('d',P(G.map(truth))).attr('fill','none').attr('stroke',soft).attr('stroke-width',2.5).attr('stroke-dasharray','7 5');g.append('path').attr('d',P(r.h)).attr('fill','none').attr('stroke',teal).attr('stroke-width',3.5);X.forEach((t,i)=>a.append('circle').attr('cx',x(t)).attr('cy',y(Y[i])).attr('r',6).attr('fill',ink));\\n  e.append('g').attr('transform','translate(0,290)').call(d3.axisBottom(z).tickValues([1,11,21,31,41,51]).tickFormat(v=>['1','10','100','1,000','10k','100k'][(v-1)/10])).style('color',soft).style('font-size','13px');e.append('g').attr('transform','translate(50,0)').call(d3.axisLeft(L).ticks(6)).style('color',soft).style('font-size','13px');e.append('text').attr('x',428).attr('y',328).attr('text-anchor','end').attr('fill',soft).text('gradient steps');\\n  [['te',warm,'new data',30],['tr',teal,'training',52]].forEach(([n,col,t,Y0])=>{e.append('path').attr('d',d3.line().x((v,i)=>z(i)).y(v=>L(v[n]))(Q)).attr('fill','none').attr('stroke',col).attr('stroke-width',3);e.append('circle').attr('cx',z(k)).attr('cy',L(r[n])).attr('r',7).attr('fill',col);e.append('text').attr('x',115).attr('y',Y0).attr('fill',col).attr('font-size',16).attr('font-weight',600).text(t);});\\n  say.text('After '+r.t.toLocaleString('en-US')+' steps: '+r.tr.toFixed(2)+' on the 16 training points, '+r.te.toFixed(2)+' on new data.'+(k===best?' This is the best point on the path.':k>best?' The training error is still falling, but the curve is now fitting noise.':''));}\\nq.i.on('input',draw);b.on('click',()=>{q.i.node().value=best;draw();});draw();\\n"
}
\`\`\`

After 79 steps the error on new data is at its lowest, 0.15. After 100,000 steps the training error is smaller still, and the error on new data is about nine times higher. In real use you cannot see the true error, so you watch a validation set and keep the weights from its best moment. [sidenote: Validation curves are bumpy. It is common to wait for several checks without improvement before stopping. Lutz Prechelt compared such rules in 1998.]

### Cure 5: Average Many Models

Variance is disagreement between models trained on different data. Averaging many of them cancels much of it. [Random forests](/topic/tree-based-methods-article) are built on this.

### Two Cautions

**You can overfit without fitting.** Try enough ideas on the same validation set and you will find one that suits its accidents. Nothing in the code looks wrong.

**Do not count on double descent.** It shows that huge models *can* work, not that they will. It depends on the data, the noise and the training method, and in the middle of the curve, making the model a little larger makes it worse.

### Treat repeated checking as part of fitting

Write down the candidate set and selection rule. Use an outer validation loop to assess that whole procedure when data is scarce. Reserve the final test score for a single decision about the selected model.

## Implementation

### Measuring Bias and Variance

In real life you have one dataset. In a simulation you can have 500, so both terms can be measured directly:

\`\`\`python
import numpy as np
from numpy.polynomial import Polynomial

rng = np.random.default_rng(0)
truth = lambda x: np.sin(np.pi * x)
noise, m = 0.3, 12
grid = np.linspace(-1, 1, 200)

def sample():
    x = -1 + 2 * (np.arange(m) + rng.uniform(size=m)) / m    # one point in each of m slots
    return x, truth(x) + noise * rng.normal(size=m)

datasets = [sample() for _ in range(500)]

print("degree  training   bias^2  variance  new data")
for degree in range(9):
    fits, train = [], []
    for x, y in datasets:
        p = Polynomial.fit(x, y, degree)
        fits.append(p(grid))
        train.append(np.mean((y - p(x)) ** 2))
    fits = np.array(fits)
    bias2 = np.mean((fits.mean(axis=0) - truth(grid)) ** 2)
    variance = np.mean(fits.var(axis=0))
    print(f"{degree:>4}    {np.mean(train):7.3f}  {bias2:7.3f}  {variance:8.3f}  {noise**2 + bias2 + variance:8.3f}")
\`\`\`

Read the columns from top to bottom. The training error only falls. The bias falls until the model can represent the true curve. The variance only rises, slowly at first and then very fast.

Their sum, plus the noise, is lowest at degree 3.

### Double Descent in 25 Lines

The wave model from the timeline. Waves come in with smaller and smaller height, so a small weight vector means a smooth curve:

\`\`\`python
import numpy as np

rng = np.random.default_rng(0)
truth = lambda x: np.sin(np.pi * x)
noise, m = 0.3, 20
grid = np.linspace(-1, 1, 200)

def waves(x, N):
    j = np.arange(N)                       # wave number: 0 is flat, higher is faster
    return np.cos(np.pi * np.outer((x + 1) / 2, j)) / (1 + j)

data = []
for _ in range(200):
    x = -1 + 2 * (np.arange(m) + rng.uniform(size=m)) / m
    data.append((x, truth(x) + noise * rng.normal(size=m)))

print("waves  training  new data   size of the weights")
for N in [1, 3, 6, 10, 16, 20, 24, 40, 100, 1000]:
    train, new, size = [], [], []
    for x, y in data:
        # With more weights than points, lstsq returns the smallest exact solution
        w = np.linalg.lstsq(waves(x, N), y, rcond=1e-13)[0]
        train.append(np.mean((waves(x, N) @ w - y) ** 2))
        new.append(np.mean((waves(grid, N) @ w - truth(grid)) ** 2) + noise**2)
        size.append(np.linalg.norm(w))
    print(f"{N:>5}  {np.median(train):8.3f}  {np.median(new):8.3f}   {np.median(size):8.1f}")
\`\`\`

The training error reaches zero at 20 waves, where the error on new data peaks at 0.29. Look at the last column: the weights are largest at that same point, and shrink again as more waves give the solver more choice.

## Test Yourself

\`\`\`quiz
{
  "id": "overfitting-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "A model has 2% error on training data and 25% on validation data. Which step is most likely to help?",
      "options": [
        "Use a more flexible model",
        "Train for longer",
        "Collect more training data",
        "Remove the validation set"
      ],
      "correctAnswer": 2,
      "explanation": "A large gap means high variance. More data reduces it. A more flexible model or longer training would usually widen the gap."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "Your training and validation errors are both high, and nearly equal. You double the data. What do you expect?",
      "options": [
        "Both errors drop sharply",
        "Little change, because the problem is bias",
        "The training error falls to zero",
        "The gap becomes larger"
      ],
      "correctAnswer": 1,
      "explanation": "The learning curves have already met. The model is too simple for the pattern, and more examples of the same pattern will not change that."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "Why does the cross term between the noise and the model's deviation vanish in the proof?",
      "options": [
        "Because the noise is small",
        "Because the new example's noise is independent of the training set and averages zero",
        "Because the model has no bias",
        "Because the training error is zero"
      ],
      "correctAnswer": 1,
      "explanation": "Independence turns the average of the product into a product of averages, and the noise averages zero. This fails for training examples, whose noise the model has already seen."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "In double descent, why is the error worst when the number of weights equals the number of examples?",
      "options": [
        "The model cannot fit the data there",
        "Only one exact fit exists, so it must follow the noise however it can",
        "The computer runs out of memory",
        "The training error is highest there"
      ],
      "correctAnswer": 1,
      "explanation": "With fewer weights the model cannot chase every point. With more, it can choose a calm curve among many. In the middle it has to hit every point and has no choice about how."
    },
    {
      "id": "variance-calculation",
      "type": "multiple-choice",
      "question": "What error remains if every fitted model makes the same prediction here?",
      "options": [
        "0",
        "1.25",
        "0.25"
      ],
      "correctAnswer": 1,
      "explanation": "The variance falls to zero. The squared bias and noise still contribute 1 + 0.25."
    }
  ]
}
\`\`\`

## Summary

**Core ideas:**

- A flexible model learns the noise along with the pattern, and the training error cannot show it
- Expected squared error is noise plus bias squared plus variance
- For least squares the variance is $\\sigma^2 p/m$, and the training error is too low by $2\\sigma^2 p/m$
- The error can fall a second time in very large models, if training prefers a calm fit among the many perfect ones

**In practice:**

- Compare training and validation error before choosing a cure
- High bias needs a better model, high variance needs more data or less freedom
- Stop training when the validation error stops improving

**Where to go next:**

- [Training and Test Data](/topic/training-test-data-article), for measuring the gap honestly
- [Regularization](/topic/regularization-article), for controlling variance without giving up flexibility

## Glossary

- **Bias**. The gap between the average prediction and the true mean.
- **Variance**. How much predictions vary across training samples.

## References

### The Originals

- Geman, S., Bienenstock, E., & Doursat, R. (1992). [Neural Networks and the Bias/Variance Dilemma](https://doi.org/10.1162/neco.1992.4.1.1). *Neural Computation*, 4(1), 1-58. [Free PDF](https://www.dam.brown.edu/people/documents/bias-variance.pdf). **Start here:** the first few pages explain the idea in plain words.

- Vapnik, V. N., & Chervonenkis, A. Ya. (1971). [On the Uniform Convergence of Relative Frequencies of Events to Their Probabilities](https://doi.org/10.1137/1116025). *Theory of Probability and Its Applications*, 16(2), 264-280.

- Akaike, H. (1974). [A New Look at the Statistical Model Identification](https://doi.org/10.1109/TAC.1974.1100705). *IEEE Transactions on Automatic Control*, 19(6), 716-723.

### The Modern Twist

- Zhang, C., Bengio, S., Hardt, M., Recht, B., & Vinyals, O. (2016). [Understanding Deep Learning Requires Rethinking Generalization](https://arxiv.org/abs/1611.03530). *ICLR 2017*.

- Belkin, M., Hsu, D., Ma, S., & Mandal, S. (2019). [Reconciling Modern Machine-Learning Practice and the Classical Bias-Variance Trade-Off](https://doi.org/10.1073/pnas.1903070116). *PNAS*, 116(32), 15849-15854. Also [on arXiv](https://arxiv.org/abs/1812.11118).

- Nakkiran, P., et al. (2019). [Deep Double Descent: Where Bigger Models and More Data Hurt](https://arxiv.org/abs/1912.02292). Shows the same shape in modern networks, and also over training time.

### The History

- Dyson, F. (2004). [A Meeting with Enrico Fermi](https://doi.org/10.1038/427297a). *Nature*, 427, 297. One page, and worth every minute.

- Loog, M., Viering, T., Mey, A., Krijthe, J. H., & Tax, D. M. J. (2020). [A Brief Prehistory of Double Descent](https://arxiv.org/abs/2004.04328). *PNAS*, 117(20), 10625-10626.

- Prechelt, L. (1998). [Early Stopping, But When?](https://doi.org/10.1007/3-540-49430-8_3) In *Neural Networks: Tricks of the Trade*, 55-69.

- Baker, A. [Simplicity](https://plato.stanford.edu/entries/simplicity/). *Stanford Encyclopedia of Philosophy*. On Occam's razor and what it can and cannot justify.

## Related Concepts

Use [learning curves](/topic/learning-curves-article) to track the gap between training and validation. Try [regularization](/topic/regularization-article) to control the flexibility of a fitted curve.
`;export{t as default};
