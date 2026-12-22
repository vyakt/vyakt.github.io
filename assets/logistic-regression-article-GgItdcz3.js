const t=`---
id: logistic-regression-article
title: "Logistic Regression: From Probability to Prediction"
heroImage: /images/lessons/odds.svg
description: How do you turn a line into a probability? Move a point across the boundary and watch its score.
searchDescription: "Move a point across a decision boundary and follow its probability on the sigmoid curve. Fit logistic regression in Python and test a classification threshold."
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

#### 1920: Found Again

Verhulst's work was forgotten. In 1920 Raymond Pearl and Lowell Reed, studying the population of the United States, arrived at the same curve on their own. They drew it through three censuses.

Try it yourself with the real counts:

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

#### What Grew From It

| Problem left over | What came next |
|---|---|
| Patients compared in matched pairs or groups | Conditional logistic regression, 1978 |
| Thousands of features, most of them useless | L1 penalty, analysed by Andrew Ng in 2004 |
| More than two classes | Softmax regression |
| Boundaries that are not straight | Kernels, trees and neural networks |

The last row has a twist. A neural network classifier usually ends in a logistic or softmax layer, so this model sits at the end of networks many times its size.

You can continue with [Entropy](/topic/entropy-article), where the loss comes from, or [Support Vector Machines](/topic/svm-article), a different answer to the same problem.

### 1972: Generalized Linear Models

Generalized linear models connected linear and logistic regression. The response distribution and link function determine how to interpret the linear score.

### 1978: Conditional Logistic

Conditional logistic regression compares alternatives within a group. This is useful for matched observations.

### 2004: L1 Regularization

An absolute-value penalty can give some coefficients a value of zero. This lets a logistic model select features as it trains.

## Intuition

### Can a line predict a probability?

Each point has a label of zero or one. Click **Add Outlier**. Where does the fitted line cross 0.5?

\`\`\`d3
{
  "width": 700,
  "height": 360,
  "code": "const W=700,H=360,margin={top:10,right:40,bottom:50,left:55};const iW=W-margin.left-margin.right,iH=H-margin.top-margin.bottom;d3.select(container).selectAll('*').remove();const wrap=d3.select(container).style('display','flex').style('flex-direction','column');const titleDiv=wrap.append('div').style('text-align','center').style('padding','8px 0 4px').style('font-size','15px').style('font-weight','600').text('The Problem with Linear Regression for Classification');const svg=wrap.append('svg').attr('width',W).attr('height',H).attr('viewBox',\`0 0 \${W} \${H}\`);svg.append('rect').attr('width',W).attr('height',H).attr('fill','#fafaf9');const g=svg.append('g').attr('transform',\`translate(\${margin.left},\${margin.top})\`);let points=[{x:1,y:0},{x:1.5,y:0},{x:2,y:0},{x:2.5,y:0},{x:3,y:0},{x:3.5,y:0},{x:6,y:1},{x:6.5,y:1},{x:7,y:1},{x:7.5,y:1},{x:8,y:1},{x:9,y:1}];let hasOutlier=false;const xS=d3.scaleLinear().range([0,iW]);const yS=d3.scaleLinear().domain([-0.5,1.5]).range([iH,0]);function fitLine(pts){const n=pts.length;const sx=d3.sum(pts,d=>d.x),sy=d3.sum(pts,d=>d.y);const sxx=d3.sum(pts,d=>d.x*d.x),sxy=d3.sum(pts,d=>d.x*d.y);const slope=(n*sxy-sx*sy)/(n*sxx-sx*sx);const intercept=(sy-slope*sx)/n;return{slope,intercept};}function draw(){const xMax=hasOutlier?22:10;xS.domain([0,xMax]);g.selectAll('*').remove();g.append('g').attr('opacity',0.12).call(d3.axisLeft(yS).tickSize(-iW).tickFormat(''));g.append('g').attr('transform',\`translate(0,\${iH})\`).attr('opacity',0.12).call(d3.axisBottom(xS).tickSize(-iH).tickFormat(''));g.append('g').call(d3.axisLeft(yS).ticks(5)).selectAll('text').attr('fill','#57534e');g.append('g').attr('transform',\`translate(0,\${iH})\`).call(d3.axisBottom(xS).ticks(5)).selectAll('text').attr('fill','#57534e');g.append('rect').attr('x',0).attr('y',yS(1)).attr('width',iW).attr('height',yS(0)-yS(1)).attr('fill','#22c55e').attr('opacity',0.06);g.append('line').attr('x1',0).attr('y1',yS(0)).attr('x2',iW).attr('y2',yS(0)).attr('stroke','#a3a3a3').attr('stroke-width',1).attr('stroke-dasharray','3,3');g.append('line').attr('x1',0).attr('y1',yS(1)).attr('x2',iW).attr('y2',yS(1)).attr('stroke','#a3a3a3').attr('stroke-width',1).attr('stroke-dasharray','3,3');g.append('text').attr('x',iW+4).attr('y',yS(1)+4).attr('font-size','10px').attr('fill','#57534e').text('y=1');g.append('text').attr('x',iW+4).attr('y',yS(0)+4).attr('font-size','10px').attr('fill','#57534e').text('y=0');const fit=fitLine(points);const x0=0,x1=xMax;const y0=fit.intercept,y1=fit.slope*x1+fit.intercept;g.append('line').attr('x1',xS(x0)).attr('y1',yS(y0)).attr('x2',xS(x1)).attr('y2',yS(y1)).attr('stroke','#f97316').attr('stroke-width',2.5).attr('stroke-dasharray','6,4');if(y1>1)g.append('text').attr('x',xS(x1)-60).attr('y',yS(Math.min(y1,1.4))-8).attr('font-size','11px').attr('fill','#f97316').attr('font-weight','600').text('Predicts > 1!');if(y0<0)g.append('text').attr('x',xS(x0)+4).attr('y',yS(Math.max(y0,-0.4))+16).attr('font-size','11px').attr('fill','#f97316').attr('font-weight','600').text('Predicts < 0!');g.selectAll('.pt').data(points).enter().append('circle').attr('cx',d=>xS(d.x)).attr('cy',d=>yS(d.y)).attr('r',6).attr('fill',d=>d.y===0?'#3b82f6':'#ef4444').attr('opacity',0.85).attr('stroke','#fff').attr('stroke-width',1.5);}draw();const btnRow=wrap.append('div').style('display','flex').style('gap','12px').style('padding','8px 16px').style('justify-content','center');btnRow.append('button').text('Add Outlier at x=20').style('padding','6px 16px').style('font-size','13px').style('border','1px solid #d4d4d4').style('border-radius','6px').style('background','#fff').style('color','#292524').style('cursor','pointer').style('font-family','system-ui').on('click',function(){if(!hasOutlier){points.push({x:20,y:1});hasOutlier=true;draw();d3.select(this).attr('disabled',true).style('opacity','0.5').style('cursor','default');}});btnRow.append('button').text('Reset').style('padding','6px 16px').style('font-size','13px').style('border','1px solid #d4d4d4').style('border-radius','6px').style('background','#fff').style('color','#292524').style('cursor','pointer').style('font-family','system-ui').on('click',function(){points=[{x:1,y:0},{x:1.5,y:0},{x:2,y:0},{x:2.5,y:0},{x:3,y:0},{x:3.5,y:0},{x:6,y:1},{x:6.5,y:1},{x:7,y:1},{x:7.5,y:1},{x:8,y:1},{x:9,y:1}];hasOutlier=false;draw();btnRow.select('button').attr('disabled',null).style('opacity','1').style('cursor','pointer');});"
}
\`\`\`

A straight line can predict a negative probability or one above 1. An unusual input can also move the crossing point. We need a way to keep every probability between zero and one.

### From odds to probability

Suppose three out of four emails are spam. The probability of spam is 0.75. The odds are three to one. In general, we divide the probability of an event by the probability that it doesn’t happen.

$$\\text{odds} = \\frac{p}{1 - p}$$

When the two outcomes are equally likely, the odds are one to one.

Compare odds of 3 and ⅓. Swapping the two outcomes turns one into the other.

Take the natural logarithm of the odds.

$$\\text{log-odds} = \\log\\!\\left(\\frac{p}{1 - p}\\right)$$

We call this number the **logit**. A probability of 0.75 gives a logit of about 1.10. Change the probability to 0.25 and the logit becomes −1.10.

Move the slider through 0.5. What happens to the sign of the logit?

\`\`\`d3
{
  "width": 700,
  "height": 280,
  "code": "const W=700,H=200,margin={top:20,right:50,bottom:30,left:50};d3.select(container).selectAll('*').remove();const wrap=d3.select(container).style('display','flex').style('flex-direction','column');const svg=wrap.append('svg').attr('width',W).attr('height',H).attr('viewBox',\`0 0 \${W} \${H}\`);svg.append('rect').attr('width',W).attr('height',H).attr('fill','#fafaf9');const g=svg.append('g').attr('transform',\`translate(\${margin.left},\${margin.top})\`);const iW=W-margin.left-margin.right;const rowH=45;const rows=[{label:'Probability',color:'#3b82f6',domain:[0,1],y:0},{label:'Odds',color:'#8b5cf6',domain:[0,10],y:rowH},{label:'Log-odds',color:'#0d6e6e',domain:[-5,5],y:rowH*2}];const scales=rows.map(r=>d3.scaleLinear().domain(r.domain).range([0,iW]).clamp(true));rows.forEach((r,i)=>{const ry=r.y;g.append('text').attr('x',-5).attr('y',ry+18).attr('text-anchor','end').attr('font-size','11px').attr('fill',r.color).attr('font-weight','600').text(r.label);g.append('line').attr('x1',0).attr('y1',ry+22).attr('x2',iW).attr('y2',ry+22).attr('stroke','#e5e5e5').attr('stroke-width',2);g.append('text').attr('x',0).attr('y',ry+38).attr('font-size','9px').attr('fill','#a3a3a3').text(r.domain[0]);g.append('text').attr('x',iW).attr('y',ry+38).attr('text-anchor','end').attr('font-size','9px').attr('fill','#a3a3a3').text(r.domain[1]===10?'∞':r.domain[1]);});const dots=rows.map((r,i)=>g.append('circle').attr('cy',r.y+22).attr('r',8).attr('fill',r.color).attr('stroke','#fff').attr('stroke-width',2));const vals=rows.map((r,i)=>g.append('text').attr('y',r.y+8).attr('font-size','14px').attr('fill',r.color).attr('font-weight','700'));function upd(p){p=Math.max(0.01,Math.min(0.99,p));const odds=p/(1-p);const logodds=Math.log(odds);dots[0].attr('cx',scales[0](p));dots[1].attr('cx',scales[1](Math.min(odds,10)));dots[2].attr('cx',scales[2](Math.max(-5,Math.min(5,logodds))));vals[0].attr('x',scales[0](p)).attr('text-anchor','middle').text(p.toFixed(2));vals[1].attr('x',scales[1](Math.min(odds,10))).attr('text-anchor','middle').text(odds>100?'∞':odds.toFixed(2));vals[2].attr('x',scales[2](Math.max(-5,Math.min(5,logodds)))).attr('text-anchor','middle').text(logodds.toFixed(2));}const ctrls=wrap.append('div').style('display','flex').style('align-items','center').style('gap','12px').style('padding','8px 50px').style('font-size','13px').style('font-family','system-ui').style('color','#57534e').style('background','#f5f5f4').style('border-radius','0 0 6px 6px');ctrls.append('span').style('font-weight','600').style('min-width','90px').text('Probability');const inp=ctrls.append('input').attr('aria-label','Probability').attr('type','range').attr('min',0.01).attr('max',0.99).attr('step',0.01).attr('value',0.5).style('flex','1').style('accent-color','#3b82f6').style('cursor','pointer');inp.on('input',function(){upd(+this.value);});upd(0.5);"
}
\`\`\`

Notice: as probability approaches 0 or 1, the odds go to 0 or ∞. But log-odds? It covers the full range from −∞ to +∞. This is exactly what linear regression outputs.

Here's the key insight: **model the log-odds as a linear function of the input features**:

$$\\log\\left(\\frac{P(y=1|x)}{1-P(y=1|x)}\\right) = w^T x + b$$

Now solve for P. The algebra gives us:

$$P(y=1|x) = \\frac{1}{1 + e^{-(w^T x + b)}}$$

This is the **sigmoid function**. It converts a linear score into a probability.

### The Sigmoid Emerges

Click **Transform** below to watch a linear function morph into the sigmoid. This is what happens when you solve log-odds = z back for probability:

\`\`\`d3
{ "width": 700, "height": 380, "code": "const W=700,H=310,margin={top:10,right:40,bottom:50,left:55};const iW=W-margin.left-margin.right,iH=H-margin.top-margin.bottom;d3.select(container).selectAll('*').remove();const wrap=d3.select(container).style('display','flex').style('flex-direction','column');const svg=wrap.append('svg').attr('width',W).attr('height',H).attr('viewBox',\`0 0 \${W} \${H}\`);svg.append('rect').attr('width',W).attr('height',H).attr('fill','#fafaf9');const g=svg.append('g').attr('transform',\`translate(\${margin.left},\${margin.top})\`);const xS=d3.scaleLinear().domain([-6,6]).range([0,iW]);const yS=d3.scaleLinear().domain([-0.2,1.2]).range([iH,0]);g.append('g').attr('opacity',0.12).call(d3.axisLeft(yS).tickSize(-iW).tickFormat(''));g.append('g').attr('transform',\`translate(0,\${iH})\`).attr('opacity',0.12).call(d3.axisBottom(xS).tickSize(-iH).tickFormat(''));g.append('g').call(d3.axisLeft(yS).ticks(5)).selectAll('text').attr('fill','#57534e');g.append('g').attr('transform',\`translate(0,\${iH})\`).call(d3.axisBottom(xS).ticks(6)).selectAll('text').attr('fill','#57534e');g.append('line').attr('x1',0).attr('y1',yS(0)).attr('x2',iW).attr('y2',yS(0)).attr('stroke','#a3a3a3').attr('stroke-width',1).attr('stroke-dasharray','3,3');g.append('line').attr('x1',0).attr('y1',yS(1)).attr('x2',iW).attr('y2',yS(1)).attr('stroke','#a3a3a3').attr('stroke-width',1).attr('stroke-dasharray','3,3');const N=121;const lineData=[];for(let i=0;i<N;i++){const x=-6+12*i/(N-1);lineData.push({x,yLin:(x+6)/12,ySig:1/(1+Math.exp(-x))});}const path=g.append('path').attr('fill','none').attr('stroke','#0d6e6e').attr('stroke-width',3);const ln=d3.line().x(d=>xS(d.x)).curve(d3.curveBasis);let isLinear=true;function drawState(t){path.attr('d',ln.y(d=>{const v=d.yLin*(1-t)+d.ySig*t;return yS(v);})(lineData));}drawState(0);const labelL=svg.append('text').attr('x',W/2).attr('y',22).attr('text-anchor','middle').attr('font-size','14px').attr('font-weight','600').attr('fill','#57534e').text('log-odds = z  (linear)');const labelS=svg.append('text').attr('x',W/2).attr('y',22).attr('text-anchor','middle').attr('font-size','14px').attr('font-weight','600').attr('fill','#0d6e6e').text('σ(z) = 1/(1+e⁻ᶻ)  (sigmoid)').attr('opacity',0);const btnRow=wrap.append('div').style('display','flex').style('gap','12px').style('padding','8px 16px').style('justify-content','center');const btn=btnRow.append('button').text('Transform →').style('padding','8px 24px').style('font-size','14px').style('font-weight','600').style('border','2px solid #0d6e6e').style('border-radius','8px').style('background','#0d6e6e').style('color','#fff').style('cursor','pointer').style('font-family','system-ui').style('transition','all 0.2s');btn.on('click',function(){if(isLinear){const dur=1200;let start=null;function anim(ts){if(!start)start=ts;const t=Math.min((ts-start)/dur,1);const ease=t<0.5?2*t*t:(4-2*t)*t-1;drawState(ease);labelL.attr('opacity',1-ease);labelS.attr('opacity',ease);if(t<1)requestAnimationFrame(anim);}requestAnimationFrame(anim);isLinear=false;btn.text('← Reset');}else{const dur=800;let start=null;function anim(ts){if(!start)start=ts;const t=Math.min((ts-start)/dur,1);const ease=t<0.5?2*t*t:(4-2*t)*t-1;drawState(1-ease);labelL.attr('opacity',ease);labelS.attr('opacity',1-ease);if(t<1)requestAnimationFrame(anim);}requestAnimationFrame(anim);isLinear=true;btn.text('Transform →');}});" }
\`\`\`

Follow a point from the line to the curve. Even a large positive score maps to a probability below 1.

[sidenote: The sigmoid function has a beautiful property: its derivative σ'(z) = σ(z)(1-σ(z)), which makes gradient computation elegant and efficient.]

Now explore how the parameters affect the shape. **a** controls steepness (how confident the model is), **b** shifts the decision point left or right:

\`\`\`d3
{ "width": 700, "height": 400, "code": "const W=700,H=320,margin={top:10,right:40,bottom:50,left:55};const iW=W-margin.left-margin.right,iH=H-margin.top-margin.bottom;d3.select(container).selectAll('*').remove();const wrap=d3.select(container).style('display','flex').style('flex-direction','column');const eqDiv=wrap.append('div').style('text-align','center').style('padding','8px 0 4px').style('font-size','18px');function renderEq(a,b){const K=window.katex;const bs=b>=0?'+'+b.toFixed(1):b.toFixed(1);const tex=\`\\\\\\\\sigma(x)=\\\\\\\\dfrac{1}{1+e^{-(\${a.toFixed(1)}\\\\\\\\,x\\\\\\\\,\${bs})}}\`;if(K){eqDiv.html('');K.render(tex,eqDiv.node(),{displayMode:false,throwOnError:false});}else{eqDiv.text(\`σ(x) = 1/(1+e^-(\${a.toFixed(1)}x + \${b.toFixed(1)}))\`);}}const svg=wrap.append('svg').attr('width',W).attr('height',H).attr('viewBox',\`0 0 \${W} \${H}\`);svg.append('rect').attr('width',W).attr('height',H).attr('fill','#fafaf9');const g=svg.append('g').attr('transform',\`translate(\${margin.left},\${margin.top})\`);const xS=d3.scaleLinear().domain([-6,6]).range([0,iW]),yS=d3.scaleLinear().domain([0,1]).range([iH,0]);g.append('g').attr('opacity',0.12).call(d3.axisLeft(yS).tickSize(-iW).tickFormat(''));g.append('g').attr('transform',\`translate(0,\${iH})\`).attr('opacity',0.12).call(d3.axisBottom(xS).tickSize(-iH).tickFormat(''));g.append('g').call(d3.axisLeft(yS).ticks(5)).selectAll('text').attr('fill','#57534e');g.append('g').attr('transform',\`translate(0,\${iH})\`).call(d3.axisBottom(xS).ticks(6)).selectAll('text').attr('fill','#57534e');const ref=[];for(let z=-6;z<=6;z+=0.1)ref.push({z,y:1/(1+Math.exp(-z))});const ln=d3.line().x(d=>xS(d.z)).y(d=>yS(d.y)).curve(d3.curveBasis);g.append('path').datum(ref).attr('d',ln).attr('fill','none').attr('stroke','#a3a3a3').attr('stroke-width',1.5).attr('stroke-dasharray','6,4').attr('opacity',0.5);g.append('text').attr('x',iW-2).attr('y',yS(0.95)).attr('text-anchor','end').attr('font-size','10px').attr('fill','#a3a3a3').text('a=1, b=0');g.append('line').attr('x1',0).attr('y1',yS(0.5)).attr('x2',iW).attr('y2',yS(0.5)).attr('stroke','#a3a3a3').attr('stroke-width',1).attr('stroke-dasharray','5,5');const curve=g.append('path').attr('fill','none').attr('stroke','#0d6e6e').attr('stroke-width',3);const dot=g.append('circle').attr('r',5).attr('fill','#0d6e6e');const lbl=g.append('text').attr('font-size','11px').attr('fill','#0d6e6e').attr('font-weight','600');function upd(a,b){const d=[];for(let z=-6;z<=6;z+=0.1)d.push({z,y:1/(1+Math.exp(-(a*z+b)))});curve.datum(d).attr('d',ln);const mx=a!==0?-b/a:0;if(a!==0&&mx>=-6&&mx<=6){dot.attr('cx',xS(mx)).attr('cy',yS(0.5)).attr('opacity',1);lbl.attr('x',xS(mx)+8).attr('y',yS(0.56)).text(\`(\${mx.toFixed(1)}, 0.5)\`).attr('opacity',1);}else{dot.attr('opacity',0);lbl.attr('opacity',0);}renderEq(a,b);}const ctrls=wrap.append('div').style('display','flex').style('gap','24px').style('padding','8px 16px').style('font-size','13px').style('font-family','system-ui, sans-serif').style('color','#57534e').style('background','#f5f5f4').style('border-radius','0 0 6px 6px');function mkS(p,lab,mn,mx,st,ini,cb){const r=p.append('div').style('display','flex').style('align-items','center').style('gap','8px').style('flex','1');r.append('span').style('font-weight','600').style('min-width','90px').text(lab);const inp=r.append('input').attr('aria-label',lab).attr('type','range').attr('min',mn).attr('max',mx).attr('step',st).attr('value',ini).style('flex','1').style('accent-color','#0d6e6e').style('cursor','pointer');const v=r.append('span').style('min-width','32px').style('text-align','right').style('font-weight','700').style('color','#0d6e6e').text(ini.toFixed(1));inp.on('input',function(){const n=+this.value;v.text(n.toFixed(1));cb(n);});}let A=1,B=0;mkS(ctrls,'a (steepness)',-3,3,0.1,1,v=>{A=v;upd(A,B);});mkS(ctrls,'b (shift)',-5,5,0.1,0,v=>{B=v;upd(A,B);});upd(1,0);" }
\`\`\`

### The Complete Model

Logistic regression combines a linear function with the sigmoid:

$$P(y=1|x) = \\sigma(w^T x + b) = \\frac{1}{1 + e^{-(w^T x + b)}}$$

The **decision boundary** occurs where $P(y=1|x) = 0.5$, which happens when $w^T x + b = 0$.

So logistic regression is really just linear regression on log-odds, mapped back to probability through the sigmoid.

The word “regression” refers to the linear model we fit to the log odds.

## Mathematics

\`\`\`learninglab
{
  "kind": "odds"
}
\`\`\`

### Read the graph

At a score of zero, the odds are $e^0=1$. Both classes have the same probability.

A score of about 1.10 gives odds near 3 to 1. That’s three chances in four, or 75%. Move to −1.10 and the probability drops to about 25%.

### Interpreting Coefficients

Before we learn how to find the best weights, let's understand what they mean. Since we model log-odds as a linear function, each weight has a clean interpretation.

A one-unit increase in feature $x_j$ adds $w_j$ to the log-odds. In terms of odds:

$$\\text{odds ratio} = e^{w_j}$$

| Coefficient w | Odds ratio (e to the w) | Interpretation |
|-------------------|----------------------|----------------|
| -1.0 | 0.37 | Each unit increase reduces odds by 63% |
| 0 | 1.0 | No effect on odds |
| 0.5 | 1.65 | Each unit increase raises odds by 65% |
| 1.0 | 2.72 | Each unit increase nearly triples the odds |

[sidenote: This interpretability is one of logistic regression's biggest practical advantages over black-box models. You can tell a doctor: "each 10-year increase in age doubles the odds of the disease."]

### Finding the Best Weights

We have the model shape. Now: how do we find weights that fit the data?

We could minimize squared error after applying the sigmoid. The resulting objective can have local minima.

Another approach is to ask which weights make the observed labels most likely.

This is **maximum likelihood estimation**. For independent observations, multiply the probabilities the model assigns to the observed labels.

For a single example $(x_i, y_i)$:

$$P(y_i | x_i; w) = \\hat{p}_i^{y_i} (1-\\hat{p}_i)^{1-y_i}$$

[note: When y=1, this becomes just p̂. When y=0, it becomes (1-p̂). A compact way to write "probability of the correct label."]

Drag the weight slider below. Watch how the sigmoid shifts, and how the likelihood (product of correct-label probabilities) changes. The best weight is where the likelihood peaks:

\`\`\`d3
{
  "width": 700,
  "height": 420,
  "code": "const W=700,H=340,margin={top:10,right:40,bottom:40,left:55};const iW=W-margin.left-margin.right,iH=H-margin.top-margin.bottom;d3.select(container).selectAll('*').remove();const wrap=d3.select(container).style('display','flex').style('flex-direction','column');const svg=wrap.append('svg').attr('width',W).attr('height',H).attr('viewBox',\`0 0 \${W} \${H}\`);svg.append('rect').attr('width',W).attr('height',H).attr('fill','#fafaf9');const g=svg.append('g').attr('transform',\`translate(\${margin.left},\${margin.top})\`);const pts=[{x:1,y:0},{x:2,y:0},{x:3,y:0},{x:5,y:1},{x:6,y:1},{x:7,y:1}];const xS=d3.scaleLinear().domain([0,8]).range([0,iW]);const yS=d3.scaleLinear().domain([-0.1,1.1]).range([iH,0]);g.append('g').attr('opacity',0.12).call(d3.axisLeft(yS).tickSize(-iW).tickFormat(''));g.append('g').attr('transform',\`translate(0,\${iH})\`).attr('opacity',0.12).call(d3.axisBottom(xS).tickSize(-iH).tickFormat(''));g.append('g').call(d3.axisLeft(yS).ticks(5)).selectAll('text').attr('fill','#57534e');g.append('g').attr('transform',\`translate(0,\${iH})\`).call(d3.axisBottom(xS).ticks(8)).selectAll('text').attr('fill','#57534e');g.append('line').attr('x1',0).attr('y1',yS(0.5)).attr('x2',iW).attr('y2',yS(0.5)).attr('stroke','#a3a3a3').attr('stroke-width',1).attr('stroke-dasharray','3,3');const curve=g.append('path').attr('fill','none').attr('stroke','#0d6e6e').attr('stroke-width',2.5);const probLines=pts.map(()=>g.append('line').attr('stroke-width',2).attr('stroke-dasharray','4,3'));const dotsPt=g.selectAll('.dp').data(pts).enter().append('circle').attr('cx',d=>xS(d.x)).attr('cy',d=>yS(d.y)).attr('r',7).attr('fill',d=>d.y===0?'#3b82f6':'#ef4444').attr('stroke','#fff').attr('stroke-width',2);const likBar=g.append('rect').attr('x',iW-30).attr('width',20).attr('fill','#0d6e6e').attr('rx',3).attr('opacity',0.8);const likLabel=g.append('text').attr('x',iW-20).attr('text-anchor','middle').attr('font-size','11px').attr('fill','#0d6e6e').attr('font-weight','600');const eqText=svg.append('text').attr('x',W/2).attr('y',20).attr('text-anchor','middle').attr('font-size','13px').attr('fill','#57534e');function upd(w){const b=-w*4;const sigmoid=x=>1/(1+Math.exp(-(w*x+b)));const sd=[];for(let x=0;x<=8;x+=0.1)sd.push({x,y:sigmoid(x)});const ln=d3.line().x(d=>xS(d.x)).y(d=>yS(d.y)).curve(d3.curveBasis);curve.attr('d',ln(sd));let lik=1;pts.forEach((p,i)=>{const pr=sigmoid(p.x);const correctP=p.y===1?pr:1-pr;lik*=correctP;probLines[i].attr('x1',xS(p.x)).attr('x2',xS(p.x)).attr('y1',yS(p.y)).attr('y2',yS(sigmoid(p.x))).attr('stroke',correctP>0.5?'#22c55e':'#ef4444').attr('opacity',0.6);});const barH=Math.max(2,lik*iH);likBar.attr('y',yS(0)-barH).attr('height',barH);likLabel.attr('y',yS(0)-barH-6).text(\`L=\${lik.toFixed(4)}\`);eqText.text(\`w = \${w.toFixed(1)}, b = \${b.toFixed(1)}   →   Likelihood = \${lik.toFixed(4)}\`);}const ctrls=wrap.append('div').style('display','flex').style('align-items','center').style('gap','12px').style('padding','8px 50px').style('font-size','13px').style('font-family','system-ui').style('color','#57534e').style('background','#f5f5f4').style('border-radius','0 0 6px 6px');ctrls.append('span').style('font-weight','600').style('min-width','90px').text('Weight (w)');const inp=ctrls.append('input').attr('aria-label','Weight (w)').attr('type','range').attr('min',-2).attr('max',4).attr('step',0.1).attr('value',1).style('flex','1').style('accent-color','#0d6e6e').style('cursor','pointer');const valSpan=ctrls.append('span').style('min-width','36px').style('text-align','right').style('font-weight','700').style('color','#0d6e6e').text('1.0');inp.on('input',function(){const v=+this.value;valSpan.text(v.toFixed(1));upd(v);});upd(1);"
}
\`\`\`

### Cross-Entropy Loss

Take the negative logarithm of the likelihood. The result is **cross-entropy loss**. For a linear logit this loss is convex. Different weights can still give the same minimum if some features repeat information.

$$\\mathcal{L}(w) = -\\frac{1}{m}\\sum_{i=1}^m \\left[ y_i \\log(\\hat{p}_i) + (1-y_i)\\log(1-\\hat{p}_i) \\right]$$

\`\`\`d3
{
  "width": 700,
  "height": 400,
  "code": "const width=700,height=400;const margin={top:50,right:50,bottom:60,left:60};const innerWidth=width-margin.left-margin.right;const innerHeight=height-margin.top-margin.bottom;d3.select(container).selectAll('*').remove();const svg=d3.select(container).append('svg').attr('width',width).attr('height',height);svg.append('rect').attr('width',width).attr('height',height).attr('fill','#fafaf9');const g=svg.append('g').attr('transform',\`translate(\${margin.left},\${margin.top})\`);const xScale=d3.scaleLinear().domain([0.01,0.99]).range([0,innerWidth]);const yScale=d3.scaleLinear().domain([0,5]).range([innerHeight,0]);g.append('g').attr('opacity',0.15).call(d3.axisLeft(yScale).tickSize(-innerWidth).tickFormat(''));g.append('g').attr('transform',\`translate(0,\${innerHeight})\`).attr('opacity',0.15).call(d3.axisBottom(xScale).tickSize(-innerHeight).tickFormat(''));g.append('g').call(d3.axisLeft(yScale).ticks(5)).selectAll('text').attr('fill','#57534e');g.append('g').attr('transform',\`translate(0,\${innerHeight})\`).call(d3.axisBottom(xScale).ticks(5)).selectAll('text').attr('fill','#57534e');const lossY1=[];const lossY0=[];for(let p=0.01;p<=0.99;p+=0.01){lossY1.push({p,loss:-Math.log(p)});lossY0.push({p,loss:-Math.log(1-p)});}const lineY1=d3.line().x(d=>xScale(d.p)).y(d=>yScale(d.loss)).curve(d3.curveBasis);const lineY0=d3.line().x(d=>xScale(d.p)).y(d=>yScale(d.loss)).curve(d3.curveBasis);g.append('path').datum(lossY1).attr('d',lineY1).attr('fill','none').attr('stroke','#3b82f6').attr('stroke-width',3);g.append('path').datum(lossY0).attr('d',lineY0).attr('fill','none').attr('stroke','#ef4444').attr('stroke-width',3);svg.append('text').attr('x',width/2).attr('y',25).attr('text-anchor','middle').attr('font-size','16px').attr('font-weight','600').text('Cross-Entropy Loss by True Label');svg.append('text').attr('x',width/2).attr('y',height-10).attr('text-anchor','middle').attr('font-size','12px').attr('fill','#57534e').text('Predicted Probability p̂');const legend=g.append('g').attr('transform',\`translate(\${innerWidth-120},10)\`);legend.append('line').attr('x1',0).attr('y1',0).attr('x2',20).attr('y2',0).attr('stroke','#3b82f6').attr('stroke-width',3);legend.append('text').attr('x',25).attr('y',4).attr('font-size','11px').text('y=1: -log(p̂)');legend.append('line').attr('x1',0).attr('y1',20).attr('x2',20).attr('y2',20).attr('stroke','#ef4444').attr('stroke-width',3);legend.append('text').attr('x',25).attr('y',24).attr('font-size','11px').text('y=0: -log(1-p̂)');"
}
\`\`\`

**Intuition**: When $y=1$, we punish low predictions severely (blue curve shoots up). When $y=0$, we punish high predictions severely (red curve). The punishment grows without bound as predictions approach the wrong extreme.

### Gradient Descent

Unlike linear regression, there's no closed-form solution for the optimal weights. We use **gradient descent**: start with random weights, compute the gradient of the loss, and take a small step downhill. Repeat.

$$w := w - \\alpha \\nabla_w \\mathcal{L}(w)$$

The gradient has a remarkably simple form:

$$\\nabla_w \\mathcal{L} = \\frac{1}{m} \\sum_{i=1}^m (\\hat{p}_i - y_i) x_i$$

[sidenote: This is the same form as linear regression's gradient! The difference is that p̂ passes through the sigmoid instead of being linear.]

\`\`\`d3
{
  "width": 700,
  "height": 380,
  "code": "const W=700,H=300,margin={top:30,right:40,bottom:50,left:60};const iW=W-margin.left-margin.right,iH=H-margin.top-margin.bottom;d3.select(container).selectAll('*').remove();const wrap=d3.select(container).style('display','flex').style('flex-direction','column');const svg=wrap.append('svg').attr('width',W).attr('height',H).attr('viewBox',\`0 0 \${W} \${H}\`);svg.append('rect').attr('width',W).attr('height',H).attr('fill','#fafaf9');const g=svg.append('g').attr('transform',\`translate(\${margin.left},\${margin.top})\`);const xS=d3.scaleLinear().domain([-3,5]).range([0,iW]);const yS=d3.scaleLinear().domain([0,3]).range([iH,0]);g.append('g').attr('opacity',0.12).call(d3.axisLeft(yS).tickSize(-iW).tickFormat(''));g.append('g').attr('transform',\`translate(0,\${iH})\`).attr('opacity',0.12).call(d3.axisBottom(xS).tickSize(-iH).tickFormat(''));g.append('g').call(d3.axisLeft(yS).ticks(5)).selectAll('text').attr('fill','#57534e');g.append('g').attr('transform',\`translate(0,\${iH})\`).call(d3.axisBottom(xS).ticks(8)).selectAll('text').attr('fill','#57534e');svg.append('text').attr('x',W/2).attr('y',18).attr('text-anchor','middle').attr('font-size','14px').attr('font-weight','600').text('Gradient Descent on Loss Surface');svg.append('text').attr('x',W/2).attr('y',H-5).attr('text-anchor','middle').attr('font-size','11px').attr('fill','#57534e').text('Weight (w)');function loss(w){return 0.3*Math.pow(w-1.5,2)+0.5;}const lossData=[];for(let w=-3;w<=5;w+=0.05)lossData.push({w,l:loss(w)});const ln=d3.line().x(d=>xS(d.w)).y(d=>yS(d.l)).curve(d3.curveBasis);g.append('path').datum(lossData).attr('d',ln).attr('fill','none').attr('stroke','#8b5cf6').attr('stroke-width',3);function dLoss(w){return 0.6*(w-1.5);}const trail=g.append('path').attr('fill','none').attr('stroke','#0d6e6e').attr('stroke-width',1.5).attr('stroke-dasharray','4,3');const ball=g.append('circle').attr('r',8).attr('fill','#0d6e6e').attr('stroke','#fff').attr('stroke-width',2);const stepText=g.append('text').attr('font-size','11px').attr('fill','#0d6e6e').attr('font-weight','600');let animId=null;function animate(lr){if(animId)cancelAnimationFrame(animId);let w=-2;const history=[{w,l:loss(w)}];let step=0;ball.attr('cx',xS(w)).attr('cy',yS(loss(w)));trail.attr('d','');stepText.text('');function tick(){const grad=dLoss(w);w=w-lr*grad;const l=loss(w);history.push({w,l});step++;trail.attr('d',d3.line().x(d=>xS(d.w)).y(d=>yS(d.l))(history));ball.transition().duration(80).attr('cx',xS(w)).attr('cy',yS(l));stepText.attr('x',xS(w)+12).attr('y',yS(l)-4).text(\`step \${step}, w=\${w.toFixed(2)}\`);if(step<30&&Math.abs(grad)>0.01)animId=setTimeout(tick,120);else stepText.text(\`Converged: w=\${w.toFixed(2)}, loss=\${l.toFixed(3)}\`);}tick();}const ctrls=wrap.append('div').style('display','flex').style('align-items','center').style('gap','12px').style('padding','8px 50px').style('font-size','13px').style('font-family','system-ui').style('color','#57534e').style('background','#f5f5f4').style('border-radius','0 0 6px 6px');ctrls.append('span').style('font-weight','600').style('min-width','110px').text('Learning Rate (α)');const lrInp=ctrls.append('input').attr('aria-label','Learning Rate (α)').attr('type','range').attr('min',0.05).attr('max',2.5).attr('step',0.05).attr('value',0.5).style('flex','1').style('accent-color','#0d6e6e').style('cursor','pointer');const lrVal=ctrls.append('span').style('min-width','36px').style('text-align','right').style('font-weight','700').style('color','#0d6e6e').text('0.50');const runBtn=ctrls.append('button').text('Run').style('padding','5px 16px').style('font-size','13px').style('border','2px solid #0d6e6e').style('border-radius','6px').style('background','#0d6e6e').style('color','#fff').style('cursor','pointer').style('font-family','system-ui');lrInp.on('input',function(){lrVal.text((+this.value).toFixed(2));});runBtn.on('click',function(){animate(+lrInp.node().value);});animate(0.5);"
}
\`\`\`

Try different learning rates. Too small (0.05): the ball crawls. Too large (2.0+): it overshoots and bounces. The sweet spot depends on the problem.

### How does one coefficient change a probability?

Suppose a feature adds log 2 to the fitted score. Exponentiating gives a multiplier of two on the odds. A starting probability of 0.2 corresponds to odds of 1/4.

Doubling those odds gives 1/2. Convert back by dividing the odds by one plus the odds. The new probability is 1/3. Starting at 0.8 instead gives odds of 4 and then 8, or probability 8/9.

The same coefficient changes probability by different amounts at different starting scores. A linear term in the log odds gives a curved change on the probability scale.

## In Practice

### Decision Boundary

We have probabilities. Now we need to decide: class 0 or class 1? The decision boundary is where $P(y=1|x) = 0.5$.

\`\`\`d3
{
  "width": 700,
  "height": 450,
  "code": "const width=700,height=450;const margin={top:50,right:50,bottom:50,left:50};const innerWidth=width-margin.left-margin.right;const innerHeight=height-margin.top-margin.bottom;d3.select(container).selectAll('*').remove();const svg=d3.select(container).append('svg').attr('width',width).attr('height',height);svg.append('rect').attr('width',width).attr('height',height).attr('fill','#fafaf9');const g=svg.append('g').attr('transform',\`translate(\${margin.left},\${margin.top})\`);const xScale=d3.scaleLinear().domain([0,10]).range([0,innerWidth]);const yScale=d3.scaleLinear().domain([0,10]).range([innerHeight,0]);g.append('g').attr('opacity',0.15).call(d3.axisLeft(yScale).tickSize(-innerWidth).tickFormat(''));g.append('g').attr('transform',\`translate(0,\${innerHeight})\`).attr('opacity',0.15).call(d3.axisBottom(xScale).tickSize(-innerHeight).tickFormat(''));const classA=[{x:1,y:2},{x:2,y:3},{x:1.5,y:4},{x:2.5,y:2.5},{x:3,y:4.5},{x:2,y:5},{x:3.5,y:3},{x:2.5,y:6},{x:1,y:5.5}];const classB=[{x:7,y:6},{x:8,y:7},{x:7.5,y:8},{x:8.5,y:6.5},{x:9,y:7.5},{x:8,y:5},{x:6.5,y:7},{x:7,y:9},{x:9,y:8.5}];const resolution=40;const probData=[];for(let i=0;i<=resolution;i++){for(let j=0;j<=resolution;j++){const x=i/resolution*10;const y=j/resolution*10;const z=1.5*x-1.2*y-3;const p=1/(1+Math.exp(-z));probData.push({x,y,p});}}const colorScale=d3.scaleLinear().domain([0,0.5,1]).range(['#bfdbfe','#fafaf9','#fecaca']);g.selectAll('.cell').data(probData).enter().append('rect').attr('x',d=>xScale(d.x)-(innerWidth/resolution)/2).attr('y',d=>yScale(d.y)-(innerHeight/resolution)/2).attr('width',innerWidth/resolution+1).attr('height',innerHeight/resolution+1).attr('fill',d=>colorScale(d.p));g.append('line').attr('x1',xScale(2)).attr('y1',yScale(0)).attr('x2',xScale(10)).attr('y2',yScale(10)).attr('stroke','#0d6e6e').attr('stroke-width',3);g.selectAll('.classA').data(classA).enter().append('circle').attr('cx',d=>xScale(d.x)).attr('cy',d=>yScale(d.y)).attr('r',8).attr('fill','#3b82f6').attr('stroke','#fff').attr('stroke-width',2);g.selectAll('.classB').data(classB).enter().append('circle').attr('cx',d=>xScale(d.x)).attr('cy',d=>yScale(d.y)).attr('r',8).attr('fill','#ef4444').attr('stroke','#fff').attr('stroke-width',2);g.append('text').attr('x',xScale(7.5)).attr('y',yScale(3)).attr('text-anchor','middle').attr('font-size','13px').attr('fill','#b91c1c').attr('font-weight','500').text('P(y=1) > 0.5');g.append('text').attr('x',xScale(2.5)).attr('y',yScale(8)).attr('text-anchor','middle').attr('font-size','13px').attr('fill','#1d4ed8').attr('font-weight','500').text('P(y=1) < 0.5');svg.append('text').attr('x',width/2).attr('y',25).attr('text-anchor','middle').attr('font-size','16px').attr('font-weight','600').text('Logistic Regression Decision Boundary with Probability Gradient');"
}
\`\`\`

[sidenote: The white boundary marks a probability of 0.5. Darker red means a higher probability of class 1. Darker blue means a lower probability.]

### Threshold Tuning

Imagine you’re building a spam filter. What would happen if you raised the threshold from 0.5 to 0.9? Count how many real messages you save and how much spam gets through.

\`\`\`d3
{
  "width": 700,
  "height": 380,
  "code": "const W=700,H=300,margin={top:20,right:40,bottom:30,left:40};const iW=W-margin.left-margin.right,iH=H-margin.top-margin.bottom;d3.select(container).selectAll('*').remove();const wrap=d3.select(container).style('display','flex').style('flex-direction','column');const svg=wrap.append('svg').attr('width',W).attr('height',H).attr('viewBox',\`0 0 \${W} \${H}\`);svg.append('rect').attr('width',W).attr('height',H).attr('fill','#fafaf9');const g=svg.append('g').attr('transform',\`translate(\${margin.left},\${margin.top})\`);const samples=[{p:0.05,y:0},{p:0.12,y:0},{p:0.18,y:0},{p:0.22,y:0},{p:0.28,y:0},{p:0.33,y:0},{p:0.38,y:1},{p:0.42,y:0},{p:0.47,y:0},{p:0.52,y:1},{p:0.55,y:1},{p:0.61,y:0},{p:0.65,y:1},{p:0.72,y:1},{p:0.76,y:1},{p:0.81,y:1},{p:0.85,y:1},{p:0.89,y:1},{p:0.93,y:1},{p:0.97,y:1}];const xS=d3.scaleLinear().domain([0,1]).range([0,iW]);g.append('line').attr('x1',0).attr('y1',30).attr('x2',iW).attr('y2',30).attr('stroke','#e5e5e5').attr('stroke-width',2);const dots=g.selectAll('.dot').data(samples).enter().append('circle').attr('cx',d=>xS(d.p)).attr('cy',30).attr('r',8).attr('stroke','#fff').attr('stroke-width',2);const threshLine=g.append('line').attr('y1',10).attr('y2',50).attr('stroke','#0d6e6e').attr('stroke-width',3).attr('stroke-dasharray','6,3');const threshLabel=g.append('text').attr('y',8).attr('font-size','11px').attr('fill','#0d6e6e').attr('font-weight','600').attr('text-anchor','middle');const cmG=g.append('g').attr('transform',\`translate(\${iW/2-100},70)\`);const cmCells=[{label:'TP',x:0,y:0,color:'#22c55e'},{label:'FP',x:100,y:0,color:'#ef4444'},{label:'FN',x:0,y:50,color:'#f97316'},{label:'TN',x:100,y:50,color:'#3b82f6'}];const cmRects=cmCells.map(c=>{const cg=cmG.append('g').attr('transform',\`translate(\${c.x},\${c.y})\`);cg.append('rect').attr('width',95).attr('height',45).attr('rx',6).attr('fill',c.color).attr('opacity',0.15).attr('stroke',c.color).attr('stroke-width',1.5);cg.append('text').attr('x',48).attr('y',18).attr('text-anchor','middle').attr('font-size','11px').attr('fill',c.color).attr('font-weight','600').text(c.label);const val=cg.append('text').attr('x',48).attr('y',36).attr('text-anchor','middle').attr('font-size','16px').attr('fill',c.color).attr('font-weight','700');return val;});const metricsG=g.append('g').attr('transform',\`translate(\${iW/2-150},185)\`);const metricLabels=['Precision','Recall','F1'];const metricTexts=metricLabels.map((l,i)=>{const mg=metricsG.append('g').attr('transform',\`translate(\${i*100},0)\`);mg.append('text').attr('y',0).attr('font-size','11px').attr('fill','#57534e').attr('font-weight','600').text(l);return mg.append('text').attr('y',18).attr('font-size','16px').attr('fill','#0d6e6e').attr('font-weight','700');});function upd(t){threshLine.attr('x1',xS(t)).attr('x2',xS(t));threshLabel.attr('x',xS(t)).text(t.toFixed(2));dots.attr('fill',d=>d.p>=t?'#ef4444':'#3b82f6');let tp=0,fp=0,fn=0,tn=0;samples.forEach(s=>{const pred=s.p>=t?1:0;if(pred===1&&s.y===1)tp++;else if(pred===1&&s.y===0)fp++;else if(pred===0&&s.y===1)fn++;else tn++;});cmRects[0].text(tp);cmRects[1].text(fp);cmRects[2].text(fn);cmRects[3].text(tn);const prec=tp+fp>0?tp/(tp+fp):0;const rec=tp+fn>0?tp/(tp+fn):0;const f1=prec+rec>0?2*prec*rec/(prec+rec):0;metricTexts[0].text(prec.toFixed(2));metricTexts[1].text(rec.toFixed(2));metricTexts[2].text(f1.toFixed(2));}const ctrls=wrap.append('div').style('display','flex').style('align-items','center').style('gap','12px').style('padding','8px 50px').style('font-size','13px').style('font-family','system-ui').style('color','#57534e').style('background','#f5f5f4').style('border-radius','0 0 6px 6px');ctrls.append('span').style('font-weight','600').style('min-width','80px').text('Threshold');const inp=ctrls.append('input').attr('aria-label','Threshold').attr('type','range').attr('min',0.05).attr('max',0.95).attr('step',0.01).attr('value',0.5).style('flex','1').style('accent-color','#0d6e6e').style('cursor','pointer');const valSpan=ctrls.append('span').style('min-width','36px').style('text-align','right').style('font-weight','700').style('color','#0d6e6e').text('0.50');inp.on('input',function(){const v=+this.value;valSpan.text(v.toFixed(2));upd(v);});upd(0.5);"
}
\`\`\`

### Probability Calibration

Group the predictions near 70%. What fraction actually belongs to class 1? A well-calibrated model should get about 70% positives in this group. Check this on held-out data.

This plot uses illustrative values.

\`\`\`plotly
{
  "data": [
    {
      "x": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
      "y": [0.12, 0.19, 0.31, 0.38, 0.52, 0.58, 0.71, 0.79, 0.88],
      "name": "Logistic Regression",
      "type": "scatter",
      "mode": "lines+markers",
      "line": {"width": 3, "color": "#0d6e6e"},
      "marker": {"size": 10}
    },
    {
      "x": [0, 1],
      "y": [0, 1],
      "name": "Perfect Calibration",
      "type": "scatter",
      "mode": "lines",
      "line": {"width": 2, "color": "#a3a3a3", "dash": "dash"}
    }
  ],
  "layout": {
    "title": "Calibration Curve: Predicted vs Actual Probability",
    "xaxis": {"title": "Mean Predicted Probability"},
    "yaxis": {"title": "Fraction of Positives"},
    "height": 400,
    "legend": {"x": 0.05, "y": 0.95}
  }
}
\`\`\`

### Regularization

When features outnumber samples or when features are correlated, logistic regression can [overfit](/topic/overfitting-article). Regularization adds a penalty for large weights:

**L2 Regularization (Ridge)**:
$$\\mathcal{L}_{L2} = \\mathcal{L} + \\frac{\\lambda}{2}\\|w\\|_2^2$$

**L1 Regularization (Lasso)**:
$$\\mathcal{L}_{L1} = \\mathcal{L} + \\lambda\\|w\\|_1$$

[note: L1 can set a weight to zero. L2 usually keeps a small weight on each feature.]

\`\`\`d3
{
  "width": 700,
  "height": 350,
  "code": "const W=700,H=280,margin={top:30,right:20,bottom:30,left:20};d3.select(container).selectAll('*').remove();const wrap=d3.select(container).style('display','flex').style('flex-direction','column');const svg=wrap.append('svg').attr('width',W).attr('height',H).attr('viewBox',\`0 0 \${W} \${H}\`);svg.append('rect').attr('width',W).attr('height',H).attr('fill','#fafaf9');const trueCoefs=[2.5,-1.8,1.2,-0.8,0.3,0.1,-0.05,0.02];const labels=trueCoefs.map((_,i)=>\`w\${i+1}\`);const halfW=W/2-30;function drawBars(parent,x,title,getCoefs){const gg=parent.append('g').attr('transform',\`translate(\${x},\${margin.top})\`);gg.append('text').attr('x',halfW/2).attr('y',-12).attr('text-anchor','middle').attr('font-size','13px').attr('font-weight','600').attr('fill','#57534e').text(title);const barH=H-margin.top-margin.bottom;const yS=d3.scaleBand().domain(labels).range([0,barH]).padding(0.25);const xS=d3.scaleLinear().domain([-3,3]).range([0,halfW]);gg.append('line').attr('x1',xS(0)).attr('y1',0).attr('x2',xS(0)).attr('y2',barH).attr('stroke','#a3a3a3').attr('stroke-width',1);const bars=gg.selectAll('.bar').data(labels).enter().append('rect').attr('y',d=>yS(d)).attr('height',yS.bandwidth()).attr('rx',2);const vals=gg.selectAll('.val').data(labels).enter().append('text').attr('y',d=>yS(d)+yS.bandwidth()/2+4).attr('font-size','10px').attr('font-weight','600');gg.selectAll('.lab').data(labels).enter().append('text').attr('x',2).attr('y',d=>yS(d)+yS.bandwidth()/2+4).attr('font-size','10px').attr('fill','#78716c').text(d=>d);return function(lam){const c=getCoefs(lam);bars.data(c).attr('x',d=>d>=0?xS(0):xS(d)).attr('width',d=>Math.abs(xS(d)-xS(0))).attr('fill',d=>d>=0?'#0d6e6e':'#8b5cf6');vals.data(c).attr('x',d=>d>=0?xS(d)+3:xS(d)-3).attr('text-anchor',d=>d>=0?'start':'end').attr('fill',d=>d>=0?'#0d6e6e':'#8b5cf6').text(d=>d.toFixed(2));};}function l1Coefs(lam){return trueCoefs.map(c=>{const s=Math.sign(c);const v=Math.max(0,Math.abs(c)-lam*0.3);return s*v;});}function l2Coefs(lam){return trueCoefs.map(c=>c/(1+lam*0.3));}const updL1=drawBars(svg,20,'L1 (Lasso)',l1Coefs);const updL2=drawBars(svg,halfW+40,'L2 (Ridge)',l2Coefs);const ctrls=wrap.append('div').style('display','flex').style('align-items','center').style('gap','12px').style('padding','8px 50px').style('font-size','13px').style('font-family','system-ui').style('color','#57534e').style('background','#f5f5f4').style('border-radius','0 0 6px 6px');ctrls.append('span').style('font-weight','600').style('min-width','70px').text('λ');const inp=ctrls.append('input').attr('aria-label','λ').attr('type','range').attr('min',0).attr('max',10).attr('step',0.1).attr('value',0).style('flex','1').style('accent-color','#0d6e6e').style('cursor','pointer');const valSpan=ctrls.append('span').style('min-width','36px').style('text-align','right').style('font-weight','700').style('color','#0d6e6e').text('0.0');inp.on('input',function(){const v=+this.value;valSpan.text(v.toFixed(1));updL1(v);updL2(v);});updL1(0);updL2(0);"
}
\`\`\`

Raise the penalty and watch the small weights. Which ones reach zero first? Correlated features can share the work, so individual weights may move in either direction.

This plot uses illustrative values.

\`\`\`plotly
{
  "data": [
    {
      "x": [0.001, 0.01, 0.1, 1, 10, 100],
      "y": [2.5, 2.4, 2.1, 1.5, 0.6, 0.1],
      "name": "Feature 1",
      "type": "scatter",
      "mode": "lines+markers",
      "line": {"width": 2}
    },
    {
      "x": [0.001, 0.01, 0.1, 1, 10, 100],
      "y": [-1.8, -1.7, -1.5, -1.0, -0.4, -0.05],
      "name": "Feature 2",
      "type": "scatter",
      "mode": "lines+markers",
      "line": {"width": 2}
    },
    {
      "x": [0.001, 0.01, 0.1, 1, 10, 100],
      "y": [0.3, 0.28, 0.2, 0.1, 0.02, 0.001],
      "name": "Feature 3 (noise)",
      "type": "scatter",
      "mode": "lines+markers",
      "line": {"width": 2, "dash": "dash"}
    }
  ],
  "layout": {
    "title": "Coefficient Paths with L2 Regularization",
    "xaxis": {"title": "Regularization λ (log scale)", "type": "log"},
    "yaxis": {"title": "Coefficient Value"},
    "height": 400,
    "legend": {"x": 0.7, "y": 0.95}
  }
}
\`\`\`

### Multi-class Classification

For K classes, the **One-vs-Rest (OvR)** approach trains K binary classifiers, each distinguishing one class from all others:

\`\`\`d3
{
  "width": 700,
  "height": 300,
  "code": "const width=700,height=300;d3.select(container).selectAll('*').remove();const svg=d3.select(container).append('svg').attr('width',width).attr('height',height);svg.append('rect').attr('width',width).attr('height',height).attr('fill','#fafaf9');const classes=['A','B','C'];const colors=['#3b82f6','#22c55e','#f97316'];const boxWidth=180,boxHeight=80,gap=40;const startX=(width-3*boxWidth-2*gap)/2;classes.forEach((c,i)=>{const x=startX+i*(boxWidth+gap);const g=svg.append('g').attr('transform',\`translate(\${x},100)\`);g.append('rect').attr('width',boxWidth).attr('height',boxHeight).attr('rx',8).attr('fill',colors[i]).attr('opacity',0.15).attr('stroke',colors[i]).attr('stroke-width',2);g.append('text').attr('x',boxWidth/2).attr('y',35).attr('text-anchor','middle').attr('font-size','14px').attr('font-weight','600').attr('fill',colors[i]).text(\`Class \${c}\`);g.append('text').attr('x',boxWidth/2).attr('y',55).attr('text-anchor','middle').attr('font-size','12px').attr('fill','#57534e').text(\`vs Not \${c}\`);});svg.append('text').attr('x',width/2).attr('y',40).attr('text-anchor','middle').attr('font-size','16px').attr('font-weight','600').text('One-vs-Rest: Train K Binary Classifiers');svg.append('text').attr('x',width/2).attr('y',250).attr('text-anchor','middle').attr('font-size','12px').attr('fill','#57534e').text('Prediction: Choose class with highest probability');"
}
\`\`\`

**Multinomial logistic regression** gives each of the K classes a score. Softmax converts those scores into probabilities.

$$P(y=k|x) = \\frac{e^{w_k^T x}}{\\sum_{j=1}^K e^{w_j^T x}}$$

The denominator adds up the contributions of all the classes. The resulting probabilities sum to one.

[sidenote: Softmax ensures all class probabilities sum to 1, and the math naturally handles the multi-class case without training separate classifiers.]

This plot uses illustrative values.

\`\`\`plotly
{
  "data": [
    {
      "type": "heatmap",
      "z": [[0.7, 0.2, 0.1], [0.15, 0.75, 0.1], [0.1, 0.15, 0.75], [0.4, 0.35, 0.25]],
      "x": ["Class A", "Class B", "Class C"],
      "y": ["Sample 1", "Sample 2", "Sample 3", "Sample 4"],
      "colorscale": [[0, "#fff"], [1, "#0d6e6e"]],
      "showscale": true,
      "colorbar": {"title": "Probability"}
    }
  ],
  "layout": {
    "title": "Softmax Output: Probabilities Across Classes",
    "height": 350,
    "xaxis": {"title": "Predicted Class"},
    "yaxis": {"title": "Test Sample"}
  }
}
\`\`\`

### When to Use Logistic Regression

| Scenario | Recommendation |
|----------|---------------|
| Need interpretable model | Excellent choice |
| Need probability estimates | Excellent choice |
| Linear decision boundary sufficient | Good choice |
| High-dimensional sparse data (text) | Very effective |
| Complex non-linear patterns | Consider other methods |
| Very large dataset (>1M samples) | Fast and scalable |

This plot uses illustrative values.

\`\`\`plotly
{
  "data": [
    {
      "type": "scatterpolar",
      "r": [5, 4, 3, 5, 4, 5],
      "theta": ["Interpretability", "Probability Calibration", "Non-linear Patterns", "Speed", "Scalability", "Interpretability"],
      "fill": "toself",
      "name": "Logistic Regression",
      "line": {"color": "#0d6e6e"}
    },
    {
      "type": "scatterpolar",
      "r": [3, 3, 5, 3, 3, 3],
      "theta": ["Interpretability", "Probability Calibration", "Non-linear Patterns", "Speed", "Scalability", "Interpretability"],
      "fill": "toself",
      "name": "SVM (RBF)",
      "line": {"color": "#ef4444"}
    },
    {
      "type": "scatterpolar",
      "r": [2, 4, 5, 4, 5, 2],
      "theta": ["Interpretability", "Probability Calibration", "Non-linear Patterns", "Speed", "Scalability", "Interpretability"],
      "fill": "toself",
      "name": "Random Forest",
      "line": {"color": "#3b82f6"}
    }
  ],
  "layout": {
    "title": "Classifier Comparison (5 = Best)",
    "height": 450,
    "polar": {
      "radialaxis": {"visible": true, "range": [0, 5]}
    },
    "legend": {"x": 0.8, "y": 1}
  }
}
\`\`\`

**Feature Engineering Tips**:

1. **Scale features**: Logistic regression is sensitive to feature scales when using regularization
2. **Handle missing values**: Impute or create indicator features
3. **Encode categoricals**: One-hot encoding for nominal, ordinal encoding for ordered categories
4. **Polynomial features**: Add x² or x₁x₂ terms for non-linear boundaries

[sidenote: Adding polynomial features lets logistic regression learn non-linear boundaries while keeping interpretability of coefficients in the expanded feature space.]

### When classes separate perfectly

On a perfectly separated training set, making an unpenalized coefficient larger can keep improving the likelihood. If a fit gives extreme coefficients, inspect separation, leakage and feature scale before raising the iteration limit.

With more than two labels, you can combine several binary decisions. Compare the number of models needed by [one-vs-rest and one-vs-one classification](/topic/multiclass-article).

## Implementation

### Fit a logistic model with scikit-learn

Run this complete example: generate data, fit a model, examine coefficients, and visualize the decision boundary.

\`\`\`python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import make_classification
import matplotlib.pyplot as plt

# Generate 2D data for visualization
X, y = make_classification(n_samples=300, n_features=2, n_informative=2,
                           n_redundant=0, n_clusters_per_class=1,
                           random_state=42)

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Fit model
model = LogisticRegression(C=1.0, random_state=42)
model.fit(X_train_s, y_train)

# Results
y_pred = model.predict(X_test_s)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"\\nCoefficients: {model.coef_[0].round(3)}")
print(f"Intercept: {model.intercept_[0]:.3f}")
print(f"Odds ratios: {np.exp(model.coef_[0]).round(3)}")
print(f"\\n{classification_report(y_test, y_pred)}")

# Decision boundary plot
fig, ax = plt.subplots(1, 1, figsize=(8, 6))
xx, yy = np.meshgrid(np.linspace(X_train_s[:,0].min()-1, X_train_s[:,0].max()+1, 200),
                      np.linspace(X_train_s[:,1].min()-1, X_train_s[:,1].max()+1, 200))
Z = model.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
ax.contourf(xx, yy, Z, levels=20, cmap='RdBu_r', alpha=0.6)
ax.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)
ax.scatter(X_train_s[:,0], X_train_s[:,1], c=y_train, cmap='RdBu_r',
           edgecolors='white', s=50, zorder=5)
ax.set_title('Logistic Regression Decision Boundary')
ax.set_xlabel('Feature 1 (scaled)')
ax.set_ylabel('Feature 2 (scaled)')
plt.tight_layout()
plt.show()
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "logistic-regression-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "What is the output of the sigmoid function when z = 0?",
      "options": [
        "0",
        "0.5",
        "1",
        "Undefined"
      ],
      "correctAnswer": 1,
      "explanation": "σ(0) = 1/(1+e⁰) = 1/2 = 0.5. This is the default decision threshold."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "If a coefficient w_j = 0.7, what does e^0.7 ≈ 2.0 tell us?",
      "options": [
        "The feature doubles the probability",
        "The feature doubles the odds of the positive class",
        "The feature adds 2 to the prediction",
        "The feature is twice as important as others"
      ],
      "correctAnswer": 1,
      "explanation": "Increase one feature by a unit while holding the others fixed. This multiplies the odds by exp(wⱼ)."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "Why do we use cross-entropy loss instead of squared error for logistic regression?",
      "options": [
        "Cross-entropy is faster to compute",
        "Squared error produces a non-convex loss surface with local minima",
        "Squared error doesn't work with probabilities",
        "Cross-entropy always gives lower loss values"
      ],
      "correctAnswer": 1,
      "explanation": "Squared error with the sigmoid produces a bumpy, non-convex loss surface. Cross-entropy gives a convex surface with a single global minimum, making optimization reliable."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "Which regularization type can drive coefficients to exactly zero?",
      "options": [
        "L2 (Ridge)",
        "L1 (Lasso)",
        "Both equally",
        "Neither"
      ],
      "correctAnswer": 1,
      "explanation": "L1 regularization can set coefficients to exactly zero, effectively performing feature selection. L2 shrinks them toward zero but never reaches it."
    },
    {
      "id": "q5",
      "type": "multiple-choice",
      "question": "When would you lower the classification threshold below 0.5?",
      "options": [
        "When you want higher precision",
        "When false negatives are more costly than false positives",
        "When you have balanced classes",
        "When training accuracy is low"
      ],
      "correctAnswer": 1,
      "explanation": "Lowering the threshold catches more positives (higher recall) at the cost of more false positives (lower precision). This is useful when missing a positive case is dangerous, like in medical screening."
    },
    {
      "id": "odds-calculation",
      "type": "multiple-choice",
      "question": "What probability corresponds to odds of 4 to 1?",
      "options": [
        "40%",
        "25%",
        "80%"
      ],
      "correctAnswer": 2,
      "explanation": "Four successes for each failure gives four successes in five trials."
    }
  ],
  "passingScore": 60,
  "feedbackOnPass": "Excellent! You have a solid grasp of logistic regression.",
  "feedbackOnFail": "Review the sections where you had trouble and try again."
}
\`\`\`

## Summary

At a score of zero, the odds are $e^0=1$. Both classes have the same probability.

A score of about 1.10 gives odds near 3 to 1. That’s three chances in four, or 75%. Move to −1.10 and the probability drops to about 25%.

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
`;export{t as default};
