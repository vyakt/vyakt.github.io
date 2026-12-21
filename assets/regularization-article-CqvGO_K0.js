const t=`---
id: regularization-article
title: "Regularization: The Price of a Complicated Answer"
heroImage: /images/lessons/ridge.svg
description: How much should we let a curve bend to fit one observation? Adjust the penalty and watch the weights.
searchDescription: "Adjust a penalty on a flexible polynomial and watch the curve, coefficients and errors change. See when regularization helps a model generalize."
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
  - regularization
  - overfitting
timeline:
  - year: 1943
    title: Stability of Inverse Problems
    description: Asks when small measurement errors can ruin an answer
    authors:
      - Andrey Tikhonov
  - year: 1963
    title: The Method of Regularization
    description: A general recipe for problems with unstable answers
    authors:
      - Andrey Tikhonov
  - year: 1970
    title: Ridge Regression
    description: Accepts a little bias to steady the weights
    authors:
      - Hoerl
      - Kennard
    highlight: true
  - year: 1991
    title: Weight Decay Explained
    description: Shows why shrinking weights helps neural networks
    authors:
      - Krogh
      - Hertz
  - year: 1996
    title: Lasso
    description: Sets unhelpful weights to exactly zero
    authors:
      - Robert Tibshirani
  - year: 2005
    title: Elastic Net
    description: Combines the ridge and lasso penalties
    authors:
      - Zou
      - Hastie
  - year: 2014
    title: Dropout
    description: Switches off random units during training
    authors:
      - Srivastava
      - Hinton
      - Krizhevsky
      - Sutskever
      - Salakhutdinov
---

# Regularization: The Price of a Complicated Answer

## Prerequisites

[Linear Regression](/topic/linear-regression-article) · [Overfitting](/topic/overfitting-article)

## Evolution

### 1943: Stability of Inverse Problems

How can we tell what lies underground from measurements of gravity and electric current at the surface? In 1943 Andrey Tikhonov studied how sensitive the answer was to small measurement errors.

For the answer to mean anything, a slight change in the measurements must not lead to a completely different picture of what lies below. He studied when that stability can be guaranteed.

Often it cannot. Many different undergrounds explain nearly the same measurements, and noise decides between them.

In 1962 David Phillips published a numerical technique for one family of such problems, and in 1963 Tikhonov published a general method under the name that stuck: **regularization**. In that field, the ridge penalty is still called Tikhonov regularization.

### 1963: The Method of Regularization

Tikhonov added a penalty to stabilize solutions that changed sharply under small measurement errors.

### 1970: Ridge Regression

Arthur Hoerl and Robert Kennard met the same trouble through their work at the chemical company DuPont.

When measurements move together, they wrote, least squares weights often make no sense to a chemist or an engineer. Their fix was to estimate with

> "adding small positive quantities to the diagonal of X'X." (Hoerl and Kennard, 1970)

Those few words are the whole of ridge regression, as Mathematics shows. The name comes from *ridge analysis*, a method Hoerl had used earlier to draw the shape of curved surfaces, because the mathematics looks alike.

The idea was uncomfortable. The [Gauss–Markov theorem](/topic/linear-regression-article) says least squares is the best unbiased rule, and here were two researchers recommending a *biased* one on purpose. Their colleague Donald Marquardt later recalled that unbiasedness had become "enshrined", and that Kennard's memo with nearly all the results was already going around DuPont in 1963. He says he pushed them to publish. [sidenote: Hoerl and Kennard also proved that for any least squares problem of this kind, some positive amount of ridge has a lower average squared error in the weights. The catch is that the best amount depends on the true weights, which you do not know.]

### 1991: Weight Decay Explained

#### 1986 to 1991: Weight Decay

Neural network researchers found the same trick by another road. In the famous 1986 paper on back-propagation, Rumelhart, Hinton and Williams shrank every weight by 0.2% after each update.

They did it to make the network easier to interpret: a weight that stayed large had to be earning its place.

In 1991 Anders Krogh and John Hertz explained why this also improves predictions. Weight decay removes the parts of the weights that the data says nothing about, and dampens the effect of noise.

For plain gradient descent, weight decay and the ridge penalty are the same thing.

### 1996: Lasso

Ridge usually leaves a small weight on every feature. Reading a model with 500 weights takes some work.

We could choose a smaller set of features. A slight change in the training data can change which ones we pick.

Leo Breiman had proposed a method that did some of both. Inspired by it, Robert Tibshirani changed one symbol in the ridge penalty, from squares to absolute values. Of the result, the **lasso**, he wrote:

> "It produces interpretable models like subset selection and exhibits the stability of ridge regression." (Tibshirani, 1996)

### 2005: Elastic Net

#### 2005 and 2014

When several features carry the same information, the lasso tends to keep one and drop the others, almost at random. Hui Zou and Trevor Hastie mixed the two penalties so that related features stay or go together. They described their **elastic net** as "a stretchable fishing net that retains 'all the big fish'".

**Dropout**, described in full by Nitish Srivastava and colleagues in 2014, has no penalty term at all. During training it switches off random units of a neural network, so no unit can rely on one particular partner.

| Problem left over | What came next |
|---|---|
| Noise decides between many possible answers | Tikhonov's regularization, 1963 |
| Overlapping features make weights unstable | Ridge, 1970 |
| Ridge keeps every feature | Lasso, 1996 |
| Lasso picks one of a group and drops the rest | Elastic net, 2005 |
| Large neural networks memorize | Weight decay and dropout |

### 2014: Dropout

Dropout randomly switches off units during training. Different groups of units learn to make useful predictions.

## Intuition

### Turn Down the Wiggle

These 11 points come from a smooth curve (dashed) plus some noise. The model is a polynomial with nine weights, which is far more freedom than it needs. The bars on the right show its weights.

Slide the penalty up slowly and watch three things: the curve, the bars, and the two errors.

\`\`\`d3
{
  "width": 760,
  "height": 380,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst P=9,truth=x=>Math.sin(3*x),r=d3.randomLcg(.42),nz=d3.randomNormal.source(r)(0,.3);\\nconst X=d3.range(11).map(i=>-1+2*i/10),Y=X.map(x=>truth(x)+nz()),XT=d3.range(200).map(i=>-1+2*i/199),YT=XT.map(x=>truth(x)+nz());\\nconst pw=x=>d3.range(1,P+1).map(k=>x**k),F=X.map(pw),mu=d3.range(P).map(j=>d3.mean(F,f=>f[j])),my=d3.mean(Y);\\nconst solve=(A,b)=>{const n=b.length,M=A.map((q,i)=>[...q,b[i]]);for(let i=0;i<n;i++){let p=i;for(let k=i+1;k<n;k++)if(Math.abs(M[k][i])>Math.abs(M[p][i]))p=k;[M[i],M[p]]=[M[p],M[i]];for(let k=i+1;k<n;k++){const f=M[k][i]/M[i][i];for(let j=i;j<=n;j++)M[k][j]-=f*M[i][j];}}const z=Array(n);for(let i=n-1;i>=0;i--)z[i]=(M[i][n]-d3.sum(d3.range(i+1,n),j=>M[i][j]*z[j]))/M[i][i];return z;};\\nconst ridge=l=>{const A=d3.range(P).map(i=>d3.range(P).map(j=>d3.sum(F,f=>(f[i]-mu[i])*(f[j]-mu[j]))+(i===j?l:0))),b=d3.range(P).map(i=>d3.sum(F,(f,k)=>(f[i]-mu[i])*(Y[k]-my)));return solve(A,b);};\\nconst s=svg(box,720,330),x=d3.scaleLinear([-1.05,1.05],[45,470]),y=d3.scaleLinear([-2.2,2.2],[285,20]),bx=d3.scaleBand(d3.range(P),[535,705]).padding(.25),by=d3.scaleSymlog([-100,100],[285,20]).constant(1);\\nconst say=status(),c=row(),L=slider(c,'Penalty λ',-5,2,.25,-5),best=button(c,'Best on fresh points',1);\\nconst val=()=>L.v<=-5?0:10**L.v;\\nconst err=(w,xs,ys)=>d3.mean(xs,(q,i)=>(ys[i]-my-d3.sum(pw(q),(f,j)=>w[j]*(f-mu[j])))**2);\\nfunction draw(){const l=val(),w=ridge(l);s.selectAll('*').remove();frame(s,x,y,'x','y');const g=clipTo(s,x,y),q=d3.range(-1,1.001,.01);\\n  g.append('path').attr('d',d3.line().x(d=>x(d)).y(d=>y(truth(d)))(q)).attr('fill','none').attr('stroke',soft).attr('stroke-dasharray','5 5').attr('stroke-width',2);\\n  g.append('path').attr('d',d3.line().x(d=>x(d)).y(d=>y(Math.max(-9,Math.min(9,my+d3.sum(pw(d),(f,j)=>w[j]*(f-mu[j]))))))(q)).attr('fill','none').attr('stroke',teal).attr('stroke-width',3);\\n  X.forEach((d,i)=>g.append('circle').attr('cx',x(d)).attr('cy',y(Y[i])).attr('r',5.5).attr('fill',ink));\\n  s.append('text').attr('x',535).attr('y',14).attr('fill',soft).text('the nine weights');\\n  [-100,-10,0,10,100].forEach(t=>{s.append('line').attr('x1',535).attr('x2',705).attr('y1',by(t)).attr('y2',by(t)).attr('stroke',t?rule:soft);s.append('text').attr('x',528).attr('y',by(t)+5).attr('text-anchor','end').attr('fill',soft).text(num(t,0));});\\n  w.forEach((v,j)=>{const t=Math.max(-100,Math.min(100,v));s.append('rect').attr('x',bx(j)).attr('width',bx.bandwidth()).attr('y',Math.min(by(0),by(t))).attr('height',Math.abs(by(t)-by(0))).attr('fill',warm);s.append('text').attr('x',bx(j)+bx.bandwidth()/2).attr('y',306).attr('text-anchor','middle').attr('fill',soft).style('font-size','12px').text(j+1);});\\n  L.o.text(l?(l<.01?l.toExponential(0).replace('-','−'):+l.toPrecision(2)):'0');\\n  const a=err(w,X,Y),b=err(w,XT,YT);say.text('Average squared miss: '+a.toFixed(3)+' on the 11 points it was fitted to, '+b.toFixed(3)+' on 200 fresh points. '+(l===0?'With no penalty, the curve chases the noise.':l>=10?'Too much: the curve is being flattened.':'Largest weight: '+num(d3.max(w,Math.abs),1)+'.'));}\\nL.i.on('input',draw);best.on('click',()=>{let b=[1e9];for(let t=-5;t<=2;t+=.25){const e=err(ridge(t<=-5?0:10**t),XT,YT);if(e<b[0])b=[e,t];}L.i.node().value=b[1];draw();});draw();\\n"
}
\`\`\`

With no penalty the curve passes almost through every point, and large weights of opposite sign fight each other to make that happen. A small penalty ends the fight.

The fit to the old points gets slightly worse, and predictions for fresh points get clearly better. Too much penalty flattens everything.

[sidenote: The weights are drawn on a stretched scale, so a bar that looks twice as tall may be ten times larger.]

### The Idea in One Line

Ordinary training asks only how badly the model misses. Regularization adds a second term:

$$\\text{cost}(w) = \\underbrace{\\sum_{i=1}^m (y_i - \\hat{y}_i)^2}_{\\text{how badly it misses}} + \\lambda \\underbrace{\\,R(w)\\,}_{\\text{how complicated it is}}$$

The number $\\lambda \\geq 0$ is the **penalty strength**. At zero, you are back to ordinary least squares. As it grows, the weights are pulled harder towards zero.

Two choices of $R$ cover most of what you will meet:

| Name | Penalty | What it does |
|---|---|---|
| Ridge, or L2 | Sum of the squared weights | Shrinks every weight, removes none |
| Lasso, or L1 | Sum of the absolute weights | Shrinks, and sets some weights to exactly zero |

[sidenote: Here we add the squared errors. The linear regression lesson averages them. Divide the penalty by $m$ as well if you switch from the sum to the mean.]

### Why Would Small Weights Be Simpler?

A weight says how strongly the prediction reacts when a feature changes. Small weights mean a calm model: nudge the input and the output moves a little. Large weights mean that a tiny change in the input, or in the training data, can swing the answer. The [Overfitting](/topic/overfitting-article) lesson looks at the disease. This one is about the most common treatment.

## Mathematics

\`\`\`learninglab
{
  "kind": "ridge"
}
\`\`\`

### Read the graph

The five points in Linear Regression have mean input 3 and mean output 4. Subtract these means. The centered inputs have a sum of squares of 10.

The sum of the centered input and output products is 6. Least squares gives $6/10=0.6$. Ridge adds a penalty to the denominator. At $\\lambda=10$, the slope becomes $6/20=0.3$.

Throughout this tab, subtract the average from every feature and from $y$ first. Then the intercept drops out, and we need only the weights. The In Practice tab explains why that matters.

### Ridge: One Small Change to a Formula

Ridge regression minimizes

$$J(w) = \\|y - Xw\\|^2 + \\lambda\\|w\\|^2$$

Take the gradient of each part. The first is familiar from [Linear Regression](/topic/linear-regression-article), and the second is $2\\lambda w$:

$$\\nabla J(w) = -2X^T(y - Xw) + 2\\lambda w = 0$$

Collect the terms that contain $w$:

$$\\boxed{\\,(X^TX + \\lambda I)\\,w = X^Ty\\,} \\qquad \\hat{w}_{\\text{ridge}} = (X^TX + \\lambda I)^{-1}X^Ty$$

These are the normal equations with $\\lambda$ added along the diagonal, exactly as Hoerl and Kennard said.

That small change has a large effect. For any direction $v \\neq 0$ and any $\\lambda > 0$,

$$v^T(X^TX + \\lambda I)v = \\|Xv\\|^2 + \\lambda\\|v\\|^2 > 0$$

So the matrix can **always** be inverted, even when features are exact copies of each other, or when there are more features than examples. Least squares breaks down in both cases.

### What Ridge Shrinks, and What It Leaves Alone

$X^TX$ is symmetric, so it has perpendicular eigenvectors $q_j$ with eigenvalues $h_j \\geq 0$. A large $h_j$ means the data varies a lot in that direction, so the data has plenty to say about it. Along each direction, where $h_j > 0$, ridge multiplies the least squares answer by a simple factor:

$$q_j^T\\hat{w}_{\\text{ridge}} = \\frac{h_j}{h_j + \\lambda}\\; q_j^T\\hat{w}_{\\text{ls}}$$

Take $\\lambda = 1$. A direction with $h = 10$ keeps 91% of its size, and one with $h = 0.1$ keeps only 9%. Ridge trusts the directions where the data is strong, and mutes those where it is mostly guessing.

### Lasso: Why It Reaches Zero

Now use absolute values:

$$J(w) = \\|y - Xw\\|^2 + \\lambda\\sum_{j=1}^d |w_j|$$

Look at one weight on its own. Suppose that without a penalty it would be $a$, and scale things so that the loss is $(w - a)^2$. Compare the two penalties:

\`\`\`d3
{
  "width": 760,
  "height": 324,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nlet a=1.2;const two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','12px'),panel=t=>{const f=two.append('div').style('flex','1 1 280px');f.append('div').style('font-weight','600').text(t);return svg(f,440,320);};\\nconst A=panel('Ridge: loss + λw²'),B=panel('Lasso: loss + λ|w|'),say=status(),c=row(),S=slider(c,'No-penalty w',-2,2,.1,1.2),L=slider(c,'Penalty λ',0,5,.1,1);\\nconst x=d3.scaleLinear([-2.6,2.6],[45,425]),y=d3.scaleLinear([0,8],[270,15]);\\nfunction one(s,pen,w,l){s.selectAll('*').remove();frame(s,x,y,'weight w','cost');const g=clipTo(s,x,y),q=d3.range(-2.6,2.61,.02),p=(f,col,wd,da)=>g.append('path').attr('d',d3.line().x(v=>x(v)).y(v=>y(Math.min(30,f(v))))(q)).attr('fill','none').attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',da);\\n  const loss=v=>(v-a)**2,tot=v=>loss(v)+l*pen(v);p(loss,soft,2,null);p(v=>l*pen(v),warm,2,'5 4');p(tot,teal,3.5,null);\\n  g.append('line').attr('x1',x(a)).attr('x2',x(a)).attr('y1',y(0)).attr('y2',y(0)-12).attr('stroke',soft).attr('stroke-width',3);\\n  g.append('line').attr('x1',x(w)).attr('x2',x(w)).attr('y1',y(0)).attr('y2',y(tot(w))).attr('stroke',teal).attr('stroke-dasharray','3 3');\\n  s.append('circle').attr('cx',x(w)).attr('cy',y(tot(w))).attr('r',7).attr('fill',teal).attr('stroke','var(--background)').attr('stroke-width',2);}\\nfunction draw(){a=S.v;const l=L.v,r=a/(1+l),t=Math.sign(a)*Math.max(Math.abs(a)-l/2,0);one(A,v=>v*v,r,l);one(B,v=>Math.abs(v),t,l);S.o.text(num(a,1));L.o.text(l.toFixed(1));\\n  say.text('Grey is the loss, orange the penalty, teal the sum. Ridge settles at '+num(r)+', lasso at '+(t===0?'exactly 0':num(t))+'. '+(t===0&&a!==0?'The kink at zero has caught the lasso weight. Ridge gets close to zero, but never lands on it.':l===0?'With no penalty they agree.':'Push λ further and see which one reaches zero.'));}\\nS.i.on('input',draw);L.i.on('input',draw);draw();\\n"
}
\`\`\`

For **ridge**, the cost is $(w-a)^2 + \\lambda w^2$. Its slope is zero at

$$w = \\frac{a}{1 + \\lambda}$$

This is a fraction of $a$. However large $\\lambda$ gets, the fraction never becomes zero.

For the **lasso**, the cost is $(w-a)^2 + \\lambda|w|$. The absolute value has a corner at zero, so take the cases one at a time.

- If $w > 0$, the slope is $2(w - a) + \\lambda$. It is zero at $w = a - \\lambda/2$, which is really positive only if $a > \\lambda/2$.
- If $w < 0$, the slope is $2(w - a) - \\lambda$. It is zero at $w = a + \\lambda/2$, which is really negative only if $a < -\\lambda/2$.
- If $a$ lies between $-\\lambda/2$ and $\\lambda/2$, neither side has a flat spot. The cost rises in both directions from zero, so the best weight is exactly $0$.

Put together, this rule is called **soft-thresholding**:

$$w = \\operatorname{sign}(a)\\,\\max\\left(|a| - \\frac{\\lambda}{2},\\; 0\\right)$$

Ridge takes a percentage. The lasso takes a fixed fee, and a weight that cannot pay the fee is gone.

[sidenote: The reason is the slope of the penalty near zero. For $w^2$ the slope fades to nothing as $w$ approaches zero, so there is no push left to finish the job. For $|w|$ the push stays the same all the way.]

### Solving the Lasso

With many overlapping features there is no closed formula. But if all weights except one are held still, the problem is the one we just solved. Let $r_j$ be the misses when feature $j$ is left out of the model. Then

$$w_j \\leftarrow \\frac{\\operatorname{sign}(c_j)\\,\\max\\left(|c_j| - \\lambda/2,\\; 0\\right)}{\\sum_i x_{ij}^2}, \\qquad c_j = \\sum_i x_{ij}\\,r_{ij}$$

Update each weight in turn and repeat until nothing moves. This is **coordinate descent**, and the cost is convex, so it ends at the best answer. Setting every weight to zero is best as soon as $\\lambda \\geq 2\\max_j|x_j^Ty|$.

### The Circle and the Diamond

There is another way to see it. Instead of charging for size, set a **budget** $t$ and find the best weights within it:

$$\\min_w \\|y - Xw\\|^2 \\quad \\text{subject to} \\quad \\sum_j w_j^2 \\leq t^2 \\quad \\text{or} \\quad \\sum_j |w_j| \\leq t$$

Every $\\lambda$ matches some budget, so the two versions give the same family of answers. With two weights the ridge budget is a circle and the lasso budget is a diamond.

The rings join weights that miss by equal amounts. The answer is where the smallest ring touches the shape.

Tighten the budget. Then drag the black dot around and compare the two shapes:

\`\`\`d3
{
  "width": 760,
  "height": 500,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nlet C=[2.2,.7],lasso=true;const s=svg(box,720,470),x=d3.scaleLinear([-2.3,3.7],[20,700]),y=d3.scaleLinear([-1.75,2.4],[465,0]);\\nconst say=status(),c=row(),bl=button(c,'Lasso: diamond'),br=button(c,'Ridge: circle'),T=slider(c,'Budget t',.2,3,.05,1);\\nconst a11=1,a22=1.5,a12=.55,Q=(u,v)=>{const p=u-C[0],q=v-C[1];return a11*p*p+2*a12*p*q+a22*q*q;};\\nconst at=(th,t)=>{const u=Math.cos(th),v=Math.sin(th),r=lasso?t/(Math.abs(u)+Math.abs(v)):t;return [r*u,r*v];};\\nconst ev=(()=>{const tr=a11+a22,dt=a11*a22-a12*a12,h=Math.sqrt(tr*tr/4-dt);return [tr/2+h,tr/2-h];})(),ang=.5*Math.atan2(2*a12,a11-a22)*180/Math.PI;\\nfunction ring(k,col,wd,da){const sc=x(1)-x(0),sy=y(0)-y(1);s.append('g').attr('transform','translate('+x(C[0])+','+y(C[1])+') scale('+sc+','+(-sy)+') rotate('+ang+')').append('ellipse').attr('rx',Math.sqrt(k/ev[0])).attr('ry',Math.sqrt(k/ev[1])).attr('fill','none').attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',da).attr('vector-effect','non-scaling-stroke');}\\nfunction draw(){const t=T.v;s.selectAll('*').remove();[[bl,lasso],[br,!lasso]].forEach(([b,on])=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on));\\n  const size=lasso?Math.abs(C[0])+Math.abs(C[1]):Math.hypot(...C);let w=C;\\n  if(size>t){let b=[1e9];d3.range(0,2*Math.PI,.0005).concat([0,Math.PI/2,Math.PI,-Math.PI/2]).forEach(h=>{const p=at(h,t),q=Q(...p);if(q<b[0]-1e-9)b=[q,p];});w=b[1].map(v=>Math.abs(v)<.004?0:v);}\\n  s.append('path').attr('d',d3.line()(d3.range(0,2*Math.PI+.01,Math.PI/180).map(h=>{const p=at(h,t);return [x(p[0]),y(p[1])];}))).attr('fill',teal).attr('fill-opacity',.14).attr('stroke',teal).attr('stroke-width',2.5);\\n  s.append('path').attr('d','M'+x(-2.3)+' '+y(0)+'H'+x(3.7)+'M'+x(0)+' '+y(-1.75)+'V'+y(2.4)).attr('stroke',soft);s.append('text').attr('x',696).attr('y',y(0)+20).attr('text-anchor','end').attr('fill',soft).text('weight 1');s.append('text').attr('x',x(0)+8).attr('y',16).attr('fill',soft).text('weight 2');\\n  const k=Q(...w);[.25,1,2.25,4,6.25,9].forEach(q=>ring(q,rule,1.5,null));if(k>1e-4)ring(k,warm,2.5,null);\\n  s.append('circle').attr('class','ols').attr('cx',x(C[0])).attr('cy',y(C[1])).attr('r',9).attr('fill',ink).style('cursor','grab');s.append('text').attr('x',x(C[0])+14).attr('y',y(C[1])-10).attr('fill',ink).text('no penalty');\\n  s.append('circle').attr('cx',x(w[0])).attr('cy',y(w[1])).attr('r',8).attr('fill',warm).attr('stroke','var(--background)').attr('stroke-width',2);\\n  T.o.text(t.toFixed(2));const z=w.map(v=>v===0);say.text('Best allowed weights: ('+num(w[0])+', '+num(w[1])+'). '+(size<=t?'The budget is larger than needed, so nothing changes.':z[0]||z[1]?'The ring touches a corner, so one weight is exactly zero.':lasso?'The ring touches a flat side, so both weights survive. Drag the black dot or tighten the budget.':'A circle has no corners, so both weights shrink and neither is removed.'));}\\nbl.on('click',()=>{lasso=true;draw();});br.on('click',()=>{lasso=false;draw();});T.i.on('input',draw);\\ns.style('touch-action','pan-y').call(d3.drag().container(function(){return this;}).on('start drag',e=>{C=[Math.max(-2,Math.min(3.3,x.invert(e.x))),Math.max(-1.5,Math.min(2.2,y.invert(e.y)))];draw();}));draw();\\n"
}
\`\`\`

A diamond has corners, and the corners sit on the axes, where one weight is zero. With many features the shape has far more corners and edges, so landing on one is common.

A circle has no special points, so hitting an axis exactly would be a coincidence.

### Why a Biased Answer Can Be Better

Suppose $y = Xw + \\varepsilon$, where the noise has variance $\\sigma^2$. Least squares is right on average. Ridge is not: it is pulled towards zero.

But judge an estimate by its average squared distance from the truth, and the error splits in two:

$$\\mathbb{E}\\,\\|\\hat{w} - w\\|^2 = \\underbrace{\\mathbb{E}\\,\\|\\hat{w} - \\mathbb{E}\\hat{w}\\|^2}_{\\text{spread}} + \\underbrace{\\|\\mathbb{E}\\hat{w} - w\\|^2}_{\\text{bias}^2}$$

Here are 300 simulated datasets with two features that nearly copy each other. Each dot is the pair of weights fitted to one dataset:

\`\`\`d3
{
  "width": 760,
  "height": 440,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst r=d3.randomLcg(.31),N=d3.randomNormal.source(r)(0,1),m=20,rho=.95,W=[1,1.6],sd=1.1;\\nlet e=d3.range(m).map(()=>N()),f=d3.range(m).map(()=>N());const X=e.map((v,i)=>[v,rho*v+Math.sqrt(1-rho*rho)*f[i]]);\\nconst g11=d3.sum(X,v=>v[0]**2),g22=d3.sum(X,v=>v[1]**2),g12=d3.sum(X,v=>v[0]*v[1]);\\nconst B=d3.range(300).map(()=>{const q=[0,0];X.forEach(v=>{const t=v[0]*W[0]+v[1]*W[1]+sd*N();q[0]+=v[0]*t;q[1]+=v[1]*t;});return q;});\\nconst est=(b,l)=>{const a=g11+l,d=g22+l,D=a*d-g12*g12;return [(d*b[0]-g12*b[1])/D,(a*b[1]-g12*b[0])/D];};\\nconst mean=[g11*W[0]+g12*W[1],g12*W[0]+g22*W[1]],parts=l=>{const M=est(mean,l),a=g11+l,d=g22+l,D=a*d-g12*g12,I=[[d/D,-g12/D],[-g12/D,a/D]],G=[[g11,g12],[g12,g22]];let v=0;for(let i=0;i<2;i++)for(let j=0;j<2;j++)for(let k=0;k<2;k++)v+=I[i][j]*G[j][k]*I[k][i];return {M,b:(M[0]-W[0])**2+(M[1]-W[1])**2,v:sd*sd*v};};\\nconst s=svg(box,720,400),x=d3.scaleLinear([-2.6,4.6],[45,470]),y=d3.scaleLinear([-1.4,4.8],[350,15]);\\nconst say=status(),c=row(),L=slider(c,'Penalty λ',0,20,.1,0),b=button(c,'Smallest total error',1);const p0=parts(0);\\nfunction draw(){const l=L.v,p=parts(l);s.selectAll('*').remove();frame(s,x,y,'weight 1','weight 2');const g=clipTo(s,x,y);\\n  B.forEach(q=>{const w=est(q,l);g.append('circle').attr('cx',x(w[0])).attr('cy',y(w[1])).attr('r',3).attr('fill',teal).attr('fill-opacity',.4);});\\n  g.append('circle').attr('cx',x(p.M[0])).attr('cy',y(p.M[1])).attr('r',7).attr('fill',warm).attr('stroke','var(--background)').attr('stroke-width',2);g.append('path').attr('d','M'+(x(W[0])-14)+' '+y(W[1])+'h28M'+x(W[0])+' '+(y(W[1])-14)+'v28').attr('stroke',ink).attr('stroke-width',2.5);\\n  const h=d3.scaleLinear([0,p0.v],[0,290]);s.append('text').attr('x',540).attr('y',20).attr('fill',soft).text('average squared error');\\n  s.append('rect').attr('x',560).attr('width',90).attr('y',350-h(p.v)).attr('height',h(p.v)).attr('fill',teal).attr('fill-opacity',.55);s.append('rect').attr('x',560).attr('width',90).attr('y',350-h(p.v)-h(p.b)).attr('height',h(p.b)).attr('fill',warm);\\n  s.append('line').attr('x1',540).attr('x2',670).attr('y1',350).attr('y2',350).attr('stroke',soft);s.append('text').attr('x',605).attr('y',372).attr('text-anchor','middle').attr('fill',soft).text('spread + bias²');\\n  L.o.text(l.toFixed(1));say.text('Spread '+p.v.toFixed(2)+' + bias² '+p.b.toFixed(2)+' = '+(p.v+p.b).toFixed(2)+'. '+(l===0?'Plain least squares: centered on the truth (black cross), but scattered widely.':p.b>p.v?'Now the bias is the larger part.':'The average estimate (orange) has moved a little. The cloud has tightened a lot.'));}\\nL.i.on('input',draw);b.on('click',()=>{const q=d3.least(d3.range(0,20.05,.1),l=>{const p=parts(l);return p.b+p.v;});L.i.node().value=q;draw();});draw();\\n"
}
\`\`\`

With no penalty the dots form a long streak. Many pairs of weights have nearly the same sum. Raise the ridge penalty a little and watch the streak shorten.

You give up some accuracy on average and gain far more in steadiness: the total error falls from 1.52 to 0.22 at the best setting.

### A Penalty Is a Belief

The Linear Regression lesson showed that least squares finds the most likely weights when the noise follows a bell curve.

Now add what you believed before seeing any data: that each weight is probably not far from zero, with its own bell curve of variance $\\tau^2$. By Bayes' rule, the probability of the weights after seeing the data is

$$p(w \\mid X, y) \\;\\propto\\; \\exp\\left(-\\frac{\\|y - Xw\\|^2}{2\\sigma^2}\\right)\\exp\\left(-\\frac{\\|w\\|^2}{2\\tau^2}\\right)$$

Take the negative logarithm and multiply by $2\\sigma^2$:

$$\\|y - Xw\\|^2 + \\frac{\\sigma^2}{\\tau^2}\\|w\\|^2 + \\text{constant}$$

That is ridge regression, with $\\lambda = \\sigma^2/\\tau^2$. Noisy data or a firm belief in small weights both call for a larger penalty. If the belief has the shape of a **Laplace** distribution instead, with its sharp peak at zero, the same steps give the lasso. The [Probability](/topic/probability-article) lesson covers Bayes' rule itself.

### Work it out by hand

The same five points as in the Linear Regression lesson, so you can compare.

**Data.** $(1, 2),\\ (2, 4),\\ (3, 5),\\ (4, 4),\\ (5, 5)$

**Step 1: center the data.** The averages are $\\bar{x} = 3$ and $\\bar{y} = 4$. After subtracting them, two sums are all we need:

$$\\sum x_i^2 = 4 + 1 + 0 + 1 + 4 = 10$$

$$\\sum x_i y_i = 4 + 0 + 0 + 0 + 2 = 6$$

**Step 2: no penalty.** The slope is $6/10 = 0.6$, and the intercept is $4 - 0.6 \\times 3 = 2.2$.

**Step 3: ridge with λ = 5.** Add the penalty to the bottom of the fraction:

$$w = \\frac{6}{10 + 5} = 0.4, \\qquad b = 4 - 0.4 \\times 3 = 2.8$$

**Step 4: lasso with λ = 4.** Take half the penalty off the top:

$$w = \\frac{6 - 2}{10} = 0.4, \\qquad b = 2.8$$

Both penalties happen to give the same line. They part ways when the penalty grows:

| Penalty λ | Ridge slope | Lasso slope | Squared misses, ridge | Squared misses, lasso |
|---|---|---|---|---|
| 0 | 0.600 | 0.600 | 2.40 | 2.40 |
| 2 | 0.500 | 0.500 | 2.50 | 2.50 |
| 5 | 0.400 | 0.350 | 2.80 | 3.03 |
| 8 | 0.333 | 0.200 | 3.11 | 4.00 |
| 12 | 0.273 | 0.000 | 3.47 | 6.00 |
| 20 | 0.200 | 0.000 | 4.00 | 6.00 |

At $\\lambda = 12$ the lasso fee is $12/2 = 6$, exactly the size of the sum on top, so the slope becomes 0 and the model predicts the average. Ridge is still holding on at $\\lambda = 20$, and would be at 2,000.

**Step 5: was the penalty worth it?** The squared misses on these points only go up, as they must. To judge fairly, leave out one point, fit on the other four, predict the missing one, and average the squared misses over all five turns. For ridge:

| Penalty λ | 0 | 1 | 2 | 5 | 12 |
|---|---|---|---|---|---|
| Average squared miss on the left-out point | 1.456 | 1.426 | 1.426 | 1.472 | 1.580 |

The lowest error here occurs at a small positive penalty. With five points that estimate is uncertain. Try changing a reading before choosing a penalty.

### Two identical columns competing for credit

Suppose two identical inputs must contribute a total weight of 2. Assigning (2,0) or (1,1) leaves every prediction unchanged.

The squared penalties are 4 and 2. Ridge prefers the even split. The absolute penalties both equal 2, so Lasso can have many equally good solutions along that segment.

Even a small squared term breaks this tie in favor of sharing. This helps explain why Elastic Net can retain a group of closely related features together.

## In Practice

### Real Weights on a Leash

This dataset has ten measurements from 442 diabetes patients, and the goal is to predict how far the disease has progressed a year later.

Total cholesterol and LDL, one kind of cholesterol, are almost the same measurement here: their [correlation](/topic/covariance-article) is 0.90.

Start at the left, with almost no penalty, then move right:

\`\`\`d3
{
  "width": 760,
  "height": 440,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst G=[[1.0,0.1737,0.1851,0.3354,0.2601,0.2192,-0.0752,0.2038,0.2708,0.3017],[0.1737,1.0,0.0882,0.241,0.0353,0.1426,-0.3791,0.3321,0.1499,0.2081],[0.1851,0.0882,1.0,0.3954,0.2498,0.2612,-0.3668,0.4138,0.4462,0.3887],[0.3354,0.241,0.3954,1.0,0.2425,0.1855,-0.1788,0.2577,0.3935,0.3904],[0.2601,0.0353,0.2498,0.2425,1.0,0.8967,0.0515,0.5422,0.5155,0.3257],[0.2192,0.1426,0.2612,0.1855,0.8967,1.0,-0.1965,0.6598,0.3184,0.2906],[-0.0752,-0.3791,-0.3668,-0.1788,0.0515,-0.1965,1.0,-0.7385,-0.3986,-0.2737],[0.2038,0.3321,0.4138,0.2577,0.5422,0.6598,-0.7385,1.0,0.6179,0.4172],[0.2708,0.1499,0.4462,0.3935,0.5155,0.3184,-0.3986,0.6179,1.0,0.4647],[0.3017,0.2081,0.3887,0.3904,0.3257,0.2906,-0.2737,0.4172,0.4647,1.0]],C=[14.469,3.316,45.16,33.997,16.327,13.403,-30.401,33.147,43.576,29.453],M=442,N=['age','sex','body mass','blood pressure','cholesterol','LDL','HDL','chol./HDL','triglycerides','blood sugar'];\\nconst solve=l=>{const A=G.map((q,i)=>[...q.map((v,j)=>v+(i===j?l/M:0)),C[i]]),n=10;for(let i=0;i<n;i++)for(let k=0;k<n;k++)if(k!==i){const f=A[k][i]/A[i][i];for(let j=i;j<=n;j++)A[k][j]-=f*A[i][j];}return A.map((q,i)=>q[n]/q[i]);};\\nconst cd=(l,w0)=>{const w=w0.slice(),t=l/M/2;for(let n=0;n<3000;n++){let mx=0;for(let j=0;j<10;j++){const r=C[j]-d3.sum(G[j],(g,k)=>k===j?0:g*w[k]),v=Math.sign(r)*Math.max(Math.abs(r)-t,0);mx=Math.max(mx,Math.abs(v-w[j]));w[j]=v;}if(mx<1e-4)break;}return w;};\\nconst T=d3.range(1,5.001,.05),R=T.map(t=>solve(10**t));const S=[];let w=solve(0);T.forEach(t=>{w=cd(10**t,w);S.push(w);});\\nlet lasso=true;const hue=['#8b8b8b','#b45309','#0891b2','#7c3aed','#ea580c','#2563eb','#16a34a','#db2777','#dc2626','#65a30d'];\\nconst s=svg(box,720,400),x=d3.scaleLinear([1,5],[45,580]),y=d3.scaleLinear([-38,38],[350,15]);const say=status(),c=row(),bl=button(c,'Lasso'),br=button(c,'Ridge'),L=slider(c,'Penalty λ',1,5,.05,1);\\nfunction draw(){const P=lasso?S:R,k=Math.round((L.v-1)/.05),w=P[k];[[bl,lasso],[br,!lasso]].forEach(([b,on])=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on));\\n  s.selectAll('*').remove();const ax=s.append('g').attr('transform','translate(0,350)').call(d3.axisBottom(x).tickValues([1,2,3,4,5]).tickFormat(t=>d3.format(',')(10**t))).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate(45,0)').call(d3.axisLeft(y).ticks(5)).style('color',soft).style('font-size','13px');s.append('text').attr('x',580).attr('y',387).attr('text-anchor','end').attr('fill',soft).text('penalty λ');s.append('text').attr('x',53).attr('y',22).attr('fill',soft).text('weight');\\n  s.append('line').attr('x1',45).attr('x2',580).attr('y1',y(0)).attr('y2',y(0)).attr('stroke',soft);\\n  N.forEach((n,j)=>s.append('path').attr('d',d3.line()(T.map((t,i)=>[x(t),y(P[i][j])]))).attr('fill','none').attr('stroke',hue[j]).attr('stroke-width',2.5));\\n  s.append('line').attr('x1',x(L.v)).attr('x2',x(L.v)).attr('y1',15).attr('y2',350).attr('stroke',ink).attr('stroke-dasharray','4 4');\\n  const ord=d3.range(10).sort((a,b)=>w[b]-w[a]);ord.forEach((j,i)=>{const z=w[j]===0;s.append('circle').attr('cx',x(L.v)).attr('cy',y(w[j])).attr('r',4).attr('fill',hue[j]);s.append('rect').attr('x',592).attr('y',24+i*32).attr('width',10).attr('height',10).attr('fill',hue[j]).attr('opacity',z?.25:1);s.append('text').attr('x',607).attr('y',34+i*32).attr('fill',z?soft:ink).style('font-size','14px').text(N[j]);s.append('text').attr('x',607).attr('y',49+i*32).attr('fill',soft).style('font-size','12px').text(z?'0':num(w[j],1));});\\n  const l=10**L.v,n=w.filter(v=>v!==0).length;L.o.text(d3.format(',')(l<100?Math.round(l):+l.toPrecision(2)));say.text((lasso?'Lasso':'Ridge')+' keeps '+n+' of 10 measurements. Cholesterol has weight '+num(w[4],1)+' and LDL '+num(w[5],1)+'.'+(n<10?' Dropped: '+N.filter((q,j)=>w[j]===0).join(', ')+'.':lasso?'':' Ridge shrinks them all but drops none.'));}\\nbl.on('click',()=>{lasso=true;draw();});br.on('click',()=>{lasso=false;draw();});L.i.on('input',draw);draw();\\n"
}
\`\`\`

On the left, cholesterol has a weight of −36 and LDL has +21. Taken literally, one protects you and the other harms you, though they rise and fall together. Two large weights are cancelling each other.

A modest penalty ends that, and the story changes completely. Near $\\lambda = 5{,}000$ the lasso keeps five measurements: body mass, triglycerides, blood pressure, HDL and sex.

### Choosing λ

The training data cannot choose $\\lambda$, because it always prefers zero. Use **cross-validation**: hide a tenth of the data, fit on the rest, measure the error on the hidden part, and repeat until every part has been hidden once. The [Training and Test Data](/topic/training-test-data-article) lesson explains it in detail. This is the result for the lasso on the same patients:

\`\`\`d3
{
  "width": 760,
  "height": 402,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst D=[[31.6,2984,157,10],[50.1,2984,157,10],[79.4,2983,157,9],[126,2987,156,10],[200,2990,156,10],[316,2986,155,8],[501,2984,152,8],[794,2982,149,8],[1259,2985,143,7],[1995,3006,135,7],[3162,3040,127,6],[3981,3068,122,5],[5012,3118,119,5],[6310,3163,119,4],[7943,3221,118,4],[10000,3314,117,4],[12590,3461,117,4],[15850,3662,121,3],[19950,3952,129,2]];\\nconst bi=7,lim=D[bi][1]+D[bi][2];const s=svg(box,720,360),x=d3.scaleLog([28,23000],[60,700]),y=d3.scaleLinear([2700,4200],[300,20]);const say=status(),c=row(),K=slider(c,'Penalty λ',0,D.length-1,1,0),b1=button(c,'Lowest error'),b2=button(c,'One-standard-error rule',1);\\nfunction draw(){s.selectAll('*').remove();s.append('g').attr('transform','translate(0,300)').call(d3.axisBottom(x).tickValues([100,1000,10000]).tickFormat(d3.format(','))).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate(60,0)').call(d3.axisLeft(y).ticks(5)).style('color',soft).style('font-size','13px');s.append('text').attr('x',700).attr('y',337).attr('text-anchor','end').attr('fill',soft).text('penalty λ');s.append('text').attr('x',70).attr('y',26).attr('fill',soft).text('squared error on held-out patients');\\n  s.append('line').attr('x1',60).attr('x2',700).attr('y1',y(lim)).attr('y2',y(lim)).attr('stroke',warm).attr('stroke-dasharray','6 5').attr('stroke-width',2);s.append('text').attr('x',70).attr('y',y(lim)-26).attr('fill',warm).text('lowest error + one standard error');\\n  D.forEach((d,i)=>{s.append('line').attr('x1',x(d[0])).attr('x2',x(d[0])).attr('y1',y(d[1]-d[2])).attr('y2',y(d[1]+d[2])).attr('stroke',rule).attr('stroke-width',3);});\\n  s.append('path').attr('d',d3.line()(D.map(d=>[x(d[0]),y(d[1])]))).attr('fill','none').attr('stroke',soft).attr('stroke-width',2);\\n  D.forEach((d,i)=>s.append('circle').attr('cx',x(d[0])).attr('cy',y(d[1])).attr('r',i===K.v?9:4.5).attr('fill',i===K.v?teal:ink));\\n  const d=D[K.v];K.o.text(d3.format(',')(Math.round(d[0])));say.text('Error '+d3.format(',')(d[1])+', give or take '+d[2]+', using '+d[3]+' of 10 measurements. '+(K.v===bi?'This is the lowest point, but look how flat the curve is around it.':d[1]>lim?'Worse than the lowest by more than one standard error.':K.v===12?'The simplest model that is still within one standard error of the best.':'Within one standard error of the best.'));}\\nK.i.on('input',draw);b1.on('click',()=>{K.i.node().value=bi;draw();});b2.on('click',()=>{K.i.node().value=12;draw();});draw();\\n"
}
\`\`\`

This is an honest picture of a common case. With 442 patients and only ten features, the penalty hardly improves the predictions. What it buys is simplicity. The **one-standard-error rule** says: take the simplest model whose error is within one standard error of the best. Here that cuts ten measurements to five for almost no loss.

With few examples and many features, the gain in accuracy can be large. The second program in Implementation shows such a case.

### Scale First, and Spare the Intercept

**Put the features on the same scale.** The penalty sees only the size of a weight, and that depends on units. Measure a distance in kilometers instead of meters and its weight must become 1,000 times larger to say the same thing, so it pays a far higher price. Standardize each feature to mean 0 and standard deviation 1. Learn those two numbers from the training part only.

**Do not penalize the intercept.** It only sets the overall level. If you predict house prices and penalize the intercept, you are claiming that a typical house probably costs nothing. Libraries handle this for you, and centering the data does the same job by hand.

### Which One Should You Use?

| Situation | Try | Why |
|---|---|---|
| Most features matter a little | Ridge | Keeps them all and shares the credit |
| You expect only a few to matter | Lasso | Drops the rest |
| Groups of related features | Elastic net | Related features stay or go together |
| More features than examples | Any of the three | Plain least squares has no single answer |

The **elastic net** simply charges for both, $\\lambda_1\\sum_j|w_j| + \\lambda_2\\sum_j w_j^2$. To see the difference, we fitted two features that were nearly identical, where the true total effect was 2. Ridge gave 1.00 and 0.99. The lasso gave 1.93 and 0. The elastic net gave 0.97 and 0.96.

Be careful when you read a lasso result. "Dropped" does not mean "unimportant". It may only mean that a similar feature got there first.

### Regularization Without a Penalty

**Weight decay.** Run [gradient descent](/topic/gradient-descent-article) on a loss with the penalty $\\lambda\\|w\\|^2$ added, and each step becomes

$$w \\leftarrow (1 - 2\\eta\\lambda)\\,w - \\eta\\,\\nabla\\mathcal{L}(w)$$

Every step first shrinks the weights by a fixed percentage. With optimizers such as Adam, which rescale each step, adding a penalty and shrinking directly are no longer the same.

The variant called AdamW does the shrinking directly.

**Early stopping.** Start at zero and stop training before it finishes. Along a direction with curvature $h$, gradient descent has covered a fraction $1 - (1 - \\eta h)^t$ of the distance after $t$ steps. Strong directions arrive early and weak ones late, so stopping early mutes the weak ones, much like ridge.

**Dropout.** Switch off a random part of a neural network at each training step, then use the whole network to predict. It works like averaging many smaller networks.

**More data.** The best regularizer of all, when you can get it. The squared misses grow with every example and the penalty does not, so a fixed $\\lambda$ matters less and less.

[Support Vector Machines](/topic/svm-article) have a penalty built in too: a wide margin is the same thing as small weights.

### Test the stability of a selected name

Refit on several bootstrap samples. Count how often each related column receives a nonzero coefficient. Stable predictions can coexist with large changes in which individual name a sparse model selects.

## Implementation

### Ridge and Lasso From Scratch

This reproduces the worked example, then checks it against scikit-learn:

\`\`\`python
import numpy as np
from sklearn.linear_model import Ridge, Lasso

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 5, 4, 5], dtype=float)
X = x.reshape(-1, 1)
m = len(y)

def ridge(X, y, lam):
    # Centering first keeps the intercept out of the penalty
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ yc)
    return w, y.mean() - X.mean(axis=0) @ w

def lasso(X, y, lam, sweeps=500):
    # Coordinate descent: soft-threshold one weight at a time
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    w = np.zeros(X.shape[1])
    for _ in range(sweeps):
        for j in range(len(w)):
            miss = yc - Xc @ w + Xc[:, j] * w[j]   # miss without feature j
            c = Xc[:, j] @ miss
            w[j] = np.sign(c) * max(abs(c) - lam / 2, 0) / (Xc[:, j] @ Xc[:, j])
    return w, y.mean() - X.mean(axis=0) @ w

for name, fit, lam in [("ridge", ridge, 0), ("ridge", ridge, 5),
                       ("lasso", lasso, 4), ("lasso", lasso, 12)]:
    w, b = fit(X, y, lam)
    print(f"{name}  lambda = {lam:<3} w = {w[0]:.3f}  b = {b:.3f}")

# scikit-learn scales the penalties differently: see the note below
print("sklearn ridge:", Ridge(alpha=5).fit(X, y).coef_.round(3))
print("sklearn lasso:", Lasso(alpha=4 / (2 * m)).fit(X, y).coef_.round(3))
\`\`\`

**Watch the units of the penalty.** In scikit-learn, \`Ridge\` uses the sum of squared misses, so \`alpha\` is our $\\lambda$. \`Lasso\` divides the squared misses by $2m$, so its \`alpha\` is our $\\lambda/(2m)$. The same number means different things in the two classes.

### When Regularization Pays Off

Sixty examples, forty features, and only five of them matter. Each model picks its own penalty by cross-validation, and is then tested on 5,000 fresh examples:

\`\`\`python
import numpy as np
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
d = 40
true_w = np.zeros(d)
true_w[:5] = [3, -2, 2, 1.5, -1]          # the other 35 features do nothing

def make(m):
    X = rng.normal(size=(m, d))
    return X, X @ true_w + 2 * rng.normal(size=m)

X, y = make(60)
X_new, y_new = make(5000)                 # data the models have never seen

models = {
    "least squares": LinearRegression(),
    "ridge": RidgeCV(alphas=np.logspace(-2, 3, 50)),
    "lasso": LassoCV(cv=10),
    "elastic net": ElasticNetCV(l1_ratio=0.5, cv=10),
}
print("model           old data   new data   weights kept")
for name, model in models.items():
    pipe = make_pipeline(StandardScaler(), model).fit(X, y)
    old = np.mean((pipe.predict(X) - y) ** 2)
    new = np.mean((pipe.predict(X_new) - y_new) ** 2)
    print(f"{name:<14} {old:9.2f}  {new:9.2f}   {np.sum(model.coef_ != 0):6d} of {d}")
\`\`\`

The noise alone contributes an error of 4, so nothing can do better than that. Least squares looks the best on the old data and is by far the worst on the new.

The lasso wins, because its belief that most features are useless happens to be true here. It also keeps some of the useless ones: a nonzero weight is not proof that a feature matters.

Now give every feature a small real effect: replace the \`true_w[:5]\` line with \`true_w[:] = rng.normal(size=d) * 0.7\`, and run it again. Now ridge comes out ahead, because its belief fits the facts better.

## Test Yourself

\`\`\`quiz
{
  "id": "regularization-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "Why can the lasso set a weight to exactly zero, while ridge cannot?",
      "options": [
        "The lasso uses a larger λ",
        "The absolute value keeps pushing equally hard all the way to zero",
        "The lasso removes features before training",
        "Ridge does not penalize small datasets"
      ],
      "correctAnswer": 1,
      "explanation": "The slope of |w| does not fade near zero, so a weak weight is pushed all the way. The slope of w² fades to nothing, so ridge only gets close."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "You raise λ from zero to a small value. What happens to the error on the training data?",
      "options": [
        "It goes down",
        "It goes up or stays the same",
        "It becomes zero",
        "It always doubles"
      ],
      "correctAnswer": 1,
      "explanation": "Least squares already has the smallest possible training error. The penalty can only give some of that up. The hope is a lower error on new data."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "A feature measured in meters is converted to kilometers, and the model is ridge regression without standardizing. What happens?",
      "options": [
        "Nothing, predictions stay the same",
        "The feature is penalized more, because its weight must be 1,000 times larger",
        "The feature is penalized less",
        "The intercept absorbs the change"
      ],
      "correctAnswer": 1,
      "explanation": "The numbers become 1,000 times smaller, so the weight must be 1,000 times larger for the same effect, and it pays a much higher price. That is why you standardize first."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "The lasso drops LDL but keeps total cholesterol. What can you conclude?",
      "options": [
        "LDL has no effect on the disease",
        "LDL was measured badly",
        "The two carry similar information, and one was enough for the model",
        "The penalty was too small"
      ],
      "correctAnswer": 2,
      "explanation": "With features that nearly copy each other, the lasso tends to keep one and drop the rest. Being dropped is not evidence that a feature is unimportant."
    },
    {
      "id": "ridge-calculation",
      "type": "multiple-choice",
      "question": "What slope do you get with a penalty of 20?",
      "options": [
        "0.3",
        "0.2",
        "0.6"
      ],
      "correctAnswer": 1,
      "explanation": "Divide 6 by the new denominator of 30. This example uses a sum of squared errors."
    }
  ]
}
\`\`\`

## Summary

**Core ideas:**

- Regularization adds a price for large weights to the loss
- Ridge adds $\\lambda$ to the diagonal of $X^TX$, so there is always exactly one answer
- Lasso subtracts a fixed amount, so small weights become exactly zero
- Both accept a little bias in return for much less spread
- A penalty is the same as a prior belief that weights are small

**In practice:**

- Standardize the features, and leave the intercept out of the penalty
- Choose $\\lambda$ by cross-validation, never on the training error
- Use ridge to share credit, lasso to select, elastic net for related groups
- Do not read a dropped feature as an unimportant one

**Where to go next:**

- [Support Vector Machines](/topic/svm-article), where the penalty becomes a margin
- [Logistic Regression](/topic/logistic-regression-article), which needs a penalty when the classes separate perfectly

## Glossary

- **Ridge**. A penalty on the sum of squared weights.
- **Lasso**. A penalty on the sum of absolute weights.

## References

### The Originals

- Hoerl, A. E., & Kennard, R. W. (1970). [Ridge Regression: Biased Estimation for Nonorthogonal Problems](https://doi.org/10.1080/00401706.1970.10488634). *Technometrics*, 12(1), 55-67. The companion paper on applications follows it in the same issue.

- Tibshirani, R. (1996). [Regression Shrinkage and Selection via the Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x). *Journal of the Royal Statistical Society, Series B*, 58(1), 267-288. **Start here:** the first pages are clear, and Figure 2 is the diamond and the circle.

- Zou, H., & Hastie, T. (2005). [Regularization and Variable Selection via the Elastic Net](https://doi.org/10.1111/j.1467-9868.2005.00503.x). *Journal of the Royal Statistical Society, Series B*, 67(2), 301-320.

### Before Statistics Noticed

- Tikhonov, A. N. (1943). [On the Stability of Inverse Problems (PDF)](https://cs.uwaterloo.ca/~y328yu/classics/Tikhonov43.pdf). *Doklady*, 39(5). The first page explains the problem in plain words.

- Phillips, D. L. (1962). [A Technique for the Numerical Solution of Certain Integral Equations of the First Kind](https://doi.org/10.1145/321105.321114). *Journal of the ACM*, 9(1), 84-97.

- Tikhonov, A. N. (1963). [On the Solution of Ill-Posed Problems and the Method of Regularization](https://www.mathnet.ru/eng/dan28329). *Doklady Akademii Nauk SSSR*, 151(3), 501-504. In Russian.

### Neural Networks

- Krogh, A., & Hertz, J. A. (1991). [A Simple Weight Decay Can Improve Generalization](https://papers.nips.cc/paper/1991/hash/8eefcfdf5990e441f0fb6f3fad709e21-Abstract.html). *Advances in Neural Information Processing Systems*, 4.

- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html). *Journal of Machine Learning Research*, 15, 1929-1958.

- Loshchilov, I., & Hutter, F. (2017). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). *arXiv:1711.05101*. The paper behind AdamW.

### The History and the Data

- Marquardt, D. W. (1982). [This Week's Citation Classic (PDF)](https://garfield.library.upenn.edu/classics1983/A1983QE68900001.pdf). One page on how ridge regression spread through DuPont.

- The diabetes data comes from Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R. (2004). [Least Angle Regression](https://doi.org/10.1214/009053604000000067). *The Annals of Statistics*, 32(2), 407-499.

## Related Concepts

Compare the penalties in [ridge, lasso and elastic net](/topic/regularized-regression-article). Choose their strength with [cross-validation](/topic/cross-validation-article) to keep the test set independent.
`;export{t as default};
