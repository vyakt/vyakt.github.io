const t=`---
id: gradient-descent-article
title: "Gradient Descent: Finding the Bottom by Feel"
description: A step downhill can carry you past the bottom. Pick a starting point and see how far one step takes you.
searchDescription: "Pick a starting point on a loss surface and take a gradient descent step. Adjust the learning rate to see when a step overshoots the minimum."
heroImage: /images/descent.svg
duration: 55
difficulty: intermediate
estimatedReadTime: 55
authors:
  - name: Arun Ayyar
    github: oldmonkABA
    affiliation: Pratyaksha
date: 2026-12-13
tags:
  - machine-learning
  - optimization
  - gradient-descent
timeline:
  - year: 1847
    title: The Gradient Method
    description: A way to solve the equations of an orbit
    authors:
      - Augustin-Louis Cauchy
    highlight: true
  - year: 1951
    title: Stochastic Approximation
    description: Conditions under which noisy steps still converge
    authors:
      - Robbins
      - Monro
  - year: 1964
    title: Momentum
    description: The heavy-ball method speeds up long, narrow valleys
    authors:
      - Boris Polyak
  - year: 1983
    title: Accelerated Gradients
    description: A guaranteed faster rate for convex problems
    authors:
      - Yurii Nesterov
  - year: 1986
    title: Training Neural Networks
    description: Back-propagation supplies the gradients
    authors:
      - Rumelhart
      - Hinton
      - Williams
  - year: 2010
    title: Large-Scale Learning
    description: Explains why rough steps win on big data
    authors:
      - Léon Bottou
  - year: 2014
    title: Adam
    description: Adapts the step size for each weight separately
    authors:
      - Kingma
      - Ba
---

# Gradient Descent: Finding the Bottom by Feel

## Prerequisites

[Derivatives](/topic/derivatives-article) · [Loss Functions](/topic/loss-functions-article)

## Evolution

### 1847: The Gradient Method

Augustin-Louis Cauchy wanted to compute the orbit of a heavenly body. That meant solving several equations with six unknowns. The usual way was to eliminate one unknown after another until a single equation remained.

He pointed out that this often cannot be done, and that when it can, the last equation is usually a monster.

His alternative was short. Square each equation's error and add them up, so that the total is zero exactly when every equation holds. Then start from a guess and move each unknown a little against its own slope.

In Claude Lemaréchal's account of the paper, Cauchy promises that

> "smaller and smaller values of u will be found, which will converge to a minimal value of u."

He did not prove it. Today we know the promise depends on the step size, which is the subject of Mathematics.

### 1951: Stochastic Approximation

Herbert Robbins and Sutton Monro asked a different question. You run an experiment whose results are noisy, and you want the setting that gives a chosen result on average.

Must you repeat the experiment many times at each setting to average out the noise?

No. Take one noisy result, adjust, and move on, with steps that shrink over time like $1/n$. The noise cancels out along the way. Their paper is not about machine learning, but replace "one noisy experiment" with "one random example" and you have **stochastic gradient descent**.

### 1964: Momentum

#### 1964 and 1983: A Heavier Ball

Plain gradient descent has no memory. In a long, narrow valley it bounces from wall to wall and hardly moves along the floor. Boris Polyak's fix was to let each step keep part of the previous one, like a heavy ball that builds up speed. Steps along the floor add up, and steps between the walls cancel. This is **momentum**, and you can try it in the In Practice tab.

In 1983 Yurii Nesterov published a variant with a guarantee for every smooth convex problem. After $T$ steps plain gradient descent is guaranteed to be within about $1/T$ of the best loss.

His method gets within about $1/T^2$.

### 1983: Accelerated Gradients

Nesterov’s accelerated method uses the gradient at a look-ahead position. The previous movement helps determine that position.

### 1986: Training Neural Networks

A neural network can have thousands of weights, and for a long time nobody had a widely known, practical way to train the hidden ones.

David Rumelhart, Geoffrey Hinton and Ronald Williams showed what back-propagation could do: it computes the gradient for all the weights in one backward pass. What to do with the gradient?

They used Cauchy's rule and were frank about it. The method

> "does not converge as rapidly as methods which make use of the second derivatives, but it is much simpler..." (Rumelhart, Hinton and Williams, 1986)

Then they added momentum.

### 2010: Large-Scale Learning

#### 2010 to 2014: Big Data

Why did the crude method win? In 2010 Léon Bottou argued that the limit had changed. Data had grown faster than computers, so learning was now limited by "the computing time rather than the sample size".

When you cannot even read all your data, a rough step from a few examples beats a perfect step that takes all day.

In 2014 Diederik Kingma and Jimmy Ba introduced **Adam**, which combines momentum with a separate step size for each weight. It became a standard choice for training neural networks. [sidenote: A footnote in the paper says the order of the two authors was decided by a coin flip over a Google Hangout.]

| Problem left over | What came next |
|---|---|
| Each step needs all the data | Stochastic steps, 1951 |
| Slow in long, narrow valleys | Momentum, 1964 |
| Where do a network's gradients come from? | Back-propagation, 1986 |
| One step size for very different weights | Adam, 2014 |

### 2014: Adam

Adam keeps a running average of each gradient and its square. These estimates set a separate step size for each weight.

## Intuition

### Find the Bottom in Two Dimensions

Each oval joins positions with the same loss. The target is the centre. Place a starting point, then take a step. The dashed segment previews the next update.

\`\`\`learninglab
{"kind":"gradient-descent"}
\`\`\`

**Try to break it.** Leave the steepness at 8 and momentum at zero. Set the learning rate to 0.25. The vertical coordinate flips sign on each step without shrinking. Now increase the rate to 0.26. Why does one coordinate get worse while the other still improves?

The next experiment takes away one dimension so you can see exactly where the slope comes from.

### Roll the Ball to the Bottom

Here are five points and a line through the origin. The line has a single weight, its slope $w$. The curve on the right shows the loss for every possible slope.

Drag the ball to choose a start, pick a step size, and run it.

\`\`\`d3
{
  "width": 760,
  "height": 300,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst X=[.4,.8,1.2,1.6,2],Y=[.9,1,2.1,2.2,3.2],A=d3.mean(X,x=>x*x),B=d3.mean(X,(x,i)=>x*Y[i]),C=d3.mean(Y,y=>y*y);\\nconst L=w=>A*w*w-2*B*w+C,G=w=>2*A*w-2*B,best=B/A;\\nlet path=[-.2],timer=null;\\nconst pair=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','12px');\\nconst panel=t=>{const f=pair.append('div').style('flex','1 1 290px');f.append('div').style('font-weight','600').text(t);return f.append('svg').attr('viewBox','0 0 440 275').style('width','100%').style('display','block');};\\nconst sd=panel('The line, and how far it misses'),sl=panel('The loss for every slope w');\\nconst lx=d3.scaleLinear([-1,4.1],[40,425]),ly=d3.scaleLinear([0,12.5],[240,15]),dx=d3.scaleLinear([0,2.2],[40,425]),dy=d3.scaleLinear([0,4],[240,15]);\\nconst id='c'+Math.random().toString(36).slice(2);\\nconst say=box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst c=row(),lr=slider(c,'Step size η',.01,.65,.01,.05),one=button(c,'One step'),run=button(c,'Run 25 steps',1),reset=button(c,'Start over');\\nconst stop=()=>{clearInterval(timer);timer=null;run.text('Run 25 steps');};\\nconst at=()=>path[path.length-1];\\nconst axes=(s,x,y)=>{s.append('path').attr('d','M40 15V240H425').attr('fill','none').attr('stroke',soft);s.append('text').attr('x',425).attr('y',262).attr('text-anchor','end').attr('fill',soft).text(x);s.append('text').attr('x',47).attr('y',25).attr('fill',soft).text(y);};\\nfunction draw(){\\n  sd.selectAll('*').remove();sl.selectAll('*').remove();axes(sd,'x','y');axes(sl,'slope w','loss');\\n  const w=at(),q=Math.max(-40,Math.min(40,w));\\n  sd.append('clipPath').attr('id',id).append('rect').attr('x',40).attr('y',10).attr('width',385).attr('height',230);\\n  const g=sd.append('g').attr('clip-path','url(#'+id+')');\\n  X.forEach((x,i)=>g.append('line').attr('x1',dx(x)).attr('x2',dx(x)).attr('y1',dy(Y[i])).attr('y2',dy(q*x)).attr('stroke',warm).attr('stroke-dasharray','4 3'));\\n  g.append('line').attr('x1',dx(0)).attr('y1',dy(0)).attr('x2',dx(2.2)).attr('y2',dy(q*2.2)).attr('stroke',teal).attr('stroke-width',3);\\n  X.forEach((x,i)=>sd.append('circle').attr('r',5).attr('cx',dx(x)).attr('cy',dy(Y[i])).attr('fill',ink));\\n  sl.append('path').attr('d',d3.line().x(v=>lx(v)).y(v=>ly(L(v)))(d3.range(-1,4.11,.05))).attr('fill','none').attr('stroke',soft).attr('stroke-width',2);\\n  const seen=path.filter(v=>v>=-1&&v<=4.1);\\n  sl.append('path').attr('d',d3.line().x(v=>lx(v)).y(v=>ly(L(v)))(seen)).attr('fill','none').attr('stroke',teal).attr('stroke-dasharray','4 3');\\n  seen.forEach(v=>sl.append('circle').attr('r',3.5).attr('cx',lx(v)).attr('cy',ly(L(v))).attr('fill',teal));\\n  if(w>=-1&&w<=4.1)sl.append('circle').attr('class','ball').attr('r',10).attr('cx',lx(w)).attr('cy',ly(L(w))).attr('fill',teal).attr('stroke','var(--background)').attr('stroke-width',2).style('cursor','grab');\\n  else sl.append('text').attr('x',232).attr('y',130).attr('text-anchor','middle').attr('fill',warm).text('The ball has left the chart');\\n  lr.o.text(lr.v.toFixed(2));\\n  const n=path.length-1,e=Math.abs(w-best),e0=Math.abs(path[0]-best),r=1-2*A*lr.v,hit=path.findIndex(v=>Math.abs(v-best)<.02);\\n  let s='w = '+num(w,3)+', loss = '+num(L(w),3)+', gradient = '+num(G(w),3)+'. ';\\n  if(!n)s+='Drag the ball to choose a start, then take a step.';\\n  else if(Math.abs(r)>1&&e>e0)s+='Blowing up: every jump lands further from the bottom than the last.';\\n  else if(hit>=0)s+='Within 0.02 of the bottom after '+hit+(hit===1?' step.':' steps.');\\n  else s+=r<0?'Step '+n+': jumping from side to side.':'Step '+n+': still on the way down.';\\n  say.text(s);\\n}\\nconst step=()=>{const w=at();if(Math.abs(w)<1e6)path.push(w-lr.v*G(w));draw();};\\none.on('click',()=>{stop();step();});\\nrun.on('click',()=>{if(timer)return stop();path=[path[0]];let n=0;run.text('Pause');timer=setInterval(()=>{if(!container.isConnected)return stop();step();if(++n>=25)stop();},120);});\\nreset.on('click',()=>{stop();path=[-.2];draw();});\\nlr.i.on('input',()=>{stop();path=[path[0]];draw();});\\nsl.style('touch-action','pan-y').call(d3.drag().container(function(){return this;}).on('start drag',ev=>{stop();path=[Math.max(-1,Math.min(4.1,lx.invert(ev.x)))];draw();}));\\ndraw();\\n"
}
\`\`\`

Try to find three things:

- A step size so small that 25 steps are not enough
- One that jumps past the bottom but still gets there
- The exact point where it stops working

That last one is the interesting one. Somewhere between 0.56 and 0.57, slow settling turns into blowing up. Mathematics shows why the breaking point is exactly there.

### The Update Rule

Every step you just took used the same formula:

$$w_{t+1} = w_t - \\eta\\,\\nabla\\mathcal{L}(w_t)$$

The **gradient** $\\nabla\\mathcal{L}$ says which way is uphill and how steep it is, so we subtract it. The **step size** $\\eta$, also called the learning rate, says how far to go. [sidenote: Some texts write the learning rate as $\\alpha$, including our Logistic Regression article. Here it is $\\eta$, because $\\alpha$ is already taken by the multipliers in Support Vector Machines.]

### Where the Analogy Breaks

A walker in fog cannot leap across the valley and land higher on the other side. Gradient descent can, and you probably made it do so above.

The slope tells us which way to move. How far can we trust it?

## Mathematics

\`\`\`learninglab
{
  "kind": "step"
}
\`\`\`

### Read the graph

Let the loss be $w^2$. At $w=2$ the loss is 4. Its slope is also 4.

A learning rate of 0.25 moves the weight to $2-0.25(4)=1$. The new loss is 1. Double the rate and you reach zero in one step. Try doubling it again.

### The Problem

We have $m$ examples. Stack the inputs as rows of a matrix $X \\in \\mathbb{R}^{m \\times d}$ and the targets in $y \\in \\mathbb{R}^m$.

Linear regression looks for the weights $w \\in \\mathbb{R}^d$ that minimize the mean squared error:

$$\\min_{w}\\; \\mathcal{L}(w) = \\frac{1}{m}\\|Xw - y\\|^2 = \\frac{1}{m}\\sum_{i=1}^{m}\\left(x_i^T w - y_i\\right)^2$$

### Why Step Against the Gradient?

Close to the current point, a smooth loss looks like a flat slope. After a small move $\\delta$ it is

$$\\mathcal{L}(w + \\delta) \\approx \\mathcal{L}(w) + \\nabla \\mathcal{L}(w)^T \\delta$$

Among all moves of the same small length $\\|\\delta\\| = \\varepsilon$, which one lowers the loss most? By the Cauchy–Schwarz inequality,

$$\\nabla \\mathcal{L}^T \\delta \\;\\geq\\; -\\|\\nabla \\mathcal{L}\\|\\,\\|\\delta\\| = -\\varepsilon\\,\\|\\nabla \\mathcal{L}\\|$$

Equality holds only when $\\delta$ points exactly opposite to the gradient. So the steepest way down is

$$\\delta^* = -\\varepsilon\\,\\frac{\\nabla \\mathcal{L}}{\\|\\nabla \\mathcal{L}\\|}$$

That is the direction of the update rule. [sidenote: The rule does not fix the length of the step. It moves by $\\eta$ times the gradient, so steps shrink on their own as the slope flattens near the bottom.]

### The Gradient of the Squared Error

Write the miss on example $i$ as $r_i = x_i^T w - y_i$. Since $\\partial r_i / \\partial w_j = x_{ij}$, the chain rule gives

$$\\frac{\\partial \\mathcal{L}}{\\partial w_j} = \\frac{1}{m}\\sum_{i=1}^m 2\\,r_i\\,\\frac{\\partial r_i}{\\partial w_j} = \\frac{2}{m}\\sum_{i=1}^m x_{ij}\\,r_i$$

That sum is the $j$-th entry of $X^T r$. Stacking all $d$ entries:

$$\\nabla \\mathcal{L}(w) = \\frac{2}{m}X^T(Xw - y)$$

### How Far Can You Step?

Let $w^*$ be the best weights and $e_t = w_t - w^*$ the distance still to go. The curvature of the bowl is the **Hessian**:

$$H = \\frac{2}{m}X^TX$$

At the minimum the gradient is zero, so $X^TXw^* = X^Ty$. Substitute this into the gradient:

$$\\nabla \\mathcal{L}(w_t) = \\frac{2}{m}\\left(X^TXw_t - X^TXw^*\\right) = H(w_t - w^*) = He_t$$

Now subtract $w^*$ from both sides of the update rule:

$$e_{t+1} = e_t - \\eta H e_t = (I - \\eta H)\\,e_t$$

$H$ is symmetric, so it has perpendicular eigenvectors $q_j$ with eigenvalues $\\lambda_j$. Along each of those directions the error shrinks, or grows, on its own:

$$q_j^T e_t = (1 - \\eta\\lambda_j)^t\\; q_j^T e_0$$

Assume every $\\lambda_j > 0$, so there is a single best answer. Every direction has to shrink, which means $|1 - \\eta\\lambda_j| < 1$ for all $j$. The steepest direction, $\\lambda_{\\max}$, is the strictest:

$$\\boxed{\\,0 < \\eta < \\frac{2}{\\lambda_{\\max}}\\,}$$

That is the breaking point you found by hand. Along a direction with curvature λ, there are five possible behaviors. The last column is for the five points in Intuition, where λ = 3.52:

| Step size | Multiplier 1 − ηλ | What you see | For the five points |
|---|---|---|---|
| 0 < η < 1/λ | 0 to 1 | Slides down one side | Below 0.284 |
| η = 1/λ | 0 | Lands on the bottom in one step | 0.284 |
| 1/λ < η < 2/λ | −1 to 0 | Jumps across, but settles | 0.284 to 0.568 |
| η = 2/λ | −1 | Bounces forever | 0.568 |
| η > 2/λ | Below −1 | Blows up | Above 0.568 |

### Why You Should Scale Your Features

With several weights, one step size has to suit every direction. The steep direction limits $\\eta$, and the shallow one then crawls. How bad it gets depends on the **condition number** $\\kappa = \\lambda_{\\max}/\\lambda_{\\min}$.

What is the best fixed step size? The slowest direction sets the pace, so we minimize the worst multiplier:

$$\\min_\\eta\\;\\max\\left(|1 - \\eta\\lambda_{\\min}|,\\; |1 - \\eta\\lambda_{\\max}|\\right)$$

The first term falls as $\\eta$ grows, and the second eventually rises. The best point is where they meet, $1 - \\eta\\lambda_{\\min} = \\eta\\lambda_{\\max} - 1$, which gives

$$\\eta^* = \\frac{2}{\\lambda_{\\min} + \\lambda_{\\max}}, \\qquad \\|e_t\\| \\leq \\left(\\frac{\\kappa - 1}{\\kappa + 1}\\right)^{t}\\|e_0\\|$$

Stretch the bowl and watch the path start to zigzag:

\`\`\`d3
{
  "width": 760,
  "height": 340,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nbox.append('div').style('font-weight','600').text('The loss seen from above: each ring joins weights with equal loss');\\nconst s=box.append('svg').attr('viewBox','0 0 900 300').style('width','100%').style('display','block');\\nconst say=box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst c=row(),k=slider(c,'Stretch κ',1,40,1,15),h=slider(c,'η × λmax',.1,2.1,.01,1.8),b=button(c,'Use the best step size',1);\\nfunction draw(){\\n  const K=k.v,E=h.v,eta=E/K,x=u=>450+u*42,y=v=>150-v*42;s.selectAll('*').remove();\\n  [1,2.5,4.5,7,10,14,19,25,32,40].forEach(a=>s.append('ellipse').attr('cx',450).attr('cy',150).attr('rx',a*42).attr('ry',a*42/Math.sqrt(K)).attr('fill','none').attr('stroke',rule).attr('stroke-width',1.5));\\n  s.append('path').attr('d','M441 150H459M450 141V159').attr('stroke',ink).attr('stroke-width',2);\\n  let p=[[-9,2]];for(let i=0;i<60;i++){const [u,v]=p[p.length-1];if(Math.abs(v)>50)break;p.push([u*(1-eta),v*(1-E)]);}\\n  s.append('path').attr('d',d3.line().x(d=>x(d[0])).y(d=>y(d[1]))(p)).attr('fill','none').attr('stroke',teal).attr('stroke-width',1.8);\\n  p.forEach((d,i)=>s.append('circle').attr('cx',x(d[0])).attr('cy',y(d[1])).attr('r',i?3.5:8).attr('fill',teal));\\n  k.o.text(K);h.o.text(E.toFixed(2));\\n  let u=9,v=2,n=0;const goal=Math.hypot(u,v)*.01;while(n<9999&&Math.hypot(u,v)>goal&&v<1e6){u*=Math.abs(1-eta);v*=Math.abs(1-E);n++;}\\n  say.text(E>2?'Past the limit of 2: the steep direction blows up, even though the shallow one is fine.':n>=9999?'Exactly on the limit: the steep direction bounces forever.':n+(n===1?' step':' steps')+' to cover 99% of the distance. '+(K===1?'With round rings, every gradient points straight at the bottom.':E>1.3?'The path zigzags across the steep direction while it creeps along the shallow one.':'The steep direction settles quickly. Most steps go into the shallow one.'));\\n}\\nk.i.on('input',draw);h.i.on('input',draw);b.on('click',()=>{h.i.node().value=2*k.v/(1+k.v);draw();});draw();\\n"
}
\`\`\`

If one column is in rupees and another in years, their variances can differ by many orders of magnitude, and so can the $\\lambda_j$. Standardizing the columns usually brings $\\kappa$ down sharply.

Strongly correlated columns can still leave it high.

### When the Loss Is Not a Bowl

Most losses are not quadratic. Suppose only that the gradient cannot change too quickly: $\\|\\nabla\\mathcal{L}(u) - \\nabla\\mathcal{L}(v)\\| \\leq \\beta\\|u - v\\|$.

Such a function lies below a parabola that touches it at $w_t$:

$$\\mathcal{L}(w_t + \\delta) \\leq \\mathcal{L}(w_t) + \\nabla\\mathcal{L}(w_t)^T\\delta + \\frac{\\beta}{2}\\|\\delta\\|^2$$

Put in $\\delta = -\\eta\\nabla\\mathcal{L}(w_t)$ and collect terms to get the **descent lemma**:

$$\\mathcal{L}(w_{t+1}) \\leq \\mathcal{L}(w_t) - \\eta\\left(1 - \\frac{\\eta\\beta}{2}\\right)\\|\\nabla\\mathcal{L}(w_t)\\|^2$$

So the loss falls at every step while $\\eta < 2/\\beta$ and the gradient is not zero. It is the same limit as before, with $\\beta$ in the role of $\\lambda_{\\max}$.

What does that guarantee? Take $\\eta \\leq 1/\\beta$, so each step lowers the loss by at least $\\frac{\\eta}{2}\\|\\nabla\\mathcal{L}(w_t)\\|^2$. Adding up $T$ steps:

$$\\min_{t < T}\\|\\nabla\\mathcal{L}(w_t)\\|^2 \\leq \\frac{2\\left(\\mathcal{L}(w_0) - \\mathcal{L}_{\\min}\\right)}{\\eta T}$$

This needs no convexity, so it covers smooth neural network losses too. But it promises only a point where the gradient is small, which might be a saddle or a poor local minimum.

If $\\mathcal{L}$ is also convex, the result is stronger:

$$\\mathcal{L}(w_T) - \\mathcal{L}(w^*) \\leq \\frac{\\|w_0 - w^*\\|^2}{2\\eta T}$$

### Work it out by hand

Let's run gradient descent by hand on the five points from Intuition, with one weight and no intercept.

**Data.** $(0.4, 0.9)$, $(0.8, 1.0)$, $(1.2, 2.1)$, $(1.6, 2.2)$, $(2.0, 3.2)$

**The gradient.** Only two sums are needed:

$$\\sum x_i^2 = 8.8, \\qquad \\sum x_i y_i = 13.6$$

$$\\mathcal{L}'(w) = \\frac{2}{5}\\left(8.8\\,w - 13.6\\right) = 3.52\\,w - 5.44$$

**The answer and the limit.** Setting the gradient to zero gives the best slope, and the coefficient of $w$ is the curvature:

$$w^* = \\frac{13.6}{8.8} \\approx 1.545, \\qquad \\lambda = 3.52, \\qquad \\frac{2}{\\lambda} \\approx 0.568$$

**The steps.** Start at $w_0 = -0.2$ with $\\eta = 0.5$, just inside the limit. The first step is

$$w_1 = -0.2 - 0.5 \\times (-6.144) = 2.872$$

That jumps from one side of the bottom to the other. Carrying on:

| Step t | Weight | Loss | Gradient | Distance from the best |
|---|---|---|---|---|
| 0 | −0.200 | 5.418 | −6.144 | −1.745 |
| 1 | 2.872 | 3.153 | 4.669 | 1.327 |
| 2 | 0.537 | 1.845 | −3.549 | −1.008 |
| 3 | 2.312 | 1.090 | 2.697 | 0.766 |
| 4 | 0.963 | 0.653 | −2.050 | −0.582 |
| 5 | 1.988 | 0.401 | 1.558 | 0.443 |

**Check it against the theory.** Divide any distance by the one before it. Up to rounding, you always get the same number, $1 - \\eta\\lambda = 1 - 0.5 \\times 3.52 = -0.76$. The minus sign is the jump from side to side, and the 0.76 is the shrinking.

### What happens to two very different slopes?

Try the loss x² + 25y² starting at (1,1). Its gradient is (2,50). A step of 0.03 sends the coordinates to (0.94,−0.5).

The steep coordinate crosses zero, yet its magnitude falls by half. At a step of 0.05 it becomes −1.5. The next step takes it to 2.25 and the oscillation grows.

The steep multiplier is 1−50η. Its magnitude must be below one for convergence from this starting point. That makes 0.04 the upper boundary even though the shallow coordinate would accept a much larger step.

## In Practice

### How many examples per update?

### Read Everything, or Just Glance?

**Full-batch** descent studies all 200 examples before it moves. The **stochastic** version looks at one and moves at once. Give both the same reading budget and compare. The data here is simulated.

\`\`\`d3
{
  "width": 760,
  "height": 320,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst rnd=d3.randomLcg(.37),nrm=d3.randomNormal.source(rnd)(0,.45);\\nconst X=d3.range(200).map(()=>.2+1.8*rnd()),Y=X.map(x=>1.5*x+nrm()),a=d3.mean(X,x=>x*x),best=d3.mean(X,(x,i)=>x*Y[i])/a;\\nlet sg,fb;const sim=()=>{let q=-.2;sg=[q];for(let i=0;i<2000;i++){const j=Math.floor(rnd()*200);q-=.04*2*X[j]*(q*X[j]-Y[j]);sg.push(q);}q=-.2;fb=[q];for(let i=0;i<10;i++){q-=.2*2*a*(q-best);fb.push(q);}};sim();\\nconst key=box.append('div').style('font-weight','600');key.append('span').style('color',soft).text('━ Full batch   ');key.append('span').style('color',warm).text('━ One example at a time');\\nconst s=box.append('svg').attr('viewBox','0 0 900 300').style('width','100%').style('display','block');\\nconst say=box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst c=row(),m=slider(c,'Examples read',0,2000,10,200),again=button(c,'New random order');\\nconst x=d3.scaleLinear([0,2000],[50,880]),y=d3.scaleLinear([0,1.8],[255,25]).clamp(true),dist=v=>Math.abs(v-best);\\nfunction draw(){\\n  const n=m.v,f=Math.floor(n/200);s.selectAll('*').remove();\\n  s.append('path').attr('d','M50 20V255H880').attr('fill','none').attr('stroke',soft);\\n  s.append('text').attr('x',58).attr('y',24).attr('fill',soft).text('distance from the best slope');\\n  [0,500,1000,1500,2000].forEach(t=>s.append('text').attr('x',x(t)).attr('y',278).attr('text-anchor',t===2000?'end':'middle').attr('fill',soft).text(t));\\n  s.append('path').attr('d',d3.line().x((d,i)=>x(i)).y(d=>y(dist(d)))(sg.slice(0,n+1))).attr('fill','none').attr('stroke',warm).attr('stroke-width',1.8);\\n  let p='M'+x(0)+' '+y(dist(fb[0]));for(let i=1;i<=f;i++)p+='H'+x(i*200)+'V'+y(dist(fb[i]));\\n  s.append('path').attr('d',p+'H'+x(n)).attr('fill','none').attr('stroke',soft).attr('stroke-width',3);\\n  m.o.text(n);say.text('After '+n+' examples, full batch has taken '+f+(f===1?' step':' steps')+' and is '+dist(fb[f]).toFixed(3)+' away. One at a time has taken '+n+' and is '+dist(sg[n]).toFixed(3)+' away.');\\n}\\nm.i.on('input',draw);again.on('click',()=>{sim();draw();});draw();\\n"
}
\`\`\`

At first the quick glances win easily. Later, full batch catches up and sits still, while the stochastic version keeps jittering around the answer.

### Why Glancing Works

The full loss is an average over examples, $\\mathcal{L}(w) = \\frac{1}{m}\\sum_i \\ell_i(w)$. Pick one example $i$ uniformly at random and use its gradient alone. On average it points the right way:

$$\\mathbb{E}_i\\left[\\nabla \\ell_i(w)\\right] = \\frac{1}{m}\\sum_{i=1}^m \\nabla \\ell_i(w) = \\nabla \\mathcal{L}(w)$$

The price is noise. If one example has gradient variance $\\sigma^2(w)$, averaging a **mini-batch** of $B$ independent draws divides it by $B$:

$$\\mathrm{Var}\\left[\\frac{1}{B}\\sum_{i \\in \\text{batch}} \\nabla \\ell_i(w)\\right] = \\frac{\\sigma^2(w)}{B}$$

| Method | Examples per step | Gradient noise | With a small, fixed step size |
|---|---|---|---|
| Full batch | m | None | Settles at the minimum |
| Mini-batch | B | σ²/B | Hovers close to it |
| Stochastic | 1 | σ² | Hovers further away |

### Stopping the Jitter

To stop the hovering, shrink the step size over time. The classic Robbins–Monro conditions say how: the steps must be large enough in total to get there, and small enough for the noise to die out.

$$\\sum_{t} \\eta_t = \\infty, \\qquad \\sum_{t} \\eta_t^2 < \\infty$$

For example, $\\eta_t = \\eta_0/t$ satisfies both.

### Read the Loss Curve

Plot the loss while you train. Its shape tells you most of what you need to know. Here is mini-batch descent with 8 examples per step, on simulated data.

Try a very small step and then a large one. Find a rate where the model keeps bouncing near the minimum. Now switch on a schedule.

\`\`\`d3
{
  "width": 760,
  "height": 397,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst r=d3.randomLcg(.23),N=d3.randomNormal.source(r)(0,1),m=400,d=8,T=600,sc=d3.range(d).map(j=>1-.09*j),W=d3.range(d).map(()=>N()*1.5),X=d3.range(m).map(()=>sc.map(v=>v*N())),Y=X.map(x=>d3.sum(x,(v,j)=>v*W[j])+N());\\nconst order=d3.range(T*8).map(()=>Math.floor(r()*m)),loss=w=>{let t=0;for(let i=0;i<m;i++){let e=-Y[i];for(let j=0;j<d;j++)e+=X[i][j]*w[j];t+=e*e;}return t/m;};\\nconst G=d3.range(d).map(i=>d3.range(d).map(j=>d3.sum(X,x=>x[i]*x[j]))),C=d3.range(d).map(i=>d3.sum(X,(x,k)=>x[i]*Y[k]));let wb=Array(d).fill(0);for(let n=0;n<300;n++)for(let j=0;j<d;j++)wb[j]=(C[j]-d3.sum(G[j],(g,k)=>k===j?0:g*wb[k]))/G[j][j];const floor=loss(wb);\\nconst plans=[['Constant',()=>1],['Step drop',t=>t<.5?1:t<.75?.1:.01],['Cosine',t=>.5*(1+Math.cos(Math.PI*t))]];let k=0;\\nconst run=(e0,f)=>{let w=Array(d).fill(0);const out=[loss(w)];for(let t=0;t<T;t++){const g=Array(d).fill(0);for(let q=0;q<8;q++){const i=order[t*8+q];let e=-Y[i];for(let j=0;j<d;j++)e+=X[i][j]*w[j];for(let j=0;j<d;j++)g[j]+=e*X[i][j]/4;}const eta=e0*f(t/T);w=w.map((v,j)=>v-eta*g[j]);const L=loss(w);out.push(Math.min(L,1e6));if(!(L<1e6))break;}return out;};\\nconst s=svg(box,720,350),x=d3.scaleLinear([0,T],[50,700]),y=d3.scaleLog([.75,60],[240,20]).clamp(true),z=d3.scaleLinear([0,1],[300,262]);const say=status(),c=row(),bs=plans.map((p,i)=>button(c,p[0]).on('click',()=>{k=i;draw();})),L=slider(c,'Step size η',-3.5,-.1,.1,-3);\\nfunction draw(){const e=10**L.v,o=run(e,plans[k][1]);bs.forEach((b,i)=>b.style('background',i===k?teal:'transparent').style('color',i===k?'var(--background)':teal).attr('aria-pressed',i===k));s.selectAll('*').remove();\\n  s.append('g').attr('transform','translate(0,300)').call(d3.axisBottom(x).ticks(6)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate(50,0)').call(d3.axisLeft(y).tickValues([1,2,5,10,20,50]).tickFormat(d3.format('d'))).style('color',soft).style('font-size','13px');s.append('text').attr('x',700).attr('y',337).attr('text-anchor','end').attr('fill',soft).text('mini-batch steps');s.append('text').attr('x',60).attr('y',26).attr('fill',soft).text('loss on all the data');\\n  s.append('path').attr('d',d3.area().x(t=>x(t)).y0(300).y1(t=>z(plans[k][1](t/T)))(d3.range(0,T+1,3))).attr('fill',warm).attr('fill-opacity',.18);s.append('text').attr('x',x(8)).attr('y',255).attr('fill',warm).style('font-size','13px').text('step size over time');\\n  s.append('line').attr('x1',50).attr('x2',700).attr('y1',y(floor)).attr('y2',y(floor)).attr('stroke',ink).attr('stroke-dasharray','5 5');s.append('text').attr('x',695).attr('y',y(floor)+17).attr('text-anchor','end').attr('fill',ink).text('best possible');\\n  s.append('path').attr('d',d3.line().x((v,i)=>x(i)).y(v=>y(v))(o)).attr('fill','none').attr('stroke',teal).attr('stroke-width',2.2);\\n  L.o.text(e<.01?e.toFixed(4):e.toFixed(3));const tail=o.slice(-60),end=d3.mean(tail),dead=o.length<=T||end>o[0];\\n  say.text(dead?'Blowing up: the loss climbs instead of falling. Reduce the step size.':'Average loss over the last 60 steps: '+end.toFixed(2)+' (best possible '+floor.toFixed(2)+'). '+(end/floor<1.02?'It has settled at the bottom.':d3.mean(o.slice(-240,-180))/end>1.02&&e<.02&&k===0?'Still falling when time runs out: the step size is too small.':k===0?'It stopped improving above the bottom: the noise keeps shaking it. Try a schedule.':'It has not reached the bottom: try a larger starting step.'));}\\nL.i.on('input',draw);draw();\\n"
}
\`\`\`

| What you see | What it means | What to try |
|---|---|---|
| Falls slowly and is still falling at the end | Step size too small | Multiply it by 3 |
| Drops fast, then hovers above the best | Gradient noise | Shrink the step over time, or use larger batches |
| Climbs, or turns into NaN | Step size too large | Divide it by 3, or more |
| Flat from the very start | Often a bug, or features on wild scales | Check the gradient, then scale |
| Falls here, rises on new data | Overfitting | See the Overfitting lesson |

A quick way to find a good step size is to try 0.001, 0.003, 0.01, 0.03 and so on. Keep the largest one that falls smoothly. The [Overfitting](/topic/overfitting-article) lesson covers the last row.

### Schedules: Start Fast, Finish Gently

Large steps cover distance, and small steps settle. A **schedule** gives you both. Let $\\eta_0$ be the starting step size and $T$ the number of steps:

- **Step drop:** divide $\\eta$ by 10 at a few fixed moments
- **Cosine:** glide down smoothly, $\\eta_t = \\frac{\\eta_0}{2}\\left(1 + \\cos\\frac{\\pi t}{T}\\right)$
- **Warmup:** begin with tiny steps for a short while, then raise them. Large networks often need this, because early gradients can be wild

### Momentum: Give the Ball Some Weight

Keep a **velocity** $v$, which remembers a fraction $\\beta$ of the last step:

$$v_{t+1} = \\beta\\,v_t - \\eta\\,\\nabla\\mathcal{L}(w_t), \\qquad w_{t+1} = w_t + v_{t+1}$$

[sidenote: This is not the $\\beta$ from Mathematics, which measured how fast the gradient can change. Both names are standard.]

With $\\beta = 0$ this is ordinary gradient descent. If the gradient keeps pointing the same way, the steps add up like a geometric series, and the speed grows by a factor of up to $1/(1-\\beta)$.

With $\\beta = 0.9$, that is ten times.

Raise β slowly and watch the zigzag turn into a glide. Then compare the two buttons:

\`\`\`d3
{
  "width": 760,
  "height": 340,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nbox.append('div').style('font-weight','600').text('A bowl 30 times steeper one way than the other, seen from above');\\nconst K=30,s=svg(box,900,300),say=status(),c=row(),h=slider(c,'η × λmax',.1,3.8,.01,1.9),B=slider(c,'Momentum β',0,.95,.01,0),b1=button(c,'Best without momentum'),b2=button(c,'Best with momentum',1);\\nconst go=(E,be)=>{let u=-9,v=2,a=0,b=0,hit=-1;const goal=Math.hypot(u,v)*.01,p=[[u,v]];for(let i=1;i<=3000;i++){a=be*a-E/K*u;b=be*b-E*v;u+=a;v+=b;if(i<=400)p.push([u,v]);const d=Math.hypot(u,v);if(d>1e4)return {p,hit:Infinity};if(d>goal)hit=-1;else if(hit<0)hit=i;if(i>hit+300&&hit>0)break;}return {p,hit};};\\nfunction draw(){const E=h.v,be=B.v,x=u=>450+u*42,y=v=>150-v*42;s.selectAll('*').remove();\\n  [1,2.5,4.5,7,10,14,19,25,32,40].forEach(a=>s.append('ellipse').attr('cx',450).attr('cy',150).attr('rx',a*42).attr('ry',a*42/Math.sqrt(K)).attr('fill','none').attr('stroke',rule).attr('stroke-width',1.5));\\n  s.append('path').attr('d','M441 150H459M450 141V159').attr('stroke',ink).attr('stroke-width',2);\\n  const r=go(E,be),p=r.p.slice(0,r.hit>0&&r.hit<400?r.hit+1:r.p.length).filter(d=>Math.abs(d[1])<60&&Math.abs(d[0])<60);\\n  s.append('path').attr('d',d3.line().x(d=>x(d[0])).y(d=>y(d[1]))(p)).attr('fill','none').attr('stroke',teal).attr('stroke-width',1.8);\\n  p.forEach((d,i)=>s.append('circle').attr('cx',x(d[0])).attr('cy',y(d[1])).attr('r',i?3.5:8).attr('fill',teal));\\n  h.o.text(E.toFixed(2));B.o.text(be.toFixed(2));const lim=2*(1+be);\\n  say.text((E>=lim?(E===lim?'Exactly on the limit: it bounces forever. ':'Blowing up. '):r.hit<0?'Still not there after 3,000 steps. ':r.hit+' steps to cover 99% of the distance for good. ')+'With β = '+be.toFixed(2)+', η × λmax must stay below '+lim.toFixed(2)+'.'+(be>.85&&E<lim?' This ball is so heavy that it keeps rolling past the bottom.':''));}\\nh.i.on('input',draw);B.i.on('input',draw);b1.on('click',()=>{h.i.node().value=2*K/(K+1);B.i.node().value=0;draw();});b2.on('click',()=>{const q=Math.sqrt(K);h.i.node().value=4*K/(q+1)**2;B.i.node().value=((q-1)/(q+1))**2;draw();});draw();\\n"
}
\`\`\`

On a bowl with condition number $\\kappa$, the best plain step shrinks the error by about $\\frac{\\kappa-1}{\\kappa+1}$ each time. The best momentum setting replaces $\\kappa$ with its square root:

$$\\frac{\\sqrt{\\kappa}-1}{\\sqrt{\\kappa}+1}, \\qquad \\text{using} \\quad \\beta = \\left(\\frac{\\sqrt{\\kappa}-1}{\\sqrt{\\kappa}+1}\\right)^2$$

A valley that is 100 times steeper one way than the other then behaves almost as if it were only 10 times steeper. In real problems you do not know $\\kappa$, so people start with $\\beta = 0.9$ and adjust.

### Adam: A Step Size for Every Weight

Some weights get large gradients all the time, and others get tiny ones. Adam keeps two running averages for each weight: of the gradient $g$, and of its square.

$$a \\leftarrow \\beta_1 a + (1-\\beta_1)\\,g, \\qquad s \\leftarrow \\beta_2 s + (1-\\beta_2)\\,g^2$$

Then it divides one by the square root of the other:

$$w \\leftarrow w - \\eta\\,\\frac{\\hat{a}}{\\sqrt{\\hat{s}} + \\epsilon}$$

The hats mean a small correction, because both averages start at zero. Multiply all the gradients by 100 and the step stays almost the same, so $\\eta$ is roughly the size of each move.

The paper suggests $\\eta = 0.001$, $\\beta_1 = 0.9$ and $\\beta_2 = 0.999$, and these are still common starting points.

### A Short Checklist

1. Standardize the features. It costs one line and can save thousands of steps.
2. Shuffle the data before each pass, so that a batch is a fair sample.
3. Check a hand-written gradient against a numerical one, $\\frac{\\mathcal{L}(w+h)-\\mathcal{L}(w-h)}{2h}$ for a tiny $h$.
4. For plain linear regression with few features, skip all this and solve the [normal equations](/topic/linear-regression-article).

### Inspect individual coordinates

If the loss zigzags, record the gradient norm and one short run at a smaller learning rate. Scale continuous features using only training data. Compare the same starting point before changing the optimizer.

## Implementation

### Finding the Breaking Point

This computes the step limit from the Hessian, then tests it from both sides:

\`\`\`python
import numpy as np

X = np.array([[0.4], [0.8], [1.2], [1.6], [2.0]])
y = np.array([0.9, 1.0, 2.1, 2.2, 3.2])
m = len(y)

loss = lambda w: np.mean((X @ w - y) ** 2)
grad = lambda w: 2 / m * X.T @ (X @ w - y)

H = 2 / m * X.T @ X                      # the Hessian
limit = 2 / np.linalg.eigvalsh(H).max()  # largest stable step size

def descend(eta, steps=25):
    w = np.array([-0.2])
    for _ in range(steps):
        w = w - eta * grad(w)
    return w

exact = np.linalg.lstsq(X, y, rcond=None)[0]
print(f"closed form   w = {exact[0]:.4f}")
print(f"step limit  eta = {limit:.4f}")
for eta in [0.05, 0.28, 0.56, 0.57]:
    w = descend(eta)
    print(f"eta = {eta:.2f}   w = {w[0]:7.4f}   loss = {loss(w):.4f}")
\`\`\`

At $\\eta=0.56$ the weight is still bouncing after 25 steps. Each bounce gets smaller. At $\\eta=0.57$ the bounces grow. Set \`steps\` to 500 to see where the weights end up.

### What Scaling and Momentum Are Worth

Two features on different scales, and three ways to reach the same answer:

\`\`\`python
import numpy as np

rng = np.random.default_rng(0)
m = 200
X = np.column_stack([rng.normal(0, 1, m), rng.normal(0, 10, m)])  # second feature: 10x larger
y = X @ np.array([2.0, -0.3]) + 0.5 * rng.normal(size=m)

def steps_needed(X, beta=None):
    best = np.linalg.lstsq(X, y, rcond=None)[0]
    h = np.linalg.eigvalsh(2 / m * X.T @ X)       # curvatures, smallest first
    k = np.sqrt(h[-1] / h[0])
    if beta is None:                              # plain descent, best fixed step
        beta, eta = 0.0, 2 / (h[0] + h[-1])
    else:                                         # momentum, best fixed settings
        beta, eta = ((k - 1) / (k + 1)) ** 2, (2 / (np.sqrt(h[0]) + np.sqrt(h[-1]))) ** 2
    w, v = np.zeros(2), np.zeros(2)
    for t in range(1, 100000):
        v = beta * v - eta * 2 / m * X.T @ (X @ w - y)
        w = w + v
        if np.linalg.norm(w - best) < 1e-6 * np.linalg.norm(best):
            return k ** 2, t

scaled = X / X.std(axis=0)
for name, data, beta in [("plain", X, None), ("momentum", X, "best"), ("scaled, plain", scaled, None)]:
    kappa, t = steps_needed(data, beta)
    print(f"{name:<14} condition number {kappa:7.1f}   steps {t}")
\`\`\`

Scaling wins by a wide margin, because it fixes the shape of the bowl. Momentum helps when you cannot fix the shape.

## Test Yourself

\`\`\`quiz
{
  "id": "gradient-descent-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "The weight jumps from one side of the minimum to the other, but each jump is smaller. What does this say about the step size η?",
      "options": [
        "It is below 1/λ",
        "It is between 1/λ and 2/λ",
        "It is exactly 2/λ",
        "It is above 2/λ"
      ],
      "correctAnswer": 1,
      "explanation": "The multiplier 1 − ηλ is between −1 and 0. The minus sign causes the jump across, and a size below 1 makes it shrink."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "A quadratic loss has curvatures 1 and 50. Which value must the step size stay below to converge?",
      "options": [
        "2",
        "1",
        "0.04",
        "0.02"
      ],
      "correctAnswer": 2,
      "explanation": "The steepest direction sets the limit: 2/50 = 0.04. The shallow direction then shrinks by at most 4% per step, which is why stretched bowls are slow."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "Why can stochastic gradient descent use a single random example per step?",
      "options": [
        "Every example has the same gradient",
        "Its gradient equals the full gradient on average",
        "It removes the noise from the gradient",
        "It never steps in a wrong direction"
      ],
      "correctAnswer": 1,
      "explanation": "The expected value of a random example's gradient is the full gradient. Individual steps can still point the wrong way."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "With a constant step size, the mini-batch loss drops quickly and then hovers a little above the best value. What is the best next move?",
      "options": [
        "Train much longer without changing anything",
        "Make the step size larger",
        "Shrink the step size over time",
        "Remove the shuffling"
      ],
      "correctAnswer": 2,
      "explanation": "The hovering comes from gradient noise, and its size depends on the step size. Smaller steps towards the end let the weights settle."
    },
    {
      "id": "step-calculation",
      "type": "multiple-choice",
      "question": "At a learning rate of 1, where does the first step land from w = 2?",
      "options": [
        "0",
        "−2",
        "2"
      ],
      "correctAnswer": 1,
      "explanation": "The update subtracts 4 from 2. The weight changes sign and the loss stays at 4."
    }
  ]
}
\`\`\`

## Summary

**Core ideas:**

- Step against the gradient, because that is the steepest way down
- On a quadratic bowl, the step size must stay below $2/\\lambda_{\\max}$
- Badly scaled features stretch the bowl and slow everything down
- One random example points the right way on average, at the price of noise

**In practice:**

- If the loss blows up, reduce the step size first
- If it crawls, try a larger step size and check your feature scaling
- Use mini-batches, and shrink the step size towards the end
- Add momentum for narrow valleys, or use Adam when weights live on different scales

**Where to go next:**

- [Logistic Regression](/topic/logistic-regression-article), a classifier with no closed formula, fitted by gradient descent
- [Regularization](/topic/regularization-article), where each step also shrinks the weights

## Glossary

- **Learning rate**. The factor that scales a gradient update.
- **Batch**. The examples used to compute one update.

## References

### The Originals

- Cauchy, A.-L. (1847). Méthode générale pour la résolution des systèmes d'équations simultanées. *Comptes Rendus*, 25, 536-538. Read it through Lemaréchal's account, listed below.

- Robbins, H., & Monro, S. (1951). [A Stochastic Approximation Method](https://doi.org/10.1214/aoms/1177729586). *The Annals of Mathematical Statistics*, 22(3), 400-407.

- Polyak, B. T. (1964). [Some Methods of Speeding Up the Convergence of Iteration Methods](https://doi.org/10.1016/0041-5553%2864%2990137-5). *USSR Computational Mathematics and Mathematical Physics*, 4(5), 1-17.

- Nesterov, Y. (1983). [A Method of Solving a Convex Programming Problem with Convergence Rate O(1/k²)](https://www.mathnet.ru/eng/dan46009). *Doklady Akademii Nauk SSSR*, 269(3), 543-547. In Russian.

### In Machine Learning

- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). [Learning Representations by Back-Propagating Errors](https://doi.org/10.1038/323533a0). *Nature*, 323, 533-536.

- Bottou, L. (2010). [Large-Scale Machine Learning with Stochastic Gradient Descent (PDF)](https://leon.bottou.org/publications/pdf/compstat-2010.pdf). *Proceedings of COMPSTAT*, 177-186.

- Kingma, D. P., & Ba, J. (2014). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). *arXiv:1412.6980*.

### Explanations and History

- Goh, G. (2017). [Why Momentum Really Works](https://distill.pub/2017/momentum/). *Distill*. **Start here:** it asks what happens if the ball has weight, with beautiful interactive figures.

- Ruder, S. (2016). [An Overview of Gradient Descent Optimization Algorithms](https://arxiv.org/abs/1609.04747). *arXiv:1609.04747*.

- Lemaréchal, C. (2012). [Cauchy and the Gradient Method](https://doi.org/10.4171/DMS/6/27). *Documenta Mathematica*, Extra Volume ISMP, 251-254. Four pages that walk through Cauchy's note.

## Related Concepts

Read the slope with [derivatives](/topic/derivatives-article), then use it to fit [linear regression](/topic/linear-regression-article). Try a different starting point to explore the role of [convexity](/topic/convexity-article).
`;export{t as default};
