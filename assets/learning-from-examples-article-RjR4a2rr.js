const e=`---
id: learning-from-examples-article
title: "Learning from Examples: Rules Nobody Wrote"
heroImage: /images/lessons/errors.svg
description: Can a rule learned from a few flowers identify the next one? Draw a line and test it on more examples.
searchDescription: "Draw a boundary between two iris species and test it on new flowers. Learn how supervised learning turns labeled observations into a prediction rule."
duration: 40
difficulty: beginner
estimatedReadTime: 40
authors:
  - name: Arun Ayyar
    github: oldmonkABA
    affiliation: Pratyaksha
date: 2026-12-13
tags:
  - machine-learning
  - supervised-learning
  - classification
timeline:
  - year: 1936
    title: Measuring Flowers
    description: Combines four measurements to separate iris species
    authors:
      - Ronald Fisher
  - year: 1951
    title: Nearest Neighbors
    description: Classifies a case by its most similar known cases
    authors:
      - Evelyn Fix
      - Joseph Hodges
  - year: 1958
    title: The Perceptron
    description: A machine that corrects itself after each mistake
    authors:
      - Frank Rosenblatt
    highlight: true
  - year: 1959
    title: Machine Learning
    description: A checkers program learns to beat its author
    authors:
      - Arthur Samuel
  - year: 1967
    title: How Good Is the Nearest Neighbor?
    description: Proves its error is at most twice the best possible
    authors:
      - Thomas Cover
      - Peter Hart
  - year: 1991
    title: Risk Minimization
    description: Sets out the goal of learning in one formula
    authors:
      - Vladimir Vapnik
  - year: 1995
    title: Support Vector Machines
    description: Picks the boundary with the widest margin
    authors:
      - Corinna Cortes
      - Vladimir Vapnik
    link: /topic/svm-article
  - year: 2021
    title: Errors in the Answer Key
    description: Finds wrong labels in ten famous test sets
    authors:
      - Curtis Northcutt
      - Anish Athalye
      - Jonas Mueller
---

# Learning from Examples: Rules Nobody Wrote

## Prerequisites

[A Visual Tour of Machine Learning Concepts](/topic/ml-concepts-article)

## Evolution

### 1936: Measuring Flowers

The botanist Edgar Anderson had measured the flowers of irises: the length and width of the petals, and of the sepals, the leaf-like parts around them. Ronald Fisher used 50 plants from each species to answer a practical question. No single measurement separated the species reliably, so how should they be **combined**?

Fisher looked for a weighted sum of the four measurements:

$$X = \\lambda_1 x_1 + \\lambda_2 x_2 + \\lambda_3 x_3 + \\lambda_4 x_4$$

and chose the weights that push the species' averages as far apart as possible, compared with the spread inside each species. The weights came from the data and not from a botanist's opinion. [sidenote: The two species in the chart above are versicolor and virginica. Fisher noted that the virginica flowers did not come from the same natural colony as the others. The paper appeared in the Annals of Eugenics, a journal tied to a discredited movement that Fisher supported.]

### 1951: Nearest Neighbors

Evelyn Fix and Joseph Hodges suggested something that barely looks like learning. Keep all the examples. When a new case arrives, find the known cases closest to it and copy their answer.

Drag the orange diamond, then increase the number of neighbors:

\`\`\`d3
{
  "width": 760,
  "height": 460,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst A=[[4.7,1.4],[4.5,1.5],[4.9,1.5],[4.0,1.3],[4.6,1.5],[4.5,1.3],[4.7,1.6],[3.3,1.0],[4.6,1.3],[3.9,1.4],[3.5,1.0],[4.2,1.5],[4.0,1.0],[4.7,1.4],[3.6,1.3],[4.4,1.4],[4.5,1.5],[4.1,1.0],[4.5,1.5],[3.9,1.1],[4.8,1.8],[4.0,1.3],[4.9,1.5],[4.7,1.2],[4.3,1.3],[4.4,1.4],[4.8,1.4],[5.0,1.7],[4.5,1.5],[3.5,1.0],[3.8,1.1],[3.7,1.0],[3.9,1.2],[5.1,1.6],[4.5,1.5],[4.5,1.6],[4.7,1.5],[4.4,1.3],[4.1,1.3],[4.0,1.3],[4.4,1.2],[4.6,1.4],[4.0,1.2],[3.3,1.0],[4.2,1.3],[4.2,1.2],[4.2,1.3],[4.3,1.3],[3.0,1.1],[4.1,1.3]],B=[[6.0,2.5],[5.1,1.9],[5.9,2.1],[5.6,1.8],[5.8,2.2],[6.6,2.1],[4.5,1.7],[6.3,1.8],[5.8,1.8],[6.1,2.5],[5.1,2.0],[5.3,1.9],[5.5,2.1],[5.0,2.0],[5.1,2.4],[5.3,2.3],[5.5,1.8],[6.7,2.2],[6.9,2.3],[5.0,1.5],[5.7,2.3],[4.9,2.0],[6.7,2.0],[4.9,1.8],[5.7,2.1],[6.0,1.8],[4.8,1.8],[4.9,1.8],[5.6,2.1],[5.8,1.6],[6.1,1.9],[6.4,2.0],[5.6,2.2],[5.1,1.5],[5.6,1.4],[6.1,2.3],[5.6,2.4],[5.5,1.8],[4.8,1.8],[5.4,2.1],[5.6,2.4],[5.1,2.3],[5.1,1.9],[5.9,2.3],[5.7,2.5],[5.2,2.3],[5.0,1.9],[5.2,2.0],[5.4,2.3],[5.1,1.8]];\\n\\nconst T=[...A.map(p=>[p[0],p[1],0]),...B.map(p=>[p[0],p[1],1])],s=svg(box,720,430),x=d3.scaleLinear([2.8,7.2],[50,700]),y=d3.scaleLinear([.8,2.7],[380,15]);let q=[4.95,1.65];\\nconst say=status(),c=row(),k=slider(c,'Neighbors asked',1,25,2,1);\\nconst near=(a,b,n)=>T.map(t=>[(t[0]-a)**2+(t[1]-b)**2,t]).sort((u,v)=>u[0]-v[0]).slice(0,n),vote=(a,b,n)=>d3.sum(near(a,b,n),u=>u[1][2])*2>n?1:0;\\nconst bg=s.append('g');frame(s,x,y,'petal length (cm)','petal width (cm)',6,6);const lines=s.append('g');T.forEach(t=>s.append('circle').attr('cx',x(t[0])).attr('cy',y(t[1])).attr('r',5.5).attr('fill',t[2]?teal:'var(--background)').attr('stroke',t[2]?teal:ink).attr('stroke-width',2));\\nconst N=52,M=30,cw=650/N,ch=365/M,cells=[];for(let i=0;i<N;i++)for(let j=0;j<M;j++)cells.push({a:x.invert(50+(i+.5)*cw),b:y.invert(15+(j+.5)*ch),e:bg.append('rect').attr('x',50+i*cw).attr('y',15+j*ch).attr('width',cw).attr('height',ch).attr('shape-rendering','crispEdges').attr('fill',teal)});\\nconst Q=s.append('path').attr('d',d3.symbol(d3.symbolDiamond,420)()).attr('fill',warm).attr('stroke','var(--background)').attr('stroke-width',3).style('cursor','move').style('touch-action','none').call(d3.drag().on('drag',e=>{q=[Math.max(2.9,Math.min(7.1,x.invert(e.x))),Math.max(.85,Math.min(2.65,y.invert(e.y)))];ask();}));\\nfunction ask(){const n=k.v,S=near(q[0],q[1],n),v=d3.sum(S,u=>u[1][2]);lines.selectAll('*').remove();S.forEach(u=>lines.append('line').attr('x1',x(q[0])).attr('y1',y(q[1])).attr('x2',x(u[1][0])).attr('y2',y(u[1][1])).attr('stroke',warm).attr('stroke-width',2));Q.attr('transform','translate('+x(q[0])+','+y(q[1])+')');\\n  say.text('The new flower (orange diamond) asks '+(n===1?'its nearest neighbor':'its '+n+' nearest neighbors')+': '+v+' virginica, '+(n-v)+' versicolor. Prediction: '+(v*2>n?'virginica':'versicolor')+'.');}\\nfunction draw(){k.o.text(k.v);cells.forEach(o=>o.e.attr('fill-opacity',vote(o.a,o.b,k.v)?.16:0));ask();}\\nk.i.on('input',draw);draw();\\n"
}
\`\`\`

With one neighbor, the border is ragged, with small islands around unusual flowers. With many, it becomes smooth. No formula was ever written down: **the examples are the rule**.

### 1958: The Perceptron

Frank Rosenblatt, a psychologist at the Cornell Aeronautical Laboratory, wanted a machine that learned the way he thought a brain might. In July 1958 the U.S. Office of Naval Research showed it to the press.

An IBM 704, a computer the size of a room, was fed punch cards marked on the left or on the right. After 50 trials it could tell them apart.

His idea was to learn **only from mistakes**. Start with a rule that knows nothing. Show it one example at a time. If it is right, change nothing. If it is wrong, nudge the weights towards the right answer. Here it is on two iris species that a straight line can separate. Step through it, and notice that a correction can make things worse before they get better:

\`\`\`d3
{
  "width": 760,
  "height": 470,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst A=[[1.4,0.2],[1.4,0.2],[1.3,0.2],[1.5,0.2],[1.4,0.2],[1.7,0.4],[1.4,0.3],[1.5,0.2],[1.4,0.2],[1.5,0.1],[1.5,0.2],[1.6,0.2],[1.4,0.1],[1.1,0.1],[1.2,0.2],[1.5,0.4],[1.3,0.4],[1.4,0.3],[1.7,0.3],[1.5,0.3],[1.7,0.2],[1.5,0.4],[1.0,0.2],[1.7,0.5],[1.9,0.2],[1.6,0.2],[1.6,0.4],[1.5,0.2],[1.4,0.2],[1.6,0.2],[1.6,0.2],[1.5,0.4],[1.5,0.1],[1.4,0.2],[1.5,0.2],[1.2,0.2],[1.3,0.2],[1.4,0.1],[1.3,0.2],[1.5,0.2],[1.3,0.3],[1.3,0.3],[1.3,0.2],[1.6,0.6],[1.9,0.4],[1.4,0.3],[1.6,0.2],[1.4,0.2],[1.5,0.2],[1.4,0.2]],B=[[4.7,1.4],[4.5,1.5],[4.9,1.5],[4.0,1.3],[4.6,1.5],[4.5,1.3],[4.7,1.6],[3.3,1.0],[4.6,1.3],[3.9,1.4],[3.5,1.0],[4.2,1.5],[4.0,1.0],[4.7,1.4],[3.6,1.3],[4.4,1.4],[4.5,1.5],[4.1,1.0],[4.5,1.5],[3.9,1.1],[4.8,1.8],[4.0,1.3],[4.9,1.5],[4.7,1.2],[4.3,1.3],[4.4,1.4],[4.8,1.4],[5.0,1.7],[4.5,1.5],[3.5,1.0],[3.8,1.1],[3.7,1.0],[3.9,1.2],[5.1,1.6],[4.5,1.5],[4.5,1.6],[4.7,1.5],[4.4,1.3],[4.1,1.3],[4.0,1.3],[4.4,1.2],[4.6,1.4],[4.0,1.2],[3.3,1.0],[4.2,1.3],[4.2,1.2],[4.2,1.3],[4.3,1.3],[3.0,1.1],[4.1,1.3]];\\n\\nconst T=[...A.map(p=>[p[0],p[1],-1]),...B.map(p=>[p[0],p[1],1])];let sd=80;const rnd=()=>(sd=(sd*16807)%2147483647)/2147483647;for(let i=99;i>0;i--){const j=Math.floor(rnd()*(i+1));[T[i],T[j]]=[T[j],T[i]];}\\nconst s=svg(box,720,430),x=d3.scaleLinear([.6,5.4],[50,700]),y=d3.scaleLinear([0,2],[380,15]);const say=status(),c=row(),next=button(c,'Find the next mistake',1),all=button(c,'Run to the end'),re=button(c,'Start again');\\nlet w,i,n,last,clean;const reset=()=>{w=[0,0,0];i=0;n=0;last=null;clean=0;};\\nconst f=p=>w[0]+w[1]*p[0]+w[2]*p[1];\\nfunction step(){while(clean<100){const p=T[i%100];i++;if(p[2]*f(p)<=0){w=[w[0]+p[2],w[1]+p[2]*p[0],w[2]+p[2]*p[1]];n++;last=p;clean=0;return true;}clean++;}last=null;return false;}\\nfunction draw(){s.selectAll('*').remove();frame(s,x,y,'petal length (cm)','petal width (cm)',6,5);const g=clipTo(s,x,y);\\n  if(w[2]>0){const [p,q]=x.domain(),yy=v=>y(-(w[0]+w[1]*v)/w[2]);g.append('path').attr('d','M'+x(p)+' '+yy(p)+'L'+x(q)+' '+yy(q)+'V-3000H'+x(p)+'Z').attr('fill',teal).attr('fill-opacity',.1);g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',yy(p)).attr('y2',yy(q)).attr('stroke',teal).attr('stroke-width',4);}\\n  else if(n)g.append('rect').attr('x',50).attr('y',15).attr('width',650).attr('height',365).attr('fill',teal).attr('fill-opacity',f([3,1])>0?.1:0);\\n  T.forEach(t=>g.append('circle').attr('cx',x(t[0])).attr('cy',y(t[1])).attr('r',5.5).attr('fill',t[2]>0?teal:'var(--background)').attr('stroke',t[2]>0?teal:ink).attr('stroke-width',2));\\n  if(last)g.append('circle').attr('cx',x(last[0])).attr('cy',y(last[1])).attr('r',14).attr('fill','none').attr('stroke',warm).attr('stroke-width',4);\\n  const miss=T.filter(t=>t[2]*f(t)<=0).length,W='b = '+num(w[0],0)+', w₁ = '+num(w[1],1)+', w₂ = '+num(w[2],1);\\n  say.text(clean>=100?'Done after '+n+' corrections and '+i+' looks. All 100 flowers are on the right side. '+W+'.':n?'Correction '+n+', caused by the ringed flower. '+W+'. The rule is now wrong on '+miss+' of 100.':'The rule knows nothing yet: all weights are zero. Filled circles are versicolor, open circles are setosa.');}\\nnext.on('click',()=>{step();draw();});all.on('click',()=>{while(step());draw();});re.on('click',()=>{reset();draw();});reset();draw();\\n"
}
\`\`\`

The reporting got carried away. Rosenblatt called it "the first machine which is capable of having an original idea". In fact it could only draw straight boundaries, which is a real limit. But correcting a model a little after every mistake is still how neural networks are trained, with [gradient descent](/topic/gradient-descent-article) deciding the size and direction of the nudge.

### 1959: Machine Learning

At IBM, Arthur Samuel had been teaching a computer to play checkers. He gave it the rules and a list of things that might matter, without saying how much. After 8 to 10 hours of play it was better than he was.

He explained why anyone should care:

> "Programming computers to learn from experience should eventually eliminate the need for much of this detailed programming effort." (Samuel, 1959)

His paper put the words *machine learning* in its title. [sidenote: Samuel's program was not purely supervised. It learned partly by playing against itself, with no teacher marking each move. That branch is now called reinforcement learning.]

### 1967: How Good Is the Nearest Neighbor?

Nearest neighbors looked too simple to be good. Thomas Cover and Peter Hart proved otherwise. With unlimited examples, its error rate is never more than **twice** that of the best possible classifier, whatever the data looks like. As they put it, half the classification information is contained in the nearest neighbor. Mathematics has the proof.

### 1991: Risk Minimization

By then there were many learning algorithms and no shared account of what they were for.

Vladimir Vapnik, working at Bell Labs on theory he had been developing for decades, summed it up for the neural network community. The goal is a small expected loss on *all* cases.

The only thing we can measure is the loss on our examples. Learning theory is about the gap between the two.

#### What Grew From It

| Question left open | Where it led |
|---|---|
| How wrong is a wrong answer? | Loss functions |
| How do we know the rule works on new cases? | Training and test data |
| What if the rule just memorizes? | Overfitting, regularization |
| Which separating line is best? | Support vector machines |
| What if no straight line works? | Trees, kernels, neural networks |

### 1995: Support Vector Machines

A support vector machine uses the training examples nearest the margin to locate a separating boundary.

### 2021: Errors in the Answer Key

Even benchmark labels can be wrong. Inspecting apparent model mistakes can reveal errors in the test set.

## Intuition

### Write the Rule Yourself

Each point is an iris flower. The two colors identify the species. Drag the ends of the line to separate the 100 flowers. Then compare your line with the one the computer finds.

\`\`\`d3
{
  "width": 760,
  "height": 500,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst A=[[4.7,1.4],[4.5,1.5],[4.9,1.5],[4.0,1.3],[4.6,1.5],[4.5,1.3],[4.7,1.6],[3.3,1.0],[4.6,1.3],[3.9,1.4],[3.5,1.0],[4.2,1.5],[4.0,1.0],[4.7,1.4],[3.6,1.3],[4.4,1.4],[4.5,1.5],[4.1,1.0],[4.5,1.5],[3.9,1.1],[4.8,1.8],[4.0,1.3],[4.9,1.5],[4.7,1.2],[4.3,1.3],[4.4,1.4],[4.8,1.4],[5.0,1.7],[4.5,1.5],[3.5,1.0],[3.8,1.1],[3.7,1.0],[3.9,1.2],[5.1,1.6],[4.5,1.5],[4.5,1.6],[4.7,1.5],[4.4,1.3],[4.1,1.3],[4.0,1.3],[4.4,1.2],[4.6,1.4],[4.0,1.2],[3.3,1.0],[4.2,1.3],[4.2,1.2],[4.2,1.3],[4.3,1.3],[3.0,1.1],[4.1,1.3]],B=[[6.0,2.5],[5.1,1.9],[5.9,2.1],[5.6,1.8],[5.8,2.2],[6.6,2.1],[4.5,1.7],[6.3,1.8],[5.8,1.8],[6.1,2.5],[5.1,2.0],[5.3,1.9],[5.5,2.1],[5.0,2.0],[5.1,2.4],[5.3,2.3],[5.5,1.8],[6.7,2.2],[6.9,2.3],[5.0,1.5],[5.7,2.3],[4.9,2.0],[6.7,2.0],[4.9,1.8],[5.7,2.1],[6.0,1.8],[4.8,1.8],[4.9,1.8],[5.6,2.1],[5.8,1.6],[6.1,1.9],[6.4,2.0],[5.6,2.2],[5.1,1.5],[5.6,1.4],[6.1,2.3],[5.6,2.4],[5.5,1.8],[4.8,1.8],[5.4,2.1],[5.6,2.4],[5.1,2.3],[5.1,1.9],[5.9,2.3],[5.7,2.5],[5.2,2.3],[5.0,1.9],[5.2,2.0],[5.4,2.3],[5.1,1.8]];\\n\\nconst s=svg(box,720,430),x=d3.scaleLinear([2.8,7.2],[50,700]),y=d3.scaleLinear([.6,2.7],[380,15]),X0=3.1,X1=6.9;let h=[1.3,1.3];\\nconst say=status(),c=row(),auto=button(c,'Let the computer find it',1),back=button(c,'Start again');\\nconst cut=p=>h[0]+(h[1]-h[0])*(p[0]-X0)/(X1-X0),wrong=()=>[A.filter(p=>p[1]>cut(p)).length,B.filter(p=>p[1]<=cut(p)).length];\\nframe(s,x,y,'petal length (cm)','petal width (cm)',6,6);const g=clipTo(s,x,y),shade=g.append('path').attr('fill',teal).attr('fill-opacity',.08),ln=g.append('line').attr('stroke',teal).attr('stroke-width',4);\\nconst dot=(D,f)=>D.map(p=>({p,f,e:g.append('circle').attr('cx',x(p[0])).attr('cy',y(p[1])).attr('r',6).attr('stroke-width',2)})),all=[...dot(A,0),...dot(B,1)];\\nconst hs=[X0,X1].map((q,i)=>s.append('circle').attr('r',12).attr('cx',x(q)).attr('fill',teal).attr('stroke','var(--background)').attr('stroke-width',3).style('cursor','ns-resize').style('touch-action','none').call(d3.drag().on('drag',e=>{h[i]=Math.max(.65,Math.min(2.65,y.invert(e.y)));draw();})));\\nfunction draw(){const [p,q]=x.domain(),a=y(cut([p])),b=y(cut([q]));ln.attr('x1',x(p)).attr('x2',x(q)).attr('y1',a).attr('y2',b);shade.attr('d','M'+x(p)+' '+a+'L'+x(q)+' '+b+'V-200H'+x(p)+'Z');hs.forEach((o,i)=>o.attr('cy',y(h[i])));\\n  all.forEach(o=>{const bad=(o.p[1]>cut(o.p))!==!!o.f;o.e.attr('fill',o.f?teal:'var(--background)').attr('stroke',bad?warm:o.f?teal:ink).attr('stroke-width',bad?4:2).attr('r',bad?7:5.5);});\\n  const w=wrong(),n=w[0]+w[1];say.text('Above the line your rule says virginica. It gets '+n+' of 100 flowers wrong: '+w[0]+' versicolor and '+w[1]+' virginica.'+(n<=3?' No straight line does better.':''));}\\nauto.on('click',()=>{h=[2.25,.73];draw();});back.on('click',()=>{h=[1.3,1.3];draw();});draw();\\nconst key=box.append('div').style('color',soft).style('padding-top','4px').text('Open circles: versicolor. Filled circles: virginica. Orange rings: mistakes. Some flowers have identical measurements and overlap.');\\n"
}
\`\`\`

You just did supervised learning by hand. You had examples, you had the right answer for each one, and you adjusted a rule until it made few mistakes. The computer does the same, only faster and without getting bored.

### The Vocabulary

Each flower is an **example**. Its measurements are the **features**, written $x$. The species is the **label**, written $y$. A collection of $m$ examples is the **training set**:

$$(x_1, y_1),\\ (x_2, y_2),\\ \\dots,\\ (x_m, y_m)$$

The rule we are looking for is a function $f$ that takes the features of a case and returns a prediction:

$$\\hat{y} = f(x)$$

It is called *supervised* because somebody supplied the answers.

### Two Kinds of Answers

| Question | Regression | Classification |
|---|---|---|
| The label is | A number | One of a few categories |
| Example question | What will this house sell for? | Is this email spam? |
| A mistake is | Being off by some amount | Choosing the wrong category |
| A first method | Linear regression | Logistic regression |

[Linear Regression](/topic/linear-regression-article) covers the first kind. This lesson mostly uses the second, because you can see a classifier's mistakes at a glance.

### Two Ways to Get a Rule

In ordinary programming, a person writes the rule and the computer applies it. In supervised learning, a person supplies examples and the computer writes the rule.

That is a good trade when examples are easy to collect and the rule is hard to state. It is a bad trade when the rule is already known: nobody should learn sales tax from receipts.

## Mathematics

\`\`\`learninglab
{
  "kind": "errors"
}
\`\`\`

### Read the graph

Imagine checking a spam filter against 20 labeled messages. Three predictions disagree with the labels.

Count each wrong prediction as 1 and each correct one as 0. Their average is $3/20=0.15$. That tells us how often the rule failed on these messages.

### What We Want, and What We Can Measure

Imagine all the cases the rule will ever meet, each drawn from some unknown source. To score a prediction we need a **loss** $\\ell(\\hat{y}, y)$, a number that says how bad it is. Here, take the simplest: 1 for a mistake and 0 for a correct answer. ([Loss Functions](/topic/loss-functions-article) covers the others.)

What we care about is the average loss over everything that could come along, the **true risk**:

$$R(f) = \\mathbb{E}\\big[\\ell(f(x), y)\\big]$$

We can't compute it, because we never see everything. What we can compute is the average over our own examples, the **empirical risk**:

$$\\hat{R}(f) = \\frac{1}{m}\\sum_{i=1}^{m} \\ell\\big(f(x_i), y_i\\big)$$

Most supervised learning follows one recipe: choose a family of rules, then pick the one with the smallest empirical risk. The hope is that the true risk will be small too.

### Why the Hope Is Reasonable

Take one fixed rule, chosen before looking at the data. Each example is like a coin toss that comes up "mistake" with probability $R(f)$. So $\\hat{R}(f)$ is right on average, and its typical distance from the truth is

$$\\sqrt{\\frac{R(f)\\,\\big(1 - R(f)\\big)}{m}}$$

Four times the examples cut the error of the estimate in half.

### Why the Hope Is Also Dangerous

But we don't fix the rule first. We look at the data and choose the rule that scores best **on that data**. The winner is partly good and partly lucky, so its score is too flattering.

Watch it happen. Below, the truth is simple: the answer is "yes" above 6, except that 10% of the labels are flipped at random. The computer picks the dividing line with the fewest mistakes on its sample.

No rule can have a true error below 10%. Draw 50 samples at several sizes:

\`\`\`d3
{
  "width": 760,
  "height": 520,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst S=[5,10,20,50,100,200,500],TR=6;let pts=[],cut=5,past=[];\\nconst gen=m=>d3.range(m).map(()=>{const v=Math.random()*10;return [v,(v>TR)!==(Math.random()<.1)?1:0,Math.random()];}),learn=P=>{const Q=[...P].sort((a,b)=>a[0]-b[0]),m=Q.length;let e=Q.filter(p=>!p[1]).length,best=e,at=[0];for(let i=0;i<m;i++){e+=Q[i][1]?1:-1;if(e<best){best=e;at=[i+1];}else if(e===best)at.push(i+1);}const i=at[Math.floor(at.length/2)],lo=i?Q[i-1][0]:0,hi=i<m?Q[i][0]:10;return [(lo+hi)/2,best/m];},truth=t=>.1+.8*Math.abs(t-TR)/10;\\nconst s=svg(box,720,200),x=d3.scaleLinear([0,10],[50,700]),u=svg(box,720,290),z=d3.scaleLog([4,650],[50,700]),y=d3.scaleLinear([0,.5],[240,20]);\\nconst say=status(),c=row(),m=slider(c,'Examples m',0,6,1,1),one=button(c,'Draw one sample',1),many=button(c,'Draw 50'),re=button(c,'Clear');let er=0;\\nfunction go(n){for(let i=0;i<n;i++){pts=gen(S[m.v]);[cut,er]=learn(pts);past.push([S[m.v]*Math.exp((Math.random()-.5)*.35),er,truth(cut)]);}draw();}\\nfunction draw(){const M=S[m.v];m.o.text(M);s.selectAll('*').remove();u.selectAll('*').remove();\\n  s.append('rect').attr('x',x(cut)).attr('y',20).attr('width',700-x(cut)).attr('height',130).attr('fill',teal).attr('fill-opacity',.12);\\n  s.append('g').attr('transform','translate(0,150)').call(d3.axisBottom(x).ticks(10)).style('color',soft).style('font-size','13px');\\n  [['yes',52],['no',118]].forEach(([t,v])=>s.append('text').attr('x',40).attr('y',v+5).attr('text-anchor','end').attr('fill',soft).text(t));\\n  pts.forEach(p=>s.append('circle').attr('cx',x(p[0])).attr('cy',(p[1]?52:118)+(p[2]-.5)*34).attr('r',M>100?3:5).attr('fill',(p[0]>cut)===!!p[1]?ink:warm).attr('fill-opacity',.75));\\n  s.append('line').attr('x1',x(TR)).attr('x2',x(TR)).attr('y1',20).attr('y2',150).attr('stroke',soft).attr('stroke-width',2).attr('stroke-dasharray','5 5');s.append('line').attr('x1',x(cut)).attr('x2',x(cut)).attr('y1',20).attr('y2',150).attr('stroke',teal).attr('stroke-width',4);\\n  s.append('text').attr('x',x(TR)).attr('y',14).attr('text-anchor','middle').attr('fill',soft).text('true line');s.append('text').attr('x',x(cut)).attr('y',192).attr('text-anchor','middle').attr('fill',teal).text('learned line');\\n  u.append('g').attr('transform','translate(0,240)').call(d3.axisBottom(z).tickValues(S).tickFormat(d3.format('d'))).style('color',soft).style('font-size','13px');u.append('g').attr('transform','translate(50,0)').call(d3.axisLeft(y).ticks(5,'%')).style('color',soft).style('font-size','13px');u.append('text').attr('x',700).attr('y',278).attr('text-anchor','end').attr('fill',soft).text('examples in the sample');\\n  u.append('line').attr('x1',50).attr('x2',700).attr('y1',y(.1)).attr('y2',y(.1)).attr('stroke',soft).attr('stroke-dasharray','5 5');\\n  past.slice(-900).forEach(p=>{u.append('circle').attr('cx',z(p[0])).attr('cy',y(p[1])).attr('r',3.5).attr('fill',ink).attr('fill-opacity',.45);u.append('circle').attr('cx',z(p[0])).attr('cy',y(Math.min(.5,p[2]))).attr('r',3.5).attr('fill',warm).attr('fill-opacity',.55);});\\n  [['error on the sample',ink,440],['true error',warm,625]].forEach(([t,k,X])=>{u.append('circle').attr('cx',X-10).attr('cy',21).attr('r',5).attr('fill',k);u.append('text').attr('x',X).attr('y',26).attr('fill',soft).text(t);});\\n  const Q=past.filter(p=>Math.abs(Math.log(p[0]/M))<.2);say.text(pts.length?'This sample: '+(er*100).toFixed(0)+'% wrong on its own '+M+' examples, '+(truth(cut)*100).toFixed(0)+'% wrong on new ones. Average over '+Q.length+(Q.length===1?' sample':' samples')+' of this size: '+(d3.mean(Q,p=>p[1])*100).toFixed(1)+'% and '+(d3.mean(Q,p=>p[2])*100).toFixed(1)+'%.':'');}\\nm.i.on('input',()=>go(1));one.on('click',()=>go(1));many.on('click',()=>go(50));re.on('click',()=>{past=[];go(1);});go(1);\\n"
}
\`\`\`

Small samples look **better** than 10% on their own examples and do **worse** than 10% on new ones. Here are the averages over 6,000 samples of each size:

| Examples | Error on the sample | True error |
|---|---|---|
| 5 | 5.9% | 19.9% |
| 20 | 8.8% | 13.8% |
| 100 | 9.8% | 10.8% |
| 500 | 9.9% | 10.2% |

The two columns close in on 10% from opposite sides. The distance between them is the **generalization gap**. It shrinks with more examples and grows with the number of rules you choose from. If the family is rich enough to memorize every example, the first column can be zero and mean nothing. That is [overfitting](/topic/overfitting-article), and the cure for being fooled by it is a [separate test set](/topic/training-test-data-article).

### The Perceptron, Precisely

Write the two classes as $y = +1$ and $y = -1$. The rule is a weighted sum and a sign:

$$\\hat{y} = \\text{sign}(w^Tx + b)$$

A prediction is correct when $y\\,(w^Tx + b) > 0$. On a mistake, update:

$$w \\leftarrow w + y\\,x, \\qquad b \\leftarrow b + y$$

Why does that help? Look at the same example again after the update:

$$y\\left((w + yx)^Tx + b + y\\right) = y\\,(w^Tx + b) + \\|x\\|^2 + 1$$

because $y^2 = 1$. The score moved in the right direction by $\\|x\\|^2 + 1$. It may have spoiled the score of another example, so it is not obvious that this ever ends. It does.

### Proof: The Perceptron Stops

Put the intercept in with the weights: let $v = (b, w)$ and $z = (1, x)$. Suppose some separating line exists, so there is a unit vector $u$ and a margin $\\gamma > 0$ with $y_i\\,u^Tz_i \\geq \\gamma$ for all examples.

Let $r$ be the length of the longest $z_i$. Start at $v = 0$ and count $k$ mistakes.

**It keeps turning towards the answer.** Each update adds $y z$, so $u^Tv$ grows by at least $\\gamma$. After $k$ mistakes,

$$u^Tv \\geq k\\gamma$$

**It does not grow too fast.** An update happens only when $y\\,v^Tz \\leq 0$, so

$$\\|v + yz\\|^2 = \\|v\\|^2 + 2y\\,v^Tz + \\|z\\|^2 \\leq \\|v\\|^2 + r^2$$

and after $k$ mistakes $\\|v\\| \\leq \\sqrt{k}\\,r$.

**Put them together.** Since $u$ has length 1, $u^Tv \\leq \\|v\\|$. So $k\\gamma \\leq \\sqrt{k}\\,r$, which means

$$\\boxed{\\,k \\leq \\frac{r^2}{\\gamma^2}\\,}$$

The number of mistakes is finite, however many examples there are. A wide gap between the classes means fast learning, an early sign that margins matter. If no separating line exists, the proof fails and the perceptron never settles. [sidenote: This result is usually credited to Albert Novikoff, 1962. The survey by Mohri and Rostamizadeh in References gives several stronger versions.]

### Proof: Nearest Neighbor Is at Most Twice as Bad

Suppose there are two classes, and at the point $x$ the label is class 1 with probability $p$. The best possible rule picks the likelier class, and is wrong with probability

$$r^* = \\min(p,\\ 1 - p)$$

With unlimited examples, the nearest neighbor sits practically on top of $x$, so its label is a second, independent draw with the same $p$. The neighbor's label is wrong for us when the two draws differ:

$$p\\,(1 - p) + (1 - p)\\,p = 2\\,r^*(1 - r^*) \\leq 2\\,r^*$$

Average over all $x$ and the bound follows. If the best possible error is 5%, one nearest neighbor gets at most 9.5%. [sidenote: Averaging needs one more step. Since r(1 − r) is a concave function, the average of 2r(1 − r) is at most 2R(1 − R), where R is the best possible overall error.]

The catch is "unlimited examples". With many features, even a large dataset leaves every point far from its nearest neighbor.

### Work it out by hand

A tiny spam filter. For each email we count exclamation marks ($x_1$) and links ($x_2$). Spam is $+1$ and normal mail is $-1$.

| Email | Exclamation marks | Links | Label |
|---|---|---|---|
| A | 3 | 2 | +1 (spam) |
| B | 1 | 0 | −1 (normal) |
| C | 4 | 4 | +1 (spam) |
| D | 0 | 1 | −1 (normal) |

Start with $b = 0$, $w_1 = 0$, $w_2 = 0$. A score of exactly zero counts as a mistake.

**Round 1.**

| Email | Score | Correct? | New b | New w₁ | New w₂ |
|---|---|---|---|---|---|
| A | 0 | No, add A | 1 | 3 | 2 |
| B | 1 + 3 = 4 | No, subtract B | 0 | 2 | 2 |
| C | 8 + 8 = 16 | Yes | 0 | 2 | 2 |
| D | 2 | No, subtract D | −1 | 2 | 1 |

**Round 2.**

| Email | Score | Correct? | New b | New w₁ | New w₂ |
|---|---|---|---|---|---|
| A | −1 + 6 + 2 = 7 | Yes | −1 | 2 | 1 |
| B | −1 + 2 = 1 | No, subtract B | −2 | 1 | 1 |
| C | −2 + 4 + 4 = 6 | Yes | −2 | 1 | 1 |
| D | −2 + 1 = −1 | Yes | −2 | 1 | 1 |

**Round 3.** The scores are $3,\\ -1,\\ 6,\\ -1$. All four signs are right, so it stops after 4 corrections. The learned rule is

$$\\hat{y} = \\text{sign}(x_1 + x_2 - 2)$$

In words: more than two exclamation marks and links together means spam. Nobody wrote that rule.

**A new email** has 1 exclamation mark and 2 links. The perceptron's score is $1 + 2 - 2 = 1$, so it says **spam**.

**Now ask the nearest neighbor.** The squared distances are:

| Compare with | Calculation | Squared distance |
|---|---|---|
| A (spam) | 2² + 0² | 4 |
| B (normal) | 0² + 2² | 4 |
| C (spam) | 3² + 2² | 13 |
| D (normal) | 1² + 1² | 2 |

D is closest, so it says **normal**. Both learners are perfect on the four examples, and they disagree about the fifth. The training data cannot settle it. Every learner has to assume something about the cases it has not seen: the perceptron assumes a straight border, the neighbor assumes that similar emails get similar labels.

### How much can a few labels change a score?

A classifier gets 18 of 20 examples right. Its observed accuracy is 90%. One corrected label can move this score by five percentage points.

For 900 successes in 1,000 examples the same correction moves accuracy by only 0.1 percentage points. Both datasets give the same headline accuracy before the correction.

If predictions are held fixed and examples are independent, the estimated standard error is √(p(1−p)/n). At p = 0.9 this is about 0.067 for twenty examples and 0.0095 for a thousand.

## In Practice

### The Labels Are the Lesson

A model cannot tell a fact from a labeling mistake. It learns whatever the labels say. But not all mistakes do the same damage. Below are 300 cases where the right answer is "yes" above 6.

Spoil some labels, first at random and then all on one side:

\`\`\`d3
{
  "width": 760,
  "height": 310,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nlet sd=7;const rnd=()=>(sd=(sd*16807)%2147483647)/2147483647,TR=6,P=d3.range(300).map(i=>({v:(i+.5)/30,j:rnd(),r:rnd()})),order=[...P].sort((a,b)=>a.r-b.r),edge=P.filter(p=>p.v>TR);let mode=0;\\nconst learn=L=>{let e=L.filter(q=>!q).length,best=e,at=[0];L.forEach((q,i)=>{e+=q?1:-1;if(e<best){best=e;at=[i+1];}else if(e===best)at.push(i+1);});return at[Math.floor(at.length/2)]/30;};\\nconst s=svg(box,720,250),x=d3.scaleLinear([0,10],[50,700]),say=status(),c=row(),n=slider(c,'Wrong labels',0,20,1,10),bs=['Scattered mistakes','Mistakes on one side'].map((t,i)=>button(c,t).on('click',()=>{mode=i;draw();}));\\nfunction draw(){const k=Math.round(n.v*3);n.o.text(n.v+'%');bs.forEach((b,i)=>b.style('background',i===mode?teal:'transparent').style('color',i===mode?'var(--background)':teal).attr('aria-pressed',i===mode));\\n  const bad=new Set((mode?edge:order).slice(0,k)),L=P.map(p=>(p.v>TR)!==bad.has(p)),t=learn(L);s.selectAll('*').remove();\\n  s.append('rect').attr('x',x(t)).attr('y',25).attr('width',700-x(t)).attr('height',170).attr('fill',teal).attr('fill-opacity',.12);s.append('g').attr('transform','translate(0,195)').call(d3.axisBottom(x).ticks(10)).style('color',soft).style('font-size','13px');\\n  [['yes',65],['no',155]].forEach(([q,v])=>s.append('text').attr('x',40).attr('y',v+5).attr('text-anchor','end').attr('fill',soft).text(q));\\n  P.forEach((p,i)=>s.append('circle').attr('cx',x(p.v)).attr('cy',(L[i]?65:155)+(p.j-.5)*56).attr('r',4).attr('fill',bad.has(p)?warm:ink).attr('fill-opacity',bad.has(p)?1:.4));\\n  s.append('line').attr('x1',x(TR)).attr('x2',x(TR)).attr('y1',25).attr('y2',195).attr('stroke',soft).attr('stroke-width',2).attr('stroke-dasharray','5 5');s.append('line').attr('x1',x(t)).attr('x2',x(t)).attr('y1',25).attr('y2',195).attr('stroke',teal).attr('stroke-width',4);\\n  s.append('text').attr('x',x(TR)).attr('y',17).attr('text-anchor','middle').attr('fill',soft).text('true line');s.append('text').attr('x',x(t)).attr('y',240).attr('text-anchor','middle').attr('fill',teal).text('learned line');\\n  const e=Math.abs(t-TR)*10;say.text(k+' of 300 labels are wrong (orange). The learned line is at '+t.toFixed(1)+', so it gives the wrong answer for '+e.toFixed(0)+'% of new cases. '+(mode&&k?'It has copied the labeler’s habit.':k?'The mistakes largely cancel out.':''));}\\nn.i.on('input',draw);draw();\\n"
}
\`\`\`

**Scattered mistakes** mostly cancel. The learned line barely moves, though you need more data to find it. **Consistent mistakes** do not cancel. If the person labeling always says "no" to borderline cases, the model learns that habit, and more data makes it more certain.

This is how bias gets in. A model trained on past hiring decisions does not learn who would do the job well. It learns who was hired. Before training, ask what the label really records, and who decided it.

### Even the Answer Keys Are Wrong

In 2021 Curtis Northcutt and colleagues checked the test sets of ten widely used datasets. They estimated that at least 3.3% of the labels were wrong on average, and at least 6% in the ImageNet validation set.

That can be enough to change which model looks best.

### Before You Train

| Check | Why it matters |
|---|---|
| Will the features be known when you predict? | A feature recorded after the answer gives it away |
| Do the examples look like future cases? | A rule learned in one place may fail in another |
| Who made the labels, and do they agree? | Disagreement between people limits what any model can do |
| How common is each class? | If 99% are "no", always saying "no" is 99% accurate |
| What does a trivial rule score? | Your model has to beat it |

### Choosing a First Learner

| Compare | Nearest neighbors | Perceptron and other linear rules |
|---|---|---|
| Training | Store the examples | Adjust the weights |
| Prediction | Slow: compare with all examples | Fast: one weighted sum |
| Boundary | Any shape | Straight |
| Scale of features | Matters a lot: rescale first | Matters less |
| Many features | Suffers badly | Copes better |

If one feature is in millimeters and another in kilometers, the nearest neighbor is decided almost entirely by the one with bigger numbers.

### Look for repeated examples

A thousand images from one short video contain less independent evidence than a thousand images from separate sessions. Split by recording session before comparing learners and report the number of independent sessions.

## Implementation

### Both Learners, From Scratch

The perceptron and the nearest neighbor on real irises, tested on 30 flowers they have not seen:

\`\`\`python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import Perceptron
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()
keep = iris.target < 2                      # setosa and versicolor
X = iris.data[keep][:, 2:]                  # petal length and width
y = np.where(iris.target[keep] == 1, 1, -1)

rng = np.random.default_rng(0)
order = rng.permutation(len(y))
train, test = order[:70], order[70:]

# The perceptron: fix one mistake at a time
w, b, updates = np.zeros(2), 0.0, 0
while True:
    mistakes = 0
    for i in train:
        if y[i] * (X[i] @ w + b) <= 0:
            w, b = w + y[i] * X[i], b + y[i]
            mistakes += 1
    updates += mistakes
    if mistakes == 0:
        break
print("perceptron:", updates, "corrections, w =", w.round(2), " b =", b)
print("  right on new flowers:", np.mean(np.sign(X[test] @ w + b) == y[test]))

# The nearest neighbor: keep everything, compare later
def nearest(x):
    return y[train][np.argmin(((X[train] - x) ** 2).sum(axis=1))]
print("1-NN, by hand:         ", np.mean([nearest(x) == t for x, t in zip(X[test], y[test])]))

# The same two learners from scikit-learn
for model in [Perceptron(), KNeighborsClassifier(n_neighbors=1)]:
    print(type(model).__name__, model.fit(X[train], y[train]).score(X[test], y[test]))
\`\`\`

These two species are easy to separate, so all four score 100%. Change \`iris.target < 2\` to \`iris.target > 0\` and the \`== 1\` to \`== 2\` to try the harder pair from Intuition. No straight line separates those, so the loop would never stop: replace \`while True\` with \`for _ in range(100)\` first.

### Two Kinds of Wrong Labels

Both label sets below are 15% wrong. The true line is at 6:

\`\`\`python
import numpy as np

rng = np.random.default_rng(1)

def learn(x, label):
    """Threshold with the fewest mistakes on the given labels."""
    order = np.argsort(x)
    x, label = x[order], label[order]
    # mistakes if we cut before position i: yes-labels on the left, no-labels on the right
    errors = np.concatenate([[0], np.cumsum(label)]) + np.concatenate([np.cumsum((1 - label)[::-1])[::-1], [0]])
    i = np.argmin(errors)
    return np.concatenate([x, [10]])[i]

for m in [100, 1000, 10000]:
    scattered, one_sided = [], []
    for _ in range(200):
        x = rng.uniform(0, 10, m)
        truth = (x > 6).astype(int)

        flip = rng.random(m) < 0.15                   # 15% wrong, anywhere
        scattered.append(learn(x, np.where(flip, 1 - truth, truth)))

        one_sided.append(learn(x, (x > 7.5).astype(int)))   # 15% wrong, all "yes" marked "no"
    print(f"m = {m:<6} scattered: {np.mean(scattered):.2f} (spread {np.std(scattered):.2f})"
          f"   one-sided: {np.mean(one_sided):.2f} (spread {np.std(one_sided):.2f})")
\`\`\`

With scattered mistakes, the answer settles on 6.00 as the data grows. With one-sided mistakes it settles just as firmly on 7.50, which is wrong. More data fixes noise. It does not fix bias.

## Test Yourself

\`\`\`quiz
{
  "id": "learning-from-examples-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "What is the real goal of supervised learning?",
      "options": [
        "Zero mistakes on the training examples",
        "Few mistakes on cases the model has not seen",
        "The simplest possible rule",
        "The largest possible training set"
      ],
      "correctAnswer": 1,
      "explanation": "The training examples already have answers. The rule is only useful if it works on new cases, so the true risk is what counts."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "When does the perceptron change its weights?",
      "options": [
        "After every example",
        "Only after a mistake",
        "Only after a correct answer",
        "Once, at the end"
      ],
      "correctAnswer": 1,
      "explanation": "It learns from mistakes alone. If a straight line can separate the classes, the number of mistakes is guaranteed to be finite."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "A labeler always marks borderline cases as 'no'. You collect ten times as many examples from the same person. What happens?",
      "options": [
        "The mistakes cancel out",
        "The model becomes more certain of the labeler's habit",
        "The model finds the true rule",
        "Training fails"
      ],
      "correctAnswer": 1,
      "explanation": "More data averages out scattered mistakes. Consistent ones look exactly like a real pattern, so the model learns them."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "The best possible classifier is wrong 10% of the time. With unlimited examples, what can you promise about one nearest neighbor?",
      "options": [
        "It is also wrong 10% of the time",
        "It is wrong at most 18% of the time",
        "It is wrong at least 50% of the time",
        "Nothing at all"
      ],
      "correctAnswer": 1,
      "explanation": "Its error is at most 2 × 0.1 × 0.9 = 0.18 with two classes, which is less than twice the best possible error."
    },
    {
      "id": "errors-calculation",
      "type": "multiple-choice",
      "question": "How far does the error rate move after one more mistake on the same 20 messages?",
      "options": [
        "1 percentage point",
        "5 percentage points",
        "20 percentage points"
      ],
      "correctAnswer": 1,
      "explanation": "Each message carries one twentieth of the total weight."
    }
  ]
}
\`\`\`

## Summary

**Core ideas:**

- Supervised learning finds a rule from examples that come with the right answers
- Regression predicts numbers, and classification predicts categories
- The goal is a small error on new cases, not on the training examples
- A rule picked because it fits the sample looks better there than it really is
- Every learner makes an assumption about cases it has not seen

**In practice:**

- Inspect the labels before the model: who made them, and what do they record?
- Scattered label mistakes cost you data, and consistent ones teach the wrong rule
- Compare with a trivial rule before celebrating

**Where to go next:**

- [Loss Functions](/topic/loss-functions-article), for how to score a mistake
- [Training and Test Data](/topic/training-test-data-article), for how to measure the true error honestly

## Glossary

- **Label**. The answer recorded for a training example.
- **Empirical risk**. The average loss on a particular sample.

## References

### The Originals

- Fisher, R. A. (1936). [The Use of Multiple Measurements in Taxonomic Problems](https://doi.org/10.1111/j.1469-1809.1936.tb02137.x). *Annals of Eugenics*, 7(2), 179-188. The irises and the weighted sum.

- Fix, E., & Hodges, J. L. (1951). *Discriminatory Analysis. Nonparametric Discrimination: Consistency Properties*. Technical report, [reprinted in 1989](https://doi.org/10.2307/1403797) in the *International Statistical Review*, 57(3), 238-247.

- Rosenblatt, F. (1958). [The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain](https://doi.org/10.1037/h0042519). *Psychological Review*, 65(6), 386-408.

- Samuel, A. L. (1959). [Some Studies in Machine Learning Using the Game of Checkers (PDF)](https://people.csail.mit.edu/brooks/idocs/Samuel.pdf). *IBM Journal of Research and Development*, 3(3), 210-229. **Start here:** the first pages are clear and still fresh.

- Cover, T. M., & Hart, P. E. (1967). [Nearest Neighbor Pattern Classification (PDF)](https://gwern.net/doc/ai/nn/retrieval/1967-cover.pdf). *IEEE Transactions on Information Theory*, 13(1), 21-27.

### The Theory

- Vapnik, V. (1991). [Principles of Risk Minimization for Learning Theory](https://proceedings.neurips.cc/paper/1991/hash/ff4d5fbbafdf976cfdc032e3bde78de5-Abstract.html). *Advances in Neural Information Processing Systems*, 4. Short, and the source of the risk formulas in Mathematics.

- Mohri, M., & Rostamizadeh, A. (2013). [Perceptron Mistake Bounds](https://arxiv.org/abs/1305.0208). A survey of the proof above and its extensions.

### Data and Labels

- Northcutt, C. G., Athalye, A., & Mueller, J. (2021). [Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks](https://arxiv.org/abs/2103.14749). *NeurIPS Datasets and Benchmarks*.

### The History

- Lefkowitz, M. (2019). [Professor's perceptron paved the way for AI, 60 years too soon](https://news.cornell.edu/node/313946). *Cornell Chronicle*. The source for the 1958 demonstration.

## Related Concepts

Reserve [test examples](/topic/training-test-data-article) before judging your line. If several lines classify the flowers equally well, see how an [SVM](/topic/svm-article) chooses one using the margin.
`;export{e as default};
