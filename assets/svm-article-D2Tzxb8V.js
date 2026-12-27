const e=`---
id: svm-article
title: "Support Vector Machines: A Visual Journey"
description: Several lines classify every training example correctly. What makes one boundary more useful than another?
searchDescription: "Drag a separating line, widen the margin and identify the support vectors. Explore kernels and see how an SVM classifies points it has never seen."
heroImage: /images/margin.svg
duration: 45
difficulty: intermediate
authors:
  - name: Arun Ayyar
    github: oldmonkABA
date: 2024-01-15
tags:
  - machine-learning
  - classification
  - kernels
timeline:
  - year: 1958
    title: Perceptron
    description: Learn a separating line from mistakes
    authors:
      - Rosenblatt
  - year: 1963
    title: Optimal Hyperplanes
    description: Foundation of linear classification theory
    authors:
      - Vapnik
      - Lerner
  - year: 1992
    title: Kernel Trick
    description: Nonlinear classification via kernel functions
    authors:
      - Boser
      - Guyon
      - Vapnik
  - year: 1995
    title: Soft-Margin SVM
    description: Handling non-separable data with slack variables
    authors:
      - Cortes
      - Vapnik
    highlight: true
  - year: 1998
    title: SMO Algorithm
    description: Efficient training via Sequential Minimal Optimization
    authors:
      - John Platt
  - year: 2001
    title: LIBSVM
    description: Open-source SVM library, widely adopted
    authors:
      - Chang
      - Lin
---

# Support Vector Machines: A Visual Journey

## Prerequisites

[Vectors and matrices](/topic/vectors-matrices-article) · [Loss functions](/topic/loss-functions-article) · [Training and test data](/topic/training-test-data-article)

## Evolution

### 1958: The Perceptron

Frank Rosenblatt’s **perceptron** moves the line each time it gets a point wrong. If a straight line can separate the two groups, the perceptron will eventually find one.

The order of the points affects where the line ends up. Train the perceptron a few times and compare the lines.

\`\`\`d3
{
  "width": 760,
  "height": 500,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst A=[[1.2,3.1],[2,5.2],[2.6,2.2],[3.2,4.3],[1.6,6.6],[3.6,1.2],[2.9,6.1]],B=[[6.4,5.4],[7.2,3.1],[8.1,6.3],[6.9,7.6],[8.8,4.4],[7.9,1.6],[5.6,7.9]],D=[...A.map(p=>[p,-1]),...B.map(p=>[p,1])],M=[0.61073,0.19543,-3.96379];\\nconst s=svg(box,720,470),x=d3.scaleLinear([0,10],[45,700]),y=d3.scaleLinear([0,9],[420,15]),say=status(),c=row(),go=button(c,'Train a perceptron',1),mx=button(c,'Show the widest road'),cl=button(c,'Clear');let runs=[],road=false,seed=3;\\nconst rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;};\\nfunction train(){const o=D.slice();for(let i=o.length-1;i>0;i--){const j=Math.floor(rnd()*(i+1));[o[i],o[j]]=[o[j],o[i]];}let w=[0,0],b=0;for(let e=0;e<5000;e++){let bad=0;for(const [p,t] of o){const u=p[0]-5,v=p[1]-4.5;if(t*(w[0]*u+w[1]*v+b)<=0){w=[w[0]+t*u,w[1]+t*v];b+=t;bad++;}}if(!bad)break;}return [w[0],w[1],b-5*w[0]-4.5*w[1]];}\\nconst gap=([u,v,b])=>d3.min(D,([p,t])=>t*(u*p[0]+v*p[1]+b)/Math.hypot(u,v));\\nfunction draw(){s.selectAll('*').remove();frame(s,x,y,'x₁','x₂');const g=clipTo(s,x,y),ln=([u,v,b],col,wd,op,k=0)=>{const n=Math.hypot(u,v),q=[-(b-k)*u/n/n,-(b-k)*v/n/n],d=[-v/n*20,u/n*20];g.append('line').attr('x1',x(q[0]-d[0])).attr('y1',y(q[1]-d[1])).attr('x2',x(q[0]+d[0])).attr('y2',y(q[1]+d[1])).attr('stroke',col).attr('stroke-width',wd).attr('stroke-opacity',op).attr('stroke-dasharray',k?'6 5':null);};\\n  if(road){ln(M,teal,4,1);ln(M,teal,1.5,1,1);ln(M,teal,1.5,1,-1);}\\n  runs.forEach((r,i)=>ln(r,warm,i===runs.length-1?3:1.5,i===runs.length-1?1:.45));\\n  A.forEach(p=>g.append('circle').attr('cx',x(p[0])).attr('cy',y(p[1])).attr('r',8).attr('fill',ink));B.forEach(p=>g.append('rect').attr('x',x(p[0])-7).attr('y',y(p[1])-7).attr('width',14).attr('height',14).attr('fill','var(--background)').attr('stroke',ink).attr('stroke-width',2.5));\\n  const best=gap(M).toFixed(2);say.text(!runs.length?(road?'The widest road leaves '+best+' units on each side, whatever order the points arrive in.':'Two groups and many possible borders. Train a perceptron a few times.'):'Perceptron '+runs.length+' separates the groups, with '+gap(runs[runs.length-1]).toFixed(2)+' units to the nearest point.'+(road?' The widest road has '+best+'.':' A new order of the same points gives another line.'));}\\ngo.on('click',()=>{runs.push(train());if(runs.length>12)runs.shift();draw();});mx.on('click',()=>{road=!road;mx.text(road?'Hide the widest road':'Show the widest road');draw();});cl.on('click',()=>{runs=[];draw();});draw();\\n"
}
\`\`\`

Every orange line gets every training point right. See how close some of the lines come to a point? A small change in that reading could flip the prediction.

### 1963: Maximum Margin

Vladimir Vapnik and his colleagues asked how much room they could leave on either side of the line. They found a unique widest gap for separable data. The order of the points no longer mattered.

Vapnik called the points that set the edges “extreme vectors” in his 1979 book. Today we call them **support vectors**.

The original method required a straight separator. A cluster surrounded by a ring poses a different problem.

### 1992: Kernels

Bernhard Boser, Isabelle Guyon and Vapnik replaced the dot products in the training equations with a **kernel**. This let them work with many more features. Mark Aizerman, Emmanuel Braverman and Lev Rozonoer had used the same idea in 1964.

A straight cut through the new features can trace a curve in the original plot. The team tested the method on character recognition. You can try it on the rings in Intuition.

### 1995: Soft Margins

Corinna Cortes and Vapnik allowed points to cross the edge of the margin. Each point pays a penalty based on how far it crosses. The parameter $C$ sets the price per unit.

Their paper called the method *support-vector networks*.

### 1998: Sequential Minimal Optimisation

The training problem has one unknown per example in its dual form. Storing every pairwise comparison takes four times as much memory each time you double the number of examples.

John Platt found a way to update two unknowns at a time. Each update has a short formula. He called the method **sequential minimal optimization** (SMO).

That same year, Thorsten Joachims showed how well SVMs could classify text with thousands of features.

### 2001: LIBSVM

Chih-Chung Chang and Chih-Jen Lin released LIBSVM as a reusable library. It powers the SVC classifier in scikit-learn.

### Extensions

| Problem left over | What came next |
|---|---|
| Scores are not probabilities | Logistic regression, or Platt scaling on top |
| Slow with hundreds of thousands of examples | Linear SVMs and approximate kernels |
| The kernel must be chosen by hand | Neural networks, which learn their own features |

SVMs remain a strong choice for small and medium datasets with clear boundaries. Compare them with [Logistic Regression](/topic/logistic-regression-article), or see how the margin acts as [Regularization](/topic/regularization-article).

## Intuition

### Introduction

A factory stamps each steel rod with the machine that made it. A quality inspector finds a tray with unreadable stamps. Can the dimensions of a rod identify its source?

He checks eight rods with readable stamps. On the plot, circles come from Machine A and squares from Machine B. The horizontal axis measures diameter and the vertical axis measures length. Both show differences from a reference size in fixed units.

Several lines separate the circles from the squares. Which line should the inspector trust on the next tray?

### The Margin

The line starts at **1.3**. All eight rods are on the correct side. What happens when the inspector selects **Reveal new points**?

\`\`\`svmplayground
{"experiment":"margin"}
\`\`\`

The new crosses mark four simulated rods whose stamps were kept hidden. The two from A fall on B’s side. The **Show widest margin** button moves the line to **2**. All four now land on the correct side.

The training results alone could not distinguish those lines. The difference is the space each leaves for small changes in the readings. A **support vector machine** looks for the widest clear strip when the groups can be separated perfectly.

### Support Vectors

At 2, the strip touches one circle at (1, 0) and two squares at (3, 1) and (3, −1). These three rods determine the boundary. They are the **support vectors**.

Would moving a rod far from the strip change the line? What about the circle touching its left edge?

### Moving a Point

The editor shows the same eight rods. To fit the grid, the centre line moves to zero and both axes use half the original scale. The circle touching the strip is now at (−0.5, 0).

\`\`\`svmplayground
{"points": [{"x": -1.5, "y": 0.0, "label": "A"}, {"x": -1.0, "y": 0.5, "label": "A"}, {"x": -1.0, "y": -0.5, "label": "A"}, {"x": -0.5, "y": 0.0, "label": "A"}, {"x": 0.5, "y": 0.5, "label": "B"}, {"x": 0.5, "y": -0.5, "label": "B"}, {"x": 2.0, "y": 0.5, "label": "B"}, {"x": 2.0, "y": -0.5, "label": "B"}]}
\`\`\`

With **Move** selected, dragging a distant point farther away leaves the widest strip unchanged. Moving a support vector can shift the boundary. The editor fits a new classifier after each change.

### Overlap

What if a rod from A lands among the squares? The **One outlier** preset puts a circle on the far side of the gap.

A soft-margin SVM allows some points inside the strip or on the wrong side. The parameter **C** sets the cost of those violations. Raising C makes violations more expensive, even if the troublesome reading came from a damaged stamp.

### Kernels

A different inspection task asks whether a rod is close enough to its target dimensions. Acceptable rods cluster near the centre. Rejected rods surround them. A straight cut cannot separate an inner group from a ring.

What if points near the centre rose higher than the others?

\`\`\`d3
{
  "width": 720,
  "height": 560,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nlet seed=7;const rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;};\\nconst P=[];for(let i=0;i<45;i++){const a=rnd()*2*Math.PI,r=rnd()*.38;P.push({x:r*Math.cos(a),y:r*Math.sin(a),c:1});}\\nfor(let i=0;i<55;i++){const a=rnd()*2*Math.PI,r=.85+rnd()*.3;P.push({x:r*Math.cos(a),y:r*Math.sin(a),c:-1});}\\nP.forEach(p=>p.z=Math.exp(-(p.x*p.x+p.y*p.y)));\\nconst zIn=d3.min(P.filter(p=>p.c>0),p=>p.z),zOut=d3.max(P.filter(p=>p.c<0),p=>p.z),z0=(zIn+zOut)/2,r0=Math.sqrt(-Math.log(z0));\\nconst W=720,H=430,s=svg(box,W,H).style('cursor','grab').style('touch-action','none');\\nconst c=row(),lift=slider(c,'Lift into 3-D',0,1,0.01,0),plane=button(c,'Show the plane',0),back=button(c,'Drop the plane to 2-D',0),say=status();\\nlet th=.6,ph=.45,showPlane=false,showBack=false;const S=150,cx=W/2,cy=H/2+75,ZH=1.25;\\nconst proj=(x,y,z)=>{const X=x*Math.cos(th)-y*Math.sin(th),Yd=x*Math.sin(th)+y*Math.cos(th);return [cx+S*X,cy+S*Yd*Math.sin(ph)-S*ZH*z*Math.cos(ph),Yd];};\\nconst poly=pts=>pts.map(p=>p.slice(0,2).join(',')).join(' ');\\nfunction draw(){const t=lift.v;lift.o.text(t.toFixed(2));s.selectAll('*').remove();\\n  const sq=(z,e=1.3)=>[[-e,-e],[e,-e],[e,e],[-e,e]].map(([a,b])=>proj(a,b,z));\\n  s.append('polygon').attr('points',poly(sq(0))).attr('fill',soft).attr('fill-opacity',.06).attr('stroke',rule);\\n  d3.range(-1.2,1.21,.4).forEach(v=>{const a=proj(v,-1.3,0),b=proj(v,1.3,0),e=proj(-1.3,v,0),f=proj(1.3,v,0);s.append('line').attr('x1',a[0]).attr('y1',a[1]).attr('x2',b[0]).attr('y2',b[1]).attr('stroke',rule).attr('stroke-opacity',.6);s.append('line').attr('x1',e[0]).attr('y1',e[1]).attr('x2',f[0]).attr('y2',f[1]).attr('stroke',rule).attr('stroke-opacity',.6);});\\n  if(showBack){const ring=d3.range(0,2*Math.PI+.01,.05).map(a=>proj(r0*Math.cos(a),r0*Math.sin(a),0));s.append('polyline').attr('points',poly(ring)).attr('fill','none').attr('stroke',teal).attr('stroke-width',3);}\\n  const Q=P.map(p=>({p,q:proj(p.x,p.y,t*p.z),f:proj(p.x,p.y,0)}));\\n  const dot=d=>{if(t>0)s.append('line').attr('x1',d.f[0]).attr('y1',d.f[1]).attr('x2',d.q[0]).attr('y2',d.q[1]).attr('stroke',soft).attr('stroke-opacity',.25);s.append('circle').attr('cx',d.q[0]).attr('cy',d.q[1]).attr('r',5).attr('fill',d.p.c>0?red:blue).attr('stroke','#fff').attr('stroke-width',1);};\\n  const pv=showPlane&&t>.98;\\n  Q.filter(d=>!pv||d.p.c<0).sort((a,b)=>a.q[2]-b.q[2]).forEach(dot);\\n  if(pv){s.append('polygon').attr('points',poly(sq(z0,1.15))).attr('fill',teal).attr('fill-opacity',.22).attr('stroke',teal).attr('stroke-width',1.5);if(showBack){d3.range(0,2*Math.PI,Math.PI/6).forEach(a=>{const u=proj(r0*Math.cos(a),r0*Math.sin(a),z0),v=proj(r0*Math.cos(a),r0*Math.sin(a),0);s.append('line').attr('x1',u[0]).attr('y1',u[1]).attr('x2',v[0]).attr('y2',v[1]).attr('stroke',teal).attr('stroke-dasharray','3 3');});}Q.filter(d=>d.p.c>0).sort((a,b)=>a.q[2]-b.q[2]).forEach(dot);}\\n  s.append('text').attr('x',14).attr('y',22).attr('fill',soft).attr('font-size','12px').text('Drag to turn the view');\\n  if(t>0)s.append('text').attr('x',14).attr('y',40).attr('fill',soft).attr('font-size','12px').text('height z = '+(t<1?t.toFixed(2)+' × ':'')+'exp(−(x² + y²))');\\n  plane.attr('disabled',t<.98?true:null).style('opacity',t<.98?.4:1).text(showPlane?'Hide the plane':'Show the plane');back.attr('disabled',pv?null:true).style('opacity',pv?1:.4);\\n  say.html(t===0?'Flat on the page: the red cluster sits inside the blue ring. No straight line separates them. Slide the lift to give every point a height.':t<.98?'Points near the centre rise the most. The red cluster climbs while the blue ring stays low.':!showPlane?'Fully lifted. Red sits above every blue point. Now a flat plane can go between them; press <b>Show the plane</b>.':!showBack?'A flat plane at height '+z0.toFixed(2)+' separates the two classes perfectly. In 3-D the problem is <b>linearly separable</b>.':'Drop the plane back onto the floor and it lands as a <b>circle</b> of radius '+r0.toFixed(2)+'. A straight cut in 3-D is a curved boundary in 2-D.');}\\ns.call(d3.drag().on('start',()=>s.style('cursor','grabbing')).on('drag',e=>{th+=e.dx*.01;ph=Math.max(.05,Math.min(1.45,ph-e.dy*.01));draw();}).on('end',()=>s.style('cursor','grab')));\\nlift.i.on('input',()=>{if(lift.v<.98){showPlane=false;showBack=false;}draw();});plane.on('click',()=>{showPlane=!showPlane;if(!showPlane)showBack=false;draw();});back.on('click',()=>{showBack=!showBack;draw();});draw();\\n"
}
\`\`\`

With the points lifted, a horizontal plane can pass between the groups. Its projection onto the original axes is a circle. A **kernel** lets the model use a richer set of features to make a curved decision boundary.

For a known circular tolerance, a simple distance check already solves the problem. A learned boundary becomes useful when inspection records reveal a less regular shape.

### More Classes

A third machine joins the line. A binary classifier still answers one question at a time. The map below uses a separate simulated batch with three groups.

\`\`\`svmplayground
{"experiment":"multiclass"}
\`\`\`

Moving the cross changes the rod under inspection. **One vs one** counts votes from pairs of machines. **One vs rest** compares a separate score for each machine. The [multiclass lesson](/topic/multiclass-article) follows both decisions on a support ticket.

## Mathematics

### Measurements

A quality inspector has eight labelled rods. In this simulated batch, the horizontal coordinate x₁ counts hundredths of a millimetre above a diameter of 10 mm. The vertical coordinate x₂ counts steps of 0.20 mm above a length of 100 mm.

| Machine | Label | Coordinates (x₁, x₂) |
| --- | --- | --- |
| A | −1 | (−1, 0), (0, 1), (0, −1), (1, 0) |
| B | +1 | (3, 1), (3, −1), (6, 1), (6, −1) |

For example, the circle at (1, 0) represents a rod 10.01 mm in diameter and 100 mm long. The figure starts with a vertical cut at 1.3.

\`\`\`svmplayground
{"experiment":"margin"}
\`\`\`

### Margin Width

The closest A reading is at 1 and the closest B readings are at 3. At a cut of 1.3, the clearances are 0.3 and 1.7. The largest symmetric strip has width **2 × 0.3 = 0.6**.

At a cut of 2, both clearances are 1. The full width is **2**. Could a tilted line leave even more space?

\`\`\`interactive-tuner
{
  "id": "worked-tuner",
  "title": "Line angle and offset",
  "description": "The same eight rods appear at their measured coordinates.",
  "parameters": [
    { "name": "angle", "label": "Line angle", "type": "slider", "min": -90, "max": 90, "step": 1, "default": 0, "unit": "°" },
    { "name": "offset", "label": "Line offset", "type": "slider", "min": -2, "max": 8, "step": 0.1, "default": 2, "unit": "" }
  ],
  "linkedVisualization": "worked-demo",
  "explanation": "At x₁ = 2 the closest points are one unit away. Tilting the normal towards positive x₂ brings the lower square closer."
}
\`\`\`

The segment joining the squares at (3, 1) and (3, −1) contains their midpoint (3, 0). A straight line that keeps both squares on B’s side also keeps their midpoint there. The circle at (1, 0) is just two units from that midpoint. The entire strip must fit between them. The vertical line already reaches that limit.

### Decision Score

A linear classifier assigns a score to each rod. Positive scores favour B and negative scores favour A. The weights form a vector perpendicular to the boundary.

$$f(x)=w_1x_1+w_2x_2+b=w^Tx+b$$

For the vertical line, length has no effect, so the second weight is zero. Scaling the score to −1 and +1 at the two edges gives

$$w_1+b=-1,\\qquad 3w_1+b=1$$

Subtracting the equations gives w₁ = 1 and b = −2. The resulting score is **x₁ − 2**. A new A rod at x₁ = 1.55 scores −0.45. It lands on the correct side, inside the strip.

### The Optimisation Problem

A score changes by the length of the weight vector per unit travelled perpendicular to the line. The full strip spans two score units.

$$\\text{Distance to line}=\\frac{|f(x)|}{\\|w\\|},\\qquad \\text{Width}=\\frac{2}{\\|w\\|}$$

Multiplying by the true label y turns both edge requirements into a single condition. Each signed score must reach 1. Maximising the width is equivalent to minimising the squared weight norm under that condition.

$$\\min_{w,b}\\frac12\\|w\\|^2\\quad\\text{subject to}\\quad y_i(w^T x_i+b)\\ge1$$

### Support Vectors

The solver assigns a nonnegative multiplier to each constraint. A rod strictly beyond its edge has zero multiplier. The rods with nonzero multipliers determine the weights.

$$w=\\sum_i\\alpha_i y_i x_i,\\qquad \\sum_i\\alpha_i y_i=0$$

In the factory batch, symmetry gives each supporting square the same multiplier a. The circle needs 2a to balance the labels. The horizontal weight is 3a + 3a − 2a = 1. Each square contributes **0.25** and the circle **0.5**. The other five multipliers vanish.

### Hinge Loss

An overlapping batch may have no clear strip. A soft margin charges for the amount by which a signed score falls short of 1.

$$m=yf(x),\\qquad \\ell(m)=\\max(0,1-m)$$

\`\`\`svmplayground
{"experiment":"hinge"}
\`\`\`

At m = 0.6 the prediction is correct and the loss is 0.4. At m = −0.5 the prediction is wrong and the loss is 1.5. With C = 2, the combined penalty is 3.8.

$$\\min_{w,b}\\frac12\\|w\\|^2+C\\sum_i\\max(0,1-y_if(x_i))$$

Dividing by C times the sample size gives an equivalent objective with mean hinge loss and a weight penalty of λ/2 times the squared norm, where λ = 1/(Cn).

### The Dual Problem

The same optimisation can be expressed in terms of the multipliers alone. The solver maximises

$$\\sum_i\\alpha_i-\\frac12\\sum_{i,j}\\alpha_i\\alpha_j y_i y_j K(x_i,x_j)$$

The signed multipliers sum to zero. In the soft-margin problem each multiplier lies between zero and C. Updating two at a time lets the solver preserve the sum. This is the idea behind sequential minimal optimisation.

For a linear kernel, K is a dot product. Substitution into the decision score gives

$$f(x)=\\sum_i\\alpha_i y_i K(x_i,x)+b$$

Only the support vectors contribute. Replacing the dot product with a kernel changes the geometry in which the model fits its separator.

### Kernels

The quadratic kernel in the editor adds one to the dot product and squares the result. The two supporting squares have dot product 3 × 3 + 1 × (−1) = 8. Their kernel value is **81**.

A valid real inner-product kernel is symmetric and gives a positive semidefinite matrix on every finite sample. This guarantees that its similarities can be represented as dot products in a feature space.

The radial basis function (RBF) kernel uses squared distance.

$$K(u,v)=\\exp(-\\gamma\\|u-v\\|^2)$$

The two squares are two units apart. At γ = 0.5 their similarity is exp(−2), about 0.135. Increasing γ makes the influence of each support vector more local.

## In Practice

### Measurement Units

A hundredth of a millimetre in diameter and a fifth of a millimetre in length each count as one step on the factory plot. That choice affects distances and can change the fitted margin.

If the factory learns its scaling from historical measurements, the scaler belongs inside each training fold. Otherwise validation rods influence the scale used during training.

### Kernel Choice

A straight line separates the original eight rods. The next experiment uses the circular inspection task from Intuition. All three models see the same noisy rings and the same validation points.

\`\`\`svmplayground
{"experiment":"kernels"}
\`\`\`

The training-size control shows how the number of support vectors changes. A complicated boundary can fit a small batch well and still fail on the next one.

### C and Gamma

The grid varies two choices for the same ring problem. C controls the penalty for violations. Gamma controls how far each RBF support vector reaches.

\`\`\`svmplayground
{"experiment":"grid"}
\`\`\`

Each tile opens an editable model. The original validation scores stay in the grid. If several settings perform similarly, the inspector can compare the number of support vectors and the time required to classify a batch.

### Validation

The four hidden rods in the first figure illustrate the effect of the margin. Once the inspector has used them to compare candidates, they cannot provide an independent final test. A later shipment with verified stamps makes a better check.

A large penalty can make a few bad labels dominate the fit. The [regularisation lesson](/topic/regularization-article) explains that trade-off. For measurements with abrupt threshold effects, [decision trees](/topic/tree-based-methods-article) offer another useful comparison.

### Probability Estimates

The rod with score −0.45 lies on A’s side. That score carries no direct probability interpretation. A calibration model can learn a mapping from held-out scores to observed class frequencies. [Logistic regression](/topic/logistic-regression-article) estimates a probability directly.

## Implementation

### Factory Records

The eight rows below use the same scaled diameters and lengths as the margin experiment. The last four readings are kept separate. Machine A has label −1 and B has label +1.

\`\`\`python
import numpy as np
from sklearn.svm import SVC

X = np.array([[3,1],[3,-1],[6,1],[6,-1],[1,0],[0,1],[0,-1],[-1,0]])
y = np.array([1,1,1,1,-1,-1,-1,-1])

clf = SVC(kernel="linear", C=1e6)
clf.fit(X, y)

print("w =", clf.coef_[0])          # ~ [1, 0]
print("b =", clf.intercept_[0])     # ~ -2
print("support vectors:\\n", clf.support_vectors_)  # (1,0), (3,1), (3,-1)
print("Absolute multipliers:", np.abs(clf.dual_coef_[0]))
print("decision at SVs:", clf.decision_function([[1,0],[3,1],[3,-1]]))  # ~ [-1, 1, 1]
fresh = np.array([[1.55, .45], [1.75, -.6], [2.25, .65], [2.4, -.5]])
truth = np.array([-1, -1, 1, 1])
for cut in (1.3, 2):
    prediction = np.where(fresh[:, 0] > cut, 1, -1)
    print(cut, (prediction == truth).sum(), "of 4")
print("Fitted model", clf.predict(fresh))
\`\`\`

The fitted weights are close to (1, 0) and the intercept is close to −2. The model selects the circle at (1, 0) and the two squares at (3, ±1). At 1.3 only two hidden rods are correct. At 2 all four are correct.

### Weight Updates

This independent example fits the same eight rods using a subgradient of the mean hinge loss. Each step shrinks the weights. Points with signed scores below one also contribute a correction. The bias is unpenalised.

With λ = 0.01 and eight rods, the equivalent C is 12.5.

\`\`\`python
import numpy as np

X = np.array([[3,1],[3,-1],[6,1],[6,-1],[1,0],[0,1],[0,-1],[-1,0]])
y = np.array([1,1,1,1,-1,-1,-1,-1])
w, b = np.zeros(2), 0.0
for step in range(1, 2001):
    eta = 0.5 / np.sqrt(step)
    inside = y * (X @ w + b) < 1
    w -= eta * (0.01 * w - X[inside].T @ y[inside] / len(y))
    b += eta * y[inside].sum() / len(y)
print("Scores:", np.round(X @ w + b, 2))
print("Threshold at x2 = 0:", -b / w[0])
\`\`\`

The cut approaches 2. With a much smaller starting step, the loop can classify every training rod correctly before reaching the widest margin.

### Validation Folds

For a larger simulated batch, the inspector compares linear and RBF models. The held-out batch stays separate until the grid search finishes. This example runs independently.

\`\`\`python
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

rng = np.random.default_rng(42)
labels = np.repeat([-1, 1], 100)
rods = rng.normal(size=(200, 2))
rods[:, 0] += 2 + 1.5 * labels
X, test, y, truth = train_test_split(
    rods, labels, stratify=labels, test_size=0.25, random_state=42
)
grid = [
    {"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10]},
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10],
     "svc__gamma": [0.1, 1, 10]}
]
search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), grid, cv=5)
search.fit(X, y)
print(search.best_params_)
print("Held-out accuracy", search.score(test, truth))
\`\`\`

The simulation gives the two machines different average diameters and the same average length. A linear boundary is a reasonable starting point.

## Test Yourself

\`\`\`quiz
{
  "id": "margin-intuition",
  "title": "The Margin",
  "description": "Each answer includes the reason behind it.",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "Why is maximizing the margin important?",
      "options": [
        "It makes the algorithm faster",
        "It can improve robustness to small changes in the inputs",
        "It allows using more support vectors",
        "It reduces the number of features needed"
      ],
      "correctAnswer": 1,
      "explanation": "A larger margin means the classifier is more robust to small variations in new data, which can help generalization. Check this on unseen examples."
    },
    {
      "id": "factory-gap",
      "type": "multiple-choice",
      "question": "The closest readings are at 1 and 3. With a vertical cut at 1.3, what is the full width of the largest symmetric strip?",
      "options": [
        "0.3",
        "0.6",
        "2"
      ],
      "correctAnswer": 1,
      "explanation": "The smaller clearance is 0.3. The full width is twice that."
    }
  ],
  "passingScore": 100,
  "feedbackOnPass": "The experiments illustrate these decisions.",
  "feedbackOnFail": "The Mathematics tab includes worked examples."
}
\`\`\`

\`\`\`quiz
{
  "id": "kernel-quiz",
  "title": "Kernels",
  "description": "Each answer includes the reason behind it.",
  "questions": [
    {
      "id": "k1",
      "type": "multiple-choice",
      "question": "What does a high gamma value in the RBF kernel cause?",
      "options": [
        "Smoother decision boundaries",
        "More complex, tighter decision boundaries",
        "Linear decision boundaries",
        "No effect on the boundary"
      ],
      "correctAnswer": 1,
      "explanation": "High gamma means each point has only local influence, creating tight, complex boundaries that can overfit."
    },
    {
      "id": "k2",
      "type": "multiple-choice",
      "question": "Why is the kernel trick computationally efficient?",
      "options": [
        "It uses fewer training points",
        "It avoids explicit transformation to high-dimensional space",
        "It only works in 2D",
        "It doesn't require optimization"
      ],
      "correctAnswer": 1,
      "explanation": "The kernel trick computes inner products in the transformed space without explicitly computing the transformation, which could be infinite-dimensional."
    }
  ],
  "passingScore": 50,
  "feedbackOnPass": "The experiments illustrate these decisions.",
  "feedbackOnFail": "The Mathematics tab includes worked examples."
}
\`\`\`

\`\`\`quiz
{
  "id": "svm-apply",
  "title": "Scores and Training",
  "description": "Each answer includes the reason behind it.",
  "passingScore": 66,
  "feedbackOnPass": "The experiments illustrate these decisions.",
  "feedbackOnFail": "The Mathematics tab includes worked examples.",
  "questions": [
    {
      "id": "svm-apply0",
      "type": "multiple-choice",
      "question": "For w = (3, 4), how wide is the full margin in canonical scaling?",
      "options": [
        "0.2",
        "0.4",
        "5"
      ],
      "correctAnswer": 1,
      "explanation": "The norm is 5. Each side is 1/5 from the boundary, so the total is 2/5."
    },
    {
      "id": "svm-apply1",
      "type": "multiple-choice",
      "question": "A positive example has score 0.6. What is its hinge loss?",
      "options": [
        "0",
        "0.6",
        "0.4"
      ],
      "correctAnswer": 2,
      "explanation": "The score is positive, so the model chose the right class. The loss is 1 − 0.6 = 0.4."
    },
    {
      "id": "svm-apply2",
      "type": "multiple-choice",
      "question": "A pipeline fits StandardScaler on the entire dataset before cross-validation. What should change?",
      "options": [
        "Put the scaler inside the pipeline",
        "Increase C",
        "Use more folds"
      ],
      "correctAnswer": 0,
      "explanation": "The scaler must learn the mean and variance from each training fold alone."
    },
    {
      "id": "svm-apply3",
      "type": "multiple-choice",
      "question": "A point has a signed score of 0.6. What happens during a hinge-loss update?",
      "options": [
        "Its loss is zero",
        "Its loss is 0.4 and it contributes to the update",
        "It is misclassified"
      ],
      "correctAnswer": 1,
      "explanation": "The score is positive, so the prediction is correct. It falls short of the unit margin by 1 − 0.6 = 0.4."
    },
    {
      "id": "svm-apply4",
      "type": "multiple-choice",
      "question": "At C = 1, two RBF fits score 83.1% on the same validation set. One has 27 support vectors and the other has 38. Which conclusion is justified?",
      "options": [
        "Both will classify every future example identically",
        "The second model is more accurate",
        "The first model needs fewer kernel evaluations per prediction"
      ],
      "correctAnswer": 2,
      "explanation": "Each support vector adds a term to the binary decision function. Equal accuracy can hide different boundaries and different errors."
    },
    {
      "id": "svm-apply5",
      "type": "multiple-choice",
      "question": "A linear SVM has a decision score of −6 and a weight vector of length 3. What is the signed distance to the boundary?",
      "options": [
        "−2",
        "−6",
        "2"
      ],
      "correctAnswer": 0,
      "explanation": "Divide the score by the length of the weight vector. The sign shows which side the point is on."
    }
  ]
}
\`\`\`

## Summary

The widest separator puts the factory cut at 2. The support vectors determine its position. Soft margins allow violations, while kernels extend the same idea to curved boundaries.

## Glossary

- **Hyperplane** — a flat decision boundary in feature space.
- **Support vector** — an example with a nonzero multiplier in the fitted dual solution.
- **Slack** — the shortfall from the required signed score.
- **Kernel** — a function that computes an inner product in a feature space.
- **Gamma** — controls how quickly RBF similarity fades with distance.

## References

### The Originals

- Cortes, C., & Vapnik, V. (1995). [Support-Vector Networks](https://doi.org/10.1007/BF00994018). *Machine Learning*, 20(3), 273-297. The soft margin, and the form used today.

- Boser, B. E., Guyon, I. M., & Vapnik, V. N. (1992). [A Training Algorithm for Optimal Margin Classifiers](https://doi.org/10.1145/130385.130401). *Proceedings of the Fifth Annual Workshop on Computational Learning Theory*, 144-152. Margins meet kernels.

- Aizerman, M. A., Braverman, E. M., & Rozonoer, L. I. (1964). Theoretical Foundations of the Potential Function Method in Pattern Recognition Learning. *Automation and Remote Control*, 25, 821-837.

- Rosenblatt, F. (1958). [The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain](https://doi.org/10.1037/h0042519). *Psychological Review*, 65(6), 386-408.

### What Came After

- Platt, J. (1998). [Fast Training of Support Vector Machines Using Sequential Minimal Optimization](https://doi.org/10.7551/mitpress/1130.003.0016). In *Advances in Kernel Methods*. MIT Press.

- Joachims, T. (1998). [Text Categorization with Support Vector Machines (PDF)](https://www.cs.cornell.edu/people/tj/publications/joachims_98a.pdf). *European Conference on Machine Learning*.

- Chang, C.-C., & Lin, C.-J. (2011). [LIBSVM: A Library for Support Vector Machines](https://doi.org/10.1145/1961189.1961199). *ACM Transactions on Intelligent Systems and Technology*, 2(3), 1-27.

### To Learn More

- [Scikit-learn · SVM mathematics, kernels and practical guidance](https://scikit-learn.org/stable/modules/svm.html)

- Burges, C. J. C. (1998). [A Tutorial on Support Vector Machines for Pattern Recognition](https://doi.org/10.1023/A:1009715923555). *Data Mining and Knowledge Discovery*, 2, 121-167. The tutorial includes proofs of the margin results.

- Vapnik, V. N. (1995). *The Nature of Statistical Learning Theory*. Springer.

- Schölkopf, B., & Smola, A. J. (2002). *Learning with Kernels*. MIT Press.

## Related Concepts

[Compare the SVM boundary](/compare) with [logistic regression](/topic/logistic-regression-article) on the same points. A tolerance band for predicting numbers appears in [support vector regression](/topic/svr-article).
`;export{e as default};
