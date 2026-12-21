const t=`---
id: svm-article
title: "Support Vector Machines: A Visual Journey"
description: Where would you draw a line between two groups of points? Try moving the line to see how an SVM chooses its position.
searchDescription: "Drag a separating line, widen the margin and identify the support vectors. Explore kernels and see how an SVM classifies points it has never seen."
heroImage: /images/margin.svg
duration: 45
difficulty: intermediate
authors:
  - name: Arun Ayyar
    github: oldmonkABA
    affiliation: Pratyaksha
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

You can draw several lines that separate the circles from the squares below. Which one would you choose?

Look at the space on either side of the line. A **support vector machine** (SVM) tries to leave as much room as possible between the two groups. We call that space the **margin**.

## Prerequisites

[Vectors and matrices](/topic/vectors-matrices-article) · [Loss functions](/topic/loss-functions-article) · [Training and test data](/topic/training-test-data-article)

## Evolution

### 1958: Any Line Will Do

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

### 1963: Choose the Widest Road

Vladimir Vapnik and his colleagues asked how much room they could leave on either side of the line. They found a unique widest gap for separable data. The order of the points no longer mattered.

Vapnik called the points that set the edges “extreme vectors” in his 1979 book. Today we call them **support vectors**.

This method needed a straight line that separated every training point. What could you do with a group of points surrounded by another group?

### 1992: Bending the Line

Bernhard Boser, Isabelle Guyon and Vapnik replaced the dot products in the training equations with a **kernel**. This let them work with many more features. Mark Aizerman, Emmanuel Braverman and Lev Rozonoer had used the same idea in 1964.

A straight cut through the new features can trace a curve in the original plot. The team tested the method on character recognition. You can try it on the rings in Intuition.

### 1995: Room for Mistakes

Corinna Cortes and Vapnik allowed points to cross the edge of the margin. Each point pays a penalty based on how far it crosses. The parameter $C$ sets the price per unit.

Their paper called this approach *support-vector networks*. The **soft margin** is what you’ll use in the Python examples.

### 1998: Fast Enough to Use

The training problem has one unknown per example in its dual form. Storing every pairwise comparison takes four times as much memory each time you double the number of examples.

John Platt found a way to update two unknowns at a time. Each update has a short formula. He called the method **sequential minimal optimization** (SMO).

That same year, Thorsten Joachims showed how well SVMs could classify text with thousands of features.

### 2001: From Solver to Library

Chih-Chung Chang and Chih-Jen Lin released LIBSVM as a reusable library. When you call scikit-learn’s \`SVC\` in the Python examples, LIBSVM does the training.

### What Grew From It

| Problem left over | What came next |
|---|---|
| Scores are not probabilities | Logistic regression, or Platt scaling on top |
| Slow with hundreds of thousands of examples | Linear SVMs and approximate kernels |
| The kernel must be chosen by hand | Neural networks, which learn their own features |

SVMs remain a strong choice for small and medium datasets with clear boundaries. Compare them with [Logistic Regression](/topic/logistic-regression-article), or see how the margin acts as [Regularization](/topic/regularization-article).

## Intuition

### Try two different cuts

The circles belong to A. The squares belong to B. Drag the line across the plot. The shaded strip grows until it touches the nearest point on either side. A ring marks each point it touches.

\`\`\`svmplayground
{"experiment":"margin"}
\`\`\`

Keep the tilt at zero. Set the cut to **1.3** and reveal the new points. Two circles land on the wrong side. Move the cut to **2**. Where do those circles land now?

Both cuts got all eight training points right. These four points illustrate when a wider gap helps. On a real dataset you’d check this with examples you held back from training.

At 2, the strip touches the circle at (1, 0) and the squares at (3, 1) and (3, −1). These are the **support vectors**. We’ll use the same eight points in the derivation and the Python code.

### Build Your Own Classifier

Select **Move** and click a point. A dashed ring shows your selection. Solid rings mark the support vectors.

Drag a point near the corner of the plot. Now drag a support vector. Which move changes the line? The model trains again after each edit.

\`\`\`svmplayground
{
  "points": [
    {"x": -1.65, "y": 0.5, "label": "A"},
    {"x": -1.4, "y": -0.4, "label": "A"},
    {"x": -1.15, "y": 0.9, "label": "A"},
    {"x": -0.9, "y": 0.05, "label": "A"},
    {"x": -0.8, "y": -1.15, "label": "A"},
    {"x": -0.2, "y": -0.85, "label": "A"},
    {"x": -0.45, "y": -0.25, "label": "A"},
    {"x": -0.15, "y": 1.25, "label": "B"},
    {"x": 0.35, "y": 0.65, "label": "B"},
    {"x": 0.65, "y": 1.35, "label": "B"},
    {"x": 0.95, "y": -0.55, "label": "B"},
    {"x": 1.5, "y": 0.25, "label": "B"},
    {"x": 1.4, "y": 1.1, "label": "B"},
    {"x": 1.6, "y": -0.9, "label": "B"}
  ]
}
\`\`\`

**Remove a point.** Choose Linear and erase a point without a solid ring. Undo the edit and erase a support vector. If the line stays put, check whether another point took its place.

**Try the rings.** Can a straight line separate the two rings? Switch from Linear to Quadratic. Then try RBF and increase gamma. Use Predict to check what happens between the points.

**Try an outlier.** Choose One outlier. How far does the line move when you raise C? A higher C makes it more expensive to leave a point inside the margin.

### Where would you put the threshold?

Suppose a sensor reads 17, 18 and 20 for class A. For class B it reads 25, 27 and 29. Where would you put the threshold?

Any threshold between 20 and 25 gets all six readings right. Suppose you put it at 20.1. The next A reading comes in at 20.2. You’d call it B.

[sidenote: A threshold chosen to fit a handful of readings may do poorly on new ones. You can check this by setting aside some readings before you train.]

The midpoint is **22.5**. It leaves 2.5 units on each side. Picture a road running from 20 to 25 with the threshold down the middle. Choosing the widest such road gives you the **maximum-margin classifier**.

\`\`\`d3
{
  "width": 700,
  "height": 220,
  "code": "const width=700,height=220;d3.select(container).selectAll('*').remove();const svg=d3.select(container).append('svg').attr('width',width).attr('height',height);svg.append('rect').attr('width',width).attr('height',height).attr('fill','#fafaf9');const m={left:50,right:50};const x=d3.scaleLinear().domain([15,31]).range([m.left,width-m.right]);const y=130;const groupA=[17,18,20];const groupB=[25,27,29];const t=(20+25)/2;svg.append('line').attr('x1',m.left).attr('y1',y).attr('x2',width-m.right).attr('y2',y).attr('stroke','#a8a29e').attr('stroke-width',2);svg.selectAll('.tick').data(d3.range(15,32,2)).enter().append('text').attr('x',d=>x(d)).attr('y',y+25).attr('text-anchor','middle').attr('font-size','11px').attr('fill','#78716c').text(d=>d);svg.append('rect').attr('x',x(20)).attr('y',y-40).attr('width',x(25)-x(20)).attr('height',80).attr('fill','#0d6e6e').attr('opacity',0.1);svg.append('line').attr('x1',x(t)).attr('y1',y-50).attr('x2',x(t)).attr('y2',y+10).attr('stroke','#0d6e6e').attr('stroke-width',2).attr('stroke-dasharray','5,4');svg.append('text').attr('x',x(t)).attr('y',y-58).attr('text-anchor','middle').attr('font-size','12px').attr('font-weight','600').attr('fill','#0d6e6e').text('Max-margin threshold');svg.append('text').attr('x',(x(20)+x(25))/2).attr('y',y+50).attr('text-anchor','middle').attr('font-size','11px').attr('fill','#0d6e6e').text('widest road (margin)');svg.selectAll('.no').data(groupA).enter().append('circle').attr('cx',d=>x(d)).attr('cy',y).attr('r',9).attr('fill','#3b82f6').attr('stroke','#fff').attr('stroke-width',2);svg.selectAll('.ob').data(groupB).enter().append('circle').attr('cx',d=>x(d)).attr('cy',y).attr('r',9).attr('fill','#ef4444').attr('stroke','#fff').attr('stroke-width',2);svg.append('text').attr('x',x(18.3)).attr('y',y-22).attr('text-anchor','middle').attr('font-size','11px').attr('fill','#3b82f6').text('Class A');svg.append('text').attr('x',x(27)).attr('y',y-22).attr('text-anchor','middle').attr('font-size','11px').attr('fill','#ef4444').text('Class B');svg.append('text').attr('x',width/2).attr('y',28).attr('text-anchor','middle').attr('font-size','15px').attr('font-weight','600').attr('fill','#1c1917').text('One feature: the widest road wins');"
}
\`\`\`

### From a Threshold to a Hyperplane

With two features you draw a line. With three you slice the space with a plane. The general name for this flat boundary is a **hyperplane**. We measure the shortest distance to it, straight across the road.

In the eight-point example, the line at 2 leaves one unit on each side. Tilt it slightly. Which square gets closer?

### Which Points Matter?

The model assigns each training point a number called a **multiplier**, $\\alpha_i$. A positive multiplier means the point contributes to the prediction. The playground puts a solid ring around each of these points.

A point can sit right on the edge and still have a multiplier of zero. Click it to check. On noisy data, even points on the wrong side of the line can become support vectors.

### What If the Classes Overlap?

Imagine one mislabeled point deep inside the other group. How far would you move the line for that one point?

A **hard margin** requires an empty road. A **soft margin** allows points inside the road at a cost. You can change that cost with **C** in Mathematics.

### When Lines Aren't Enough

One group sits in the middle of a ring. No straight line separates the two groups. What if we lift the points near the center?

Give each point a height of $z=e^{-(x^2+y^2)}$. The closer it is to the center, the higher it goes.

\`\`\`d3
{
  "width": 720,
  "height": 560,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nlet seed=7;const rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;};\\nconst P=[];for(let i=0;i<45;i++){const a=rnd()*2*Math.PI,r=rnd()*.38;P.push({x:r*Math.cos(a),y:r*Math.sin(a),c:1});}\\nfor(let i=0;i<55;i++){const a=rnd()*2*Math.PI,r=.85+rnd()*.3;P.push({x:r*Math.cos(a),y:r*Math.sin(a),c:-1});}\\nP.forEach(p=>p.z=Math.exp(-(p.x*p.x+p.y*p.y)));\\nconst zIn=d3.min(P.filter(p=>p.c>0),p=>p.z),zOut=d3.max(P.filter(p=>p.c<0),p=>p.z),z0=(zIn+zOut)/2,r0=Math.sqrt(-Math.log(z0));\\nconst W=720,H=430,s=svg(box,W,H).style('cursor','grab').style('touch-action','none');\\nconst c=row(),lift=slider(c,'Lift into 3-D',0,1,0.01,0),plane=button(c,'Show the plane',0),back=button(c,'Drop the plane to 2-D',0),say=status();\\nlet th=.6,ph=.45,showPlane=false,showBack=false;const S=150,cx=W/2,cy=H/2+75,ZH=1.25;\\nconst proj=(x,y,z)=>{const X=x*Math.cos(th)-y*Math.sin(th),Yd=x*Math.sin(th)+y*Math.cos(th);return [cx+S*X,cy+S*Yd*Math.sin(ph)-S*ZH*z*Math.cos(ph),Yd];};\\nconst poly=pts=>pts.map(p=>p.slice(0,2).join(',')).join(' ');\\nfunction draw(){const t=lift.v;lift.o.text(t.toFixed(2));s.selectAll('*').remove();\\n  const sq=(z,e=1.3)=>[[-e,-e],[e,-e],[e,e],[-e,e]].map(([a,b])=>proj(a,b,z));\\n  s.append('polygon').attr('points',poly(sq(0))).attr('fill',soft).attr('fill-opacity',.06).attr('stroke',rule);\\n  d3.range(-1.2,1.21,.4).forEach(v=>{const a=proj(v,-1.3,0),b=proj(v,1.3,0),e=proj(-1.3,v,0),f=proj(1.3,v,0);s.append('line').attr('x1',a[0]).attr('y1',a[1]).attr('x2',b[0]).attr('y2',b[1]).attr('stroke',rule).attr('stroke-opacity',.6);s.append('line').attr('x1',e[0]).attr('y1',e[1]).attr('x2',f[0]).attr('y2',f[1]).attr('stroke',rule).attr('stroke-opacity',.6);});\\n  if(showBack){const ring=d3.range(0,2*Math.PI+.01,.05).map(a=>proj(r0*Math.cos(a),r0*Math.sin(a),0));s.append('polyline').attr('points',poly(ring)).attr('fill','none').attr('stroke',teal).attr('stroke-width',3);}\\n  const Q=P.map(p=>({p,q:proj(p.x,p.y,t*p.z),f:proj(p.x,p.y,0)}));\\n  const dot=d=>{if(t>0)s.append('line').attr('x1',d.f[0]).attr('y1',d.f[1]).attr('x2',d.q[0]).attr('y2',d.q[1]).attr('stroke',soft).attr('stroke-opacity',.25);s.append('circle').attr('cx',d.q[0]).attr('cy',d.q[1]).attr('r',5).attr('fill',d.p.c>0?red:blue).attr('stroke','#fff').attr('stroke-width',1);};\\n  const pv=showPlane&&t>.98;\\n  Q.filter(d=>!pv||d.p.c<0).sort((a,b)=>a.q[2]-b.q[2]).forEach(dot);\\n  if(pv){s.append('polygon').attr('points',poly(sq(z0,1.15))).attr('fill',teal).attr('fill-opacity',.22).attr('stroke',teal).attr('stroke-width',1.5);if(showBack){d3.range(0,2*Math.PI,Math.PI/6).forEach(a=>{const u=proj(r0*Math.cos(a),r0*Math.sin(a),z0),v=proj(r0*Math.cos(a),r0*Math.sin(a),0);s.append('line').attr('x1',u[0]).attr('y1',u[1]).attr('x2',v[0]).attr('y2',v[1]).attr('stroke',teal).attr('stroke-dasharray','3 3');});}Q.filter(d=>d.p.c>0).sort((a,b)=>a.q[2]-b.q[2]).forEach(dot);}\\n  s.append('text').attr('x',14).attr('y',22).attr('fill',soft).attr('font-size','12px').text('Drag to turn the view');\\n  if(t>0)s.append('text').attr('x',14).attr('y',40).attr('fill',soft).attr('font-size','12px').text('height z = '+(t<1?t.toFixed(2)+' × ':'')+'exp(−(x² + y²))');\\n  plane.attr('disabled',t<.98?true:null).style('opacity',t<.98?.4:1).text(showPlane?'Hide the plane':'Show the plane');back.attr('disabled',pv?null:true).style('opacity',pv?1:.4);\\n  say.html(t===0?'Flat on the page: the red cluster sits inside the blue ring. No straight line separates them. Slide the lift to give every point a height.':t<.98?'Points near the centre rise the most. The red cluster climbs while the blue ring stays low.':!showPlane?'Fully lifted. Red sits above every blue point. Now a flat plane can go between them; press <b>Show the plane</b>.':!showBack?'A flat plane at height '+z0.toFixed(2)+' separates the two classes perfectly. In 3-D the problem is <b>linearly separable</b>.':'Drop the plane back onto the floor and it lands as a <b>circle</b> of radius '+r0.toFixed(2)+'. A straight cut in 3-D is a curved boundary in 2-D.');}\\ns.call(d3.drag().on('start',()=>s.style('cursor','grabbing')).on('drag',e=>{th+=e.dx*.01;ph=Math.max(.05,Math.min(1.45,ph-e.dy*.01));draw();}).on('end',()=>s.style('cursor','grab')));\\nlift.i.on('input',()=>{if(lift.v<.98){showPlane=false;showBack=false;}draw();});plane.on('click',()=>{showPlane=!showPlane;if(!showPlane)showBack=false;draw();});back.on('click',()=>{showBack=!showBack;draw();});draw();\\n"
}
\`\`\`

Drag the plot to look at it from the side. Turn the lift all the way up and show the plane. You can now slide a flat plane between the two groups.

Project the boundary onto the floor. See the circle? That’s the boundary you would need to draw on the original plot.

[sidenote: This lift uses one Gaussian bump centred at the origin. An SVM with the RBF kernel adds up Gaussian bumps centred on its support vectors.]

Try the same idea on **XOR**. Here the two points in each class sit at opposite corners.

\`\`\`d3
{
  "width": 700,
  "height": 400,
  "code": "const width=700,height=400;const margin={top:50,right:50,bottom:50,left:50};d3.select(container).selectAll('*').remove();const svg=d3.select(container).append('svg').attr('width',width).attr('height',height);svg.append('rect').attr('width',width).attr('height',height).attr('fill','#fafaf9');const g=svg.append('g').attr('transform',\`translate(\${margin.left},\${margin.top})\`);const innerWidth=width-margin.left-margin.right;const innerHeight=height-margin.top-margin.bottom;const xScale=d3.scaleLinear().domain([-2,2]).range([0,innerWidth]);const yScale=d3.scaleLinear().domain([-2,2]).range([innerHeight,0]);g.append('g').attr('opacity',0.15).call(d3.axisLeft(yScale).tickSize(-innerWidth).tickFormat(''));g.append('g').attr('transform',\`translate(0,\${innerHeight})\`).attr('opacity',0.15).call(d3.axisBottom(xScale).tickSize(-innerHeight).tickFormat(''));const xorData=[{x:-1,y:-1,c:1},{x:1,y:1,c:1},{x:-1,y:1,c:-1},{x:1,y:-1,c:-1},{x:-0.8,y:-0.9,c:1},{x:0.9,y:0.8,c:1},{x:-0.9,y:0.8,c:-1},{x:0.8,y:-0.9,c:-1}];g.selectAll('.point').data(xorData).enter().append('circle').attr('cx',d=>xScale(d.x)).attr('cy',d=>yScale(d.y)).attr('r',12).attr('fill',d=>d.c===1?'#3b82f6':'#ef4444').attr('stroke','#fff').attr('stroke-width',2);svg.append('text').attr('x',width/2).attr('y',25).attr('text-anchor','middle').attr('font-size','16px').attr('font-weight','600').text('The XOR Problem: Not Linearly Separable');g.append('text').attr('x',innerWidth/2).attr('y',innerHeight+35).attr('text-anchor','middle').attr('font-size','12px').attr('fill','#57534e').text('No single line can separate red from blue!');"
}
\`\`\`

Give each point the height $z=x_1x_2$. The blue points have a positive product. The red points have a negative one. A plane at $z=0$ now separates them.

### Three Classes, Three Decisions

Suppose a document can be about sport, finance or science. How can a classifier trained to answer a yes-or-no question pick one of three topics?

**One vs one** gives each pair of classes a vote. **One vs rest** gives each class a score against all the others.

Tap the map to move the cross. Select a pair to see its dividing line. Switch strategies to see how the prediction changes.

\`\`\`svmplayground
{"experiment":"multiclass"}
\`\`\`

Both methods train three models here. With ten classes, one vs one needs 45 models and one vs rest needs 10. To turn scores into probabilities, see the section on calibration in In Practice.

### What Else Can a Margin Do?

**Support vector regression (SVR)** predicts a number such as travel time. Suppose you allow five minutes of error. A three-minute delay costs nothing. An eight-minute delay contributes three minutes of **ε-insensitive loss**.

A **one-class SVM** can learn the usual range of readings from a machine running normally. A reading outside that range is worth investigating.

## Mathematics

\`\`\`d3
{
  "width": 720,
  "height": 300,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst A='#078880', B='#db7028';\\nconst title=box.append('div').style('font-size','1.2rem').style('font-weight',700);\\nconst s=svg(box,560,208).attr('role','img');\\nconst x=d3.scaleLinear([14,31],[12,548]),Y=99;\\nconst pts=[[17,-1],[18,-1],[20,-1],[25,1],[27,1],[29,1]];\\nconst text=(v,h,t,col,size=18)=>s.append('text').attr('x',x(v)).attr('y',h).attr('fill',col).attr('font-size',size).attr('font-weight',600).attr('text-anchor','middle').text(t);\\nconst c=row(),overlap=false;\\nconst ws=overlap?null:slider(c,'Weight w',0.2,1,0.01,0.4);\\nconst snap=button(c,overlap?'Remove 21 and 23':'Reset to widest road',1),say=status();\\nlet extra=overlap;\\ntitle.text(overlap?'Can one threshold still separate the classes?':'How wide can the road be?');\\nfunction draw(){\\n  const w=overlap?0.4:ws.v,left=22.5-1/w,right=22.5+1/w;\\n  if(ws)ws.o.text(w.toFixed(2));\\n  s.selectAll('*').remove();\\n  s.attr('aria-label','Road from '+left.toFixed(2)+' to '+right.toFixed(2)+'. Class A at 17, 18, 20'+(extra?', 23':'')+'. Class B at '+(extra?'21, ':'')+'25, 27, 29.');\\n  s.append('rect').attr('x',x(left)).attr('y',45).attr('width',x(right)-x(left)).attr('height',110).attr('fill',teal).attr('fill-opacity',.12);\\n  text(16.6,26,'Class A',A);text(28.4,26,'Class B',B);\\n  text(22.5,26,'Center 22.5',ink);\\n  for(const v of [left,22.5,right]){\\n    s.append('line').attr('x1',x(v)).attr('x2',x(v)).attr('y1',42).attr('y2',153).attr('stroke',v===22.5?ink:teal).attr('stroke-width',2).attr('stroke-dasharray',v===22.5?null:'5 4');\\n  }\\n  for(const [v,sign,t,col] of [[left,-1,'xₗ',A],[right,1,'xᵣ',B]]){\\n    text(v+sign*0.48,57,t,col,21);\\n    text(v+sign*1.3,151,sign<0?'zₗ = −1':'zᵣ = +1',col);\\n  }\\n  s.append('line').attr('x1',x(14)).attr('x2',x(31)).attr('y1',Y).attr('y2',Y).attr('stroke',ink).attr('opacity',.45);\\n  s.append('path').attr('d','M'+x(left)+' 155v9H'+x(right)+'v-9').attr('fill','none').attr('stroke',ink).attr('stroke-width',1.5);\\n  text(22.5,194,'Width '+(2/w).toFixed(2),ink,20);\\n  for(const [v,y] of extra?[...pts,[21,1],[23,-1]]:pts){\\n    const m=y*w*(v-22.5);\\n    if(m<=1+1e-8)s.append('circle').attr('cx',x(v)).attr('cy',Y).attr('r',14).attr('fill','none').attr('stroke',ink).attr('stroke-width',1.7).attr('stroke-dasharray',m<1-1e-8?'3 2':null);\\n    if(y<0)s.append('circle').attr('cx',x(v)).attr('cy',Y).attr('r',9).attr('fill',A);\\n    else s.append('rect').attr('x',x(v)-8).attr('y',Y-8).attr('width',16).attr('height',16).attr('fill',B);\\n    text(v,81,v,ink,18);\\n  }\\n  if(overlap){\\n    snap.text(extra?'Remove 21 and 23':'Add 21 and 23');\\n    say.text(extra?'The square at 21 and the circle at 23 both land on the wrong side.':'All six readings satisfy the rule. The road touches 20 and 25.');\\n  } else {\\n    say.html('<b>xₗ = '+left.toFixed(2)+' &nbsp; xᵣ = '+right.toFixed(2)+'</b><br>'+(w<0.4?'Too wide. The road covers training points. Move right to narrow it.':w===0.4?'The edges touch 20 and 25. Move the slider left to see why the road cannot get any wider.':'All six points clear the road. Move left to use the remaining space.'));\\n  }\\n}\\nif(ws)ws.i.on('input',draw);\\nsnap.on('click',()=>{if(overlap)extra=!extra;else ws.v=0.4;draw();});draw();"
}
\`\`\`

### Find the width from the two edges

Look at 20 and 25. Move the slider left and both points end up inside the road. Reset the slider and the edges touch those two points again. These are our **support vectors**.

How would we find those edges if we had a thousand readings?

Start with the largest reading in A and the smallest reading in B. If there’s a gap between them, those two readings give us the edges of the widest road.

For each reading $x$, we calculate a score $z=wx+b$. The weight $w$ tells us how much the score changes when $x$ goes up by one. The bias $b$ shifts every score by the same amount.

Let’s give the center a score of zero. We’ll use $-1$ for the left edge and $+1$ for the right.

| Edge | Position | Score |
|---|---|---|
| Left | xₗ | zₗ = wxₗ + b = −1 |
| Right | xᵣ | zᵣ = wxᵣ + b = +1 |

We know the score at each edge. We need its position on the number line. Solve $z=wx+b$ for $x$.

$$x_l=\\frac{-1-b}{w},\\qquad x_r=\\frac{1-b}{w}$$

The width is the distance between those two positions. When we subtract, $b$ drops out.

$$\\text{width}=|x_r-x_l|$$

$$=\\left|\\frac{1-b}{w}-\\frac{-1-b}{w}\\right|=\\frac{2}{|w|}$$

Our road runs from 20 to 25. Its width is 5. That gives us $|w|=2/5=0.4$. We take the positive value because the scores increase to the right.

The center is at 22.5. Its score is zero, so $b=-0.4\\times22.5=-9$. Try doubling $w$ to 0.8 in the diagram. What happens to the width?

[sidenote: Why use −1 and +1? Doubling every score leaves the predicted classes unchanged. We fix the edge scores so we can compare widths on the same scale.]

### Turn two class rules into one

Could we keep making $w$ smaller? Set it to 0.2. The road is now ten units wide. Four readings are inside it.

Here’s how we keep each class on its own side.

- Class A must have $wx_i+b\\le -1$.
- Class B must have $wx_i+b\\ge +1$.

Label each A with $y_i=-1$ and each B with $y_i=+1$. Click **Multiply each bar by its label**. Watch what happens to 20 and 25.

\`\`\`d3
{
  "width": 720,
  "height": 420,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#078880',red='#db7028';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst pts=[[17,-1],[18,-1],[20,-1],[25,1],[27,1],[29,1]],w=0.4,b=-9;\\nconst s=svg(box,720,330),x=d3.scaleBand(pts.map(p=>p[0]),[70,700]).padding(.35),y=d3.scaleLinear([-3,3],[290,30]);\\nconst c=row(),go=button(c,'Multiply each bar by its label y',1),say=status();let folded=false;\\ns.append('g').attr('transform','translate(70,0)').call(d3.axisLeft(y).ticks(6)).style('color',soft).style('font-size','18px');\\ns.append('line').attr('x1',70).attr('x2',700).attr('y1',y(0)).attr('y2',y(0)).attr('stroke',soft);\\n[[1,red,'+1','gp'],[-1,blue,'−1','gm']].forEach(([v,col,t,k])=>{s.append('line').attr('class',k).attr('x1',70).attr('x2',700).attr('y1',y(v)).attr('y2',y(v)).attr('stroke',col).attr('stroke-dasharray','6 4');s.append('text').attr('class',k).attr('x',696).attr('text-anchor','end').attr('y',y(v)-6).attr('fill',col).attr('font-size','18px').text(t);});\\nconst zone=s.append('rect').attr('x',70).attr('width',630).attr('y',y(3)).attr('height',y(1)-y(3)).attr('fill',teal).attr('fill-opacity',0);\\nconst bars=s.selectAll('.bar').data(pts).enter().append('rect').attr('x',d=>x(d[0])).attr('width',x.bandwidth()).attr('fill',d=>d[1]<0?blue:red).attr('fill-opacity',.8);\\nconst vals=s.selectAll('.val').data(pts).enter().append('text').attr('x',d=>x(d[0])+x.bandwidth()/2).attr('text-anchor','middle').attr('font-size','18px').attr('font-weight','700').attr('fill',ink);\\ns.selectAll('.lab').data(pts).enter().append('text').attr('x',d=>x(d[0])+x.bandwidth()/2).attr('y',318).attr('text-anchor','middle').attr('font-size','18px').attr('fill',soft).text(d=>(d[1]<0?'A · ':'B · ')+d[0]);\\ns.append('text').attr('x',14).attr('y',18).attr('fill',soft).attr('font-size','18px').attr('class','ylab');\\nfunction draw(t){const v=d=>(folded?d[1]:1)*(w*d[0]+b);\\n  bars.transition().duration(t).attr('y',d=>y(Math.max(0,v(d)))).attr('height',d=>Math.abs(y(0)-y(v(d))));\\n  vals.transition().duration(t).attr('y',d=>v(d)>=0?y(v(d))-6:y(v(d))+16).text(d=>fmt(v(d),1));\\n  zone.transition().duration(t).attr('fill-opacity',folded?.12:0);s.selectAll('.gm').transition().duration(t).attr('opacity',folded?0:1);\\n  s.select('.ylab').text(folded?'y × z':'z');go.text(folded?'Undo':'Multiply each bar by its label y');\\n  say.html(folded?'The Class A bars flipped up. Now <b>every</b> bar reaches the +1 line, so one rule covers both classes: <b>y<sub>i</sub>(w·x<sub>i</sub> + b) ≥ 1</b>.':'Class A bars reach −1 or lower. Class B bars reach +1 or higher. Watch what happens to the negative scores.');}\\ngo.on('click',()=>{folded=!folded;draw(700);});draw(0);\\n"
}
\`\`\`

At 20 we get $(-1)(-1)=1$. At 25 we get $(+1)(+1)=1$. All the other bars reach higher than 1. One rule now covers both classes.

$$y_i(wx_i+b)\\ge 1$$

We want the smallest $|w|$ that satisfies this rule. We can minimize $w^2$ instead because squaring preserves the order of nonnegative numbers. The factor of $1/2$ makes the derivative come out to $w$.

Here’s the full **hard-margin SVM** for one feature.

$$\\min_{w,b}\\frac{w^2}{2}\\qquad\\text{subject to }y_i(wx_i+b)\\ge1\\quad\\text{for every }i.$$

### What changes in two dimensions?

\`\`\`interactive-tuner
{
  "id": "worked-tuner",
  "title": "Beat the Max-Margin Line",
  "description": "Rotate and shift a candidate separating line.",
  "parameters": [
    { "name": "angle", "label": "Line angle", "type": "slider", "min": -90, "max": 90, "step": 1, "default": 0, "unit": "°" },
    { "name": "offset", "label": "Line offset", "type": "slider", "min": -2, "max": 8, "step": 0.1, "default": 2, "unit": "" }
  ],
  "linkedVisualization": "worked-demo",
  "explanation": "At x₁ = 2 you have one unit of space on each side. Try tilting the line to see which point gets closer."
}
\`\`\`

Start at zero degrees with the offset at 2. The left edge touches the circle at $(1,0)$. The right edge touches the squares at $(3,1)$ and $(3,-1)$. Tilt the line a few degrees. Which square gets closer?

Could a tilted line give us more room? Imagine joining the two squares with a straight line. Its midpoint is $(3,0)$. Any straight boundary that keeps both squares on the right also keeps their midpoint there.

The midpoint is two units from the circle at $(1,0)$. That’s the most room we can have. The vertical road already uses all of it.

Each coordinate now gets its own weight. The score is

$$f(x)=w_1x_1+w_2x_2+b=w^T x+b.$$

The vector $w=(w_1,w_2)$ points straight across the road. Move one unit in that direction and the score rises by $\\|w\\|=\\sqrt{w_1^2+w_2^2}$.

The score goes from $-1$ to $+1$ across the road. Its width is therefore $2/\\|w\\|$. A point with score $f(x)$ lies $|f(x)|/\\|w\\|$ units from the center line.

With more features we add one weight per feature. The same rule works in any number of dimensions. We call this the **primal problem**.

$$\\min_{w,b}\\frac{\\|w\\|^2}{2}\\qquad\\text{subject to }y_i(w^T x_i+b)\\ge1.$$

Let’s check the vertical line in the plot. Moving up or down leaves the score unchanged, so $w_2=0$. At the two edges we have $w_1+b=-1$ and $3w_1+b=1$.

Subtract the first equation from the second. That gives $2w_1=2$. We get $w=(1,0)$ and $b=-2$. We’ll check the score $f(x)=x_1-2$ in Python.

### How does the solver find the support vectors?

In the plot we could pick out the three support vectors by eye. How can we find them from the equations?

Write each constraint as $y_i f(x_i)-1\\ge0$. At the edge, the left side is zero. Farther out, it’s positive.

Give each point a nonnegative **Lagrange multiplier** $\\alpha_i$. Multiply each constraint by its multiplier and subtract the sum from $\\|w\\|^2/2$.

$$\\mathcal L=\\frac12\\|w\\|^2-\\sum_i\\alpha_i\\big(y_i(w^Tx_i+b)-1\\big)$$

Why the minus sign? Suppose a point falls inside the road. Its constraint is negative. Subtracting that term increases $\\mathcal L$. We can make the penalty as large as we like by increasing $\\alpha_i$.

For a point beyond the edge, increasing $\\alpha_i$ lowers $\\mathcal L$. To maximize $\\mathcal L$ for a feasible road, we set that point’s multiplier to zero. This is why the points far from the road drop out of the solution.

For fixed multipliers, differentiate with respect to the weights and bias. Set each derivative to zero.

$$\\frac{\\partial\\mathcal L}{\\partial w}=w-\\sum_i\\alpha_i y_i x_i=0$$

$$\\frac{\\partial\\mathcal L}{\\partial b}=-\\sum_i\\alpha_i y_i=0$$

The first equation tells us how to calculate $w$ from the training points. The second tells us that the multipliers on each side add up to the same amount.

$$w=\\sum_i\\alpha_i y_i x_i,\\qquad \\sum_i\\alpha_i y_i=0$$

Look again at the two squares and the circle. The squares are mirror images, so give each a multiplier $a$. The circle needs a multiplier of $2a$ to balance them.

The vertical contributions cancel. Horizontally we get $3a+3a-2a=1$. That gives **0.25** for each square and **0.5** for the circle. The other five multipliers are zero.

### Why dot products appear

Put these results back into $\\mathcal L$. The terms containing $b$ cancel. The two terms involving $w$ add up to $-\\tfrac12\\|w\\|^2$.

$$\\mathcal L=\\sum_i\\alpha_i-\\frac12 w^Tw.$$

Replace each $w$ in $w^Tw$ with the sum we found above. We now have a problem in the multipliers alone. This is the **dual problem**. We want to maximize

$$\\sum_i\\alpha_i-\\frac12\\sum_{i,j}\\alpha_i\\alpha_j y_i y_j(x_i^Tx_j)$$

subject to $\\alpha_i\\ge0$ and $\\sum_i\\alpha_i y_i=0$.

Pick any hard-margin support vector $x_k$ to find the bias $b=y_k-w^T x_k$. We can now write the score for a new point $x$.

$$f(x)=\\sum_i\\alpha_i y_i(x_i^Tx)+b.$$

During training we take the dot product of two training points, $x_i^Tx_j$. For a prediction we take the dot product of a support vector and the new point, $x_i^Tx$. We’ll use both of these when we get to kernels.

### What if no road fits?

\`\`\`d3
{
  "width": 720,
  "height": 300,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst A='#078880', B='#db7028';\\nconst title=box.append('div').style('font-size','1.2rem').style('font-weight',700);\\nconst s=svg(box,560,208).attr('role','img');\\nconst x=d3.scaleLinear([14,31],[12,548]),Y=99;\\nconst pts=[[17,-1],[18,-1],[20,-1],[25,1],[27,1],[29,1]];\\nconst text=(v,h,t,col,size=18)=>s.append('text').attr('x',x(v)).attr('y',h).attr('fill',col).attr('font-size',size).attr('font-weight',600).attr('text-anchor','middle').text(t);\\nconst c=row(),overlap=true;\\nconst ws=overlap?null:slider(c,'Weight w',0.2,1,0.01,0.4);\\nconst snap=button(c,overlap?'Remove 21 and 23':'Reset to widest road',1),say=status();\\nlet extra=overlap;\\ntitle.text(overlap?'Can one threshold still separate the classes?':'How wide can the road be?');\\nfunction draw(){\\n  const w=overlap?0.4:ws.v,left=22.5-1/w,right=22.5+1/w;\\n  if(ws)ws.o.text(w.toFixed(2));\\n  s.selectAll('*').remove();\\n  s.attr('aria-label','Road from '+left.toFixed(2)+' to '+right.toFixed(2)+'. Class A at 17, 18, 20'+(extra?', 23':'')+'. Class B at '+(extra?'21, ':'')+'25, 27, 29.');\\n  s.append('rect').attr('x',x(left)).attr('y',45).attr('width',x(right)-x(left)).attr('height',110).attr('fill',teal).attr('fill-opacity',.12);\\n  text(16.6,26,'Class A',A);text(28.4,26,'Class B',B);\\n  text(22.5,26,'Center 22.5',ink);\\n  for(const v of [left,22.5,right]){\\n    s.append('line').attr('x1',x(v)).attr('x2',x(v)).attr('y1',42).attr('y2',153).attr('stroke',v===22.5?ink:teal).attr('stroke-width',2).attr('stroke-dasharray',v===22.5?null:'5 4');\\n  }\\n  for(const [v,sign,t,col] of [[left,-1,'xₗ',A],[right,1,'xᵣ',B]]){\\n    text(v+sign*0.48,57,t,col,21);\\n    text(v+sign*1.3,151,sign<0?'zₗ = −1':'zᵣ = +1',col);\\n  }\\n  s.append('line').attr('x1',x(14)).attr('x2',x(31)).attr('y1',Y).attr('y2',Y).attr('stroke',ink).attr('opacity',.45);\\n  s.append('path').attr('d','M'+x(left)+' 155v9H'+x(right)+'v-9').attr('fill','none').attr('stroke',ink).attr('stroke-width',1.5);\\n  text(22.5,194,'Width '+(2/w).toFixed(2),ink,20);\\n  for(const [v,y] of extra?[...pts,[21,1],[23,-1]]:pts){\\n    const m=y*w*(v-22.5);\\n    if(m<=1+1e-8)s.append('circle').attr('cx',x(v)).attr('cy',Y).attr('r',14).attr('fill','none').attr('stroke',ink).attr('stroke-width',1.7).attr('stroke-dasharray',m<1-1e-8?'3 2':null);\\n    if(y<0)s.append('circle').attr('cx',x(v)).attr('cy',Y).attr('r',9).attr('fill',A);\\n    else s.append('rect').attr('x',x(v)-8).attr('y',Y-8).attr('width',16).attr('height',16).attr('fill',B);\\n    text(v,81,v,ink,18);\\n  }\\n  if(overlap){\\n    snap.text(extra?'Remove 21 and 23':'Add 21 and 23');\\n    say.text(extra?'The square at 21 and the circle at 23 both land on the wrong side.':'All six readings satisfy the rule. The road touches 20 and 25.');\\n  } else {\\n    say.html('<b>xₗ = '+left.toFixed(2)+' &nbsp; xᵣ = '+right.toFixed(2)+'</b><br>'+(w<0.4?'Too wide. The road covers training points. Move right to narrow it.':w===0.4?'The edges touch 20 and 25. Move the slider left to see why the road cannot get any wider.':'All six points clear the road. Move left to use the remaining space.'));\\n  }\\n}\\nif(ws)ws.i.on('input',draw);\\nsnap.on('click',()=>{if(overlap)extra=!extra;else ws.v=0.4;draw();});draw();"
}
\`\`\`

Look at the new square at 21. To classify it as B, the threshold needs to fall to its left. The circle at 23 needs the threshold to fall to its right. No single threshold can do both.

We can allow each point to fall short of its required score. We call this shortfall **slack** and write it as $\\xi_i$. Each unit of slack costs $C$.

$$\\min_{w,b,\\xi}\\frac12\\|w\\|^2+C\\sum_i\\xi_i$$

$$y_i f(x_i)\\ge1-\\xi_i,\\qquad \\xi_i\\ge0$$

Take the square at 21. Its score is $0.4(21)-9=-0.6$. It needs to reach $+1$. The gap is **1.6**. Set the slider below to $-0.6$ to check.

### How much hinge loss does a point have?

Multiply the score $f(x)=w^Tx+b$ by the true label $y$. The result is the signed score $m=yf(x)$. How far is it below 1? For $C>0$, that shortfall gives the smallest slack the point needs.

$$\\xi_i=\\max(0,1-y_i f(x_i))$$

This shortfall is the **hinge loss**. Move the square from right to left. The dot on the graph tracks the loss as you move.

\`\`\`svmplayground
{"experiment":"hinge"}
\`\`\`

Stop at $m=0.6$. The model gets the class right. The point still needs another 0.4 to reach the edge.

At $m=-0.5$ the model gets the class wrong. The loss is 1.5. If $C=2$, the two points together cost $2(0.4+1.5)=3.8$.

Replace each slack term with its hinge loss. Divide the whole objective by $Cn$ to get the average loss across $n$ examples. Dividing by a positive constant leaves the best choice of $w$ and $b$ unchanged.

$$\\frac{\\lambda}{2}\\|w\\|^2+\\frac{1}{n}\\sum_i\\max(0,1-y_i f(x_i)),\\qquad \\lambda=\\frac{1}{Cn}$$

This is the average-loss convention used by the first Python example. Holding the sample size fixed, increasing C weakens regularization.

### What does C control?

What happens if we double **C**? The same amount of slack now costs twice as much. The model may narrow the road to bring a few points closer to their own side.

Watch the blue point at (6.2, 5.4) and the red point at (3.9, 5.3). Move the slider to train the SVM again. You can also click the plot to add a point of your own.

\`\`\`d3
{
  "width": 720,
  "height": 560,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst base=[[2,2.5,-1],[3,2,-1],[2.5,3.8,-1],[3.6,3,-1],[1.5,4.2,-1],[4.2,1.8,-1],[3.2,4.6,-1],[1.8,1.4,-1],[4.6,3.6,-1],[6.2,5.4,-1],\\n [7,6.5,1],[8,6,1],[6.5,7.8,1],[7.6,7.4,1],[8.6,7.6,1],[6,6.6,1],[7.2,5.2,1],[8.4,4.8,1],[5.6,8.4,1],[3.9,5.3,1]];\\nlet P=base.map(p=>p.slice());\\nfunction train(P,C){const n=P.length,y=P.map(p=>p[2]),K=(i,j)=>P[i][0]*P[j][0]+P[i][1]*P[j][1];const a=new Array(n).fill(0);let b=0;\\n  const f=i=>{let s=b;for(let k=0;k<n;k++)if(a[k])s+=a[k]*y[k]*K(k,i);return s;};\\n  let passes=0,it=0;while(passes<5&&it<400){it++;let ch=0;\\n    for(let i=0;i<n;i++){const Ei=f(i)-y[i];if(!((y[i]*Ei<-1e-4&&a[i]<C)||(y[i]*Ei>1e-4&&a[i]>0)))continue;\\n      const E=d3.range(n).map(k=>f(k)-y[k]);const order=d3.range(n).filter(k=>k!==i).sort((p,q)=>Math.abs(Ei-E[q])-Math.abs(Ei-E[p]));\\n      for(const j of order){const Ej=E[j],ai=a[i],aj=a[j];let L,H;if(y[i]!==y[j]){L=Math.max(0,aj-ai);H=Math.min(C,C+aj-ai);}else{L=Math.max(0,ai+aj-C);H=Math.min(C,ai+aj);}\\n        if(H-L<1e-12)continue;const eta=2*K(i,j)-K(i,i)-K(j,j);if(eta>=0)continue;let nj=Math.min(H,Math.max(L,aj-y[j]*(Ei-Ej)/eta));if(Math.abs(nj-aj)<1e-9)continue;\\n        const ni=ai+y[i]*y[j]*(aj-nj);a[i]=ni;a[j]=nj;\\n        const b1=b-Ei-y[i]*(ni-ai)*K(i,i)-y[j]*(nj-aj)*K(i,j),b2=b-Ej-y[i]*(ni-ai)*K(i,j)-y[j]*(nj-aj)*K(j,j);\\n        b=(ni>0&&ni<C)?b1:(nj>0&&nj<C)?b2:(b1+b2)/2;ch++;break;}}\\n    passes=ch?0:passes+1;}\\n  const w=[0,0];a.forEach((v,k)=>{w[0]+=v*y[k]*P[k][0];w[1]+=v*y[k]*P[k][1];});\\n  const wx=P.map(p=>w[0]*p[0]+w[1]*p[1]),hinge=bb=>d3.sum(P,(p,k)=>Math.max(0,1-y[k]*(wx[k]+bb))),cand=P.map((p,k)=>y[k]-wx[k]),hv=cand.map(hinge),hm=Math.min(...hv),best=cand.filter((v,k)=>hv[k]<hm+1e-9);b=(Math.min(...best)+Math.max(...best))/2;\\n  return {w,b,a};}\\nconst s=svg(box,720,470).style('cursor','crosshair'),x=d3.scaleLinear([0,10],[50,700]),yS=d3.scaleLinear([0,10],[440,15]);\\nconst c=row(),cs=slider(c,'C (log scale)',-2,2,0.05,0),add=button(c,'Click adds: red',0),reset=button(c,'Reset points',0),say=status();let addCls=1;\\nfunction draw(){const C=10**cs.v,{w,b,a}=train(P,C),nw=Math.hypot(w[0],w[1]);cs.o.text(C<1?C.toFixed(2):C.toFixed(C<10?1:0));s.selectAll('*').remove();\\n  s.append('g').attr('transform','translate(0,440)').call(d3.axisBottom(x).ticks(5)).style('color',soft);s.append('g').attr('transform','translate(50,0)').call(d3.axisLeft(yS).ticks(5)).style('color',soft);\\n  const id='c'+Math.random().toString(36).slice(2);s.append('clipPath').attr('id',id).append('rect').attr('x',50).attr('y',15).attr('width',650).attr('height',425);const g=s.append('g').attr('clip-path','url(#'+id+')');\\n  const lineAt=v=>{if(Math.abs(w[1])>1e-9){const yy=t=>(v-b-w[0]*t)/w[1];return [[0,yy(0)],[10,yy(10)]];}const xx=(v-b)/w[0];return [[xx,0],[xx,10]];};\\n  if(nw>1e-9){const band=[...lineAt(-1),...lineAt(1).reverse()];g.append('polygon').attr('points',band.map(p=>x(p[0])+','+yS(p[1])).join(' ')).attr('fill',teal).attr('fill-opacity',.1);\\n    [[-1,blue,'5 4'],[0,teal,null],[1,red,'5 4']].forEach(([v,col,da])=>{const L=lineAt(v);g.append('line').attr('x1',x(L[0][0])).attr('y1',yS(L[0][1])).attr('x2',x(L[1][0])).attr('y2',yS(L[1][1])).attr('stroke',col).attr('stroke-width',v?1.5:2.5).attr('stroke-dasharray',da);});}\\n  let sv=0,inside=0,wrong=0,slack=0;\\n  P.forEach((p,k)=>{const m=p[2]*(w[0]*p[0]+w[1]*p[1]+b),xi=Math.max(0,1-m);slack+=xi;if(a[k]>1e-6)sv++;if(xi>1e-3)inside++;if(m<0)wrong++;\\n    if(a[k]>1e-6)g.append('circle').attr('cx',x(p[0])).attr('cy',yS(p[1])).attr('r',12).attr('fill','none').attr('stroke',ink).attr('stroke-width',1.5);\\n    g.append('circle').attr('cx',x(p[0])).attr('cy',yS(p[1])).attr('r',7).attr('fill',p[2]>0?red:blue).attr('stroke','#fff').attr('stroke-width',1.5);\\n    if(m<0)g.append('text').attr('x',x(p[0])+9).attr('y',yS(p[1])-8).attr('font-size','13px').attr('font-weight',700).attr('fill',warm).text('✗');});\\n  s.append('text').attr('x',60).attr('y',32).attr('font-size','12px').attr('fill',soft).text('Ringed: support vectors. ✗: on the wrong side. Click the plot to add a point.');\\n  say.html('C = <b>'+(C<1?C.toFixed(2):C.toFixed(1))+'</b>. Road width 2/‖w‖ = <b>'+(2/nw).toFixed(2)+'</b> · support vectors <b>'+sv+'</b> · points inside the road or beyond <b>'+inside+'</b> · on the wrong side <b>'+wrong+'</b> · total slack Σξ = <b>'+slack.toFixed(2)+'</b>. '+(C<0.1?'Violations are cheap, so the road is wide and many points sit in it.':C>10?'Violations are expensive, so the road narrows and tilts to squeeze points out of it.':'Move C to trade road width against violations.'));}\\ns.on('click',e=>{const [mx,my]=d3.pointer(e);if(mx<50||mx>700||my<15||my>440)return;P.push([x.invert(mx),yS.invert(my),addCls]);draw();});\\nadd.on('click',()=>{addCls=-addCls;add.text('Click adds: '+(addCls>0?'red':'blue'));});reset.on('click',()=>{P=base.map(p=>p.slice());draw();});cs.i.on('input',draw);draw();\\n"
}
\`\`\`

Compare $C=0.01$ with $C=10$. How much did the width change? How many points changed sides?

C sets the price of the total shortfall. Two fits can make the same number of mistakes at different costs. If two identical points have opposite labels, every value of C will leave at least one mistake.

Use validation scores to choose C.

### What changes in the dual?

Slack puts an upper limit on each multiplier. The dual objective stays the same. Its bounds are now $0\\le\\alpha_i\\le C$.

Points inside the margin can now be support vectors. To calculate $b$ from a single point, choose one with $0<\\alpha_i<C$.

### Why update two multipliers at a time?

The dual requires $\\sum_i\\alpha_i y_i=0$. Changing a single multiplier would generally violate that equality. **Sequential minimal optimization (SMO)** updates a pair at a time.

Start with two points from opposite classes. Set both multipliers to zero. Increase each by $t$. Their signed contributions still cancel.

For $(-1,0)$ and $(1,0)$ with a linear kernel, the dual becomes $2t-2t^2$. The maximum occurs at $t=0.5$. Set $C=0.1$ and the largest step you can take is 0.1.

The playground picks a pair, finds the best step it can take and updates the scores. It stops when the remaining error is within tolerance. You’ll see a warning if it reaches the iteration limit first.

### Reading the KKT Conditions

You can check a fitted model one point at a time. The **complementary slackness** conditions link the signed score $m_i=y_i f(x_i)$ to the multiplier.

$$\\alpha_i(m_i-1+\\xi_i)=0,\\qquad(C-\\alpha_i)\\xi_i=0$$

- If $m_i>1$, the example is outside the margin and its multiplier is zero.
- If $0<\\alpha_i<C$, the example sits on the margin. Use it to recover the bias.
- If $m_i<1$, the example uses slack and its multiplier reaches $C$. A score between zero and one still gives the right class.

At the exact margin the multiplier can also be at a bound. Check the multiplier before using a point to solve for the bias.

### Kernels as Inner Products

The dual gave us a way to change the shape of the boundary. Map each input to features $\\phi(x)$ and take the dot product there. A **kernel** computes this similarity directly.

$$K(x_i,x_j)=\\phi(x_i)^T\\phi(x_j)$$

Replace the dot product in both training and prediction with $K$. A straight boundary in the new features can look curved in the original coordinates.

### Calculate a Kernel by Hand

Take $u=(1,2)$ and $v=(2,1)$. Their dot product is 4. The homogeneous quadratic kernel gives $K(u,v)=4^2=16$.

Try the same calculation with three features.

$$\\phi(x)=(x_1^2,\\sqrt{2}x_1x_2,x_2^2)$$

The dot product is $1\\cdot4+(2\\sqrt{2})^2+4\\cdot1=16$. We got the same answer by squaring 4.

The playground uses a slightly different quadratic kernel. It adds one before squaring. For this pair you’ll see $(4+1)^2=25$.

### Can Any Similarity Be a Kernel?

A real inner-product kernel must be symmetric. For any set of points, form the matrix $G_{ij}=K(x_i,x_j)$. It must be positive semidefinite.

That means $a^TGa\\ge0$ for every vector $a$. In feature space this quantity is a squared length.

For a counterexample, try a two-point matrix with ones on its diagonal and twos elsewhere. With $a=(1,-1)$ the result is −2. That similarity cannot represent ordinary inner products.

### Three common kernels

**Linear Kernel**: $K(x_i, x_j) = x_i^T x_j$

The linear kernel takes the dot product of the original features. It’s a good place to start.

**Polynomial Kernel**: $K(x_i, x_j) = (x_i^T x_j + c)^d$

Creates polynomial decision boundaries. The degree $d$ controls complexity.

[sidenote: A degree-2 kernel can learn a circle or an ellipse. If you try a higher degree, check for overfitting on the validation set.]

**RBF (Gaussian) Kernel**: $K(x_i, x_j) = \\exp(-\\gamma \\|x_i - x_j\\|^2)$

Gamma controls how far each point’s influence reaches. A large $\\gamma$ keeps that influence close to the point.

The model below trains on 60 points from two half-moons. We set aside another 400 for testing. Raise γ and watch the line curl around individual points. The lower chart shows how the scores change across the range of γ.

\`\`\`d3
{
  "width": 720,
  "height": 720,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst SWEEP='g';\\nfunction smo(X,y,C,kern){const n=X.length,K=X.map(p=>X.map(q=>kern(p,q))),a=new Float64Array(n);let b=0;\\n  const g=new Float64Array(n);const E=i=>g[i]+b-y[i];\\n  const upd=(i,d)=>{for(let k=0;k<n;k++)g[k]+=d*y[i]*K[i][k];};\\n  let passes=0,it=0;while(passes<3&&it<300){it++;let ch=0;\\n    for(let i=0;i<n;i++){const Ei=E(i);if(!((y[i]*Ei<-1e-3&&a[i]<C)||(y[i]*Ei>1e-3&&a[i]>0)))continue;\\n      let order=[];for(let k=0;k<n;k++)if(k!==i)order.push(k);order.sort((p,q)=>Math.abs(Ei-E(q))-Math.abs(Ei-E(p)));\\n      for(const j of order){const Ej=E(j),ai=a[i],aj=a[j];let L,H;if(y[i]!==y[j]){L=Math.max(0,aj-ai);H=Math.min(C,C+aj-ai);}else{L=Math.max(0,ai+aj-C);H=Math.min(C,ai+aj);}\\n        if(H-L<1e-12)continue;const eta=2*K[i][j]-K[i][i]-K[j][j];if(eta>=0)continue;const nj=Math.min(H,Math.max(L,aj-y[j]*(Ei-Ej)/eta));if(Math.abs(nj-aj)<1e-9)continue;\\n        const ni=ai+y[i]*y[j]*(aj-nj);upd(i,ni-ai);upd(j,nj-aj);a[i]=ni;a[j]=nj;\\n        const b1=b-Ei-y[i]*(ni-ai)*K[i][i]-y[j]*(nj-aj)*K[i][j],b2=b-Ej-y[i]*(ni-ai)*K[i][j]-y[j]*(nj-aj)*K[j][j];\\n        b=(ni>0&&ni<C)?b1:(nj>0&&nj<C)?b2:(b1+b2)/2;ch++;break;}}\\n    passes=ch?0:passes+1;}\\n  const hinge=bb=>{let s=0;for(let k=0;k<n;k++)s+=Math.max(0,1-y[k]*(g[k]+bb));return s;};\\n  const cand=[...g].map((v,k)=>y[k]-v),hv=cand.map(hinge),hm=Math.min(...hv),best=cand.filter((v,k)=>hv[k]<hm+1e-9);b=(Math.min(...best)+Math.max(...best))/2;\\n  const sv=[];for(let k=0;k<n;k++)if(a[k]>1e-7)sv.push(k);\\n  return {a,b,sv,dec:x=>{let s=b;for(const k of sv)s+=a[k]*y[k]*kern(X[k],x);return s;}};}\\nconst rbf=gm=>(p,q)=>Math.exp(-gm*((p[0]-q[0])**2+(p[1]-q[1])**2));\\nconst acc=(m,X,y)=>X.filter((p,i)=>(m.dec(p)>=0?1:-1)===y[i]).length/X.length;\\nlet seed=21;const rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;},gs=()=>Math.sqrt(-2*Math.log(rnd()+1e-12))*Math.cos(2*Math.PI*rnd());\\nconst moons=(n,nz)=>{const X=[],y=[];for(let i=0;i<n;i++){const c=i%2?1:-1,t=rnd()*Math.PI;X.push(c>0?[Math.cos(t)+gs()*nz,Math.sin(t)+gs()*nz]:[1-Math.cos(t)+gs()*nz,0.5-Math.sin(t)+gs()*nz]);y.push(c);}return {X,y};};\\nconst tr=moons(60,.25),te=moons(400,.25);\\nconst s=svg(box,720,390),x=d3.scaleLinear([-1.6,2.6],[40,700]),yS=d3.scaleLinear([-1.1,1.6],[370,10]);\\nconst c=row(),gS=slider(c,'γ (gamma)',-1,2,0.05,0),cS=slider(c,'C',-1,3,0.05,0),tg=button(c,'Show test points',0),say=status();\\nconst cv=svg(box,720,200);let showTest=false,curve=null,curveKey='';\\nconst GX=70,GY=45,grid=[];for(let j=0;j<GY;j++)for(let i=0;i<GX;i++)grid.push([-1.6+4.2*(i+.5)/GX,1.6-2.7*(j+.5)/GY]);\\nconst fmtv=v=>v<1?v.toFixed(2):v<10?v.toFixed(1):v.toFixed(0);\\nfunction sweep(){const key=SWEEP==='g'?'C'+cS.v:'g'+gS.v;if(key===curveKey)return;curveKey=key;\\n  const vals=d3.range(SWEEP==='g'?-1:-1,(SWEEP==='g'?2:3)+1e-9,.25);curve=vals.map(v=>{const g=SWEEP==='g'?10**v:10**gS.v,C=SWEEP==='g'?10**cS.v:10**v,m=smo(tr.X,tr.y,C,rbf(g));return {v,tr:acc(m,tr.X,tr.y),te:acc(m,te.X,te.y)};});}\\nfunction drawCurve(){sweep();cv.selectAll('*').remove();const cx=d3.scaleLinear(SWEEP==='g'?[-1,2]:[-1,3],[60,690]),cy=d3.scaleLinear([.5,1],[170,20]);\\n  cv.append('g').attr('transform','translate(0,170)').call(d3.axisBottom(cx).ticks(SWEEP==='g'?4:5).tickFormat(v=>fmtv(10**v))).style('color',soft);\\n  cv.append('g').attr('transform','translate(60,0)').call(d3.axisLeft(cy).ticks(5).tickFormat(d3.format('.0%'))).style('color',soft);\\n  [['tr',teal,'training'],['te',warm,'test']].forEach(([k,col,l],i)=>{cv.append('path').attr('d',d3.line().x(d=>cx(d.v)).y(d=>cy(d[k]))(curve)).attr('fill','none').attr('stroke',col).attr('stroke-width',2.5);cv.append('text').attr('x',600).attr('y',150-i*16).attr('fill',col).attr('font-size','12px').attr('font-weight',700).text(l+' accuracy');});\\n  const cur=SWEEP==='g'?gS.v:cS.v;cv.append('line').attr('x1',cx(cur)).attr('x2',cx(cur)).attr('y1',20).attr('y2',170).attr('stroke',ink).attr('stroke-dasharray','4 3');\\n  cv.append('text').attr('x',66).attr('y',14).attr('font-size','12px').attr('fill',soft).text('Accuracy as '+(SWEEP==='g'?'γ':'C')+' changes, with '+(SWEEP==='g'?'C = '+fmtv(10**cS.v):'γ = '+fmtv(10**gS.v))+' held fixed (each point is a real retrain)');}\\nfunction draw(){const g=10**gS.v,C=10**cS.v;gS.o.text(fmtv(g));cS.o.text(fmtv(C));const m=smo(tr.X,tr.y,C,rbf(g));s.selectAll('*').remove();\\n  const F=grid.map(p=>m.dec(p)),cw=(x(2.6)-x(-1.6))/GX,ch=(yS(-1.1)-yS(1.6))/GY;\\n  grid.forEach((p,k)=>s.append('rect').attr('x',x(p[0])-cw/2).attr('y',yS(p[1])-ch/2).attr('width',cw+.5).attr('height',ch+.5).attr('fill',F[k]>=0?red:blue).attr('fill-opacity',.1));\\n  const x0=x(-1.6),y0=yS(1.6),path=d3.geoPath(d3.geoTransform({point(px,py){this.stream.point(x0+px*cw,y0+py*ch);}}));\\n  [[0,ink,null,2.5],[1,red,'5 4',1.2],[-1,blue,'5 4',1.2]].forEach(([t,col,da,wd])=>{const cs=d3.contours().size([GX,GY]).thresholds([t])(F);s.append('path').attr('d',path(cs[0])).attr('fill','none').attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',da);});\\n  if(showTest)te.X.forEach((p,i)=>s.append('circle').attr('cx',x(p[0])).attr('cy',yS(p[1])).attr('r',2.5).attr('fill','none').attr('stroke',te.y[i]>0?red:blue).attr('stroke-opacity',.6));\\n  m.sv.forEach(k=>s.append('circle').attr('cx',x(tr.X[k][0])).attr('cy',yS(tr.X[k][1])).attr('r',9).attr('fill','none').attr('stroke',ink).attr('stroke-width',1.2));\\n  tr.X.forEach((p,i)=>s.append('circle').attr('cx',x(p[0])).attr('cy',yS(p[1])).attr('r',5).attr('fill',tr.y[i]>0?red:blue).attr('stroke','#fff'));\\n  const a1=acc(m,tr.X,tr.y),a2=acc(m,te.X,te.y);\\n  say.html('γ = <b>'+fmtv(g)+'</b>, C = <b>'+fmtv(C)+'</b>: training accuracy <b>'+(a1*100).toFixed(0)+'%</b> on 60 points, test accuracy <b>'+(a2*100).toFixed(1)+'%</b> on 400 unseen points, <b>'+m.sv.length+'</b> support vectors (ringed). '+(a1-a2>.12?'<b style=\\"color:'+warm+'\\">Overfitting:</b> the boundary wraps individual training points.':a1<.85?'<b style=\\"color:'+warm+'\\">Underfitting:</b> the boundary is too stiff to follow the moons.':''));\\n  drawCurve();}\\ngS.i.on('input',draw);cS.i.on('input',draw);tg.on('click',()=>{showTest=!showTest;tg.text(showTest?'Hide test points':'Show test points');draw();});draw();\\n"
}
\`\`\`

### Read the score in units of distance

Take the separating line 3x + 4y − 10 = 0. At (2,2) the score is 4. The normal vector has length 5, so the perpendicular distance is 4/5 of one coordinate unit.

Double every coefficient, including the intercept. The score doubles to 8 and the normal length doubles to 10. The line and the physical distance stay the same.

The usual support-vector convention fixes the scale by placing the two reference planes at scores −1 and +1. Only after fixing that scale can we read the distance between them as twice the reciprocal normal length.

## In Practice

### Which model should I try first?

For text classification, start with a linear model on word counts. For sensor readings, compare it with an RBF model on scaled features. If you’ll use the model on new devices, keep whole devices aside for testing.

### Compare Kernels on the Same Data

Each model sees the same training points and the same validation set. The quadratic kernel can use squared coordinates to separate the rings. How close does it get?

\`\`\`svmplayground
{"experiment":"kernels"}
\`\`\`

Change the training size from 20 to 80. How many support vectors does each model use? Class overlap can increase that count even when the model predicts well on new data.

### Tune C and Gamma Together

Follow a row to see what gamma does. Follow a column to see what C does. Which boundary would you pick from the shape alone? Check its validation score.

\`\`\`svmplayground
{"experiment":"grid"}
\`\`\`

Select a plot to edit the model. The grid keeps the original scores so you can compare your changes with the starting point. These scores come from one synthetic dataset. Save a separate [test set](/topic/training-test-data-article) for your final evaluation.

### What happens when C gets large?

Increase **C** on the moons below. Watch the boundary near isolated points. How much does the test score change?

Here we use the test scores to illustrate the effect. When you tune your own model, use a validation set for these comparisons.

### The Bias-Variance Trade-off in SVMs

The table shows common patterns. Feature scale and the other settings can change what you see.

| Parameter | Low Value | High Value |
|-----------|-----------|------------|
| C | High bias (underfitting) | High variance (overfitting) |
| γ (RBF) | High bias | High variance |
| d (Polynomial) | Simple boundaries | Complex boundaries |

The chart holds γ fixed and retrains the model at each value of C. Look for a range where training accuracy improves while held-out accuracy levels off or falls.

\`\`\`d3
{
  "width": 720,
  "height": 720,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst SWEEP='c';\\nfunction smo(X,y,C,kern){const n=X.length,K=X.map(p=>X.map(q=>kern(p,q))),a=new Float64Array(n);let b=0;\\n  const g=new Float64Array(n);const E=i=>g[i]+b-y[i];\\n  const upd=(i,d)=>{for(let k=0;k<n;k++)g[k]+=d*y[i]*K[i][k];};\\n  let passes=0,it=0;while(passes<3&&it<300){it++;let ch=0;\\n    for(let i=0;i<n;i++){const Ei=E(i);if(!((y[i]*Ei<-1e-3&&a[i]<C)||(y[i]*Ei>1e-3&&a[i]>0)))continue;\\n      let order=[];for(let k=0;k<n;k++)if(k!==i)order.push(k);order.sort((p,q)=>Math.abs(Ei-E(q))-Math.abs(Ei-E(p)));\\n      for(const j of order){const Ej=E(j),ai=a[i],aj=a[j];let L,H;if(y[i]!==y[j]){L=Math.max(0,aj-ai);H=Math.min(C,C+aj-ai);}else{L=Math.max(0,ai+aj-C);H=Math.min(C,ai+aj);}\\n        if(H-L<1e-12)continue;const eta=2*K[i][j]-K[i][i]-K[j][j];if(eta>=0)continue;const nj=Math.min(H,Math.max(L,aj-y[j]*(Ei-Ej)/eta));if(Math.abs(nj-aj)<1e-9)continue;\\n        const ni=ai+y[i]*y[j]*(aj-nj);upd(i,ni-ai);upd(j,nj-aj);a[i]=ni;a[j]=nj;\\n        const b1=b-Ei-y[i]*(ni-ai)*K[i][i]-y[j]*(nj-aj)*K[i][j],b2=b-Ej-y[i]*(ni-ai)*K[i][j]-y[j]*(nj-aj)*K[j][j];\\n        b=(ni>0&&ni<C)?b1:(nj>0&&nj<C)?b2:(b1+b2)/2;ch++;break;}}\\n    passes=ch?0:passes+1;}\\n  const hinge=bb=>{let s=0;for(let k=0;k<n;k++)s+=Math.max(0,1-y[k]*(g[k]+bb));return s;};\\n  const cand=[...g].map((v,k)=>y[k]-v),hv=cand.map(hinge),hm=Math.min(...hv),best=cand.filter((v,k)=>hv[k]<hm+1e-9);b=(Math.min(...best)+Math.max(...best))/2;\\n  const sv=[];for(let k=0;k<n;k++)if(a[k]>1e-7)sv.push(k);\\n  return {a,b,sv,dec:x=>{let s=b;for(const k of sv)s+=a[k]*y[k]*kern(X[k],x);return s;}};}\\nconst rbf=gm=>(p,q)=>Math.exp(-gm*((p[0]-q[0])**2+(p[1]-q[1])**2));\\nconst acc=(m,X,y)=>X.filter((p,i)=>(m.dec(p)>=0?1:-1)===y[i]).length/X.length;\\nlet seed=21;const rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;},gs=()=>Math.sqrt(-2*Math.log(rnd()+1e-12))*Math.cos(2*Math.PI*rnd());\\nconst moons=(n,nz)=>{const X=[],y=[];for(let i=0;i<n;i++){const c=i%2?1:-1,t=rnd()*Math.PI;X.push(c>0?[Math.cos(t)+gs()*nz,Math.sin(t)+gs()*nz]:[1-Math.cos(t)+gs()*nz,0.5-Math.sin(t)+gs()*nz]);y.push(c);}return {X,y};};\\nconst tr=moons(60,.25),te=moons(400,.25);\\nconst s=svg(box,720,390),x=d3.scaleLinear([-1.6,2.6],[40,700]),yS=d3.scaleLinear([-1.1,1.6],[370,10]);\\nconst c=row(),gS=slider(c,'γ (gamma)',-1,2,0.05,0),cS=slider(c,'C',-1,3,0.05,0),tg=button(c,'Show test points',0),say=status();\\nconst cv=svg(box,720,200);let showTest=false,curve=null,curveKey='';\\nconst GX=70,GY=45,grid=[];for(let j=0;j<GY;j++)for(let i=0;i<GX;i++)grid.push([-1.6+4.2*(i+.5)/GX,1.6-2.7*(j+.5)/GY]);\\nconst fmtv=v=>v<1?v.toFixed(2):v<10?v.toFixed(1):v.toFixed(0);\\nfunction sweep(){const key=SWEEP==='g'?'C'+cS.v:'g'+gS.v;if(key===curveKey)return;curveKey=key;\\n  const vals=d3.range(SWEEP==='g'?-1:-1,(SWEEP==='g'?2:3)+1e-9,.25);curve=vals.map(v=>{const g=SWEEP==='g'?10**v:10**gS.v,C=SWEEP==='g'?10**cS.v:10**v,m=smo(tr.X,tr.y,C,rbf(g));return {v,tr:acc(m,tr.X,tr.y),te:acc(m,te.X,te.y)};});}\\nfunction drawCurve(){sweep();cv.selectAll('*').remove();const cx=d3.scaleLinear(SWEEP==='g'?[-1,2]:[-1,3],[60,690]),cy=d3.scaleLinear([.5,1],[170,20]);\\n  cv.append('g').attr('transform','translate(0,170)').call(d3.axisBottom(cx).ticks(SWEEP==='g'?4:5).tickFormat(v=>fmtv(10**v))).style('color',soft);\\n  cv.append('g').attr('transform','translate(60,0)').call(d3.axisLeft(cy).ticks(5).tickFormat(d3.format('.0%'))).style('color',soft);\\n  [['tr',teal,'training'],['te',warm,'test']].forEach(([k,col,l],i)=>{cv.append('path').attr('d',d3.line().x(d=>cx(d.v)).y(d=>cy(d[k]))(curve)).attr('fill','none').attr('stroke',col).attr('stroke-width',2.5);cv.append('text').attr('x',600).attr('y',150-i*16).attr('fill',col).attr('font-size','12px').attr('font-weight',700).text(l+' accuracy');});\\n  const cur=SWEEP==='g'?gS.v:cS.v;cv.append('line').attr('x1',cx(cur)).attr('x2',cx(cur)).attr('y1',20).attr('y2',170).attr('stroke',ink).attr('stroke-dasharray','4 3');\\n  cv.append('text').attr('x',66).attr('y',14).attr('font-size','12px').attr('fill',soft).text('Accuracy as '+(SWEEP==='g'?'γ':'C')+' changes, with '+(SWEEP==='g'?'C = '+fmtv(10**cS.v):'γ = '+fmtv(10**gS.v))+' held fixed (each point is a real retrain)');}\\nfunction draw(){const g=10**gS.v,C=10**cS.v;gS.o.text(fmtv(g));cS.o.text(fmtv(C));const m=smo(tr.X,tr.y,C,rbf(g));s.selectAll('*').remove();\\n  const F=grid.map(p=>m.dec(p)),cw=(x(2.6)-x(-1.6))/GX,ch=(yS(-1.1)-yS(1.6))/GY;\\n  grid.forEach((p,k)=>s.append('rect').attr('x',x(p[0])-cw/2).attr('y',yS(p[1])-ch/2).attr('width',cw+.5).attr('height',ch+.5).attr('fill',F[k]>=0?red:blue).attr('fill-opacity',.1));\\n  const x0=x(-1.6),y0=yS(1.6),path=d3.geoPath(d3.geoTransform({point(px,py){this.stream.point(x0+px*cw,y0+py*ch);}}));\\n  [[0,ink,null,2.5],[1,red,'5 4',1.2],[-1,blue,'5 4',1.2]].forEach(([t,col,da,wd])=>{const cs=d3.contours().size([GX,GY]).thresholds([t])(F);s.append('path').attr('d',path(cs[0])).attr('fill','none').attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',da);});\\n  if(showTest)te.X.forEach((p,i)=>s.append('circle').attr('cx',x(p[0])).attr('cy',yS(p[1])).attr('r',2.5).attr('fill','none').attr('stroke',te.y[i]>0?red:blue).attr('stroke-opacity',.6));\\n  m.sv.forEach(k=>s.append('circle').attr('cx',x(tr.X[k][0])).attr('cy',yS(tr.X[k][1])).attr('r',9).attr('fill','none').attr('stroke',ink).attr('stroke-width',1.2));\\n  tr.X.forEach((p,i)=>s.append('circle').attr('cx',x(p[0])).attr('cy',yS(p[1])).attr('r',5).attr('fill',tr.y[i]>0?red:blue).attr('stroke','#fff'));\\n  const a1=acc(m,tr.X,tr.y),a2=acc(m,te.X,te.y);\\n  say.html('γ = <b>'+fmtv(g)+'</b>, C = <b>'+fmtv(C)+'</b>: training accuracy <b>'+(a1*100).toFixed(0)+'%</b> on 60 points, test accuracy <b>'+(a2*100).toFixed(1)+'%</b> on 400 unseen points, <b>'+m.sv.length+'</b> support vectors (ringed). '+(a1-a2>.12?'<b style=\\"color:'+warm+'\\">Overfitting:</b> the boundary wraps individual training points.':a1<.85?'<b style=\\"color:'+warm+'\\">Underfitting:</b> the boundary is too stiff to follow the moons.':''));\\n  drawCurve();}\\ngS.i.on('input',draw);cS.i.on('input',draw);tg.on('click',()=>{showTest=!showTest;tg.text(showTest?'Hide test points':'Show test points');draw();});draw();\\n"
}
\`\`\`

### Why feature scale matters

Suppose two readings differ by 100 on one feature and by 1 on another. The RBF kernel squares each difference. The first feature contributes 10,000 to the squared distance. The second contributes 1.

[sidenote: Fit the scaler on the training fold. Use those same settings on the validation fold. A \`Pipeline\` takes care of this during cross-validation.]

In the plot, feature 1 carries the signal. Feature 2 is random noise. Change the units of feature 2 from meters to millimeters. Watch how much that noise now affects the boundary. Then turn on standardization.

\`\`\`d3
{
  "width": 720,
  "height": 480,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nfunction smo(X,y,C,kern){const n=X.length,K=X.map(p=>X.map(q=>kern(p,q))),a=new Float64Array(n);let b=0;\\n  const g=new Float64Array(n);const E=i=>g[i]+b-y[i];\\n  const upd=(i,d)=>{for(let k=0;k<n;k++)g[k]+=d*y[i]*K[i][k];};\\n  let passes=0,it=0;while(passes<3&&it<300){it++;let ch=0;\\n    for(let i=0;i<n;i++){const Ei=E(i);if(!((y[i]*Ei<-1e-3&&a[i]<C)||(y[i]*Ei>1e-3&&a[i]>0)))continue;\\n      let order=[];for(let k=0;k<n;k++)if(k!==i)order.push(k);order.sort((p,q)=>Math.abs(Ei-E(q))-Math.abs(Ei-E(p)));\\n      for(const j of order){const Ej=E(j),ai=a[i],aj=a[j];let L,H;if(y[i]!==y[j]){L=Math.max(0,aj-ai);H=Math.min(C,C+aj-ai);}else{L=Math.max(0,ai+aj-C);H=Math.min(C,ai+aj);}\\n        if(H-L<1e-12)continue;const eta=2*K[i][j]-K[i][i]-K[j][j];if(eta>=0)continue;const nj=Math.min(H,Math.max(L,aj-y[j]*(Ei-Ej)/eta));if(Math.abs(nj-aj)<1e-9)continue;\\n        const ni=ai+y[i]*y[j]*(aj-nj);upd(i,ni-ai);upd(j,nj-aj);a[i]=ni;a[j]=nj;\\n        const b1=b-Ei-y[i]*(ni-ai)*K[i][i]-y[j]*(nj-aj)*K[i][j],b2=b-Ej-y[i]*(ni-ai)*K[i][j]-y[j]*(nj-aj)*K[j][j];\\n        b=(ni>0&&ni<C)?b1:(nj>0&&nj<C)?b2:(b1+b2)/2;ch++;break;}}\\n    passes=ch?0:passes+1;}\\n  const hinge=bb=>{let s=0;for(let k=0;k<n;k++)s+=Math.max(0,1-y[k]*(g[k]+bb));return s;};\\n  const cand=[...g].map((v,k)=>y[k]-v),hv=cand.map(hinge),hm=Math.min(...hv),best=cand.filter((v,k)=>hv[k]<hm+1e-9);b=(Math.min(...best)+Math.max(...best))/2;\\n  const sv=[];for(let k=0;k<n;k++)if(a[k]>1e-7)sv.push(k);\\n  return {a,b,sv,dec:x=>{let s=b;for(const k of sv)s+=a[k]*y[k]*kern(X[k],x);return s;}};}\\nconst rbf=gm=>(p,q)=>Math.exp(-gm*((p[0]-q[0])**2+(p[1]-q[1])**2));\\nconst acc=(m,X,y)=>X.filter((p,i)=>(m.dec(p)>=0?1:-1)===y[i]).length/X.length;\\nlet seed=21;const rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;},gs=()=>Math.sqrt(-2*Math.log(rnd()+1e-12))*Math.cos(2*Math.PI*rnd());\\nconst mk=n=>{const X=[],y=[];for(let i=0;i<n;i++){const c=i%2?1:-1;X.push([c*0.8+gs()*0.6,rnd()]);y.push(c);}return {X,y};};\\nconst tr=mk(80),te=mk(400);\\nconst s=svg(box,720,330),x=d3.scaleLinear([-3,3],[50,700]),yS=d3.scaleLinear([0,1],[290,20]);\\nconst c=row(),sc=slider(c,'Feature 2 measured ×',0,2,0.05,0),st=button(c,'Standardize: off',0),say=status();let std=false;\\nfunction transform(k){const Xs=tr.X.map(p=>[p[0],p[1]*k]);if(!std)return {T:p=>[p[0],p[1]*k]};const mu=[0,1].map(j=>d3.mean(Xs,p=>p[j])),sd=[0,1].map(j=>d3.deviation(Xs,p=>p[j])||1);return {T:p=>[(p[0]-mu[0])/sd[0],(p[1]*k-mu[1])/sd[1]]};}\\nfunction draw(){const k=10**sc.v;sc.o.text((k<10?k.toFixed(1):k.toFixed(0))+'×');const {T}=transform(k);const m=smo(tr.X.map(T),tr.y,1,rbf(1));s.selectAll('*').remove();\\n  const GX=65,GY=26,cw=(x(3)-x(-3))/GX,ch=(yS(0)-yS(1))/GY;for(let j=0;j<GY;j++)for(let i=0;i<GX;i++){const p=[-3+6*(i+.5)/GX,1-(j+.5)/GY];s.append('rect').attr('x',x(-3)+i*cw).attr('y',yS(1)+j*ch).attr('width',cw+.5).attr('height',ch+.5).attr('fill',m.dec(T(p))>=0?red:blue).attr('fill-opacity',.13);}\\n  s.append('g').attr('transform','translate(0,290)').call(d3.axisBottom(x).ticks(6)).style('color',soft);s.append('g').attr('transform','translate(50,0)').call(d3.axisLeft(yS).ticks(4).tickFormat(v=>(v*k).toFixed(k<10?1:0))).style('color',soft);\\n  s.append('text').attr('x',700).attr('y',322).attr('text-anchor','end').attr('font-size','12px').attr('fill',soft).text('feature 1 (carries the signal)');s.append('text').attr('x',56).attr('y',14).attr('font-size','12px').attr('fill',soft).text('feature 2 (noise), in its measured units');\\n  tr.X.forEach((p,i)=>s.append('circle').attr('cx',x(p[0])).attr('cy',yS(p[1])).attr('r',5).attr('fill',tr.y[i]>0?red:blue).attr('stroke','#fff'));\\n  const a1=acc({dec:p=>m.dec(T(p))},tr.X,tr.y),a2=acc({dec:p=>m.dec(T(p))},te.X,te.y);\\n  say.html('RBF SVM, γ = 1, C = 1, trained on the units shown. Training accuracy <b>'+(a1*100).toFixed(0)+'%</b>, test accuracy <b>'+(a2*100).toFixed(1)+'%</b> on 400 unseen points. '+(std?'Standardized: both features have mean 0 and spread 1 again, so the stretch no longer matters.':k>5?'<b style=\\"color:'+warm+'\\">Feature 2 now dominates every distance.</b> Points are \\"near\\" only if their noise values match, so the model memorises noise.':'Both features are on similar scales, so feature 1 decides the boundary.'));}\\nsc.i.on('input',draw);st.on('click',()=>{std=!std;st.text('Standardize: '+(std?'on':'off'));draw();});draw();\\n"
}
\`\`\`

### Getting Probabilities: Platt Scaling

A binary SVM gives you a score $f(x)$. For a linear model, divide by $\\|w\\|$ to get the signed distance. A score of 3 with $\\|w\\|=2$ puts the point 1.5 units from the boundary. How likely is it to belong to class B?

**Platt scaling** estimates that probability by fitting a sigmoid to scores from held-out examples.

$$P(y=1 \\mid x) = \\frac{1}{1 + \\exp(-(A\\,f(x) + B))}$$

We trained the linear SVM below on 120 points. The plot shows its scores on 400 other points. Adjust $A$ and $B$ by hand. Then compare your curve with the maximum likelihood fit.

\`\`\`d3
{
  "width": 720,
  "height": 480,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nfunction smo(X,y,C,kern){const n=X.length,K=X.map(p=>X.map(q=>kern(p,q))),a=new Float64Array(n);let b=0;\\n  const g=new Float64Array(n);const E=i=>g[i]+b-y[i];\\n  const upd=(i,d)=>{for(let k=0;k<n;k++)g[k]+=d*y[i]*K[i][k];};\\n  let passes=0,it=0;while(passes<3&&it<300){it++;let ch=0;\\n    for(let i=0;i<n;i++){const Ei=E(i);if(!((y[i]*Ei<-1e-3&&a[i]<C)||(y[i]*Ei>1e-3&&a[i]>0)))continue;\\n      let order=[];for(let k=0;k<n;k++)if(k!==i)order.push(k);order.sort((p,q)=>Math.abs(Ei-E(q))-Math.abs(Ei-E(p)));\\n      for(const j of order){const Ej=E(j),ai=a[i],aj=a[j];let L,H;if(y[i]!==y[j]){L=Math.max(0,aj-ai);H=Math.min(C,C+aj-ai);}else{L=Math.max(0,ai+aj-C);H=Math.min(C,ai+aj);}\\n        if(H-L<1e-12)continue;const eta=2*K[i][j]-K[i][i]-K[j][j];if(eta>=0)continue;const nj=Math.min(H,Math.max(L,aj-y[j]*(Ei-Ej)/eta));if(Math.abs(nj-aj)<1e-9)continue;\\n        const ni=ai+y[i]*y[j]*(aj-nj);upd(i,ni-ai);upd(j,nj-aj);a[i]=ni;a[j]=nj;\\n        const b1=b-Ei-y[i]*(ni-ai)*K[i][i]-y[j]*(nj-aj)*K[i][j],b2=b-Ej-y[i]*(ni-ai)*K[i][j]-y[j]*(nj-aj)*K[j][j];\\n        b=(ni>0&&ni<C)?b1:(nj>0&&nj<C)?b2:(b1+b2)/2;ch++;break;}}\\n    passes=ch?0:passes+1;}\\n  const hinge=bb=>{let s=0;for(let k=0;k<n;k++)s+=Math.max(0,1-y[k]*(g[k]+bb));return s;};\\n  const cand=[...g].map((v,k)=>y[k]-v),hv=cand.map(hinge),hm=Math.min(...hv),best=cand.filter((v,k)=>hv[k]<hm+1e-9);b=(Math.min(...best)+Math.max(...best))/2;\\n  const sv=[];for(let k=0;k<n;k++)if(a[k]>1e-7)sv.push(k);\\n  return {a,b,sv,dec:x=>{let s=b;for(const k of sv)s+=a[k]*y[k]*kern(X[k],x);return s;}};}\\nconst rbf=gm=>(p,q)=>Math.exp(-gm*((p[0]-q[0])**2+(p[1]-q[1])**2));\\nconst acc=(m,X,y)=>X.filter((p,i)=>(m.dec(p)>=0?1:-1)===y[i]).length/X.length;\\nlet seed=21;const rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;},gs=()=>Math.sqrt(-2*Math.log(rnd()+1e-12))*Math.cos(2*Math.PI*rnd());\\nconst mk=n=>{const X=[],y=[];for(let i=0;i<n;i++){const c=rnd()<.5?1:-1;X.push([c*0.9+gs(),c*0.6+gs()]);y.push(c);}return {X,y};};\\nconst tr=mk(120),cal=mk(400),m=smo(tr.X,tr.y,1,(p,q)=>p[0]*q[0]+p[1]*q[1]);\\nconst F=cal.X.map(p=>m.dec(p)),T=cal.y.map(v=>v>0?1:0);\\nconst sig=(A,B,f)=>1/(1+Math.exp(-(A*f+B)));\\nconst nll=(A,B)=>-d3.mean(F,(f,i)=>{const p=Math.min(1-1e-12,Math.max(1e-12,sig(A,B,f)));return T[i]?Math.log(p):Math.log(1-p);});\\nfunction fit(){let A=1,B=0;for(let k=0;k<50;k++){let gA=0,gB=0,hAA=0,hAB=0,hBB=0;F.forEach((f,i)=>{const p=sig(A,B,f),r=p-T[i],w=p*(1-p);gA+=r*f;gB+=r;hAA+=w*f*f;hAB+=w*f;hBB+=w;});const det=hAA*hBB-hAB*hAB+1e-12;A-=(hBB*gA-hAB*gB)/det;B-=(hAA*gB-hAB*gA)/det;}return [A,B];}\\nconst [Af,Bf]=fit();\\nconst s=svg(box,720,330),x=d3.scaleLinear([-4,4],[55,700]),yS=d3.scaleLinear([-.08,1.08],[300,15]);\\nconst c=row(),aS=slider(c,'A (slope)',0,4,0.05,1),bS=slider(c,'B (shift)',-2,2,0.05,0),go=button(c,'Fit A and B',1),say=status();\\nconst bins=d3.range(-4,4,.5).map(lo=>{const idx=F.map((f,i)=>i).filter(i=>F[i]>=lo&&F[i]<lo+.5);return {m:lo+.25,n:idx.length,p:idx.length?d3.mean(idx,i=>T[i]):0};}).filter(b=>b.n>=5);\\nfunction draw(){const A=aS.v,B=bS.v;aS.o.text(A.toFixed(2));bS.o.text(B.toFixed(2));s.selectAll('*').remove();\\n  s.append('g').attr('transform','translate(0,300)').call(d3.axisBottom(x).ticks(8)).style('color',soft);s.append('g').attr('transform','translate(55,0)').call(d3.axisLeft(yS).ticks(5)).style('color',soft);\\n  s.append('text').attr('x',700).attr('y',326).attr('text-anchor','end').attr('font-size','12px').attr('fill',soft).text('SVM decision value f(x) on 400 calibration points');\\n  F.forEach((f,i)=>{if(f<-4||f>4)return;s.append('circle').attr('cx',x(f)).attr('cy',yS(T[i])+(i%7-3)*1.6).attr('r',2.2).attr('fill',T[i]?red:blue).attr('fill-opacity',.45);});\\n  s.append('path').attr('d',d3.line()([[x(-4),yS(0)],[x(0),yS(0)],[x(0),yS(1)],[x(4),yS(1)]])).attr('fill','none').attr('stroke',soft).attr('stroke-dasharray','3 3');\\n  bins.forEach(b=>s.append('circle').attr('cx',x(b.m)).attr('cy',yS(b.p)).attr('r',3+Math.sqrt(b.n)).attr('fill','none').attr('stroke',ink).attr('stroke-width',1.5));\\n  s.append('path').attr('d',d3.line()(d3.range(-4,4.01,.05).map(f=>[x(f),yS(sig(A,B,f))]))).attr('fill','none').attr('stroke',teal).attr('stroke-width',3);\\n  s.append('text').attr('x',62).attr('y',30).attr('font-size','12px').attr('fill',soft).text('Rings: share of red (class +1) points in each slice of f. Teal: the sigmoid.');\\n  const L=nll(A,B),Lf=nll(Af,Bf);\\n  say.html('Log-loss on the calibration set: <b>'+L.toFixed(3)+'</b> (the best possible is '+Lf.toFixed(3)+', at A = '+Af.toFixed(2)+', B = '+Bf.toFixed(2)+'). '+(L-Lf<.002?'This sigmoid passes through the rings: a decision value of 1 now means a probability of <b>'+(sig(A,B,1)*100).toFixed(0)+'%</b>.':'Move the curve onto the rings, or press <b>Fit A and B</b>.'));}\\naS.i.on('input',draw);bS.i.on('input',draw);go.on('click',()=>{aS.v=Af;bS.v=Bf;draw();});draw();\\n"
}
\`\`\`

For ranking, use \`decision_function\`. For probabilities, use \`CalibratedClassifierCV(SVC(), ensemble=False)\`. It fits the calibration curve using cross-validation. Check the probabilities on a separate test set.

The [SVC API](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html) covers the deprecation of the older probability option.

### Scaling to Large Data

A full kernel matrix has $n^2$ entries. For 50,000 examples at eight bytes per entry, that’s about 20 GB. A solver can save memory by caching a few rows at a time. Training time can still grow quadratically or faster.

| Approach | What to measure | Good first use |
|---|---|---|
| Kernel SVC | Fit time and number of support vectors | Small nonlinear problems |
| LinearSVC | Fit time and validation score | Large sparse text matrices |
| RBFSampler or Nystroem with a linear model | Accuracy versus number of components | When exact kernel training is too slow |

A kernel prediction needs one similarity calculation per support vector. A linear model can collapse those contributions into one weight vector. Time both approaches on realistic batches before choosing.

### SVM vs Other Classifiers

| Property | SVM (RBF) | Logistic Regression | Random Forest | Small Neural Net |
|---|---|---|---|---|
| Decision boundary | smooth, non-linear | linear | axis-aligned, piecewise | flexible non-linear |
| Native probabilities | no (calibrate scores) | yes | yes | yes |
| Scales to large n | poorly | well | well | well |
| Interpretability | low | high | medium | low |
| Needs feature scaling | yes | yes (for regularization) | no | yes |
| Reach for it when | small/medium, high-dim, clear margin | want probabilities + a baseline | tabular, mixed features | lots of data |

A linear SVM often works well for text. Try [Logistic Regression](/topic/logistic-regression-article) if you need class probabilities. For mixed data types, compare [Tree-Based Methods](/topic/tree-based-methods-article).

### Limitations and Remedies

- **Conflicting labels.** A hard margin can become impossible. Inspect duplicates and use a soft margin.
- **Imbalanced classes.** High accuracy may hide missed positives. Compare recall and precision under several class weights.
- **Slow prediction.** A kernel model may need nearly all examples as support vectors. Benchmark a linear model on the same split.

### When Accuracy Hides the Failure

Suppose 20 of 1,000 support tickets are urgent. A model that marks every ticket as routine gets 98% accuracy. It misses all 20 urgent tickets.

Check precision and recall for urgent tickets. Try \`class_weight="balanced"\` to give the rarer class more weight. How many urgent cases do you catch? How many false alarms do you add?

To predict next month’s tickets, train on earlier months. To predict tickets from new customers, keep each customer in a single fold.

### Audit a case near the boundary

Take two held-out rows with small signed scores on opposite sides. Inspect their original features and labels. For a linear model, translate the score into distance using the fitted weight norm in the same feature space.

A raw score is not a probability.

## Implementation

### A Linear Classifier From Scratch

Start with zero weights. At each step, shrink the weights a little. Points that fall short of the margin also contribute a correction. This is a **subgradient method** for regularized hinge loss.

We leave the bias out of the penalty. With eight examples and $\\lambda=0.01$, the equivalent value of $C$ is $1/(8\\times0.01)=12.5$.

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

### Check the Hand Calculation

The loop puts the threshold near 2. Change the starting step size from 0.5 to 0.1 and run it again. After 2,000 steps the threshold is near 1.76.

All eight predictions are still correct. Which class has less room now?

Try a large \`C\` in scikit-learn. You should get the same line we found by hand, up to the solver’s tolerance.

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
\`\`\`

### Basic SVM Classification

\`\`\`python
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Generate sample data (two moons)
from sklearn.datasets import make_moons
X, y = make_moons(n_samples=200, noise=0.2, random_state=42)

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train SVM with RBF kernel
svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm.fit(X_train_scaled, y_train)

# Evaluate
y_pred = svm.predict(X_test_scaled)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"\\nNumber of support vectors: {sum(svm.n_support_)}")
print(f"Support vectors per class: {svm.n_support_}")
print(f"\\nClassification Report:")
print(classification_report(y_test, y_pred))
\`\`\`

### Hyperparameter Tuning

Fit the scaler inside each training fold. A scaler fitted on the entire dataset would use information from the validation rows. The grid below tries several gamma values for RBF. The linear kernel ignores gamma.

\`\`\`python
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

# Generate data
X, y = make_classification(n_samples=500, n_features=20,
                           n_informative=10, n_redundant=5,
                           random_state=42)


# Gamma only matters for the RBF candidates
param_grid = [
    {"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10, 100]},
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10, 100],
     "svc__gamma": ["scale", 0.01, 0.1, 1]}
]

# Grid search with 5-fold CV
svm = make_pipeline(StandardScaler(), SVC(random_state=42))
grid_search = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy',
                          return_train_score=True, n_jobs=1)
grid_search.fit(X, y)

# Results
print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV score: {grid_search.best_score_:.3f}")

# Show top 5 configurations
import pandas as pd
results = pd.DataFrame(grid_search.cv_results_)
top5 = results.nsmallest(5, 'rank_test_score')[['params', 'mean_test_score', 'std_test_score']]
print(f"\\nTop 5 configurations:")
print(top5.to_string())
\`\`\`

### Case Study · Recognizing Handwritten Digits

Can the classifier distinguish a 3 from an 8? Each input is an 8 by 8 grid of pixel intensities. Inspect the off-diagonal counts to see which direction of error is more frequent.

\`\`\`python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
keep = (y == 3) | (y == 8)
train, test, labels, truth = train_test_split(
    X[keep], y[keep], stratify=y[keep], random_state=42)
model = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
model.fit(train, labels)
print(confusion_matrix(truth, model.predict(test), labels=[3, 8]))
\`\`\`

### From Two Digits to Ten

Scikit-learn’s \`SVC\` trains one classifier for each pair of digits. By default it combines their results into one score per digit. Compare that with training ten separate one-vs-rest classifiers.

\`\`\`python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

X, y = load_digits(return_X_y=True)
train, test, labels, truth = train_test_split(X, y, stratify=y, random_state=42)
for name, classifier in [
    ("Pairwise", SVC(kernel="linear")),
    ("One vs rest", OneVsRestClassifier(SVC(kernel="linear")))
]:
    model = make_pipeline(StandardScaler(), classifier)
    model.fit(train, labels)
    pred = model.predict(test)
    print(name, "accuracy", round(accuracy_score(truth, pred), 3),
          "macro F1", round(f1_score(truth, pred, average="macro"), 3))
\`\`\`

Macro F1 gives each digit equal weight. Inspect a confusion matrix to find out which pairs account for most errors. See [scikit-learn’s multiclass SVM guide](https://scikit-learn.org/stable/modules/svm.html#multi-class-classification).

## Test Yourself

### Try Before You Run

- **Visual challenge.** In Mathematics, rotate the eight-point separator. Keep the offset at 2. Which positive example loses clearance first as you increase the angle? Verify with the three original support vectors.
- **Coding challenge.** Change the digits pipeline to a linear kernel. Keep the split fixed and compare the off-diagonal counts.
- **Interview question.** Why can a correct prediction still incur hinge loss? Give a signed score between zero and one and calculate the shortfall.

\`\`\`quiz
{
  "id": "margin-intuition",
  "title": "Check Your Understanding",
  "description": "Test your grasp of the margin concept",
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
    }
  ],
  "passingScore": 100,
  "feedbackOnPass": "Excellent! You understand the key benefit of margin maximization.",
  "feedbackOnFail": "Review the margin in Intuition."
}
\`\`\`

\`\`\`quiz
{
  "id": "kernel-quiz",
  "title": "Kernel Knowledge Check",
  "description": "Test your understanding of kernel functions",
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
  "feedbackOnPass": "Great job! You understand kernels well.",
  "feedbackOnFail": "Review the kernel functions in Mathematics."
}
\`\`\`

\`\`\`quiz
{
  "id": "svm-apply",
  "title": "Predict, calculate, debug",
  "description": "Choose an answer, then check the reasoning.",
  "passingScore": 66,
  "feedbackOnPass": "Try explaining each answer without looking at the choices.",
  "feedbackOnFail": "Use the explanations to identify which experiment to repeat.",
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
      "question": "Your code fits StandardScaler on the entire dataset before cross-validation. What should change?",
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
      "explanation": "Divide the score by the length of the weight vector. The sign tells you which side the point is on."
    }
  ]
}
\`\`\`

### Check Your Reasoning

- **Geometry.** At a small positive angle, the unit normal tilts upward. The score at (3, −1) falls faster than the score at (3, 1), so the lower square loses clearance first.
- **Digits.** Rows of the confusion matrix are true labels. The first off-diagonal cell counts threes predicted as eights. Compare that cell and its opposite after changing kernels.
- **Training.** At a signed score of 0.6 the model gets the class right. The point falls 0.4 short of the edge, so it still contributes to the update.

## Summary

**Formula sheet**

- Decision score $f(x)=\\sum_i\\alpha_i y_i K(x_i,x)+b$. Predict by its sign.
- Full margin width $2/\\|w\\|$ in feature space. For a linear boundary the signed distance is $f(x)/\\|w\\|$.
- Hinge loss $\\max(0,1-yf(x))$. The soft-margin objective adds C times total hinge loss to half the squared weight norm.

### Choosing a model

For sparse text data, try a linear SVM first. For a curved boundary on a small or medium dataset, compare polynomial and RBF kernels.

- **C** sets the penalty per unit of slack.
- **Gamma** controls how far each point influences an RBF prediction.
- **Kernel choice** determines which features the model can use to separate the classes.

Compare validation scores and prediction times. For a kernel model, check how many support vectors each prediction needs.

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

- Burges, C. J. C. (1998). [A Tutorial on Support Vector Machines for Pattern Recognition](https://doi.org/10.1023/A:1009715923555). *Data Mining and Knowledge Discovery*, 2, 121-167. **Start here:** it works through everything in the Theory tab, with proofs.

- Vapnik, V. N. (1995). *The Nature of Statistical Learning Theory*. Springer.

- Schölkopf, B., & Smola, A. J. (2002). *Learning with Kernels*. MIT Press.

## Related Concepts

[Compare the SVM boundary](/compare) with [logistic regression](/topic/logistic-regression-article) on the same points. To predict a number with a tolerance band, try [support vector regression](/topic/svr-article).
`;export{t as default};
