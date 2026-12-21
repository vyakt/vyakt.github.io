const t=`---
id: linear-regression-article
title: "Linear Regression: The Line That Started It All"
description: How much does one point change a fitted line? Move a point and inspect the errors.
searchDescription: "Move a student’s study hours or score and watch the least-squares line change. Inspect residuals, fit the line yourself and reproduce the calculation in Python."
heroImage: /images/regression.svg
duration: 45
difficulty: beginner
estimatedReadTime: 45
authors:
  - name: Arun Ayyar
    github: oldmonkABA
    affiliation: Pratyaksha
date: 2026-12-13
tags:
  - machine-learning
  - regression
  - least-squares
timeline:
  - year: 1757
    title: Least Absolute Errors
    description: Fits a line to measurements of the Earth's shape
    authors:
      - Roger Boscovich
  - year: 1805
    title: Least Squares
    description: First publication, in a book on comet orbits
    authors:
      - Adrien-Marie Legendre
    highlight: true
  - year: 1809
    title: The Link to Probability
    description: Connects squared errors to the bell curve
    authors:
      - Carl Friedrich Gauss
  - year: 1886
    title: Regression
    description: Family heights give the method its name
    authors:
      - Francis Galton
  - year: 1897
    title: Regression by Least Squares
    description: Joins Galton's idea to Legendre's method
    authors:
      - Udny Yule
  - year: 1958
    title: Logistic Regression
    description: The same linear core, predicting yes or no
    authors:
      - David Cox
    link: /topic/logistic-regression-article
  - year: 1970
    title: Ridge Regression
    description: Keeps weights small when features overlap
    authors:
      - Hoerl
      - Kennard
  - year: 1996
    title: Lasso
    description: Sets unhelpful weights to exactly zero
    authors:
      - Robert Tibshirani
---

# Linear Regression: The Line That Started It All

## Prerequisites

[Vectors and Matrices](/topic/vectors-matrices-article) · [Loss Functions](/topic/loss-functions-article)

## Evolution

### 1757: Least Absolute Errors

Astronomers and surveyors had a strange problem: **more data made things worse**. Two measurements fix a line exactly. Five measurements, each slightly off, contradict each other, and no line passes through them all.

Roger Boscovich met this while working out the shape of the Earth from five surveyed arcs. His answer was to choose the line whose misses add up to zero and whose **absolute** misses have the smallest total. It was a sensible rule, but awkward to calculate.

### 1805: Least Squares

Adrien-Marie Legendre was fitting orbits to comets. In an appendix to his book he proposed a different rule: make the sum of the *squares* of the errors as small as possible.

> "Of all the principles which can be proposed for that purpose, I think there is none more general, more exact, and more easy of application." (Legendre, 1805, translated by Ruger and Walker)

The word that matters is *easy*. Squares turn the problem into a small set of linear equations that can be solved by hand. He gave it the name we still use, the **method of least squares**.

The two rules behave very differently when a measurement goes wrong. Drag any point, or use the button:

\`\`\`d3
{
  "width": 760,
  "height": 440,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst X=[1,2,3,4,5,6,7],Y0=[1.2,1.9,3.2,3.8,5.1,5.9,7.2];let Y=Y0.slice();\\nconst lad=()=>{let m=[1e9];for(let i=0;i<7;i++)for(let j=i+1;j<7;j++){const w=(Y[j]-Y[i])/(X[j]-X[i]),b=Y[i]-w*X[i],t=d3.sum(X,(v,k)=>Math.abs(Y[k]-b-w*v));if(t<m[0]-1e-9)m=[t,b,w];}return [m[1],m[2]];};\\nconst key=box.append('div').style('font-weight','600');key.append('span').style('color',teal).text('━ Least squares    ');key.append('span').style('color',warm).text('┅ Least absolute errors');\\nconst s=svg(box,720,370),x=d3.scaleLinear([0,8],[45,700]),y=d3.scaleLinear([0,9],[320,15]);frame(s,x,y,'x','y');const g=clipTo(s,x,y),top=s.append('g');\\nconst say=status(),c=row(),bad=button(c,'Make the last point a mistake',1),re=button(c,'Start over');\\nfunction draw(){g.selectAll('*').remove();const [b,w]=fit(X,Y),[p,q]=lad();line(g,x,y,b,w,teal);line(g,x,y,p,q,warm,3,'8 5');\\n  top.selectAll('circle').data(X).join('circle').attr('class','pt').attr('r',8).attr('cx',d=>x(d)).attr('cy',(d,i)=>y(Y[i])).attr('fill',ink).style('cursor','ns-resize').style('touch-action','none');\\n  say.text('Slopes: least squares '+num(w)+', least absolute errors '+num(q)+'. '+(Math.abs(w-q)>.25?'One bad point has pulled the squares line away, because its miss counts squared.':'The two methods nearly agree.'));}\\ndraw();top.selectAll('circle').call(d3.drag().container(()=>s.node()).on('drag',(ev,d)=>{Y[d-1]=Math.max(0,Math.min(9,y.invert(ev.y)));draw();}));\\nbad.on('click',()=>{Y=Y0.slice();Y[6]=1;draw();});re.on('click',()=>{Y=Y0.slice();draw();});\\n"
}
\`\`\`

Least squares was easier to compute, but Boscovich's idea never died. It is still used when data contains wild mistakes. [sidenote: This chart uses the plain version of least absolute errors. Boscovich also required the misses to add up to zero.]

### 1809: The Link to Probability

Four years later, Carl Friedrich Gauss published the same method in his own book on orbits, with one provocative sentence:

> "Our principle, which we have made use of since the year 1795, has lately been published by Legendre." (Gauss, 1809, translated by Davis)

Legendre was not pleased, and the dispute over priority became one of the most famous in statistics.

Historian Stephen Stigler concluded that Gauss probably did have the method first, but failed to communicate it to others. Legendre published first.

Gauss added something important: a *reason*. If measurement errors follow the bell curve, then the least squares answer is also the most probable one. Mathematics shows why. In the 1820s he added a second argument that does not need the bell curve at all, now known as the **Gauss–Markov theorem**.

### 1886: Regression

So far nobody had said "regression". That came from Francis Galton, who wanted to know how height passes from parents to children. First he grew seeds.

Large seeds tended to produce offspring closer to the average size. Galton saw a similar pattern in the heights of parents and children.

This is his own data: 928 adult children and the average height of their parents. Turn on the group averages first, then the two lines.

\`\`\`d3
{
  "width": 760,
  "height": 580,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst D=[[64,61.7,1],[64,63.2,2],[64,64.2,4],[64,65.2,1],[64,66.2,2],[64,67.2,2],[64,68.2,1],[64,69.2,1],[64.5,61.7,1],[64.5,62.2,1],[64.5,63.2,4],[64.5,64.2,4],[64.5,65.2,1],[64.5,66.2,5],[64.5,67.2,5],[64.5,69.2,2],[65.5,61.7,1],[65.5,63.2,9],[65.5,64.2,5],[65.5,65.2,7],[65.5,66.2,11],[65.5,67.2,11],[65.5,68.2,7],[65.5,69.2,7],[65.5,70.2,5],[65.5,71.2,2],[65.5,72.2,1],[66.5,62.2,3],[66.5,63.2,3],[66.5,64.2,5],[66.5,65.2,2],[66.5,66.2,17],[66.5,67.2,17],[66.5,68.2,14],[66.5,69.2,13],[66.5,70.2,4],[67.5,62.2,3],[67.5,63.2,5],[67.5,64.2,14],[67.5,65.2,15],[67.5,66.2,36],[67.5,67.2,38],[67.5,68.2,28],[67.5,69.2,38],[67.5,70.2,19],[67.5,71.2,11],[67.5,72.2,4],[68.5,61.7,1],[68.5,63.2,7],[68.5,64.2,11],[68.5,65.2,16],[68.5,66.2,25],[68.5,67.2,31],[68.5,68.2,34],[68.5,69.2,48],[68.5,70.2,21],[68.5,71.2,18],[68.5,72.2,4],[68.5,73.2,3],[69.5,63.2,1],[69.5,64.2,16],[69.5,65.2,4],[69.5,66.2,17],[69.5,67.2,27],[69.5,68.2,20],[69.5,69.2,33],[69.5,70.2,25],[69.5,71.2,20],[69.5,72.2,11],[69.5,73.2,4],[69.5,73.7,5],[70.5,61.7,1],[70.5,63.2,1],[70.5,65.2,1],[70.5,66.2,1],[70.5,67.2,3],[70.5,68.2,12],[70.5,69.2,18],[70.5,70.2,14],[70.5,71.2,7],[70.5,72.2,4],[70.5,73.2,3],[70.5,73.7,3],[71.5,65.2,1],[71.5,66.2,3],[71.5,67.2,4],[71.5,68.2,3],[71.5,69.2,5],[71.5,70.2,10],[71.5,71.2,4],[71.5,72.2,9],[71.5,73.2,2],[71.5,73.7,2],[72.5,68.2,1],[72.5,69.2,2],[72.5,70.2,1],[72.5,71.2,2],[72.5,72.2,7],[72.5,73.2,2],[72.5,73.7,4],[73,72.2,1],[73,73.2,3]];\\nconst tot=d3.sum(D,d=>d[2]),mp=d3.sum(D,d=>d[0]*d[2])/tot,mc=d3.sum(D,d=>d[1]*d[2])/tot,S=(i,j)=>d3.sum(D,d=>d[2]*(d[i]-[mp,mc][i])*(d[j]-[mp,mc][j]));\\nlet flip=false;const s=svg(box,720,520),x=d3.scaleLinear([61,75],[50,700]),y=d3.scaleLinear([61,75],[470,15]);\\nconst say=status(),c=row(),check=t=>{const l=c.append('label').style('display','flex').style('gap','6px').style('align-items','center');const i=l.append('input').attr('type','checkbox').style('accent-color',teal).on('change',draw);l.append('span').text(t);return i;};\\nconst avg=check('Group averages'),reg=check('Fitted line'),same=check('\\"Just like the parents\\" line'),sw=button(c,'Predict the other way',1);\\nfunction draw(){s.selectAll('*').remove();frame(s,x,y,flip?\\"child's height (inches)\\":\\"parents' average height (inches)\\",flip?\\"parents' height\\":\\"child's height\\",8,8);const g=clipTo(s,x,y),a=flip?1:0,b=1-a;\\n  D.forEach(d=>g.append('circle').attr('cx',x(d[a])).attr('cy',y(d[b])).attr('r',2.2*Math.sqrt(d[2])).attr('fill',ink).attr('fill-opacity',.22));\\n  const on=i=>i.property('checked'),w=S(0,1)/S(a,a),m=[mp,mc];\\n  if(on(same))line(g,x,y,0,1,soft,2,'6 5');\\n  if(on(reg))line(g,x,y,m[b]-w*m[a],w,teal,4);\\n  if(on(avg))d3.rollups(D,v=>d3.sum(v,d=>d[b]*d[2])/d3.sum(v,d=>d[2]),d=>d[a]).forEach(([k,v])=>g.append('circle').attr('class','avg').attr('cx',x(k)).attr('cy',y(v)).attr('r',7).attr('fill',warm).attr('stroke','var(--background)').attr('stroke-width',1.5));\\n  say.text(on(reg)?'Slope '+w.toFixed(2)+': '+(flip?'children one inch taller than average had parents':'parents one inch taller than average had children')+' only '+w.toFixed(2)+' inches taller than average, on average.':'Each disc is a group of children. Its area shows how many. Tick the boxes to add the averages and the line.');\\n  sw.text(flip?'Predict children again':'Predict the other way');}\\nsw.on('click',()=>{flip=!flip;reg.property('checked',true);draw();});draw();"
}
\`\`\`

If children simply matched their parents, the averages would follow the dashed line. Instead, they follow a flatter one. In Galton's words, the child's difference from the average is "two-thirds" of the parents' difference. He called this **regression towards mediocrity**. Today we say *regression to the mean*. [sidenote: Galton multiplied women's heights by 1.08 to put everyone on one scale. The fitted slope in this table is 0.65, close to his two-thirds. He also founded eugenics, a discredited movement that did great harm.]

Now press **Predict the other way**. Unusually tall children also had parents who were closer to average. Nothing is pulling families towards the middle. It happens whenever two things are related but not perfectly, which Galton's own explanation, inheritance from distant ancestors, missed.

### 1897: Regression by Least Squares

Galton drew his lines largely by eye. Udny Yule connected them to Legendre's method: fit the regression line by least squares, whatever shape the data has.

The name of one idea stuck to the method of the other, which is why fitting a line is called "regression" today.

#### What Grew From It

| Problem left over | What came next |
|---|---|
| The answer is yes or no, not a number | Logistic regression, 1958 |
| Overlapping features make weights unstable | Ridge regression, 1970 |
| Too many features, most of them useless | Lasso, 1996 |
| Too much data to solve in one go | Gradient descent |
| The world is not a straight line | Trees, kernels and neural networks |

You can continue with [Logistic Regression](/topic/logistic-regression-article) or [Gradient Descent](/topic/gradient-descent-article).

### 1958: Logistic Regression

For binary outcomes, logistic regression uses a linear score to model the log odds. The resulting probability stays between zero and one.

### 1970: Ridge Regression

Ridge regression adds a cost for large squared weights. This helps when two columns carry nearly the same information.

### 1996: Lasso

The lasso penalizes absolute weights. Some weights can reach zero, which removes their features from the prediction.

## Intuition

### How Much Can One Student Change the Line?

These fictional students studied for different numbers of hours. The solid line minimizes the sum of squared vertical errors. Move a student and the line refits immediately.

\`\`\`learninglab
{"kind":"linear-regression"}
\`\`\`

**Try a comparison.** Save the current line. Add a low mark near the middle of the class, then move that same mark to the far right. Which position changes the slope more? An unusual input can give a point considerable **leverage** over the fit.

Now reverse the task. Keep the students fixed and move the line yourself.

### Be the Algorithm

Eight students, the hours each one studied, and the marks they got. The numbers are made up for illustration. Drag the two ends of the line until it fits as well as you can.

Each orange square is built on one **miss**, the vertical gap between a point and the line. Your goal is to make the total orange area as small as possible.

\`\`\`d3
{
  "width": 760,
  "height": 445,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst X=[1,2,3,4,5,6,7,8],Y=[35,48,42,60,55,72,64,83],[B,W]=fit(X,Y),sse=(b,w)=>d3.sum(X,(x,i)=>(Y[i]-b-w*x)**2),min=sse(B,W);\\nlet l=62,r=58,timer;const s=svg(box,720,400),x=d3.scaleLinear([0,9],[50,700]),y=d3.scaleLinear([0,100],[350,15]);\\nconst say=status(),c=row(),go=button(c,'Find the best line',1),re=button(c,'Start over');\\nframe(s,x,y,'hours studied','marks');const g=clipTo(s,x,y),top=s.append('g');\\nfunction draw(){const w=(r-l)/9,b=l;g.selectAll('*').remove();\\n  X.forEach((v,i)=>{const p=b+w*v,a=y(Y[i]),q=y(p),h=Math.abs(a-q);g.append('rect').attr('class','sq').attr('x',p>Y[i]?x(v):x(v)-h).attr('y',Math.min(a,q)).attr('width',h).attr('height',h).attr('fill',warm).attr('fill-opacity',.16).attr('stroke',warm);});\\n  line(g,x,y,b,w,teal);X.forEach((v,i)=>g.append('circle').attr('cx',x(v)).attr('cy',y(Y[i])).attr('r',6).attr('fill',ink));\\n  top.selectAll('circle').data([[0,l],[9,r]]).join('circle').attr('class','handle').attr('cx',d=>x(d[0])).attr('cy',d=>y(d[1])).attr('r',11).attr('fill',teal).attr('stroke','var(--background)').attr('stroke-width',2).style('cursor','ns-resize').style('touch-action','none');\\n  const t=sse(b,w);say.text('marks = '+b.toFixed(1)+(w<0?' − ':' + ')+Math.abs(w).toFixed(1)+' × hours. Total area of the squares: '+t.toFixed(0)+'. '+(t<min*1.005?'This is the smallest possible. No other line does better.':'The best possible is '+min.toFixed(0)+'.'));}\\ndraw();\\ntop.selectAll('circle').call(d3.drag().container(()=>s.node()).on('drag',function(ev,d){clearInterval(timer);const v=Math.max(0,Math.min(100,y.invert(ev.y)));if(d[0]===0)l=v;else r=v;draw();}));\\ngo.on('click',()=>{clearInterval(timer);const a=l,b=r;let k=0;timer=setInterval(()=>{if(!container.isConnected)return clearInterval(timer);k++;const t=d3.easeCubicInOut(k/30);l=a+(B-a)*t;r=b+(B+9*W-b)*t;draw();if(k>=30)clearInterval(timer);},25);});\\nre.on('click',()=>{clearInterval(timer);l=62;r=58;draw();});\\n"
}
\`\`\`

That is all linear regression does. It finds the line with the smallest total squared miss, and for this kind of model it can jump straight to the answer.

### The Model

With one feature, the prediction is a line with an **intercept** $b$ and a **slope** $w$:

$$\\hat{y} = b + w\\,x$$

The intercept is the prediction when $x = 0$. The slope is how much the prediction changes when $x$ grows by one. For the students, the best line is about $30.5 + 6.0\\,x$: each extra hour goes with about 6 more marks.

With $d$ features, each one gets its own weight:

$$\\hat{y} = b + w_1 x_1 + w_2 x_2 + \\dots + w_d x_d$$

[sidenote: The word linear describes how the weights enter the equation. In $b+w_1x+w_2x^2$, each weight multiplies a known feature. The fitted curve is a parabola.]

### Why Squares?

Squaring stops positive and negative misses from cancelling out. It also makes one miss of 10 cost as much as a hundred misses of 1, so the line works hard to avoid large mistakes. But so would other choices.

See the 1805 entry on the timeline for Legendre’s argument for squaring the errors.

## Mathematics

\`\`\`learninglab
{
  "kind": "residuals"
}
\`\`\`

### Read the graph

Take the points (1, 2), (2, 4), (3, 5), (4, 4) and (5, 5). Fix the intercept at 2.2. Start with a slope of 0.6.

At the first point the line predicts 2.8. Its squared error is $(2-2.8)^2=0.64$. Add the other four errors to get 2.4. Try a steeper slope and watch the total.

### The Problem

We have $m$ examples with $d$ features each. Stack the features as rows of a matrix $X$, and add a first column of ones so that the intercept becomes just another weight. With targets $y \\in \\mathbb{R}^m$, we want

$$\\min_{w}\\; \\mathcal{L}(w) = \\frac{1}{m}\\|Xw - y\\|^2 = \\frac{1}{m}\\sum_{i=1}^{m}\\left(x_i^T w - y_i\\right)^2$$

There are three ways to see the solution: as the bottom of a bowl, as a shadow, and as the most likely explanation. They all lead to the same formula.

### View 1: The Bottom of a Bowl

Every choice of intercept and slope is one point on a map, and its height is the loss. Drag the dot on the left and watch the line on the right. Rings join lines that are equally good.

\`\`\`d3
{
  "width": 760,
  "height": 360,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst X0=[1,2,3,4,5],Y=[2,4,5,4,5];let off=0,be=[4.6,-.3];\\nconst two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','12px'),panel=t=>{const f=two.append('div').style('flex','1 1 290px');f.append('div').style('font-weight','600').text(t);return svg(f,440,350);};\\nconst a=panel('Every point here is a line'),p=panel('The line you picked'),say=status(),c=row(),snap=button(c,'Go to the minimum',1),cen=button(c,'Subtract the mean from x');\\nconst u=d3.scaleLinear([-2,7],[45,425]),v=d3.scaleLinear([-1,2],[300,15]),y=d3.scaleLinear([0,7],[300,15]);\\nfunction draw(){const X=X0.map(q=>q-off),[b,w]=fit(X,Y),m=d3.mean(X),sd=Math.sqrt(d3.mean(X,q=>q*q)-m*m),x=d3.scaleLinear([0-off,6-off],[45,425]);\\n  a.selectAll('*').remove();p.selectAll('*').remove();frame(a,u,v,'intercept b','slope w',6,4);const g=clipTo(a,u,v);\\n  [.05,.2,.5,1,1.8,3,5,8,12].forEach(L=>g.append('path').attr('d',d3.line().x(d=>u(d[0])).y(d=>v(d[1]))(d3.range(0,6.3,.04).map(t=>{const dw=Math.sqrt(L)*Math.sin(t)/sd;return [b+Math.sqrt(L)*Math.cos(t)-m*dw,w+dw];}))).attr('fill','none').attr('stroke',soft).attr('stroke-opacity',.55));\\n  g.append('path').attr('d','M'+(u(b)-7)+' '+v(w)+'h14M'+u(b)+' '+(v(w)-7)+'v14').attr('stroke',ink).attr('stroke-width',2);\\n  a.append('circle').attr('class','pick').attr('cx',u(be[0])).attr('cy',v(be[1])).attr('r',10).attr('fill',teal).attr('stroke','var(--background)').attr('stroke-width',2).style('cursor','grab');\\n  frame(p,x,y,off?'x − 3':'x','y',6,6);const h=clipTo(p,x,y);X.forEach((q,i)=>h.append('line').attr('x1',x(q)).attr('x2',x(q)).attr('y1',y(Y[i])).attr('y2',y(be[0]+be[1]*q)).attr('stroke',warm).attr('stroke-width',2));line(h,x,y,be[0],be[1],teal);X.forEach((q,i)=>h.append('circle').attr('cx',x(q)).attr('cy',y(Y[i])).attr('r',6).attr('fill',ink));\\n  const r=X.map((q,i)=>Y[i]-be[0]-be[1]*q),z=e=>num(Math.abs(e)<.005?0:e);say.text('Mean squared error '+d3.mean(r,e=>e*e).toFixed(2)+' (the best is 0.48). The misses sum to '+z(d3.sum(r))+', and weighted by x they sum to '+z(d3.sum(r,(e,i)=>e*X[i]))+'. At the minimum both are zero.');\\n  cen.text(off?'Use the original x':'Subtract the mean from x');}\\na.style('touch-action','pan-y').call(d3.drag().container(function(){return this;}).on('start drag',ev=>{be=[Math.max(-2,Math.min(7,u.invert(ev.x))),Math.max(-1,Math.min(2,v.invert(ev.y)))];draw();}));\\nsnap.on('click',()=>{be=fit(X0.map(q=>q-off),Y);draw();});cen.on('click',()=>{be=[be[0]+(off?-3:3)*be[1],be[1]];off=off?0:3;draw();});draw();\\n"
}
\`\`\`

At the bottom of the bowl, the slope of the loss is zero in every direction. Expand the square and take the gradient:

$$\\mathcal{L}(w) = \\frac{1}{m}\\left(w^TX^TXw - 2\\,w^TX^Ty + y^Ty\\right)$$

$$\\nabla\\mathcal{L}(w) = \\frac{2}{m}\\left(X^TXw - X^Ty\\right)$$

Setting this to zero gives the **normal equations**:

$$\\boxed{\\,X^TX\\,w = X^Ty\\,}$$

If the columns of $X$ are linearly independent, $X^TX$ can be inverted and there is exactly one answer:

$$\\hat{w} = (X^TX)^{-1}X^Ty$$

Is it really a minimum, and not a maximum or a saddle? The second derivative is $\\frac{2}{m}X^TX$. For any direction $v$,

$$v^TX^TX\\,v = \\|Xv\\|^2 \\geq 0$$

so the loss never curves downwards. The surface is a bowl, and any point where the gradient is zero is a global minimum.

### The One-Feature Formula

With a single feature, the normal equations are two ordinary equations:

$$\\sum_i (y_i - b - w\\,x_i) = 0, \\qquad \\sum_i x_i\\,(y_i - b - w\\,x_i) = 0$$

The first says the misses add up to zero. It gives $b = \\bar{y} - w\\,\\bar{x}$, so the best line always passes through the point of averages. Put that into the second and solve for $w$:

$$w = \\frac{\\sum_i (x_i - \\bar{x})(y_i - \\bar{y})}{\\sum_i (x_i - \\bar{x})^2} = r\\,\\frac{s_y}{s_x}$$

Here $r$ is the correlation, and $s_x$, $s_y$ are the standard deviations. This explains Galton's puzzle. Measure both heights in standard deviations and the slope is just $r$.

Unless the [correlation](/topic/covariance-article) is perfect, its size is below 1, so every prediction is pulled towards the average.

### View 2: A Shadow

Now treat all the targets as a single arrow $y$. The model can only produce predictions of the form $Xw$, which fill a flat surface: a line for one weight, a plane for two.

The best prediction is the point on that surface closest to $y$.

Here are two examples and one weight, with no intercept, so it fits on a page. Change the weight until the miss is as short as possible:

\`\`\`d3
{
  "width": 760,
  "height": 450,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst X=[4,1],Y=[2,4],best=12/17;const s=svg(box,720,400),x=d3.scaleLinear([-1.5,6.7],[20,700]),y=d3.scaleLinear([-.3,4.5],[385,-13]);\\nconst say=status(),c=row(),w=slider(c,'Weight w',-.2,1.5,.01,.2),b=button(c,'Drop the perpendicular',1);\\nconst arrow=(q,col,t,dx,dy)=>{const X1=x(q[0]),Y1=y(q[1]),a=Math.atan2(Y1-y(0),X1-x(0));s.append('line').attr('x1',x(0)).attr('y1',y(0)).attr('x2',X1).attr('y2',Y1).attr('stroke',col).attr('stroke-width',4);if(Math.hypot(q[0],q[1])>.15)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+X1+','+Y1+') rotate('+a*57.2958+')').attr('fill',col);s.append('text').attr('x',X1+dx).attr('y',Y1+dy).attr('fill',col).attr('font-weight',600).attr('font-size',16).text(t);};\\nfunction draw(){const v=w.v,p=[4*v,v],r=[2-p[0],4-p[1]],dot=r[0]*4+r[1];s.selectAll('*').remove();\\n  s.append('line').attr('x1',x(-1.5)).attr('y1',y(-.375)).attr('x2',x(6.7)).attr('y2',y(1.675)).attr('stroke',soft).attr('stroke-dasharray','6 5');s.append('text').attr('x',695).attr('y',y(1.72)-4).attr('text-anchor','end').attr('fill',soft).text('everything the model can predict');\\n  s.append('line').attr('class','miss').attr('x1',x(p[0])).attr('y1',y(p[1])).attr('x2',x(2)).attr('y2',y(4)).attr('stroke',warm).attr('stroke-width',3);\\n  if(Math.abs(v-best)<.012){const e=[4/17**.5*.25,1/17**.5*.25],f=[-e[1],e[0]];s.append('path').attr('d',d3.line()([[p[0]+e[0],p[1]+e[1]],[p[0]+e[0]+f[0],p[1]+e[1]+f[1]],[p[0]+f[0],p[1]+f[1]]].map(q=>[x(q[0]),y(q[1])]))).attr('fill','none').attr('stroke',ink).attr('stroke-width',2);}\\n  arrow([2,4],ink,'y, the truth',10,6);arrow(p,teal,'prediction',6,24);w.o.text(v.toFixed(2));\\n  say.text('Length of the miss: '+Math.hypot(...r).toFixed(3)+'. Miss · x = '+num(Math.abs(dot)<.1?0:dot,1)+'. '+(Math.abs(v-best)<.012?'The miss meets the line at a right angle, and it cannot get any shorter.':'Not at a right angle yet, so a shorter miss exists.'));}\\nw.i.on('input',draw);b.on('click',()=>{w.i.node().value=.71;draw();});draw();\\n"
}
\`\`\`

The shortest miss meets the surface at a **right angle**. So the miss $y - X\\hat{w}$ is perpendicular to every column of $X$:

$$X^T(y - X\\hat{w}) = 0$$

Multiply it out and the normal equations appear again, with no calculus. The prediction is the shadow of $y$ on the surface, called its **projection**:

$$\\hat{y} = X\\hat{w} = \\underbrace{X(X^TX)^{-1}X^T}_{P}\\;y$$

The matrix $P$ satisfies $P^2 = P$: the shadow of a shadow is the same shadow.

### View 3: The Most Likely Explanation

This was Gauss's argument, in modern form. Suppose the truth is a line plus independent noise from a bell curve:

$$y_i = x_i^T w + \\varepsilon_i, \\qquad \\varepsilon_i \\sim \\mathcal{N}(0, \\sigma^2)$$

Then each point has a bell curve centered on the line. The orange bars show how likely each point is. Change the slope:

\`\`\`d3
{
  "width": 760,
  "height": 440,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst X=[1,2,3,4,5],Y=[2,4,5,4,5],sg=.8;const s=svg(box,720,390),x=d3.scaleLinear([0,6.4],[45,700]),y=d3.scaleLinear([0,8],[340,15]);\\nconst say=status(),c=row(),w=slider(c,'Slope w',-.6,1.8,.05,-.2),b=button(c,'Most likely slope',1),pdf=e=>Math.exp(-e*e/2/sg/sg);\\nfunction draw(){const v=w.v,a=4-3*v;s.selectAll('*').remove();frame(s,x,y,'x','y',6,6);const g=clipTo(s,x,y);line(g,x,y,a,v,teal);let q=0;\\n  X.forEach((t,i)=>{const m=a+v*t,e=Y[i]-m;q+=e*e;g.append('path').attr('d',d3.line().x(k=>x(t)+70*pdf(k)).y(k=>y(m+k))(d3.range(-2.6,2.61,.1))).attr('fill',teal).attr('fill-opacity',.13).attr('stroke',teal).attr('stroke-opacity',.6);\\n    g.append('line').attr('x1',x(t)).attr('x2',x(t)+70*pdf(e)).attr('y1',y(Y[i])).attr('y2',y(Y[i])).attr('stroke',warm).attr('stroke-width',4);g.append('circle').attr('cx',x(t)).attr('cy',y(Y[i])).attr('r',6).attr('fill',ink);});\\n  w.o.text(num(v));const rel=Math.exp(-(q-2.4)/2/sg/sg);say.text('Sum of squares '+q.toFixed(2)+'. These points are '+(rel>.999?'as likely as this family of lines can make them. The squares are also at their smallest.':(rel<.001?'less than 0.1':(rel*100).toFixed(1))+'% as likely as under the best line.'));}\\nw.i.on('input',draw);b.on('click',()=>{w.i.node().value=.6;draw();});draw();\\n"
}
\`\`\`

The likelihood of the whole dataset is the product of those bars:

$$p(y \\mid X, w) = \\prod_{i=1}^m \\frac{1}{\\sqrt{2\\pi\\sigma^2}}\\exp\\left(-\\frac{(y_i - x_i^Tw)^2}{2\\sigma^2}\\right)$$

Take the logarithm, and the product becomes a sum:

$$\\log p(y \\mid X, w) = -\\frac{m}{2}\\log(2\\pi\\sigma^2) - \\frac{1}{2\\sigma^2}\\sum_{i=1}^m (y_i - x_i^Tw)^2$$

Only the last term depends on $w$, and it has a minus sign. So making the data as likely as possible is exactly the same as making the squared misses as small as possible. [sidenote: Different noise gives a different loss. If the noise follows a Laplace distribution, which has heavier tails, the same argument leads to Boscovich's absolute errors.]

### How Much Can You Trust the Weights?

With new data, the weights would come out slightly different. Suppose $y = Xw + \\varepsilon$, where the noise has mean zero, the same variance $\\sigma^2$ for every example, and no correlation between examples.

Substitute into the formula:

$$\\hat{w} = (X^TX)^{-1}X^T(Xw + \\varepsilon) = w + (X^TX)^{-1}X^T\\varepsilon$$

The noise averages to zero, so $\\hat{w}$ is right on average. Its spread is

$$\\mathrm{Var}(\\hat{w}) = \\sigma^2\\,(X^TX)^{-1}$$

More data makes $X^TX$ larger and the spread smaller. Features that nearly copy each other make $X^TX$ almost impossible to invert, and the spread explodes.

### The Gauss–Markov Theorem

Could a cleverer formula do better? Take any other rule $\\tilde{w} = Cy$ that is linear in $y$ and right on average. Write it as the least squares rule plus a difference:

$$C = (X^TX)^{-1}X^T + D$$

Being right on average for every $w$ requires $CX = I$, which forces $DX = 0$. Then the cross terms vanish from the variance:

$$\\mathrm{Var}(\\tilde{w}) = \\sigma^2 CC^T = \\sigma^2(X^TX)^{-1} + \\sigma^2 DD^T$$

The extra part $DD^T$ can only add variance. So among all linear, unbiased rules, least squares has the smallest spread, and no bell curve was needed. [sidenote: The loophole is the word "unbiased". Ridge regression accepts a small bias in return for a much smaller spread, and often predicts better.]

### Work it out by hand

Five points, solved completely by hand.

**Data.** $(1, 2),\\ (2, 4),\\ (3, 5),\\ (4, 4),\\ (5, 5)$

**Step 1: the averages.** $\\bar{x} = 3$ and $\\bar{y} = 4$.

**Step 2: differences from the averages.**

| x | y | x − 3 | y − 4 | Product | (x − 3)² |
|---|---|---|---|---|---|
| 1 | 2 | −2 | −2 | 4 | 4 |
| 2 | 4 | −1 | 0 | 0 | 1 |
| 3 | 5 | 0 | 1 | 0 | 0 |
| 4 | 4 | 1 | 0 | 0 | 1 |
| 5 | 5 | 2 | 1 | 2 | 4 |
| Sum: 15 | 20 | 0 | 0 | 6 | 10 |

**Step 3: slope and intercept.**

$$w = \\frac{6}{10} = 0.6, \\qquad b = 4 - 0.6 \\times 3 = 2.2$$

So the line is $\\hat{y} = 2.2 + 0.6\\,x$.

**Step 4: the same answer from the normal equations.**

$$X^TX = \\begin{bmatrix} 5 & 15 \\\\ 15 & 55 \\end{bmatrix}, \\qquad X^Ty = \\begin{bmatrix} 20 \\\\ 66 \\end{bmatrix}$$

$$\\begin{bmatrix} b \\\\ w \\end{bmatrix} = \\frac{1}{50}\\begin{bmatrix} 55 & -15 \\\\ -15 & 5 \\end{bmatrix}\\begin{bmatrix} 20 \\\\ 66 \\end{bmatrix} = \\frac{1}{50}\\begin{bmatrix} 110 \\\\ 30 \\end{bmatrix} = \\begin{bmatrix} 2.2 \\\\ 0.6 \\end{bmatrix}$$

**Step 5: check the right angles.** The misses are $-0.8,\\ 0.6,\\ 1.0,\\ -0.6,\\ -0.2$. They add up to 0. Multiplied by $x$ first, they also add up to 0: $-0.8 + 1.2 + 3.0 - 2.4 - 1.0 = 0$. Both conditions hold, so this is the best line.

**Step 6: how good is it?** The squared misses add up to 2.4. Always predicting the average would give 6. So

$$R^2 = 1 - \\frac{2.4}{6} = 0.6$$

These are the same five points used in Mathematics. Go back to the bowl and you will find its lowest point at $b = 2.2$, $w = 0.6$.

### Where does the intercept put the line?

Three shops have input values 1, 2 and 3 and sales of 3, 5 and 10. The means are 2 and 6. Centering gives horizontal gaps of −1, 0 and 1 and vertical gaps of −3, −1 and 4.

The cross products sum to 7 and the horizontal squares sum to 2. The slope is 3.5. A line through the means needs an intercept of 6 − 3.5 × 2 = −1.

The fitted values are 2.5, 6 and 9.5. The residuals 0.5, −1 and 0.5 sum to zero. Their dot product with the inputs is also zero. Both checks follow from the two fitted coefficients.

## In Practice

### Same Numbers, Different Stories

In 1973 Francis Anscombe built four small datasets. They share almost exactly the same slope, intercept and $R^2$. Look at each one before you trust a summary:

\`\`\`d3
{
  "width": 760,
  "height": 345,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst X=[10,8,13,9,11,14,6,4,12,7,5],A=[['Noisy line',X,[8.04,6.95,7.58,8.81,8.33,9.96,7.24,4.26,10.84,4.82,5.68],'Misses scatter with no pattern. A line is a fair summary.'],['Curve',X,[9.14,8.14,8.74,8.77,9.26,8.10,6.13,3.10,9.13,7.26,4.74],'The misses form an arch, so a straight line is the wrong shape.'],['One outlier',X,[7.46,6.77,12.74,7.11,7.81,8.84,6.08,5.39,8.15,6.42,5.73],'Ten points lie almost exactly on another line. One point tilts the fit away from it.'],['One point decides',[8,8,8,8,8,8,8,19,8,8,8],[6.58,5.76,7.71,8.84,8.47,7.04,5.25,12.50,5.56,7.91,6.89],'Without the far point there is no slope to estimate at all.']];let k=0;\\nconst c=row(),bs=A.map((d,i)=>button(c,d[0]).on('click',()=>{k=i;draw();})),two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','12px'),panel=t=>{const f=two.append('div').style('flex','1 1 290px');f.append('div').style('font-weight','600').text(t);return svg(f,440,330);};\\nconst a=panel('Data and fitted line'),r=panel('What the line misses'),say=status(),x=d3.scaleLinear([2,20],[45,425]),y=d3.scaleLinear([2,14],[280,15]),z=d3.scaleLinear([-4,4],[280,15]);\\nfunction draw(){const [n,P,Q,t]=A[k],[b,w]=fit(P,Q),R=1-d3.sum(P,(p,i)=>(Q[i]-b-w*p)**2)/d3.sum(Q,q=>(q-d3.mean(Q))**2);bs.forEach((e,i)=>e.style('background',i===k?teal:'transparent').style('color',i===k?'var(--background)':teal).attr('aria-pressed',i===k));\\n  a.selectAll('*').remove();r.selectAll('*').remove();frame(a,x,y,'x','y');line(clipTo(a,x,y),x,y,b,w,teal);frame(r,x,z,'x','miss');r.append('line').attr('x1',45).attr('x2',425).attr('y1',z(0)).attr('y2',z(0)).attr('stroke',teal).attr('stroke-width',2);\\n  P.forEach((p,i)=>{a.append('circle').attr('cx',x(p)).attr('cy',y(Q[i])).attr('r',5.5).attr('fill',ink);r.append('line').attr('x1',x(p)).attr('x2',x(p)).attr('y1',z(0)).attr('y2',z(Q[i]-b-w*p)).attr('stroke',warm);r.append('circle').attr('cx',x(p)).attr('cy',z(Q[i]-b-w*p)).attr('r',5.5).attr('fill',warm);});\\n  say.text('Intercept '+b.toFixed(1)+', slope '+w.toFixed(2)+', R² '+R.toFixed(2)+'. '+t);}\\ndraw();\\n"
}
\`\`\`

The right-hand plot is the habit to keep. **Always plot the misses.** If they show a pattern, the model has left something out.

### Reading R²

How good is a fit? Compare its squared misses with those of a lazy model that always predicts the average:

$$R^2 = 1 - \\frac{\\sum_i (y_i - \\hat{y}_i)^2}{\\sum_i (y_i - \\bar{y})^2}$$

On the data used for fitting, with an intercept, it runs from 0 (no better than the average) to 1 (perfect). It never goes down when you add a feature, even a useless one, so judge models on data they have not seen.

There, $R^2$ can even be negative.

### What Can Go Wrong

| Symptom | Likely cause | What to try |
|---|---|---|
| Misses form a curve | The relationship is not straight | Add x², a log, or another model |
| Misses fan out | Noise grows with the prediction | Predict log y, or weight the examples |
| One point moves the whole line | An outlier far from the rest | Check the point, or use absolute errors |
| Weights are huge or have odd signs | Features nearly copy each other | Drop one, or use ridge |
| Good on old data, poor on new data | Too many features | Fewer features, ridge or lasso |

### Two Traps

**A slope is not a cause.** If students who study more also sleep better, the slope on hours mixes both effects. It tells you what to predict, not what would happen if you changed someone's hours.

**A line does not know where to stop.** The line for the students predicts more than 100 marks for 12 hours. Outside the range of your data, you are trusting the shape of the model, not the evidence.

### When to Use It

Start here whenever you predict a number. It is fast, every weight can be read, and it sets the score that fancier models must beat.

### Check the range before interpreting zero

An intercept of −1 is a consequence of fitting a line across the observed range. No shop with zero input appears in these rows. A physical interpretation of that intercept needs evidence near zero.

When the outcome is a count over a period of time, such as calls per shift, [Poisson regression](/topic/poisson-regression-article) can account for shifts of different lengths.

## Implementation

### From Scratch, Then With Libraries

Three routes to the worked example's answer:

\`\`\`python
import numpy as np
from sklearn.linear_model import LinearRegression

x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])

# 1. Normal equations, with a column of ones for the intercept
X = np.column_stack([np.ones(len(x)), x])
w = np.linalg.solve(X.T @ X, X.T @ y)
print("normal equations:", w.round(4))

# 2. NumPy's least squares solver, safer when features overlap
w2 = np.linalg.lstsq(X, y, rcond=None)[0]
print("lstsq:           ", w2.round(4))

# 3. scikit-learn adds the intercept itself
model = LinearRegression().fit(x.reshape(-1, 1), y)
print("scikit-learn:    ", round(model.intercept_, 4), model.coef_.round(4))

miss = y - X @ w
print("X^T miss =", np.abs(X.T @ miss).round(10), " (the right angle)")
print("R^2 =", round(model.score(x.reshape(-1, 1), y), 4))
\`\`\`

### Watching Weights Become Unstable

Here the true weights are 1 and 1. The second feature is a copy of the first plus a little noise, and we refit on 500 fresh datasets:

\`\`\`python
import numpy as np

rng = np.random.default_rng(0)

def spread(copy_noise, runs=500, m=50):
    weights = []
    for _ in range(runs):
        a = rng.normal(size=m)
        b = a + copy_noise * rng.normal(size=m)
        y = a + b + 0.5 * rng.normal(size=m)
        X = np.column_stack([a, b])
        weights.append(np.linalg.lstsq(X, y, rcond=None)[0])
    weights = np.array(weights)
    return weights.mean(axis=0), weights.std(axis=0), weights.sum(axis=1).std()

for noise in [1.0, 0.1, 0.01]:
    mean, sd, sd_sum = spread(noise)
    print(f"copy noise {noise:<5} average {mean.round(2)}  spread {sd.round(2)}  spread of the sum {sd_sum:.2f}")
\`\`\`

As the features become near copies, watch the sum of the weights. It hardly moves. Many pairs of weights give almost the same prediction.

Ridge regression was invented for exactly this.

## Test Yourself

\`\`\`quiz
{
  "id": "linear-regression-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "Why did least squares win over Boscovich's least absolute errors in the 1800s?",
      "options": [
        "It ignores outliers",
        "It leads to linear equations that are easy to solve",
        "It always gives a perfect fit",
        "It was published first"
      ],
      "correctAnswer": 1,
      "explanation": "Squares lead to the normal equations, which can be solved by hand. Least squares is actually more sensitive to outliers, and it was published later."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "Very tall parents tend to have children closer to average height. What explains this?",
      "options": [
        "Nature pulls each generation towards the middle",
        "Parents' and children's heights are related, but not perfectly",
        "Galton measured the children too early",
        "The regression line was drawn the wrong way"
      ],
      "correctAnswer": 1,
      "explanation": "In standard units the slope equals the correlation, which is below 1. The same thing happens in reverse: very tall children tend to have parents closer to average."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "At the best fit, what is true of the misses?",
      "options": [
        "They are all zero",
        "They are all positive",
        "They are perpendicular to every column of X",
        "They follow the same curve as the data"
      ],
      "correctAnswer": 2,
      "explanation": "The closest point on a flat surface is found by dropping a perpendicular. That condition is exactly the normal equations."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "You add a feature of pure random numbers. What happens to R² on the training data?",
      "options": [
        "It falls",
        "It stays the same or rises",
        "It becomes negative",
        "It becomes 1"
      ],
      "correctAnswer": 1,
      "explanation": "The model can always give the new feature a weight of zero, so the fit cannot get worse. That is why you should judge models on data they have not seen."
    },
    {
      "id": "residuals-calculation",
      "type": "multiple-choice",
      "question": "At x = 3, what does the line with slope 0.6 and intercept 2.2 predict?",
      "options": [
        "4",
        "5",
        "1.8"
      ],
      "correctAnswer": 0,
      "explanation": "Multiply 3 by 0.6 and add 2.2. The observed value of 5 leaves a residual of 1."
    }
  ]
}
\`\`\`

## Summary

**Core ideas:**

- Linear regression picks the weights with the smallest total squared miss
- The answer solves the normal equations $X^TX\\,w = X^Ty$
- It is the bottom of a bowl, the shadow of $y$, and the most likely line under bell-curve noise
- Among linear, unbiased rules it has the smallest spread

**In practice:**

- Plot the misses before trusting any summary number
- Watch for outliers, near-copies of features, and predictions outside your data
- Use it as the baseline for every other model

**Where to go next:**

- [Gradient Descent](/topic/gradient-descent-article), for when there is too much data to solve directly
- [Logistic Regression](/topic/logistic-regression-article), for yes-or-no answers

## Glossary

- **Slope**. The change in the fitted value per unit of input.
- **Intercept**. The fitted value at zero input.

## References

### The Originals

- Legendre, A.-M. (1805). *Sur la Méthode des moindres quarrés*, appendix to *Nouvelles méthodes pour la détermination des orbites des comètes*, 72-75. [English translation (PDF)](https://www.york.ac.uk/depts/maths/histstat/legendre2.pdf). **Start here:** four pages, and surprisingly readable.

- Gauss, C. F. (1809). *Theoria motus corporum coelestium*. [English translation by C. H. Davis, 1857](https://archive.org/details/theoryofmotionof00gausuoft). Article 186 has the sentence about 1795.

- Galton, F. (1886). [Regression Towards Mediocrity in Hereditary Stature (PDF)](https://galton.org/essays/1880-1889/galton-1886-jaigi-regression-stature.pdf). *Journal of the Anthropological Institute*, 15, 246-263. The source of the word and the data above.

- Yule, G. U. (1897). [On the Theory of Correlation](https://doi.org/10.2307/2979746). *Journal of the Royal Statistical Society*, 60(4), 812-854.

### What Came After

- Hoerl, A. E., & Kennard, R. W. (1970). [Ridge Regression: Biased Estimation for Nonorthogonal Problems](https://doi.org/10.1080/00401706.1970.10488634). *Technometrics*, 12(1), 55-67.

- Anscombe, F. J. (1973). [Graphs in Statistical Analysis](https://doi.org/10.1080/00031305.1973.10478966). *The American Statistician*, 27(1), 17-21.

- Tibshirani, R. (1996). [Regression Shrinkage and Selection via the Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x). *Journal of the Royal Statistical Society, Series B*, 58(1), 267-288.

### The History

- Stigler, S. M. (1981). [Gauss and the Invention of Least Squares](https://doi.org/10.1214/aos/1176345451). *The Annals of Statistics*, 9(3), 465-474.

- Boscovich's method is described in the [Encyclopedia of Mathematics](https://encyclopediaofmath.org/wiki/Boscovich,_Rogerius_Josephus).

- Galton's table comes from the [HistData collection](https://vincentarelbundock.github.io/Rdatasets/doc/HistData/Galton.html).

## Related Concepts

Use [gradient descent](/topic/gradient-descent-article) to find a slope in steps. If the residuals show a bend, compare a straight line and [polynomial regression](/topic/polynomial-regression-article) in the [playground](/compare).
`;export{t as default};
