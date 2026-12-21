const t=`---
id: loss-functions-article
title: "Loss Functions: What Counts as a Mistake?"
heroImage: /images/lessons/trips.svg
description: Four trips took less than half an hour. The fifth took 58 minutes. What travel time would you predict for tomorrow?
searchDescription: "One long journey changes the usual trip time. Compare absolute and squared errors to see how the loss function affects the prediction a model learns."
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
  - loss-functions
  - optimization
timeline:
  - year: 1774
    title: The Middle Value
    description: Chooses the estimate with the smallest expected error
    authors:
      - Pierre-Simon Laplace
  - year: 1805
    title: Least Squares
    description: Squares the errors because it makes the sums easy
    authors:
      - Adrien-Marie Legendre
    link: /topic/linear-regression-article
  - year: 1821
    title: Error as a Losing Game
    description: Calls the cost of an error a loss, and admits the choice is ours
    authors:
      - Carl Friedrich Gauss
    highlight: true
  - year: 1939
    title: Decisions Under a Loss
    description: Treats estimation and testing as one decision problem
    authors:
      - Abraham Wald
  - year: 1952
    title: The Logarithmic Score
    description: Pays forecasters so that honesty is their best policy
    authors:
      - I. J. Good
  - year: 1964
    title: Huber Loss
    description: Squared for small errors, absolute for large ones
    authors:
      - Peter Huber
  - year: 1978
    title: Quantile Regression
    description: Charges different prices for too high and too low
    authors:
      - Roger Koenker
      - Gilbert Bassett
  - year: 1995
    title: Soft-Margin SVM
    description: Brings the hinge loss into everyday use
    authors:
      - Corinna Cortes
      - Vladimir Vapnik
    link: /topic/svm-article
---

# Loss Functions: What Counts as a Mistake?

## Prerequisites

[Probability](/topic/probability-article)

## Evolution

### 1774: The Middle Value

An astronomer measures the same thing several times and gets several answers. Which value should go in the table? Pierre-Simon Laplace asked for the one with the smallest **expected error**, counting errors as positive whichever way they go. The answer turned out to be the middle value, with equal probability on either side: the **median**. It was a good principle, but the calculations were hard.

### 1805: Least Squares

Adrien-Marie Legendre squared the errors instead. That turns the problem into simple linear equations, and least squares spread quickly. [Linear Regression](/topic/linear-regression-article) tells that story in full.

### 1821: Error as a Losing Game

Why squares, and not something else? Carl Friedrich Gauss gave a surprisingly modern answer. Measuring, he wrote, is like

> "a game in which there is a loss to be feared and no gain to be expected; each error being likened to a loss incurred" (Gauss, 1821, English version on Wikisource)

So what should the loss be? Not the error itself, or a negative error would count as a win. It must always be positive, and among the many functions that qualify, the simplest is the square.

He knew that Laplace had used the size of the error, and called that choice "no less arbitrary than ours".

How bad a double error is compared with two single ones, he said, is a question on which "mathematical arguments have no bearing".

That is still the situation. **Mathematics tells you what follows from a loss. It does not tell you which loss to want.**

### 1939: Decisions Under a Loss

For a century, statisticians mostly used squares out of habit. In 1939 Abraham Wald pointed out that the two big problems of statistics, estimating a quantity and testing a hypothesis, are the same problem: make a decision, and pay a loss that depends on the truth. The average loss he called the **risk**. His 1950 book *Statistical Decision Functions* built the whole subject on this idea, and machine learning inherited the vocabulary.

### 1952: The Logarithmic Score

Suppose you pay a weather forecaster for each forecast. How should the fee work, so that the forecaster earns most by saying what they really believe? The statistician I. J. Good proposed the **logarithm** of the probability given to what actually happened. Turn the fee upside down and you have the log loss, the loss behind logistic regression and behind most neural networks that choose between categories.

Try it. Set how often it really rains, then what you announce:

\`\`\`d3
{
  "width": 760,
  "height": 445,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nlet k=0;const N=['Log loss','Squared loss','Absolute loss'],f=[(p,y)=>-Math.log(y?p:1-p),(p,y)=>(y-p)**2,(p,y)=>Math.abs(y-p)],s=svg(box,720,360),x=d3.scaleLinear([0,1],[50,700]),say=status(),c=row(),q=slider(c,'It really rains',5,95,5,70),p=slider(c,'You say',1,99,1,90),r=row(),bs=N.map((t,i)=>button(r,t).on('click',()=>{k=i;draw();}));\\nfunction draw(){const Q=q.v/100,P=p.v/100,L=v=>Q*f[k](v,1)+(1-Q)*f[k](v,0),y=d3.scaleLinear([0,k===0?3:1],[305,15]),R=d3.range(.005,.9951,.005),b=k===2?(Q>.5?1:Q<.5?0:null):Q;q.o.text(q.v+'%');p.o.text(p.v+'%');bs.forEach((e,i)=>e.style('background',i===k?teal:'transparent').style('color',i===k?'var(--background)':teal).attr('aria-pressed',i===k));\\n  s.selectAll('*').remove();s.append('g').attr('transform','translate(0,305)').call(d3.axisBottom(x).ticks(10,'%')).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate(50,0)').call(d3.axisLeft(y).ticks(5)).style('color',soft).style('font-size','13px');s.append('text').attr('x',700).attr('y',345).attr('text-anchor','end').attr('fill',soft).text('the chance you announce');s.append('text').attr('x',60).attr('y',21).attr('fill',soft).text('average loss');\\n  const g=clipTo(s,x,y);g.append('path').attr('d',d3.line().x(v=>x(v)).y(v=>y(L(v)))(R)).attr('fill','none').attr('stroke',teal).attr('stroke-width',4);\\n  s.append('line').attr('x1',x(Q)).attr('x2',x(Q)).attr('y1',40).attr('y2',305).attr('stroke',soft).attr('stroke-width',2).attr('stroke-dasharray','5 5');s.append('text').attr('x',x(Q)).attr('y',35).attr('text-anchor','middle').attr('fill',soft).text('truth');\\n  if(b!==null)s.append('circle').attr('class','best').attr('cx',x(b)).attr('cy',y(k===0?L(b):b===Q?L(b):Math.min(Q,1-Q))).attr('r',9).attr('fill','none').attr('stroke',teal).attr('stroke-width',3);\\n  s.append('circle').attr('cx',x(P)).attr('cy',Math.max(15,y(L(P)))).attr('r',8).attr('fill',warm);\\n  say.text('You say '+p.v+'% and it rains on '+q.v+'% of such days. Average loss: '+L(P).toFixed(3)+'. '+(k<2?'The lowest possible is '+L(Q).toFixed(3)+', reached by telling the truth: '+q.v+'%.':b===null?'At exactly 50%, every announcement scores the same.':'The lowest possible is '+Math.min(Q,1-Q).toFixed(3)+', reached by exaggerating to '+b*100+'%.'));}\\nq.i.on('input',draw);p.i.on('input',draw);draw();\\n"
}
\`\`\`

Log loss and squared loss are lowest when you tell the truth. Absolute loss rewards **exaggeration**: if rain is more likely than not, you do best by swearing it will rain. [sidenote: A score that is best when you report your true belief is called a proper scoring rule. The squared version for probabilities is known as the Brier score, after Glenn Brier's 1950 paper on weather forecasts.]

### 1964: Huber Loss

Squared loss is excellent when errors are well behaved, and terrible when a few are wild. Absolute loss is the reverse. Peter Huber joined the two: a parabola in the middle and straight lines outside.

\`\`\`d3
{
  "width": 760,
  "height": 350,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','12px'),panel=t=>{const f=two.append('div').style('flex','1 1 290px');f.append('div').style('font-weight','600').text(t);return svg(f,440,320);},a=panel('Loss for a miss of e'),b=panel('Pull: the slope of the loss');\\nconst say=status(),c=row(),E=slider(c,'Miss e',-6,6,.1,4),D=slider(c,'Huber limit δ',.5,5,.1,1.5),x=d3.scaleLinear([-6,6],[45,425]),y=d3.scaleLinear([0,12],[275,15]),z=d3.scaleLinear([-6,6],[275,15]);\\nconst F=()=>{const d=D.v;return [['squared',ink,e=>e*e/2,e=>e],['absolute',warm,e=>Math.abs(e),e=>Math.sign(e)],['Huber',teal,e=>Math.abs(e)<=d?e*e/2:d*(Math.abs(e)-d/2),e=>Math.max(-d,Math.min(d,e))]];};\\nfunction draw(){const e=E.v,fs=F();E.o.text(num(e,1));D.o.text(num(D.v,1));a.selectAll('*').remove();b.selectAll('*').remove();frame(a,x,y,'miss','');frame(b,x,z,'miss','');\\n  const ka=clipTo(a,x,y),kb=clipTo(b,x,z),R=d3.range(-6,6.01,.05);kb.append('line').attr('x1',45).attr('x2',425).attr('y1',z(0)).attr('y2',z(0)).attr('stroke',rule);\\n  fs.forEach(([n,col,f,g],i)=>{[[ka,f,y,a],[kb,g,z,b]].forEach(([k,h,q])=>{k.append('path').attr('d',d3.line().x(v=>x(v)).y(v=>q(h(v)))(R)).attr('fill','none').attr('stroke',col).attr('stroke-width',i===2?5:2.5);});});\\n  fs.forEach(([n,col,f,g])=>{ka.append('circle').attr('cx',x(e)).attr('cy',y(Math.min(12,f(e)))).attr('r',6).attr('fill',col);kb.append('circle').attr('cx',x(e)).attr('cy',z(g(e))).attr('r',6).attr('fill',col);});\\n  say.text('At a miss of '+num(e,1)+': squared loss '+num(fs[0][2](e),1)+' with pull '+num(fs[0][3](e),1)+', absolute '+num(fs[1][2](e),1)+' with pull '+num(fs[1][3](e),0)+', Huber '+num(fs[2][2](e),1)+' with pull '+num(fs[2][3](e),1)+'.');}\\nconst key=box.insert('div',':first-child').style('display','flex').style('flex-wrap','wrap').style('gap','4px 18px').style('padding-bottom','8px');[['Squared (halved)',ink],['Absolute',warm],['Huber',teal]].forEach(([t,k])=>{const l=key.append('span');l.append('span').style('display','inline-block').style('width','18px').style('height','4px').style('background',k).style('vertical-align','middle').style('margin-right','6px');l.append('span').text(t);});\\nE.i.on('input',draw);D.i.on('input',draw);draw();\\n"
}
\`\`\`

The right-hand chart is the one to study. Under squared loss, a far point pulls harder the farther it goes, with no limit. Huber puts a ceiling on the pull.

### 1978: Quantile Regression

Quantile regression charges different prices for guessing too high and too low. It lets you estimate a percentile directly.

### 1995: Soft-Margin SVM

For yes-or-no answers, Corinna Cortes and Vladimir Vapnik's support vector machine charged nothing for points that are safely on the right side, and a steadily rising price for the rest.

Plotted, it looks like a door hinge, which gave the loss its name. Mathematics compares it with its rivals.

## Intuition

### One Guess, Five Trips

Five mornings, the same drive to work: 20, 22, 24, 26 and 58 minutes. On the last one there was an accident. You must sum up the drive in **one number**. Which number is best?

It depends on how you charge for being wrong. Move your guess, then switch the loss:

\`\`\`d3
{
  "width": 760,
  "height": 440,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst V=[20,22,24,26,58];let abs=false;const s=svg(box,720,400),x=d3.scaleLinear([15,75],[60,700]),say=status(),c=row(),g=slider(c,'Your guess',15,75,1,45),A=button(c,'Squared loss'),B=button(c,'Absolute loss'),go=button(c,'Best guess',1);\\nconst L=q=>d3.sum(V,v=>abs?Math.abs(v-q):(v-q)**2),best=()=>abs?d3.median(V):d3.mean(V);\\nfunction draw(){const q=g.v,y=d3.scaleLinear([0,abs?220:9000],[270,20]);g.o.text(q);[[A,!abs],[B,abs]].forEach(([b,o])=>b.style('background',o?teal:'transparent').style('color',o?'var(--background)':teal).attr('aria-pressed',o));s.selectAll('*').remove();\\n  s.append('g').attr('transform','translate(60,0)').call(d3.axisLeft(y).ticks(4)).style('color',soft).style('font-size','13px');s.append('text').attr('x',68).attr('y',24).attr('fill',soft).text('total loss');\\n  const k=clipTo(s,x,y);k.append('path').attr('d',d3.line().x(v=>x(v)).y(v=>y(L(v)))(d3.range(15,75.1,.25))).attr('fill','none').attr('stroke',teal).attr('stroke-width',4);\\n  s.append('line').attr('x1',x(best())).attr('x2',x(best())).attr('y1',y(L(best()))).attr('y2',330).attr('stroke',soft).attr('stroke-dasharray','5 5');s.append('line').attr('x1',x(q)).attr('x2',x(q)).attr('y1',Math.max(20,y(L(q)))).attr('y2',330).attr('stroke',warm).attr('stroke-width',2);s.append('circle').attr('cx',x(q)).attr('cy',Math.max(20,y(L(q)))).attr('r',8).attr('fill',warm);\\n  s.append('g').attr('transform','translate(0,345)').call(d3.axisBottom(x).ticks(8)).style('color',soft).style('font-size','13px');s.append('text').attr('x',700).attr('y',388).attr('text-anchor','end').attr('fill',soft).text('minutes');\\n  V.forEach((v,i)=>{const d=s.append('circle').attr('cx',x(v)).attr('cy',330).attr('r',i===4?11:8).attr('fill',ink).attr('stroke','var(--background)').attr('stroke-width',2);if(i===4)d.attr('class','late').style('cursor','ew-resize').style('touch-action','none');});\\n  s.select('.late').call(d3.drag().container(s.node()).on('drag',e=>{V[4]=Math.round(Math.max(27,Math.min(74,x.invert(e.x))));move();}));\\n  say.text('Guess '+q+': total loss '+L(q).toLocaleString('en-US')+'. The best guess is '+num(best(),best()%1?1:0)+', the '+(abs?'median':'mean')+' of the five trips. '+(V[4]===58?'Drag the slow trip on the right.':'The slow trip now takes '+V[4]+' minutes.'));}\\n/* while dragging, keep the same circle element alive */\\nfunction move(){const old=s.select('.late').node();draw();const neu=s.select('.late').node();if(old&&neu)neu.replaceWith(d3.select(old).attr('cx',x(V[4])).node());}\\ng.i.on('input',draw);A.on('click',()=>{abs=false;draw();});B.on('click',()=>{abs=true;draw();});go.on('click',()=>{g.i.node().value=Math.round(best());draw();});draw();\\n"
}
\`\`\`

With **squared loss** the best guess is 30 minutes, a time that none of the five trips came close to. With **absolute loss** it is 24, an ordinary morning. Neither is a mistake. They answer different questions.

### The Definition

A loss function takes a prediction $\\hat{y}$ and the right answer $y$, and returns how bad the prediction is:

$$\\ell(\\hat{y}, y) \\geq 0$$

Zero means nothing to complain about. Training adds up the loss over $m$ examples and looks for the weights that make the average smallest:

$$\\mathcal{L}(w) = \\frac{1}{m}\\sum_{i=1}^{m} \\ell(\\hat{y}_i, y_i)$$

### The Ones You Will Meet

| Name | Used for | In words |
|---|---|---|
| Squared loss | Numbers | Double the miss, four times the cost |
| Absolute loss | Numbers | Double the miss, double the cost |
| Huber loss | Numbers | Squared when close, absolute when far |
| 0-1 loss | Categories | One point for each wrong answer |
| Log loss | Probabilities | Charges heavily for confident mistakes |
| Hinge loss | Categories | Charges until you are right with room to spare |

Open a year on the timeline to see the problem that led to each loss.

## Mathematics

\`\`\`learninglab
{
  "kind": "trips"
}
\`\`\`

### Read the graph

Start with a guess of 24 minutes. The long trip alone contributes $(58-24)^2=1156$ to the sum of squared errors.

Try 30 minutes. The long trip now contributes 784. Three of the shorter trips cost more. The total still falls. The best guess depends on how we charge for each error.

### What Does Each Loss Aim At?

Here is a trick for understanding any loss. Remove the features, so the model can only give **one constant answer** $c$ for everyone. Which constant does the loss choose? A real model does the same thing, separately for each kind of input.

| Loss | Best constant answer |
|---|---|
| Squared | The mean |
| Absolute | The median |
| Huber | Between the two, usually |
| 0-1 | The most common value |
| Log loss | The true share of "yes" |
| Different prices for high and low | A quantile |

The proofs are short, and worth doing once.

### Squared Loss Gives the Mean

Write $\\bar{y}$ for the mean, and split each miss into two parts:

$$y_i - c = (y_i - \\bar{y}) + (\\bar{y} - c)$$

Square and add up. The cross term contains $\\sum_i (y_i - \\bar{y})$, which is zero, so

$$\\sum_{i=1}^m (y_i - c)^2 = \\sum_{i=1}^m (y_i - \\bar{y})^2 + m\\,(\\bar{y} - c)^2$$

The first part doesn't depend on $c$. The second is never negative and vanishes only at $c = \\bar{y}$. So the mean is the unique best answer.

### Absolute Loss Gives the Median

Move $c$ up by a tiny step $h$. Every point below $c$ gets farther away by $h$, and every point above gets closer by $h$. So the total changes by

$$h \\times (\\text{points below} - \\text{points above})$$

While more points lie above, moving up helps. While more lie below, moving down helps. You stop when the two sides balance, and that is the median. The distances never appear. Only the **count** on each side matters, which is why the 58-minute trip could become 580 without changing the answer.

### Huber Loss Sits in Between

For a miss $e$ and a limit $\\delta$:

$$\\ell_\\delta(e) = \\begin{cases} \\frac{1}{2}e^2 & \\text{if } |e| \\leq \\delta \\\\[4pt] \\delta\\left(|e| - \\frac{1}{2}\\delta\\right) & \\text{if } |e| > \\delta \\end{cases}$$

The constants are chosen so the two pieces meet smoothly: at $|e| = \\delta$ both give $\\frac{1}{2}\\delta^2$ and both have slope $\\delta$. With a huge $\\delta$ nothing is ever "far", and you get the mean.

With a tiny $\\delta$ almost everything is far, and you get close to the median.

### Log Loss Gives the True Probability

Let $q$ be the true share of "yes", and let the model always say $p$. The average log loss is

$$L(p) = -q\\log p - (1 - q)\\log(1 - p)$$

Set the slope to zero:

$$L'(p) = -\\frac{q}{p} + \\frac{1 - q}{1 - p} = 0 \\quad\\Longrightarrow\\quad p = q$$

The second derivative is $\\frac{q}{p^2} + \\frac{1-q}{(1-p)^2} > 0$, so this is the minimum. Honest probabilities win.

Compare absolute loss, where the average is $q(1 - p) + (1 - q)p = q + (1 - 2q)\\,p$. That is a straight line in $p$, so its lowest point is always at an end: 0 or 1. This is the exaggeration you saw in the chart.

Log loss also punishes false confidence without limit. Give 1% to something that happens and it costs $-\\log 0.01 \\approx 4.6$. Give it 0% and the cost is infinite. [sidenote: The smallest average log loss you can reach is not zero. It is the entropy of the labels, the uncertainty that no model can remove. The Entropy lesson picks this up.]

### Where Do Losses Come From?

There is a second route to the same formulas. Assume a kind of noise, then ask for the weights that make the data most likely. The loss is the negative logarithm of that likelihood:

| Assumed noise | Loss you get |
|---|---|
| Bell curve | Squared |
| Laplace (heavier tails) | Absolute |
| Coin toss with probability p | Log loss |

So choosing a loss quietly states a belief about how the data goes wrong. [Linear Regression](/topic/linear-regression-article) works out the bell-curve case, and [Logistic Regression](/topic/logistic-regression-article) the coin toss.

### Yes or No: Why Not Just Count Mistakes?

For categories, the obvious loss is one point per mistake. The trouble is that it's **flat**. Move the boundary slightly and usually no prediction changes, so the count stays the same. The slope is zero almost everywhere, and [gradient descent](/topic/gradient-descent-article) has nothing to follow. Finding the line with the fewest mistakes is, in general, a very hard search problem.

So we train on a smoother stand-in. Write the answer as $y = +1$ or $-1$ and let the model give a score $s$. The **margin** is $y\\,s$: positive when the model is right, and large when it is confidently right.

$$\\ell_{\\text{hinge}} = \\max(0,\\ 1 - y\\,s), \\qquad \\ell_{\\text{log}} = \\log\\left(1 + e^{-y\\,s}\\right)$$

Slide the margin from wrong to right:

\`\`\`d3
{
  "width": 760,
  "height": 460,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst s=svg(box,720,400),x=d3.scaleLinear([-3,4],[45,700]),y=d3.scaleLinear([0,5],[350,15]),say=status(),c=row(),m=slider(c,'Margin',-3,4,.1,-.5),F=[['0-1 loss',ink,v=>v>0?0:1],['Hinge',warm,v=>Math.max(0,1-v)],['Log loss',teal,v=>Math.log2(1+Math.exp(-v))],['Squared',soft,v=>(1-v)**2]];\\nfunction draw(){const v=m.v;m.o.text(num(v,1));s.selectAll('*').remove();s.append('rect').attr('x',45).attr('y',15).attr('width',x(0)-45).attr('height',335).attr('fill',warm).attr('fill-opacity',.08);frame(s,x,y,'margin','loss',7,5);s.append('text').attr('x',x(-1.5)).attr('y',340).attr('text-anchor','middle').attr('fill',soft).text('wrong side');s.append('text').attr('x',x(3)).attr('y',300).attr('text-anchor','middle').attr('fill',soft).text('right side');\\n  const g=clipTo(s,x,y);F.forEach(([n,k,f],i)=>{const R=i?d3.range(-3,4.01,.05):[-3,0,0.0001,4];g.append('path').attr('d',d3.line().x(t=>x(t)).y(t=>y(f(t)))(R)).attr('fill','none').attr('stroke',k).attr('stroke-width',i===3?2:4).attr('stroke-dasharray',i===3?'6 5':null);});\\n  g.append('line').attr('x1',x(v)).attr('x2',x(v)).attr('y1',15).attr('y2',350).attr('stroke',soft);F.forEach(([n,k,f])=>g.append('circle').attr('cx',x(v)).attr('cy',y(f(v))).attr('r',6).attr('fill',k));\\n  say.text('Margin '+num(v,1)+': '+F.map(([n,k,f])=>n.toLowerCase()+' '+num(f(v),n==='0-1 loss'?0:2)).join(', ')+'. '+(v<=0?'The prediction is wrong.':v<1?'Right, but hinge still charges for being close to the line.':v>1.5?'Right by a wide margin, yet squared loss punishes it.':'Right, and hinge is satisfied.'));}\\nconst key=box.insert('div',':first-child').style('display','flex').style('flex-wrap','wrap').style('gap','4px 18px').style('padding-bottom','8px');F.forEach(([t,k],i)=>{const l=key.append('span');l.append('span').style('display','inline-block').style('width','18px').style('border-top',(i===3?'2px dashed ':'4px solid ')+k).style('vertical-align','middle').style('margin-right','6px');l.append('span').text(t);});\\nm.i.on('input',draw);draw();\\n"
}
\`\`\`

Hinge and log loss never go below the count of mistakes, so pushing them down pushes the mistakes down too. [sidenote: The chart draws log loss in base 2, so that it equals 1 at a margin of zero. Changing the base only rescales the curve.] Both curve the right way: they are **convex**, with no false valleys when the score is linear in the weights. They differ in one habit. Hinge stops caring once the margin passes 1. Log loss always wants a little more.

The dashed curve shows why squared loss is an awkward choice here. A point that is right by a wide margin is charged as if it were wrong.

### Work it out by hand

### Part 1: Numbers

The five trips again: 20, 22, 24, 26, 58.

**Squared loss.** The mean is $150 / 5 = 30$. **Absolute loss.** The median is the third value, 24. Compare the totals:

| Trip | Miss from 30 | Squared | Miss from 24 | Squared |
|---|---|---|---|---|
| 20 | −10 | 100 | −4 | 16 |
| 22 | −8 | 64 | −2 | 4 |
| 24 | −6 | 36 | 0 | 0 |
| 26 | −4 | 16 | 2 | 4 |
| 58 | 28 | 784 | 34 | 1156 |
| Total, ignoring signs | 56 | 1000 | 42 | 1180 |

Each guess wins on its own loss: $1000 < 1180$ for squares, and $42 < 56$ for sizes. Under squared loss, the single late trip supplies 784 of the 1000.

**Huber loss with** $\\delta = 6$. At the best guess $c$, the pulls must cancel. Suppose the four normal trips are within 6 of $c$, and the late one is beyond it, so its pull is cut to 6:

$$(20 - c) + (22 - c) + (24 - c) + (26 - c) + 6 = 0$$

This gives $98 = 4c$, so $c = 24.5$. Check the assumption: the farthest normal trip is $24.5 - 20 = 4.5$ away, which is inside the limit. The late trip moved the answer by half a minute instead of six.

### Part 2: Probabilities

It rained on all three days. Two forecasters had said:

| Day | Ana said | Ana's loss | Ben said | Ben's loss |
|---|---|---|---|---|
| 1 | 0.9 | 0.105 | 0.6 | 0.511 |
| 2 | 0.8 | 0.223 | 0.6 | 0.511 |
| 3 | 0.3 | 1.204 | 0.6 | 0.511 |
| Average | 0.667 | 0.511 | 0.6 | 0.511 |

Each loss is $-\\log$ of the probability given to rain. The averages are exactly equal, because

$$0.9 \\times 0.8 \\times 0.3 = 0.216 = 0.6^3$$

and adding logarithms is the same as multiplying probabilities. Yet if "above 0.5" counts as predicting rain, Ana was right on 2 days of 3 and Ben on all 3.

Log loss sees that Ana was better on two days and badly wrong on one. Accuracy sees only the count.

### Compare two forecasts on exactly the same mistakes

For demand of 2, 2 and 8, a forecast of 2 misses by 0, 0 and 6. A forecast of 4 misses by 2, 2 and 4 in absolute value.

The first forecast has total absolute loss 6 versus 8 for the second. Squaring reverses the choice. The totals become 36 versus 24.

The single large demand changes which constant forecast wins. A learning algorithm inherits this preference every time it compares two proposed updates.

## In Practice

### When the Two Sides Cost Different Amounts

A bakery bakes before it knows how many customers will come. A leftover loaf wastes 1. A missed sale loses 3. How many should it bake? Not the average number wanted:

\`\`\`d3
{
  "width": 760,
  "height": 480,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst V=[28,30,30,31,31,33,34,36,37,38,38,38,38,39,40,40,40,43,43,43,43,44,44,47,47,47,49,50,51,52,56,57,58,59,59,61,67,70,76,76];const s=svg(box,720,400),x=d3.scaleLinear([20,85],[55,700]),say=status(),c=row(),q=slider(c,'Loaves baked',20,85,1,46),go=button(c,'Cheapest plan',1),r=row(),u=slider(r,'Cost of a missed sale',1,9,1,3),o=slider(r,'Cost of a leftover',1,9,1,1);\\nconst L=n=>d3.mean(V,v=>v>n?u.v*(v-n):o.v*(n-v)),best=()=>{const G=d3.range(20,86),m=d3.min(G,L);return G.filter(n=>L(n)<m+1e-9);};\\nfunction draw(){const n=q.v,y=d3.scaleLinear([0,Math.min(d3.max([20,85],L),Math.max(u.v,o.v)*24)],[255,20]),b=best(),cov=V.filter(v=>v<=n).length;q.o.text(n);u.o.text(u.v);o.o.text(o.v);s.selectAll('*').remove();\\n  s.append('g').attr('transform','translate(55,0)').call(d3.axisLeft(y).ticks(4)).style('color',soft).style('font-size','13px');s.append('text').attr('x',64).attr('y',24).attr('fill',soft).text('average cost per day');\\n  const g=clipTo(s,x,y);g.append('rect').attr('x',x(b[0])-3).attr('width',x(b[b.length-1])-x(b[0])+6).attr('y',20).attr('height',235).attr('fill',teal).attr('fill-opacity',.18);g.append('path').attr('d',d3.line().x(v=>x(v)).y(v=>y(L(v)))(d3.range(20,85.1,.5))).attr('fill','none').attr('stroke',teal).attr('stroke-width',4);\\n  const seen={};V.forEach(v=>{seen[v]=(seen[v]||0)+1;s.append('circle').attr('cx',x(v)).attr('cy',342-(seen[v]-1)*13).attr('r',5.5).attr('fill',v<=n?ink:'var(--background)').attr('stroke',ink).attr('stroke-width',2);});\\n  s.append('g').attr('transform','translate(0,352)').call(d3.axisBottom(x).ticks(10)).style('color',soft).style('font-size','13px');s.append('text').attr('x',700).attr('y',394).attr('text-anchor','end').attr('fill',soft).text('loaves wanted on each of 40 days');\\n  s.append('line').attr('x1',x(n)).attr('x2',x(n)).attr('y1',Math.max(20,y(L(n)))).attr('y2',352).attr('stroke',warm).attr('stroke-width',2);s.append('circle').attr('cx',x(n)).attr('cy',Math.max(20,y(L(n)))).attr('r',8).attr('fill',warm);\\n  say.text('Baking '+n+' is enough on '+cov+' of 40 days and costs '+L(n).toFixed(1)+' a day. Cheapest: '+(b.length>1?b[0]+' to '+b[b.length-1]:b[0])+' loaves, at '+L(b[0]).toFixed(1)+'. Target: enough on '+(100*u.v/(u.v+o.v)).toFixed(0)+'% of days.');}\\n[q,u,o].forEach(e=>e.i.on('input',draw));go.on('click',()=>{const b=best();q.i.node().value=b[Math.floor(b.length/2)];draw();});draw();\\n"
}
\`\`\`

Suppose a missed sale costs $c_u$ and a leftover costs $c_o$. Bake one more loaf. With probability $F(n)$ demand was already met and you lose $c_o$. Otherwise you save $c_u$. The two balance when

$$F(n) = \\frac{c_u}{c_u + c_o}$$

Here that is $\\frac{3}{4}$: bake enough for 75% of days. The best plan is a **quantile** of demand, and the median is just the case where both costs are equal. This is called the quantile loss or pinball loss. It answers questions like "what delivery time can we promise and keep nine times out of ten?"

### The Loss Is Not the Goal

People often use one number to train and another to judge. Keep them apart:

| Compare | Loss | Metric |
|---|---|---|
| Read by | The training algorithm | People |
| Must be | Smooth enough to follow | Easy to understand |
| Examples | Log loss, squared loss | Accuracy, average miss in minutes |

Look at the two forecasters in the worked example. They have the same log loss. One gets 67% of the labels right. The other gets 100%.

### Choosing One

| Situation | Start with |
|---|---|
| Predicting a number, no strange values | Squared loss |
| Some readings are plainly wrong | Huber or absolute loss |
| Too low is worse than too high, or the reverse | Quantile loss |
| Yes or no, and you need a probability | Log loss |
| Yes or no, and only the decision matters | Hinge or log loss |
| One class is rare but important | Log loss with heavier weights on that class |

### What Can Go Wrong

**Treating real extremes as errors.** If a house really sold for ten million, absolute loss will shrug it off. Find out whether an outlier is a mistake or the most important row you have.

**Adding up medians.** Absolute loss predicts a typical value, not an average. If you need the total of many predictions to come out right, such as next month's sales, use squared loss.

**Measuring what is easy.** A video site that trains on clicks gets titles that attract clicks. The model isn't broken. It is doing exactly what the loss says, so when a model behaves strangely, read the loss before you blame the data.

### Measure the loss in business units

If unused stock costs one unit per item and missed sales cost four, compare predictions using those two rates. A smaller squared error need not reduce the actual cost of running the shop.

## Implementation

### Let the Computer Find Each Best Guess

This searches for the best constant without being told about means or medians:

\`\`\`python
import numpy as np
from scipy.optimize import minimize_scalar

trips = np.array([20, 22, 24, 26, 58])

def huber(e, limit=6):
    small = np.abs(e) <= limit
    return np.where(small, e**2 / 2, limit * (np.abs(e) - limit / 2))

losses = {
    "squared":  lambda e: e**2,
    "absolute": lambda e: np.abs(e),
    "huber":    huber,
}
for name, loss in losses.items():
    best = minimize_scalar(lambda c: loss(trips - c).sum(), bounds=(0, 100), method="bounded")
    print(f"{name:<9} best guess {best.x:.2f}")
print("mean", trips.mean(), " median", np.median(trips))

# Log loss: the best constant probability is the share of "yes"
rain = np.array([1, 1, 0, 1, 0, 1, 1, 0, 1, 1])
log_loss = lambda p: -np.mean(rain * np.log(p) + (1 - rain) * np.log(1 - p))
best = minimize_scalar(log_loss, bounds=(0.001, 0.999), method="bounded")
print("log loss  best probability", round(best.x, 3), " share of rainy days", rain.mean())
\`\`\`

### Same Data, Four Losses

A sensor follows the line $y=5+2x$. Above $x=8$ it occasionally reads zero. Which of the four losses handles those errors best?

\`\`\`python
import numpy as np
from sklearn.linear_model import LinearRegression, HuberRegressor, QuantileRegressor
from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, (200, 1))
y = 5 + 2 * x[:, 0] + rng.normal(0, 1, 200)
spoiled = (x[:, 0] > 8) & (rng.random(200) < 0.5)
y[spoiled] = 0                                  # a sensor that sometimes reads zero
print(spoiled.sum(), "of 200 readings spoiled")

x_new = rng.uniform(0, 10, (1000, 1))
y_new = 5 + 2 * x_new[:, 0] + rng.normal(0, 1, 1000)

models = {
    "squared loss":  LinearRegression(),
    "huber loss":    HuberRegressor(),
    "absolute loss": QuantileRegressor(quantile=0.5, alpha=0),
    "aim high, 90%": QuantileRegressor(quantile=0.9, alpha=0),
}
for name, model in models.items():
    model.fit(x, y)
    guess = model.predict(x_new)
    print(f"{name:<14} y = {model.intercept_:.2f} + {model.coef_[0]:.2f} x"
          f"   typical miss {mean_absolute_error(y_new, guess):.2f}"
          f"   above the truth {np.mean(guess > y_new):.0%}")
\`\`\`

Squared loss drags the line towards the 19 bad readings and gets the slope badly wrong. Huber and absolute loss mostly ignore them.

The last model does what it was asked: it draws a line that sits above most readings, as a cautious planner would want.

## Test Yourself

\`\`\`quiz
{
  "id": "loss-functions-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "Salaries in a company are 30, 32, 35, 40 and 400 (thousands). Which loss leads to a prediction of 35?",
      "options": [
        "Squared loss",
        "Absolute loss",
        "Log loss",
        "None of them"
      ],
      "correctAnswer": 1,
      "explanation": "Absolute loss aims at the median, which is 35. Squared loss would give the mean, 107.4, which nobody earns."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "Why don't we train classifiers by directly minimizing the number of mistakes?",
      "options": [
        "Counting mistakes is too slow",
        "The count is flat almost everywhere, so there is no slope to follow",
        "Mistakes can't be counted during training",
        "It would give negative losses"
      ],
      "correctAnswer": 1,
      "explanation": "A small change in the weights usually changes no prediction, so the slope is zero. Hinge and log loss give a direction to move in."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "Running out of a medicine costs 9 times as much as having one unit left over. How much should a clinic stock?",
      "options": [
        "Enough for the average day",
        "Enough for 50% of days",
        "Enough for 90% of days",
        "As much as possible"
      ],
      "correctAnswer": 2,
      "explanation": "The target is the cost of running out divided by both costs together: 9 / (9 + 1) = 90%."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "An event happens 70% of the time. Which announced probability has the lowest average log loss?",
      "options": [
        "50%",
        "70%",
        "90%",
        "100%"
      ],
      "correctAnswer": 1,
      "explanation": "Log loss is lowest at the true probability. At 100%, the loss would be infinite, because the event sometimes fails to happen."
    },
    {
      "id": "trips-calculation",
      "type": "multiple-choice",
      "question": "Which guess minimizes the mean squared error on these five trips?",
      "options": [
        "24 minutes",
        "58 minutes",
        "30 minutes"
      ],
      "correctAnswer": 2,
      "explanation": "The trip times add to 150. Their mean is 30. Absolute error favors the median of 24."
    }
  ]
}
\`\`\`

## Summary

**Core ideas:**

- A loss turns "how bad is this prediction?" into a number, and training makes it smaller
- Squared loss aims at the mean, absolute loss at the median, and log loss at the true probability
- Huber loss limits how hard one point can pull
- Counting mistakes gives no slope to follow, so classifiers train on hinge or log loss instead
- No theorem tells you which loss to want

**In practice:**

- Ask what each kind of mistake costs before choosing a model
- If too high and too low cost different amounts, aim for a quantile
- Train with a loss and report a metric that people understand

**Where to go next:**

- [Gradient Descent](/topic/gradient-descent-article), for how to make the loss smaller
- [Entropy](/topic/entropy-article), for where log loss gets its meaning
- [Overfitting](/topic/overfitting-article), for what happens when the training loss gets too small

## Glossary

- **Residual**. The observed value minus the prediction.
- **Loss**. The cost assigned to a prediction error.

## References

### The Originals

- Laplace, P.-S. (1774). [Memoir on the Probability of the Causes of Events](https://doi.org/10.1214/ss/1177013621). English translation by S. M. Stigler, *Statistical Science*, 1(3), 364-378, 1986.

- Gauss, C. F. (1821). *Theoria combinationis observationum erroribus minimis obnoxiae*. [English version on Wikisource](https://en.wikisource.org/wiki/Translation:Theoria_combinationis_observationum_erroribus_minimis_obnoxiae). **Start here:** article 6 is one page, and it contains the whole debate.

- Wald, A. (1939). [Contributions to the Theory of Statistical Estimation and Testing Hypotheses](https://doi.org/10.1214/aoms/1177732144). *The Annals of Mathematical Statistics*, 10(4), 299-326.

- Good, I. J. (1952). [Rational Decisions](https://doi.org/10.1111/j.2517-6161.1952.tb00104.x). *Journal of the Royal Statistical Society, Series B*, 14(1), 107-114.

- Huber, P. J. (1964). [Robust Estimation of a Location Parameter](https://doi.org/10.1214/aoms/1177703732). *The Annals of Mathematical Statistics*, 35(1), 73-101.

### What Came After

- Koenker, R., & Bassett, G. (1978). [Regression Quantiles](https://doi.org/10.2307/1913643). *Econometrica*, 46(1), 33-50.

- Cortes, C., & Vapnik, V. (1995). [Support-Vector Networks](https://doi.org/10.1007/BF00994018). *Machine Learning*, 20(3), 273-297.

- Gneiting, T., & Raftery, A. E. (2007). [Strictly Proper Scoring Rules, Prediction, and Estimation (PDF)](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf). *Journal of the American Statistical Association*, 102(477), 359-378. Everything about scores that reward honesty.

- Gneiting, T. (2011). [Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902). *Journal of the American Statistical Association*, 106(494), 746-762. Which loss goes with which kind of answer.

### The History

- Stigler, S. M. (1986). [Laplace's 1774 Memoir on Inverse Probability](https://doi.org/10.1214/ss/1177013620). *Statistical Science*, 1(3), 359-363.

- [Abraham Wald](https://mathshistory.st-andrews.ac.uk/Biographies/Wald/), MacTutor History of Mathematics.

## Related Concepts

[Linear regression](/topic/linear-regression-article) minimizes squared errors. Try [robust regression](/topic/robust-regression-article) to see how a different loss limits the influence of a long delay.
`;export{t as default};
