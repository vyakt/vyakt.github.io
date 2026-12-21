const t=`---
id: entropy-article
title: "Entropy: Measuring Surprise"
heroImage: /images/lessons/entropy.svg
description: A coin always lands heads. Another lands heads half the time. How much do you learn from each flip?
searchDescription: "Compare a fair coin with a predictable one. Calculate surprise in bits and see how Shannon entropy changes as the outcomes become more certain."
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
  - information-theory
  - entropy
timeline:
  - year: 1877
    title: Counting Arrangements
    description: Links the entropy of a gas to probability
    authors:
      - Ludwig Boltzmann
  - year: 1928
    title: Information as a Logarithm
    description: Measures a message by how many others were possible
    authors:
      - Ralph Hartley
  - year: 1948
    title: Entropy of a Message
    description: Extends the measure to unequal chances
    authors:
      - Claude Shannon
    highlight: true
  - year: 1951
    title: KL Divergence
    description: Measures how far apart two distributions are
    authors:
      - Solomon Kullback
      - Richard Leibler
  - year: 1952
    title: Huffman Codes
    description: The best possible code, found for a term paper
    authors:
      - David Huffman
  - year: 1958
    title: Logistic Regression
    description: Trained today with cross-entropy loss
    authors:
      - David Cox
    link: /topic/logistic-regression-article
  - year: 1986
    title: Induction of Decision Trees
    description: Chooses questions by the information they bring
    authors:
      - Ross Quinlan
    link: /topic/tree-based-methods-article
---

# Entropy: Measuring Surprise

## Prerequisites

[Probability](/topic/probability-article)

## Evolution

### 1877: Counting Arrangements

The word comes from physics, where entropy described heat and wasted energy. In 1877 Ludwig Boltzmann connected it to probability by counting. A gas spread through a room can be arranged in vastly more ways than a gas squeezed into one corner, which is why you find it spread out. Entropy grows with the *logarithm* of the number of arrangements. The formula $S = k \\log W$ is carved on his gravestone. [sidenote: Max Planck wrote it in that compact form later. He credited the idea to Boltzmann.]

### 1928: Information as a Logarithm

Ralph Hartley, an engineer working on telegraph systems, wanted to compare how much different systems could carry. The problem was that "information" seemed to depend on who was reading.

His solution was to ignore meaning. What counts is how many messages *could* have been sent:

> "What we have done then is to take as our practical measure of information the logarithm of the number of possible symbol sequences." (Hartley, 1928)

That works when every message is equally likely. Real messages are not. In English, E is everywhere and Z is rare.

### 1948: Entropy of a Message

Claude Shannon filled the gap in "A Mathematical Theory of Communication". He asked what a measure of uncertainty should do, and named three things:

1. It changes smoothly when the probabilities change.
2. With equally likely options, more options mean more uncertainty.
3. If a choice is made in two stages, the uncertainties of the stages add up, weighted by how often each stage is needed.

He proved that only one formula does all three, up to the choice of unit: $-\\sum p_i \\log p_i$. He noticed that it was the formula from statistical mechanics, and kept the name **entropy**. The word **bit** also appears in this paper, suggested to him by J. W. Tukey.

Then he showed what it is good for. Entropy is the limit for compression: no code can use fewer bits per message on average, and good codes come as close as you like.

He estimated that ordinary English is roughly 50% redundant, so about half of what we write is dictated by the structure of the language.

### 1951: KL Divergence

In the same year Solomon Kullback and Richard Leibler studied how much information an observation gives for telling two hypotheses apart. Their measure, now called **KL divergence**, is the cost of believing one distribution when another is true. Mathematics builds it up.

### 1952: Huffman Codes

#### 1951: A Better Code, for a Term Paper

Shannon proved that good codes exist. Finding the *best* one was still open. In 1951 Robert Fano offered his class at MIT a choice between a final exam and a term paper. The paper asked for the most efficient code, and he did not mention that nobody had found it. A student named David Huffman solved it by working backwards: start with the **rarest** messages and join them first.

\`\`\`d3
{
  "width": 760,
  "height": 405,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,W=small?380:720,H=300;const D=[['Uneven',{A:.4,B:.2,C:.15,D:.15,E:.1}],['Halves',{A:.5,B:.25,C:.125,D:.125}],['All equal',{A:.25,B:.25,C:.25,D:.25}]];let k=0,step=0,nodes,order,root0;\\nconst t=row(),bs=D.map((d,i)=>button(t,d[0]).on('click',()=>{k=i;step=0;build();})),s=svg(box,W,H),say=status(),c=row(),go=button(c,'Merge the two rarest',1).on('click',()=>{if(step<order.length)step++;draw();}),re=button(c,'Start over').on('click',()=>{step=0;draw();});\\nfunction build(){bs.forEach((e,i)=>e.style('background',i===k?teal:'transparent').style('color',i===k?'var(--background)':teal).attr('aria-pressed',i===k));let h=Object.entries(D[k][1]).map(([n,p],i)=>({n,p,t:i,d:0}));const L=h.slice();order=[];let id=10;while(h.length>1){h.sort((a,b)=>a.p-b.p||a.d-b.d||b.t-a.t);const [a,b,...r]=h,m={p:a.p+b.p,kids:[b,a],t:id++,d:Math.max(a.d,b.d)+1};order.push(m);h=[...r,m];}root0=h[0];let j=0;const go=(n,code)=>{n.code=code;if(n.kids){n.kids.forEach((q,i)=>go(q,code+i));n.x=d3.mean(n.kids,q=>q.x);}else n.x=(j++ +.5)*W/L.length;};go(root0,'');nodes=L;draw();}\\nfunction draw(){const y=d=>228-(d*(k===2?88:196/root0.d)),done=order.slice(0,step),ready=step===order.length;s.selectAll('*').remove();\\n  done.forEach(m=>m.kids.forEach((q,i)=>{const hot=m===done[done.length-1]&&!ready;s.append('line').attr('x1',m.x).attr('y1',y(m.d)).attr('x2',q.x).attr('y2',y(q.d)).attr('stroke',hot?warm:soft).attr('stroke-width',hot?3:2);if(ready)s.append('text').attr('x',(m.x+q.x)/2+(i?9:-9)).attr('y',(y(m.d)+y(q.d))/2).attr('text-anchor',i?'start':'end').attr('fill',warm).attr('font-weight',700).text(i);}));\\n  [...done,...nodes].forEach(n=>{const r=n.kids?17:20;s.append('circle').attr('cx',n.x).attr('cy',y(n.d)).attr('r',r).attr('fill',n.kids?'var(--background)':teal).attr('stroke',n.kids?soft:teal).attr('stroke-width',2);s.append('text').attr('x',n.x).attr('y',y(n.d)+5).attr('text-anchor','middle').attr('fill',n.kids?ink:'var(--background)').attr('font-weight',n.kids?400:700).style('font-size',n.kids?'12px':'15px').text(n.kids?+(n.p*100).toFixed(1):n.n);});\\n  nodes.forEach(n=>{s.append('text').attr('x',n.x).attr('y',268).attr('text-anchor','middle').attr('fill',soft).text(+(n.p*100).toFixed(1)+'%');if(ready)s.append('text').attr('x',n.x).attr('y',290).attr('text-anchor','middle').attr('fill',warm).attr('font-weight',700).text(n.code);});\\n  const E=d3.sum(nodes,n=>n.p*Math.log2(1/n.p)),A=d3.sum(nodes,n=>n.p*n.code.length);go.property('disabled',ready).style('opacity',ready?.4:1);\\n  say.text(ready?'Done. Average code length '+A.toFixed(2)+' bits, entropy '+E.toFixed(2)+' bits. '+(A-E<.005?'A perfect match, because every chance is a half, a quarter, an eighth and so on.':'No code can beat the entropy. This one comes close.'):step?'The two rarest groups now count as one, with '+(+(done[step-1].p*100).toFixed(1))+'%. Merge again.':'Each circle is a message. Join the two least likely ones first, so they end up deepest.');}\\nstep=1;build();\\n"
}
\`\`\`

Frequent messages get short codes and rare ones get long codes. Read the branches from the top to get each code. No code is the beginning of another, so a stream of bits can be split up without any separators.

Huffman published the method in 1952, and it is still part of common formats such as ZIP and JPEG.

### 1958: Logistic Regression

In logistic regression, maximizing the likelihood of the observed labels gives the same fit as minimizing binary cross-entropy.

### 1986: Induction of Decision Trees

Ross Quinlan used Shannon's measure to grow decision trees. His program ID3 looks at every question it could ask, and picks the one that removes the most uncertainty about the answer.

This is twenty questions again, except that the questions are learned from data.

## Intuition

### Surprise

Rare events surprise us and common ones don't. So the surprise of an event should depend only on its chance $p$: zero for something certain, and growing as the event gets rarer. The right formula turns out to be

$$\\text{surprise} = \\log_2\\frac{1}{p}$$

The unit is the **bit**. One bit is the surprise of a fair coin flip. An event with chance 1/8 carries 3 bits, as much as three coins all landing the way you called them.

\`\`\`d3
{
  "width": 760,
  "height": 360,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,W=small?380:720,H=small?270:310,s=svg(box,W,H),say=status(),c=row(),a=slider(c,'Chance of A (%)',1,100,1,50),b=slider(c,'Chance of B (%)',1,100,1,12),x=d3.scaleLinear([0,1],[46,W-12]),y=d3.scaleLinear([0,7.5],[H-46,12]),I=p=>Math.abs(Math.log2(1/p));\\nfunction draw(){const p=a.v/100,q=b.v/100;a.o.text(a.v);b.o.text(b.v);s.selectAll('*').remove();frame(s,x,y,'chance of the event','surprise (bits)',5,7);const g=clipTo(s,x,y);g.append('path').attr('d',d3.line().x(t=>x(t)).y(t=>y(I(t)))(d3.range(.004,1.001,.004))).attr('fill','none').attr('stroke',ink).attr('stroke-width',2.5);\\n  [['A',p,teal],['B',q,warm]].forEach(([n,t,col],i)=>{s.append('line').attr('x1',x(t)).attr('x2',x(t)).attr('y1',y(0)).attr('y2',y(I(t))).attr('stroke',col).attr('stroke-width',2).attr('stroke-dasharray','5 4');s.append('circle').attr('cx',x(t)).attr('cy',y(I(t))).attr('r',7).attr('fill',col);s.append('text').attr('x',x(t)+(t>.93?-22:12)).attr('y',y(I(t))-8).attr('fill',col).attr('font-weight',700).text(n);});\\n  const f=v=>v.toFixed(2);say.text('A carries '+f(I(p))+' bits and B carries '+f(I(q))+' bits. If they are independent, both happen with chance '+(100*p*q).toPrecision(3)*1+'%, which carries '+f(I(p*q))+' bits. Chances multiply, surprises add.');}\\na.i.on('input',draw);b.i.on('input',draw);draw();\\n"
}
\`\`\`

Why use a logarithm? Two independent events with probabilities of ½ and ¼ occur together with probability ⅛. Their surprises add up to three bits. The logarithm turns that multiplication into addition.

Mathematics shows that no other choice works.

### Entropy Is Average Surprise

You hear tomorrow's weather. How surprised will you be, on average? Weight the surprise of each outcome by how often it happens:

$$H = \\sum_i p_i \\log_2\\frac{1}{p_i}$$

This average is the **entropy**. Try different climates:

\`\`\`d3
{
  "width": 760,
  "height": 385,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,W=small?380:720,H=250,N=['Sun','Cloud','Rain','Snow'],t=row(),s=svg(box,W,H),say=status(),c=row(),S=N.map((n,i)=>slider(c,n,0,10,1,[7,2,1,0][i]));S.forEach(k=>k.i.on('input',draw));\\n[['Desert',[10,0,0,0]],['Mostly sunny',[7,2,1,0]],['Two-way',[5,0,5,0]],['Anything goes',[5,5,5,5]]].forEach(([n,v],i)=>button(t,n,0).on('click',()=>{S.forEach((k,j)=>{k.i.node().value=v[j];});draw();}));\\nfunction draw(){const w=S.map(k=>k.v),T=d3.sum(w);S.forEach((k,i)=>k.o.text(w[i]));s.selectAll('*').remove();if(!T){say.text('Give at least one kind of weather some weight.');return;}\\n  const p=w.map(v=>v/T),Z=d3.scaleLinear([0,2],[0,W]),h=d3.sum(p,v=>v?v*Math.log2(1/v):0),b=W/4,y=d3.scaleLinear([0,1],[160,22]);\\n  p.forEach((v,i)=>{s.append('rect').attr('x',b*i+b*.16).attr('width',b*.68).attr('y',y(v)).attr('height',160-y(v)).attr('fill',teal).attr('fill-opacity',.75);s.append('text').attr('x',b*(i+.5)).attr('y',y(v)-6).attr('text-anchor','middle').attr('fill',ink).attr('font-weight',600).text((v*100).toFixed(0)+'%');s.append('text').attr('x',b*(i+.5)).attr('y',178).attr('text-anchor','middle').attr('fill',soft).text(N[i]);});\\n  s.append('line').attr('x1',0).attr('x2',W).attr('y1',160).attr('y2',160).attr('stroke',soft);\\n  s.append('rect').attr('x',0).attr('y',196).attr('width',W).attr('height',20).attr('rx',4).attr('fill',rule);s.append('rect').attr('x',0).attr('y',196).attr('width',Z(h)).attr('height',20).attr('rx',4).attr('fill',warm);\\n  [['0 bits: certain',0,'start'],['1 bit',1,'middle'],['2 bits: no idea',2,'end']].forEach(([l,v,q])=>s.append('text').attr('x',Z(v)).attr('y',236).attr('text-anchor',q).attr('fill',soft).text(l));\\n  say.text('Entropy '+Math.abs(h).toFixed(2)+' bits. '+(h<.005?'You already know the answer, so the forecast tells you nothing.':h>1.995?'All four are equally likely: two yes-or-no questions are needed to pin it down.':'On average, the forecast tells you as much as '+h.toFixed(2)+' fair coin flips.'));}\\ndraw();\\n"
}
\`\`\`

Entropy is high when anything could happen and zero when you already know. It measures the uncertainty you have *before* the answer arrives, which is the same as the information you gain when it does.

### Twenty Questions

There is a very practical way to read that number. Suppose a friend picks one of eight animals, all equally likely. Good yes-or-no questions cut the options in half each time: 8, 4, 2, 1.

You need 3 questions, and the entropy is $\\log_2 8 = 3$ bits.

When some animals are more likely than others, you should ask about the likely ones first, and you need fewer questions on average. **Entropy is the lower limit**: no strategy can average fewer yes-or-no questions than that.

## Mathematics

\`\`\`learninglab
{
  "kind": "entropy"
}
\`\`\`

### Read the graph

With five yes votes and five no votes, each answer has a probability of one half. Either answer gives you one bit of information.

When all ten votes are yes, you know the answer in advance. The next vote gives you zero bits under that model. Entropy averages the information over the possible answers.

### Why It Must Be a Logarithm

We want a function $I(p)$ for the surprise of an event with probability $p$. Ask for three things:

- A certain event is no surprise: $I(1) = 0$.
- Rarer events are more surprising, and small changes in $p$ make small changes in $I$.
- Surprises of independent events add: $I(p\\,q) = I(p) + I(q)$.

Apply the third rule repeatedly and you get $I(p^n) = n\\,I(p)$. It also works for roots: since $p = (p^{1/n})^n$, we have $I(p^{1/n}) = \\frac{1}{n} I(p)$. Put both together, and for every fraction $r$,

$$I(p^r) = r\\,I(p)$$

Because $I$ has no jumps, this holds for every positive $r$, not only fractions. Now write any probability as a power of one half, $p = \\left(\\tfrac{1}{2}\\right)^r$, which means $r = \\log_2\\frac{1}{p}$. Then

$$I(p) = r\\,I\\!\\left(\\tfrac{1}{2}\\right) = \\log_2\\frac{1}{p} \\cdot I\\!\\left(\\tfrac{1}{2}\\right)$$

The only freedom left is the unit. Say that a fair coin flip carries 1 bit, and you are done:

$$\\boxed{\\,I(p) = \\log_2\\frac{1}{p} = -\\log_2 p\\,}$$

### Entropy

The entropy of a distribution $p$ is its expected surprise:

$$H(p) = -\\sum_i p_i \\log_2 p_i$$

Outcomes with $p_i = 0$ contribute nothing, since $p\\log p$ goes to 0 as $p$ does. For a yes-or-no question with chance $p$ this becomes

$$H(p) = -p\\log_2 p - (1-p)\\log_2(1-p)$$

which is 0 at both ends and reaches 1 bit at $p = \\tfrac{1}{2}$.

### Cross-Entropy: The Price of a Wrong Belief

Suppose you forecast a chance of rain $q$. The actual chance is $p$. Your forecast determines the loss on a rainy day. The actual chance determines how often you pay it.

$$H(p, q) = -\\sum_i p_i \\log_2 q_i$$

This is the **cross-entropy**. Move your forecast and try to bring the orange bar down to nothing:

\`\`\`d3
{
  "width": 760,
  "height": 385,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,W=small?380:720,H=small?290:340,s=svg(box,W,H),say=status(),c=row(),a=slider(c,'True chance of rain p',0,1,.05,.7),b=slider(c,'Your forecast q',.01,.99,.01,.2),x=d3.scaleLinear([0,1],[46,W-12]),y=d3.scaleLinear([0,4],[H-46,12]),L=(p,v)=>p?p*Math.log2(1/v):0,X=(p,q)=>L(p,q)+L(1-p,1-q);\\nfunction draw(){const p=Math.round(a.v*100)/100,q=b.v,h=X(p,p),v=X(p,q);a.o.text(p.toFixed(2));b.o.text(q.toFixed(2));s.selectAll('*').remove();frame(s,x,y,'your forecast q','average surprise (bits)',5,4);const g=clipTo(s,x,y);\\n  g.append('rect').attr('x',46).attr('width',W-58).attr('y',y(h)).attr('height',y(0)-y(h)).attr('fill',teal).attr('fill-opacity',.18);g.append('line').attr('x1',46).attr('x2',W-12).attr('y1',y(h)).attr('y2',y(h)).attr('stroke',teal).attr('stroke-width',2);s.append('text').attr('x',W-16).attr('y',h>.35?y(h)+18:y(h)-8).attr('text-anchor','end').attr('fill',teal).text('entropy of the weather');\\n  g.append('path').attr('d',d3.line().x(t=>x(t)).y(t=>y(X(p,t)))(d3.range(.003,.998,.002))).attr('fill','none').attr('stroke',ink).attr('stroke-width',2.5);\\n  g.append('line').attr('x1',x(q)).attr('x2',x(q)).attr('y1',y(h)).attr('y2',y(v)).attr('stroke',warm).attr('stroke-width',5);g.append('circle').attr('cx',x(q)).attr('cy',y(v)).attr('r',7).attr('fill',warm);\\n  say.text('Cross-entropy '+v.toFixed(2)+' = entropy '+Math.abs(h).toFixed(2)+' + extra cost '+Math.abs(v-h).toFixed(2)+'. '+(v>4?'You are off the top of the chart: being sure and wrong is very expensive.':Math.abs(q-p)<.006?'Your belief matches the world, so there is no extra cost.':'The orange bar is the price of the wrong belief.'));}\\na.i.on('input',draw);b.i.on('input',draw);draw();\\n"
}
\`\`\`

Nothing you believe can push the average surprise below the entropy of the weather itself. And the curve rises without limit at the far ends, because being certain and wrong is infinitely surprising.

### KL Divergence, and Why It Is Never Negative

The orange bar is the extra cost, cross-entropy minus entropy:

$$D(p \\,\\|\\, q) = H(p, q) - H(p) = \\sum_i p_i \\log_2\\frac{p_i}{q_i}$$

This is the KL divergence. It is never negative, and it is zero only when $q = p$. The proof needs one fact about the natural logarithm: the curve $\\ln x$ lies below the line $x - 1$, and touches it only at $x = 1$. [sidenote: To see this, look at f(x) = x − 1 − ln x. Its slope, 1 − 1/x, is negative before 1 and positive after it, so the lowest point is f(1) = 0.]

Use it with $x = q_i / p_i$, adding up over the outcomes with $p_i > 0$:

$$-\\sum_i p_i \\ln\\frac{p_i}{q_i} = \\sum_i p_i \\ln\\frac{q_i}{p_i} \\leq \\sum_i p_i\\left(\\frac{q_i}{p_i} - 1\\right)$$

The right side is $\\sum q_i - \\sum p_i$, which is at most $1 - 1 = 0$. So $D \\geq 0$. Switching from natural logs to bits only multiplies everything by a positive constant. $\\blacksquare$

Two results follow immediately:

- **Equal chances are the most uncertain.** Take $q_i = 1/n$. Then $D = \\log_2 n - H(p) \\geq 0$, so $H(p) \\leq \\log_2 n$.
- **No code beats the entropy.** A code word of length $\\ell$ uses up a share $2^{-\\ell}$ of the branches in the code tree, so the shares add up to at most 1. Treat them as beliefs $q_i = 2^{-\\ell_i}$. The average length is then $\\sum p_i \\ell_i = H(p,q) \\geq H(p)$. [sidenote: The proof above still works when the beliefs add up to less than 1, which is the case for codes that waste some branches.]

### Cross-Entropy as a Loss

A classifier looks at example $i$ and gives a probability to each class. The truth is simply the correct class, with probability 1.

Every other term in the cross-entropy disappears, and what remains is the surprise at the right answer. Averaged over $m$ examples:

$$\\mathcal{L} = -\\frac{1}{m}\\sum_{i=1}^{m} \\ln \\hat{y}_{i,\\,\\text{correct}}$$

For two classes, with $y_i$ equal to 0 or 1 and $\\hat{y}_i$ the predicted chance of 1, this is the familiar **log loss**:

$$\\mathcal{L} = -\\frac{1}{m}\\sum_{i=1}^{m}\\Big[y_i\\ln\\hat{y}_i + (1-y_i)\\ln(1-\\hat{y}_i)\\Big]$$

It is also the negative log-likelihood of the data, divided by $m$. So making a classifier less surprised and finding the [most likely](/topic/probability-article) model are the same thing. [Logistic regression](/topic/logistic-regression-article) is trained exactly this way.

### Information Gain

Let $S$ be a group of examples with mixed labels, so its entropy is above zero. Ask a question that splits $S$ into smaller groups $S_1, \\dots, S_k$. The **information gain** is the drop in average entropy:

$$\\text{gain} = H(S) - \\sum_{j=1}^{k}\\frac{|S_j|}{|S|}\\,H(S_j)$$

Here is Quinlan's own example from 1986: fourteen Saturday mornings, each marked as suitable or not for some activity. Which question tells you the most?

\`\`\`d3
{
  "width": 760,
  "height": 305,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,W=small?380:720,H=240,R=\`sunny hot high false N|sunny hot high true N|overcast hot high false P|rain mild high false P|rain cool normal false P|rain cool normal true N|overcast cool normal true P|sunny mild high false N|sunny cool normal false P|rain mild normal false P|sunny mild normal true P|overcast mild high true P|overcast hot normal false P|rain mild high true N\`.split('|').map(r=>r.split(' ')),A=['Outlook','Temperature','Humidity','Windy'],h=v=>{const p=v.filter(r=>r[4]==='P').length/v.length;return p===0||p===1?0:-p*Math.log2(p)-(1-p)*Math.log2(1-p);};let k=-1;\\nconst t=row(),bs=['No question',...A].map((n,i)=>button(t,n).on('click',()=>{k=i-1;draw();})),s=svg(box,W,H),say=status();\\nfunction draw(){bs.forEach((e,i)=>e.style('background',i===k+1?teal:'transparent').style('color',i===k+1?'var(--background)':teal).attr('aria-pressed',i===k+1));const G=k<0?[['All 14 mornings',R]]:d3.groups(R,r=>r[k]),b=W/G.length,H0=h(R),E=d3.sum(G,g=>g[1].length/14*h(g[1])),name={true:'windy',false:'calm'};s.selectAll('*').remove();\\n  G.forEach(([n,v],i)=>{const q=[...v].sort((x,y)=>x[4]<y[4]?1:-1),cx=b*(i+.5),cols=k<0?7:4,z=k<0&&!small?32:small?24:30,w=Math.min(cols,q.length)*z;s.append('text').attr('x',cx).attr('y',20).attr('text-anchor','middle').attr('fill',ink).attr('font-weight',600).text(name[n]||n);\\n    q.forEach((r,j)=>s.append('rect').attr('x',cx-w/2+(j%cols)*z+2).attr('y',36+Math.floor(j/cols)*z).attr('width',z-5).attr('height',z-5).attr('rx',4).attr('fill',r[4]==='P'?teal:'none').attr('stroke',r[4]==='P'?teal:warm).attr('stroke-width',2.5));\\n    const e=h(v),bw=Math.min(130,b*.8);s.append('rect').attr('x',cx-bw/2).attr('y',150).attr('width',bw).attr('height',14).attr('rx',3).attr('fill',rule);s.append('rect').attr('x',cx-bw/2).attr('y',150).attr('width',bw*e).attr('height',14).attr('rx',3).attr('fill',warm);s.append('text').attr('x',cx).attr('y',184).attr('text-anchor','middle').attr('fill',soft).text(e.toFixed(3)+' bits');s.append('text').attr('x',cx).attr('y',202).attr('text-anchor','middle').attr('fill',soft).text(v.length+' of 14');});\\n  s.append('rect').attr('x',small?40:220).attr('y',217).attr('width',13).attr('height',13).attr('rx',3).attr('fill',teal);s.append('text').attr('x',small?60:240).attr('y',229).attr('fill',ink).text('yes');s.append('rect').attr('x',small?200:380).attr('y',218).attr('width',12).attr('height',12).attr('rx',3).attr('fill','none').attr('stroke',warm).attr('stroke-width',2.5);s.append('text').attr('x',small?220:400).attr('y',229).attr('fill',ink).text('no');\\n  say.text(k<0?'Nine yes, five no: entropy 0.940 bits. Pick a question and see how much of that it removes.':'Average entropy left: '+E.toFixed(3)+' bits. Information gain: '+H0.toFixed(3)+' − '+E.toFixed(3)+' ≈ '+(H0-E).toFixed(3)+' bits.'+(k===0?' The best of the four.':''));}\\ndraw();\\n"
}
\`\`\`

Outlook wins, largely because every overcast morning is a yes. It becomes the first question in the tree, and the same step is repeated inside each group.

### Work it out by hand

Two of the splits from Quinlan's data, by hand. Nine mornings are yes and five are no.

**Step 1: entropy before asking.**

$$H = -\\tfrac{9}{14}\\log_2\\tfrac{9}{14} - \\tfrac{5}{14}\\log_2\\tfrac{5}{14} = 0.940$$

**Step 2: split by outlook.**

| Outlook | Yes | No | Entropy |
|---|---|---|---|
| Sunny | 2 | 3 | 0.971 |
| Overcast | 4 | 0 | 0 |
| Rain | 3 | 2 | 0.971 |

**Step 3: average the groups, weighted by size.**

$$\\tfrac{5}{14}(0.971) + \\tfrac{4}{14}(0) + \\tfrac{5}{14}(0.971) = 0.694$$

**Step 4: the gain.**

With four decimals, to avoid rounding twice: [sidenote: Quinlan's paper prints 0.246, because he subtracted rounded values.]

$$0.9403 - 0.6935 = 0.247$$

**Step 5: split by wind instead.** The 8 calm mornings have 6 yes and 2 no, with entropy 0.811. The 6 windy ones are split 3 and 3, with entropy 1.

$$\\tfrac{8}{14}(0.811) + \\tfrac{6}{14}(1) = 0.892$$

$$0.940 - 0.892 = 0.048$$

**Step 6: compare.** Outlook removes about five times as much uncertainty as wind, so the tree asks about outlook first.

**Step 7.** Every overcast day has the same answer. The sunny and rainy groups each have 0.971 bits of entropy. That’s higher than the original 0.940. The weighted average across all three groups still falls.

### How much information did a split add?

A parent contains eight points, evenly divided between two classes. Its entropy is one bit. A split leaves two pure points on the left and two positives among six points on the right.

The left entropy is zero. The right entropy is about 0.918 bits. Weighting by the number of rows gives 0.75 × 0.918 = 0.689 bits of remaining uncertainty.

The gain is 1 − 0.689 = 0.311 bits. Averaging the two entropies equally would make the tiny pure branch look more useful than it is.

## In Practice

### Gini or Entropy?

A [decision tree](/topic/tree-based-methods-article) needs a score for how mixed a group is. Many tools, including scikit-learn, use **Gini impurity** by default. It is the chance that two random picks from the group have different labels:

$$G = 1 - \\sum_i p_i^2$$

The two are closer than their formulas suggest. Gini is doubled here so that the peaks line up:

\`\`\`d3
{
  "width": 760,
  "height": 370,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,W=small?380:720,H=small?280:320,s=svg(box,W,H),say=status(),c=row(),a=slider(c,'Share of \\"yes\\" p',0,1,.01,.2),x=d3.scaleLinear([0,1],[46,W-12]),y=d3.scaleLinear([0,1.08],[H-46,12]),E=p=>p<=0||p>=1?0:-p*Math.log2(p)-(1-p)*Math.log2(1-p),G=p=>2*p*(1-p),M=p=>Math.min(p,1-p),F=[['entropy',E,teal,null],['Gini × 2',p=>2*G(p),warm,null],['error rate × 2',p=>2*M(p),soft,'5 4']];\\nfunction draw(){const p=a.v;a.o.text(p.toFixed(2));s.selectAll('*').remove();frame(s,x,y,'share of \\"yes\\" in the group','impurity',5,5);const R=d3.range(0,1.001,.01);F.forEach(([n,f,col,da],i)=>{s.append('path').attr('d',d3.line().x(t=>x(t)).y(t=>y(f(t)))(R)).attr('fill','none').attr('stroke',col).attr('stroke-width',3).attr('stroke-dasharray',da);s.append('circle').attr('cx',x(p)).attr('cy',y(f(p))).attr('r',6).attr('fill',col);s.append('line').attr('x1',x(.39)).attr('x2',x(.39)+26).attr('y1',y(.36)+i*20-5).attr('y2',y(.36)+i*20-5).attr('stroke',col).attr('stroke-width',3).attr('stroke-dasharray',da);s.append('text').attr('x',x(.39)+34).attr('y',y(.36)+i*20).attr('fill',ink).text(n);});\\n  say.text('Entropy '+E(p).toFixed(3)+' bits, Gini '+G(p).toFixed(3)+', error rate '+M(p).toFixed(3)+'. All three are zero for a pure group and highest at an even mix.');}\\na.i.on('input',draw);draw();\\n"
}
\`\`\`

In practice they usually lead to similar trees. Gini avoids a logarithm, so it is a little faster. Entropy punishes small impurities slightly more.

The dashed line shows why plain error rate is a poor choice for growing trees. Take 80 examples, half of each class, and two possible questions:

| Question | Groups (yes, no) | Error rate | Gini | Entropy |
|---|---|---|---|---|
| First | (30, 10) and (10, 30) | 0.25 | 0.375 | 0.811 |
| Second | (20, 40) and (20, 0) | 0.25 | 0.333 | 0.689 |

The error rate sees a tie. Gini and entropy both prefer the second question, because it produces a group that is completely pure and needs no more work. The curved shape is what rewards this.

### Confident and Wrong

[Log loss](/topic/loss-functions-article) grows slowly at first and then very fast. This is the cost of one example, in natural units:

| Chance given to the right answer | Log loss |
|---|---|
| 0.9 | 0.11 |
| 0.5 | 0.69 |
| 0.1 | 2.30 |
| 0.01 | 4.61 |
| 0.001 | 6.91 |
| 0 | infinite |

One mislabeled example can dominate the average if the model is very sure of itself. Libraries avoid infinity by keeping predictions slightly away from 0 and 1.

### Things That Trip People Up

| Trap | What to remember |
|---|---|
| Bits or nats | Base 2 gives bits. The natural log gives nats. One nat is 1.443 bits. Machine learning mostly uses nats |
| KL is not a distance | Swapping the two distributions changes the answer |
| Information is not meaning | Random noise has the highest entropy of all, and nothing to say |
| Questions with many answers | An ID number splits the data perfectly and predicts nothing. Quinlan's gain ratio corrects for this |
| Continuous variables | The formula with an integral can be negative, so it does not count questions any more |

For the second row: if the truth is a fair coin and you believe 90% heads, the cost is 0.74 bits. If the truth is 90% heads and you believe it is fair, the cost is 0.53 bits.

### Reading the Loss of a Language Model

A language model is a classifier over the next word, so its loss is a cross-entropy. People often report $e^{\\text{loss}}$, called **perplexity**. A perplexity of 20 means the model is, on average, as unsure as if it were choosing between 20 equally likely words.

### Watch a high-cardinality column

An identifier can separate every training row into a pure group. That gives impressive information gain and no rule for a new identifier. Require enough observations per group and measure gain on data the split never saw.

## Implementation

### Entropy, Cross-Entropy and Huffman Codes

The definitions in a few lines, then Huffman's method checked against Shannon's limit:

\`\`\`python
import heapq
import numpy as np

def entropy(p):
    p = np.array(p, dtype=float)
    p = p[p > 0]
    return float(np.sum(p * np.log2(1 / p)))

def cross_entropy(p, q):
    p, q = np.array(p, dtype=float), np.array(q, dtype=float)
    used = p > 0
    return float(-np.sum(p[used] * np.log2(q[used])))

rain, forecast = [0.7, 0.3], [0.2, 0.8]
print("entropy:      ", round(entropy(rain), 3))
print("cross-entropy:", round(cross_entropy(rain, forecast), 3))
print("KL divergence:", round(cross_entropy(rain, forecast) - entropy(rain), 3))

def huffman(freq):
    # Each heap item: (probability, tie-breaker, {symbol: code so far})
    heap = [(p, i, {s: ""}) for i, (s, p) in enumerate(freq.items())]
    heapq.heapify(heap)
    count = len(heap)
    while len(heap) > 1:
        p1, _, rare = heapq.heappop(heap)
        p2, _, next_rare = heapq.heappop(heap)
        merged = {s: "0" + c for s, c in next_rare.items()}
        merged.update({s: "1" + c for s, c in rare.items()})
        heapq.heappush(heap, (p1 + p2, count, merged))
        count += 1
    return heap[0][2]

freq = {"A": 0.40, "B": 0.20, "C": 0.15, "D": 0.15, "E": 0.10}
code = huffman(freq)
print("\\ncodes:", dict(sorted(code.items())))
print("average length:", round(sum(freq[s] * len(c) for s, c in code.items()), 3))
print("entropy limit: ", round(entropy(list(freq.values())), 3))
\`\`\`

The codes may differ from the picture, because ties can be broken either way. The average length is the same.

### Growing a Tree by Information Gain

Quinlan's table, then a comparison of entropy and Gini on real data:

\`\`\`python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

rows = """sunny hot high calm no
sunny hot high windy no
overcast hot high calm yes
rain mild high calm yes
rain cool normal calm yes
rain cool normal windy no
overcast cool normal windy yes
sunny mild high calm no
sunny cool normal calm yes
rain mild normal calm yes
sunny mild normal windy yes
overcast mild high windy yes
overcast hot normal calm yes
rain mild high windy no"""
data = np.array([r.split() for r in rows.split("\\n")])
X, y = data[:, :4], data[:, 4]

def entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return np.sum(p * np.log2(1 / p))

def gain(column, labels):
    left = sum(np.mean(column == v) * entropy(labels[column == v]) for v in np.unique(column))
    return entropy(labels) - left

for j, name in enumerate(["outlook", "temperature", "humidity", "wind"]):
    print(f"{name:12s} gain = {gain(X[:, j], y):.3f}")

# Does the choice of measure matter? 569 tumors, 30 measurements each
A, b = load_breast_cancer(return_X_y=True)
print()
for measure in ["gini", "entropy"]:
    tree = DecisionTreeClassifier(criterion=measure, max_depth=4, random_state=0)
    print(f"{measure:8s} accuracy = {cross_val_score(tree, A, b, cv=10).mean():.3f}")
\`\`\`

The gains match Quinlan's, up to rounding. On the real data the two measures finish close together.

## Test Yourself

\`\`\`quiz
{
  "id": "entropy-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "Why is surprise measured with a logarithm?",
      "options": [
        "Logarithms keep the numbers small",
        "Chances of independent events multiply, and we want their surprises to add",
        "It makes rare events less important",
        "Computers work in base 2"
      ],
      "correctAnswer": 1,
      "explanation": "Asking for additive surprise, with no jumps, leaves only the logarithm. The base just sets the unit."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "Which source of weather has the highest entropy?",
      "options": [
        "Always sunny",
        "Sun 70%, cloud 20%, rain 10%",
        "Sun 50%, rain 50%",
        "Sun, cloud, rain and snow at 25% each"
      ],
      "correctAnswer": 3,
      "explanation": "Equal chances are the most uncertain, and more options add more. The entropies are 0, 1.16, 1 and 2 bits."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "The cross-entropy of your forecasts equals the entropy of the weather. What does that tell you?",
      "options": [
        "Your forecasts are always right",
        "Your beliefs match the true probabilities",
        "The weather is certain",
        "You made a mistake, since this is impossible"
      ],
      "correctAnswer": 1,
      "explanation": "The gap between the two is the KL divergence, and it is zero only when your beliefs are exactly right. You will still be surprised sometimes, because the weather itself is uncertain."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "A tree may split on a customer ID that is different for every row. What does information gain say about it?",
      "options": [
        "The gain is zero",
        "The gain is the highest possible, although the split is useless",
        "The gain is negative",
        "The gain cannot be computed"
      ],
      "correctAnswer": 1,
      "explanation": "Every group has one example, so every group is pure. The split memorizes the data and says nothing about new rows. Quinlan introduced the gain ratio to correct for this."
    },
    {
      "id": "entropy-calculation",
      "type": "multiple-choice",
      "question": "Which split gives the same entropy as eight yes and two no votes?",
      "options": [
        "Five yes and five no",
        "Two yes and eight no",
        "Ten yes and zero no"
      ],
      "correctAnswer": 1,
      "explanation": "Swapping the names of the outcomes leaves the probabilities and their contributions unchanged."
    }
  ]
}
\`\`\`

## Summary

**Core ideas:**

- The surprise of an event is $\\log_2(1/p)$, the only choice for which independent surprises add
- Entropy is the average surprise, and the least number of yes-or-no questions needed on average
- Cross-entropy is your average surprise when your beliefs are $q$ and the world is $p$
- KL divergence is the difference. It is never negative, and zero only when your beliefs are right

**In practice:**

- Log loss is cross-entropy, so training a classifier means making it less surprised by the truth
- Being confident and wrong is very costly
- Gini and entropy give similar trees, and both beat plain error rate for choosing splits

**Where to go next:**

- [Logistic Regression](/topic/logistic-regression-article), the simplest model trained with cross-entropy
- [Tree-Based Methods](/topic/tree-based-methods-article), to see splits turned into a full model
- [Probability](/topic/probability-article), for likelihood and the rules used here

## Glossary

- **Bit**. The information in one equally likely binary choice.
- **Entropy**. The average information in an outcome.

## References

### The Originals

- Shannon, C. E. (1948). [A Mathematical Theory of Communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x). *Bell System Technical Journal*, 27(3), 379-423. [Free copy (PDF)](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf). **Start here:** the first ten pages are very readable. Section 6 derives entropy.

- Hartley, R. V. L. (1928). [Transmission of Information](https://doi.org/10.1002/j.1538-7305.1928.tb01236.x). *Bell System Technical Journal*, 7(3), 535-563.

- Kullback, S., & Leibler, R. A. (1951). [On Information and Sufficiency](https://doi.org/10.1214/aoms/1177729694). *The Annals of Mathematical Statistics*, 22(1), 79-86.

- Huffman, D. A. (1952). [A Method for the Construction of Minimum-Redundancy Codes](https://doi.org/10.1109/JRPROC.1952.273898). *Proceedings of the IRE*, 40(9), 1098-1101. Four pages.

- Quinlan, J. R. (1986). [Induction of Decision Trees](https://doi.org/10.1007/BF00116251). *Machine Learning*, 1(1), 81-106. The source of the fourteen mornings.

### Going Further

- Jaynes, E. T. (1957). [Information Theory and Statistical Mechanics](https://doi.org/10.1103/PhysRev.106.620). *Physical Review*, 106(4), 620-630. Joins Shannon's entropy back to physics.

- Raileanu, L. E., & Stoffel, K. (2004). [Theoretical Comparison between the Gini Index and Information Gain Criteria](https://doi.org/10.1023/B:AMAI.0000018580.96245.c6). *Annals of Mathematics and Artificial Intelligence*, 41(1), 77-93.

### The History

- Uffink, J. [Boltzmann's Work in Statistical Physics](https://plato.stanford.edu/entries/statphys-Boltzmann/). *Stanford Encyclopedia of Philosophy*.

- The story of the term paper is told in [this teaching project on Huffman coding (PDF)](https://www.cs.nmsu.edu/historical-projects/Projects/18920140825Huffman.pdf) from New Mexico State University.

## Related Concepts

A [decision tree](/topic/tree-based-methods-article) can choose a split by the entropy it removes. [Loss functions](/topic/loss-functions-article) show what a confident mistake costs a predictor.
`;export{t as default};
