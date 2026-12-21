const t=`---
id: probability-article
title: "Probability: Putting Numbers on What You Don't Know"
heroImage: /images/lessons/bayes.svg
description: A screening test comes back positive. How often is a positive result a false alarm? Start by counting people.
searchDescription: "Count true and false positives among 1,000 people. Learn how the base rate changes the probability that a positive screening result is correct."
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
  - probability
  - mathematics
timeline:
  - year: 1654
    title: The Interrupted Game
    description: Letters on how to split the stakes fairly
    authors:
      - Blaise Pascal
      - Pierre de Fermat
    highlight: true
  - year: 1713
    title: The Law of Large Numbers
    description: Proves that more observations bring you closer to the truth
    authors:
      - Jacob Bernoulli
  - year: 1733
    title: The Bell Curve
    description: Finds the shape hidden in many coin flips
    authors:
      - Abraham de Moivre
  - year: 1763
    title: Reasoning Backwards
    description: From what happened to what caused it
    authors:
      - Thomas Bayes
  - year: 1812
    title: Analytic Theory of Probability
    description: Gathers the methods into one theory
    authors:
      - Pierre-Simon Laplace
  - year: 1922
    title: Maximum Likelihood
    description: Choose the explanation that makes the data most probable
    authors:
      - R. A. Fisher
  - year: 1933
    title: The Axioms
    description: Three rules that everything else follows from
    authors:
      - Andrey Kolmogorov
  - year: 1948
    title: Entropy
    description: Turns probability into a measure of information
    authors:
      - Claude Shannon
    link: /topic/entropy-article
---

# Probability: Putting Numbers on What You Don't Know

## Prerequisites

[Learning from Examples](/topic/learning-from-examples-article)

## Evolution

### 1654: The Interrupted Game

Two players each put 32 pistoles (gold coins) on a game. The first to win three rounds takes all 64. They have to stop early, with one player ahead by 2 to 1. How should they split the money?

The question reached Blaise Pascal through a gambler, the Chevalier de Méré. Pascal and Pierre de Fermat solved it in a series of letters, in two different ways. The trick they share is to ignore the past and look at **every way the game could still end**.

\`\`\`d3
{
  "width": 760,
  "height": 205,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,W=small?380:720,T=3,s=svg(box,W,250),say=status(),c=row(),a=slider(c,'Your points',0,2,1,2),b=slider(c,\\"Opponent's points\\",0,2,1,1);\\nfunction draw(){const x=T-a.v,y=T-b.v,k=x+y-1,all=d3.range(2**k).map(i=>d3.range(k).map(j=>(i>>(k-1-j))&1?0:1));a.o.text(a.v);b.o.text(b.v);s.selectAll('*').remove();\\n  const win=q=>d3.sum(q)>=x,won=all.filter(win).length,share=64*won/all.length,cols=small?4:8,cw=W/cols,r=small?6:7,gap=r*2.5,Y=40+Math.ceil(all.length/cols)*32;s.attr('viewBox','0 0 '+W+' '+(Y+62));\\n  s.append('text').attr('x',0).attr('y',16).attr('fill',ink).text('Every way the next '+(k===1?'round':k+' rounds')+' could go');\\n  all.forEach((q,i)=>{const g=s.append('g').attr('transform','translate('+((i%cols)*cw)+','+(28+Math.floor(i/cols)*32)+')'),w=win(q);g.append('rect').attr('width',k*gap+8).attr('height',26).attr('rx',5).attr('fill',w?teal:warm).attr('fill-opacity',.14).attr('stroke',w?teal:warm);q.forEach((v,j)=>g.append('circle').attr('cx',4+gap*(j+.5)).attr('cy',13).attr('r',r-1).attr('fill',v?teal:'none').attr('stroke',v?teal:warm).attr('stroke-width',2));});\\n  const z=d3.scaleLinear([0,64],[0,W]);s.append('rect').attr('y',Y).attr('height',34).attr('width',z(share)).attr('fill',teal);s.append('rect').attr('y',Y).attr('x',z(share)).attr('height',34).attr('width',W-z(share)).attr('fill',warm);\\n  s.append('text').attr('x',0).attr('y',Y+56).attr('fill',teal).attr('font-weight',700).text('You: '+share);s.append('text').attr('x',W).attr('y',Y+56).attr('text-anchor','end').attr('fill',warm).attr('font-weight',700).text('Opponent: '+(64-share));\\n  say.text('You would win in '+won+' of the '+all.length+' equally likely endings, so your fair share of the 64 pistoles is '+share+'.');}\\na.i.on('input',draw);b.i.on('input',draw);draw();\\n"
}
\`\`\`

This is Fermat's way: list all the endings, including rounds that would no longer matter, and count. [sidenote: Playing on after someone has already won looks odd, but it makes every listed ending equally likely. Without it you would be counting endings of different probability as if they were the same.]

Pascal worked backwards instead. At 2 to 1, the leader reasons like this:

> "I am sure of 32 pistoles, for even a loss gives them to me. As for the 32 others, perhaps I will have them and perhaps you will have them, the risk is equal." (Pascal to Fermat, 29 July 1654)

So the leader takes 32 plus half of the rest: 48. Today we call this number an **expected value**.

### 1713: The Law of Large Numbers

With dice you can count the cases. With diseases or the weather you cannot, so you have to estimate from observations.

Jacob Bernoulli noted that "even the most stupid person" feels that more observations bring you closer to the truth.

His question was whether this could be *proved*, or whether certainty gets stuck at some level that no amount of data can pass.

His example was an urn with 3,000 white and 2,000 black pebbles. You draw one, note the color, put it back, and repeat. Does the share of white settle near 60%?

\`\`\`d3
{
  "width": 760,
  "height": 410,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,W=small?380:720,H=small?300:360,MAX=25550,s=svg(box,W,H),x=d3.scaleLog([1,MAX],[46,W-14]),y=d3.scaleLinear([.3,.9],[H-46,14]),say=status(),c=row(),go=button(c,'Draw 10 more',1),go2=button(c,'Draw 1,000 more'),all=button(c,'Draw 25,550'),re=button(c,'New urn run');let runs,n;\\nfunction reset(){runs=d3.range(5).map(()=>({k:0,pts:[]}));n=0;more(30);}\\nfunction more(t){const end=Math.min(MAX,n+t);runs.forEach(r=>{for(let i=n+1;i<=end;i++){r.k+=Math.random()<.6;if(i<60||i===end||Math.floor(Math.log(i)*60)>Math.floor(Math.log(i-1)*60))r.pts.push([i,r.k/i]);}});n=end;draw();}\\nfunction draw(){s.selectAll('*').remove();\\n  s.append('rect').attr('x',46).attr('width',W-60).attr('y',y(.62)).attr('height',y(.58)-y(.62)).attr('fill',teal).attr('fill-opacity',.2);\\n  s.append('g').attr('transform','translate(0,'+(H-46)+')').call(d3.axisBottom(x).tickValues([1,10,100,1000,10000]).tickFormat(d3.format(','))).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate(46,0)').call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.0%'))).style('color',soft).style('font-size','13px');s.append('text').attr('x',W-14).attr('y',H-8).attr('text-anchor','end').attr('fill',soft).text('pebbles drawn (each step is 10 times more)');s.append('text').attr('x',54).attr('y',24).attr('fill',soft).text('share that were white');\\n  const g=clipTo(s,x,y),l=d3.line().x(d=>x(d[0])).y(d=>y(d[1]));runs.forEach((r,i)=>g.append('path').datum(r.pts).attr('d',l).attr('fill','none').attr('stroke',i?ink:warm).attr('stroke-opacity',i?.35:1).attr('stroke-width',i?1.4:2.6));\\n  const inside=runs.filter(r=>r.k/n>=.58&&r.k/n<=.62).length;say.text('After '+d3.format(',')(n)+(n===1?' draw':' draws')+', '+inside+' of 5 runs are inside Bernoulli’s limits, 58% to 62%. The orange run stands at '+(100*runs[0].k/n).toFixed(1)+'%.');go.property('disabled',n>=MAX);}\\ngo.on('click',()=>more(10));go2.on('click',()=>more(1000));all.on('click',()=>more(MAX));re.on('click',reset);reset();\\n"
}
\`\`\`

He proved that it does, and that you can be as sure as you like if you draw enough. He had known the solution for twenty years before writing it up, and the book, *Ars Conjectandi*, appeared eight years after his death. This is the **law of large numbers**.

His proof was very cautious. To be 1,000 times more likely inside the limits of 58% and 62% than outside, he asked for 25,550 draws. An exact calculation, easy for a computer, shows that about 6,500 are enough.

### 1733: The Bell Curve

Abraham de Moivre wanted to know *how far* from the expected share you typically land. Adding up the exact chances for thousands of coin flips was hopeless by hand, so he looked for a shortcut and found a smooth curve: the bell curve, or **normal distribution**.

For 3,600 flips, he gave odds of better than 2 to 1 that heads comes up between 1,770 and 1,830 times. Double that range, he wrote, and the odds are 21 to 1. Triple it, and they are 369 to 1.

Modern software gives the same numbers for a normal curve.

He also saw that the typical error grows with the **square root** of the number of flips. To halve the error in a share, you need four times the data.

### 1763: Reasoning Backwards

De Moivre went from a known coin to its likely results. Thomas Bayes asked the opposite: you have seen the results, so what can you say about the coin? He died in 1761 without publishing the answer.

His friend Richard Price found the essay among his papers and sent it to the Royal Society.

Pierre-Simon Laplace turned the idea into a general tool for reasoning from effects to causes, and put it at the center of his *Théorie analytique des probabilités* in 1812.

He summed up the subject in a line that is still quoted:

> "... the theory of probabilities is at bottom only common sense reduced to calculus." (Laplace, *A Philosophical Essay on Probabilities*, translated by Truscott and Emory)

### 1812: Analytic Theory of Probability

Laplace brought several ideas about probability into a single mathematical treatment. One recurring question was how to infer an unknown chance from observed counts.

### 1922: Maximum Likelihood

#### 1922 and 1933: Modern Foundations

To reason backwards, Bayes needed a starting belief about the coin. R. A. Fisher wanted to avoid that. He separated two ideas that had shared one name: the *probability* of data given an explanation, and the *likelihood* of an explanation given data. His method of **maximum likelihood** picks the explanation with the highest likelihood. Most models are still trained this way.

Then in 1933 Andrey Kolmogorov showed that the whole subject can be built from a few short axioms, the way Euclid built geometry. They open the next tab.

### 1933: The Axioms

Kolmogorov described probability using axioms. Among them is the rule for adding probabilities of mutually exclusive outcomes.

### 1948: Entropy

Shannon used probabilities to measure the average information in a message. A rare symbol carries more information than a common one.

## Intuition

### A Positive Test

A disease affects 1 person in 100. A test catches 90% of the people who have it. It also gives a false alarm for 9% of the people who don't. Your test is positive. How worried should you be?

Most people answer "about 90%". Here are 1,000 people, so you can count instead:

\`\`\`d3
{
  "width": 760,
  "height": 425,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,C=small?40:50,N=1000,R=N/C,W=small?375:720,q=W/C,s=svg(box,W,R*q+4);\\nconst cell=s.selectAll('rect').data(d3.range(N)).join('rect').attr('x',i=>(i%C)*q+q*.14).attr('y',i=>Math.floor(i/C)*q+q*.14).attr('width',q*.72).attr('height',q*.72).attr('rx',q*.2);\\nconst key=row().style('padding','8px 0 0'),names=[['Sick, test positive',teal,teal],['Healthy, test positive',warm,warm],['Sick, test negative','none',teal],['Healthy, test negative',rule,rule]],lab=names.map(n=>{const g=key.append('span').style('display','flex').style('gap','6px').style('align-items','center');g.append('span').style('width','13px').style('height','13px').style('border-radius','3px').style('box-sizing','border-box').style('background',n[1]==='none'?'transparent':n[1]).style('border','2px solid '+n[2]);return g.append('span');});\\nconst say=status(),c=row(),a=slider(c,'How common (%)',.5,50,.5,1),b=slider(c,'Sick people caught (%)',50,100,1,90),f=slider(c,'False alarms (%)',0,30,1,9);\\nfunction draw(){const p=a.v/100,u=b.v/100,v=f.v/100,S=Math.round(N*p),A=Math.round(S*u),B=Math.round((N-S)*v),n=[A,B,S-A,N-S-B],kind=i=>i<A?0:i<A+B?1:i<B+S?2:3;a.o.text(a.v);b.o.text(b.v);f.o.text(f.v);\\n  cell.attr('fill',i=>names[kind(i)][1]).attr('stroke',i=>names[kind(i)][2]).attr('stroke-width',1.5);\\n  lab.forEach((l,i)=>l.text(names[i][0]+': '+n[i]));\\n  const post=p*u/(p*u+(1-p)*v);say.html('Of 1,000 people, '+(A+B)+' test positive and '+A+' of them '+(A===1?'is':'are')+' sick. If your test is positive, the chance you are sick is <b>'+(post*100).toFixed(0)+'%</b>.');}\\n[a,b,f].forEach(k=>k.i.on('input',draw));draw();\\n"
}
\`\`\`

Only about 9 in every 100 people with a positive test are sick. The test is not broken. There are just so many healthy people that even a small share of them outnumbers all the sick ones.

Make the disease more common and watch the answer change, with the very same test.

The mistake is to mix up two different questions:

- Of the people who are sick, how many test positive? **90%**
- Of the people who test positive, how many are sick? **About 9%**

Learning to keep these two apart, and to turn one into the other, is the most useful thing probability can teach you.

### What a Probability Is

A probability is a number between 0 (impossible) and 1 (certain). People read it in two ways:

- **As a frequency.** Flip a fair coin many times and about half the flips are heads. The probability is the long-run share.
- **As a degree of belief.** "There is a 70% chance it rains tomorrow." Tomorrow happens only once, so this number describes how sure we are, given what we know.

Both readings obey the same rules. Machine learning uses them side by side: a classifier that says "94% spam" states a belief, and we check it by counting how often such emails really are spam.

## Mathematics

\`\`\`learninglab
{
  "kind": "bayes"
}
\`\`\`

### Read the graph

Imagine 10,000 people. In this example 100 have the condition. The test picks up 90 of them.

Of the other 9,900 people, 9% get a false alarm. That adds 891 positives. Among all 981 positives, 90 have the condition. The fraction is $90/981$, about 9.2%.

### The Rules

Take all the outcomes that could happen. An **event** is any set of them, such as "the die shows an even number". Kolmogorov's rules are:

1. A probability is never negative: $P(A) \\geq 0$.
2. Something must happen: the probability of all outcomes together is 1.
3. If two events cannot both happen, their probabilities add: $P(A \\text{ or } B) = P(A) + P(B)$. [sidenote: The full version of the third rule covers an endless list of events, not just two.]

Everything else is a consequence. For example, $A$ and "not $A$" cover everything without overlap, so $P(\\text{not } A) = 1 - P(A)$.

### Conditional Probability

New information removes some outcomes. If you learn that $B$ happened, only the outcomes inside $B$ are left, and you ask what share of them also belong to $A$:

$$P(A \\mid B) = \\frac{P(A \\text{ and } B)}{P(B)}$$

Read the bar as "given". Multiply both sides by $P(B)$ and you get the **product rule**:

$$P(A \\text{ and } B) = P(A \\mid B)\\,P(B)$$

If learning $B$ changes nothing, so that $P(A \\mid B) = P(A)$, the two events are **independent**, and the rule becomes simple multiplication.

### Bayes' Rule

"A and B" is the same event as "B and A", so the product rule can be written in two ways:

$$P(A \\mid B)\\,P(B) = P(B \\mid A)\\,P(A)$$

Divide by $P(B)$:

$$\\boxed{\\,P(A \\mid B) = \\frac{P(B \\mid A)\\,P(A)}{P(B)}\\,}$$

That is the whole proof. The formula swaps the two sides of the bar. With $H$ for a hypothesis and $D$ for the data:

$$\\underbrace{P(H \\mid D)}_{\\text{belief after}} = \\frac{\\overbrace{P(D \\mid H)}^{\\text{fit to the data}}\\;\\overbrace{P(H)}^{\\text{belief before}}}{P(D)}$$

The belief before is called the **prior** and the belief after is the **posterior**. The bottom part adds up every way the data could have come about:

$$P(D) = P(D \\mid H)P(H) + P(D \\mid \\text{not } H)P(\\text{not } H)$$

In the icon picture, the top is the number of teal squares. The bottom is teal plus orange.

### Random Variables

A **random variable** is a number that depends on chance, such as tomorrow's temperature. Two summaries matter most. The **expected value** is the average, weighted by probability:

$$E[X] = \\sum_x x\\,P(X = x)$$

The **variance** is the average squared distance from that mean, and its square root is the **standard deviation**:

$$\\mathrm{Var}(X) = E\\left[(X - E[X])^2\\right] = \\sigma^2$$

For values that can be anything in a range, sums become integrals and probabilities become areas under a **density**. A density can be larger than 1. An area cannot.

Two facts do a lot of work. Expected values always add, whether or not the variables are related:

$$E[X + Y] = E[X] + E[Y]$$

Variances add when the variables are independent. So the average $\\bar{X}$ of $n$ independent copies of $X$ has

$$E[\\bar{X}] = \\mu, \\qquad \\mathrm{Var}(\\bar{X}) = \\frac{n\\,\\sigma^2}{n^2} = \\frac{\\sigma^2}{n}$$

The spread of an average is $\\sigma/\\sqrt{n}$. That is de Moivre's square root.

### The Distributions You Will Meet

A few shapes turn up again and again, because a few situations turn up again and again:

\`\`\`d3
{
  "width": 760,
  "height": 410,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,W=small?380:720,H=small?270:310;const fact=k=>k<2?1:d3.range(2,k+1).reduce((a,b)=>a*b,1);\\nconst D=[['Binomial',[['Tries n',1,20,1,10],['Chance p',.05,.95,.05,.3]],(n,p)=>({d:d3.range(0,21).map(k=>k>n?0:fact(n)/fact(k)/fact(n-k)*p**k*(1-p)**(n-k)),m:n*p,v:n*p*(1-p)}),'How many successes in a fixed number of independent tries.'],\\n['Poisson',[['Average λ',.5,10,.5,3]],l=>({d:d3.range(0,21).map(k=>Math.exp(-l)*l**k/fact(k)),m:l,v:l}),'How many events in a stretch of time, such as calls per hour, when they arrive independently at a steady rate.'],\\n['Uniform',[['Width',1,15,.5,8]],w=>({f:x=>x>=2&&x<=2+w?1/w:0,m:2+w/2,v:w*w/12}),'Every value in a range is equally likely.'],\\n['Exponential',[['Average wait',.5,8,.5,3]],m=>({f:x=>Math.exp(-x/m)/m,m,v:m*m}),'How long until the next event, when events arrive at a steady rate.'],\\n['Normal',[['Mean μ',4,16,.5,10],['Spread σ',.5,4,.1,2]],(m,s)=>({f:x=>Math.exp(-((x-m)**2)/2/s/s)/s/Math.sqrt(2*Math.PI),m,v:s*s}),'The sum of many small independent effects.']];let k=0,S=[];\\nconst t=row(),bs=D.map((d,i)=>button(t,d[0]).on('click',()=>{k=i;build();})),s=svg(box,W,H),say=status(),c=row();\\nfunction build(){c.selectAll('*').remove();S=D[k][1].map(a=>slider(c,...a));S.forEach(a=>a.i.on('input',draw));bs.forEach((e,i)=>e.style('background',i===k?teal:'transparent').style('color',i===k?'var(--background)':teal).attr('aria-pressed',i===k));draw();}\\nfunction draw(){const v=S.map(a=>a.v),r=D[k][2](...v),x=d3.scaleLinear([-.6,20.6],[46,W-10]);S.forEach((a,i)=>a.o.text(v[i]));const pts=r.f?d3.range(0,20.51,.05).map(q=>[q,r.f(q)]):null,top=1.15*(r.f?d3.max(pts,d=>d[1]):d3.max(r.d)),y=d3.scaleLinear([0,top],[H-44,12]);s.selectAll('*').remove();frame(s,x,y,r.f?'value':'count',r.f?'density':'probability',10,4);\\n  if(r.f){s.append('path').attr('d',d3.area().x(d=>x(d[0])).y0(y(0)).y1(d=>y(d[1]))(pts)).attr('fill',teal).attr('fill-opacity',.3).attr('stroke',teal).attr('stroke-width',2);}else r.d.forEach((p,i)=>s.append('rect').attr('x',x(i-.4)).attr('width',x(.8)-x(0)).attr('y',y(p)).attr('height',y(0)-y(p)).attr('fill',teal).attr('fill-opacity',.75));\\n  const sd=Math.sqrt(r.v),g=s.append('g').attr('stroke',warm).attr('stroke-width',3);g.append('line').attr('x1',x(Math.max(-.6,r.m-sd))).attr('x2',x(Math.min(20.6,r.m+sd))).attr('y1',y(0)-4).attr('y2',y(0)-4);s.append('circle').attr('cx',x(r.m)).attr('cy',y(0)-4).attr('r',6).attr('fill',warm);\\n  say.text(D[k][3]+' Mean '+r.m.toFixed(2)+', standard deviation '+sd.toFixed(2)+' (orange dot and bar).');}\\nbuild();\\n"
}
\`\`\`

### Why Averages Settle Down

We can now prove Bernoulli's law in a few lines, using an idea from Pafnuty Chebyshev. Take any random variable $X$ with mean $\\mu$ and variance $\\sigma^2$.

Count only the values that are at least $\\varepsilon$ away from the mean. Each of them contributes at least $\\varepsilon^2$ to the variance, so

$$\\sigma^2 = E\\left[(X-\\mu)^2\\right] \\;\\geq\\; \\varepsilon^2\\,P(|X - \\mu| \\geq \\varepsilon)$$

Rearrange and you have **Chebyshev's inequality**:

$$P(|X - \\mu| \\geq \\varepsilon) \\leq \\frac{\\sigma^2}{\\varepsilon^2}$$

Now apply it to an average of $n$ independent draws, whose variance is $\\sigma^2/n$:

$$P(|\\bar{X} - \\mu| \\geq \\varepsilon) \\leq \\frac{\\sigma^2}{n\\,\\varepsilon^2} \\longrightarrow 0$$

However small you make $\\varepsilon$, the chance of missing by that much goes to zero as $n$ grows. The argument never asks what the distribution looks like, only that its variance is finite. [sidenote: The price of such a general bound is that it is loose. For Bernoulli's urn and his 1,000 to 1 odds, Chebyshev would ask for about 600,000 draws.]

### The Central Limit Theorem

The law of large numbers says *where* averages go. The central limit theorem says *what shape* the leftover error has. Start from any of these distributions and add up more and more independent copies:

\`\`\`d3
{
  "width": 760,
  "height": 425,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,W=small?380:720,H=small?280:330;const P=[['Fair die',[0,1,1,1,1,1,1]],['Lopsided',[50,25,12,6,4,2,1]],['Two humps',[5,4,1,0,1,4,5]]].map(([n,w])=>[n,w.map(v=>v/d3.sum(w))]);let k=0;\\nconst t=row(),bs=P.map((d,i)=>button(t,d[0]).on('click',()=>{k=i;draw();})),s=svg(box,W,H),say=status(),c=row(),n=slider(c,'Numbers added together',1,40,1,1);\\nconst conv=(a,b)=>{const r=Array(a.length+b.length-1).fill(0);a.forEach((u,i)=>b.forEach((v,j)=>{r[i+j]+=u*v;}));return r;};\\nfunction draw(){const N=n.v;n.o.text(N);bs.forEach((e,i)=>e.style('background',i===k?teal:'transparent').style('color',i===k?'var(--background)':teal).attr('aria-pressed',i===k));let p=P[k][1];const m=d3.sum(p,(v,i)=>v*i),sd=Math.sqrt(d3.sum(p,(v,i)=>v*(i-m)**2));let q=[1];for(let i=0;i<N;i++)q=conv(q,p);\\n  const M=N*m,Z=sd*Math.sqrt(N),x=d3.scaleLinear([-3.6,3.6],[40,W-10]),pts=q.map((v,i)=>[(i-M)/Z,v*Z]),y=d3.scaleLinear([0,Math.max(.46,1.1*d3.max(pts,d=>d[1]))],[H-44,12]);s.selectAll('*').remove();frame(s,x,y,'distance from the mean, in standard deviations','height',7,4);const g=clipTo(s,x,y),w=Math.max(1,x(1/Z)-x(0)-1.5);\\n  pts.forEach(d=>g.append('rect').attr('x',x(d[0])-w/2).attr('width',w).attr('y',y(d[1])).attr('height',y(0)-y(d[1])).attr('fill',teal).attr('fill-opacity',.5));\\n  g.append('path').attr('d',d3.line().x(z=>x(z)).y(z=>y(Math.exp(-z*z/2)/Math.sqrt(2*Math.PI)))(d3.range(-3.6,3.61,.05))).attr('fill','none').attr('stroke',warm).attr('stroke-width',3);\\n  const inside=d3.sum(pts,(d,i)=>Math.abs(d[0])<=1.96?q[i]:0);say.text((N===1?'One number on its own: the shape you started with.':'The exact distribution of the sum of '+N+'.')+' Within 1.96 standard deviations: '+(100*inside).toFixed(1)+'%. The bell curve (orange) says 95.0%.');}\\nn.i.on('input',draw);draw();\\n"
}
\`\`\`

The original shape is forgotten. If $X_1, \\dots, X_n$ are independent copies with mean $\\mu$ and finite variance $\\sigma^2$, then

$$\\frac{X_1 + \\dots + X_n - n\\mu}{\\sigma\\sqrt{n}} \\;\\longrightarrow\\; \\mathcal{N}(0, 1)$$

Why does the detail vanish? Here is the outline. Standardize each copy, and describe it by the function $M(t) = E[e^{tX}]$, which turns sums into products. [sidenote: This outline assumes that M(t) exists near zero. The full proof uses a close relative, the characteristic function, which always exists.] Near zero,

$$M(t) = 1 + \\frac{t^2}{2} + (\\text{terms in } t^3 \\text{ and higher})$$

For the scaled sum we need $M(t/\\sqrt{n})^n$. The higher terms shrink faster than $1/n$ and disappear, leaving

$$\\left(1 + \\frac{t^2}{2n}\\right)^n \\longrightarrow e^{t^2/2}$$

which is exactly the function that belongs to the standard normal. Only the mean and the variance survive. This is why measurement errors, built from many small causes, so often look like a bell curve.

### Likelihood

So far the coin was known and the results were uncertain. In machine learning it is the other way round: the data is in front of you and the model is unknown. The same formula can be read in both directions.

\`\`\`d3
{
  "width": 760,
  "height": 315,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst small=(container.clientWidth||720)<520,n=10,C=k=>{let r=1;for(let i=0;i<k;i++)r=r*(n-i)/(i+1);return r;},B=(k,p)=>C(k)*p**k*(1-p)**(n-k);const two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','8px 14px'),panel=t=>{const f=two.append('div').style('flex','1 1 280px');f.append('div').style('font-weight',600).text(t);return svg(f,440,300);};\\nconst a=panel('Probability: vary the result'),b=panel('Likelihood: vary the coin'),say=status(),c=row(),p=slider(c,'Coin’s chance p',.02,.98,.02,.5),k=slider(c,'Heads seen in 10 flips',0,10,1,7),x=d3.scaleLinear([-.6,10.6],[50,430]),z=d3.scaleLinear([0,1],[50,430]),y=d3.scaleLinear([0,.45],[250,12]);\\nfunction draw(){const P=p.v,K=k.v,L=B(K,P);p.o.text(P.toFixed(2));k.o.text(K);a.selectAll('*').remove();b.selectAll('*').remove();frame(a,x,y,'number of heads','',11,4);frame(b,z,y,'chance of heads p','',5,4);\\n  d3.range(11).forEach(i=>a.append('rect').attr('x',x(i-.4)).attr('width',x(.8)-x(0)).attr('y',y(Math.min(.45,B(i,P)))).attr('height',250-y(Math.min(.45,B(i,P)))).attr('fill',i===K?warm:teal).attr('fill-opacity',i===K?1:.45));\\n  const g=clipTo(b,z,y),pts=d3.range(0,1.001,.01);g.append('path').attr('d',d3.area().x(v=>z(v)).y0(250).y1(v=>y(B(K,v)))(pts)).attr('fill',ink).attr('fill-opacity',.08);g.append('path').attr('d',d3.line().x(v=>z(v)).y(v=>y(B(K,v)))(pts)).attr('fill','none').attr('stroke',ink).attr('stroke-width',2.5);\\n  g.append('line').attr('x1',z(K/n)).attr('x2',z(K/n)).attr('y1',250).attr('y2',y(B(K,K/n))).attr('stroke',teal).attr('stroke-width',2).attr('stroke-dasharray','5 4');g.append('circle').attr('cx',z(P)).attr('cy',y(L)).attr('r',7).attr('fill',warm);\\n  say.text('The orange bar and the orange dot are the same number, '+L.toFixed(3)+'. The bars on the left add up to 1. The curve on the right does not have to; its peak is at '+(K/n).toFixed(1)+', the most likely coin.');}\\np.i.on('input',draw);k.i.on('input',draw);draw();\\n"
}
\`\`\`

For $k$ heads in $n$ flips, the formula is

$$L(p) = \\binom{n}{k}\\,p^k(1-p)^{n-k}$$

As a function of the result $k$, it is a probability, and it adds up to 1. As a function of the unknown $p$, it is a **likelihood**, and it does not. A likelihood is not the probability that the coin has that value of $p$. To get that, you would need a prior and Bayes' rule.

**Maximum likelihood** picks the $p$ at the peak. The logarithm has its peak in the same place and is easier to work with:

$$\\log L(p) = \\text{constant} + k\\log p + (n-k)\\log(1-p)$$

Set the [derivative](/topic/derivatives-article) to zero:

$$\\frac{k}{p} - \\frac{n-k}{1-p} = 0 \\quad\\Longrightarrow\\quad \\hat{p} = \\frac{k}{n}$$

The best guess is the share you saw, which is what common sense says. The value of the method is that it still works when common sense has nothing to offer. Assume bell-curve noise around a line and it gives [least squares](/topic/linear-regression-article). Assume a yes-or-no answer and it gives the loss used by [logistic regression](/topic/logistic-regression-article).

### Work it out by hand

The medical test again, by hand. Then a second test.

**What we know.** $P(\\text{sick}) = 0.01$. The test is positive for 90% of sick people and for 9% of healthy people.

**Step 1: the two ways to get a positive test.**

$$P(\\text{positive and sick}) = 0.90 \\times 0.01 = 0.0090$$

$$P(\\text{positive and healthy}) = 0.09 \\times 0.99 = 0.0891$$

**Step 2: add them.**

$$P(\\text{positive}) = 0.0090 + 0.0891 = 0.0981$$

**Step 3: Bayes' rule.**

$$P(\\text{sick} \\mid \\text{positive}) = \\frac{0.0090}{0.0981} = 0.092$$

So about 9%.

**Step 4: test again.** Suppose a second test, with independent errors, is also positive. The belief after the first test is the belief before the second. It is easiest in **odds**, sick to healthy. Before any test they are 1 to 99. A positive result is $0.90 / 0.09 = 10$ times more common among the sick, so each positive test multiplies the odds by 10:

$$\\frac{1}{99} \\;\\to\\; \\frac{10}{99} \\;\\to\\; \\frac{100}{99}$$

**Step 5: back to a probability.**

$$\\frac{100}{100 + 99} = 0.503$$

Two positive tests bring you to about 50%. A third would bring you to $1000/1099 = 0.91$.

**Step 6: check the assumption.** If the same harmless condition causes the false alarm every time, the second test adds almost nothing. Independence was doing all the work here.

### Reverse a conditional with a counting table

A sorter sees 1,000 parcels. Twenty have damaged packaging. A scanner flags eighteen damaged parcels and forty intact parcels. The scanner catches 18/20 of the damaged group.

A worker opening a flagged parcel faces a different denominator. There are 58 flags. The chance of damage given a flag is 18/58, about 31%.

Keep the same detection and false-alarm rates and double the prevalence of damaged packaging. A larger fraction of the alerts will now be genuine. The sensor itself has not changed.

## In Practice

### Where You Will Meet It

| Idea | Where it appears in machine learning |
|---|---|
| Conditional probability | Every classifier estimates the chance of a class, given the input |
| Bayes' rule | Spam filters, diagnosis, correcting for rare classes |
| Expected value | The average loss we want to make small |
| Law of large numbers | Why a score on a large test set can be trusted |
| Central limit theorem | Error bars on accuracy and on A/B tests |
| Maximum likelihood | How most models are trained |

### Use Logarithms

A likelihood for a whole dataset multiplies one probability per example. Multiply 2,000 coin flips of 0.5 and a computer returns exactly 0, because the true number is too small to store. Adding logarithms has no such problem. That is why software reports the **log-likelihood**, and why training usually minimizes its negative. The second program in Implementation shows this failure.

### Common Mistakes

| Mistake | Example | What to do |
|---|---|---|
| Swapping the two sides of the bar | 90% of sick people test positive, so a positive test means 90% sick | Write down which question you are answering |
| Forgetting the base rate | Ignoring that the disease is rare | Count 1,000 imaginary people |
| Expecting luck to balance out | Five heads in a row, so tails is due | The coin has no memory. Old results are diluted, not cancelled |
| Multiplying as if independent | Two tests that fail for the same reason | Ask whether one result tells you about the other |
| Trusting averages of wild data | A few values far larger than all the rest | Check that the spread is stable, or use the median |

### When the Law Fails

Averages settle down only if the tails are tame. For some distributions, such as the **Cauchy**, the mean does not even exist. An average of a million draws is then no steadier than a single draw. Real data such as insurance claims or city sizes can lean in that direction, so look at the largest values before you trust a mean.

### Check which population supplied the baseline

If a test dataset contains equal numbers of damaged and intact parcels, its alert precision may be far higher than a worker sees on the sorting line. Estimate the base rate on the traffic where predictions will be used.

## Implementation

### Checking the Rules by Simulation

Simulate a million patients and count, then watch averages settle:

\`\`\`python
import numpy as np

rng = np.random.default_rng(0)

# 1. Bayes' rule by counting
N = 1_000_000
sick = rng.random(N) < 0.01
positive = np.where(sick, rng.random(N) < 0.90, rng.random(N) < 0.09)
print("simulated P(sick | positive):", round(sick[positive].mean(), 4))
print("Bayes' rule:                 ", round(0.009 / 0.0981, 4))

# 2. The spread of an average falls like 1 / sqrt(n)
print("\\n   n   spread of the average   sigma / sqrt(n)   within 1.96 spreads")
sigma = np.sqrt(35 / 12)              # standard deviation of one die
for n in [1, 4, 16, 64, 256]:
    averages = rng.integers(1, 7, size=(20_000, n)).mean(axis=1)
    inside = np.mean(np.abs(averages - 3.5) < 1.96 * sigma / np.sqrt(n))
    print(f"{n:4d}   {averages.std():.4f}                  {sigma / np.sqrt(n):.4f}            {inside:.3f}")
\`\`\`

Each time $n$ grows four times, the spread halves. The last column settles near 0.95, the value for a normal curve.

### Maximum Likelihood, and Why Logs Matter

A coin with an unknown chance of heads, flipped 2,000 times:

\`\`\`python
import numpy as np

rng = np.random.default_rng(1)
flips = rng.random(2000) < 0.7        # the true chance is 0.7
k, n = flips.sum(), len(flips)

# Multiplying 2,000 probabilities underflows to zero
def likelihood(p):
    return np.prod(np.where(flips, p, 1 - p))

def log_likelihood(p):
    return k * np.log(p) + (n - k) * np.log(1 - p)

for p in [0.5, 0.6, 0.7, 0.8]:
    print(f"p = {p}:  product = {likelihood(p)}   log-likelihood = {log_likelihood(p):.1f}")

grid = np.linspace(0.001, 0.999, 999)
best = grid[np.argmax(log_likelihood(grid))]
print("\\nbest p on the grid:", round(best, 3))
print("share of heads k/n:", k / n)

# How sure are we? Use the central limit theorem
se = np.sqrt(best * (1 - best) / n)
print(f"95% interval: {best - 1.96 * se:.3f} to {best + 1.96 * se:.3f}")
\`\`\`

The plain product cannot tell the four coins apart, because it is zero for all of them. The log-likelihood can, and its peak matches the formula $k/n$.

## Test Yourself

\`\`\`quiz
{
  "id": "probability-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "A test catches 90% of sick people and gives false alarms for 9% of healthy people. One person in 100 is sick. Why does a positive test mean only about a 9% chance of being sick?",
      "options": [
        "The test misses 10% of sick people",
        "Healthy people are so common that their false alarms outnumber the true positives",
        "The false alarm rate is 9%, so the answer must be 9%",
        "Probabilities below 10% cannot be measured"
      ],
      "correctAnswer": 1,
      "explanation": "Out of 1,000 people there are 9 true positives and about 89 false alarms. It is only a coincidence that the answer is close to the false alarm rate."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "You want to halve the typical error of an average. How much more data do you need?",
      "options": [
        "Twice as much",
        "Three times as much",
        "Four times as much",
        "Ten times as much"
      ],
      "correctAnswer": 2,
      "explanation": "The spread of an average is sigma divided by the square root of n. To divide it by 2, n has to grow by a factor of 4."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "A coin shows 7 heads in 10 flips, so its likelihood peaks at p = 0.7. What does that mean?",
      "options": [
        "There is a 70% chance that the coin is biased",
        "The coin with p = 0.7 is the one that makes this result most probable",
        "The next flip is heads with certainty 0.7",
        "All other values of p are ruled out"
      ],
      "correctAnswer": 1,
      "explanation": "Likelihood compares explanations by how probable they make the data. It is not a probability for the explanation itself, and a fair coin also produces 7 heads in 10 fairly often."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "A fair coin has just landed heads five times in a row. According to the law of large numbers, what happens next?",
      "options": [
        "Tails becomes more likely until the balance is restored",
        "Heads becomes more likely because the coin is on a streak",
        "The next flip is still 50/50, and the streak matters less and less as flips add up",
        "Nothing can be said until 25,550 flips"
      ],
      "correctAnswer": 2,
      "explanation": "The coin has no memory. The share of heads moves back towards one half because new flips swamp the old ones, not because tails catches up."
    },
    {
      "id": "bayes-calculation",
      "type": "multiple-choice",
      "question": "Keep the same test. If 10 in 100 have the condition, what fraction of positives are true positives?",
      "options": [
        "About 9%",
        "Exactly 90%",
        "About 53%"
      ],
      "correctAnswer": 2,
      "explanation": "Out of 1,000 people we expect 90 true positives and 81 false alarms. The fraction is 90 ÷ 171."
    }
  ]
}
\`\`\`

## Summary

**Core ideas:**

- A probability measures a long-run share or a degree of belief, under the same rules
- $P(A \\mid B)$ and $P(B \\mid A)$ are different questions, and Bayes' rule converts one into the other
- Averages of independent draws settle down, with a spread of $\\sigma/\\sqrt{n}$
- Sums of many independent parts look like a bell curve, whatever the parts look like
- Likelihood reads the formula backwards, from data to explanation, and its peak is the most likely explanation

**In practice:**

- Start with the base rate
- Work with logarithms
- Question every "independent" and look at the tails

**Where to go next:**

- [Entropy](/topic/entropy-article), for measuring how uncertain a distribution is
- [Loss Functions](/topic/loss-functions-article), many of which are likelihoods in disguise
- [Linear Regression](/topic/linear-regression-article), for maximum likelihood at work

## Glossary

- **Prior**. The probability before seeing the new evidence.
- **Posterior**. The probability after accounting for that evidence.

## References

### The Originals

- Pascal, B., & Fermat, P. (1654). [Fermat and Pascal on Probability (PDF)](https://www.york.ac.uk/depts/maths/histstat/pascal.pdf), English translation of their letters. **Start here:** two people working out a new subject in plain language.

- Bernoulli, J. (1713). *Ars Conjectandi*, Part 4. [English translation by Oscar Sheynin (PDF)](https://gtfp.cs.rhul.ac.uk/sheynin/008_bernoulli.pdf). Chapter 4 has the urn, and Chapter 5 the 25,550 experiments.

- de Moivre, A. (1733). [On the Law of Normal Probability (PDF)](https://www.york.ac.uk/depts/maths/histstat/demoivre.pdf), in his own English translation of 1738.

- Bayes, T. (1763). [An Essay towards Solving a Problem in the Doctrine of Chances](https://doi.org/10.1098/rstl.1763.0053). *Philosophical Transactions of the Royal Society*, 53, 370-418. There is also a [reset copy (PDF)](https://bayes.wustl.edu/Manual/an.essay.pdf).

- Laplace, P.-S. (1902). [A Philosophical Essay on Probabilities](https://www.gutenberg.org/ebooks/58881), translated by F. W. Truscott and F. L. Emory. Written for general readers, with almost no formulas.

- Fisher, R. A. (1922). [On the Mathematical Foundations of Theoretical Statistics](https://doi.org/10.1098/rsta.1922.0009). *Philosophical Transactions of the Royal Society A*, 222, 309-368.

- Kolmogorov, A. N. (1933). [Grundbegriffe der Wahrscheinlichkeitsrechnung](https://doi.org/10.1007/978-3-642-49888-6). Springer. [English translation](https://archive.org/details/foundationsofthe00kolm).

### The History

- Aldrich, J. (1997). [R. A. Fisher and the Making of Maximum Likelihood 1912-1922](https://doi.org/10.1214/ss/1030037906). *Statistical Science*, 12(3), 162-176.

- Seneta, E. (2013). [A Tricentenary History of the Law of Large Numbers](https://doi.org/10.3150/12-BEJSP12). *Bernoulli*, 19(4), 1088-1121.

## Related Concepts

Arrange the counts in a [confusion matrix](/topic/confusion-matrix-article). Then see how [Naive Bayes](/topic/naive-bayes-article) updates the probability of spam as each word arrives.
`;export{t as default};
