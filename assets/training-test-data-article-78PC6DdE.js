const t=`---
id: training-test-data-article
title: "Training and Test Data: The Exam You Never Show the Student"
heroImage: /images/lessons/uncertainty.svg
description: A model gets every training example right. How well will it do on the next batch?
searchDescription: "See why a nearest-neighbor model can score 100% on training data and miss new examples. Split data in Python and evaluate predictions on held-out rows."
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
  - evaluation
  - cross-validation
timeline:
  - year: 1931
    title: Splitting the Sample
    description: A school study fits on one part and checks on the other
    authors:
      - S. C. Larson
  - year: 1961
    title: Train and Test
    description: 40 writers for training, 10 kept back for testing
    authors:
      - Woody Bledsoe
  - year: 1968
    title: Leave One Out
    description: Set aside one case, repeat for every case
    authors:
      - Frederick Mosteller
      - John Tukey
  - year: 1974
    title: Cross-Validation
    description: Used to choose a model as well as to grade it
    authors:
      - Mervyn Stone
    highlight: true
  - year: 1975
    title: Leaving Out Groups
    description: Larger slices, far less computing
    authors:
      - Seymour Geisser
  - year: 1995
    title: Ten Folds
    description: Half a million runs compare the options
    authors:
      - Ron Kohavi
  - year: 2015
    title: The Reusable Holdout
    description: A safe way to look at the same test set many times
    authors:
      - Cynthia Dwork
      - et al.
  - year: 2019
    title: New Tests for Old Models
    description: Famous image classifiers sit a fresh exam
    authors:
      - Benjamin Recht
      - et al.
---

# Training and Test Data: The Exam You Never Show the Student

## Prerequisites

[Learning from Examples](/topic/learning-from-examples-article) · [Loss Functions](/topic/loss-functions-article)

## Evolution

### 1931: Splitting the Sample

S. C. Larson studied how well several school measurements together could predict another one. He split his sample at random, built the prediction formula on one part and tried it out on the other. The correlation was lower the second time. He called this **shrinkage**, and the title of his paper names it.

Statisticians at first looked for a formula that would correct the score. The "adjusted $R^2$" you still see in software came out of that effort, the same year.

Splitting the data was the simpler answer, and it works for any model.

### 1961: Train and Test

At Bell Labs, Bill Highleyman and Louis Kamentsky had scanned 1,800 handwritten letters and digits from 50 people. They shared the data on punch cards, and it became one of the first machine learning benchmarks.

Woody Bledsoe trained his recognizer on 40 of the writers and tested it on the other 10, in what may be the first train-test split in pattern recognition. Chao Kong Chow used the same split in 1962, and his result shows why it matters. On the training writers, his system made **2.1%** errors. On the 10 new writers it made **41.7%**.

That same year Highleyman published a formal study of how to divide a sample between design and testing.

### 1968: Leave One Out

#### 1968 to 1975: Every Example Gets a Turn

Holding data back is expensive when you have little of it. Frederick Mosteller and John Tukey described a way round it:

> "Suppose that we set aside one individual case, optimize for what is left, then test on the set-aside case. Repeating this for every case squeezes the data almost dry." (Mosteller and Tukey, 1968, as quoted by Stone)

In 1974 Mervyn Stone took the next step. If this procedure can grade a model, it can also *choose* one. His paper, with **cross-validatory** in the title, opens with a neat portrait of the simple split: the cautious statistician

> "who sets aside a randomly selected part of his sample without looking at it and then plays without inhibition on what is left." (Stone, 1974)

Seymour Geisser had reached similar ideas independently. In 1975 he proposed leaving out groups instead of single cases, which needs far fewer fits. That version is what we now call **k-fold cross-validation**. Try it:

\`\`\`d3
{
  "width": 760,
  "height": 475,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst g0=d3.randomNormal.source(d3.randomLcg(.52))(0,1),P=d3.shuffler(d3.randomLcg(.8))(d3.range(20).map(i=>{const x=.5+i*.47;return [x,2+.6*x+1.1*g0()];}));\\nlet K=5;const c=row(),bs=[[2,'2 folds'],[5,'5 folds'],[10,'10 folds'],[20,'Leave one out']].map(d=>[d[0],button(c,d[1]).on('click',()=>{K=d[0];f.i.attr('max',K);f.i.node().value=1;draw();})]);\\nconst s=svg(box,720,400),x=d3.scaleLinear([0,10],[45,700]),y=d3.scaleLinear([0,11],[350,70]),say=status(),c2=row(),f=slider(c2,'Round shown',1,5,1,1);\\nconst run=j=>{const out=P.map((p,i)=>Math.floor(i*K/20)===j),T=P.filter((p,i)=>!out[i]),V=P.filter((p,i)=>out[i]),[b,w]=fit(T.map(p=>p[0]),T.map(p=>p[1]));return {out,b,w,e:d3.mean(V,p=>(p[1]-b-w*p[0])**2)};};\\nfunction draw(){const j=f.v-1,r=run(j),E=d3.range(K).map(i=>run(i).e);f.o.text(f.v+' of '+K).style('min-width','60px');bs.forEach(([k,b])=>b.style('background',k===K?teal:'transparent').style('color',k===K?'var(--background)':teal).attr('aria-pressed',k===K));\\n  s.selectAll('*').remove();frame(s,x,y,'x','',6,5);s.append('text').attr('x',45).attr('y',14).attr('fill',soft).text('the 20 examples, in shuffled order');\\n  P.forEach((p,i)=>s.append('rect').attr('x',45+i*32.75).attr('y',24).attr('width',28).attr('height',22).attr('rx',3).attr('fill',r.out[i]?warm:teal).attr('fill-opacity',r.out[i]?1:.45));\\n  line(clipTo(s,x,y),x,y,r.b,r.w,teal);P.forEach((p,i)=>{if(r.out[i])s.append('line').attr('x1',x(p[0])).attr('x2',x(p[0])).attr('y1',y(p[1])).attr('y2',y(r.b+r.w*p[0])).attr('stroke',warm).attr('stroke-width',2.5);s.append('circle').attr('cx',x(p[0])).attr('cy',y(p[1])).attr('r',6).attr('fill',r.out[i]?warm:teal).attr('fill-opacity',r.out[i]?1:.6);});\\n  say.text('Round '+(j+1)+': fit on '+(20-20/K)+' teal examples, score on '+(20/K)+' orange. Mean squared miss '+r.e.toFixed(2)+'. Average over all '+K+' rounds: '+d3.mean(E).toFixed(2)+' (single rounds run from '+d3.min(E).toFixed(2)+' to '+d3.max(E).toFixed(2)+').');}\\nf.i.on('input',draw);draw();\\n"
}
\`\`\`

Look at the single rounds with five folds: they run from 0.78 to 4.10. Any one split could have told you almost anything. The average is far steadier.

### 1974: Cross-Validation

Cross-validation lets us compare prediction rules on examples held outside each training fold.

### 1975: Leaving Out Groups

Leave one example out, fit the rule and predict the missing answer. Averaging over all examples gives a score for the rule.

### 1995: Ten Folds

Ron Kohavi tackled a practical question by brute force, with more than half a million training runs. For choosing between models on datasets like his, he recommended **ten folds**, stratified so that each fold has the same mix of classes, "even if computation power allows using more folds". Ten is still the usual answer, along with five.

### 2015: The Reusable Holdout

#### 2015 and 2019: The Test Set Wears Out

Popular test sets are used for years by thousands of people. In 2015 Cynthia Dwork and colleagues showed how to reuse one safely: an algorithm stands guard over it, answers with deliberately added noise, and reveals little when the training and held-out scores already agree.

How bad had the damage been? In 2019 a team led by Benjamin Recht rebuilt two famous image benchmarks from scratch and tested existing models on them.

Accuracy fell by 3 to 15 points on CIFAR-10 and 11 to 14 points on ImageNet. The surprise was the reason. The ranking of the models hardly changed, so years of reuse was not the main cause.

The new images were slightly harder, and the models could not cope with that small change.

### 2019: New Tests for Old Models

Collecting fresh test examples helps reveal how well a published benchmark score carries over to new data.

## Intuition

### A Perfect Score That Means Nothing

The model below predicts a color by asking the $k$ closest training examples to vote. The two groups overlap, so nobody can get every point right. Start with $k = 1$ and read both scores, then raise $k$.

\`\`\`d3
{
  "width": 760,
  "height": 435,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst rnd=d3.randomNormal.source(d3.randomLcg(.21))(0,1),make=n=>d3.range(n).map(i=>{const c=i%2;return [rnd()+(c?1:-1),rnd(),c];}),tr=make(60),te=make(1000);\\nconst s=svg(box,720,400),x=d3.scaleLinear([-4,4],[10,710]),y=d3.scaleLinear([-2.6,2.6],[390,10]),c1=teal,c0=warm;\\nconst bg=s.append('g').attr('opacity',.17),pt=s.append('g');const say=status(),c=row(),k=slider(c,'Neighbors asked, k',1,59,2,1);\\nconst lab=c.append('label').style('display','flex').style('gap','6px').style('align-items','center'),tick=lab.append('input').attr('type','checkbox').style('accent-color',teal).on('change',draw);lab.append('span').text('Show new examples instead');\\nconst vote=(p,q,n)=>{const d=tr.map(t=>[(t[0]-p)**2+(t[1]-q)**2,t[2]]).sort((a,b)=>a[0]-b[0]);let v=0;for(let i=0;i<n;i++)v+=d[i][1];return v*2>n?1:0;};\\nconst acc=(S,n)=>d3.mean(S,p=>+(vote(p[0],p[1],n)===p[2])),pc=v=>(100*v).toFixed(0)+'%';\\nfunction draw(){const n=k.v,on=tick.property('checked');k.o.text(n);const cells=[];for(let a=-4;a<4;a+=.2)for(let b=-2.6;b<2.6;b+=.2)cells.push([a,b,vote(a+.1,b+.1,n)]);\\n  bg.selectAll('rect').data(cells).join('rect').attr('x',d=>x(d[0])).attr('y',d=>y(d[1]+.2)).attr('width',18).attr('height',15.5).attr('fill',d=>d[2]?c1:c0);\\n  pt.selectAll('*').remove();(on?te.slice(0,150):tr).forEach(p=>{const X=x(p[0]),Y=y(p[1]),ok=vote(p[0],p[1],n)===p[2];if(p[2])pt.append('circle').attr('cx',X).attr('cy',Y).attr('r',5.5).attr('fill',c1);else pt.append('rect').attr('x',X-5).attr('y',Y-5).attr('width',10).attr('height',10).attr('fill',c0);if(!ok)pt.append('path').attr('d','M'+(X-9)+' '+(Y-9)+'l18 18m0 -18l-18 18').attr('stroke',ink).attr('stroke-width',2);});\\n  say.text('Score on the 60 training examples: '+pc(acc(tr,n))+'. Score on 1,000 new examples: '+pc(acc(te,n))+'. A cross marks each mistake.');}\\nk.i.on('input',draw);draw();\\n"
}
\`\`\`

With $k = 1$, each training example's closest neighbor is itself. The score on the training data is 100%, whatever the data looks like. On 1,000 new examples it is 78%.

With $k = 25$ the training score drops to 83%, and the score on new examples *rises* to 83%. If you had trusted the training score, you would have picked the worse model.

### Three Piles

The usual recipe is to shuffle the data and split it into three piles, each with one job:

| Pile | Job | How often you may look |
|---|---|---|
| Training | The model learns from it | As often as you like |
| Validation | You compare models and settings on it | Many times, with care |
| Test | It estimates how the final model will do | Once, at the end |

A common starting point is 60% / 20% / 20%. With millions of examples, 1% can be plenty for a test set. Mathematics shows how to work out what you need.

[sidenote: The names are not used consistently. Some books and papers call the second pile the "test set" and the third the "holdout". Check what was actually done, not what it was called.]

### Why Two Held-Out Piles?

Suppose you try 50 models and keep the one with the best validation score. Some of them were lucky on that particular pile, and you have just selected for luck.

The winner's validation score is therefore slightly too good, so you need one more pile that had no part in the choice.

What a training score hides, the gap between memorizing and learning, has its own lesson: [Overfitting](/topic/overfitting-article). This one is about measuring that gap without fooling yourself.

## Mathematics

\`\`\`learninglab
{
  "kind": "uncertainty"
}
\`\`\`

### Read the graph

Suppose a fixed model gets 80% of its predictions right in the population. Different test samples give different scores.

For 100 independent examples, the standard error is $\\sqrt{0.8(0.2)/100}=0.04$. Quadruple the sample size and it falls to 0.02. A larger sample makes the estimate more precise.

### Why the Training Score Flatters

Write $\\mathcal{L}(w)$ for the true average loss of a model on new data, and $\\hat{\\mathcal{L}}(w)$ for its average loss on the training set.

Let $w^*$ be the best possible weights, and $\\hat{w}$ the weights that training picks by minimizing $\\hat{\\mathcal{L}}$.

Training picked $\\hat{w}$ because it scores best *on this data*, so it beats $w^*$ there:

$$\\hat{\\mathcal{L}}(\\hat{w}) \\leq \\hat{\\mathcal{L}}(w^*)$$

Now average over all the training sets you might have drawn. The weights $w^*$ do not depend on the data, so their training loss is right on average: $\\mathbb{E}[\\hat{\\mathcal{L}}(w^*)] = \\mathcal{L}(w^*)$. And no weights beat $w^*$ on new data. Put these together:

$$\\mathbb{E}\\big[\\hat{\\mathcal{L}}(\\hat{w})\\big] \\;\\leq\\; \\mathcal{L}(w^*) \\;\\leq\\; \\mathbb{E}\\big[\\mathcal{L}(\\hat{w})\\big]$$

The training loss is too low on average, and the real loss is too high. Nothing was assumed about the model, so this holds for anything trained by minimizing a loss.

For [linear regression](/topic/linear-regression-article) the size of the gap is known exactly. Suppose the linear model is correct, there are $p$ weights including the intercept, and the noise has variance $\\sigma^2$. Then the expected squared miss is

$$\\underbrace{\\sigma^2\\left(1 - \\frac{p}{m}\\right)}_{\\text{on the training targets}} \\qquad \\underbrace{\\sigma^2\\left(1 + \\frac{p}{m}\\right)}_{\\text{on fresh targets at the same inputs}}$$

With 20 examples and 5 weights, the training loss is $0.75\\,\\sigma^2$ and the honest one is $1.25\\,\\sigma^2$. The gap is $2\\sigma^2 p/m$: it grows with the number of weights and shrinks with the data.

### Why the Test Score Does Not

Take $n$ test examples that played no part in training. Once training is over, $\\hat{w}$ is fixed, and each test example is simply a fresh draw. The average of fresh draws is right on average:

$$\\mathbb{E}\\big[\\hat{\\mathcal{L}}_{\\text{test}}(\\hat{w})\\big] = \\mathcal{L}(\\hat{w})$$

Everything rests on the words *played no part*. The moment the test set influences a choice, the model is no longer fixed in advance and the argument collapses.

### How Big Should the Test Set Be?

Right on average is not the same as right this time. Here is one model whose true accuracy is 80%, graded on 60 different test sets. Change how many examples each one has:

\`\`\`d3
{
  "width": 760,
  "height": 325,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst s=svg(box,720,270),x=d3.scaleLinear([.5,1],[25,695]),say=status(),c=row(),q=slider(c,'Test examples',1,4,.25,2),b=button(c,'Draw 60 new test sets',1);let seed=.37;\\nfunction draw(){const n=Math.round(10**q.v),u=d3.randomLcg(seed),R=d3.range(60).map(()=>{let h=0;for(let i=0;i<n;i++)h+=u()<.8;return h/n;}),e=1.96*Math.sqrt(.16/n);\\n  q.o.text(n.toLocaleString('en-US'));s.selectAll('*').remove();\\n  s.append('rect').attr('x',x(Math.max(.5,.8-e))).attr('width',x(Math.min(1,.8+e))-x(Math.max(.5,.8-e))).attr('y',25).attr('height',195).attr('fill',teal).attr('fill-opacity',.13);\\n  s.append('line').attr('x1',x(.8)).attr('x2',x(.8)).attr('y1',25).attr('y2',220).attr('stroke',teal).attr('stroke-width',2.5);s.append('text').attr('x',x(.8)).attr('y',17).attr('text-anchor','middle').attr('fill',teal).attr('font-weight',600).text('true accuracy 80%');\\n  s.append('g').attr('transform','translate(0,220)').call(d3.axisBottom(x).ticks(6).tickFormat(d3.format('.0%'))).style('color',soft).style('font-size','13px');s.append('text').attr('x',695).attr('y',258).attr('text-anchor','end').attr('fill',soft).text('score on the test set');\\n  R.forEach((r,i)=>s.append('circle').attr('cx',x(Math.max(.5,r))).attr('cy',35+i*3).attr('r',5).attr('fill',Math.abs(r-.8)<=e?ink:warm).attr('fill-opacity',.7));\\n  say.text('One model, 60 different test sets. Scores run from '+(100*d3.min(R)).toFixed(1)+'% to '+(100*d3.max(R)).toFixed(1)+'%. About 95 in 100 should land in the shaded band, which reaches '+(100*e).toFixed(1)+' points to each side.');}\\nq.i.on('input',draw);b.on('click',()=>{seed=(seed+.137)%1;draw();});draw();\\n"
}
\`\`\`

Each test example is either right or wrong, like a biased coin. If the true accuracy is $a$, the score on $n$ examples has standard deviation

$$\\text{SE} = \\sqrt{\\frac{a(1-a)}{n}}$$

About 95% of scores land within $1.96$ standard errors of the truth. At 80% accuracy:

| Test examples | 95% range, in points |
|---|---|
| 100 | ± 7.8 |
| 1,000 | ± 2.5 |
| 10,000 | ± 0.8 |

Because of the square root, halving the error bar takes **four times** as much data. If two models differ by one point and your test set has 100 examples, you have learned nothing about which is better.

### A Guarantee: Hoeffding's Inequality

The error bar above is an approximation. In 1963 Wassily Hoeffding proved a bound that always holds, for any accuracy and any $n$:

$$P\\big(|\\hat{a} - a| \\geq \\varepsilon\\big) \\;\\leq\\; 2\\,e^{-2n\\varepsilon^2}$$

**Where it comes from.** Let $Z_i$ be 1 if example $i$ is right and 0 if not, minus $a$, so that each $Z_i$ averages zero. For any $s > 0$, the score is too high by $\\varepsilon$ exactly when $e^{s\\sum Z_i}$ is at least $e^{sn\\varepsilon}$. A positive quantity with average $\\mu$ can only reach $t$ with probability at most $\\mu/t$ (Markov's inequality), and independent averages multiply:

$$P(\\hat{a} - a \\geq \\varepsilon) \\;\\leq\\; e^{-sn\\varepsilon}\\prod_{i=1}^n \\mathbb{E}\\big[e^{sZ_i}\\big]$$

Hoeffding's lemma says that for a zero-average variable in a range of width 1, $\\mathbb{E}[e^{sZ}] \\leq e^{s^2/8}$. So the bound is $e^{-sn\\varepsilon + ns^2/8}$. Choose the $s$ that makes it smallest, $s = 4\\varepsilon$, and it becomes $e^{-2n\\varepsilon^2}$. The same argument covers scores that are too low, which gives the factor 2.

To be within 5 points with 95% certainty, solve for $n$. This guarantee asks for 738 examples. The approximation, at 80% accuracy, asks for 246. Guarantees cost more.

### The Price of Looking Many Times

Now test $K$ models on the same test set. The chance that *at least one* score is off by $\\varepsilon$ is at most the sum of the separate chances:

$$P\\Big(\\max_k |\\hat{a}_k - a_k| \\geq \\varepsilon\\Big) \\;\\leq\\; 2K\\,e^{-2n\\varepsilon^2}$$

Solved for $\\varepsilon$, with certainty $1 - \\delta$:

$$\\varepsilon = \\sqrt{\\frac{\\ln(2K/\\delta)}{2n}}$$

The good news is the logarithm: trying 1,000 models instead of one does not make the test set 1,000 times weaker. The bad news is that the winner is picked *because* its score is high.

Here every model is a coin flip, with a real accuracy of 50%:

\`\`\`d3
{
  "width": 760,
  "height": 430,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst s=svg(box,720,350),x=d3.scaleLog([1,1000],[50,700]),y=d3.scaleLinear([.3,.7],[300,15]),say=status(),c=row(),t=slider(c,'Models tried',0,3,.05,0),q=slider(c,'Test examples',100,2000,100,100),b=button(c,'Start again',1);let seed=.64,S=[],last='';\\nfunction draw(){const n=q.v,T=Math.round(10**t.v);t.o.text(T);q.o.text(n);const key=n+'/'+seed;if(key!==last){last=key;const N=d3.randomNormal.source(d3.randomLcg(seed))(0,1),sd=Math.sqrt(.25/n);S=d3.range(1000).map(()=>Math.round(n*(.5+sd*N()))/n);}\\n  s.selectAll('*').remove();s.append('g').attr('transform','translate(0,300)').call(d3.axisBottom(x).tickValues([1,10,100,1000]).tickFormat(d3.format(','))).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate(50,0)').call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.0%'))).style('color',soft).style('font-size','13px');s.append('text').attr('x',700).attr('y',338).attr('text-anchor','end').attr('fill',soft).text('models tried');\\n  let m=0;const best=S.slice(0,T).map((v,i)=>[i+1,m=Math.max(m,v)]);S.slice(0,T).forEach((v,i)=>s.append('circle').attr('cx',x(i+1)).attr('cy',y(v)).attr('r',3).attr('fill',ink).attr('fill-opacity',.3));\\n  s.append('line').attr('x1',50).attr('x2',700).attr('y1',y(.5)).attr('y2',y(.5)).attr('stroke',teal).attr('stroke-width',2.5).attr('stroke-dasharray','7 5');s.append('text').attr('x',698).attr('y',y(.315)).attr('text-anchor','end').attr('fill',teal).attr('font-weight',600).text('dashed: every model’s real accuracy');\\n  s.append('path').attr('d',d3.line().x(d=>x(d[0])).y(d=>y(d[1])).curve(d3.curveStepAfter)(best)).attr('fill','none').attr('stroke',warm).attr('stroke-width',3.5);s.append('circle').attr('cx',x(T)).attr('cy',y(m)).attr('r',7).attr('fill',warm);\\n  say.text(T===1?'One coin-flipping model scored '+(100*m).toFixed(1)+'%. Now try more of them and keep the best.':'Best of '+T+' coin-flipping models: '+(100*m).toFixed(1)+'% on this test set. On fresh data it would score about 50%.');}\\nt.i.on('input',draw);q.i.on('input',draw);b.on('click',()=>{seed=(seed+.137)%1;t.i.node().value=0;draw();});draw();\\n"
}
\`\`\`

With 100 test examples, the best of 1,000 coin flips scores 64%. With 2,000 examples it scores only 53%. A larger test set survives more looking.

[sidenote: The bound assumes the models were decided before anyone saw a score. If each new model is designed in reaction to the last score, the damage can be much worse. That is the problem the reusable holdout was built for.]

### Cross-Validation

Split the data into $k$ folds. For each fold $j$, train on everything else and grade on fold $j$, then average:

$$\\text{CV}_k = \\frac{1}{k}\\sum_{j=1}^{k}\\hat{\\mathcal{L}}_{\\text{fold } j}\\big(\\hat{w}^{(-j)}\\big)$$

Every example is used for testing exactly once, and never by a model that trained on it. There is a small catch.

Each model sees only a share $(k-1)/k$ of the data, so it is a little worse than the final model trained on all of it, and the estimate is slightly pessimistic.

More folds reduce that bias and cost more training runs. The fold scores are not independent either, since their training sets overlap, so treat error bars made from them as rough.

### Leave One Out, for Free

With $k = m$, every fold is one example. That sounds like $m$ fits. For least squares, one fit is enough.

Recall from linear regression that the predictions are $\\hat{y} = Py$. Let $h_i$ be the $i$-th diagonal entry of $P$, which is how strongly example $i$ pulls its own prediction.

Let $\\tilde{y}_i$ be the prediction for example $i$ from the model trained without it.

Put example $i$ back with a new target $\\tilde{y}_i$. The line we fitted without it passes through that point. Its squared error there is zero, so the line remains optimal.

Going from this dataset to the real one changes only target $i$, by $y_i - \\tilde{y}_i$. Predictions are linear in the targets, so prediction $i$ moves by $h_i$ times that:

$$\\hat{y}_i - \\tilde{y}_i = h_i\\,(y_i - \\tilde{y}_i)$$

Rearrange to get the left-out miss from the ordinary one:

$$\\boxed{\\,y_i - \\tilde{y}_i = \\frac{y_i - \\hat{y}_i}{1 - h_i}\\,}$$

An example with a large $h_i$ drags the fit towards itself, so its ordinary miss is the most misleading.

### Work it out by hand

The same five points as in the [linear regression](/topic/linear-regression-article) lesson. Is a line really better than always predicting the average? We grade both by leaving one out.

**Data.** $(1, 2),\\ (2, 4),\\ (3, 5),\\ (4, 4),\\ (5, 5)$

**Step 1: the training scores.** The average is 4, with misses $-2, 0, 1, 0, 1$. Their squares add up to 6, so the mean is $6/5 = 1.2$. The line $\\hat{y} = 2.2 + 0.6\\,x$ has misses $-0.8, 0.6, 1.0, -0.6, -0.2$. Their squares add up to 2.4, so the mean is $0.48$.

**Step 2: leave out the first point, the long way.** The other four points are $(2,4), (3,5), (4,4), (5,5)$, with averages 3.5 and 4.5. Their slope is

$$w = \\frac{(-1.5)(-0.5) + (-0.5)(0.5) + (0.5)(-0.5) + (1.5)(0.5)}{1.5^2 + 0.5^2 + 0.5^2 + 1.5^2} = \\frac{1}{5} = 0.2$$

and the intercept is $4.5 - 0.2 \\times 3.5 = 3.8$. At $x = 1$ this line predicts $4.0$. The true value is 2, so the miss is $-2$, not $-0.8$.

**Step 3: the shortcut.** For a line, $h_i = \\frac{1}{m} + \\frac{(x_i - \\bar{x})^2}{\\sum_j (x_j - \\bar{x})^2}$. For the first point that is $\\frac{1}{5} + \\frac{4}{10} = 0.6$, so the left-out miss is $-0.8 / (1 - 0.6) = -2$. It matches.

**Step 4: all five points.**

| x | h | Miss | Left-out miss | Its square |
|---|---|---|---|---|
| 1 | 0.6 | −0.8 | −2.00 | 4.000 |
| 2 | 0.3 | 0.6 | 0.86 | 0.735 |
| 3 | 0.2 | 1.0 | 1.25 | 1.563 |
| 4 | 0.3 | −0.6 | −0.86 | 0.735 |
| 5 | 0.6 | −0.2 | −0.50 | 0.250 |

The squares add up to 7.28, so the mean is **1.46**.

**Step 5: the average model.** Every $h_i$ is $1/5$, so each miss grows by $1/0.8 = 1.25$. The misses become $-2.5, 0, 1.25, 0, 1.25$, with a mean square of $9.375/5 =$ **1.88**.

**Step 6: compare.**

| Model | Training score | Left-out score |
|---|---|---|
| Always the average | 1.20 | 1.88 |
| Line | 0.48 | 1.46 |

The line still wins, but by much less than the training scores suggested. They said it was 2.5 times better. The honest figure is about 1.3 times.

### Count independent predictions

A retailer holds ten receipts per customer. Suppose each receipt independently has an 80% chance of going into training. A held-out receipt then has probability 0.2 raised to nine of having no sibling in training.

Almost every test customer is familiar. A model that memorizes shoppers can appear excellent on this split. For a new shopper, the model lacks the very information that made it successful.

A customer-level split keeps all ten receipts together. For a forecast about returning customers, a time split can instead provide the history that will really be available.

## In Practice

### Leakage: The Test Set Gets Into Training

**Leakage** means that information which will not be available in real use slipped into training. It rarely looks like a mistake. Below, the features are random numbers and the labels depend on nothing, so no model can do better than 50%. One pipeline picks the 10 most promising features using all the data and *then* cross-validates. Slide to the right:

\`\`\`d3
{
  "width": 760,
  "height": 275,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst m=50,keep=10,F=5,runs=12,lab=d3.range(m).map(i=>i%2);\\nconst pick=(D,d,ids)=>{const sc=[];for(let j=0;j<d;j++){let a=0,b=0,na=0,nb=0;for(const i of ids)if(lab[i]){a+=D[j][i];na++;}else{b+=D[j][i];nb++;}sc.push([Math.abs(a/na-b/nb),j]);}return sc.sort((p,q)=>q[0]-p[0]).slice(0,keep).map(p=>p[1]);};\\nconst score=(D,d,leaky)=>{const all=d3.range(m),first=pick(D,d,all);let ok=0;for(let f=0;f<F;f++){const tr=all.filter(i=>Math.floor(i/10)!==f),te=all.filter(i=>Math.floor(i/10)===f),js=leaky?first:pick(D,d,tr),A=js.map(j=>d3.mean(tr.filter(i=>lab[i]),i=>D[j][i])),B=js.map(j=>d3.mean(tr.filter(i=>!lab[i]),i=>D[j][i]));for(const i of te){let a=0,b=0;js.forEach((j,n)=>{a+=(D[j][i]-A[n])**2;b+=(D[j][i]-B[n])**2;});ok+=+((a<b?1:0)===lab[i]);}}return ok/m;};\\nconst s=svg(box,720,210),x=d3.scaleLinear([0,1],[230,690]),say=status(),c=row(),q=slider(c,'Random features to choose from',1,3.3,.1,1),b=button(c,'New random data',1);let seed=.11;\\nfunction draw(){const d=Math.round(10**q.v),N=d3.randomNormal.source(d3.randomLcg(seed))(0,1);q.o.text(d);const R=d3.range(runs).map(()=>{const D=d3.range(d).map(()=>Float64Array.from({length:m},N));return [score(D,d,true),score(D,d,false)];}),V=[d3.mean(R,r=>r[0]),d3.mean(R,r=>r[1])];\\n  s.selectAll('*').remove();s.append('g').attr('transform','translate(0,165)').call(d3.axisBottom(x).ticks(5).tickFormat(d3.format('.0%'))).style('color',soft).style('font-size','13px');\\n  [['Choose features first,','then cross-validate',warm],['Choose features inside','every round',teal]].forEach((t,i)=>{const Y=30+i*68;s.append('text').attr('x',0).attr('y',Y+14).attr('fill',ink).attr('font-size',16).text(t[0]);s.append('text').attr('x',0).attr('y',Y+34).attr('fill',ink).attr('font-size',16).text(t[1]);s.append('rect').attr('x',x(0)).attr('y',Y).attr('height',42).attr('width',x(V[i])-x(0)).attr('fill',t[2]).attr('fill-opacity',.8);s.append('text').attr('x',x(V[i])-10).attr('y',Y+27).attr('text-anchor','end').attr('fill','var(--background)').attr('font-weight',700).attr('font-size',16).text((100*V[i]).toFixed(0)+'%');});\\n  s.append('line').attr('x1',x(.5)).attr('x2',x(.5)).attr('y1',16).attr('y2',165).attr('stroke',ink).attr('stroke-width',2).attr('stroke-dasharray','5 4');s.append('text').attr('x',x(.5)).attr('y',11).attr('text-anchor','middle').attr('fill',soft).text('the truth: 50%');\\n  s.append('text').attr('x',690).attr('y',203).attr('text-anchor','end').attr('fill',soft).text('reported accuracy');\\n  say.text('50 examples, labels with no connection to the features. Keep the 10 best-looking of '+d+' features. Averaged over '+runs+' datasets.');}\\nq.i.on('input',draw);b.on('click',()=>{seed=(seed+.171)%1;draw();});draw();\\n"
}
\`\`\`

With 2,000 random features, the first pipeline reports almost 90%. Among so many, some match the labels by accident, including the labels of the examples that were meant to be held out.

In 2002 Christophe Ambroise and Geoffrey McLachlan showed that published cancer predictions based on thousands of genes had exactly this flaw.

A 2023 survey by Sayash Kapoor and Arvind Narayanan found leakage problems in field after field of science.

The rule that prevents it: **everything that learns from data belongs inside the training fold**. That includes scaling, filling in missing values, choosing features and removing outliers.

### Split the Way You Will Use It

A random split assumes that tomorrow's examples look like today's, in no particular order. Often they do not. This model predicts a price by copying the closest day it knows:

\`\`\`d3
{
  "width": 760,
  "height": 385,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst N=d3.randomNormal.source(d3.randomLcg(.93))(0,1),Z=[];let v=20;d3.range(120).forEach(i=>{v+=.9*N()+.06;Z.push(v);});\\nconst pickR=new Set(d3.shuffler(d3.randomLcg(.4))(d3.range(120)).slice(0,30));let mode=0;const c=row(),bs=['Random split','Split by time'].map((t,i)=>button(c,t).on('click',()=>{mode=i;draw();}));\\nconst s=svg(box,720,340),x=d3.scaleLinear([0,120],[45,700]),y=d3.scaleLinear([d3.min(Z)-1,d3.max(Z)+1],[290,20]),say=status();\\nfunction draw(){bs.forEach((b,i)=>b.style('background',i===mode?teal:'transparent').style('color',i===mode?'var(--background)':teal).attr('aria-pressed',i===mode));const test=i=>mode?i>=90:pickR.has(i),T=d3.range(120).filter(i=>!test(i)),V=d3.range(120).filter(test);let e=0;\\n  s.selectAll('*').remove();frame(s,x,y,'day','price',6,5);V.forEach(i=>{const j=d3.least(T,t=>Math.abs(t-i)),m=Math.abs(Z[i]-Z[j]);e+=m/V.length;s.append('line').attr('x1',x(i)).attr('x2',x(i)).attr('y1',y(Z[i])).attr('y2',y(Z[j])).attr('stroke',warm).attr('stroke-width',2.5);});\\n  d3.range(120).forEach(i=>s.append('circle').attr('cx',x(i)).attr('cy',y(Z[i])).attr('r',3.8).attr('fill',test(i)?warm:teal));\\n  say.text('Average miss on the 30 orange test days: '+e.toFixed(2)+'. '+(mode?'Every test day lies after the training days, as it will in real use.':'Almost every test day sits next to a training day, so copying the neighbor looks clever.'));}\\ndraw();\\n"
}
\`\`\`

The random split says the average miss is 0.72. Splitting by time says 2.96. Only the second question is the one you will face, because you never get to train on next week.

| Your data | Trap | Better split |
|---|---|---|
| Daily prices, demand, weather | Neighboring days are nearly copies | Train on the past, test on the future |
| Several scans per patient | The model recognizes the patient | Keep each patient on one side |
| Photos from a few cameras | The model learns the camera | Hold out whole cameras |
| A rare class, 1 in 100 | A fold may contain none | Stratify by class |
| The same record entered twice | Test examples are in training | Remove copies before splitting |

### Which Method When

| Situation | Use |
|---|---|
| Plenty of data, or slow training | One split into three piles |
| A few hundred to a few thousand examples | 5 or 10 folds, plus a test set |
| Very few examples | Leave one out, or repeated 10-fold |
| Choosing settings and grading with no spare data | Nested cross-validation: choose inside, grade outside |

### Warning Signs

- A score far better than anyone else's. Suspect leakage first.
- One feature does nearly all the work. Ask whether you would know its value at prediction time.
- The validation score keeps rising while the test score stays still. You are fitting the validation set.
- The test set was "only checked a few times". Then it is a validation set, and you need a new one.

After choosing, it is normal to retrain the winning recipe on *all* the data before using it. The test score then describes a slightly smaller version of your model, which is a fair and usually cautious estimate.

### Write the split as a promise

Finish the sentence “When this model runs, it will see…” with the population and date. Test the split by counting overlapping identifiers and checking the latest timestamp used to construct each training feature.

## Implementation

### Leave One Out, Three Ways

The long way, the shortcut, and scikit-learn, on the worked example:

\`\`\`python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import cross_val_score, LeaveOneOut

x = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([2, 4, 5, 4, 5])

def leave_one_out(make_model):
    misses = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i              # everyone except example i
        model = make_model().fit(x[keep], y[keep])
        misses.append(y[i] - model.predict(x[[i]])[0])
    return np.array(misses)

for name, make in [("average", DummyRegressor), ("line", LinearRegression)]:
    train = np.mean((y - make().fit(x, y).predict(x)) ** 2)
    e = leave_one_out(make)
    print(f"{name:<8} training {train:.3f}   left out {np.mean(e**2):.3f}   misses {e.round(2)}")

# The shortcut: one fit, then divide each miss by 1 - h
X = np.column_stack([np.ones(5), x])
H = X @ np.linalg.inv(X.T @ X) @ X.T
print("shortcut ", ((y - H @ y) / (1 - np.diag(H))).round(2))

# The same thing in scikit-learn
s = cross_val_score(LinearRegression(), x, y, cv=LeaveOneOut(), scoring="neg_mean_squared_error")
print("sklearn  ", round(-s.mean(), 3))
\`\`\`

### Catching a Leak

Pure noise again. The only difference between the two pipelines is *when* the features are chosen:

\`\`\`python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
wrong, right, fresh = [], [], []
for _ in range(20):
    X = rng.normal(size=(50, 1000))        # 50 examples, 1000 features of pure noise
    y = np.repeat([0, 1], 25)              # labels that depend on nothing
    folds = StratifiedKFold(5, shuffle=True, random_state=0)

    # Wrong: the feature chooser has already seen every label
    chooser = SelectKBest(f_classif, k=10).fit(X, y)
    X10 = chooser.transform(X)
    wrong.append(cross_val_score(LogisticRegression(), X10, y, cv=folds).mean())

    # Right: the chooser is part of the model, so it is refitted in every round
    model = make_pipeline(SelectKBest(f_classif, k=10), LogisticRegression())
    right.append(cross_val_score(model, X, y, cv=folds).mean())

    # The truth: brand new examples
    X_new, y_new = rng.normal(size=(1000, 1000)), rng.integers(0, 2, 1000)
    fresh.append(model.fit(X, y).score(X_new, y_new))

print(f"choose first, then cross-validate: {np.mean(wrong):.0%}")
print(f"choose inside every round:         {np.mean(right):.0%}")
print(f"1,000 brand new examples:          {np.mean(fresh):.0%}")
\`\`\`

The wrong way reports 84% on data that contains nothing. The right way lands near 50%, where the brand new examples are. \`make_pipeline\` is the habit to copy: it bundles every step that learns from data, so cross-validation refits all of them each time.

## Test Yourself

\`\`\`quiz
{
  "id": "training-test-data-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "A 1-nearest-neighbor model scores 100% on its training data. What does that tell you?",
      "options": [
        "The classes are easy to separate",
        "Almost nothing, because each example is its own nearest neighbor",
        "The model will do well on new data",
        "The training set is too large"
      ],
      "correctAnswer": 1,
      "explanation": "It would score 100% on random labels too, as long as no two examples share the same features. Only held-out data can tell you more."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "Your test score has an error bar of 4 points with 400 examples. How many examples do you need for 2 points?",
      "options": [
        "800",
        "1,600",
        "4,000",
        "40,000"
      ],
      "correctAnswer": 1,
      "explanation": "The error bar shrinks with the square root of the number of examples, so half the error needs four times the data."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "You standardize each feature using the mean of the whole dataset, then run 5-fold cross-validation. What is wrong?",
      "options": [
        "Nothing",
        "Standardizing is not allowed with cross-validation",
        "The held-out fold helped set the mean, so it influenced training",
        "Five folds are too few"
      ],
      "correctAnswer": 2,
      "explanation": "The effect is often small for scaling and huge for choosing features, but the fix is the same: learn the mean inside each training fold."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "You have ten X-rays from each of 200 patients and want to diagnose new patients. How should you split?",
      "options": [
        "At random by X-ray",
        "By patient, so no patient is on both sides",
        "By date of birth",
        "Use the first X-ray of each patient for testing"
      ],
      "correctAnswer": 1,
      "explanation": "With a random split, the model can do well by recognizing patients it has already seen. New patients will not offer that help."
    },
    {
      "id": "uncertainty-calculation",
      "type": "multiple-choice",
      "question": "How many independent examples would halve the standard error from a test set of 100?",
      "options": [
        "200",
        "150",
        "400"
      ],
      "correctAnswer": 2,
      "explanation": "Standard error scales with the inverse square root of sample size."
    }
  ]
}
\`\`\`

## Summary

**Core ideas:**

- A model is picked because it fits the training data, so its training score is too good on average
- A test set gives an honest estimate only if it influenced no decision
- The error bar on a test score shrinks with $\\sqrt{n}$, so half the error needs four times the data
- Cross-validation lets every example take a turn at being the test

**In practice:**

- Split first, then do everything else inside the training part
- Split by time, person or source if that is how the model will be used
- Be suspicious of results that look too good

**Where to go next:**

- [Overfitting](/topic/overfitting-article), for what causes the gap you can now measure
- [Regularization](/topic/regularization-article), for a knob to tune with your validation set

## Glossary

- **Validation set**. Examples used to choose between models.
- **Test set**. Examples reserved for evaluating the final choice.

## References

### The Originals

- Stone, M. (1974). [Cross-Validatory Choice and Assessment of Statistical Predictions](https://doi.org/10.1111/j.2517-6161.1974.tb00994.x). *Journal of the Royal Statistical Society, Series B*, 36(2), 111-133. **Start here:** the first three pages tell the whole early history.

- Larson, S. C. (1931). [The Shrinkage of the Coefficient of Multiple Correlation](https://doi.org/10.1037/h0072400). *Journal of Educational Psychology*, 22(1), 45-55.

- Highleyman, W. H. (1962). [The Design and Analysis of Pattern Recognition Experiments](https://doi.org/10.1002/j.1538-7305.1962.tb02426.x). *Bell System Technical Journal*, 41(2), 723-744.

- Hoeffding, W. (1963). [Probability Inequalities for Sums of Bounded Random Variables](https://doi.org/10.1080/01621459.1963.10500830). *Journal of the American Statistical Association*, 58(301), 13-30.

- Geisser, S. (1975). [The Predictive Sample Reuse Method with Applications](https://doi.org/10.1080/01621459.1975.10479865). *Journal of the American Statistical Association*, 70(350), 320-328.

### What Came After

- Kohavi, R. (1995). [A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection (PDF)](https://www.ijcai.org/Proceedings/95-2/Papers/016.pdf). *IJCAI*, 1137-1143.

- Ambroise, C., & McLachlan, G. J. (2002). [Selection Bias in Gene Extraction on the Basis of Microarray Gene-Expression Data](https://doi.org/10.1073/pnas.102102699). *PNAS*, 99(10), 6562-6566.

- Dwork, C., et al. (2015). [The Reusable Holdout: Preserving Validity in Adaptive Data Analysis](https://doi.org/10.1126/science.aaa9375). *Science*, 349(6248), 636-638. A longer version is [free on arXiv](https://arxiv.org/abs/1506.02629).

- Recht, B., Roelofs, R., Schmidt, L., & Shankar, V. (2019). [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811) *ICML*.

- Kapoor, S., & Narayanan, A. (2023). [Leakage and the Reproducibility Crisis in Machine-Learning-Based Science](https://doi.org/10.1016/j.patter.2023.100804). *Patterns*, 4(9), 100804.

### The History

- Arlot, S., & Celisse, A. (2010). [A Survey of Cross-Validation Procedures for Model Selection](https://arxiv.org/abs/0907.4728). *Statistics Surveys*, 4, 40-79.

- Munson, J. H., Duda, R. O., & Hart, P. E. (1968). [Experiments with Highleyman's Data (PDF)](https://www.gwern.net/doc/ai/highleyman/1968-munson.pdf). *IEEE Transactions on Computers*, C-17(4), 399-401. The source of the 2.1% and 41.7% above.

- Hardt, M., & Recht, B. [Patterns, Predictions, and Actions](https://arxiv.org/abs/2102.05242). The chapter on datasets tells the story of Highleyman's cards.

## Related Concepts

Make your own split in the [ML Lab](/ml-lab). If the score changes sharply across splits, use [cross-validation](/topic/cross-validation-article) and check for [overfitting](/topic/overfitting-article).
`;export{t as default};
