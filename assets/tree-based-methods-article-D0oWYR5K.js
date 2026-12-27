const e=`---
id: tree-based-methods-article
title: "Decision Trees"
description: Which question should a decision tree ask first, and when should it stop?
searchDescription: "Build a decision tree from 233 simulated loans. Compare Gini impurity, trace a prediction through the branches and see how pruning limits overfitting."
heroImage: /images/tree.svg
duration: 45
difficulty: intermediate
authors:
  - name: Arun Ayyar
    github: oldmonkABA
date: 2026-06-16
tags:
  - machine-learning
  - classification
  - regression
timeline:
  - year: 1963
    title: AID
    description: The first published regression tree
    authors:
      - Morgan
      - Sonquist
  - year: 1984
    title: CART
    description: Classification and Regression Trees formalised
    authors:
      - Breiman
      - Friedman
      - Olshen
      - Stone
  - year: 1986
    title: ID3
    description: Information-gain decision tree induction
    authors:
      - Quinlan
---

# Decision Trees

## Prerequisites

[Probability](/topic/probability-article) · [Entropy](/topic/entropy-article) · [Overfitting](/topic/overfitting-article)

## Evolution

### 1963: Automatic Interaction Detection

James Morgan and John Sonquist worked with large household surveys.

They wanted to know which combinations of age, education and occupation mattered, and the usual methods assumed that each one simply adds its own effect.

Their program, **Automatic Interaction Detection** (AID), did something new. It tried every question, kept the one that best separated the answers, and repeated the search on each half. It is the first published regression tree. In 1972 Robert Messenger and Lewis Mandell extended the idea to classes.

Statisticians were not convinced. Simulations that year showed that AID could **overfit** badly: it kept splitting until it was describing noise.

### 1984: Classification and Regression Trees

Leo Breiman, Jerome Friedman, Richard Olshen and Charles Stone dealt with overfitting in their book *Classification and Regression Trees*, known as **CART**. Earlier programs tried to guess when to stop. CART grows a tree that is too large and then cuts it back, using cross-validation to choose the size. scikit-learn's trees are based on CART, with Gini impurity as the default score.

### 1986: ID3

The 1986 paper on decision tree induction grew out of earlier work on chess. In 1979, Ross Quinlan was tackling a different problem.

Donald Michie had set a challenge: look only at patterns on a chessboard, and decide whether the side with the knight loses a certain endgame within a fixed number of moves.

Quinlan's answer was **ID3**. It built on an earlier program by Earl Hunt, and chose each question by how much it reduces **entropy**, the measure from information theory. From a training set of 20% of the positions, its trees classified over 84% of the unseen ones correctly. His 1986 paper made the method widely known, and **C4.5** followed in 1993.

## Intuition

### Introduction

A bank receives a loan application. The applicant has a steady job, rents his home and has missed a payment in the past.

A credit analyst wants to estimate whether the applicant will repay the loan. The bank has **233 past loans** to learn from. In this simulated sample, 148 borrowers repaid and 85 defaulted.

If the analyst predicted repayment every time, he would be right more often than wrong. He would also miss every default.

Which question would help him most?

### Splitting the Data

Each dot represents a past loan. **Steady job?** moves the dots into two groups. What would the analyst predict for each group if he went with its majority?

\`\`\`learninglab
{"kind":"loan-split"}
\`\`\`

Among the 141 borrowers with a steady job, 118 repaid. Among the 92 without one, 62 defaulted.

The first group gives 23 errors and the second gives 30. Asking a single question cuts the mistakes from **85 to 53**.

### Choosing a Question

Would another question work better?

| First question | Errors on the 233 loans |
| --- | --- |
| Steady job? | 53 |
| Missed a payment? | 55 |
| Owns a home? | 76 |

The first two choices are close. Counting mistakes gives a useful first impression. A tree can also detect changes in the mix of a group even when its majority stays the same. That distinction matters at the next step.

### Growing the Tree

The first question is the **root**. Each answer leads to a **branch**.

With **Steady job?** selected, **Follow Yes** keeps only the 141 borrowers who reached that branch. What happens when the next question is **Missed a payment?**

- Among borrowers who had missed a payment, 28 of 48 repaid.
- Among those who had never missed one, 90 of 93 repaid.

Both groups still predict repayment. The number of mistakes stays at 23. Yet one group is almost unanimous and the other is close to evenly split.

That second question has uncovered a group where a third question could help.

### Making a Prediction

The applicant has a steady job and has missed a payment. He reaches the group of 48. He rents his home, so the next answer is **No**.

\`\`\`learninglab
{"kind":"loan-path"}
\`\`\`

His path ends at a **leaf** with 20 past loans. Eight borrowers repaid and twelve defaulted. The majority prediction is **default**.

At a maximum depth of two, the same applicant stops among the 48 borrowers. The prediction changes to **repaid**. Which prediction is more dependable on new loans?

### Overfitting

A small leaf can look convincing by accident. A tree with access to a unique filing number could eventually put every training loan in a group of its own.

It would make no mistakes on those loans. The filing number would tell the analyst nothing about the next applicant.

### Pruning

A depth limit stops the tree while it grows. **Pruning** starts with a grown tree and removes branches whose improvement is too small to justify their complexity.

On the branch with 90 repayments out of 93, the homeowners repaid 60 out of 62 loans. Renters repaid 30 out of 31. Those fractions are identical. Another question adds no information here.

### Limitations

A leaf summarises borrowers who shared the same answers. It cannot explain why a particular borrower defaulted. A change to just one old record can even change which question comes first.

### Numeric Features

The three bank questions have yes-or-no answers. A numerical feature needs a cut. The playground isolates that idea with a separate set of fourteen points.

\`\`\`treeplayground
{
  "points": [
    {"x": 1, "y": 2, "label": "A"},
    {"x": 2, "y": 4, "label": "A"},
    {"x": 1.5, "y": 6, "label": "A"},
    {"x": 3, "y": 3, "label": "A"},
    {"x": 2.5, "y": 7, "label": "A"},
    {"x": 4, "y": 5, "label": "A"},
    {"x": 7, "y": 2, "label": "A"},
    {"x": 8, "y": 1.5, "label": "A"},
    {"x": 7, "y": 8, "label": "B"},
    {"x": 8, "y": 6, "label": "B"},
    {"x": 9, "y": 9, "label": "B"},
    {"x": 6, "y": 7, "label": "B"},
    {"x": 8.5, "y": 7.5, "label": "B"},
    {"x": 7.5, "y": 5.5, "label": "B"}
  ]
}
\`\`\`

A vertical cut at 5 isolates six circles on the left. A horizontal cut at 4 on the right separates the remaining circles from the squares. The second cut stops at the first because only the right branch receives that question.

In **Predict** mode, a new point follows the highlighted path. The **XOR** example shows a limitation of choosing the best immediate split. A useful second cut may require a first cut that gains nothing.

## Mathematics

### The Loan Records

A bank has 233 simulated loans with known outcomes. Of those, 148 were repaid and 85 ended in default. The candidate questions concern steady employment, home ownership and a missed payment before the application.

The figure opens with the steady-job split. The number beneath each question measures how mixed the two resulting groups are.

\`\`\`learninglab
{"kind":"loan-math"}
\`\`\`

| Steady job? | Repaid | Defaulted | Total |
| --- | --- | --- | --- |
| Yes | 118 | 23 | 141 |
| No | 30 | 62 | 92 |

### Gini Impurity

Suppose the analyst draws a loan at random, replaces it and draws again. How often will the outcomes differ?

If p is the fraction repaid, repayment followed by default has probability p(1 − p). The reverse order is equally likely. Their sum is the **Gini impurity**.

$$G=2p(1-p)=1-p^2-(1-p)^2$$

For the full sample this is 2 × 148 × 85 / 233² ≈ **0.4634**. A pure group scores zero. An even two-class split scores 0.5. With several classes, the same calculation subtracts the probability of drawing the same class twice from one.

$$G=1-\\sum_k p_k^2$$

### Weighted Gini

The two groups have different sizes. A random loan is more likely to land in the group of 141, so that group gets more weight.

$$G_{\\text{yes}}=2\\frac{118}{141}\\frac{23}{141}\\approx0.2730$$

$$G_{\\text{no}}=2\\frac{30}{92}\\frac{62}{92}\\approx0.4395$$

$$G_{\\text{split}}=\\frac{141}{233}G_{\\text{yes}}+\\frac{92}{233}G_{\\text{no}}\\approx0.3388$$

| Question | Weighted Gini |
| --- | --- |
| Steady job? | 0.3388 |
| Missed a payment? | 0.3428 |
| Owns a home? | 0.4140 |

The smallest score wins. The first split lowers impurity by about **0.1247**, calculated before rounding.

### Recursion

Each node shows repayments first and defaults second. **Next** grows the tree one decision at a time. The bars compare each remaining question with **No split**, the Gini of the highlighted node.

\`\`\`d3
{
  "width": 760,
  "height": 480,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','8px').style('align-items','center').style('padding','10px 0');\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','7px 10px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst C=[['Y','Y','N',60,2],['Y','N','N',30,1],['N','Y','N',18,4],['N','N','N',6,14],['Y','Y','Y',20,8],['Y','N','Y',8,12],['N','Y','Y',4,16],['N','N','Y',2,28]];\\nconst FI={job:0,home:1,miss:2},FN={job:'Steady job?',home:'Owns a home?',miss:'Missed a payment?'};\\nconst cnt=cond=>{let r=0,d=0;C.forEach(c=>{if(Object.entries(cond).every(([f,v])=>c[FI[f]]===v)){r+=c[3];d+=c[4];}});return [r,d];};\\nconst gini=([r,d])=>{const n=r+d;return n?1-(r/n)**2-(d/n)**2:0;};\\nconst wg=(cond,f)=>{const a=cnt({...cond,[f]:'Y'}),b=cnt({...cond,[f]:'N'}),n=a[0]+a[1]+b[0]+b[1];return {f,a,b,w:((a[0]+a[1])*gini(a)+(b[0]+b[1])*gini(b))/n};};\\nconst T={root:{c:{},x:362,y:40},jY:{c:{job:'Y'},x:188,y:125,p:'root',e:'Yes'},jN:{c:{job:'N'},x:536,y:125,p:'root',e:'No'},\\n jYmN:{c:{job:'Y',miss:'N'},x:265,y:215,p:'jY',e:'No'},jYmY:{c:{job:'Y',miss:'Y'},x:110,y:215,p:'jY',e:'Yes'},\\n jYmYhY:{c:{job:'Y',miss:'Y',home:'Y'},x:60,y:305,p:'jYmY',e:'Yes'},jYmYhN:{c:{job:'Y',miss:'Y',home:'N'},x:160,y:305,p:'jYmY',e:'No'},\\n jNmN:{c:{job:'N',miss:'N'},x:642,y:215,p:'jN',e:'No'},jNmY:{c:{job:'N',miss:'Y'},x:430,y:215,p:'jN',e:'Yes'},\\n jNmNhY:{c:{job:'N',miss:'N',home:'Y'},x:590,y:305,p:'jNmN',e:'Yes'},jNmNhN:{c:{job:'N',miss:'N',home:'N'},x:695,y:305,p:'jNmN',e:'No'},\\n jNmYhY:{c:{job:'N',miss:'Y',home:'Y'},x:380,y:305,p:'jNmY',e:'Yes'},jNmYhN:{c:{job:'N',miss:'Y',home:'N'},x:480,y:305,p:'jNmY',e:'No'}};\\nObject.values(T).forEach(n=>n.k=cnt(n.c));\\nconst kids=id=>Object.keys(T).filter(k=>T[k].p===id);\\nconst g3=v=>v.toFixed(4);\\nconst steps=[\\n {n:'root',f:['job','miss','home'],t:(n,cs)=>'The sample has 233 loans. '+n.k[0]+' repaid, '+n.k[1]+' defaulted. Gini '+g3(gini(n.k))+'. <b>Steady job?</b> wins narrowly, '+g3(cs[0].w)+' against '+g3(cs[1].w)+'.'},\\n {n:'root',split:'job',t:()=>'So the root asks <b>Steady job?</b> Each branch now holds only the applicants who answered that way.'},\\n {n:'jY',f:['miss','home'],t:(n,cs)=>'The next comparison uses only the <b>steady job</b> branch ('+n.k[0]+' / '+n.k[1]+', Gini '+g3(gini(n.k))+'). Only the remaining questions compete. <b>Missed a payment?</b> wins with '+g3(cs[0].w)+'.'},\\n {n:'jY',split:'miss',t:()=>'Split on <b>Missed a payment?</b>'},\\n {n:'jYmN',f:['home'],t:(n,cs)=>'Among borrowers with a steady job and no missed payments, '+n.k[0]+' repaid, '+n.k[1]+' defaulted. Splitting on home gives '+cs[0].a.join(' / ')+' and '+cs[0].b.join(' / ')+'. Both groups have the same repayment rate. The weighted Gini stays at '+g3(cs[0].w)+', so this node becomes a <b>leaf</b>.'},\\n {n:'jYmN',leaf:1,t:()=>'90 of the 93 loans were repaid. The leaf predicts <b>Repaid</b>.'},\\n {n:'jYmY',f:['home'],split:'home',t:(n,cs)=>'Steady job but a missed payment is a toss-up ('+n.k.join(' / ')+', Gini '+g3(gini(n.k))+'). Home ownership lowers it to '+g3(cs[0].w)+', so split.'},\\n {n:'jN',f:['miss','home'],t:(n,cs)=>'Now the <b>no steady job</b> branch ('+n.k.join(' / ')+'). Again <b>Missed a payment?</b> wins, '+g3(cs[0].w)+' against '+g3(cs[1].w)+'. Each branch chooses its own question.'},\\n {n:'jN',split:'miss',t:()=>'Split on <b>Missed a payment?</b>'},\\n {n:'jNmN',f:['home'],split:'home',t:(n,cs)=>'Borrowers without a steady job who never missed a payment account for '+n.k[0]+' repayments and '+n.k[1]+' defaults. Home ownership drops Gini from '+g3(gini(n.k))+' to '+g3(cs[0].w)+'. Split.'},\\n {n:'jNmY',f:['home'],split:'home',weak:1,t:(n,cs)=>'This branch contains borrowers without a steady job who missed a payment. Home ownership lowers Gini only from '+g3(gini(n.k))+' to '+g3(cs[0].w)+', and <b>both children still predict Default</b>. A sufficiently high minimum impurity decrease would prevent this split.'},\\n {n:null,t:()=>'The finished tree has seven leaves. Each predicts the majority outcome among the loans that reached it.'}];\\nconst view=box.attr('data-tree-builder','').append('div').attr('tabindex',0).attr('role','region').attr('aria-label','Loan tree, scroll sideways to explore branches').style('overflow-x','auto');\\nconst s=svg(view,760,350).style('min-width','740px'),c=row(),prev=button(c,'◀ Back',0),next=button(c,'Next ▶',1),restart=button(c,'Restart',0),lab=c.append('span').style('color',soft),bar=svg(box,760,150),say=status();\\nlet at=0;\\nrestart.on('click',()=>{at=0;draw();});\\nfunction state(i){const st={root:'shown'},sp={},weak={};for(let j=0;j<=i;j++){const x=steps[j];if(x.split){st[x.n]='split';sp[x.n]=x.split;if(x.weak)weak[x.n]=1;kids(x.n).forEach(k=>st[k]='shown');}if(x.leaf)st[x.n]='leaf';}\\n  if(steps[i].n===null)Object.keys(st).forEach(k=>{if(st[k]==='shown')st[k]='leaf';});return {st,sp,weak};}\\nfunction draw(){const x=steps[at],{st,sp,weak}=state(at);s.selectAll('*').remove();bar.selectAll('*').remove();\\n  Object.entries(T).forEach(([id,n])=>{if(!st[id]||!n.p)return;const P=T[n.p];s.append('line').attr('x1',P.x).attr('y1',P.y+40).attr('x2',n.x).attr('y2',n.y-22).attr('stroke',weak[n.p]?warm:soft).attr('stroke-width',1.5).attr('stroke-dasharray',weak[n.p]?'5 4':null);s.append('text').attr('x',(P.x+n.x)/2+(n.e==='Yes'?-6:6)).attr('y',(P.y+40+n.y-22)/2).attr('text-anchor',n.e==='Yes'?'end':'start').attr('font-size','11px').attr('fill',soft).text(n.e);});\\n  Object.entries(T).forEach(([id,n])=>{if(!st[id])return;const [r,d]=n.k,w=88,f=x.n===id,leaf=st[id]==='leaf',maj=r>=d?teal:warm,g=s.append('g');\\n    g.append('rect').attr('x',n.x-w/2).attr('y',n.y-22).attr('width',w).attr('height',44).attr('rx',7).attr('fill',leaf?maj:'var(--background)').attr('fill-opacity',leaf?.18:1).attr('stroke',f?ink:(leaf?maj:rule)).attr('stroke-width',f?3:1.3);\\n    g.append('text').attr('x',n.x).attr('y',n.y-6).attr('text-anchor','middle').attr('font-size','12px').attr('font-weight',700).attr('fill',ink).text(r+' / '+d);\\n    g.append('rect').attr('x',n.x-36).attr('y',n.y+1).attr('width',72*r/(r+d)).attr('height',6).attr('fill',teal);g.append('rect').attr('x',n.x-36+72*r/(r+d)).attr('y',n.y+1).attr('width',72*d/(r+d)).attr('height',6).attr('fill',warm);\\n    g.append('text').attr('x',n.x).attr('y',n.y+18).attr('text-anchor','middle').attr('font-size','11px').attr('fill',soft).text(leaf?(r>=d?'→ Repaid':'→ Default'):'Gini '+g3(gini(n.k)));\\n    if(sp[id])g.append('text').attr('x',n.x).attr('y',n.y+34).attr('text-anchor','middle').attr('font-size','11px').attr('font-weight',700).attr('fill',teal).text(FN[sp[id]]);});\\n  s.append('text').attr('x',8).attr('y',16).attr('font-size','11px').attr('fill',soft).text('repaid / defaulted');\\n  const bw=Math.max(310,Math.min(760,box.node().clientWidth));let cs=[];if(x.f){const n=T[x.n];cs=x.f.map(f=>wg(n.c,f)).sort((a,b)=>a.w-b.w);const rows=[{l:'No split',w:gini(n.k),base:1},...cs.map(q=>({l:FN[q.f],w:q.w}))],sx=d3.scaleLinear([0,.5],[134,bw-55]);\\n    bar.append('text').attr('x',8).attr('y',16).attr('font-size','12px').attr('fill',soft).text('Weighted Gini after each question (lower is better)');\\n    rows.forEach((q,i)=>{const yy=30+i*28,best=!q.base&&i===1&&q.w<rows[0].w-1e-9;bar.append('text').attr('x',126).attr('y',yy+14).attr('text-anchor','end').attr('font-size','12px').attr('fill',ink).text(q.l);bar.append('rect').attr('x',134).attr('y',yy).attr('width',Math.max(1,sx(q.w)-134)).attr('height',20).attr('fill',q.base?soft:(best?teal:rule)).attr('fill-opacity',q.base?.35:1);bar.append('text').attr('x',sx(q.w)+6).attr('y',yy+14).attr('font-size','12px').attr('font-weight',best?700:400).attr('fill',ink).text(g3(q.w));});\\n    bar.append('line').attr('x1',sx(gini(n.k))).attr('x2',sx(gini(n.k))).attr('y1',26).attr('y2',30+rows.length*28).attr('stroke',soft).attr('stroke-dasharray','3 3');}\\n  bar.attr('viewBox','0 0 '+bw+' '+(x.f?40+(x.f.length+1)*28:1)).style('display',x.f?'block':'none');\\n  lab.text('Step '+(at+1)+' of '+steps.length);prev.attr('disabled',at===0?true:null).style('opacity',at===0?.4:1);next.attr('disabled',at===steps.length-1?true:null).style('opacity',at===steps.length-1?.4:1);\\n  const el=view.node();el.scrollLeft=(x.n?T[x.n].x:380)*el.scrollWidth/760-el.clientWidth/2;say.html(x.t(x.n?T[x.n]:null,cs));}\\nprev.on('click',()=>{if(at>0){at--;draw();}});next.on('click',()=>{if(at<steps.length-1){at++;draw();}});draw();\\n"
}
\`\`\`

In step 3, only the 141 loans with steady employment enter the next calculation. The parent impurity is now 0.2730.

| Next question | Weighted Gini | Majority errors |
| --- | --- | --- |
| No split | 0.2730 | 23 |
| Missed a payment? | 0.2067 | 23 |
| Owns a home? | 0.2635 | 23 |

The missed-payment split wins despite leaving the error count unchanged. It creates a group of 48 where home ownership separates 20 repayments out of 28 from 8 out of 20. The majority changes in the second leaf.

In step 5, homeowners and renters have identical repayment rates (60/62 and 30/31). Gini stays the same, so the branch stops. In step 11, Gini falls slightly even though both new leaves predict default.

### Entropy

Another measure of impurity is [entropy](/topic/entropy-article). With logarithms to base two, its unit is the bit.

$$H=-\\sum_k p_k\\log_2 p_k$$

The full sample has entropy 0.947 bits. After the employment split the child entropies are 0.642 and 0.911. The drop in weighted entropy is **information gain**.

$$0.947-\\frac{141}{233}(0.642)-\\frac{92}{233}(0.911)\\approx0.199$$

Both criteria choose steady employment here. Other datasets can produce different rankings.

### Numeric Thresholds

In the geometric example, the adjacent horizontal coordinates 4 and 6 leave a gap. Their midpoint, 5, is one candidate cut. A tree can sort the distinct values, test the gaps and keep the best split.

The left side contains six circles. The right side contains two circles and six squares. The weighted Gini is

$$\\frac{6}{14}(0)+\\frac{8}{14}\\left(2\\frac28\\frac68\\right)=\\frac{3}{14}$$

### Regression Trees

A regression tree trained with [squared error](/topic/loss-functions-article) predicts the mean in each leaf. Coding repayment as 1 and default as 0 makes the connection visible. In the applicant’s leaf, the mean is 8/20 = **0.40**.

For these binary targets the average squared error around the leaf mean is p(1 − p), exactly half the Gini impurity. Both criteria rank these cuts in the same order. For a continuous target, such as the amount repaid, the regression tree still uses the mean.

## In Practice

### Tree Instability

The bank discovers that loan 136 was marked as repaid by mistake. The borrower actually defaulted. Can changing one outcome out of 233 change the first question the tree asks?

\`\`\`learninglab
{"kind":"loan-correction"}
\`\`\`

The ring marks loan 136. When its outcome changes, the tree recalculates the weighted Gini for each question.

| First question | Original Gini | Corrected Gini |
| --- | --- | --- |
| Steady job? | 0.3388 | 0.3445 |
| Missed a payment? | 0.3428 | 0.3401 |

The two scores were only 0.0040 apart. After the correction, **Missed a payment?** replaces **Steady job?** at the root. A small change in the training data can reshape the tree. This is called **tree instability**.

This sensitivity motivates [bagging](/topic/bagging-article). Several trees learn from different samples of the records, then combine their predictions.

### Depth and Overfitting

With just the three original questions, the tree reaches about 85% mean accuracy across five validation folds at depth three. What if the analyst mistakenly includes a randomly assigned filing number as a fourth feature?

The following experiment uses the original 233 outcomes. The slider shows results from the Python example. Training accuracy measures the fit on all 233 records. Validation accuracy averages five fits, each evaluated on loans omitted from that fit.

\`\`\`learninglab
{"kind": "experiment", "control": "Maximum depth", "output": "Leaves", "labels": ["Training (%)", "Validation (%)"], "rows": [[1, 77.3, 73.4, 2], [2, 79.8, 79.8, 4], [3, 85.0, 79.8, 8], [4, 88.4, 80.2, 15], [5, 89.3, 80.2, 25], [6, 94.0, 77.7, 36], [7, 94.8, 77.2, 43], [8, 97.4, 77.2, 49], [9, 97.9, 77.2, 53], [10, 99.1, 76.8, 56], [11, 99.1, 76.8, 57], [12, 99.6, 77.6, 58], [13, 99.6, 77.6, 59], [14, 100.0, 77.6, 60]]}
\`\`\`

At depth four, the tree has 15 leaves and validation accuracy is about 80.2%. At depth fourteen, it has 60 leaves and gets every training loan right. Validation accuracy falls to **77.6%**.

The filing numbers are arbitrary. The first fix is to remove that column.

### Pruning and Validation

A minimum leaf size prevents tiny groups from forming. Cost-complexity pruning gives each extra leaf a penalty. If removing a branch saves more in penalties than it costs in fit, the simpler tree wins.

The analyst can compare penalty values on the same validation folds. A later batch of loans, untouched during selection, is needed for a final performance estimate.

### Prediction Errors

A missed default and a false alarm have different consequences. A [confusion matrix](/topic/confusion-matrix-article) counts both. Only information available at application time belongs in the model. The missed-payment question refers to earlier loans.

## Implementation

### Comparing Questions

The eight rows below cover every possible combination of the three answers. Each row ends with the numbers repaid and defaulted. Expanding the counts gives the same 233 dots as the figure.

The Python blocks run in order in one notebook. The first block calculates the split scores directly.

\`\`\`python
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Job, home, missed payment, repaid count, default count
groups = [(1,1,0,60,2), (1,0,0,30,1), (0,1,0,18,4), (0,0,0,6,14),
          (1,1,1,20,8), (1,0,1,8,12), (0,1,1,4,16), (0,0,1,2,28)]
rows = [(j,h,m,y) for j,h,m,r,d in groups for y in [1]*r + [0]*d]
X, y = np.array(rows)[:, :3], np.array(rows)[:, 3]
names = ["job", "home", "missed"]

def gini(labels):
    p = labels.mean()
    return 2 * p * (1 - p)

def compare(labels):
    for name, column in zip(names, X.T):
        children = [labels[column == v] for v in (1, 0)]
        score = sum(len(c)*gini(c) for c in children) / len(labels)
        print(name, round(score, 4))

compare(y)
corrected = y.copy()
corrected[135] = 0  # Record 136
compare(corrected)
\`\`\`

The smallest score moves from **job** to **missed** after the correction. The original labels remain available for the next experiment.

### Fitting the Tree

The applicant has a steady job, rents his home and previously missed a payment. The input is [1, 0, 1]. A tiny positive minimum improvement keeps the solver from splitting groups with identical repayment rates because of rounding.

\`\`\`python
case = [[1, 0, 1]]
folds = StratifiedKFold(5, shuffle=True, random_state=42)
for depth in (1, 2, 3):
    tree = DecisionTreeClassifier(max_depth=depth, min_impurity_decrease=1e-10,
                                  random_state=42)
    tree.fit(X, y)
    count = tree.tree_.n_node_samples[tree.apply(case)[0]]
    print(depth, count, tree.predict_proba(case)[0, 1].round(3))
    accuracy = cross_val_score(tree, X, y, cv=folds)
    print("Training", round(tree.score(X, y), 3),
          "Validation", accuracy.mean().round(3))

print(export_text(tree, feature_names=names))
tree.fit(X, corrected)
print("Corrected root", names[tree.tree_.feature[0]])
\`\`\`

The path visits groups of 141, 48 and 20. At the last step the repayment fraction falls from 58.3% to 40%. In the printed rules, a test such as job ≤ 0.5 means the answer is No.

### The Filing Number

The random permutation assigns a unique code to each row. The folds stay fixed as the depth changes. Each output row gives the depth limit, leaf count, training percentage and mean validation percentage. Tied splits can vary across library versions.

\`\`\`python
codes = np.random.default_rng(42).permutation(len(y))
extended = np.column_stack([X, codes])
for depth in range(1, 15):
    tree = DecisionTreeClassifier(max_depth=depth, min_impurity_decrease=1e-10,
                                  random_state=42)
    tree.fit(extended, y)
    accuracy = cross_val_score(tree, extended, y, cv=folds)
    print(depth, tree.get_n_leaves(), round(100 * tree.score(extended, y), 1),
          (100 * accuracy.mean()).round(1))
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "gini-quiz",
  "title": "Choosing a Split",
  "description": "Each answer includes its reasoning.",
  "questions": [
    {
      "id": "g1",
      "type": "multiple-choice",
      "question": "Of 233 loans, 148 were repaid. How many mistakes does a single majority prediction make?",
      "options": [
        "85",
        "148",
        "233"
      ],
      "correctAnswer": 0,
      "explanation": "Every loan is labelled repaid, so the 85 defaults are missed."
    },
    {
      "id": "g2",
      "type": "multiple-choice",
      "question": "The employment split scores 0.3388 and the missed-payment split scores 0.3428. Which produces the greater reduction in Gini?",
      "options": [
        "Missed payment",
        "Steady job",
        "They tie"
      ],
      "correctAnswer": 1,
      "explanation": "The parent impurity is the same. The lower weighted child impurity gives the greater reduction."
    },
    {
      "id": "g3",
      "type": "multiple-choice",
      "question": "A numeric feature has adjacent values 4 and 6. Which midpoint can separate them?",
      "options": [
        "3",
        "5",
        "7"
      ],
      "correctAnswer": 1,
      "explanation": "The midpoint is (4 + 6) / 2 = 5."
    }
  ],
  "passingScore": 67,
  "feedbackOnPass": "The figures show how the same rules apply to other branches.",
  "feedbackOnFail": "The worked splits in Mathematics show the counts behind each decision."
}
\`\`\`

\`\`\`quiz
{
  "id": "trees-final-quiz",
  "title": "Predictions",
  "description": "Each answer includes its reasoning.",
  "questions": [
    {
      "id": "f1",
      "type": "multiple-choice",
      "question": "The steady-job branch splits into groups with 28 of 48 and 90 of 93 repaid. Why can Gini fall while both groups predict repayment?",
      "options": [
        "Both groups are pure",
        "The mix changes even when the majority does not",
        "Gini counts errors only"
      ],
      "correctAnswer": 1,
      "explanation": "The second group is nearly pure. Majority labels alone hide that change."
    },
    {
      "id": "leaf-mean",
      "question": "A leaf holds eight repayments coded 1 and twelve defaults coded 0. What does a squared-error regression tree predict?",
      "type": "multiple-choice",
      "options": [
        "0.4",
        "0.6",
        "1"
      ],
      "correctAnswer": 0,
      "explanation": "The mean is 8 divided by 20."
    }
  ],
  "passingScore": 75,
  "feedbackOnPass": "The figures show how the same rules apply to other branches.",
  "feedbackOnFail": "The worked splits in Mathematics show the counts behind each decision."
}
\`\`\`

\`\`\`quiz
{
  "id": "tree-apply",
  "title": "Validation",
  "description": "Each answer includes its reasoning.",
  "passingScore": 66,
  "feedbackOnPass": "The figures show how the same rules apply to other branches.",
  "feedbackOnFail": "The worked splits in Mathematics show the counts behind each decision.",
  "questions": [
    {
      "id": "tree-apply0",
      "type": "multiple-choice",
      "question": "A branch contains 90 repayments among 93 loans. A split gives 60 of 62 and 30 of 31. How much does Gini fall?",
      "options": [
        "0.5",
        "0.1",
        "Zero"
      ],
      "correctAnswer": 2,
      "explanation": "Both branches have the same repayment fraction as the parent."
    },
    {
      "id": "tree-apply1",
      "type": "multiple-choice",
      "question": "Training accuracy reaches 100% with random filing numbers. Validation accuracy falls. What deserves investigation first?",
      "options": [
        "Whether the code lets the tree memorise rows",
        "Whether to add more random codes",
        "Whether to tune on the final test sample"
      ],
      "correctAnswer": 0,
      "explanation": "A random identifier can isolate past outcomes without predicting new ones."
    },
    {
      "id": "gini-calculation",
      "type": "multiple-choice",
      "question": "A single corrected outcome changes the root. What follows?",
      "options": [
        "Every prediction changes",
        "The first two questions had similar scores",
        "The new tree must generalise better"
      ],
      "correctAnswer": 1,
      "explanation": "The scores were close enough for one correction to reverse their order. Some paths can still give the same answer."
    }
  ]
}
\`\`\`

## Summary

A decision tree chooses a question, separates the records and repeats the search within each branch. The applicant follows a single path. The reliability of that path depends on how well it predicts outcomes beyond the training records.

## Glossary

- **Stump** — a tree with one split.
- **Leaf** — a terminal node containing a prediction.
- **Impurity** — a measure of how mixed the labels are in a node.
- **Bootstrap** — a sample drawn with replacement.

- **Pruning** — removing branches from a grown tree.

## References

### The Originals

- Morgan, J. N., & Sonquist, J. A. (1963). [Problems in the Analysis of Survey Data, and a Proposal](https://doi.org/10.1080/01621459.1963.10500855). *Journal of the American Statistical Association*, 58(302), 415-434.

- Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984). *Classification and Regression Trees*. Wadsworth.

- Quinlan, J. R. (1986). [Induction of Decision Trees](https://doi.org/10.1007/BF00116251). *Machine Learning*, 1(1), 81-106. **Start here:** clear, with a small example you can follow by hand.

### The History

- Loh, W.-Y. (2014). [Fifty Years of Classification and Regression Trees (PDF)](https://pages.stat.wisc.edu/~loh/treeprogs/guide/LohISI14.pdf). *International Statistical Review*, 82(3), 329-348.

- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.

## Related Concepts

Use [entropy](/topic/entropy-article) to score a split. Then compare [random forests](/topic/random-forests-article), where trees vote, with [gradient boosting](/topic/gradient-boosting-article), where later trees correct earlier errors.
`;export{e as default};
