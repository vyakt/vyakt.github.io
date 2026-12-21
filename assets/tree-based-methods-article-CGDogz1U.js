const t=`---
id: tree-based-methods-article
title: "Decision Trees"
description: Which question should a decision tree ask first? Try a split and count the mistakes on each side.
searchDescription: "Drag a decision boundary and count mistakes on each side. Build a decision tree one split at a time and see why later questions apply to fewer points."
heroImage: /images/tree.svg
duration: 45
difficulty: intermediate
authors:
  - name: Arun Ayyar
    github: oldmonkABA
    affiliation: Pratyaksha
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

### 1963: Let the Data Ask the Questions

James Morgan and John Sonquist worked with large household surveys.

They wanted to know which combinations of age, education and occupation mattered, and the usual methods assumed that each one simply adds its own effect.

Their program, **Automatic Interaction Detection** (AID), did something new. It tried every question, kept the one that best separated the answers, and repeated the search on each half. It is the first published regression tree. In 1972 Robert Messenger and Lewis Mandell extended the idea to classes.

Statisticians were not convinced. Simulations that year showed that AID could **overfit** badly: it kept splitting until it was describing noise.

### 1984: Grow, Then Prune

Leo Breiman, Jerome Friedman, Richard Olshen and Charles Stone dealt with overfitting in their book *Classification and Regression Trees*, known as **CART**. Earlier programs tried to guess when to stop. CART grows a tree that is too large and then cuts it back, using cross-validation to choose the size. scikit-learn's trees are based on CART, with Gini impurity as the default score.

### 1986: From Chess to ID3

The 1986 paper on decision tree induction grew out of earlier work on chess. In 1979, Ross Quinlan was tackling a different problem.

Donald Michie had set a challenge: look only at patterns on a chessboard, and decide whether the side with the knight loses a certain endgame within a fixed number of moves.

Quinlan's answer was **ID3**. It built on an earlier program by Earl Hunt, and chose each question by how much it reduces **entropy**, the measure from information theory. From a training set of 20% of the positions, its trees classified over 84% of the unseen ones correctly. His 1986 paper made the method widely known, and **C4.5** followed in 1993.

## Intuition

### Build Your Own Decision Tree

How many questions do you need to separate the circles from the squares? Drag the dashed line to try a question, then apply the split. Each cut can only change the region you selected.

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

Try a vertical cut at 5, then a horizontal cut at 4 on the right. Why does the second cut stop at the first? Only points on the right reach that question. This is **recursion**. Each branch solves a smaller version of the original problem.

Switch to **Predict** and place a new point. Follow the highlighted path to a leaf. Its majority class determines the prediction. Then try **XOR**. The first cut can leave both sides equally mixed, yet the next questions can separate the classes.

### Anatomy of a Tree

The same logic drawn as a tree. Here is a small one a lender might use to sort loan applications. The top question is the **root**. The questions below it are **internal nodes**. The boxes at the bottom are **leaves**, and they hold the answer. Use the buttons to see what a tree can and cannot look like, then follow an applicant through it:

\`\`\`d3
{
  "width": 720,
  "height": 460,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst N={\\n r:{x:360,y:40,t:'Income ≥ ₹40k?',k:'num',f:'inc'},\\n a:{x:550,y:130,t:'Steady job?',k:'cat',f:'job'},\\n b:{x:170,y:130,t:'Missed a payment?',k:'cat',f:'miss'},\\n a1:{x:660,y:225,t:'Decline',leaf:1},\\n a2:{x:480,y:225,t:'Missed a payment?',k:'cat',f:'miss'},\\n a21:{x:420,y:320,t:'Decline',leaf:1},a22:{x:535,y:320,t:'Approve',leaf:1},\\n b1:{x:110,y:225,t:'Income ≥ ₹60k?',k:'num',f:'inc'},b2:{x:270,y:225,t:'Approve',leaf:1},\\n b11:{x:55,y:320,t:'Approve',leaf:1},b12:{x:165,y:320,t:'Review',leaf:1}};\\nconst E=[['r','a','No'],['r','b','Yes'],['a','a1','No'],['a','a2','Yes'],['a2','a21','Yes'],['a2','a22','No'],['b','b1','Yes'],['b','b2','No'],['b1','b11','Yes'],['b1','b12','No']];\\nconst leafCol={Approve:teal,Decline:warm,Review:'#a16207'};\\nconst ask={r:a=>a.inc>=40?'b':'a',a:a=>a.job?'a2':'a1',a2:a=>a.miss?'a21':'a22',b:a=>a.miss?'b1':'b2',b1:a=>a.inc>=60?'b11':'b12'};\\nconst people={meera:{name:'Meera',inc:52,job:true,miss:true,d:'earns ₹52k, steady job, missed one payment'},ravi:{name:'Ravi',inc:31,job:true,miss:false,d:'earns ₹31k, steady job, never missed a payment'}};\\nconst views={\\n parts:['The top question is the <b>root</b>. Questions below it are <b>internal nodes</b>. The boxes at the bottom are <b>leaves</b>: they hold the answer.',k=>k==='r'?'root':N[k].leaf?'leaf':'node'],\\n num:['<b>Numeric</b> features are asked as a threshold: is income at least some amount?',k=>N[k].k==='num'?'hi':''],\\n cat:['<b>Yes/No</b> features are asked directly: steady job? missed a payment?',k=>N[k].k==='cat'?'hi':''],\\n cut:['The <b>same feature can come back with a different cut-off</b>. Income is asked at ₹40k at the root and again at ₹60k lower down.',k=>N[k].f==='inc'?'hi':''],\\n order:['The <b>order of questions can differ between branches</b>. \\"Missed a payment?\\" is the second question on the left, but the third on the right.',k=>N[k].f==='miss'?'hi':''],\\n rep:['The <b>same answer can sit in several leaves</b>. There are three different routes to Approve.',k=>N[k].t==='Approve'?'hi':'']};\\nconst s=svg(box,720,350);\\nconst c1=row(),c2=row(),say=status();let view='parts',path=null;\\nObject.entries({parts:'Parts of a tree',num:'Numeric question',cat:'Yes/No question',cut:'Same feature, new cut-off',order:'Different order',rep:'Same answer, many leaves'}).forEach(([k,t])=>button(c1,t,0).attr('data-v',k).on('click',()=>{view=k;path=null;draw();}));\\nc2.append('span').style('color',soft).text('Follow an applicant:');\\nObject.entries(people).forEach(([k,p])=>button(c2,p.name,1).on('click',()=>{view=null;path=k;draw();}));\\nfunction draw(){s.selectAll('*').remove();let on=new Set(),end=null;\\n  if(path){const a=people[path];let k='r';on.add(k);while(ask[k]){k=ask[k](a);on.add(k);}end=k;}\\n  E.forEach(([p,q,t])=>{const A=N[p],B=N[q],hot=on.has(p)&&on.has(q);s.append('line').attr('x1',A.x).attr('y1',A.y+18).attr('x2',B.x).attr('y2',B.y-18).attr('stroke',hot?ink:rule).attr('stroke-width',hot?3:1.5);s.append('text').attr('x',(A.x+B.x)/2+(t==='Yes'?-8:8)).attr('y',(A.y+B.y)/2).attr('text-anchor',t==='Yes'?'end':'start').attr('font-size','11px').attr('fill',soft).text(t);});\\n  Object.entries(N).forEach(([k,n])=>{const tag=view?views[view][1](k):'',hi=tag==='hi'||on.has(k),w=n.leaf?96:146;const g=s.append('g');\\n    g.append('rect').attr('x',n.x-w/2).attr('y',n.y-18).attr('width',w).attr('height',36).attr('rx',7).attr('fill',n.leaf?leafCol[n.t]:'var(--background)').attr('fill-opacity',n.leaf?(hi||view==='parts'?.9:.35):1).attr('stroke',hi?ink:(n.leaf?'none':rule)).attr('stroke-width',hi?3:1.2);\\n    g.append('text').attr('x',n.x).attr('y',n.y+4).attr('text-anchor','middle').attr('font-size','12px').attr('font-weight',n.leaf?700:500).attr('fill',n.leaf?'#fff':ink).text(n.t);\\n    if(view==='parts'&&tag)g.append('text').attr('x',n.x+w/2+4).attr('y',n.y-12).attr('font-size','10px').attr('fill',soft).text(tag==='root'||k==='a'||k==='b1'||tag==='leaf'&&k==='a1'?tag:'');});\\n  c1.selectAll('button').style('background',function(){return this.dataset.v===view?teal:'transparent';}).style('color',function(){return this.dataset.v===view?'var(--background)':teal;});\\n  say.html(path?'<b>'+people[path].name+'</b> '+people[path].d+'. Follow the dark path: the tree says <b>'+N[end].t+'</b>, and you can name every question that led there. That is what \\"interpretable\\" means.':views[view][0]);}\\ndraw();\\n"
}
\`\`\`

Splits come in two flavours. A **Yes/No** feature splits on its answer (*Missed a payment?*). A **numeric** feature splits on a threshold (*Income ≥ ₹40k?*). The same feature can come back with a different cut-off, the order of questions can differ from branch to branch, and one answer can sit in several leaves. What decides all of this is which split separates the classes best. That "best" is what we make precise next.

### Choosing the First Question

Suppose a pile holds ten red and ten blue counters. One question splits it into two piles of five red and five blue. Another puts nine reds and one blue on the left, and one red and nine blues on the right.

Which answer would help you guess the colour of a hidden counter?

The second question gives each branch a strong majority. A tree searches for questions like that, then repeats the search inside each branch. In Mathematics you can score the questions on 233 examples.

A small change to the training rows can change the first question. Try moving a point in the plot above. How much of the tree changes?

## Mathematics

\`\`\`learninglab
{
  "kind": "gini"
}
\`\`\`

### Read the graph

Picture a leaf with five circles and five squares. Draw two shapes independently from that mix. How often will they differ?

A circle followed by a square has probability $0.5×0.5=0.25$. The reverse order contributes another 0.25. Together they give a Gini impurity of 0.5. Try nine circles instead.

### How Do We Pick the Splits?

Given data, which question should the root ask? We need a score for "how mixed" a node is, and we pick the split that makes the children least mixed. The classic score is **Gini impurity**.

For a node holding a fraction $p_k$ of each class $k$:

$$\\text{Gini} = 1 - \\sum_k p_k^2$$

A leaf with a single class scores 0. An even split between two classes scores 0.5.

\`\`\`d3
{
  "width": 640,
  "height": 320,
  "code": "const width=640,height=320,m={top:30,right:30,bottom:45,left:55};d3.select(container).selectAll('*').remove();const svg=d3.select(container).append('svg').attr('width',width).attr('height',height);svg.append('rect').attr('width',width).attr('height',height).attr('fill','#fafaf9');const iw=width-m.left-m.right,ih=height-m.top-m.bottom;const g=svg.append('g').attr('transform',\`translate(\${m.left},\${m.top})\`);const x=d3.scaleLinear().domain([0,1]).range([0,iw]);const y=d3.scaleLinear().domain([0,0.55]).range([ih,0]);g.append('g').attr('transform',\`translate(0,\${ih})\`).call(d3.axisBottom(x).ticks(6));g.append('g').call(d3.axisLeft(y).ticks(5));const line=d3.line().x(d=>x(d)).y(d=>y(2*d*(1-d)));g.append('path').datum(d3.range(0,1.001,0.01)).attr('fill','none').attr('stroke','#0d6e6e').attr('stroke-width',3).attr('d',line);g.append('line').attr('x1',x(0.5)).attr('y1',y(0.5)).attr('x2',x(0.5)).attr('y2',ih).attr('stroke','#ef4444').attr('stroke-dasharray','4,4');g.append('text').attr('x',x(0.5)).attr('y',y(0.5)-8).attr('text-anchor','middle').attr('font-size','11px').attr('fill','#ef4444').text('max impurity (0.5) at 50/50');svg.append('text').attr('x',width/2).attr('y',20).attr('text-anchor','middle').attr('font-size','14px').attr('font-weight','600').attr('fill','#1c1917').text('Gini impurity vs. class balance');svg.append('text').attr('x',width/2).attr('y',height-8).attr('text-anchor','middle').attr('font-size','11px').attr('fill','#78716c').text('p (fraction of class 1)');"
}
\`\`\`

### A Worked Split

Take a bank's record of 233 past loans: 148 were repaid and 85 defaulted. For each borrower we know three Yes/No facts: did they have a **steady job**, do they **own a home**, and had they **missed a payment** on an earlier loan. Which question should the root ask?

Try each question. Which one leaves the two groups with the lowest weighted impurity?

\`\`\`d3
{
  "width": 760,
  "height": 520,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst C=[['Y','Y','N',60,2],['Y','N','N',30,1],['N','Y','N',18,4],['N','N','N',6,14],['Y','Y','Y',20,8],['Y','N','Y',8,12],['N','Y','Y',4,16],['N','N','Y',2,28]];\\nconst RAW=[[1,'Y','Y','N','Repaid'],[2,'N','N','Y','Default'],[3,'Y','N','N','Repaid'],[4,'Y','Y','Y','Default'],[5,'N','Y','N','Repaid'],[6,'N','N','N','Default'],[7,'Y','N','Y','Repaid']];\\nconst FEAT=[{k:0,n:'Steady job?',h:'Job'},{k:1,n:'Owns a home?',h:'Home'},{k:2,n:'Missed a payment?',h:'Missed'}];\\nconst gini=(r,d)=>{const n=r+d;return n?1-(r/n)**2-(d/n)**2:0;};\\nconst g3=v=>v.toFixed(3);\\nconst split=k=>{let a=[0,0],b=[0,0];C.forEach(c=>{const t=c[k]==='Y'?a:b;t[0]+=c[3];t[1]+=c[4];});const na=a[0]+a[1],nb=b[0]+b[1];return {a,b,ga:gini(...a),gb:gini(...b),w:(na*gini(...a)+nb*gini(...b))/(na+nb)};};\\nconst S=FEAT.map(f=>split(f.k));\\nconst steps=[{raw:1},{grp:1},{f:0},{f:1},{f:2},{done:1}];\\nconst s=svg(box,760,330),bar=svg(box,760,128),c=row(),prev=button(c,'◀ Back',0),next=button(c,'Next ▶',1),lab=c.append('span').style('color',soft),say=status();\\nlet at=0,tok=0;\\nconst colX=[14,92,166,240,302],colW=[70,66,66,56,64];\\nfunction table(st){const raw=!!st.raw,hdr=raw?['Loan','Job','Home','Missed','Outcome']:['Job','Home','Missed','Repaid','Defaulted'],xs=raw?[14,70,130,196,262]:colX;\\n  const act=st.f!==undefined?st.f:-1;\\n  s.append('text').attr('x',14).attr('y',18).attr('font-size','12px').attr('fill',soft).text(raw?'Past loans, one row each':'The same 233 loans, grouped by their answers');\\n  hdr.forEach((h,j)=>{const isF=!raw&&j<3,dim=isF&&act>=0&&j!==act,on=!raw&&(j===act||j>2)&&act>=0;\\n    s.append('rect').attr('x',xs[j]-4).attr('y',28).attr('width',raw?(j===4?72:56):colW[j]).attr('height',24).attr('rx',4).attr('fill',on?(j>2?(j===3?teal:warm):'#facc15'):soft).attr('fill-opacity',on?(j>2?.25:.45):.12).attr('opacity',dim?.35:1);\\n    s.append('text').attr('x',xs[j]).attr('y',45).attr('font-size','12px').attr('font-weight',700).attr('fill',ink).attr('opacity',dim?.35:1).text(h);});\\n  const rows=raw?RAW:C;\\n  rows.forEach((r,i)=>{const y=58+i*28,g=s.append('g').attr('class','tr'+i);\\n    g.append('rect').attr('class','hl').attr('x',10).attr('y',y).attr('width',raw?330:354).attr('height',24).attr('rx',4).attr('fill','#facc15').attr('fill-opacity',0);\\n    r.forEach((v,j)=>{const isF=!raw&&j<3,dim=isF&&act>=0&&j!==act;let col=ink;if(raw&&j===4)col=v==='Repaid'?teal:warm;if(!raw&&j===3)col=teal;if(!raw&&j===4)col=warm;\\n      g.append('text').attr('x',xs[j]).attr('y',y+17).attr('font-size','12px').attr('font-weight',(!raw&&j>2)||(raw&&j===4)?700:400).attr('fill',col).attr('opacity',dim?.3:1).text(raw&&j===0?'#'+v:v);});});\\n  const yEnd=58+rows.length*28;\\n  if(raw)s.append('text').attr('x',14).attr('y',yEnd+16).attr('font-size','12px').attr('fill',soft).text('… 226 more rows, 233 loans in all');\\n  else{s.append('line').attr('x1',10).attr('x2',364).attr('y1',yEnd+2).attr('y2',yEnd+2).attr('stroke',rule);s.append('text').attr('x',14).attr('y',yEnd+20).attr('font-size','12px').attr('font-weight',700).attr('fill',ink).text('Total');s.append('text').attr('x',colX[3]).attr('y',yEnd+20).attr('font-size','12px').attr('font-weight',700).attr('fill',teal).text(148);s.append('text').attr('x',colX[4]).attr('y',yEnd+20).attr('font-size','12px').attr('font-weight',700).attr('fill',warm).text(85);}}\\nfunction nodeBox(x,y,w,title,r,d,sub){const g=s.append('g');g.append('rect').attr('x',x-w/2).attr('y',y-24).attr('width',w).attr('height',52).attr('rx',8).attr('fill','var(--background)').attr('stroke',rule).attr('stroke-width',1.3);\\n  g.append('text').attr('x',x).attr('y',y-8).attr('text-anchor','middle').attr('font-size','11px').attr('fill',soft).text(title);\\n  const cnt=g.append('text').attr('x',x).attr('y',y+9).attr('text-anchor','middle').attr('font-size','14px').attr('font-weight',700).attr('fill',ink);\\n  const br=g.append('rect').attr('x',x-40).attr('y',y+14).attr('height',6).attr('fill',teal),bd=g.append('rect').attr('y',y+14).attr('height',6).attr('fill',warm);\\n  const sb=s.append('text').attr('x',x).attr('y',y+46).attr('text-anchor','middle').attr('font-size','12px').attr('fill',ink);\\n  const set=(r,d,txt)=>{cnt.html('<tspan fill=\\"'+teal+'\\">'+r+'</tspan> / <tspan fill=\\"'+warm+'\\">'+d+'</tspan>');const n=r+d;br.attr('width',n?80*r/n:0);bd.attr('x',x-40+(n?80*r/n:0)).attr('width',n?80*d/n:0);sb.text(txt||'');};\\n  set(r,d,sub);return set;}\\nfunction stump(st){const rx=575,f=st.f!==undefined?FEAT[st.f]:st.done?FEAT[0]:null;\\n  const rb=s.append('g');rb.append('rect').attr('x',rx-80).attr('y',22).attr('width',160).attr('height',34).attr('rx',8).attr('fill',f?'#facc15':soft).attr('fill-opacity',f?.45:.15).attr('stroke',st.done?ink:'none').attr('stroke-width',2);\\n  rb.append('text').attr('x',rx).attr('y',44).attr('text-anchor','middle').attr('font-size','13px').attr('font-weight',700).attr('fill',ink).text(f?f.n:'???');\\n  if(!f){s.append('text').attr('x',rx).attr('y',90).attr('text-anchor','middle').attr('font-size','12px').attr('fill',soft).text('Which question goes at the root?');return null;}\\n  [['Yes',475],['No',675]].forEach(([e,x])=>{s.append('line').attr('x1',rx).attr('y1',56).attr('x2',x).attr('y2',122).attr('stroke',soft).attr('stroke-width',1.5);s.append('text').attr('x',(rx+x)/2+(e==='Yes'?-8:8)).attr('y',86).attr('text-anchor',e==='Yes'?'end':'start').attr('font-size','11px').attr('fill',soft).text(e);});\\n  const sp=S[st.done?0:st.f],A=nodeBox(475,150,150,'repaid / defaulted',0,0,''),B=nodeBox(675,150,150,'repaid / defaulted',0,0,'');\\n  const wt=s.append('text').attr('x',575).attr('y',236).attr('text-anchor','middle').attr('font-size','12px').attr('fill',ink);\\n  const fin=()=>{A(sp.a[0],sp.a[1],'Gini '+g3(sp.ga));B(sp.b[0],sp.b[1],'Gini '+g3(sp.gb));const na=sp.a[0]+sp.a[1],nb=sp.b[0]+sp.b[1];wt.html('<tspan x=\\"575\\">Weighted by size:</tspan><tspan x=\\"575\\" dy=\\"18\\" font-weight=\\"700\\">'+na+'/233 × '+g3(sp.ga)+' + '+nb+'/233 × '+g3(sp.gb)+' = '+g3(sp.w)+'</tspan>');};\\n  return {A,B,sp,fin};}\\nfunction scores(upto,win){bar.selectAll('*').remove();const sx=d3.scaleLinear([0,.5],[190,700]);\\n  bar.append('text').attr('x',8).attr('y',16).attr('font-size','12px').attr('fill',soft).text('Weighted Gini of each candidate root (lower is better)');\\n  bar.append('line').attr('x1',sx(gini(148,85))).attr('x2',sx(gini(148,85))).attr('y1',24).attr('y2',118).attr('stroke',soft).attr('stroke-dasharray','3 3');\\n  bar.append('text').attr('x',sx(gini(148,85))+4).attr('y',124).attr('font-size','10px').attr('fill',soft).text('no split: '+g3(gini(148,85)));\\n  FEAT.forEach((f,i)=>{const y=26+i*30,have=i<=upto;bar.append('text').attr('x',180).attr('y',y+15).attr('text-anchor','end').attr('font-size','12px').attr('fill',ink).attr('opacity',have?1:.4).text(f.n);\\n    if(have){const best=win&&i===0;bar.append('rect').attr('x',190).attr('y',y).attr('width',sx(S[i].w)-190).attr('height',20).attr('fill',best?teal:rule);bar.append('text').attr('x',sx(S[i].w)+6).attr('y',y+15).attr('font-size','12px').attr('font-weight',best?700:400).attr('fill',ink).text(g3(S[i].w)+(best?'  ← lowest: the root':''));}\\n    else bar.append('text').attr('x',196).attr('y',y+15).attr('font-size','12px').attr('fill',soft).text('not scored yet');});}\\nfunction draw(){const st=steps[at],my=++tok;s.selectAll('*').remove();table(st);const sp=stump(st);\\n  scores(st.f!==undefined?st.f-1:st.done?2:-1,!!st.done);\\n  if(st.raw)say.html('Each row is one past loan: three Yes/No answers and what happened. The tree must pick one column to ask about first. Nothing in the table says which.');\\n  else if(st.grp)say.html('233 rows, but only 8 different answer patterns. Group identical rows and count how many of each were repaid and how many defaulted. This is all the tree-builder needs.');\\n  else if(st.done){sp.fin();say.html('Steady job has the lowest weighted Gini, '+g3(S[0].w)+', so it becomes the <b>root</b>. Missed a payment ('+g3(S[2].w)+') was a close second, and both beat asking nothing ('+g3(gini(148,85))+'). Next, the same search runs again inside each branch.');}\\n  else{const f=FEAT[st.f],k=f.k;let a=[0,0],b=[0,0];say.html('Take <b>'+f.n+'</b> alone. Walk down the table: each pattern with <b>Yes</b> in this column adds its counts to the left box, each <b>No</b> to the right.');\\n    C.forEach((r,i)=>d3.timeout(()=>{if(my!==tok)return;const t=r[k]==='Y'?a:b;t[0]+=r[3];t[1]+=r[4];(r[k]==='Y'?sp.A:sp.B)(t[0],t[1],'');s.select('.tr'+i+' .hl').attr('fill-opacity',.4).transition().duration(700).attr('fill-opacity',.08);\\n      if(i===C.length-1)d3.timeout(()=>{if(my!==tok)return;sp.fin();scores(st.f,false);say.html('<b>'+f.n+'</b> → Yes: '+sp.sp.a.join(' / ')+', Gini '+g3(sp.sp.ga)+'. No: '+sp.sp.b.join(' / ')+', Gini '+g3(sp.sp.gb)+'. Weight each by its share of the 233 loans: <b>'+g3(sp.sp.w)+'</b>.'+(st.f<2?' Now try the next column.':' All three columns scored.'));},400);},250+i*320));}\\n  lab.text('Step '+(at+1)+' of '+steps.length);prev.attr('disabled',at===0?true:null).style('opacity',at===0?.4:1);next.attr('disabled',at===steps.length-1?true:null).style('opacity',at===steps.length-1?.4:1);}\\nprev.on('click',()=>{if(at>0){at--;draw();}});next.on('click',()=>{if(at<steps.length-1){at++;draw();}});draw();"
}
\`\`\`

Here is the arithmetic for **Steady job?**, written out. It sends the borrowers into two nodes:

- *Steady job = Yes* → 118 repaid, 23 defaulted.
- *Steady job = No* → 30 repaid, 62 defaulted.

Gini for each node, then a weighted average by node size:

$$\\text{Gini}_{\\text{yes}} = 1 - \\left(\\tfrac{118}{141}\\right)^2 - \\left(\\tfrac{23}{141}\\right)^2 = 0.273$$

$$\\text{Gini}_{\\text{no}} = 1 - \\left(\\tfrac{30}{92}\\right)^2 - \\left(\\tfrac{62}{92}\\right)^2 = 0.440$$

$$\\text{Gini}_{\\text{steady job}} = \\tfrac{141}{233}(0.273) + \\tfrac{92}{233}(0.440) = 0.339$$

Do the same for every candidate. *Missed a payment?* gives $0.343$ and *Owns a home?* gives $0.414$. The **lowest** wins, so Steady job ($0.339$) narrowly beats Missed a payment and becomes the root.

### Growing the Rest of the Tree

Then the same search runs again inside each branch, using only the borrowers who landed there. Step through it.

The bars under the tree show the score of every remaining question, next to the "no split" bar: the Gini the node already has.

\`\`\`d3
{
  "width": 760,
  "height": 480,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst C=[['Y','Y','N',60,2],['Y','N','N',30,1],['N','Y','N',18,4],['N','N','N',6,14],['Y','Y','Y',20,8],['Y','N','Y',8,12],['N','Y','Y',4,16],['N','N','Y',2,28]];\\nconst FI={job:0,home:1,miss:2},FN={job:'Steady job?',home:'Owns a home?',miss:'Missed a payment?'};\\nconst cnt=cond=>{let r=0,d=0;C.forEach(c=>{if(Object.entries(cond).every(([f,v])=>c[FI[f]]===v)){r+=c[3];d+=c[4];}});return [r,d];};\\nconst gini=([r,d])=>{const n=r+d;return n?1-(r/n)**2-(d/n)**2:0;};\\nconst wg=(cond,f)=>{const a=cnt({...cond,[f]:'Y'}),b=cnt({...cond,[f]:'N'}),n=a[0]+a[1]+b[0]+b[1];return {f,a,b,w:((a[0]+a[1])*gini(a)+(b[0]+b[1])*gini(b))/n};};\\nconst T={root:{c:{},x:362,y:40},jY:{c:{job:'Y'},x:188,y:125,p:'root',e:'Yes'},jN:{c:{job:'N'},x:536,y:125,p:'root',e:'No'},\\n jYmN:{c:{job:'Y',miss:'N'},x:265,y:215,p:'jY',e:'No'},jYmY:{c:{job:'Y',miss:'Y'},x:110,y:215,p:'jY',e:'Yes'},\\n jYmYhY:{c:{job:'Y',miss:'Y',home:'Y'},x:60,y:305,p:'jYmY',e:'Yes'},jYmYhN:{c:{job:'Y',miss:'Y',home:'N'},x:160,y:305,p:'jYmY',e:'No'},\\n jNmN:{c:{job:'N',miss:'N'},x:642,y:215,p:'jN',e:'No'},jNmY:{c:{job:'N',miss:'Y'},x:430,y:215,p:'jN',e:'Yes'},\\n jNmNhY:{c:{job:'N',miss:'N',home:'Y'},x:590,y:305,p:'jNmN',e:'Yes'},jNmNhN:{c:{job:'N',miss:'N',home:'N'},x:695,y:305,p:'jNmN',e:'No'},\\n jNmYhY:{c:{job:'N',miss:'Y',home:'Y'},x:380,y:305,p:'jNmY',e:'Yes'},jNmYhN:{c:{job:'N',miss:'Y',home:'N'},x:480,y:305,p:'jNmY',e:'No'}};\\nObject.values(T).forEach(n=>n.k=cnt(n.c));\\nconst kids=id=>Object.keys(T).filter(k=>T[k].p===id);\\nconst g3=v=>v.toFixed(3);\\nconst steps=[\\n {n:'root',f:['job','miss','home'],t:(n,cs)=>'Start with all 233 past loans: '+n.k[0]+' repaid, '+n.k[1]+' defaulted. Gini '+g3(gini(n.k))+'. Score each question by the weighted Gini of the two groups it makes. <b>Steady job?</b> wins narrowly, '+g3(cs[0].w)+' against '+g3(cs[1].w)+'.'},\\n {n:'root',split:'job',t:()=>'So the root asks <b>Steady job?</b> Each branch now holds only the applicants who answered that way.'},\\n {n:'jY',f:['miss','home'],t:(n,cs)=>'Repeat inside the <b>steady job</b> branch ('+n.k[0]+' / '+n.k[1]+', Gini '+g3(gini(n.k))+'). Only the remaining questions compete. <b>Missed a payment?</b> wins with '+g3(cs[0].w)+'.'},\\n {n:'jY',split:'miss',t:()=>'Split on <b>Missed a payment?</b>'},\\n {n:'jYmN',f:['home'],t:(n,cs)=>'Steady job, never missed a payment: '+n.k[0]+' repaid, '+n.k[1]+' defaulted. Splitting on home gives '+cs[0].a.join(' / ')+' and '+cs[0].b.join(' / ')+': the same mix on both sides. The weighted Gini stays at '+g3(cs[0].w)+', so the question tells us nothing. <b>Stop. This node is a leaf.</b>'},\\n {n:'jYmN',leaf:1,t:()=>'A leaf predicts its majority: <b>Repaid</b>.'},\\n {n:'jYmY',f:['home'],split:'home',t:(n,cs)=>'Steady job but a missed payment is a toss-up ('+n.k.join(' / ')+', Gini '+g3(gini(n.k))+'). Home ownership lowers it to '+g3(cs[0].w)+', so split.'},\\n {n:'jN',f:['miss','home'],t:(n,cs)=>'Now the <b>no steady job</b> branch ('+n.k.join(' / ')+'). Again <b>Missed a payment?</b> wins, '+g3(cs[0].w)+' against '+g3(cs[1].w)+'. Notice the winner is chosen separately in each branch.'},\\n {n:'jN',split:'miss',t:()=>'Split on <b>Missed a payment?</b>'},\\n {n:'jNmN',f:['home'],split:'home',t:(n,cs)=>'No job, no missed payment: '+n.k.join(' / ')+'. Home ownership drops Gini from '+g3(gini(n.k))+' to '+g3(cs[0].w)+'. Split.'},\\n {n:'jNmY',f:['home'],split:'home',weak:1,t:(n,cs)=>'No job and a missed payment: '+n.k.join(' / ')+'. Home ownership lowers Gini only from '+g3(gini(n.k))+' to '+g3(cs[0].w)+', and <b>both children still predict Default</b>. The plain rule (\\"split if Gini drops at all\\") makes this split; it changes no prediction. A minimum improvement, <code>min_impurity_decrease</code> in scikit-learn, would stop here.'},\\n {n:null,t:()=>'The finished tree. Every leaf predicts its majority class. Read any path top to bottom and you have the rule behind that decision.'}];\\nconst s=svg(box,760,350),bar=svg(box,760,150),c=row(),prev=button(c,'◀ Back',0),next=button(c,'Next ▶',1),lab=c.append('span').style('color',soft),say=status();let at=0;\\nfunction state(i){const st={root:'shown'},sp={},weak={};for(let j=0;j<=i;j++){const x=steps[j];if(x.split){st[x.n]='split';sp[x.n]=x.split;if(x.weak)weak[x.n]=1;kids(x.n).forEach(k=>st[k]='shown');}if(x.leaf)st[x.n]='leaf';}\\n  if(steps[i].n===null)Object.keys(st).forEach(k=>{if(st[k]==='shown')st[k]='leaf';});return {st,sp,weak};}\\nfunction draw(){const x=steps[at],{st,sp,weak}=state(at);s.selectAll('*').remove();bar.selectAll('*').remove();\\n  Object.entries(T).forEach(([id,n])=>{if(!st[id]||!n.p)return;const P=T[n.p];s.append('line').attr('x1',P.x).attr('y1',P.y+40).attr('x2',n.x).attr('y2',n.y-22).attr('stroke',weak[n.p]?warm:soft).attr('stroke-width',1.5).attr('stroke-dasharray',weak[n.p]?'5 4':null);s.append('text').attr('x',(P.x+n.x)/2+(n.e==='Yes'?-6:6)).attr('y',(P.y+40+n.y-22)/2).attr('text-anchor',n.e==='Yes'?'end':'start').attr('font-size','11px').attr('fill',soft).text(n.e);});\\n  Object.entries(T).forEach(([id,n])=>{if(!st[id])return;const [r,d]=n.k,w=88,f=x.n===id,leaf=st[id]==='leaf',maj=r>=d?teal:warm,g=s.append('g');\\n    g.append('rect').attr('x',n.x-w/2).attr('y',n.y-22).attr('width',w).attr('height',44).attr('rx',7).attr('fill',leaf?maj:'var(--background)').attr('fill-opacity',leaf?.18:1).attr('stroke',f?ink:(leaf?maj:rule)).attr('stroke-width',f?3:1.3);\\n    g.append('text').attr('x',n.x).attr('y',n.y-6).attr('text-anchor','middle').attr('font-size','12px').attr('font-weight',700).attr('fill',ink).text(r+' / '+d);\\n    g.append('rect').attr('x',n.x-36).attr('y',n.y+1).attr('width',72*r/(r+d)).attr('height',6).attr('fill',teal);g.append('rect').attr('x',n.x-36+72*r/(r+d)).attr('y',n.y+1).attr('width',72*d/(r+d)).attr('height',6).attr('fill',warm);\\n    g.append('text').attr('x',n.x).attr('y',n.y+18).attr('text-anchor','middle').attr('font-size','10px').attr('fill',soft).text(leaf?(r>=d?'→ Repaid':'→ Default'):'Gini '+g3(gini(n.k)));\\n    if(sp[id])g.append('text').attr('x',n.x).attr('y',n.y+34).attr('text-anchor','middle').attr('font-size','11px').attr('font-weight',700).attr('fill',teal).text(FN[sp[id]]);});\\n  s.append('text').attr('x',8).attr('y',16).attr('font-size','11px').attr('fill',soft).text('repaid / defaulted');\\n  let cs=[];if(x.f){const n=T[x.n];cs=x.f.map(f=>wg(n.c,f)).sort((a,b)=>a.w-b.w);const rows=[{l:'No split',w:gini(n.k),base:1},...cs.map(q=>({l:FN[q.f],w:q.w}))],sx=d3.scaleLinear([0,.5],[170,720]);\\n    bar.append('text').attr('x',8).attr('y',16).attr('font-size','12px').attr('fill',soft).text('Weighted Gini after each question (lower is better)');\\n    rows.forEach((q,i)=>{const yy=30+i*28,best=!q.base&&i===1&&q.w<rows[0].w-1e-9;bar.append('text').attr('x',160).attr('y',yy+14).attr('text-anchor','end').attr('font-size','12px').attr('fill',ink).text(q.l);bar.append('rect').attr('x',170).attr('y',yy).attr('width',Math.max(1,sx(q.w)-170)).attr('height',20).attr('fill',q.base?soft:(best?teal:rule)).attr('fill-opacity',q.base?.35:1);bar.append('text').attr('x',sx(q.w)+6).attr('y',yy+14).attr('font-size','12px').attr('font-weight',best?700:400).attr('fill',ink).text(g3(q.w));});\\n    bar.append('line').attr('x1',sx(gini(n.k))).attr('x2',sx(gini(n.k))).attr('y1',26).attr('y2',30+rows.length*28).attr('stroke',soft).attr('stroke-dasharray','3 3');}\\n  bar.attr('viewBox','0 0 760 '+(x.f?40+(x.f.length+1)*28:1)).style('display',x.f?'block':'none');\\n  lab.text('Step '+(at+1)+' of '+steps.length);prev.attr('disabled',at===0?true:null).style('opacity',at===0?.4:1);next.attr('disabled',at===steps.length-1?true:null).style('opacity',at===steps.length-1?.4:1);\\n  say.html(x.t(x.n?T[x.n]:null,cs));}\\nprev.on('click',()=>{if(at>0){at--;draw();}});next.on('click',()=>{if(at<steps.length-1){at++;draw();}});draw();\\n"
}
\`\`\`

Step 5 is the stopping rule at work. Among steady-job borrowers who never missed a payment, homeowners and renters repay at exactly the same rate (60 of 62, 30 of 31).

Asking about the home leaves the Gini where it was, so the node becomes a leaf.

Step 11 shows why that rule alone is not enough. Weighted Gini can never rise when you split, so "split while Gini drops" keeps splitting as long as there is any difference at all, even when, as there, both children still predict the same class.

Real implementations add a floor, such as a minimum improvement or a minimum number of rows per leaf, and that is where pruning begins (see In Practice).

### Another Score: Entropy

Gini is not the only way to measure a mix. ID3 and C4.5 use [entropy](/topic/entropy-article), the average surprise in bits:

$$H = -\\sum_k p_k \\log_2 p_k$$

A pure node has entropy $0$ and a 50/50 node has entropy $1$. The drop from parent to children is the **information gain**. For the steady job split, the parent holds 148 repaid and 85 defaulted:

$$H_{\\text{parent}} = 0.947, \\qquad H_{\\text{yes}} = 0.642, \\qquad H_{\\text{no}} = 0.911$$

$$\\text{Gain} = 0.947 - \\left(\\tfrac{141}{233}(0.642) + \\tfrac{92}{233}(0.911)\\right) = 0.199$$

So asking about a steady job removes about a fifth of a bit of uncertainty. *Missed a payment?* gains $0.194$, so entropy picks the same root as Gini. The two scores usually choose the same or very similar splits, and Gini is slightly faster because it needs no logarithm. In scikit-learn, set \`criterion="entropy"\` to switch.

### Numeric Features

For a numeric feature like **monthly income**, there's no fixed Yes/No. Here are eight applicants:

1. Sort the incomes (₹ thousands): 24, 29, 31, 33, 45, 47, 51, 62.
2. Take the **midpoints** of neighbouring values: 26.5, 30, 32, 39, 46, 49, 56.5.
3. Treat each midpoint as a candidate question (*Income ≥ t?*) and compute its weighted Gini.
4. Keep the threshold with the lowest score.

Slide through the candidates:

\`\`\`d3
{
  "width": 720,
  "height": 430,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst D=[[62,'R'],[45,'R'],[24,'D'],[31,'D'],[51,'R'],[29,'D'],[33,'R'],[47,'D']].sort((a,b)=>a[0]-b[0]);\\nconst M=d3.range(1,D.length).map(i=>(D[i-1][0]+D[i][0])/2);\\nconst gini=L=>{if(!L.length)return 0;const r=L.filter(c=>c==='R').length/L.length;return 1-r*r-(1-r)**2;};\\nconst score=t=>{const L=D.filter(d=>d[0]<t).map(d=>d[1]),R=D.filter(d=>d[0]>t).map(d=>d[1]);return {L,R,gl:gini(L),gr:gini(R),w:(L.length*gini(L)+R.length*gini(R))/D.length};};\\nconst S=M.map(score),best=d3.minIndex(S,q=>q.w);\\nconst s=svg(box,720,330),x=d3.scaleLinear([20,66],[40,690]),c=row(),k=slider(c,'Candidate threshold',0,M.length-1,1,0),say=status();\\nconst col=l=>l==='R'?teal:warm;\\nfunction draw(){const i=k.v,t=M[i],q=S[i];k.o.text('₹'+t+'k');s.selectAll('*').remove();\\n  s.append('text').attr('x',40).attr('y',18).attr('font-size','12px').attr('fill',soft).text('Monthly income of 8 past applicants (₹ thousands). Teal repaid, orange defaulted.');\\n  s.append('line').attr('x1',40).attr('x2',690).attr('y1',70).attr('y2',70).attr('stroke',soft);\\n  M.forEach((m,j)=>s.append('line').attr('x1',x(m)).attr('x2',x(m)).attr('y1',60).attr('y2',80).attr('stroke',j===i?ink:rule).attr('stroke-width',j===i?2.5:1));\\n  s.append('rect').attr('x',40).attr('y',40).attr('width',x(t)-40).attr('height',60).attr('fill',soft).attr('fill-opacity',.08);\\n  s.append('line').attr('x1',x(t)).attr('x2',x(t)).attr('y1',34).attr('y2',106).attr('stroke',ink).attr('stroke-width',2).attr('stroke-dasharray','5 4');\\n  D.forEach(d=>{s.append('circle').attr('cx',x(d[0])).attr('cy',70).attr('r',9).attr('fill',col(d[1])).attr('stroke','#fff').attr('stroke-width',2);s.append('text').attr('x',x(d[0])).attr('y',96).attr('text-anchor','middle').attr('font-size','12px').attr('fill',soft).text(d[0]);});\\n  [[q.L,q.gl,'Income < ₹'+t+'k',126],[q.R,q.gr,'Income ≥ ₹'+t+'k',144]].forEach(([L,g,h,y0])=>{s.append('text').attr('x',60).attr('y',y0).attr('font-size','12px').attr('font-weight',700).attr('fill',ink).text(h+': '+L.filter(v=>v==='R').length+' repaid, '+L.filter(v=>v==='D').length+' defaulted, Gini '+g.toFixed(3));});\\n  const bx=d3.scaleBand(M,[60,690]).padding(.3),by=d3.scaleLinear([0,.5],[310,185]);\\n  s.append('g').attr('transform','translate(60,0)').call(d3.axisLeft(by).ticks(5)).style('color',soft).style('font-size','11px');\\n  S.forEach((v,j)=>{s.append('rect').attr('x',bx(M[j])).attr('width',bx.bandwidth()).attr('y',by(v.w)).attr('height',310-by(v.w)).attr('fill',j===best?teal:rule).attr('stroke',j===i?ink:'none').attr('stroke-width',2.5);s.append('text').attr('x',bx(M[j])+bx.bandwidth()/2).attr('y',by(v.w)-5).attr('text-anchor','middle').attr('font-size','11px').attr('fill',ink).text(v.w.toFixed(3));s.append('text').attr('x',bx(M[j])+bx.bandwidth()/2).attr('y',324).attr('text-anchor','middle').attr('font-size','11px').attr('fill',soft).text(M[j]);});\\n  s.append('text').attr('x',66).attr('y',172).attr('font-size','12px').attr('fill',soft).text('Weighted Gini for every candidate threshold');\\n  say.html('Threshold ₹'+t+'k: weighted Gini = '+q.L.length+'/8 × '+q.gl.toFixed(3)+' + '+q.R.length+'/8 × '+q.gr.toFixed(3)+' = <b>'+q.w.toFixed(3)+'</b>. '+(i===best?'This is the lowest, so the tree asks <b>Income ≥ ₹'+t+'k?</b>':'The best candidate is ₹'+M[best]+'k at '+S[best].w.toFixed(3)+'.'));}\\nk.i.on('input',draw);draw();\\n"
}
\`\`\`

At ₹32k the three lowest earners all defaulted, so the left group is pure, and the right group is 4 repaid to 1 defaulted: $\\tfrac{3}{8}(0) + \\tfrac{5}{8}(0.32) = 0.2$, the lowest of the seven.

A numeric feature is just a Yes/No question with a threshold chosen this way.

### The Algorithm

- Compute Gini for every candidate split (every feature; for numeric, every midpoint).
- Stop at a **leaf** when no candidate split meets your minimum improvement.
- Otherwise take the lowest-Gini split and **recurse** on each child.

### What if the answer is a number?

Suppose a leaf contains three sale prices, 4, 7 and 10. A regression tree trained with [squared error](/topic/loss-functions-article) predicts their mean, 7. The sum of squared errors is 18.

A split moves 4 into its own leaf. The other leaf predicts 8.5. The new total squared error is 4.5. The split saved 13.5. Try comparing that with a split that puts 10 on its own.

### A regression tree chooses a different kind of split

Suppose four ordered observations have targets 2, 3, 8 and 9. A single leaf predicts their mean of 5.5. The squared errors add to 37.

Split after the second row. The new predictions are 2.5 and 8.5. Every squared error is 0.25. The total falls to 1. A split after the first row instead leaves the other three with a mean of 20/3 and a much larger error.

The best regression split maximizes the drop in squared error. The structure of the search stays the same as in classification. The leaf prediction and the impurity calculation have both changed.

## In Practice

### Interpretability Is the Selling Point

Follow one loan from the root to a leaf. Which questions determined the prediction? To see which questions matter across the whole tree, add up the weighted drop in impurity for each feature.

### Break the Algorithm

Before moving the depth slider, predict which will peak first, training accuracy or accuracy on new rows. Keep raising the depth after the first peak.

Look at the tiny islands that appear around individual observations. Now cap the depth and see which islands disappear.

### Depth, Overfitting, and Pruning

A deep tree can learn a rule that applies to a single training example. You can limit its size in two ways.

- **Pre-pruning:** stop early via \`max_depth\`, \`min_samples_leaf\`, or a minimum impurity decrease.
- **Post-pruning:** grow fully, then collapse splits that don't help on held-out data (cost-complexity pruning).

A real tree, grown on 150 past loans described by income and debt, and tested on 1,000 new ones. Slide \`max_depth\`:

\`\`\`d3
{
  "width": 720,
  "height": 640,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nlet seed=5;const rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;};\\nconst mk=n=>d3.range(n).map(()=>{const inc=10+rnd()*90,dti=rnd()*.9,p=1/(1+Math.exp(-(0.07*(inc-45)-7*(dti-.4))));return [inc,dti,rnd()<p?1:0];});\\nconst tr=mk(150),te=mk(1000);\\nconst gini=L=>{if(!L.length)return 0;const r=d3.mean(L,d=>d[2]);return 2*r*(1-r);};\\nfunction grow(D,depth,box){const r=d3.mean(D,d=>d[2]),lab=r>=.5?1:0;if(depth===0||D.length<2||r===0||r===1)return {leaf:1,lab,box,n:D.length};\\n  let best=null;[0,1].forEach(f=>{const S=D.slice().sort((a,b)=>a[f]-b[f]);let ones=0;const tot=d3.sum(S,d=>d[2]);for(let i=1;i<S.length;i++){ones+=S[i-1][2];if(S[i][f]===S[i-1][f])continue;const nl=i,nr=S.length-i,pl=ones/nl,pr=(tot-ones)/nr,w=(nl*2*pl*(1-pl)+nr*2*pr*(1-pr))/S.length;if(!best||w<best.w)best={w,f,t:(S[i][f]+S[i-1][f])/2};}});\\n  if(!best||best.w>=gini(D)-1e-12)return {leaf:1,lab,box,n:D.length};\\n  const L=D.filter(d=>d[best.f]<best.t),R=D.filter(d=>d[best.f]>=best.t),bl=box.slice(),br=box.slice();if(best.f===0){bl[1]=best.t;br[0]=best.t;}else{bl[3]=best.t;br[2]=best.t;}\\n  return {f:best.f,t:best.t,l:grow(L,depth-1,bl),r:grow(R,depth-1,br)};}\\nconst pred=(n,d)=>n.leaf?n.lab:pred(d[n.f]<n.t?n.l:n.r,d);const leaves=n=>n.leaf?[n]:[...leaves(n.l),...leaves(n.r)];\\nconst accOf=(T,D)=>d3.mean(D,d=>pred(T,d)===d[2]?1:0);\\nconst curve=d3.range(1,15).map(k=>{const T=grow(tr,k,[10,100,0,.9]);return {k,tr:accOf(T,tr),te:accOf(T,te)};});\\nconst s=svg(box,720,330),x=d3.scaleLinear([10,100],[55,700]),yS=d3.scaleLinear([0,.9],[290,15]);\\nconst c=row(),dS=slider(c,'max_depth',1,14,1,3),say=status(),cv=svg(box,720,190);\\nfunction draw(){const k=dS.v;dS.o.text(k);const T=grow(tr,k,[10,100,0,.9]),Ls=leaves(T);s.selectAll('*').remove();cv.selectAll('*').remove();\\n  Ls.forEach(l=>s.append('rect').attr('x',x(l.box[0])).attr('y',yS(l.box[3])).attr('width',x(l.box[1])-x(l.box[0])).attr('height',yS(l.box[2])-yS(l.box[3])).attr('fill',l.lab?teal:warm).attr('fill-opacity',.16).attr('stroke',rule).attr('stroke-width',.8));\\n  s.append('g').attr('transform','translate(0,290)').call(d3.axisBottom(x).ticks(9)).style('color',soft);s.append('g').attr('transform','translate(55,0)').call(d3.axisLeft(yS).ticks(5).tickFormat(d3.format('.0%'))).style('color',soft);\\n  s.append('text').attr('x',700).attr('y',324).attr('text-anchor','end').attr('font-size','12px').attr('fill',soft).text('monthly income (₹ thousands)');s.append('text').attr('x',62).attr('y',12).attr('font-size','12px').attr('fill',soft).text('debt as a share of income');\\n  tr.forEach(d=>s.append('circle').attr('cx',x(d[0])).attr('cy',yS(d[1])).attr('r',4).attr('fill',d[2]?teal:warm).attr('stroke','#fff'));\\n  const cx=d3.scaleLinear([1,14],[60,690]),cy=d3.scaleLinear([.6,1],[160,15]);\\n  cv.append('g').attr('transform','translate(0,160)').call(d3.axisBottom(cx).ticks(14).tickFormat(d3.format('d'))).style('color',soft);cv.append('g').attr('transform','translate(60,0)').call(d3.axisLeft(cy).ticks(4).tickFormat(d3.format('.0%'))).style('color',soft);\\n  [['tr',teal,'training'],['te',warm,'test']].forEach(([q,col,l],i)=>{cv.append('path').attr('d',d3.line().x(d=>cx(d.k)).y(d=>cy(d[q]))(curve)).attr('fill','none').attr('stroke',col).attr('stroke-width',2.5);cv.append('text').attr('x',600).attr('y',140-i*16).attr('fill',col).attr('font-size','12px').attr('font-weight',700).text(l+' accuracy');});\\n  cv.append('line').attr('x1',cx(k)).attr('x2',cx(k)).attr('y1',15).attr('y2',160).attr('stroke',ink).attr('stroke-dasharray','4 3');cv.append('text').attr('x',690).attr('y',186).attr('text-anchor','end').attr('font-size','12px').attr('fill',soft).text('max_depth');\\n  const bestK=curve.reduce((a,b)=>b.te>a.te?b:a).k,cur=curve[k-1];\\n  say.html('max_depth = <b>'+k+'</b>: '+Ls.length+' leaves. Training accuracy <b>'+(cur.tr*100).toFixed(0)+'%</b> on 150 past loans, test accuracy <b>'+(cur.te*100).toFixed(1)+'%</b> on 1,000 new ones. '+(k<bestK?'Too few questions: the boxes are too coarse to follow the pattern.':k>bestK+2?'<b style=\\"color:'+warm+'\\">Overfitting:</b> tiny boxes wrap single loans, and test accuracy falls.':'Near the best test accuracy (depth '+bestK+').'));}\\ndS.i.on('input',draw);draw();\\n"
}
\`\`\`

Start with a shallow tree. Increase its depth and watch the number of loans in each region. At what depth does the test score stop improving?

Try limiting the leaf size. Which split disappears first?

### Limitations and Remedies

- **Unstable splits.** Two features may score almost equally. Refit on resampled rows to see whether the root changes.
- **Leakage.** A column recorded after the outcome can give a deceptively pure leaf. Remove columns unavailable at prediction time.
- **Rare classes.** A large majority can dominate every leaf. Check minority recall and precision, then compare class weights on held-out data.
- **Misleading importance.** A feature with many possible thresholds gets many chances to look useful. Compare impurity importance with the score lost when you shuffle that feature on validation data.

### Audit one borderline prediction

Choose a row just below a threshold. Increase only that feature until the row enters the other branch, then trace both paths. If a small measurement error changes the decision, compare a shallower tree or a forest.

## Implementation

### Build a Tree From Scratch

Sort each candidate feature, score the gaps between distinct values and keep the lowest weighted Gini. Repeat on the two subsets. This small implementation uses numeric features and binary labels.

It stops at pure leaves, zero gain or the depth limit.

\`\`\`python
def gini(rows):
    p = sum(y for x, y in rows) / len(rows)
    return 2 * p * (1 - p)

def grow(rows, depth):
    leaf = int(sum(y for x, y in rows) > len(rows) / 2)
    best, choice = gini(rows), None
    if depth == 0 or best == 0:
        return leaf
    for j in range(len(rows[0][0])):
        values = sorted({x[j] for x, y in rows})
        for a, b in zip(values, values[1:]):
            cut = (a + b) / 2
            left = [r for r in rows if r[0][j] <= cut]
            right = [r for r in rows if r[0][j] > cut]
            score = sum(len(g)*gini(g) for g in (left, right)) / len(rows)
            if score < best:
                best, choice = score, (j, cut, left, right)
    if choice is None:
        return leaf
    j, cut, left, right = choice
    return (j, cut, grow(left, depth-1), grow(right, depth-1))

def predict(node, x):
    while isinstance(node, tuple):
        j, cut, left, right = node
        node = left if x[j] <= cut else right
    return node

rows = [((1,2),0), ((2,6),0), ((7,2),0), ((7,8),1), ((8,7),1)]
root = grow(rows, 2)
print("Feature, threshold, left, right:", root)
print("Prediction for (8, 8):", predict(root, (8, 8)))
\`\`\`

The loops rescan the rows for every threshold. For a feature with n distinct values that costs quadratic time at the root. A sorted scan with running class counts avoids repeated partitioning.

### A Decision Tree in scikit-learn

\`\`\`python
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Limit depth so the tree stays readable and doesn't overfit
tree = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)
tree.fit(X_train, y_train)

print(f"Train accuracy: {tree.score(X_train, y_train):.3f}")
print(f"Test  accuracy: {tree.score(X_test, y_test):.3f}")

# The tree as readable rules
print(export_text(tree, feature_names=list(data.feature_names), max_depth=2))
\`\`\`

### Choose Depth Without Peeking

Keep the test rows untouched while choosing depth. Compare cross-validation means and their variation. If two depths perform similarly, inspect the simpler rules first.

\`\`\`python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
train, test, labels, truth = train_test_split(X, y, test_size=0.3, random_state=42)
search = GridSearchCV(DecisionTreeClassifier(random_state=42),
                      {"max_depth": [2, 3, 5, 10]}, cv=5)
search.fit(train, labels)
print(search.best_params_)
print(search.cv_results_["mean_test_score"])
print(search.cv_results_["std_test_score"])
print("Test accuracy:", search.score(test, truth))
\`\`\`

### Predict a price

\`\`\`python
from sklearn.tree import DecisionTreeRegressor, export_text
model = DecisionTreeRegressor(max_depth=1, random_state=0)
model.fit([[1], [2], [3]], [4, 7, 10])
print(export_text(model))
print(model.predict([[2], [5]]))
\`\`\`

Try a value above the largest training input. The prediction stays at the value of the last leaf.

## Test Yourself

### Three Ways to Check Your Understanding

- **Visual challenge.** In the first experiment, sketch the two cuts needed to isolate the upper-right group. Explain why the second cut stops at the first.
- **Coding challenge.** In the from-scratch example, change the depth to zero. The root now predicts the majority class, so the prediction for (8, 8) changes from one to zero.

- **Regression.** What price would a squared-error leaf predict for 4, 7 and 10?

\`\`\`quiz
{
  "id": "gini-quiz",
  "title": "Construction Check",
  "description": "Test your grasp of how trees choose splits",
  "questions": [
    {
      "id": "g1",
      "type": "multiple-choice",
      "question": "A node contains 30 of class A and 30 of class B. Its Gini impurity is:",
      "options": [
        "0",
        "0.25",
        "0.5",
        "1.0"
      ],
      "correctAnswer": 2,
      "explanation": "Gini = 1 - 0.5^2 - 0.5^2 = 0.5, the maximum for two classes."
    },
    {
      "id": "g2",
      "type": "multiple-choice",
      "question": "When choosing the root split, we pick the feature with the:",
      "options": [
        "Highest Gini impurity",
        "Lowest weighted-average child Gini",
        "Most categories",
        "Largest node"
      ],
      "correctAnswer": 1,
      "explanation": "We want children as pure as possible, so we minimise the size-weighted average impurity of the children."
    },
    {
      "id": "g3",
      "type": "multiple-choice",
      "question": "For a numeric feature, candidate thresholds are taken at:",
      "options": [
        "Every integer",
        "Midpoints between adjacent sorted values",
        "The mean only",
        "Random points"
      ],
      "correctAnswer": 1,
      "explanation": "Sort the values and test the midpoint between each adjacent pair as a possible threshold."
    }
  ],
  "passingScore": 67,
  "feedbackOnPass": "You understand how trees are grown from data.",
  "feedbackOnFail": "Revisit the worked split in Mathematics."
}
\`\`\`

\`\`\`quiz
{
  "id": "trees-final-quiz",
  "title": "Reading a tree",
  "description": "Tie the whole article together",
  "questions": [
    {
      "id": "f1",
      "type": "multiple-choice",
      "question": "A decision tree partitions feature space using:",
      "options": [
        "Smooth curves",
        "Axis-aligned rectangular cuts",
        "A single straight line",
        "Circular regions"
      ],
      "correctAnswer": 1,
      "explanation": "Each split is one threshold on one feature, so regions are axis-aligned rectangles."
    },
    {
      "id": "leaf-mean",
      "question": "A regression leaf contains sale prices of 4, 7 and 10. What does a squared-error tree predict?",
      "type": "multiple-choice",
      "options": [
        "10",
        "7",
        "4"
      ],
      "correctAnswer": 1,
      "explanation": "The mean minimizes squared error. Here the mean is 21 ÷ 3."
    }
  ],
  "passingScore": 75,
  "feedbackOnPass": "Try changing the depth and predicting which leaves will split.",
  "feedbackOnFail": "Skim the Mathematics and Intuition tabs and try again."
}
\`\`\`

\`\`\`quiz
{
  "id": "tree-apply",
  "title": "Predict, calculate, debug",
  "description": "Choose an answer, then check the reasoning.",
  "passingScore": 66,
  "feedbackOnPass": "Try explaining each answer without looking at the choices.",
  "feedbackOnFail": "Use the explanations to identify which experiment to repeat.",
  "questions": [
    {
      "id": "tree-apply0",
      "type": "multiple-choice",
      "question": "One child has 8 rows and Gini 0.5. The other has 2 rows and Gini 0. What is the split score?",
      "options": [
        "0.25",
        "0.4",
        "0.5"
      ],
      "correctAnswer": 1,
      "explanation": "The mixed child holds 80% of the rows, so its contribution is 0.8 times 0.5."
    },
    {
      "id": "tree-apply1",
      "type": "multiple-choice",
      "question": "At larger depths, training accuracy rises and validation accuracy falls. What would you try first?",
      "options": [
        "Increase the depth",
        "Report training accuracy",
        "Raise the minimum leaf size"
      ],
      "correctAnswer": 2,
      "explanation": "Larger leaves prevent the tree from isolating individual observations. Check the new validation score."
    },
    {
      "id": "gini-calculation",
      "type": "multiple-choice",
      "question": "What is the Gini impurity with nine circles and one square?",
      "options": [
        "0.1",
        "0.18",
        "0.9"
      ],
      "correctAnswer": 1,
      "explanation": "The two orders each contribute 0.9 × 0.1. Their sum is 0.18."
    }
  ]
}
\`\`\`

## Summary

A tree asks one question at each split. In classification, a useful split leaves the groups less mixed. In regression, a useful split reduces prediction error. Use validation data to decide when to stop.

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
`;export{t as default};
