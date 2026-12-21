const t=`---
id: random-forests-article
title: Random Forests
description: Train several trees on the same table. Which rows does each tree see? Where do their predictions disagree?
searchDescription: "Follow one applicant through four decision trees. Inspect bootstrap samples, compare votes and see how a random forest combines different predictions."
heroImage: /images/lessons/forest.svg
duration: 30
difficulty: intermediate
tags:
  - machine-learning
  - classification
  - regression
  - ensembles
timeline:
  - year: 1996
    title: Bagging
    description: Bootstrap aggregation reduces variance
    authors:
      - Breiman
  - year: 2001
    title: Random Forests
    description: Bagging plus random feature subsets
    authors:
      - Breiman
    highlight: true
---

# Random Forests

## Prerequisites

[Decision Trees](/topic/tree-based-methods-article) · [Training and Test Data](/topic/training-test-data-article)

## Evolution

### 1996: Ask a Crowd

One weakness remained. Change a few rows of data and you may get a completely different tree. Breiman turned that into a strength with **bagging**: train many trees on resampled data, and average them. Move the slider from one tree to a hundred:

\`\`\`d3
{
  "width": 760,
  "height": 430,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\nconst f=t=>Math.sin(t)*2+t*.35;let seed=11;const rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;},gs=()=>Math.sqrt(-2*Math.log(rnd()+1e-12))*Math.cos(2*Math.PI*rnd());\\nconst s=svg(box,720,390),x=d3.scaleLinear([0,10],[45,700]),y=d3.scaleLinear([-4,8],[340,15]),say=status(),c=row(),n=slider(c,'Trees in the crowd',1,100,1,1),nw=button(c,'New data',1),T=d3.range(0,10.001,.04);let D,F;\\nconst grow=(d,k)=>{const m=d3.mean(d,p=>p[1]);if(!k||d.length<6)return ()=>m;const o=d.slice().sort((a,b)=>a[0]-b[0]);let S=d3.sum(o,p=>p[1]),l=0,best=-1,cut=null;for(let i=1;i<o.length;i++){l+=o[i-1][1];if(o[i][0]===o[i-1][0])continue;const q=l*l/i+(S-l)**2/(o.length-i);if(q>best||cut===null){best=q;cut=(o[i][0]+o[i-1][0])/2;}}if(cut===null)return ()=>m;const a=grow(o.filter(p=>p[0]<cut),k-1),b=grow(o.filter(p=>p[0]>=cut),k-1);return t=>t<cut?a(t):b(t);};\\nconst fresh=()=>{D=d3.range(150).map(()=>{const t=rnd()*10;return [t,f(t)+gs()*1.2];});F=d3.range(100).map(()=>grow(D.map(()=>D[Math.floor(rnd()*D.length)]),6)).map(t=>T.map(t));};\\nfunction draw(){const k=n.v;s.selectAll('*').remove();frame(s,x,y,'x','y',6,6);const g=clipTo(s,x,y),A=T.map((_,i)=>d3.mean(F.slice(0,k),r=>r[i])),p=(v,col,w,o=1,d=null)=>g.append('path').attr('d',d3.line().x((_,i)=>x(T[i])).y(q=>y(q))(v)).attr('fill','none').attr('stroke',col).attr('stroke-width',w).attr('stroke-opacity',o).attr('stroke-dasharray',d);\\n  D.forEach(q=>g.append('circle').attr('cx',x(q[0])).attr('cy',y(q[1])).attr('r',3.5).attr('fill',ink).attr('fill-opacity',.35));if(k>1)F.slice(0,Math.min(k,12)).forEach(r=>p(r,warm,1,.28));p(T.map(f),ink,2,.8,'6 5');p(A,k>1?teal:warm,3.5);\\n  const e=d3.mean(A,(v,i)=>(v-f(T[i]))**2);n.o.text(k);say.text((k>1?'The average of '+k+' trees':'One tree')+' is typically off the true curve (dashed) by '+Math.sqrt(e).toFixed(2)+' units. '+(k>1?'Thin orange lines are single trees.':'It jumps at every split and chases the noise.'));}\\nn.i.on('input',draw);nw.on('click',()=>{fresh();draw();});fresh();draw();\\n"
}
\`\`\`

Breiman put it this way: "The vital element is the instability of the prediction method." If the trees all agreed, averaging would change nothing.

### 2001: Give Each Split a Different Choice

Tin Kam Ho, and also Yali Amit and Donald Geman, had tried giving each tree only some of the features. In 2001 Breiman combined that with bagging and called the result **random forests**. Trees that see different features make different mistakes, so the average improves further.

### What Grew From It

| Problem left over | What came next |
|---|---|
| Averaging cannot fix a mistake that all trees share | Gradient boosting, 2001: each tree corrects the ones before it |
| Boosting is slow on large data | XGBoost, 2016 |
| A forest is hard to explain | Feature importance, and single pruned trees |

## Intuition

### Grow four trees

Follow one applicant through the four trees. Start with the sample drawer. Look for a row that appears twice and another that disappears.

\`\`\`d3
{
  "width": 840,
  "height": 640,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst d3range=n=>Array.from({length:n},(_,i)=>i);\\nconst D=[['Asha','Y','Y','N',62,'R'],['Bala','Y','N','N',45,'R'],['Chitra','N','N','Y',24,'D'],['Dev','Y','Y','Y',31,'D'],['Esha','N','Y','N',51,'R'],['Farid','N','N','N',29,'D'],['Gita','Y','N','Y',33,'R'],['Hari','N','Y','Y',47,'D']];\\nconst NEW=['Ishaan','Y','N','N',36];\\nconst FE=[{n:'Job',q:'Job?',i:1},{n:'Home',q:'Home?',i:2},{n:'Missed',q:'Missed?',i:3},{n:'Income',q:'Income',i:4,num:1}],NT=4,MF=2;\\nlet seed=1;const rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;};\\nconst giniL=L=>{if(!L.length)return 0;const r=L.filter(d=>d[5]==='R').length/L.length;return 1-r*r-(1-r)**2;};\\nconst tally=L=>{const r=L.filter(d=>d[5]==='R').length;return [r,L.length-r];};\\nconst qtxt=(f,cut)=>f.num?'Income ≥ '+cut:f.q;\\nfunction bestCut(L,f){let best=null;const u=[...new Set(L.map(d=>d[f.i]))].sort((a,b)=>a-b);const cuts=f.num?u.slice(1).map((v,j)=>(u[j]+v)/2):['Y'];\\n  cuts.forEach(cut=>{const test=d=>f.num?d[4]>=cut:d[f.i]==='Y',A=L.filter(test),B=L.filter(d=>!test(d));if(!A.length||!B.length)return;const w=(A.length*giniL(A)+B.length*giniL(B))/L.length;if(!best||w<best.w-1e-9)best={f,cut,w};});return best;}\\nfunction buildTree(){const boot=d3range(D.length).map(()=>Math.floor(rnd()*D.length));const B=boot.map(i=>D[i]);const order=[];let id=0;\\n  function grow(pos,depth,fb){const L=pos.map(p=>B[p]),[r,d]=tally(L),node={id:id++,pos,r,d,depth,maj:r>d?'R':d>r?'D':fb};\\n    if(r&&d){const live=FE.filter(f=>bestCut(L,f));if(live.length){const a=live.slice();for(let j=a.length-1;j>0;j--){const k=Math.floor(rnd()*(j+1));[a[j],a[k]]=[a[k],a[j]];}\\n        const pick=a.slice(0,MF).sort((x,y)=>x.i-y.i),cands=pick.map(f=>bestCut(L,f)),best=cands.reduce((m,c)=>c.w<m.w-1e-9?c:m);\\n        node.pick=pick;node.cands=cands;node.dead=FE.filter(f=>!live.includes(f));node.q=best;order.push(node);\\n        const test=p=>best.f.num?B[p][4]>=best.cut:B[p][best.f.i]==='Y';node.yes=grow(pos.filter(test),depth+1,node.maj);node.no=grow(pos.filter(p=>!test(p)),depth+1,node.maj);}}\\n    return node;}\\n  const root=grow(d3range(B.length),0,'R');return {boot,B,root,order,oob:d3range(D.length).filter(i=>!boot.includes(i))};}\\nfunction predict(t,x){let n=t.root;const path=[n.id];while(n.q){const f=n.q.f;n=(f.num?x[4]>=n.q.cut:x[f.i]==='Y')?n.yes:n.no;path.push(n.id);}return {vote:n.maj,path};}\\nconst yel='#facc15';\\nlet F=[],steps=[],at=0,tok=0;\\nfunction make(s0){seed=s0;F=d3range(NT).map(()=>buildTree());steps=[{k:'data'},{k:'boot'}];F[0].order.forEach((n,j)=>steps.push({k:'split',j}));steps.push({k:'one'});for(let t=1;t<NT;t++)steps.push({k:'more',t});steps.push({k:'vote'},{k:'verdict'});}\\nconst s=svg(box,840,560),c=row(),prev=button(c,'◀ Back',0),next=button(c,'Next ▶',1),lab=c.append('span').style('color',soft),again=button(c,'Grow a different forest',0),say=status();\\nconst cols=[{h:'Applicant',w:72},{h:'Job',w:38},{h:'Home',w:46},{h:'Missed',w:54},{h:'Income',w:54},{h:'Truth',w:46}],RH=22;\\nconst nm=L=>{const m=new Map();L.forEach(d=>m.set(d[0],(m.get(d[0])||0)+1));return [...m].map(([k,v])=>v>1?k+' ×'+v:k).join(', ');};\\nconst list=a=>a.length<2?a.join(''):a.slice(0,-1).join(', ')+' and '+a[a.length-1];\\nfunction tableAt(x0,y0,title,rows,o){o=o||{};const g=s.append('g');let x=x0;const cx=cols.map(c=>{const v=x;x+=c.w;return v;});\\n  g.append('text').attr('x',x0).attr('y',y0-26).attr('font-size','12px').attr('font-weight',700).attr('fill',ink).text(title);\\n  cols.forEach((c,j)=>{const f=FE.find(f=>f.i===j),on=f&&o.pick&&o.pick.includes(f),dim=f&&o.pick&&!on;\\n    g.append('rect').attr('x',cx[j]).attr('y',y0-18).attr('width',c.w-3).attr('height',20).attr('rx',3).attr('fill',on?yel:j===5?teal:soft).attr('fill-opacity',on?.5:j===5?.2:.12).attr('opacity',dim?.35:1);\\n    g.append('text').attr('x',cx[j]+4).attr('y',y0-4).attr('font-size','11px').attr('font-weight',700).attr('fill',ink).attr('opacity',dim?.35:1).text(c.h);});\\n  const R=[];rows.forEach((d,i)=>{const y=y0+4+i*RH,rg=g.append('g').attr('opacity',d?(o.rowOn&&!o.rowOn(i)?.25:1):1);R.push(rg);\\n    rg.append('rect').attr('class','hl').attr('x',x0-3).attr('y',y).attr('width',x-x0).attr('height',RH-2).attr('rx',3).attr('fill',yel).attr('fill-opacity',0);\\n    if(o.oob&&o.oob.includes(i))rg.append('rect').attr('x',x0-3).attr('y',y).attr('width',x-x0).attr('height',RH-2).attr('rx',3).attr('fill','none').attr('stroke',warm).attr('stroke-dasharray','4 3');\\n    if(!d){rg.append('text').attr('x',x0+4).attr('y',y+15).attr('font-size','11px').attr('fill',soft).text('—');return;}\\n    d.forEach((v,j)=>{const f=FE.find(f=>f.i===j),dim=f&&o.pick&&!o.pick.includes(f);rg.append('text').attr('x',cx[j]+4).attr('y',y+15).attr('font-size','12px').attr('font-weight',j===5||j===0?700:400).attr('fill',j===5?(v==='R'?teal:warm):ink).attr('opacity',dim?.3:1).text(v);});\\n    if(o.mult&&o.mult[i]>1)rg.append('text').attr('x',x+4).attr('y',y+15).attr('font-size','11px').attr('fill',soft).text('×'+o.mult[i]);\\n    if(o.oob&&o.oob.includes(i))rg.append('text').attr('x',x+4).attr('y',y+15).attr('font-size','11px').attr('fill',warm).text('out of bag');});\\n  return {g,R,cx,right:x};}\\nfunction layout(t,x0,w,y0,gap){const P={};let leaf=0;const nl=(function cnt(n){return n.q?cnt(n.yes)+cnt(n.no):1;})(t.root);\\n  (function walk(n){if(n.q){walk(n.yes);walk(n.no);P[n.id]={x:(P[n.yes.id].x+P[n.no.id].x)/2,y:y0+n.depth*gap,n};}else{P[n.id]={x:x0+(leaf++ +.5)*w/nl,y:y0+n.depth*gap,n};}})(t.root);P.nl=nl;return P;}\\nfunction drawTree(t,o){const md=Math.max(1,...t.order.map(n=>n.depth+1)),P=layout(t,o.x0,o.w,o.y0,Math.min(o.gap,o.room/md)),nl=P.nl;delete P.nl;const W=Math.min(o.nw,o.w/nl-4),H=o.nh,mini=o.mini;const split=new Set(o.split),path=new Set(o.path||[]);\\n  const vis=id=>{const n=P[id].n;if(n.id===0)return true;return Object.values(P).some(p=>p.n.q&&split.has(p.n.id)&&(p.n.yes.id===id||p.n.no.id===id));};\\n  const g=s.append('g');Object.values(P).forEach(p=>{const n=p.n;if(!n.q||!split.has(n.id))return;[[n.yes,'Yes'],[n.no,'No']].forEach(([ch,e])=>{const q=P[ch.id],on=path.has(n.id)&&path.has(ch.id);\\n    g.append('line').attr('x1',p.x).attr('y1',p.y+H/2).attr('x2',q.x).attr('y2',q.y-H/2).attr('stroke',on?ink:soft).attr('stroke-width',on?3:1.3);\\n    if(!mini)g.append('text').attr('x',(p.x+q.x)/2+(e==='Yes'?-5:5)).attr('y',(p.y+H/2+q.y-H/2)/2+4).attr('text-anchor',e==='Yes'?'end':'start').attr('font-size','10px').attr('fill',soft).text(e);});});\\n  Object.values(P).forEach(p=>{const n=p.n;if(!vis(n.id))return;const isLeaf=!n.q,done=isLeaf||split.has(n.id),focus=o.focus===n.id,col=n.maj==='R'?teal:warm,on=path.has(n.id);\\n    g.append('rect').attr('x',p.x-W/2).attr('y',p.y-H/2).attr('width',W).attr('height',H).attr('rx',6).attr('fill',isLeaf?col:focus?yel:'var(--background)').attr('fill-opacity',isLeaf?(on?.9:.2):focus?.45:1).attr('stroke',focus||on?ink:isLeaf?col:rule).attr('stroke-width',focus||on?2.5:1.2);\\n    const lbl=isLeaf?(mini?n.maj:(n.maj==='R'?'Repaid':'Default')):done?(mini?(n.q.f.num?'Inc≥'+n.q.cut:n.q.f.q):qtxt(n.q.f,n.q.cut)):'?';\\n    g.append('text').attr('x',p.x).attr('y',mini?p.y+4:p.y-3).attr('text-anchor','middle').attr('font-size',mini?'11px':'12px').attr('font-weight',700).attr('fill',isLeaf&&on?'#fff':ink).text(lbl);\\n    if(!mini)g.append('text').attr('x',p.x).attr('y',p.y+13).attr('text-anchor','middle').attr('font-size','11px').html('<tspan fill=\\"'+teal+'\\">'+n.r+'</tspan> / <tspan fill=\\"'+warm+'\\">'+n.d+'</tspan>');});\\n  return P;}\\nfunction chips(upto){s.append('text').attr('x',6).attr('y',262).attr('font-size','12px').attr('fill',soft).text('Forest so far:');\\n  F.forEach((t,k)=>{const x=100+k*74,have=k<upto;s.append('rect').attr('x',x).attr('y',248).attr('width',66).attr('height',20).attr('rx',10).attr('fill',have?teal:'none').attr('fill-opacity',have?.2:0).attr('stroke',have?teal:rule).attr('stroke-dasharray',have?null:'3 3');\\n    s.append('text').attr('x',x+33).attr('y',262).attr('text-anchor','middle').attr('font-size','11px').attr('font-weight',have?700:400).attr('fill',have?ink:soft).text('Tree '+(k+1));});}\\nfunction bootTable(t,k,o){return tableAt(470,52,'Tree '+(k+1)+'\\\\'s bootstrap sample (8 draws)',o&&o.empty?d3range(8).map(()=>null):t.B,Object.assign({},o));}\\nfunction draw(){const st=steps[at],my=++tok;s.selectAll('*').remove();const T0=F[0];\\n  const big=(t,o)=>drawTree(t,Object.assign({x0:20,w:800,y0:310,gap:62,room:230,nw:104,nh:38},o));\\n  const oobNames=t=>t.oob.map(i=>D[i][0]);\\n  if(st.k==='data'){tableAt(16,52,'Training data: 8 past applicants',D);bootTable(T0,0,{empty:1});chips(0);\\n    say.html('Start from the training table: 8 applicants, four columns, and what happened. A random forest never trains a tree on this table directly. Each tree gets its own <b>bootstrap sample</b> instead.');}\\n  else if(st.k==='boot'){const L=tableAt(16,52,'Training data: 8 past applicants',D),Bt=bootTable(T0,0,{empty:1});chips(0);Bt.R.forEach(r=>r.remove());\\n    say.html('Draw a row at random, copy it, put it back, and repeat until the sample is as big as the table: 8 draws <b>with replacement</b>.');\\n    T0.boot.forEach((i,k)=>d3.timeout(()=>{if(my!==tok)return;L.R[i].select('.hl').attr('fill-opacity',.6).transition().duration(600).attr('fill-opacity',0);\\n      const y0=56+i*RH+10,y1=56+k*RH+10;s.append('path').attr('d','M'+L.right+','+y0+' C'+(L.right+60)+','+y0+' '+(470-60)+','+y1+' 466,'+y1).attr('fill','none').attr('stroke',yel).attr('stroke-width',2).transition().delay(500).duration(400).attr('opacity',0).remove();\\n      const d=D[i],y=56+k*RH;cols.forEach((c,j)=>s.append('text').attr('x',Bt.cx[j]+4).attr('y',y+15).attr('font-size','12px').attr('font-weight',j===5||j===0?700:400).attr('fill',j===5?(d[5]==='R'?teal:warm):ink).text(d[j]));\\n      if(k===7)d3.timeout(()=>{if(my!==tok)return;L.g.remove();tableAt(16,52,'Training data: 8 past applicants',D,{oob:T0.oob});\\n        const twice=D.filter((d,i)=>T0.boot.filter(j=>j===i).length>1).map(d=>d[0]);\\n        say.html('Done. '+(twice.length?list(twice)+' got drawn more than once, so ':'')+list(oobNames(T0))+' never got drawn. They are <b>out of bag</b> for tree 1: it will never see them, which is what the out-of-bag test below relies on.');},700);},300+k*550));}\\n  else if(st.k==='split'){const n=T0.order[st.j],inNode=new Set(n.pos);tableAt(16,52,'Training data',D,{oob:T0.oob});bootTable(T0,0,{pick:n.pick,rowOn:i=>inNode.has(i)});chips(0);\\n    big(T0,{split:T0.order.slice(0,st.j+1).map(x=>x.id),focus:n.id});\\n    const L=n.pos.map(p=>T0.B[p]),other=FE.filter(f=>!n.pick.includes(f)&&!n.dead.includes(f)).map(f=>f.n),srt=n.cands.slice().sort((a,b)=>a.w-b.w),tie=srt.length>1&&Math.abs(srt[0].w-srt[1].w)<1e-9;\\n    let h=(st.j===0?'The root sees the whole sample: ':'Now the node with ')+n.r+' repaid and '+n.d+' defaulted ('+nm(L)+'). ';\\n    if(n.dead.length)h+=list(n.dead.map(f=>f.n))+(n.dead.length>1?' are':' is')+' the same for everyone here, so '+(n.dead.length>1?'they':'it')+' can\\\\'t split. ';\\n    h+='Draw <b>'+MF+' columns at random</b> from the rest: <b>'+list(n.pick.map(f=>f.n))+'</b>'+(other.length?' ('+list(other)+' sit'+(other.length>1?'':'s')+' this one out)':'')+'. ';\\n    h+=n.cands.map(c=>'Best '+c.f.n+' question: '+qtxt(c.f,c.cut)+', weighted Gini '+c.w.toFixed(3)).join('. ')+'. ';\\n    h+=tie?'A tie, so the first is kept: <b>'+qtxt(n.q.f,n.q.cut)+'</b>.':'<b>'+qtxt(n.q.f,n.q.cut)+'</b> wins.';\\n    const pure=[n.yes,n.no].filter(x=>!x.q).map(x=>(x===n.yes?'The Yes side':'The No side')+' ('+x.r+' / '+x.d+') is pure, a leaf');if(pure.length)h+=' '+pure.join('; ')+'.';\\n    say.html(h);}\\n  else if(st.k==='one'){tableAt(16,52,'Training data',D,{oob:T0.oob});bootTable(T0,0,{});chips(1);big(T0,{split:T0.order.map(x=>x.id)});\\n    say.html('Tree 1 is finished: every leaf is pure. Forests usually grow each tree this deep and skip pruning. One deep tree overfits, but the vote across many trees evens that out.');}\\n  else if(st.k==='more'){const t=F[st.t];tableAt(16,52,'Training data',D,{oob:t.oob});bootTable(t,st.t,{});chips(st.t+1);big(t,{split:t.order.map(x=>x.id)});\\n    const r=t.order[0];say.html('<b>Repeat.</b> Tree '+(st.t+1)+' gets a fresh bootstrap sample (out of bag: '+list(oobNames(t))+') and fresh random columns at every node. '+(r?'At its root it drew '+list(r.pick.map(f=>f.n))+' and asks <b>'+qtxt(r.q.f,r.q.cut)+'</b>.':'Its sample happened to be all one class, so it is a single leaf.')+' Same data, same algorithm, a different tree.');}\\n  else{const vote=st.k==='vote',pr=F.map(t=>predict(t,NEW));tableAt(16,52,'Training data',D);chips(NT);\\n    const nx=470;s.append('text').attr('x',nx).attr('y',26).attr('font-size','12px').attr('font-weight',700).attr('fill',ink).text('A new applicant');let x=nx;\\n    cols.forEach((c,j)=>{s.append('rect').attr('x',x).attr('y',34).attr('width',c.w-3).attr('height',20).attr('rx',3).attr('fill',soft).attr('fill-opacity',.12);s.append('text').attr('x',x+4).attr('y',48).attr('font-size','11px').attr('font-weight',700).attr('fill',ink).text(c.h);s.append('text').attr('x',x+4).attr('y',74).attr('font-size','12px').attr('font-weight',j===0?700:400).attr('fill',ink).text(j<5?NEW[j]:'?');x+=c.w;});\\n    s.append('text').attr('x',nx).attr('y',120).attr('font-size','12px').attr('fill',soft).text('Votes');\\n    const bx=[nx,nx+150],tl=[0,0],tt=bx.map((b,i)=>{s.append('rect').attr('x',b).attr('y',130).attr('width',140).attr('height',70).attr('rx',8).attr('fill',i?warm:teal).attr('fill-opacity',.15).attr('stroke',i?warm:teal);\\n      s.append('text').attr('x',b+70).attr('y',152).attr('text-anchor','middle').attr('font-size','12px').attr('fill',ink).text(i?'Default':'Repaid');return s.append('text').attr('x',b+70).attr('y',188).attr('text-anchor','middle').attr('font-size','28px').attr('font-weight',700).attr('fill',i?warm:teal).text(vote?0:pr.filter(p=>p.vote===(i?'D':'R')).length);});\\n    const show=k=>{drawTree(F[k],{x0:k*210+8,w:194,y0:332,gap:52,room:212,nw:54,nh:26,mini:1,split:F[k].order.map(x=>x.id),path:pr[k].path});\\n      s.append('text').attr('x',k*210+105).attr('y',300).attr('text-anchor','middle').attr('font-size','12px').attr('font-weight',700).attr('fill',ink).text('Tree '+(k+1)+' → '+(pr[k].vote==='R'?'Repaid':'Default'));};\\n    s.append('text').attr('x',6).attr('y',284).attr('font-size','11px').attr('fill',soft).text('In every tree the left branch is Yes, the right is No. The thick path is Ishaan\\\\'s route.');\\n    if(vote){say.html('Ishaan applies: steady job, rents, never missed a payment, income ₹36k. Send the row down <b>every</b> tree. Each tree follows its own questions to a leaf and casts one vote.');\\n      F.forEach((t,k)=>d3.timeout(()=>{if(my!==tok)return;show(k);const i=pr[k].vote==='R'?0:1;tl[i]++;tt[i].text(tl[i]);\\n        if(k===NT-1){const r=tl[0],d=tl[1];d3.timeout(()=>{if(my!==tok)return;say.html('Count the votes: '+r+' for Repaid, '+d+' for Default. The forest predicts <b>'+(r>d?'Repaid':r<d?'Default':'a tie')+'</b>. The trees disagree because each saw different rows and different columns. That disagreement is the point.');},300);}},400+k*900));}\\n    else{F.forEach((t,k)=>show(k));const r=pr.filter(p=>p.vote==='R').length;\\n      say.html('<b>The whole recipe:</b> (1) draw a bootstrap sample; (2) grow a full tree, drawing a few random columns at every node; (3) repeat for every tree; (4) to predict, let every tree vote. Here: '+r+' to '+(NT-r)+', '+(r>NT-r?'Repaid':r<NT-r?'Default':'a tie')+'. Real forests use hundreds of trees and, for classification, about √(number of columns) columns per split.');}}\\n  lab.text('Step '+(at+1)+' of '+steps.length);prev.attr('disabled',at===0?true:null).style('opacity',at===0?.4:1);next.attr('disabled',at===steps.length-1?true:null).style('opacity',at===steps.length-1?.4:1);}\\nprev.on('click',()=>{if(at>0){at--;draw();}});next.on('click',()=>{if(at<steps.length-1){at++;draw();}});\\nagain.on('click',()=>{const ph=steps[at].k;make(1+Math.floor(Math.random()*1e6));at=ph==='vote'||ph==='verdict'?steps.findIndex(x=>x.k===ph):ph==='data'?0:1;draw();});\\nmake(358);draw();"
}
\`\`\`

Each tree draws eight times from eight applicants. After each draw the row goes back into the pool. This is a **bootstrap sample**. Training several trees on separate samples and combining their predictions is called **bagging**.

At each split, a tree in this example can ask about two of the four columns. The next split gets a fresh choice. This gives a weaker predictor a chance when one strong feature would otherwise win every time.

### How to read the vote

The diagram gives each tree one vote. If three trees choose A and one chooses B, A wins. Some implementations average the leaf probabilities. Three close votes for A can lose to one confident vote for B.

For regression, average the predicted numbers. Trees predicting 4, 7 and 10 give a forest prediction of 7.

## Mathematics

\`\`\`learninglab
{"kind":"forest"}
\`\`\`

### How often does a row get left out?

Pick one of the eight rows. The chance of missing it on the first draw is 7/8. Each draw starts with all eight rows available. The chance of missing it eight times is therefore $(7/8)^8$, about 34%.

With $n$ rows and $n$ draws, the probability is $(1-1/n)^n$. As $n$ grows this approaches $1/e$, about 36.8%. A row left out of a tree’s sample is **out of bag** for that tree.

### How out-of-bag error works

A bootstrap sample leaves out about a third of the rows on average. For each row, collect votes from the trees that left it out. The fraction of rows these votes classify incorrectly is the **out-of-bag error**.

[sidenote: OOB estimates rely on rows being interchangeable. For grouped or time-ordered data, validate on separate groups or future periods.]

Here is a real forest, small enough to see whole: eight past applicants, seven trees. Each tree gets its own [bootstrap sample](/topic/bagging-article) and two randomly chosen features, and learns a single question from them.

Press the button to grow a different forest:

\`\`\`d3
{
  "width": 840,
  "height": 480,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nconst D=[['Asha','Y','Y','N',62,'R'],['Bala','Y','N','N',45,'R'],['Chitra','N','N','Y',24,'D'],['Dev','Y','Y','Y',31,'D'],['Esha','N','Y','N',51,'R'],['Farid','N','N','N',29,'D'],['Gita','Y','N','Y',33,'R'],['Hari','N','Y','Y',47,'D']];\\nconst NEW=['New: Ishaan','Y','N','N',36,'?'];\\nconst FE=[{n:'Job',a:'job',i:1},{n:'Home',a:'home',i:2},{n:'Missed',a:'miss',i:3},{n:'Income',a:'inc',i:4,num:1}],K=7;\\nlet seed=3;const rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;};\\nconst gini=L=>{if(!L.length)return 0;const r=L.filter(d=>d[5]==='R').length/L.length;return 1-r*r-(1-r)**2;};\\nconst maj=(L,fb)=>{const r=L.filter(d=>d[5]==='R').length,d=L.length-r;return r>d?'R':d>r?'D':fb;};\\nfunction stump(B,feats){const fb=maj(B,'R');let best={w:gini(B),q:null};\\n  feats.forEach(f=>{const u=[...new Set(B.map(d=>d[4]))].sort((a,b)=>a-b),cuts=f.num?u.slice(1).map((v,j)=>(u[j]+v)/2):['Y'];\\n    cuts.forEach(cut=>{const test=d=>f.num?d[4]>=cut:d[f.i]==='Y',L=B.filter(test),R=B.filter(d=>!test(d));if(!L.length||!R.length)return;const w=(L.length*gini(L)+R.length*gini(R))/B.length;if(w<best.w-1e-9)best={w,q:{f,cut,test,yes:maj(L,fb),no:maj(R,fb)}};});});\\n  const q=best.q;return {label:q?(q.f.num?'Inc ≥ '+q.cut:q.f.n+'?'):'(no split)',feats:feats.map(f=>f.a).join(' · '),vote:d=>q?(q.test(d)?q.yes:q.no):fb};}\\nlet F=[];function grow(){F=d3.range(K).map(()=>{const idx=d3.range(D.length).map(()=>Math.floor(rnd()*D.length)),inb=d3.range(D.length).map(i=>idx.filter(j=>j===i).length);const a=FE.slice();for(let j=a.length-1;j>0;j--){const r=Math.floor(rnd()*(j+1));[a[j],a[r]]=[a[r],a[j]];}const fs=a.slice(0,2);return {inb,...stump(idx.map(i=>D[i]),fs)};});}\\nconst s=svg(box,840,370),c=row(),again=button(c,'Grow a new forest',1),say=status();\\nconst cols=[{h:'Applicant',w:92},{h:'Job',w:38},{h:'Home',w:44},{h:'Missed',w:52},{h:'Income',w:52},{h:'Truth',w:46}];\\nfunction draw(){s.selectAll('*').remove();let x0=6;const cx=[];cols.forEach(c=>{cx.push(x0);x0+=c.w;});const tx=k=>x0+6+k*54,ox=tx(K)+6,rowY=i=>72+i*28;\\n  cols.forEach((c,j)=>s.append('text').attr('x',cx[j]+4).attr('y',60).attr('font-size','11px').attr('font-weight',700).attr('fill',ink).text(c.h));\\n  F.forEach((t,k)=>{s.append('text').attr('x',tx(k)+25).attr('y',22).attr('text-anchor','middle').attr('font-size','11px').attr('font-weight',700).attr('fill',ink).text('Tree '+(k+1));s.append('text').attr('x',tx(k)+25).attr('y',40).attr('text-anchor','middle').attr('font-size','10px').attr('fill',teal).text(t.label);s.append('text').attr('x',tx(k)+25).attr('y',56).attr('text-anchor','middle').attr('font-size','9px').attr('fill',soft).text(t.feats);});\\n  s.append('text').attr('x',ox+4).attr('y',60).attr('font-size','11px').attr('font-weight',700).attr('fill',ink).text('OOB vote');\\n  let wrong=0,scored=0;\\n  [...D,NEW].forEach((d,i)=>{const y=rowY(i)+(i===D.length?10:0),isNew=i===D.length;if(isNew)s.append('line').attr('x1',6).attr('x2',834).attr('y1',y-6).attr('y2',y-6).attr('stroke',rule);\\n    [d[0],d[1],d[2],d[3],d[4],d[5]].forEach((v,j)=>s.append('text').attr('x',cx[j]+4).attr('y',y+12).attr('font-size','12px').attr('font-weight',j===5?700:400).attr('fill',j===5?(v==='R'?teal:v==='D'?warm:soft):ink).text(v));\\n    const votes=[];F.forEach((t,k)=>{const n=isNew?0:t.inb[i];if(n){s.append('rect').attr('x',tx(k)).attr('y',y-3).attr('width',50).attr('height',22).attr('rx',4).attr('fill',soft).attr('fill-opacity',.15);s.append('text').attr('x',tx(k)+25).attr('y',y+12).attr('text-anchor','middle').attr('font-size','11px').attr('fill',soft).text('in ×'+n);}\\n      else{const v=t.vote(d);votes.push(v);s.append('rect').attr('x',tx(k)).attr('y',y-3).attr('width',50).attr('height',22).attr('rx',4).attr('fill',v==='R'?teal:warm).attr('fill-opacity',.85);s.append('text').attr('x',tx(k)+25).attr('y',y+12).attr('text-anchor','middle').attr('font-size','12px').attr('font-weight',700).attr('fill','#fff').text(v);}});\\n    const r=votes.filter(v=>v==='R').length,dd=votes.length-r,m=!votes.length?null:r>dd?'R':dd>r?'D':'tie';\\n    let txt=!votes.length?'no OOB tree':r+'R '+dd+'D → '+m;if(!isNew&&m&&m!=='tie'){scored++;if(m!==d[5]){wrong++;txt+=' ✗';}else txt+=' ✓';}\\n    s.append('text').attr('x',ox+4).attr('y',y+12).attr('font-size','12px').attr('font-weight',700).attr('fill',!isNew&&txt.endsWith('✗')?warm:ink).text(isNew?r+'R '+dd+'D → '+(r>dd?'Repaid':'Default'):txt);});\\n  say.html('Grey cells: the row was drawn into that tree\\\\'s bootstrap (×2 means drawn twice). Coloured cells: the row was <b>out of bag</b> for that tree, so the tree votes on it as unseen data. Each tree is a one-question stump chosen from 2 random features. <b>Out-of-bag error: '+wrong+' of '+scored+'</b> applicants misclassified'+(scored<D.length?' ('+(D.length-scored)+' had no OOB vote or a tie)':'')+'. The last row is a new applicant: every tree votes, and the majority decides.');}\\nagain.on('click',()=>{grow();draw();});grow();draw();\\n"
}
\`\`\`

A row drawn twice into one tree's bootstrap means some other row was left out. With 8 rows, each tree misses about $(7/8)^8 \\approx 34\\%$ of them, which is where "roughly a third" comes from.

With only eight rows and one-question trees, the out-of-bag error jumps around from one forest to the next. With hundreds of rows and trees it settles down, which is what makes it a useful estimate.

### Why Averaging Helps

Suppose each tree produces a numerical score with variance $\\sigma^2$, and each pair of scores has correlation $\\rho$.

For $T$ trees, the variance of their average adds $T$ variance terms and $T(T-1)$ covariance terms, then divides by $T^2$.

$$\\operatorname{Var}(\\bar f)=\\sigma^2\\left(\\rho+\\frac{1-\\rho}{T}\\right)$$

For example, ten independent scores with variance 1 give an average with variance 0.1. If their pairwise correlation is 0.5, the result is 0.55. When every tree is a copy, the variance stays at 1.

This calculation describes the spread of the average score. Use validation data to measure classification errors.

### What does another hundred trees contribute?

Suppose tree predictions each have variance 9 and pairwise correlation 0.4. The variance shared across the forest is 3.6. The other 5.4 is divided among the trees when you average their predictions.

Ten trees give a variance of 4.14. A hundred give 3.654. Two hundred give 3.627. The last hundred trees save only 0.027 under these assumptions.

Reducing correlation to 0.2 with a hundred trees would give 1.872 if individual variance stayed fixed. More feature randomness may also weaken each tree. Measure the resulting error on new rows.

## In Practice

### How many trees do you need?

The plot trains on 150 simulated loans. Each split considers one of two features. The shading shows how strongly the trees agree. Compare the scores on the same 1,000 new examples as you add trees.

\`\`\`d3
{
  "width": 720,
  "height": 640,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c',blue='#3b82f6',red='#ef4444';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','48px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;},set v(x){i.node().value=x;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px').style('line-height','1.5');\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst fmt=(v,d=2)=>v.toFixed(d).replace('-','−');\\nlet seed=5;const rnd=()=>{seed=(seed*1664525+1013904223)%4294967296;return seed/4294967296;};\\nconst mk=n=>d3.range(n).map(()=>{const inc=10+rnd()*90,dti=rnd()*.9,p=1/(1+Math.exp(-(0.07*(inc-45)-7*(dti-.4))));return [inc,dti,rnd()<p?1:0];});\\nconst tr=mk(150),te=mk(1000);\\nfunction bestSplit(D,fs){let best=null;fs.forEach(f=>{const S=D.slice().sort((a,b)=>a[f]-b[f]);let ones=0;const tot=d3.sum(S,d=>d[2]);for(let i=1;i<S.length;i++){ones+=S[i-1][2];if(S[i][f]===S[i-1][f])continue;const nl=i,nr=S.length-i,pl=ones/nl,pr=(tot-ones)/nr,w=(nl*2*pl*(1-pl)+nr*2*pr*(1-pr))/S.length;if(!best||w<best.w)best={w,f,t:(S[i][f]+S[i-1][f])/2};}});return best;}\\nfunction grow(D,feats){const r=d3.mean(D,d=>d[2]),lab=r>=.5?1:0,g0=2*r*(1-r);if(D.length<2||r===0||r===1)return {leaf:1,lab};\\n  const fs=feats();let best=bestSplit(D,fs);if(!best||best.w>=g0-1e-12)best=bestSplit(D,[0,1]);\\n  if(!best||best.w>=g0-1e-12)return {leaf:1,lab};\\n  return {f:best.f,t:best.t,l:grow(D.filter(d=>d[best.f]<best.t),feats),r:grow(D.filter(d=>d[best.f]>=best.t),feats)};}\\nconst pred=(n,d)=>n.leaf?n.lab:pred(d[n.f]<n.t?n.l:n.r,d);\\nconst single=grow(tr,()=>[0,1]),singleAcc=d3.mean(te,d=>pred(single,d)===d[2]?1:0);\\nconst N=150,forest=d3.range(N).map(()=>grow(d3.range(tr.length).map(()=>tr[Math.floor(rnd()*tr.length)]),()=>[rnd()<.5?0:1]));\\nconst votes=te.map(d=>{let c=0;const v=[];forest.forEach(t=>{c+=pred(t,d);v.push(c);});return v;});\\nconst accAt=k=>d3.mean(te,(d,i)=>((votes[i][k-1]*2>k?1:votes[i][k-1]*2<k?0:1)===d[2])?1:0);\\nconst ks=[1,2,3,5,8,10,15,20,30,40,50,75,100,150],curve=ks.map(k=>({k,a:accAt(k)}));\\nconst s=svg(box,720,320),x=d3.scaleLinear([10,100],[55,700]),yS=d3.scaleLinear([0,.9],[285,15]);\\nconst c=row(),nS=slider(c,'Trees in the forest',0,ks.length-1,1,0),say=status(),cv=svg(box,720,200);\\nconst GX=90,GY=36,cw=(x(100)-x(10))/GX,ch=(yS(0)-yS(.9))/GY,G=[];for(let j=0;j<GY;j++)for(let i=0;i<GX;i++)G.push([10+90*(i+.5)/GX,.9-.9*(j+.5)/GY]);\\nconst GV=G.map(p=>{let c2=0;return forest.map(t=>c2+=pred(t,p));});\\nfunction draw(){const k=ks[nS.v];nS.o.text(k);s.selectAll('*').remove();cv.selectAll('*').remove();\\n  G.forEach((p,i)=>{const v=GV[i][k-1]/k;s.append('rect').attr('x',x(10)+(i%GX)*cw).attr('y',yS(.9)+Math.floor(i/GX)*ch).attr('width',cw+.5).attr('height',ch+.5).attr('fill',v>=.5?teal:warm).attr('fill-opacity',.08+.22*Math.abs(v-.5)*2);});\\n  s.append('g').attr('transform','translate(0,285)').call(d3.axisBottom(x).ticks(9)).style('color',soft);s.append('g').attr('transform','translate(55,0)').call(d3.axisLeft(yS).ticks(5).tickFormat(d3.format('.0%'))).style('color',soft);\\n  s.append('text').attr('x',700).attr('y',316).attr('text-anchor','end').attr('font-size','12px').attr('fill',soft).text('monthly income (₹ thousands)');s.append('text').attr('x',62).attr('y',12).attr('font-size','12px').attr('fill',soft).text('debt as a share of income · darker = more trees agree');\\n  tr.forEach(d=>s.append('circle').attr('cx',x(d[0])).attr('cy',yS(d[1])).attr('r',3.5).attr('fill',d[2]?teal:warm).attr('stroke','#fff'));\\n  const cx=d3.scaleLog([1,150],[60,690]),cy=d3.scaleLinear([.65,.85],[170,15]);\\n  cv.append('g').attr('transform','translate(0,170)').call(d3.axisBottom(cx).tickValues([1,2,5,10,20,50,100,150]).tickFormat(d3.format('d'))).style('color',soft);cv.append('g').attr('transform','translate(60,0)').call(d3.axisLeft(cy).ticks(4).tickFormat(d3.format('.0%'))).style('color',soft);\\n  cv.append('line').attr('x1',60).attr('x2',690).attr('y1',cy(singleAcc)).attr('y2',cy(singleAcc)).attr('stroke',warm).attr('stroke-width',2).attr('stroke-dasharray','6 4');cv.append('text').attr('x',686).attr('y',cy(singleAcc)+16).attr('text-anchor','end').attr('fill',warm).attr('font-size','12px').attr('font-weight',700).text('one full tree on all the data');\\n  cv.append('path').attr('d',d3.line().x(d=>cx(d.k)).y(d=>cy(d.a))(curve)).attr('fill','none').attr('stroke',teal).attr('stroke-width',2.5);curve.forEach(d=>cv.append('circle').attr('cx',cx(d.k)).attr('cy',cy(d.a)).attr('r',3).attr('fill',teal));\\n  cv.append('text').attr('x',66).attr('y',12).attr('font-size','12px').attr('fill',teal).attr('font-weight',700).text('forest test accuracy (1,000 new loans)');cv.append('line').attr('x1',cx(k)).attr('x2',cx(k)).attr('y1',15).attr('y2',170).attr('stroke',ink).attr('stroke-dasharray','4 3');cv.append('text').attr('x',690).attr('y',196).attr('text-anchor','end').attr('font-size','12px').attr('fill',soft).text('number of trees (log scale)');\\n  say.html('<b>'+k+'</b> tree'+(k>1?'s':'')+', each grown to full depth on its own bootstrap sample, looking at one random feature per split. Majority vote: test accuracy <b>'+(accAt(k)*100).toFixed(1)+'%</b>, against <b>'+(singleAcc*100).toFixed(1)+'%</b> for one full tree on all 150 loans.');}\\nnS.i.on('input',draw);draw();\\n"
}
\`\`\`

Look for the point where adding trees has little effect. Record how long prediction takes there. Double the tree count and check whether the extra work helps.

### Which settings matter?

- **max_features** controls how many columns compete at a split. Too few choices can weaken each tree.
- **min_samples_leaf** keeps a prediction from relying on just one training row.
- **n_estimators** determines the number of trees. More trees take more memory and prediction time.

### When the estimate can mislead you

If several rows belong to one customer, a tree may see that customer even when a particular row is out of bag. Keep whole customers together during validation.

A feature with many possible cuts gets many chances to reduce impurity. Shuffle it on held-out rows and measure how far the score falls. A correlated feature can hide the effect.

### One Tree or a Forest?

| Property | Single tree | Random forest |
|---|---|---|
| Interpretability | Excellent (readable) | Limited (hundreds of trees) |
| Accuracy | Can work well for simple rules | Often improves on an unstable tree |
| Variance | High | Low |
| Use when | You must explain every decision | You need a strong tabular baseline |

**Takeaway.** Start with a shallow tree you can inspect. Compare a forest on the same validation rows. For operations such as routing support tickets, weigh any accuracy improvement against the cost of explaining a routing decision.

### Check whether the votes are reliable probabilities

Group out-of-fold predictions into probability ranges. Among cases receiving about 80% positive votes, check the observed positive rate. A vote fraction can rank examples well even when its numerical probability needs calibration.

## Implementation

### A Random Forest with OOB Scoring

\`\`\`python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np

data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

forest = RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",   # random subset of features per split
    oob_score=True,        # free validation from out-of-bag rows
    random_state=42,
)
forest.fit(X_train, y_train)

print(f"OOB accuracy:  {forest.oob_score_:.3f}")
print(f"Test accuracy: {forest.score(X_test, y_test):.3f}")

# Which features does the forest rely on?
importances = forest.feature_importances_
top = np.argsort(importances)[::-1][:5]
print("\\nTop 5 features:")
for i in top:
    print(f"  {data.feature_names[i]:<25} {importances[i]:.3f}")
\`\`\`

**Takeaway.** A single prediction visits one node per level in each tree. Scikit-learn averages the trees’ class probabilities before selecting the class. The majority-vote demonstration uses one vote per tree, which can differ when leaves are mixed.

### Compare tree predictions in a regression forest

\`\`\`python
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
import numpy as np

X, y = load_diabetes(return_X_y=True)
train, test, labels, truth = train_test_split(X, y, random_state=42)
forest = RandomForestRegressor(n_estimators=50, random_state=7).fit(train, labels)
values = [tree.predict(test[:1])[0] for tree in forest.estimators_]
print("First five trees", values[:5])
print("Mean", np.mean(values), "Forest", forest.predict(test[:1])[0])
print("Mean absolute error", np.abs(forest.predict(test) - truth).mean())
\`\`\`

## Test Yourself

Which trees can evaluate a row that appeared twice in tree 1 and never in tree 2? Check your answer in the out-of-bag diagram.

\`\`\`quiz
{
  "id": "forest-review",
  "title": "Which trees get a vote?",
  "description": "Tie the whole article together",
  "questions": [
    {
      "id": "f2",
      "type": "multiple-choice",
      "question": "What does bootstrapping provide in a random forest?",
      "options": [
        "A single best tree",
        "A different resampled dataset per tree",
        "Smaller features",
        "Faster training only"
      ],
      "correctAnswer": 1,
      "explanation": "Each tree gets a fresh draw of training rows. The same row can appear more than once."
    },
    {
      "id": "f3",
      "type": "multiple-choice",
      "question": "Out-of-bag error is computed from:",
      "options": [
        "A separate test file",
        "Rows left out of each tree's bootstrap",
        "The training rows a tree saw",
        "Cross-validation folds"
      ],
      "correctAnswer": 1,
      "explanation": "For a given row, use predictions from the trees that left it out."
    },
    {
      "id": "f4",
      "type": "multiple-choice",
      "question": "Compared with a single tree, a random forest usually has:",
      "options": [
        "Higher variance, lower accuracy",
        "Lower variance, higher accuracy",
        "Better interpretability",
        "No need for data"
      ],
      "correctAnswer": 1,
      "explanation": "Averaging reduces variance when the trees make different errors. Check the effect on held-out accuracy."
    },
    {
      "id": "tree-apply2",
      "type": "multiple-choice",
      "question": "A row appears twice in one bootstrap sample. Can that tree vote for its out-of-bag prediction?",
      "options": [
        "No",
        "Yes, once",
        "Yes, twice"
      ],
      "correctAnswer": 0,
      "explanation": "The row helped fit this tree. Only trees that omitted the row can contribute to its OOB estimate."
    }
  ],
  "passingScore": 75,
  "feedbackOnPass": "Change the number of trees and check the out-of-bag score again.",
  "feedbackOnFail": "Skim the Mathematics and Intuition tabs and try again."
}
\`\`\`

## Summary

A random forest varies the rows each tree sees and the features available at each split. Combining the predictions helps most when the errors differ across trees.

## Glossary

- **Bootstrap sample**. A sample drawn with replacement.
- **Out of bag**. A training row left out of a particular tree’s sample.
- **Feature subsampling**. Choosing a fresh subset of candidate columns at a split.

## References

- Breiman, L. (1996). [Bagging Predictors](https://doi.org/10.1007/BF00058655). *Machine Learning*, 24(2), 123-140.

- Ho, T. K. (1998). [The Random Subspace Method for Constructing Decision Forests](https://doi.org/10.1109/34.709601). *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 20(8), 832-844.

- Breiman, L. (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324). *Machine Learning*, 45(1), 5-32. [Free copy (PDF)](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf).

- Friedman, J. H. (2001). [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451). *The Annals of Statistics*, 29(5), 1189-1232.

- Chen, T., & Guestrin, C. (2016). [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754). *KDD*.

## Related Concepts

Trace a single split in a [decision tree](/topic/tree-based-methods-article). [Bagging](/topic/bagging-article) explains why averaging helps, while [Extra Trees](/topic/extra-trees-article) adds randomness to the split thresholds.
`;export{t as default};
