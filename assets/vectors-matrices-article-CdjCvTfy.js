const t=`---
id: vectors-matrices-article
title: "Vectors and Matrices: Data as Points, Models as Moves"
heroImage: /images/lessons/distance.svg
description: Which two songs sound most alike? Plot their energy and dance scores to see how distance works.
searchDescription: "Represent songs as vectors of energy and dance scores. Drag a song to find its neighbors, then explore how matrix operations transform points."
duration: 45
difficulty: beginner
estimatedReadTime: 45
authors:
  - name: Arun Ayyar
    github: oldmonkABA
    affiliation: Pratyaksha
date: 2026-12-13
tags:
  - mathematics
  - linear-algebra
  - foundations
timeline:
  - year: 1843
    title: Quaternions
    description: Numbers with a direction in space
    authors:
      - William Rowan Hamilton
  - year: 1844
    title: Linear Extension Theory
    description: A general algebra of directions
    authors:
      - Hermann Grassmann
  - year: 1850
    title: The Word "Matrix"
    description: A name for a rectangular block of numbers
    authors:
      - James Joseph Sylvester
  - year: 1858
    title: A Memoir on the Theory of Matrices
    description: Adds and multiplies whole tables as if they were single numbers
    authors:
      - Arthur Cayley
    highlight: true
  - year: 1881
    title: Vector Analysis
    description: The simpler notation still used today
    authors:
      - Josiah Willard Gibbs
  - year: 1936
    title: Best Low-Rank Approximation
    description: How to shrink a matrix and lose as little as possible
    authors:
      - Carl Eckart
      - Gale Young
  - year: 1999
    title: When Is "Nearest Neighbor" Meaningful?
    description: Shows how distance loses its meaning with many features
    authors:
      - Kevin Beyer
      - and others
---

# Vectors and Matrices: Data as Points, Models as Moves

## Prerequisites

[From Real-World Data to Machine Learning](/topic/intro-to-data-article)

## Evolution

### 1843: Quaternions

#### 2,000 Years Ago: A Counting Board

The *Nine Chapters on the Mathematical Art* is a Chinese handbook of 246 practical problems. Its eighth chapter solves several equations at once, with a puzzle about bundles of grain:

- 3 bundles of the first kind, 2 of the second and 1 of the third give 39 measures
- 2 of the first, 3 of the second and 1 of the third give 34
- 1 of the first, 2 of the second and 3 of the third give 26

How much does one bundle of each kind give? The book places only the *numbers* on a counting board, in columns, and works on the table itself:

\`\`\`d3
{
  "width": 760,
  "height": 375,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst K=[[[1,2,3,26],[2,3,1,34],[3,2,1,39],'The puzzle on the board. Each column is one equation, starting from the right.',[]],\\n[[1,2,3,26],[6,9,3,102],[3,2,1,39],'Multiply the middle column by 3, so that it can be cleared by the right column.',[1]],\\n[[1,2,3,26],[0,5,1,24],[3,2,1,39],'Subtract the right column twice. The first grain is gone from the middle.',[1]],\\n[[3,6,9,78],[0,5,1,24],[3,2,1,39],'Multiply the left column by 3.',[0]],\\n[[0,4,8,39],[0,5,1,24],[3,2,1,39],'Subtract the right column once.',[0]],\\n[[0,20,40,195],[0,5,1,24],[3,2,1,39],'Multiply the left column by 5.',[0]],\\n[[0,0,36,99],[0,5,1,24],[3,2,1,39],'Subtract the middle column 4 times. The left column now says 36 × third grain = 99.',[0]]];let k=0;\\nconst s=svg(box,600,270),say=status(),c=row(),bk=button(c,'Back'),nx=button(c,'Next step',1),names=['first grain','second grain','third grain','total'];\\nfunction draw(){s.selectAll('*').remove();const S=K[k];S[4].forEach(j=>s.append('rect').attr('x',190+j*130).attr('y',8).attr('width',120).attr('height',254).attr('rx',6).attr('fill',teal).attr('fill-opacity',.14));\\n  names.forEach((n,i)=>{const Y=48+i*60;put(s,10,Y+6,n,soft,{size:18});[0,1,2].forEach(j=>{const v=S[j][i],z=v===0;put(s,250+j*130,Y+9,String(v),z?warm:ink,{a:'middle',size:27,w:i===3?700:500});});});\\n  s.append('line').attr('x1',10).attr('x2',580).attr('y1',197).attr('y2',197).attr('stroke',soft);bk.attr('disabled',k?null:true).style('opacity',k?1:.4);nx.text(k===K.length-1?'Start again':'Next step');\\n  say.text('Step '+k+' of '+(K.length-1)+'. '+S[3]+(k===K.length-1?' So the third grain is 2.75, and the other columns give 4.25 and 9.25.':''));}\\nbk.on('click',()=>{if(k)k--;draw();});nx.on('click',()=>{k=(k+1)%K.length;draw();});draw();\\n"
}
\`\`\`

We call this procedure **Gaussian elimination** today. The counting board predates Gauss by centuries. Keeping the numbers in a table made the same procedure work for different crops.

#### 1843: Hamilton and the Bridge

William Rowan Hamilton knew how to add and subtract triples of numbers, which describe points in space. He could not find a good way to multiply them.

Every morning his children would ask, "Well, Papa, can you multiply triplets?"

On 16 October 1843, walking along the Royal Canal in Dublin, he saw that he needed four numbers instead of three. He carved the rule into the stone of a bridge. His *quaternions* had a strange property: the order of multiplication mattered. The next year he introduced the word **vector** for the part with a direction, from the Latin for "to carry". [sidenote: Astronomers had used "vector" since at least 1704, for the line that seems to carry a planet around its center.]

### 1844: Linear Extension Theory

Hermann Grassmann, a German schoolteacher, published a general algebra of directed quantities in 1844.

It did not stop at three dimensions, and it already contained ideas such as independence and span that now fill linear algebra courses. The book was hard to read, and few mathematicians noticed it at first.

### 1850: The Word "Matrix"

#### 1850 to 1858: The Table Gets a Name and an Algebra

James Joseph Sylvester needed a word for a rectangular block of numbers from which smaller square blocks could be picked. He described it like this:

> "This will not in itself represent a determinant, but is, as it were, a Matrix out of which we may form various systems of determinants." (Sylvester, 1850)

*Matrix* was an old word for the place where something else begins. For Sylvester the table was only the mold. His friend Arthur Cayley saw that the table was worth studying for itself. He noticed that matrices

> "comport themselves as single quantities; they may be added, multiplied or compounded together." (Cayley, 1858)

That is why we can write a thousand equations as one short line. Cayley also warned his readers about a "peculiarity": matrices "are not in general convertible". In modern words, $AB$ and $BA$ are usually different.

You can see why in Mathematics.

### 1858: A Memoir on the Theory of Matrices

Cayley developed an algebra for matrices. The order of multiplication matters because each matrix can change what the next one receives.

### 1881: Vector Analysis

Hamilton's four-part numbers were powerful but awkward. Josiah Willard Gibbs printed a set of notes for his physics students that dropped them and kept the two parts people used most, vectors and their products.

The textbook built on his lectures appeared in 1901, and its notation is close to what we write now.

#### What Grew From It

| Question | What came next |
|---|---|
| What if the equations contradict each other? | Least squares, 1805 |
| Can a huge table be shrunk safely? | Low-rank approximation, 1936 |
| Can a model learn from distances alone? | Nearest neighbors and kernels |
| Which matrix makes good predictions? | Training, by gradient descent |

You can follow the first of these in [Linear Regression](/topic/linear-regression-article), where a line is fitted to points that no line passes through.

### 1936: Best Low-Rank Approximation

A low-rank approximation keeps the directions with the largest singular values. The discarded values tell us how much squared error we introduce.

### 1999: When Is "Nearest Neighbor" Meaningful?

In many dimensions the nearest and farthest points can have similar distances. Check that a distance still separates useful neighbors in your data.

## Intuition

### A Song Is a Point

Describe each song with two numbers from 0 to 10: how much energy it has, and how easy it is to dance to. The songs and scores here are made up. Now each song has an address on a map.

The teal dot is a song you just played. Drag it around and watch which songs are closest:

\`\`\`d3
{
  "width": 760,
  "height": 500,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst S=[['Solo piano',1,2],['Sad ballad',2,.8],['Soft jazz',3,5],['Folk walk',4.5,3],['Pop single',7,7.4],['Disco',7.5,9.3],['Techno',9,8],['Thrash metal',9.2,2.5]],p=[5,6];\\nconst s=svg(box,600,440),x=d3.scaleLinear([0,10.6],[45,585]),y=d3.scaleLinear([0,10.6],[395,15]);frame(s,x,y,'energy','danceability');const g=s.append('g'),say=status();\\nfunction draw(){g.selectAll('*').remove();const R=S.map(d=>({n:d[0],a:d[1],b:d[2],r:Math.hypot(d[1]-p[0],d[2]-p[1])})).sort((a,b)=>a.r-b.r);\\n  R.slice(0,3).forEach((d,i)=>g.append('line').attr('x1',x(p[0])).attr('y1',y(p[1])).attr('x2',x(d.a)).attr('y2',y(d.b)).attr('stroke',warm).attr('stroke-width',i?2:4).attr('opacity',i?.55:1));\\n  R.forEach((d,i)=>{g.append('circle').attr('cx',x(d.a)).attr('cy',y(d.b)).attr('r',7).attr('fill',i<3?warm:ink);const lf=d.a>2.4&&d.a<p[0]&&d.a<8;put(g,x(d.a)+(d.a>8?-2:lf?-12:12),y(d.b)+(d.a>8?-13:5),d.n,i<3?warm:soft,{a:d.a>8?'middle':lf?'end':'start',w:i<3?600:400,halo:1});});\\n  h.place();say.text('Your song is ('+p[0].toFixed(1)+', '+p[1].toFixed(1)+'). Closest: '+R.slice(0,3).map(d=>d.n+' at '+d.r.toFixed(2)).join(', ')+'.');}\\nconst h=handle(s,x,y,p,teal,'Your song',draw);draw();\\n"
}
\`\`\`

That is already a recommendation system, and a real method called *nearest neighbors*. It never hears the music. It only measures distances between points.

### Two Objects to Know

A **vector** is an ordered list of numbers. The song above is the vector

$$x = \\begin{bmatrix} 5 \\\\ 6 \\end{bmatrix}$$

Draw an arrow from the origin to the point. The coordinates tell you how far to move along each axis. The same calculation works for a vector with 500 coordinates.

A **matrix** is a table of numbers with rows and columns. It plays two roles in machine learning, and it helps to keep them apart:

| Role | What it holds | Example |
|---|---|---|
| A dataset | One example per row, one feature per column | 1,000 songs with 2 scores each |
| A move | Instructions that send every point to a new point | Rotate, stretch or flatten the map |

[sidenote: In these lessons the data matrix is $X$. It has $m$ rows, one for each example, and $d$ columns, one for each feature.]

### Why Models Are Made of This

A linear model scores an example by multiplying each feature by a weight and adding up. That is one small operation, the **dot product**. Scoring a whole dataset is a matrix times a vector. Each layer of a neural network is a matrix times a vector, followed by a simple bend. Learn the two operations in Mathematics and you can read most machine learning formulas.

## Mathematics

\`\`\`learninglab
{
  "kind": "distance"
}
\`\`\`

### Read the graph

Two songs differ by three points in energy and four in danceability. Draw a right triangle between them.

The two short sides have lengths 3 and 4. Pythagoras gives $3^2+4^2=25$. The distance is $\\sqrt{25}=5$. Each extra feature adds another squared difference.

### Length and Distance

The length of a vector comes from Pythagoras. With $d$ numbers instead of two, the pattern simply continues:

$$\\|x\\| = \\sqrt{x_1^2 + x_2^2 + \\dots + x_d^2}$$

The distance between two points is the length of their difference, $\\|x - z\\|$. For the song at $(5, 6)$ and the pop single at $(7, 7.4)$ the difference is $(2, 1.4)$, and its length is $\\sqrt{4 + 1.96} \\approx 2.44$.

### The Dot Product

Multiply two vectors entry by entry and add up the results:

$$a \\cdot b = a^Tb = a_1b_1 + a_2b_2 + \\dots + a_db_d$$

The answer is a single number. It has a second meaning that you can see. Drag the two arrows, and watch the orange shadow that $b$ casts on the line through $a$:

\`\`\`d3
{
  "width": 760,
  "height": 530,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst a=[3,1],b=[2,3];const s=svg(box,600,420),x=d3.scaleLinear([-5,5],[10,590]),y=d3.scaleLinear([-3.4,3.8],[418,0.4]);\\nfor(let i=-5;i<=5;i++)s.append('line').attr('x1',x(i)).attr('x2',x(i)).attr('y1',0).attr('y2',420).attr('stroke',rule);for(let i=-3;i<=3;i++)s.append('line').attr('x1',0).attr('x2',600).attr('y1',y(i)).attr('y2',y(i)).attr('stroke',rule);\\nconst g=s.append('g'),say=status(),c=row(),P=[['Same direction',[3,1.5],[2,1]],['Right angle',[3,1],[-1,3]],['Opposite',[3,1],[-3,-1]]].map(q=>button(c,q[0]).on('click',()=>{[0,1].forEach(i=>{a[i]=q[1][i];b[i]=q[2][i];});draw();}));\\nfunction draw(){g.selectAll('*').remove();const A=Math.hypot(...a),B=Math.hypot(...b),d=a[0]*b[0]+a[1]*b[1],o=[x(0),y(0)];\\n  if(A>.1){const t=d/A/A,q=[a[0]*t,a[1]*t],u=[a[0]/A*9,a[1]/A*9];g.append('line').attr('x1',x(-u[0])).attr('y1',y(-u[1])).attr('x2',x(u[0])).attr('y2',y(u[1])).attr('stroke',soft).attr('stroke-dasharray','5 5');\\n   g.append('line').attr('x1',x(b[0])).attr('y1',y(b[1])).attr('x2',x(q[0])).attr('y2',y(q[1])).attr('stroke',soft).attr('stroke-width',1.5).attr('stroke-dasharray','3 4');g.append('line').attr('x1',o[0]).attr('y1',o[1]).attr('x2',x(q[0])).attr('y2',y(q[1])).attr('stroke',warm).attr('stroke-width',10).attr('stroke-opacity',.55);}\\n  arrow(g,...o,x(a[0]),y(a[1]),teal);arrow(g,...o,x(b[0]),y(b[1]),ink);\\n  const lab=(p,t,col)=>{const L=Math.hypot(...p)||1;put(g,x(p[0]+p[0]/L*.45),y(p[1]+p[1]/L*.45)+6,t,col,{w:700,size:20,a:'middle',halo:1});};lab(a,'a',teal);lab(b,'b',ink);ha.place();hb.place();\\n  const f=v=>num(v,v%1?2:0),co=A*B>0.01?d/A/B:0,n=v=>v<0?'('+f(v)+')':f(v);\\n  say.html('');say.append('div').text('a · b = '+n(a[0])+' × '+n(b[0])+' + '+n(a[1])+' × '+n(b[1])+' = '+num(d));say.append('div').text('Cosine '+num(co)+'. '+(Math.abs(d)<.005?'The shadow has no length: the arrows are at right angles.':d>0?'The shadow of b falls along a, so the product is positive.':'The shadow of b falls behind a, so the product is negative.'));}\\nconst ha=handle(s,x,y,a,teal,'Arrow a',draw),hb=handle(s,x,y,b,ink,'Arrow b',draw);draw();\\n"
}
\`\`\`

The dot product is the length of $a$ times the signed length of that shadow. If $\\theta$ is the angle between the arrows, then

$$\\boxed{\\,a \\cdot b = \\|a\\|\\,\\|b\\|\\cos\\theta\\,}$$

**Why both formulas agree.** Work out the squared distance between the tips of the arrows. By algebra,

$$\\|a - b\\|^2 = (a-b)\\cdot(a-b) = \\|a\\|^2 + \\|b\\|^2 - 2\\,a\\cdot b$$

The law of cosines from school geometry gives the same length another way:

$$\\|a - b\\|^2 = \\|a\\|^2 + \\|b\\|^2 - 2\\,\\|a\\|\\,\\|b\\|\\cos\\theta$$

Compare the two lines and the dot product must equal $\\|a\\|\\|b\\|\\cos\\theta$. This gives three uses at once:

- **Similarity.** Divide by both lengths and you get the cosine, from $-1$ (opposite) to $1$ (same direction). It ignores size, so a long document and a short one on the same subject can still match.
- **Right angles.** Two vectors are perpendicular exactly when their dot product is 0.
- **A weighted score.** If $a$ holds weights and $b$ holds features, the dot product is the output of a linear model.

### Projection: The Closest Point on a Line

The shadow itself is a point on the line through $a$. Call it $ta$. The gap $b - ta$ must be perpendicular to $a$, so $a \\cdot (b - ta) = 0$. Solve for $t$:

$$t = \\frac{a \\cdot b}{a \\cdot a}, \\qquad \\text{shadow} = \\frac{a \\cdot b}{a \\cdot a}\\;a$$

No other point on the line is closer to $b$. Moving along the line away from the shadow adds a second side to a right triangle, which only makes the distance longer.

This is the idea behind least squares, with a line replaced by a larger flat surface.

### A Matrix Is a Move

Take a matrix with two rows and two columns. It turns each point $(x_1, x_2)$ into a new point:

$$\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}\\begin{bmatrix} x_1 \\\\ x_2 \\end{bmatrix} = x_1\\begin{bmatrix} a \\\\ c \\end{bmatrix} + x_2\\begin{bmatrix} b \\\\ d \\end{bmatrix}$$

Read the right side slowly. It says: take $x_1$ steps along the first column, then $x_2$ steps along the second. The first column is where the point $(1, 0)$ lands, and the second is where $(0, 1)$ lands.

Those two facts fix everything else.

Drag the tips of the two arrows to design your own move:

\`\`\`d3
{
  "width": 760,
  "height": 585,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst i1=[1,0],j1=[0,1];const s=svg(box,600,430),x=d3.scaleLinear([-4.2,4.2],[6,594]),y=d3.scaleLinear([-3.07,3.07],[430,0]);\\nconst g0=s.append('g');d3.range(-4,5).forEach(k=>{g0.append('line').attr('x1',x(k)).attr('x2',x(k)).attr('y1',0).attr('y2',430).attr('stroke',rule);g0.append('line').attr('x1',0).attr('x2',600).attr('y1',y(k)).attr('y2',y(k)).attr('stroke',rule);});\\nconst g=s.append('g'),say=status(),c=row(),F=[[0,0],[0,1.5],[1,1.5],[1,1.2],[.3,1.2],[.3,.9],[.8,.9],[.8,.6],[.3,.6],[.3,0]];\\n[['Do nothing',[1,0],[0,1]],['Rotate',[0,1],[-1,0]],['Stretch',[2,0],[0,1]],['Shear',[1,0],[1,1]],['Flip',[-1,0],[0,1]],['Flatten',[1,.5],[2,1]],['Symmetric',[1.5,.5],[.5,1.5]]].forEach(q=>button(c,q[0]).on('click',()=>{[0,1].forEach(k=>{i1[k]=q[1][k];j1[k]=q[2][k];});draw();}));\\nconst l=row().append('label').style('display','flex').style('gap','8px').style('align-items','center'),ck=l.append('input').attr('type','checkbox').style('accent-color',teal).on('change',()=>draw());l.append('span').text('Show the directions that only stretch');\\nfunction draw(){g.selectAll('*').remove();const M=(u,v)=>[x(u*i1[0]+v*j1[0]),y(u*i1[1]+v*j1[1])];\\n  d3.range(-12,13).forEach(k=>[[[k,-12],[k,12]],[[-12,k],[12,k]]].forEach(([p,q])=>g.append('path').attr('d',d3.line()([M(...p),M(...q)])).attr('stroke',teal).attr('stroke-opacity',k?.28:.6).attr('fill','none')));\\n  g.append('path').attr('d',d3.line()(F.map(q=>M(...q)))+'Z').attr('fill',ink).attr('fill-opacity',.3).attr('stroke',ink);\\n  const [a,cc]=i1,[b,d]=j1,det=a*d-b*cc,tr=a+d,disc=tr*tr/4-det;let e='';\\n  if(ck.property('checked')){if(disc<-1e-9)e=' Every direction turns, so none of them only stretches.';else if(Math.abs(b)<1e-9&&Math.abs(cc)<1e-9&&Math.abs(a-d)<1e-9)e=' Every direction is only stretched, by '+num(a)+'.';else{const L=[tr/2+Math.sqrt(Math.max(0,disc)),tr/2-Math.sqrt(Math.max(0,disc))],U=disc<1e-9?[L[0]]:L;U.forEach(v=>{let w=Math.abs(b)>1e-9?[b,v-a]:Math.abs(cc)>1e-9?[v-d,cc]:(Math.abs(v-a)<1e-9?[1,0]:[0,1]);const n=Math.hypot(...w);w=[w[0]/n*9,w[1]/n*9];g.append('line').attr('x1',x(-w[0])).attr('y1',y(-w[1])).attr('x2',x(w[0])).attr('y2',y(w[1])).attr('stroke',warm).attr('stroke-width',3).attr('stroke-dasharray','9 6');});e=' Along the orange '+(U.length>1?'lines, points are only stretched, by '+num(U[0])+' and '+num(U[1]):'line, points are only stretched, by '+num(U[0]))+'.';}}\\n  arrow(g,x(0),y(0),x(a),y(cc),teal,5);arrow(g,x(0),y(0),x(b),y(d),warm,5);h1.place();h2.place();\\n  say.html('');const r=say.append('div').style('display','flex').style('gap','14px').style('align-items','center'),m=r.append('div').style('display','grid').style('grid-template-columns','auto auto').style('gap','0 12px').style('font-weight','700').style('padding','2px 8px').style('border','2px solid '+soft).style('border-top','0').style('border-bottom','0').style('text-align','right');[[a,teal],[b,warm],[cc,teal],[d,warm]].forEach(q=>m.append('span').style('color',q[1]).text(num(q[0])));\\n  r.append('div').text('Areas are multiplied by '+num(Math.abs(det))+(Math.abs(det)<.005?': the plane is flattened and cannot be restored.':det<0?', and the picture is mirrored.':'.')+e);}\\nconst h1=handle(s,x,y,i1,teal,'Where (1, 0) lands',draw),h2=handle(s,x,y,j1,warm,'Where (0, 1) lands',draw);draw();\\n"
}
\`\`\`

The grid lines stay straight, parallel and evenly spaced, and the origin never moves. That is the picture of the word *linear*.

### A Whole Dataset at Once

The same product can be read along the rows. Entry $i$ of $Xw$ is the dot product of row $i$ with $w$. If the rows are examples and $w$ holds the weights, then

$$\\hat{y} = Xw + b$$

scores all $m$ examples in one go. The shapes must fit: an $m \\times d$ matrix times a vector with $d$ entries gives a vector with $m$ entries. [sidenote: Here $b$ is a single number added to every score. Written this way the score is no longer strictly linear, so many texts add a column of ones to $X$ and treat $b$ as one more weight.]

### Multiplying Matrices: One Move After Another

What happens if you apply $A$ and then $B$? The first basis vector goes to the first column of $A$, and $B$ then moves that column. The same is true of every column, so the combined move has columns

$$BA = \\begin{bmatrix} B a_1 & B a_2 & \\cdots \\end{bmatrix}$$

where $a_1, a_2, \\dots$ are the columns of $A$. That is the definition of matrix multiplication. Entry by entry, it is row $i$ of $B$ dotted with column $j$ of $A$. The move on the right happens first.

Now Cayley's peculiarity is easy to see. Pick two moves and compare the orders:

\`\`\`d3
{
  "width": 760,
  "height": 410,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst T={Rotate:[0,-1,1,0],Stretch:[2,0,0,1],Shear:[1,1,0,1]},N=Object.keys(T),mul=(A,B)=>[A[0]*B[0]+A[1]*B[2],A[0]*B[1]+A[1]*B[3],A[2]*B[0]+A[3]*B[2],A[2]*B[1]+A[3]*B[3]];let f='Rotate',t='Stretch';\\nconst choose=(label,get,set)=>{const c=row();c.append('span').style('min-width','3.6em').text(label);return N.map(n=>({n,b:button(c,n).on('click',()=>{set(n);draw();}),get}));};\\nconst B1=choose('Move 1',()=>f,n=>f=n),B2=choose('Move 2',()=>t,n=>t=n);\\nconst two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','14px'),panel=()=>{const d=two.append('div').style('flex','1 1 260px'),h=d.append('div').style('font-weight','600');return {h,s:svg(d,300,250)};},L=panel(),R=panel(),say=status(),x=d3.scaleLinear([-3,3],[0,300]),y=d3.scaleLinear([-2.5,2.5],[250,0]),F=[[0,0],[0,1.5],[1,1.5],[1,1.2],[.3,1.2],[.3,.9],[.8,.9],[.8,.6],[.3,.6],[.3,0]];\\nconst one=(P,M,ttl)=>{P.h.text(ttl);P.s.selectAll('*').remove();d3.range(-3,4).forEach(k=>{P.s.append('line').attr('x1',x(k)).attr('x2',x(k)).attr('y1',0).attr('y2',250).attr('stroke',k?rule:soft);P.s.append('line').attr('x1',0).attr('x2',300).attr('y1',y(k)).attr('y2',y(k)).attr('stroke',k?rule:soft);});const d=m=>d3.line()(F.map(q=>[x(m[0]*q[0]+m[1]*q[1]),y(m[2]*q[0]+m[3]*q[1])]))+'Z';P.s.append('path').attr('d',d([1,0,0,1])).attr('fill','none').attr('stroke',soft).attr('stroke-dasharray','4 4');P.s.append('path').attr('d',d(M)).attr('fill',teal).attr('fill-opacity',.45).attr('stroke',teal).attr('stroke-width',2);};\\nconst show=M=>'['+M.slice(0,2).map(v=>num(v,0)).join(', ')+'; '+M.slice(2).map(v=>num(v,0)).join(', ')+']';\\nfunction draw(){[...B1,...B2].forEach(q=>pick(q.b,q.get()===q.n));const A=mul(T[t],T[f]),B=mul(T[f],T[t]);one(L,A,'1, then 2: '+f+', then '+t.toLowerCase());one(R,B,'2, then 1: '+t+', then '+f.toLowerCase());say.text('Matrices, row by row: '+show(A)+' on the left and '+show(B)+' on the right. '+(show(A)===show(B)?'This pair gives the same result either way.':'Same two moves, different order, different result.'));}\\ndraw();\\n"
}
\`\`\`

Rotating and then stretching sideways widens the rotated letter. Stretching first and then rotating makes it tall. So in general $AB \\neq BA$.

Grouping does not matter, though: $(AB)C = A(BC)$, because both mean "do $C$, then $B$, then $A$".

### Undoing a Move

The **inverse** $A^{-1}$ is the move that takes every point back where it came from: $A^{-1}A = I$, where $I$ is the matrix that does nothing. If it exists, the equation $Ax = b$, which asks "which point lands on $b$?", has exactly one answer:

$$x = A^{-1}b$$

Some moves cannot be undone. Press **Flatten** in the widget above. The second column is twice the first, so the whole plane is squashed onto one line. Many points land on the same place, and nothing can tell them apart again. Two numbers detect this:

- The **determinant**, $ad - bc$ for a $2 \\times 2$ matrix, says how much areas are multiplied. For a flattening move it is 0.
- The **rank** is the number of independent directions that survive. Here it is 1 instead of 2.

In a dataset, low rank means that some features can be built from others, such as a height in centimeters and the same height in inches. Then many different weights give the same predictions, and $X^TX$ has no inverse.

### The Directions That Only Stretch

Most arrows turn when a matrix moves them. A few special ones may keep their direction and only change length. They are the **eigenvectors**, and the stretch is the **eigenvalue** $\\lambda$:

$$Av = \\lambda v$$

In the widget, press **Symmetric** and tick the box. You will see two orange lines at right angles. One is stretched by 2, and the other is left alone. A symmetric matrix always has a full set of perpendicular directions like these, and that is the hidden structure behind bowl-shaped losses.

Not every matrix has such directions. A rotation turns everything. But *every* matrix, of any shape, can be split into three simple moves:

$$A = U\\,\\Sigma\\,V^T$$

First turn (and perhaps flip), then stretch along the axes, then turn again. This is the **singular value decomposition**, or SVD. The stretches in $\\Sigma$ are sorted from largest to smallest. Keep the $k$ largest and drop the rest, and you get the closest possible matrix of rank $k$, a result published by Eckart and Young in 1936. [sidenote: "Closest" here means the smallest total squared difference between the entries.]

### Work it out by hand

We will solve the grain puzzle from the timeline with modern notation, then check it in two ways.

**Step 1: write it as one equation.** The unknowns are the measures in one bundle of each grain.

$$\\underbrace{\\begin{bmatrix} 3 & 2 & 1 \\\\ 2 & 3 & 1 \\\\ 1 & 2 & 3 \\end{bmatrix}}_{A}\\begin{bmatrix} x_1 \\\\ x_2 \\\\ x_3 \\end{bmatrix} = \\begin{bmatrix} 39 \\\\ 34 \\\\ 26 \\end{bmatrix}$$

**Step 2: clear the first column.** Replace row 2 by 3 × row 2 − 2 × row 1, and row 3 by 3 × row 3 − row 1:

$$\\left[\\begin{array}{ccc|c} 3 & 2 & 1 & 39 \\\\ 0 & 5 & 1 & 24 \\\\ 0 & 4 & 8 & 39 \\end{array}\\right]$$

**Step 3: clear the second column.** Replace row 3 by 5 × row 3 − 4 × row 2:

$$\\left[\\begin{array}{ccc|c} 3 & 2 & 1 & 39 \\\\ 0 & 5 & 1 & 24 \\\\ 0 & 0 & 36 & 99 \\end{array}\\right]$$

**Step 4: read the answer from the bottom up.**

$$x_3 = \\frac{99}{36} = 2.75$$

$$x_2 = \\frac{24 - 2.75}{5} = 4.25$$

$$x_1 = \\frac{39 - 2(4.25) - 2.75}{3} = 9.25$$

**Step 5: check with dot products.** Each row dotted with the answer must give its total:

| Row | Calculation | Total |
|---|---|---|
| 3, 2, 1 | 27.75 + 8.50 + 2.75 | 39 |
| 2, 3, 1 | 18.50 + 12.75 + 2.75 | 34 |
| 1, 2, 3 | 9.25 + 8.50 + 8.25 | 26 |

**Step 6: the same answer with the inverse.** The determinant of $A$ is 12. It is not 0, so $A$ can be undone:

$$A^{-1} = \\frac{1}{12}\\begin{bmatrix} 7 & -4 & -1 \\\\ -5 & 8 & -1 \\\\ 1 & -4 & 5 \\end{bmatrix}$$

$$A^{-1}\\begin{bmatrix} 39 \\\\ 34 \\\\ 26 \\end{bmatrix} = \\frac{1}{12}\\begin{bmatrix} 111 \\\\ 51 \\\\ 33 \\end{bmatrix} = \\begin{bmatrix} 9.25 \\\\ 4.25 \\\\ 2.75 \\end{bmatrix}$$

There is a second way to see what we found. The answer tells you how to build the vector of totals from the columns of $A$: 9.25 of the first, 4.25 of the second and 2.75 of the third.

### Which side should the weights go on?

Two shops report visits and orders. Write their rows as (10,2) and (20,3). Suppose a visit contributes one point and an order contributes five. The weight vector contains (1,5).

Take a dot product per row. The first score is 10 + 10 = 20. The second is 20 + 15 = 35. A matrix with n rows and d columns times a length-d vector always yields n scores.

The reverse direction uses the transpose. If the two rows have errors of 2 and −1, multiplying the transpose by those errors yields (0,1). This gathers evidence about each feature across the rows.

## In Practice

### Units Change Who Your Neighbors Are

Compare three people by height in meters and income in dollars:

| Person | Height (m) | Income (dollars) |
|---|---|---|
| A | 1.70 | 30,000 |
| B | 1.95 | 30,100 |
| C | 1.70 | 31,000 |

The distance from A to B is about 100, and from A to C it is 1,000. The 25 centimeters between A and B add almost nothing. Income decides everything, only because its numbers are bigger.

Before using distances, put features on a similar scale, for example by subtracting the average of each column and dividing by its [standard deviation](/topic/mean-variance-article).

### High-Dimensional Space Is Strange

Our sense of near and far comes from three dimensions. Here are 400 pairs of random points. Each feature is a random number between 0 and 1. Move the slider to give the points more features:

\`\`\`d3
{
  "width": 760,
  "height": 420,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst D=[1,2,3,5,10,20,50,100,200,500,1000],rnd=d3.randomLcg(.42);const n=400,all=D.map(d=>{const u=d3.range(n).map(()=>{let q=0;for(let i=0;i<d;i++){const a=rnd()-rnd();q+=a*a;}return Math.sqrt(q/d);});return u;});\\nconst s=svg(box,600,330),x=d3.scaleLinear([0,1],[45,585]),say=status(),c=row(),w=slider(c,'Features',0,D.length-1,1,1);\\nfunction draw(){const d=D[w.v],U=all[w.v],H=d3.bin().domain([0,1]).thresholds(40)(U),y=d3.scaleLinear([0,d3.max(H,h=>h.length)*1.12],[285,20]);s.selectAll('*').remove();\\n  s.append('g').attr('transform','translate(0,285)').call(d3.axisBottom(x).ticks(5)).style('color',soft).style('font-size','14px');put(s,585,321,'distance between two points, as a share of the largest possible',soft,{a:'end',size:15});\\n  H.forEach(h=>s.append('rect').attr('x',x(h.x0)+1).attr('width',x(h.x1)-x(h.x0)-2).attr('y',y(h.length)).attr('height',285-y(h.length)).attr('fill',teal).attr('fill-opacity',.75));\\n  const S=U.slice().sort(d3.ascending),lo=d3.quantileSorted(S,.05),hi=d3.quantileSorted(S,.95);w.o.text(d);[lo,hi].forEach(v=>s.append('line').attr('x1',x(v)).attr('x2',x(v)).attr('y1',20).attr('y2',285).attr('stroke',warm).attr('stroke-width',2).attr('stroke-dasharray','5 4'));\\n  say.text(d+(d===1?' feature':' features')+': nine pairs in ten are between '+lo.toFixed(2)+' and '+hi.toFixed(2)+' apart. '+(hi/lo>4?'Near and far are very different.':hi/lo>1.5?'The gap between near and far is closing.':'Almost every pair is about equally far apart.'));}\\nw.i.on('input',draw);draw();\\n"
}
\`\`\`

With many unrelated features, all points are nearly the same distance apart. Beyer and his colleagues studied this in 1999 and asked whether "nearest" still means anything. [sidenote: Real data is often kinder than random data. Its features are related, so the points stay close to a surface with far fewer dimensions.]

This is one reason why adding features is not free. Methods that rely on distance, such as nearest neighbors, suffer most.

### What Can Go Wrong

| Symptom | Likely cause | What to try |
|---|---|---|
| A shape error when multiplying | Columns of the first do not match rows of the second | Print both shapes, then transpose if needed |
| A warning about a singular matrix | A feature is a copy or mix of others | Drop it, or use regularization |
| A result has an unexpected shape but no error | NumPy stretched a smaller array to fit | Check shapes before and after the line |
| One feature controls every distance | Features have different units | Scale the columns |
| Huge, unstable solutions | The matrix is close to flattening | Use a least squares solver |

### Solve, Don't Invert

On paper we write $x = A^{-1}b$. In code, call a solver such as \`np.linalg.solve\` instead. It uses elimination, like the counting board, does less work than computing the whole inverse, and usually loses less accuracy.

### Catch a transpose error

Use a tiny nonsquare test matrix and check one prediction by hand. A square matrix can let a mistaken transpose pass a shape check while giving a completely different answer.

For a different use of the same two-dimensional picture, see how [digital modulation](/topic/modulation-techniques) places symbols on a plane. Noise can move a received point closer to a different symbol.

## Implementation

### The Main Operations

This repeats the worked example and the pictures from Mathematics:

\`\`\`python
import numpy as np

# Three grains from the Nine Chapters: bundles per equation, and the totals
A = np.array([[3, 2, 1],
              [2, 3, 1],
              [1, 2, 3]])
b = np.array([39, 34, 26])

x = np.linalg.solve(A, b)
print("solution:      ", x)
print("check A x:     ", A @ x)
print("rank, det:     ", np.linalg.matrix_rank(A), round(np.linalg.det(A), 6))

# Length, distance and similarity
p, q = np.array([3.0, 1.0]), np.array([2.0, 3.0])
print("dot product:   ", p @ q)
print("cosine:        ", round(p @ q / (np.linalg.norm(p) * np.linalg.norm(q)), 4))
print("distance:      ", round(np.linalg.norm(p - q), 4))
print("projection:    ", (p @ q) / (p @ p) * p)

# Order matters: rotate by 90 degrees, stretch sideways
R = np.array([[0, -1], [1, 0]])
S = np.array([[2, 0], [0, 1]])
print("rotate, then stretch:\\n", S @ R)
print("stretch, then rotate:\\n", R @ S)
\`\`\`

### Shrinking a Table Without Losing Much

Three hidden signals and some noise produced these 50 features. How many large singular values do you expect?

\`\`\`python
import numpy as np

rng = np.random.default_rng(0)

# 300 examples with 50 features, secretly driven by only 3 hidden factors
hidden = rng.normal(size=(300, 3))
mixing = rng.normal(size=(3, 50))
X = hidden @ mixing + 0.3 * rng.normal(size=(300, 50))

U, s, Vt = np.linalg.svd(X, full_matrices=False)
print("largest singular values:", s[:6].round(1))

for k in [1, 2, 3, 10]:
    X_k = (U[:, :k] * s[:k]) @ Vt[:k]
    error = np.linalg.norm(X - X_k) / np.linalg.norm(X)
    numbers = k * (300 + 50 + 1)
    print(f"rank {k:>2}: {numbers:>5} numbers instead of {X.size}, relative error {error:.3f}")
\`\`\`

The first three singular values are far larger than the rest, so rank 3 keeps the pattern while storing 1,053 numbers instead of 15,000. Going on to rank 10 costs more than three times as much and mostly stores noise.

## Test Yourself

\`\`\`quiz
{
  "id": "vectors-matrices-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "The dot product of two nonzero vectors is 0. What does that tell you?",
      "options": [
        "They point the same way",
        "They are at right angles",
        "One is a multiple of the other",
        "They have the same length"
      ],
      "correctAnswer": 1,
      "explanation": "The dot product is the two lengths times the cosine of the angle. If neither length is 0, the cosine must be 0, which happens at 90 degrees."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "What does the first column of a 2 by 2 matrix tell you?",
      "options": [
        "Where the point (1, 0) lands",
        "How much areas grow",
        "The first example in the data",
        "Whether the matrix has an inverse"
      ],
      "correctAnswer": 0,
      "explanation": "Multiplying the matrix by (1, 0) takes one step along the first column and none along the second, so the result is the first column."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "In the product BA applied to a point, which move happens first?",
      "options": [
        "B, because it is written first",
        "A, because it is next to the point",
        "Both at the same time",
        "The order never matters"
      ],
      "correctAnswer": 1,
      "explanation": "BAx means B(Ax). A acts on the point first, and B moves the result. Swapping them usually gives a different answer."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "Your dataset has one column in kilograms and another with the same weights in pounds. What happens to the matrix of data?",
      "options": [
        "Its rank goes up by two",
        "Nothing changes, because the units differ",
        "The second column adds no new direction, so the rank is lower than the number of columns",
        "It can no longer be multiplied by a vector"
      ],
      "correctAnswer": 2,
      "explanation": "Pounds are a fixed multiple of kilograms, so the second column lies along the first. Many different weights then give the same predictions, and the normal equations have no unique solution."
    },
    {
      "id": "distance-calculation",
      "type": "multiple-choice",
      "question": "If the songs have the same energy, how far apart are they?",
      "options": [
        "4",
        "0",
        "16"
      ],
      "correctAnswer": 0,
      "explanation": "The energy gap is zero. The dance scores still differ by four."
    }
  ]
}
\`\`\`

## Summary

**Core ideas:**

- A row of data is a vector, and a vector is a point in space
- The dot product is a weighted sum, and also a measure of how well two directions agree
- The columns of a matrix show where the basis vectors land
- Multiplying matrices means one move after another, so the order matters
- A move that flattens space has determinant 0 and cannot be undone
- The SVD splits any matrix into a turn, a stretch and a turn

**In practice:**

- Scale features before you compare distances
- Check shapes first when something breaks
- Use a solver, not the inverse
- Do not trust distances blindly when there are hundreds of features

**Where to go next:**

- [Derivatives](/topic/derivatives-article), the other half of the math behind training
- [Linear Regression](/topic/linear-regression-article), where projection gives the best line
- [Support Vector Machines](/topic/svm-article), where dot products do all the work

## Glossary

- **Vector**. An ordered list of coordinates.
- **Matrix**. A rectangular array of numbers. Each row can describe one example.

## References

### The Originals

- Cayley, A. (1858). [A Memoir on the Theory of Matrices](https://doi.org/10.1098/rstl.1858.0002). *Philosophical Transactions of the Royal Society*, 148, 17-37. [Free scan](https://archive.org/details/jstor-108649). **Start here:** the first two pages explain the whole idea in plain language.

- Sylvester, J. J. (1850). [Additions to the articles "On a new class of theorems"](https://doi.org/10.1080/14786445008646629). *Philosophical Magazine*, 37(251), 363-370. The first use of the word *matrix*.

- Eckart, C., & Young, G. (1936). [The Approximation of One Matrix by Another of Lower Rank](https://doi.org/10.1007/BF02288367). *Psychometrika*, 1(3), 211-218.

- Beyer, K., Goldstein, J., Ramakrishnan, R., & Shaft, U. (1999). [When Is "Nearest Neighbor" Meaningful?](https://doi.org/10.1007/3-540-49257-7_15) *Database Theory, ICDT'99*, 217-235.

### The History

- [The Nine Chapters on the Mathematical Art](https://mathshistory.st-andrews.ac.uk/HistTopics/Nine_chapters/) and [Matrices and determinants](https://mathshistory.st-andrews.ac.uk/HistTopics/Matrices_and_determinants/), MacTutor History of Mathematics. The grain puzzle above comes from the second page.

- [Earliest Known Uses of Some of the Words of Mathematics](https://mathshistory.st-andrews.ac.uk/Miller/mathword/v/), edited by Jeff Miller. The sources for "vector" and "matrix".

- Grcar, J. F. (2011). [How Ordinary Elimination Became Gaussian Elimination](https://doi.org/10.1016/j.hm.2010.06.003). *Historia Mathematica*, 38(2), 163-218.

- Stewart, G. W. (1993). [On the Early History of the Singular Value Decomposition](https://doi.org/10.1137/1035134). *SIAM Review*, 35(4), 551-566.

## Related Concepts

Change the [distance measure](/topic/distance-measures-article) to see which song counts as nearest. The same vector comparisons help a Transformer compute [attention scores](/article/attention-is-all-you-need).
`;export{t as default};
