const t=`---
id: derivatives-article
title: "Derivatives: What Happens If I Nudge It?"
heroImage: /images/lessons/slope.svg
description: If you change a weight a little, will the loss rise or fall? Read the slope before you move.
searchDescription: "Change a model weight and read the slope of the loss curve. Connect a small change in the input to the derivative and the next training step."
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
  - calculus
  - backpropagation
timeline:
  - year: 1666
    title: Fluxions
    description: Newton's private tract on rates of change
    authors:
      - Isaac Newton
  - year: 1675
    title: The Product Rule Puzzle
    description: Gets it wrong, then corrects himself in the same notes
    authors:
      - Gottfried Wilhelm Leibniz
  - year: 1684
    title: Calculus in Print
    description: Publishes the rules and the dx notation
    authors:
      - Gottfried Wilhelm Leibniz
    highlight: true
  - year: 1823
    title: A Solid Definition
    description: Defines the derivative as a limit
    authors:
      - Augustin-Louis Cauchy
  - year: 1847
    title: Gradient Descent
    description: Uses the slopes to walk downhill
    authors:
      - Augustin-Louis Cauchy
    link: /topic/gradient-descent-article
  - year: 1970
    title: Reverse Mode
    description: All the slopes of a program in one backward pass
    authors:
      - Seppo Linnainmaa
  - year: 1986
    title: Backpropagation
    description: The backward pass trains networks with hidden layers
    authors:
      - David Rumelhart
      - Geoffrey Hinton
      - Ronald Williams
    highlight: true
---

# Derivatives: What Happens If I Nudge It?

## Prerequisites

[Vectors and Matrices](/topic/vectors-matrices-article)

## Evolution

### 1666: Fluxions

#### 1630s: Fermat Looks for Flat Places

Pierre de Fermat wanted to find where a quantity is as large or as small as possible.

He noticed that at the top or bottom of a curve the tangent is level, and he found such points with what is in effect our method today: look for where the slope is zero.

He sent his method to mathematicians in Paris. It stayed out of print during his lifetime.

#### 1666 to 1684: One Idea, Two Inventors

Isaac Newton thought about motion. He imagined points moving along curves and called their rates of change *fluxions*. He wrote a tract on them in October 1666, showed it to others, and did not publish it.

Gottfried Wilhelm Leibniz came to the subject later, from sums and differences, and invented the notation $dx$ that we still use. He was first to print, in 1684.

His private notes show how hard it was. On 11 November 1675 he asked whether the difference of a product is just the product of the differences, $d(xy) = dx\\,dy$.

He tried an example, misjudged it, and concluded that it was. A few lines later he ran into nonsense and wrote:

> "This is a difficult point." (Leibniz, 1675, translated by Child)

Then he tested $x$ times $x$ and saw that the two sides were "quite a different thing". The correct rule appears in his later papers with a short proof, which we use in Mathematics.

If the product rule ever confused you, you are in good company.

### 1675: The Product Rule Puzzle

Try differentiating a product like $x\\times x$. Each copy changes as you move x. The product rule accounts for both changes.

### 1684: Calculus in Print

Leibniz published his method of differentials. The notation $dy/dx$ still tells us which variable we are changing.

### 1823: A Solid Definition

#### 1734 to 1823: What Is "Infinitely Small"?

What exactly was $dx$? Mathematicians divided by it in one step and discarded it in the next. George Berkeley questioned this reasoning in *The Analyst* in 1734.

A good answer took almost a century. In 1823 Augustin-Louis Cauchy defined the derivative as the limit of the ratio

$$\\frac{f(x+i) - f(x)}{i}$$

as $i$ goes to zero, and then proved theorems from that definition. Nothing is ever infinitely small. We only ask which number the ratio approaches.

The historian Judith Grabiner summed up this long story neatly: the derivative was first used, then discovered, then explored and developed, and only then defined.

### 1847: Gradient Descent

Cauchy used the direction of steepest decrease to search for a minimum. You can try his idea in [Gradient Descent](/topic/gradient-descent-article).

### 1970: Reverse Mode

#### 1970 to 1986: The Backward Pass

Computers brought a new problem. A model may have millions of weights, and nudging each one separately means running the model millions of times.

Seppo Linnainmaa's 1970 master's thesis in Helsinki is often cited as the first published description of a much better way: run the calculation once forwards, then once *backwards*, and collect every slope on the way.

In 1986 David Rumelhart, Geoffrey Hinton and Ronald Williams used this idea to train networks with hidden layers. They called it **back-propagation**, and wrote that the method

> "repeatedly adjusts the weights of the connections in the network so as to minimize a measure of the difference between the actual output vector of the net and the desired output vector." (Rumelhart, Hinton & Williams, 1986)

The calculus it relies on was three centuries old.

#### What Grew From It

| Question | What came next |
|---|---|
| Which way should all the weights move? | Gradient descent, 1847 |
| When can we jump straight to the bottom? | Least squares and other solvable losses |
| Can a program find its own derivatives? | Automatic differentiation |
| What if the function has corners? | Subgradients, used for ReLU and SVMs |

### 1986: Backpropagation

Backpropagation made it practical to calculate how each weight in a neural network contributed to the output error.

## Intuition

### Nudge a Weight

This curve is a real loss. It comes from the five points in the [Linear Regression](/topic/linear-regression-article) lesson, with the intercept fixed at 2.2. Every weight $w$ gives a different line, and the height is that line's average squared miss.

Pick a weight, then nudge it by $h$. The orange line joins the two points. Now shrink the nudge:

\`\`\`d3
{
  "width": 760,
  "height": 500,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst L=w=>.48+11*(w-.6)**2,dL=w=>22*(w-.6);const s=svg(box,600,390),x=d3.scaleLinear([-.1,1.5],[45,585]),y=d3.scaleLinear([0,8],[345,15]);const st=s.append('g'),g=s.append('g'),cl=clipTo(s,x,y);frame(st,x,y,'weight w','loss',6,5);\\nconst say=status(),c=row(),w=slider(c,'Weight w',0,1.1,.01,.25),h=slider(c,'Nudge h',0,100,1,0);\\nfunction draw(){const a=w.v,e=.4*Math.pow(.0025,h.v/100),sl=(L(a+e)-L(a))/e,t=dL(a);cl.selectAll('*').remove();\\n  cl.append('path').attr('d',d3.line().x(d=>x(d)).y(d=>y(L(d)))(d3.range(-.1,1.501,.02))).attr('fill','none').attr('stroke',ink).attr('stroke-width',2.5);\\n  line(cl,x,y,L(a)-t*a,t,teal,3,'8 6');line(cl,x,y,L(a)-sl*a,sl,warm,3);\\n  if(e>.03){cl.append('path').attr('d','M'+x(a)+' '+y(L(a))+'H'+x(a+e)+'V'+y(L(a+e))).attr('fill','none').attr('stroke',soft).attr('stroke-width',2);}\\n  [[a,ink],[a+e,warm]].forEach(q=>cl.append('circle').attr('cx',x(q[0])).attr('cy',y(L(q[0]))).attr('r',8).attr('fill',q[1]).attr('stroke','var(--background)').attr('stroke-width',2));\\n  w.o.text(num(a));h.o.text(e<.01?e.toFixed(4):e.toFixed(2));const r=Math.abs(sl-t);\\n  say.text('Rise over run from w to w + h: '+num(sl,3)+' (orange). True slope at w: '+num(t,3)+' (dashed). They differ by '+r.toFixed(3)+'. '+(Math.abs(t)<.3?'The curve is flat here: this is the best weight.':t<0?'Negative, so a larger w lowers the loss.':'Positive, so a larger w raises the loss.'));}\\nw.i.on('input',draw);h.i.on('input',draw);draw();\\n"
}
\`\`\`

As $h$ gets smaller, the orange line settles onto the dashed one, which just touches the curve. Its slope is the derivative at $w$. The sign tells you which way to move, and the size tells you how much the loss cares.

### The Definition

$$f'(x) = \\lim_{h \\to 0}\\frac{f(x+h) - f(x)}{h}$$

Read it as "change in output divided by change in input, for a nudge too small to matter". You will also see it written $\\frac{df}{dx}$, which looks like that fraction.

A useful way to hold it in your head is as a *prediction*:

$$f(x + h) \\approx f(x) + f'(x)\\,h$$

Zoom in far enough on a smooth curve and it looks straight. The derivative is the slope of that straight piece.

### Many Weights, Many Nudges

A model with $d$ weights has $d$ such slopes, one for each weight while the others stay fixed. Put them in a list and you have the **gradient**. This lesson shows how to compute it. [Gradient Descent](/topic/gradient-descent-article) shows how to use it.

## Mathematics

\`\`\`learninglab
{
  "kind": "slope"
}
\`\`\`

### Read the graph

At $x=2$, the square is 4. Nudge $x$ to 2.01 and the square becomes 4.0401.

Divide the change in the square by the size of the nudge. We get $0.0401/0.01=4.01$. Smaller nudges bring that ratio closer to 4. The graph shows this limiting slope at each position.

### The Slope Is a Function Too

The derivative has a value at every point, so it is a function in its own right. Slide along the curve and watch the lower plot draw itself:

\`\`\`d3
{
  "width": 760,
  "height": 570,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst sg=v=>1/(1+Math.exp(-v)),F={Parabola:[v=>v*v/4,v=>v/2,[-.5,4.2],[-2.2,2.2],'The slope of a parabola is a straight line.'],Sine:[Math.sin,Math.cos,[-1.4,1.4],[-1.4,1.4],'The slope of sine is cosine.'],Sigmoid:[sg,v=>sg(v)*(1-sg(v)),[-.15,1.2],[-.05,.32],'The slope is never above 0.25, and nearly 0 at both ends.'],ReLU:[v=>Math.max(0,v),v=>v>0?1:0,[-.5,4.2],[-.25,1.35],'The slope is 0 on the left and 1 on the right. At the corner itself there is no single slope.']};let k='Parabola';\\nconst c0=row(),B=Object.keys(F).map(n=>({n,b:button(c0,n).on('click',()=>{k=n;draw();})}));const s=svg(box,600,430),x=d3.scaleLinear([-4,4],[45,585]),say=status(),c=row(),p=slider(c,'Position x',-4,4,.05,-2);\\nfunction draw(){const [f,d,a,b,t]=F[k],v=p.v,y=d3.scaleLinear(a,[215,25]),z=d3.scaleLinear(b,[395,255]);B.forEach(q=>pick(q.b,q.n===k));s.selectAll('*').remove();\\n  [[y,'the function'],[z,'its slope']].forEach(([q,n])=>{s.append('g').attr('transform','translate(45,0)').call(d3.axisLeft(q).ticks(4)).style('color',soft).style('font-size','13px');s.append('line').attr('x1',45).attr('x2',585).attr('y1',q(0)).attr('y2',q(0)).attr('stroke',soft).attr('stroke-opacity',.6);put(s,56,q.range()[1]+(q===y?-4:4),n,soft);});\\n  s.append('g').attr('transform','translate(0,398)').call(d3.axisBottom(x).ticks(8)).style('color',soft).style('font-size','13px');\\n  const g=clipTo(s,x,y);const R=d3.range(-4,4.01,.04);g.append('path').attr('d',d3.line().x(q=>x(q)).y(q=>y(f(q)))(R)).attr('fill','none').attr('stroke',ink).attr('stroke-width',2.5);\\n  const corner=k==='ReLU'&&Math.abs(v)<.02,m=d(v),q=1.2;if(!corner)g.append('line').attr('x1',x(v-q)).attr('y1',y(f(v)-m*q)).attr('x2',x(v+q)).attr('y2',y(f(v)+m*q)).attr('stroke',teal).attr('stroke-width',4);\\n  s.append('path').attr('d',d3.line().defined(e=>!(k==='ReLU'&&Math.abs(e)<.03)).x(e=>x(e)).y(e=>z(d(e)))(R)).attr('fill','none').attr('stroke',rule).attr('stroke-width',3);\\n  s.append('path').attr('d',d3.line().defined(e=>!(k==='ReLU'&&Math.abs(e)<.03)).x(e=>x(e)).y(e=>z(d(e)))(R.filter(e=>e<=v+1e-9))).attr('fill','none').attr('stroke',teal).attr('stroke-width',3.5);\\n  s.append('line').attr('x1',x(v)).attr('x2',x(v)).attr('y1',y(f(v))).attr('y2',z(m)).attr('stroke',soft).attr('stroke-dasharray','3 4');s.append('circle').attr('cx',x(v)).attr('cy',y(f(v))).attr('r',7).attr('fill',ink);if(!corner)s.append('circle').attr('cx',x(v)).attr('cy',z(m)).attr('r',7).attr('fill',teal);\\n  p.o.text(num(v));say.text('At x = '+num(v)+(corner?' the slope jumps from 0 to 1':' the slope is '+num(m))+'. '+t);}\\np.i.on('input',draw);draw();\\n"
}
\`\`\`

**A first rule, from the definition.** For $f(x) = x^2$:

$$\\frac{(x+h)^2 - x^2}{h} = \\frac{2xh + h^2}{h} = 2x + h \\;\\longrightarrow\\; 2x$$

The same steps work for other powers and give $n\\,x^{n-1}$. These few cover most of machine learning:

| Function | Derivative | Where you meet it |
|---|---|---|
| x² | 2x | Squared error |
| log x | 1 / x | Cross-entropy |
| eˣ | eˣ | Softmax |
| σ(x), the sigmoid | σ(x) (1 − σ(x)) | Logistic regression |
| max(0, x), or ReLU | 0 if x < 0, 1 if x > 0 | Neural networks |

### Sums and Products

Sums are simple: nudge both parts and add the changes, so $(f + g)' = f' + g'$. A constant factor just stays in front.

Products need care. Think of $f \\cdot g$ as the area of a rectangle with sides $f$ and $g$. Nudge $x$, and the sides grow by small amounts $\\Delta f$ and $\\Delta g$. The area grows by two strips and a tiny corner:

$$\\Delta(fg) = f\\,\\Delta g + g\\,\\Delta f + \\Delta f\\,\\Delta g$$

Divide by $h$. The two strips approach $f g'$ and $g f'$. The corner is a product of two small numbers divided by one small number, so it goes to zero:

$$(fg)' = f\\,g' + g\\,f'$$

Leibniz's first guess kept only the corner, the one part that disappears.

### The Chain Rule

Models are built in steps: the output of one is the input of the next. Suppose $u = g(x)$ and $y = f(u)$. Nudge $x$, follow the nudge through both steps, and compare the sizes of the orange pieces:

\`\`\`d3
{
  "width": 760,
  "height": 420,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst U=x=>x*x/2,Y=u=>6/(1+u),H=.2;const s=svg(box,600,330),q=d3.scaleLinear([0,6],[60,575]),say=status(),c=row(),p=slider(c,'Input x',.5,2.5,.05,1.5),R=[70,170,270];\\nconst N=['x','u = x² / 2','y = 6 / (1 + u)'];\\nfunction draw(){const a=p.v,v=[[a,a+H],[U(a),U(a+H)],[Y(U(a)),Y(U(a+H))]],du=a,dy=-6/(1+U(a))**2;s.selectAll('*').remove();\\n  R.forEach((r,i)=>{s.append('g').attr('transform','translate(0,'+r+')').call(d3.axisBottom(q).ticks(6)).style('color',soft).style('font-size','14px');put(s,60,r-20,N[i],soft);});\\n  [0,1].forEach(i=>{[0,1].forEach(j=>s.append('line').attr('x1',q(v[i][j])).attr('y1',R[i]).attr('x2',q(v[i+1][j])).attr('y2',R[i+1]).attr('stroke',j?warm:ink).attr('stroke-opacity',.45).attr('stroke-width',1.5));});\\n  v.forEach((w,i)=>{s.append('line').attr('x1',q(w[0])).attr('x2',q(w[1])).attr('y1',R[i]).attr('y2',R[i]).attr('stroke',warm).attr('stroke-width',9);s.append('circle').attr('cx',q(w[0])).attr('cy',R[i]).attr('r',7).attr('fill',ink);put(s,575,R[i]-20,'change '+(w[1]>w[0]?'+':'')+num(w[1]-w[0],3),warm,{a:'end',w:700});});\\n  p.o.text(num(a));say.html('');say.append('div').text('Step 1 multiplies a tiny change by '+num(du)+'. Step 2 multiplies it by '+num(dy)+'.');say.append('div').text('Together: '+num(du)+' × '+(dy<0?'('+num(dy)+')':num(dy))+' = '+num(du*dy)+'. The measured ratio for this nudge of 0.2 is '+num((v[2][1]-v[2][0])/H)+'.');}\\np.i.on('input',draw);draw();\\n"
}
\`\`\`

The first step multiplies the nudge by $g'(x)$. The second multiplies whatever it receives by $f'(u)$. So the slopes multiply:

$$\\boxed{\\;\\frac{dy}{dx} = \\frac{dy}{du}\\cdot\\frac{du}{dx}\\;}$$

**Why it is true.** Being differentiable means that small changes are almost proportional, with an error that shrinks faster than the change:

$$\\Delta y = \\left(f'(u) + \\varepsilon_1\\right)\\Delta u, \\qquad \\Delta u = \\left(g'(x) + \\varepsilon_2\\right)\\Delta x$$

Both $\\varepsilon_1$ and $\\varepsilon_2$ go to zero as $\\Delta x$ does. Substitute the second into the first, divide by $\\Delta x$, and take the limit. The errors vanish and $f'(u)\\,g'(x)$ is left.

### Backpropagation on a Tiny Network

Here is the smallest useful network: one input, one weight, one bias and a sigmoid. The input is $x = 1.5$ and the target is 1. Teal numbers are computed forwards.

Press the button to send slopes backwards, one step at a time:

\`\`\`d3
{
  "width": 760,
  "height": 500,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst X=1.5,T=1,sg=v=>1/(1+Math.exp(-v));let k=0;const s=svg(box,600,355),say=status(),c=row(),w=slider(c,'Weight w',-2,3,.1,.8),b=slider(c,'Bias b',-2,2,.1,-.2),c2=row(),nx=button(c2,'One step back',1),rs=button(c2,'Forward only');\\nconst P={x:[52,60],w:[52,168],b:[52,290],u:[195,114],z:[318,160],p:[438,160],l:[552,160]},E=[['x','u'],['w','u'],['u','z'],['b','z'],['z','p'],['p','l']];\\nfunction draw(){const a=w.v,e=b.v,u=a*X,z=u+e,p=sg(z),l=(p-T)**2,gp=2*(p-T),gz=gp*p*(1-p),V={x:X,w:a,b:e,u,z,p,l},G={l:1,p:gp,z:gz,u:gz,b:gz,w:gz*X},A={l:1,p:1,z:2,u:3,b:3,w:4},LB={x:'x',w:'w',b:'b',u:'w·x',z:'+ b',p:'σ',l:'loss'};s.selectAll('*').remove();\\n  E.forEach(([f,t])=>{const on=k>0&&A[f]&&A[f]<=k;const [x1,y1]=P[f],[x2,y2]=P[t],n=Math.hypot(x2-x1,y2-y1),r=31;arrow(s,x1+(x2-x1)*r/n,y1+(y2-y1)*r/n,x2-(x2-x1)*r/n,y2-(y2-y1)*r/n,on?warm:soft,on?4:2);});\\n  Object.keys(P).forEach(n=>{const [px,py]=P[n],on=k>0&&A[n]&&A[n]<=k;s.append('circle').attr('cx',px).attr('cy',py).attr('r',28).attr('fill','var(--background)').attr('stroke',on?warm:teal).attr('stroke-width',on?3.5:2);put(s,px,py+6,LB[n],ink,{a:'middle',size:17,w:600});put(s,px,py-36,num(V[n],n==='x'||n==='w'||n==='b'?1:3),teal,{a:'middle',w:700,size:17,halo:1});if(on)put(s,px,py+48,num(G[n],3),warm,{a:'middle',w:700,size:17,halo:1});});\\n  w.o.text(num(a,1));b.o.text(num(e,1));nx.text(k===4?'Start again':'One step back');put(s,590,22,'value',teal,{a:'end',w:700});if(k)put(s,590,44,'slope of the loss',warm,{a:'end',w:700});\\n  const n=v=>v<0?'('+num(v,3)+')':num(v,3);\\n  say.text(['Forward: the prediction is '+p.toFixed(3)+' and the target is 1, so the loss is '+l.toFixed(3)+'. Now press the button to send slopes back.','Start at the loss. Its slope with respect to the prediction is 2 × (prediction − target) = '+num(gp,3)+'.','Pass through the sigmoid: multiply by its own slope, '+num(p*(1-p),3)+'. Result '+num(gz,3)+'.','A sum passes the slope on unchanged, so the bias gets '+num(gz,3)+' too.','Pass through the product: multiply by the other input, x = 1.5. The weight gets '+num(gz*X,3)+'.'][k]);}\\nnx.on('click',()=>{k=(k+1)%5;draw();});rs.on('click',()=>{k=0;draw();});w.i.on('input',draw);b.i.on('input',draw);draw();\\n"
}
\`\`\`

Every node needs to know only its own small rule:

- A **sum** passes the incoming slope to both inputs unchanged
- A **product** gives each input the slope times the *other* input
- A **function** multiplies the slope by its own derivative

If a value is used in several places, the slopes that come back from each place are added together. That is the whole algorithm. A network with a billion weights uses the same three rules many more times.

**Why go backwards?** Each weight affects the same loss. Working backwards lets the network reuse derivatives it has already computed. One pass gives the gradient for all the weights.

### Partial Derivatives and the Gradient

With several inputs, nudge one and hold the others still. That gives a **partial derivative**, written $\\frac{\\partial f}{\\partial x_1}$. All of them together form the gradient:

$$\\nabla f(x) = \\begin{bmatrix} \\dfrac{\\partial f}{\\partial x_1} \\\\ \\vdots \\\\ \\dfrac{\\partial f}{\\partial x_d} \\end{bmatrix}$$

For $f(x_1, x_2) = \\frac{1}{2}\\left(x_1^2 + 3x_2^2\\right)$ the gradient is $(x_1,\\ 3x_2)$. That surface is drawn below.

### Why the Gradient Is the Steepest Way Up

You stand at the black dot and can walk in any direction. Turn the orange arrow and watch the slope you would feel:

\`\`\`d3
{
  "width": 760,
  "height": 375,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst f=(a,b)=>(a*a+3*b*b)/2,P=[-1.6,.9];const two=box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','14px'),mk=t=>{const d=two.append('div').style('flex','1 1 260px');d.append('div').style('font-weight','600').style('padding-bottom','4px').text(t);return svg(d,340,290);};\\nconst s=mk('The surface from above'),r=mk('Slope in each direction'),x=d3.scaleLinear([-3,3],[0,340]),y=d3.scaleLinear([-2.56,2.56],[290,0]);\\nconst cl=s.append('g');[.2,.7,1.5,2.6,4,5.8,8,10.6].forEach(v=>cl.append('ellipse').attr('cx',x(0)).attr('cy',y(0)).attr('rx',Math.sqrt(2*v)*340/6).attr('ry',Math.sqrt(2*v/3)*290/5.12).attr('fill','none').attr('stroke',soft).attr('stroke-opacity',.55));cl.append('circle').attr('cx',x(0)).attr('cy',y(0)).attr('r',3.5).attr('fill',soft);put(cl,x(0),y(0)+20,'lowest point',soft,{a:'middle',size:13});\\nconst g=s.append('g'),say=status(),c=row(),A=slider(c,'Direction',0,360,1,60),bt=button(c,'Steepest way up',1);\\nconst t=d3.scaleLinear([0,360],[38,315]);\\nfunction draw(){const gx=P[0],gy=3*P[1],n=Math.hypot(gx,gy),th=A.v*Math.PI/180,D=gx*Math.cos(th)+gy*Math.sin(th),best=(Math.atan2(gy,gx)*57.29578+360)%360,z=d3.scaleLinear([-9,9],[250,12]);g.selectAll('*').remove();r.selectAll('*').remove();\\n  const o=[x(P[0]),y(P[1])],go=(a,col,w,L)=>arrow(g,...o,o[0]+Math.cos(a)*L,o[1]-Math.sin(a)*L,col,w);if(n>.05)go(Math.atan2(gy,gx),teal,4,Math.min(95,18+n*18));go(th,warm,4,60);\\n  r.append('g').attr('transform','translate(0,250)').call(d3.axisBottom(t).tickValues([0,90,180,270,360]).tickFormat(v=>v+'°')).style('color',soft).style('font-size','13px');r.append('g').attr('transform','translate(38,0)').call(d3.axisLeft(z).ticks(5)).style('color',soft).style('font-size','13px');r.append('line').attr('x1',38).attr('x2',315).attr('y1',z(0)).attr('y2',z(0)).attr('stroke',soft);put(r,330,286,'direction',soft,{a:'end',size:14});\\n  r.append('path').attr('d',d3.line()(d3.range(0,361,3).map(a=>[t(a),z(gx*Math.cos(a/57.29578)+gy*Math.sin(a/57.29578))]))).attr('fill','none').attr('stroke',ink).attr('stroke-width',2.5);\\n  r.append('line').attr('x1',t(best)).attr('x2',t(best)).attr('y1',12).attr('y2',250).attr('stroke',teal).attr('stroke-width',2).attr('stroke-dasharray','5 4');r.append('circle').attr('cx',t(A.v)).attr('cy',z(D)).attr('r',8).attr('fill',warm);\\n  A.o.text(A.v+'°');h.place();say.text('Gradient ('+num(gx)+', '+num(gy)+'), length '+num(n)+'. In the orange direction the slope is '+num(D)+'. '+(n<.05?'At the lowest point it is flat every way.':D>n*.9995?'That equals the length of the gradient. No direction is steeper.':D<-n*.9995?'This is the steepest way down.':Math.abs(D)<n*.03?'You are walking along a contour, so the height hardly changes.':'The steepest is '+num(n)+', along the teal arrow.'));}\\nconst h=handle(s,x,y,P,ink,'Where you stand',draw);A.i.on('input',draw);bt.on('click',()=>{A.i.node().value=Math.round((Math.atan2(3*P[1],P[0])*57.29578+360)%360);draw();});draw();\\n"
}
\`\`\`

The slope in each direction follows a wave, with its peak exactly along the gradient. Here is the reason. Walk from $x$ in the direction of a vector $v$ of length 1. After a distance $t$, the height is $f(x + tv)$.

By the chain rule, with every coordinate contributing,

$$\\left.\\frac{d}{dt}f(x + tv)\\right|_{t=0} = \\sum_{j=1}^d \\frac{\\partial f}{\\partial x_j}\\,v_j = \\nabla f(x)\\cdot v$$

That is a [dot product](/topic/vectors-matrices-article), so it equals

$$\\|\\nabla f(x)\\|\\,\\|v\\|\\cos\\theta = \\|\\nabla f(x)\\|\\cos\\theta$$

The cosine is largest at $\\theta = 0$, when you walk along the gradient. It is smallest in the opposite direction, so $-\\nabla f$ is the steepest way down.

At a right angle the cosine is zero, which means the gradient is always perpendicular to the contour lines.

### Curvature: The Slope of the Slope

Take the derivative again and you get the **second derivative**, which says how fast the slope itself changes. It improves the straight-line prediction:

$$f(x+h) \\approx f(x) + f'(x)\\,h + \\tfrac{1}{2}f''(x)\\,h^2$$

Where the slope is zero, the sign of $f''$ decides what you have found. Positive means a valley, negative means a hilltop. With many inputs the second derivatives fill a matrix, the **Hessian**, and a flat point can be a valley in one direction and a hilltop in another. That is a *saddle point*.

Curvature also limits how far you can trust a slope. Where the surface bends sharply, the straight-line prediction fails quickly, and steps must be short.

### Work it out by hand

We will compute every slope in the small network from Mathematics by hand. The input is 1.5, the target is 1, and the weights are $w = 0.8$ and $b = -0.2$.

**Step 1: go forwards.**

$$z = 0.8 \\times 1.5 - 0.2 = 1.0$$

$$\\hat{y} = \\sigma(1.0) = \\frac{1}{1 + e^{-1}} = 0.7311$$

$$\\mathcal{L} = (0.7311 - 1)^2 = 0.0723$$

**Step 2: the slope at the loss.**

$$\\frac{\\partial \\mathcal{L}}{\\partial \\hat{y}} = 2(\\hat{y} - 1) = -0.5379$$

It is negative, so a larger prediction would lower the loss. That makes sense, because the target is 1.

**Step 3: back through the sigmoid.** Its own slope is

$$\\hat{y}(1 - \\hat{y}) = 0.7311 \\times 0.2689 = 0.1966$$

$$\\frac{\\partial \\mathcal{L}}{\\partial z} = -0.5379 \\times 0.1966 = -0.1058$$

**Step 4: back through the sum and the product.** The sum passes the slope on as it is. The product multiplies it by the other input, 1.5:

$$\\frac{\\partial \\mathcal{L}}{\\partial b} = -0.1058, \\qquad \\frac{\\partial \\mathcal{L}}{\\partial w} = -0.1058 \\times 1.5 = -0.1586$$

**Step 5: check by nudging.** Increase each weight by 0.01 and compute the loss again:

| Nudge | New loss | Actual change | Predicted: slope × 0.01 |
|---|---|---|---|
| w to 0.81 | 0.070757 | −0.001572 | −0.001586 |
| b to −0.19 | 0.071278 | −0.001051 | −0.001058 |

The predictions are within 1% of the truth. The small gap comes from curvature, and it shrinks with the nudge.

**What to do with it.** Both slopes are negative, so both numbers should grow. The weight's slope is 1.5 times larger, so it should move further. Doing this again and again is [gradient descent](/topic/gradient-descent-article).

### Check a slope without a symbolic rule

Take the loss (w−3)² at w = 1. A forward step of 0.1 changes the loss from 4 to 3.61. The estimated slope is −3.9.

Now compare 1.1 with 0.9. The second loss is 4.41. The central estimate is (3.61−4.41)/0.2 = −4. The squared terms cancel in this symmetric difference.

At a corner the same trick can mislead. The central difference of the absolute value at zero is zero. The left and right slopes are −1 and 1. There is no single derivative there.

## In Practice

### Three Ways to Get a Derivative

| Method | How it works | Good for |
|---|---|---|
| By hand or symbolic | Apply the rules to a formula | Short formulas, proofs |
| Numerical | Nudge each input and compare | Checking other methods |
| Automatic | Apply the chain rule to each step of the program | Training models |

Libraries such as PyTorch and JAX use the third. It does not approximate and it does not print out a formula.

It computes the exact rule for each small operation and multiplies the numbers as it goes, accurate up to rounding.

### The Smallest Nudge Is Not the Best

On paper, smaller is always better. On a computer there are only about 16 digits. Here is the error when estimating the slope of $e^x$ at $x = 1$:

\`\`\`d3
{
  "width": 760,
  "height": 475,
  "code": "const root=d3.select(container);root.selectAll('*').remove();\\nconst box=root.append('div').style('width','100%').style('color','var(--foreground)').style('font','14px system-ui, sans-serif');\\nconst ink='var(--foreground)',soft='var(--foreground-muted)',rule='var(--border)',teal='var(--accent)',warm='#ea580c';\\nconst row=()=>box.append('div').style('display','flex').style('flex-wrap','wrap').style('gap','10px 18px').style('align-items','center').style('padding','10px 0');\\nconst slider=(p,name,min,max,step,val)=>{const l=p.append('label').style('display','flex').style('flex','1 1 250px').style('gap','10px').style('align-items','center');l.append('span').text(name);const i=l.append('input').attr('type','range').attr('min',min).attr('max',max).attr('step',step).attr('value',val).style('flex','1').style('min-width','80px').style('accent-color',teal);const o=l.append('output').style('min-width','40px').style('font-weight','700').style('color',teal);return {i,o,get v(){return +i.node().value;}};};\\nconst button=(p,t,main)=>p.append('button').text(t).style('padding','5px 14px').style('border','1px solid '+teal).style('border-radius','6px').style('cursor','pointer').style('background',main?teal:'transparent').style('color',main?'var(--background)':teal);\\nconst num=(v,d=2)=>(Math.abs(v)>=1000?v.toExponential(1):v.toFixed(d)).replace('-','−');\\nconst status=()=>box.append('div').attr('aria-live','polite').style('min-height','3em').style('padding-top','8px');\\nconst fit=(X,Y)=>{const mx=d3.mean(X),my=d3.mean(Y),w=d3.sum(X,(x,i)=>(x-mx)*(Y[i]-my))/d3.sum(X,x=>(x-mx)**2);return [my-w*mx,w];};\\nconst svg=(p,w,h)=>p.append('svg').attr('viewBox','0 0 '+w+' '+h).style('width','100%').style('display','block');\\nconst frame=(s,x,y,xl,yl,xt=5,yt=5)=>{const [a,b]=x.range(),[c,d]=y.range();s.append('g').attr('transform','translate(0,'+c+')').call(d3.axisBottom(x).ticks(xt)).style('color',soft).style('font-size','13px');s.append('g').attr('transform','translate('+a+',0)').call(d3.axisLeft(y).ticks(yt)).style('color',soft).style('font-size','13px');s.append('text').attr('x',b).attr('y',c+36).attr('text-anchor','end').attr('fill',soft).text(xl);s.append('text').attr('x',a+8).attr('y',d+6).attr('fill',soft).text(yl);};\\nconst clipTo=(s,x,y)=>{const id='k'+Math.random().toString(36).slice(2),[a,b]=x.range(),[c,d]=y.range();s.append('clipPath').attr('id',id).append('rect').attr('x',a).attr('y',d).attr('width',b-a).attr('height',c-d);return s.append('g').attr('clip-path','url(#'+id+')');};\\nconst line=(g,x,y,b,w,col,wd=3,dash=null)=>{const [p,q]=x.domain();return g.append('line').attr('x1',x(p)).attr('x2',x(q)).attr('y1',y(b+w*p)).attr('y2',y(b+w*q)).attr('stroke',col).attr('stroke-width',wd).attr('stroke-dasharray',dash);};\\n\\nconst put=(s,x,y,t,col=ink,o={})=>{const e=s.append('text').attr('x',x).attr('y',y).attr('fill',col).style('font-size',(o.size||16)+'px').style('font-weight',o.w||400).attr('text-anchor',o.a||'start').text(t);if(o.halo)e.style('paint-order','stroke').attr('stroke','var(--background)').attr('stroke-width',5).attr('stroke-linejoin','round');return e;};\\nconst arrow=(s,x1,y1,x2,y2,col,wd=3.5,o=1)=>{const a=Math.atan2(y2-y1,x2-x1),L=Math.hypot(x2-x1,y2-y1);if(L<1)return;s.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2-Math.cos(a)*Math.min(8,L)).attr('y2',y2-Math.sin(a)*Math.min(8,L)).attr('stroke',col).attr('stroke-width',wd).attr('opacity',o);if(L>12)s.append('path').attr('d','M0 0L-14 -7L-14 7Z').attr('transform','translate('+x2+','+y2+') rotate('+a*57.29578+')').attr('fill',col).attr('opacity',o);};\\nconst handle=(s,x,y,p,col,name,fn)=>{const g=s.append('g').attr('tabindex',0).attr('role','button').attr('aria-label',name+', drag or use the arrow keys').style('cursor','grab').style('touch-action','none').style('outline-offset','2px');g.append('circle').attr('r',22).attr('fill','transparent');g.append('circle').attr('r',10).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2.5);const lim=(v,sc)=>{const [a,b]=sc.domain();return Math.max(Math.min(a,b),Math.min(Math.max(a,b),v));};const mv=(a,b)=>{p[0]=Math.round(lim(a,x)*20)/20;p[1]=Math.round(lim(b,y)*20)/20;fn();};\\n  g.call(d3.drag().on('drag',ev=>{const q=d3.pointer(ev.sourceEvent.touches?ev.sourceEvent.touches[0]:ev.sourceEvent,s.node());mv(x.invert(q[0]),y.invert(q[1]));}));\\n  g.on('keydown',ev=>{const k={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[ev.key];if(k){ev.preventDefault();mv(p[0]+k[0],p[1]+k[1]);}});\\n  g.place=()=>g.attr('transform','translate('+x(p[0])+','+y(p[1])+')');g.place();return g;};\\nconst pick=(b,on)=>b.style('background',on?teal:'transparent').style('color',on?'var(--background)':teal).attr('aria-pressed',on);\\nconst t=Math.E,fw=h=>Math.abs((Math.exp(1+h)-Math.exp(1))/h-t),ce=h=>Math.abs((Math.exp(1+h)-Math.exp(1-h))/(2*h)-t),fl=v=>Math.max(v,1e-13);const s=svg(box,600,370),x=d3.scaleLog([1e-15,1],[65,585]),y=d3.scaleLog([1e-13,10],[320,15]),say=status(),c=row(),p=slider(c,'Nudge h = 10 to the power',-15,0,.25,-1);\\nconst sup=v=>'10'+String(Math.round(Math.log10(v))).replace(/./g,d=>({'-':'⁻',0:'⁰',1:'¹',2:'²',3:'³',4:'⁴',5:'⁵',6:'⁶',7:'⁷',8:'⁸',9:'⁹'}[d]));\\ns.append('g').attr('transform','translate(0,320)').call(d3.axisBottom(x).tickValues([-15,-12,-9,-6,-3,0].map(v=>10**v)).tickFormat(sup)).style('color',soft).style('font-size','15px');s.append('g').attr('transform','translate(65,0)').call(d3.axisLeft(y).tickValues([-12,-9,-6,-3,0].map(v=>10**v)).tickFormat(sup)).style('color',soft).style('font-size','15px');\\nput(s,585,360,'size of the nudge h',soft,{a:'end'});put(s,75,22,'error in the slope',soft);const E=d3.range(-15,.01,.25);\\n[[fw,warm],[ce,teal]].forEach(([f,col])=>s.append('path').attr('d',d3.line().x(e=>x(10**e)).y(e=>y(fl(f(10**e))))(E)).attr('fill','none').attr('stroke',col).attr('stroke-width',2.5).attr('stroke-opacity',.75));put(s,405,95,'one-sided',warm,{w:700,halo:1,a:'end'});put(s,500,200,'two-sided',teal,{w:700,halo:1});const g=s.append('g');\\nfunction draw(){const e=p.v,h=10**e;g.selectAll('*').remove();[[fw,warm],[ce,teal]].forEach(([f,col])=>g.append('circle').attr('cx',x(h)).attr('cy',y(fl(f(h)))).attr('r',8).attr('fill',col).attr('stroke','var(--background)').attr('stroke-width',2));p.o.text(num(e,2));const q=v=>v<1e-13?'below 10⁻¹³':v.toExponential(0).replace(/e([+-]\\\\d+)/,(_,z)=>' × 10'+String(+z).replace(/./g,d=>({'-':'⁻',0:'⁰',1:'¹',2:'²',3:'³',4:'⁴',5:'⁵',6:'⁶',7:'⁷',8:'⁸',9:'⁹'}[d])));\\n  say.text('One-sided error '+q(fw(h))+', two-sided error '+q(ce(h))+'. '+(e>-4?'Here the nudge is too big: the curve bends away from the straight line.':e<-9?'Here the nudge is too small: the two values agree in almost every digit the computer keeps, and the difference is mostly rounding.':'This is the useful range.'));}\\np.i.on('input',draw);draw();\\n"
}
\`\`\`

Move the slider to the left. At first the error falls. Then it climbs again, because $f(x+h)$ and $f(x)$ agree in nearly all their digits and the subtraction leaves mostly rounding noise.

Nudging both ways, $\\frac{f(x+h) - f(x-h)}{2h}$, is far more accurate for the same $h$, because the main error on one side cancels the one on the other. A nudge near $10^{-5}$ is a good default for it.

### Gradient Checking

If you write a gradient by hand, test it. Compute it once with your formula and once with two-sided nudges at a random point. If the numbers match to six or more digits, your formula is almost certainly right.

This habit catches most sign errors and forgotten factors.

### What Can Go Wrong

| Symptom | Likely cause | What to try |
|---|---|---|
| Early layers hardly learn | Many slopes below 1 multiply to almost zero | ReLU instead of sigmoid, skip connections |
| The loss becomes NaN | Many slopes above 1 multiply to a huge number | Smaller steps, limit the gradient's size |
| The gradient is exactly zero | The input is on the flat side of a ReLU, or the loss counts errors | Use a loss with a slope everywhere it matters |
| Gradients grow on every step | The library adds new gradients to old ones | Reset them before each backward pass |

The first row is easy to see with numbers. The sigmoid's slope is never above 0.25. Through ten sigmoids in a row, the factor from those slopes alone is at most $0.25^{10}$, which is less than one millionth.

### A Derivative Is Local

A slope describes only the spot where you stand. It does not know about a deeper valley behind the next hill, and it does not promise anything about a large step. It is a very good compass, not a map.

### When a gradient check fails

Hold the data and any random choices fixed. Check one coordinate at a time. Try a few step sizes. Very small differences between floating-point numbers can lose precision even when the analytic derivative is correct.

## Implementation

### The Chain Rule Against a Nudge

This repeats the worked example and then computes the gradient of a whole linear model. The last line shows that it vanishes at the best fit:

\`\`\`python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x, y = 1.5, 1.0            # one example
w, b = 0.8, -0.2           # the current weights

def loss(w, b):
    return (sigmoid(w * x + b) - y) ** 2

# 1. By hand: the chain rule, from the loss backwards
p = sigmoid(w * x + b)
dL_dp = 2 * (p - y)
dL_dz = dL_dp * p * (1 - p)
grad = np.array([dL_dz * x, dL_dz])
print("chain rule:   ", grad.round(6))

# 2. By nudging: two-sided differences
h = 1e-5
nudged = np.array([
    (loss(w + h, b) - loss(w - h, b)) / (2 * h),
    (loss(w, b + h) - loss(w, b - h)) / (2 * h),
])
print("nudging:      ", nudged.round(6))
print("biggest gap:  ", np.abs(grad - nudged).max() < 1e-9)

# 3. The gradient of a whole linear model in one line
X = np.column_stack([np.ones(5), [1, 2, 3, 4, 5]])
t = np.array([2, 4, 5, 4, 5])
mse_grad = lambda v: 2 / len(t) * X.T @ (X @ v - t)
print("at (0, 0):    ", mse_grad(np.array([0.0, 0.0])))
print("at (2.2, 0.6):", mse_grad(np.array([2.2, 0.6])).round(10) + 0)
\`\`\`

### Automatic Differentiation in 40 Lines

Each \`Value\` remembers which numbers it came from and the local slopes. The \`backward\` method then walks through them in reverse:

\`\`\`python
import math

class Value:
    """A number that remembers how it was made."""
    def __init__(self, data, parents=()):
        self.data, self.grad = data, 0.0
        self.parents = parents          # pairs of (input, local slope)

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, [(self, 1.0), (other, 1.0)])

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, [(self, other.data), (other, self.data)])

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        return Value(s, [(self, s * (1 - s))])

    def backward(self):
        order, seen = [], set()
        def visit(v):
            if v not in seen:
                seen.add(v)
                for parent, _ in v.parents:
                    visit(parent)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):       # from the loss back to the inputs
            for parent, slope in v.parents:
                parent.grad += v.grad * slope

w, b = Value(0.8), Value(-0.2)
prediction = (w * 1.5 + b).sigmoid()
miss = prediction + (-1.0)
loss = miss * miss
loss.backward()

print(f"prediction {prediction.data:.4f}, loss {loss.data:.4f}")
print(f"dL/dw = {w.grad:.6f}")
print(f"dL/db = {b.grad:.6f}")
\`\`\`

We never told the program the derivative of the loss. It knew three local rules, for a sum, a product and a sigmoid, and the chain rule did the rest.

Large libraries work on the same principle, with arrays instead of single numbers.

## Test Yourself

\`\`\`quiz
{
  "id": "derivatives-comprehensive",
  "title": "Test Your Understanding",
  "description": "Key concepts from the article",
  "questions": [
    {
      "id": "q1",
      "type": "multiple-choice",
      "question": "The derivative of the loss with respect to a weight is −3. What should you expect if you increase that weight by 0.01?",
      "options": [
        "The loss rises by about 0.03",
        "The loss falls by about 0.03",
        "The loss falls by exactly 3",
        "Nothing, because the nudge is too small"
      ],
      "correctAnswer": 1,
      "explanation": "The change is about slope times nudge: −3 × 0.01 = −0.03. It is approximate because the curve may bend."
    },
    {
      "id": "q2",
      "type": "multiple-choice",
      "question": "Step one multiplies a small change by 4. Step two multiplies it by −0.5. What is the slope of the two steps together?",
      "options": [
        "3.5",
        "−2",
        "−8",
        "4.5"
      ],
      "correctAnswer": 1,
      "explanation": "Slopes multiply along a chain: 4 × (−0.5) = −2."
    },
    {
      "id": "q3",
      "type": "multiple-choice",
      "question": "Why does backpropagation start at the loss and work backwards?",
      "options": [
        "The weights are stored in reverse order",
        "It is more accurate than going forwards",
        "There is one loss and many weights, so one backward pass gives every slope",
        "The chain rule only works in that direction"
      ],
      "correctAnswer": 2,
      "explanation": "The chain rule works in either direction. Starting from the single loss lets all weights share the same work, instead of needing a separate pass for each one."
    },
    {
      "id": "q4",
      "type": "multiple-choice",
      "question": "You estimate a slope with a nudge of 10 to the power −15 and get a poor answer. Why?",
      "options": [
        "The function has no derivative",
        "The two values are almost identical, so rounding errors dominate",
        "The nudge is still too large",
        "The definition of the derivative is wrong"
      ],
      "correctAnswer": 1,
      "explanation": "A computer keeps about 16 digits. Subtracting two nearly equal numbers leaves only the last few digits, which are mostly rounding noise."
    },
    {
      "id": "slope-calculation",
      "type": "multiple-choice",
      "question": "What slope would you expect at x = 4 for the square function?",
      "options": [
        "4",
        "8",
        "16"
      ],
      "correctAnswer": 1,
      "explanation": "The slope is twice the position. The function value is 16."
    }
  ]
}
\`\`\`

## Summary

**Core ideas:**

- A derivative is the change in output per unit of a very small change in input
- Through several steps, slopes multiply: that is the chain rule
- Backpropagation applies the chain rule from the loss backwards, so one pass gives every slope
- The gradient collects all the slopes and points in the steepest way up
- The second derivative tells you how long a slope can be trusted

**In practice:**

- Let a library compute gradients, and check your own with two-sided nudges
- Do not make the nudge too small
- Watch for long chains of slopes far from 1

**Where to go next:**

- [Gradient Descent](/topic/gradient-descent-article), which turns slopes into learning
- [Loss Functions](/topic/loss-functions-article), the thing we take derivatives of
- [Linear Regression](/topic/linear-regression-article), where setting the gradient to zero solves everything

## Glossary

- **Derivative**. The local rate of change of a function.
- **Gradient**. A vector of partial derivatives, one per input.

## References

### The Originals

- Leibniz, G. W. (1675 to 1680). [The Early Mathematical Manuscripts of Leibniz](https://archive.org/details/earlymathematic01gerhgoog), translated by J. M. Child. The product rule puzzle is in the manuscript of 11 November 1675, pages 100 to 102.

- Leibniz, G. W. (1684). [Nova methodus pro maximis et minimis](https://www.people.iup.edu/gsstoudt/history/images/novamethodus.html). *Acta Eruditorum*, 467-473. The first printed paper on the differential calculus, in Latin.

- Linnainmaa, S. (1976). [Taylor Expansion of the Accumulated Rounding Error](https://doi.org/10.1007/BF01931367). *BIT Numerical Mathematics*, 16(2), 146-160. A journal paper that grew out of his 1970 thesis.

- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). [Learning Representations by Back-Propagating Errors](https://doi.org/10.1038/323533a0). *Nature*, 323, 533-536. **Start here:** four pages that changed the field.

### What Came After

- Baydin, A. G., Pearlmutter, B. A., Radul, A. A., & Siskind, J. M. (2018). [Automatic Differentiation in Machine Learning: a Survey](https://jmlr.org/papers/v18/17-468.html). *Journal of Machine Learning Research*, 18(153), 1-43. Clear, with a careful history.

### The History

- Grabiner, J. V. (1983). [The Changing Concept of Change: The Derivative from Fermat to Weierstrass](https://doi.org/10.1080/0025570X.1983.11977043). *Mathematics Magazine*, 56(4), 195-206.

- Grabiner, J. V. (1978). [The Origins of Cauchy's Theory of the Derivative](https://doi.org/10.1016/0315-0860%2878%2990208-2). *Historia Mathematica*, 5(4), 379-409.

- [The Rise of Calculus](https://mathshistory.st-andrews.ac.uk/HistTopics/The_rise_of_calculus/), MacTutor History of Mathematics. Covers Fermat, Newton, Leibniz and Berkeley.

## Related Concepts

The [loss function](/topic/loss-functions-article) defines the curve whose slope you measure. [Gradient descent](/topic/gradient-descent-article) uses that slope to choose a direction for the next step.
`;export{t as default};
