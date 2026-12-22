const t=`---
id: ml-concepts-article
title: "A Visual Tour of Machine Learning Concepts"
heroImage: /images/lessons/neighbors.svg
description: Should we predict a label, estimate a number or look for groups? Try all three on a scatter plot.
searchDescription: "Use one scatter plot to explore three machine learning tasks. Predict a label, estimate a number and find groups without labels in interactive examples."
duration: 30
difficulty: beginner
authors:
  - name: Arun Ayyar
    github: oldmonkABA
date: 2024-01-15
tags:
  - machine-learning
  - classification
  - regression
  - clustering
timeline:
  - year: 1959
    title: Learning to play checkers
    description: Arthur Samuel
  - year: 1997
    title: Task, experience and performance
    description: Tom Mitchell
  - year: 2011
    title: A common modelling interface
    description: Fabian Pedregosa and colleagues
---

# A Visual Tour of Machine Learning Concepts

## Prerequisites

[From Real-World Data to Machine Learning](/topic/intro-to-data-article)

## Evolution

### 1959: Learning to play checkers

Samuel described a program that improved its play using experience. A game supplied many examples of positions and moves, along with a final result that could guide future choices.

### 1997: Task, experience and performance

Mitchell’s textbook defined learning through a task, a measure of performance and experience. Those three questions help turn an everyday request into a problem you can test.

[Tom Mitchell](https://www.cs.cmu.edu/~tom/book.html)

### 2011: A common modelling interface

The scikit-learn paper described a shared Python interface for fitting estimators and transforming arrays. A fitted preprocessing step could travel with the model that needed it.

[Fabian Pedregosa and colleagues](https://scikit-learn.org/1.4/about.html)

## Intuition

### Which class?

\`\`\`d3
{"width":600,"height":373,"code":"\\nconst width = 600, height = 400;\\nconst colors = ['#3b82f6', '#ef4444', '#0d6e6e', '#f59e0b', '#0ea5e9'];\\nd3.select(container).selectAll('*').remove();\\n\\nconst algorithmInfo = {\\n  logistic: { title: 'Logistic Regression', description: 'Uses a linear decision boundary (straight line/hyperplane). Works well when classes are linearly separable.' },\\n  svm: { title: 'Support Vector Machine', description: 'Finds the optimal hyperplane with maximum margin. Can use kernels (RBF, polynomial) for non-linear boundaries.' },\\n  knn: { title: 'k-Nearest Neighbors', description: 'Classifies based on majority vote of k nearest neighbors. Shows decision regions (colored areas) and example neighborhoods (circles with connections). Non-parametric and instance-based.' },\\n  neural: { title: 'Neural Network', description: 'Can learn complex non-linear decision boundaries through multiple layers and activation functions.' },\\n  tree: { title: 'Decision Tree', description: 'Creates axis-aligned rectangular regions through recursive splits. Easy to interpret but can overfit.' }\\n};\\n\\n// --- controls -----------------------------------------------------------\\nconst controls = d3.select(container).append('div')\\n  .style('display', 'flex').style('gap', '18px').style('flex-wrap', 'wrap')\\n  .style('align-items', 'flex-end').style('margin-bottom', '14px')\\n  .style('font-family', 'inherit');\\n\\nfunction addSelect(label, options) {\\n  const grp = controls.append('div').style('display', 'flex').style('flex-direction', 'column').style('gap', '4px');\\n  grp.append('label').text(label).style('font-size', '12px').style('font-weight', '600').style('color', 'inherit');\\n  const sel = grp.append('select').attr('aria-label',label)\\n    .style('padding', '6px 10px').style('border', '1px solid #e7e5e4').style('border-radius', '6px')\\n    .style('font-size', '13px').style('background', '#fff').style('color', '#1c1917');\\n  sel.selectAll('option').data(options).enter().append('option').attr('value', d => d.value).text(d => d.label);\\n  return sel;\\n}\\n\\nconst algoSel = addSelect('Algorithm', [\\n  { value: 'logistic', label: 'Logistic Regression' },\\n  { value: 'svm', label: 'Support Vector Machine' },\\n  { value: 'knn', label: 'k-Nearest Neighbors' },\\n  { value: 'neural', label: 'Neural Network' },\\n  { value: 'tree', label: 'Decision Tree' }\\n]);\\nconst dataSel = addSelect('Dataset', [\\n  { value: 'linear', label: 'Linearly Separable' },\\n  { value: 'circular', label: 'Circular' },\\n  { value: 'complex', label: 'Complex' }\\n]);\\nconst btnGrp = controls.append('div').style('display', 'flex').style('flex-direction', 'column').style('gap', '4px');\\nbtnGrp.append('label').html('&nbsp;').style('font-size', '12px');\\nconst genBtn = btnGrp.append('button').text('Generate new data')\\n  .style('padding', '7px 14px').style('border', 'none').style('border-radius', '6px')\\n  .style('background', '#0d6e6e').style('color', '#fff').style('font-size', '13px')\\n  .style('cursor', 'pointer').style('font-weight', '600');\\n\\n// --- svg -----------------------------------------------------------------\\nconst svg = d3.select(container).append('svg').attr('viewBox', '75 65 450 280').attr('width', width).attr('height', 373)\\n  .style('background', '#fafaf9').style('border', '1px solid #e7e5e4').style('border-radius', '8px');\\n\\n// --- info line -----------------------------------------------------------\\nconst info = d3.select(container).append('div')\\n  .style('margin-top', '12px').style('padding', '12px 14px')\\n  .style('background', '#fafaf9').style('border-left', '3px solid #0d6e6e').style('border-radius', '6px')\\n  .style('font-size', '13px').style('color', '#1c1917');\\n\\n// --- data ----------------------------------------------------------------\\nlet classificationData = [];\\n\\nfunction generate() {\\n  const dataset = dataSel.property('value');\\n  classificationData = [];\\n  if (dataset === 'linear') {\\n    for (let i = 0; i < 100; i++) {\\n      const x = Math.random() * 400 + 100;\\n      const y = Math.random() * 200 + 100;\\n      const label = (x + y > 400) ? 1 : 0;\\n      classificationData.push({ x, y, label });\\n    }\\n  } else if (dataset === 'circular') {\\n    for (let i = 0; i < 100; i++) {\\n      const x = Math.random() * 400 + 100;\\n      const y = Math.random() * 200 + 100;\\n      const distance = Math.sqrt(Math.pow(x - 300, 2) + Math.pow(y - 200, 2));\\n      const label = distance < 80 ? 1 : 0;\\n      classificationData.push({ x, y, label });\\n    }\\n  } else {\\n    for (let i = 0; i < 100; i++) {\\n      const x = Math.random() * 400 + 100;\\n      const y = Math.random() * 200 + 100;\\n      const label = (Math.sin(x / 50) * 100 + 200 > y) ? 1 : 0;\\n      classificationData.push({ x, y, label });\\n    }\\n  }\\n}\\n\\nfunction drawKNNRegions(dataset) {\\n  const gridSize = 15;\\n  const k = 5;\\n  for (let x = 100; x <= 500; x += gridSize) {\\n    for (let y = 100; y <= 300; y += gridSize) {\\n      const distances = classificationData.map(point => ({\\n        label: point.label,\\n        distance: Math.sqrt(Math.pow(point.x - x, 2) + Math.pow(point.y - y, 2))\\n      }));\\n      distances.sort((a, b) => a.distance - b.distance);\\n      const kNearest = distances.slice(0, k);\\n      const votes = kNearest.reduce((acc, point) => { acc[point.label] = (acc[point.label] || 0) + 1; return acc; }, {});\\n      const predictedClass = Object.keys(votes).reduce((a, b) => votes[a] > votes[b] ? a : b);\\n      svg.append('rect')\\n        .attr('x', x - gridSize / 2).attr('y', y - gridSize / 2)\\n        .attr('width', gridSize).attr('height', gridSize)\\n        .attr('fill', predictedClass == 1 ? colors[1] : colors[0])\\n        .attr('opacity', 0.3).attr('stroke', 'none');\\n    }\\n  }\\n  const examplePoints = [{ x: 250, y: 180 }, { x: 350, y: 220 }, { x: 200, y: 250 }];\\n  examplePoints.forEach(point => {\\n    const distances = classificationData.map(p => ({\\n      x: p.x, y: p.y, label: p.label,\\n      distance: Math.sqrt(Math.pow(p.x - point.x, 2) + Math.pow(p.y - point.y, 2))\\n    }));\\n    distances.sort((a, b) => a.distance - b.distance);\\n    const kNearest = distances.slice(0, k);\\n    const maxDistance = kNearest[kNearest.length - 1].distance;\\n    svg.append('circle')\\n      .attr('cx', point.x).attr('cy', point.y).attr('r', maxDistance)\\n      .attr('fill', 'none').attr('stroke', colors[2]).attr('stroke-width', 2)\\n      .attr('stroke-dasharray', '8,4').attr('opacity', 0.7);\\n    kNearest.forEach(neighbor => {\\n      svg.append('line')\\n        .attr('x1', point.x).attr('y1', point.y).attr('x2', neighbor.x).attr('y2', neighbor.y)\\n        .attr('stroke', colors[2]).attr('stroke-width', 1).attr('opacity', 0.6);\\n    });\\n    svg.append('circle')\\n      .attr('cx', point.x).attr('cy', point.y).attr('r', 6)\\n      .attr('fill', colors[2]).attr('stroke', 'white').attr('stroke-width', 2);\\n  });\\n}\\n\\nfunction drawDecisionBoundary(algorithm) {\\n  const dataset = dataSel.property('value');\\n  if (algorithm === 'logistic') {\\n    if (dataset === 'linear') {\\n      svg.append('line').attr('x1', 120).attr('y1', 290).attr('x2', 290).attr('y2', 120).attr('stroke', colors[2]).attr('stroke-width', 3);\\n    } else if (dataset === 'circular') {\\n      svg.append('line').attr('x1', 220).attr('y1', 120).attr('x2', 380).attr('y2', 280).attr('stroke', colors[2]).attr('stroke-width', 3);\\n    } else {\\n      svg.append('line').attr('x1', 100).attr('y1', 200).attr('x2', 500).attr('y2', 200).attr('stroke', colors[2]).attr('stroke-width', 3);\\n    }\\n  } else if (algorithm === 'svm') {\\n    if (dataset === 'circular') {\\n      svg.append('circle').attr('cx', 300).attr('cy', 200).attr('r', 80).attr('fill', 'none').attr('stroke', colors[2]).attr('stroke-width', 3);\\n    } else if (dataset === 'linear') {\\n      svg.append('line').attr('x1', 100).attr('y1', 300).attr('x2', 300).attr('y2', 100).attr('stroke', colors[2]).attr('stroke-width', 3);\\n      svg.append('line').attr('x1', 90).attr('y1', 285).attr('x2', 285).attr('y2', 90).attr('stroke', colors[2]).attr('stroke-width', 1).attr('stroke-dasharray', '5,5').attr('opacity', 0.6);\\n      svg.append('line').attr('x1', 110).attr('y1', 315).attr('x2', 315).attr('y2', 110).attr('stroke', colors[2]).attr('stroke-width', 1).attr('stroke-dasharray', '5,5').attr('opacity', 0.6);\\n    } else {\\n      const path = d3.line().x(d => d.x).y(d => d.y).curve(d3.curveBasis);\\n      let boundaryPoints = [];\\n      for (let x = 100; x <= 500; x += 5) { boundaryPoints.push({ x, y: Math.sin(x / 50) * 100 + 200 }); }\\n      svg.append('path').datum(boundaryPoints).attr('d', path).attr('fill', 'none').attr('stroke', colors[2]).attr('stroke-width', 3);\\n    }\\n  } else if (algorithm === 'knn') {\\n    drawKNNRegions(dataset);\\n  } else if (algorithm === 'neural') {\\n    const path = d3.line().x(d => d.x).y(d => d.y).curve(d3.curveBasis);\\n    let boundaryPoints = [];\\n    if (dataset === 'complex') {\\n      for (let x = 100; x <= 500; x += 5) { boundaryPoints.push({ x, y: Math.sin(x / 50) * 100 + 200 }); }\\n    } else if (dataset === 'circular') {\\n      for (let angle = 0; angle <= 2 * Math.PI; angle += 0.1) {\\n        const x = 300 + 80 * Math.cos(angle);\\n        const y = 200 + 80 * Math.sin(angle);\\n        if (x >= 100 && x <= 500 && y >= 100 && y <= 300) { boundaryPoints.push({ x, y }); }\\n      }\\n    } else {\\n      for (let x = 100; x <= 320; x += 5) {\\n        const y = -x + 405 + Math.sin(x / 80) * 10;\\n        if (y >= 100 && y <= 300) { boundaryPoints.push({ x, y }); }\\n      }\\n    }\\n    svg.append('path').datum(boundaryPoints).attr('d', path).attr('fill', 'none').attr('stroke', colors[2]).attr('stroke-width', 3);\\n  } else if (algorithm === 'tree') {\\n    if (dataset === 'linear') {\\n      svg.append('line').attr('x1', 200).attr('y1', 100).attr('x2', 200).attr('y2', 200).attr('stroke', colors[2]).attr('stroke-width', 3);\\n      svg.append('line').attr('x1', 100).attr('y1', 200).attr('x2', 500).attr('y2', 200).attr('stroke', colors[2]).attr('stroke-width', 3);\\n      svg.append('line').attr('x1', 350).attr('y1', 200).attr('x2', 350).attr('y2', 300).attr('stroke', colors[2]).attr('stroke-width', 3);\\n    } else if (dataset === 'circular') {\\n      svg.append('line').attr('x1', 250).attr('y1', 100).attr('x2', 250).attr('y2', 300).attr('stroke', colors[2]).attr('stroke-width', 3);\\n      svg.append('line').attr('x1', 350).attr('y1', 100).attr('x2', 350).attr('y2', 300).attr('stroke', colors[2]).attr('stroke-width', 3);\\n      svg.append('line').attr('x1', 100).attr('y1', 150).attr('x2', 500).attr('y2', 150).attr('stroke', colors[2]).attr('stroke-width', 3);\\n      svg.append('line').attr('x1', 100).attr('y1', 250).attr('x2', 500).attr('y2', 250).attr('stroke', colors[2]).attr('stroke-width', 3);\\n    } else {\\n      svg.append('line').attr('x1', 200).attr('y1', 100).attr('x2', 200).attr('y2', 300).attr('stroke', colors[2]).attr('stroke-width', 3);\\n      svg.append('line').attr('x1', 300).attr('y1', 100).attr('x2', 300).attr('y2', 300).attr('stroke', colors[2]).attr('stroke-width', 3);\\n      svg.append('line').attr('x1', 400).attr('y1', 100).attr('x2', 400).attr('y2', 300).attr('stroke', colors[2]).attr('stroke-width', 3);\\n      svg.append('line').attr('x1', 100).attr('y1', 180).attr('x2', 500).attr('y2', 180).attr('stroke', colors[2]).attr('stroke-width', 3);\\n      svg.append('line').attr('x1', 100).attr('y1', 220).attr('x2', 500).attr('y2', 220).attr('stroke', colors[2]).attr('stroke-width', 3);\\n    }\\n  }\\n}\\n\\nfunction redraw() {\\n  const algorithm = algoSel.property('value');\\n  svg.selectAll('*').remove();\\n  drawDecisionBoundary(algorithm);\\n  svg.selectAll('circle.dp').data(classificationData).enter().append('circle')\\n    .attr('class', 'dp')\\n    .attr('cx', d => d.x).attr('cy', d => d.y).attr('r', 5)\\n    .attr('fill', d => d.label ? colors[1] : colors[0])\\n    .attr('stroke', 'white').attr('stroke-width', 2);\\n  const meta = algorithmInfo[algorithm];\\n  info.html('<strong style=\\"color:#0d6e6e\\">' + meta.title + '</strong> &mdash; ' + meta.description);\\n}\\n\\nfunction regenerate() { generate(); redraw(); }\\n\\nalgoSel.on('change', redraw);\\ndataSel.on('change', regenerate);\\ngenBtn.on('click', regenerate);\\n\\nregenerate();\\n"}
\`\`\`

Select Circular. Try a straight boundary and then a tree. Which regions change when you generate new points?

### How much?

\`\`\`d3
{"width":600,"height":355,"code":"\\nconst width = 600, height = 400;\\nconst colors = ['#3b82f6', '#ef4444', '#0d6e6e', '#f59e0b', '#0ea5e9'];\\nd3.select(container).selectAll('*').remove();\\n\\nconst algorithmInfo = {\\n  linear: { title: 'Linear Regression', desc: d => 'Fits a straight line using least squares. ' + (d === 'linear' ? 'Perfect for linear data.' : d === 'quadratic' ? 'Underfits curved data.' : 'Poor fit for complex patterns.') },\\n  svr: { title: 'Support Vector Regression', desc: d => 'Uses epsilon-insensitive loss with margin (shown as dashed lines). ' + (d === 'linear' ? 'Robust linear fit.' : 'RBF kernel handles non-linear patterns well.') + ' Less sensitive to outliers.' },\\n  polynomial: { title: 'Polynomial Regression', desc: d => 'Uses polynomial features to fit curves. ' + (d === 'quadratic' ? 'Excellent for quadratic patterns.' : d === 'linear' ? 'May slightly overfit linear data.' : 'Good approximation for smooth curves.') },\\n  neural: { title: 'Neural Network Regression', desc: d => 'Learns complex patterns through layers. ' + (d === 'sine' ? 'Excellent for non-linear patterns.' : 'Flexible but may overfit simple data.') }\\n};\\n\\nconst controls = d3.select(container).append('div')\\n  .style('display', 'flex').style('gap', '18px').style('flex-wrap', 'wrap')\\n  .style('align-items', 'flex-end').style('margin-bottom', '14px').style('font-family', 'inherit');\\n\\nfunction addSelect(label, options) {\\n  const grp = controls.append('div').style('display', 'flex').style('flex-direction', 'column').style('gap', '4px');\\n  grp.append('label').text(label).style('font-size', '12px').style('font-weight', '600').style('color', 'inherit');\\n  const sel = grp.append('select').attr('aria-label',label)\\n    .style('padding', '6px 10px').style('border', '1px solid #e7e5e4').style('border-radius', '6px')\\n    .style('font-size', '13px').style('background', '#fff').style('color', '#1c1917');\\n  sel.selectAll('option').data(options).enter().append('option').attr('value', d => d.value).text(d => d.label);\\n  return sel;\\n}\\n\\nconst algoSel = addSelect('Algorithm', [\\n  { value: 'linear', label: 'Linear Regression' },\\n  { value: 'svr', label: 'Support Vector Regression' },\\n  { value: 'polynomial', label: 'Polynomial Regression' },\\n  { value: 'neural', label: 'Neural Network' }\\n]);\\nconst dataSel = addSelect('Dataset', [\\n  { value: 'linear', label: 'Linear' },\\n  { value: 'quadratic', label: 'Quadratic' },\\n  { value: 'sine', label: 'Sine Wave' }\\n]);\\nconst btnGrp = controls.append('div').style('display', 'flex').style('flex-direction', 'column').style('gap', '4px');\\nbtnGrp.append('label').html('&nbsp;').style('font-size', '12px');\\nconst genBtn = btnGrp.append('button').text('Generate new data')\\n  .style('padding', '7px 14px').style('border', 'none').style('border-radius', '6px')\\n  .style('background', '#0d6e6e').style('color', '#fff').style('font-size', '13px').style('cursor', 'pointer').style('font-weight', '600');\\n\\nconst svg = d3.select(container).append('svg').attr('viewBox', '80 70 440 260').attr('width', width).attr('height', 355)\\n  .style('background', '#fafaf9').style('border', '1px solid #e7e5e4').style('border-radius', '8px');\\n\\nconst info = d3.select(container).append('div')\\n  .style('margin-top', '12px').style('padding', '12px 14px')\\n  .style('background', '#fafaf9').style('border-left', '3px solid #0d6e6e').style('border-radius', '6px')\\n  .style('font-size', '13px').style('color', '#1c1917');\\n\\nlet regressionData = [];\\n\\nfunction generate() {\\n  const dataset = dataSel.property('value');\\n  regressionData = [];\\n  for (let i = 0; i < 60; i++) {\\n    const x = Math.random() * 400 + 100;\\n    let y;\\n    if (dataset === 'linear') { y = 0.6 * x + 30 + (Math.random() - 0.5) * 60; }\\n    else if (dataset === 'quadratic') { y = 0.0008 * Math.pow(x - 300, 2) + 120 + (Math.random() - 0.5) * 40; }\\n    else { y = Math.sin(x / 60) * 60 + 200 + (Math.random() - 0.5) * 35; }\\n    y = Math.max(110, Math.min(290, y));\\n    regressionData.push({ x, y });\\n  }\\n}\\n\\nfunction drawRegressionLine(algorithm) {\\n  const dataset = dataSel.property('value');\\n  const line = d3.line().x(d => d.x).y(d => d.y);\\n  let linePoints = [];\\n  if (algorithm === 'linear') {\\n    for (let x = 100; x <= 500; x += 10) {\\n      if (dataset === 'linear') { linePoints.push({ x, y: 0.6 * x + 30 }); }\\n      else if (dataset === 'quadratic') { linePoints.push({ x, y: 0.4 * x + 50 }); }\\n      else { linePoints.push({ x, y: 200 }); }\\n    }\\n    svg.append('path').datum(linePoints).attr('d', line).attr('fill', 'none').attr('stroke', colors[1]).attr('stroke-width', 3);\\n  } else if (algorithm === 'svr') {\\n    const svrLine = d3.line().x(d => d.x).y(d => d.y).curve(d3.curveBasis);\\n    for (let x = 100; x <= 500; x += 8) {\\n      if (dataset === 'linear') { linePoints.push({ x, y: 0.55 * x + 40 }); }\\n      else if (dataset === 'quadratic') { linePoints.push({ x, y: 0.0008 * Math.pow(x - 300, 2) + 125 }); }\\n      else { linePoints.push({ x, y: Math.sin(x / 60) * 55 + 205 }); }\\n    }\\n    svg.append('path').datum(linePoints).attr('d', svrLine).attr('fill', 'none').attr('stroke', colors[1]).attr('stroke-width', 3);\\n    let upperBound = [], lowerBound = [];\\n    const epsilon = 15;\\n    linePoints.forEach(point => { upperBound.push({ x: point.x, y: point.y - epsilon }); lowerBound.push({ x: point.x, y: point.y + epsilon }); });\\n    svg.append('path').datum(upperBound).attr('d', svrLine).attr('fill', 'none').attr('stroke', colors[1]).attr('stroke-width', 1).attr('stroke-dasharray', '3,3').attr('opacity', 0.6);\\n    svg.append('path').datum(lowerBound).attr('d', svrLine).attr('fill', 'none').attr('stroke', colors[1]).attr('stroke-width', 1).attr('stroke-dasharray', '3,3').attr('opacity', 0.6);\\n  } else if (algorithm === 'polynomial') {\\n    const curveLine = d3.line().x(d => d.x).y(d => d.y).curve(d3.curveBasis);\\n    for (let x = 100; x <= 500; x += 8) {\\n      if (dataset === 'linear') { linePoints.push({ x, y: 0.6 * x + 30 + Math.sin(x / 100) * 8 }); }\\n      else if (dataset === 'quadratic') { linePoints.push({ x, y: 0.0008 * Math.pow(x - 300, 2) + 120 }); }\\n      else { linePoints.push({ x, y: Math.sin(x / 60) * 50 + 200 }); }\\n    }\\n    svg.append('path').datum(linePoints).attr('d', curveLine).attr('fill', 'none').attr('stroke', colors[1]).attr('stroke-width', 3);\\n  } else if (algorithm === 'neural') {\\n    const neuralLine = d3.line().x(d => d.x).y(d => d.y).curve(d3.curveBasis);\\n    for (let x = 100; x <= 500; x += 6) {\\n      if (dataset === 'linear') { linePoints.push({ x, y: 0.6 * x + 30 + Math.sin(x / 150) * 5 }); }\\n      else if (dataset === 'quadratic') { linePoints.push({ x, y: 0.0008 * Math.pow(x - 300, 2) + 120 + Math.sin(x / 80) * 3 }); }\\n      else { linePoints.push({ x, y: Math.sin(x / 60) * 60 + 200 }); }\\n    }\\n    svg.append('path').datum(linePoints).attr('d', neuralLine).attr('fill', 'none').attr('stroke', colors[1]).attr('stroke-width', 3);\\n  }\\n}\\n\\nfunction redraw() {\\n  const algorithm = algoSel.property('value');\\n  const dataset = dataSel.property('value');\\n  svg.selectAll('*').remove();\\n  drawRegressionLine(algorithm);\\n  svg.selectAll('circle.dp').data(regressionData).enter().append('circle')\\n    .attr('class', 'dp')\\n    .attr('cx', d => d.x).attr('cy', d => d.y).attr('r', 5)\\n    .attr('fill', colors[0]).attr('stroke', 'white').attr('stroke-width', 2);\\n  const meta = algorithmInfo[algorithm];\\n  info.html('<strong style=\\"color:#0d6e6e\\">' + meta.title + '</strong> &mdash; ' + meta.desc(dataset));\\n}\\n\\nfunction regenerate() { generate(); redraw(); }\\n\\nalgoSel.on('change', redraw);\\ndataSel.on('change', regenerate);\\ngenBtn.on('click', regenerate);\\n\\nregenerate();\\n"}
\`\`\`

Try a line on the sine wave. Look for stretches where the observations stay above the line. A run of errors in the same direction suggests a missing pattern.

### Which points belong together?

\`\`\`d3
{"width":600,"height":335,"code":"\\nconst width = 600, height = 400;\\nconst colors = ['#3b82f6', '#ef4444', '#0ea5e9', '#f59e0b', '#84cc16'];\\nconst treeColor = '#78716c';\\nd3.select(container).selectAll('*').remove();\\n\\nconst algorithmInfo = {\\n  kmeans: { title: 'K-Means Clustering', description: 'Minimizes within-cluster distances to centroids (amber dots). Shows cluster regions and point-to-centroid connections. Assumes spherical clusters.' },\\n  hierarchical: { title: 'Hierarchical Clustering', description: 'Builds a tree structure showing how clusters merge/split. Irregular cluster boundaries reveal nested relationships and natural groupings.' }\\n};\\n\\nconst controls = d3.select(container).append('div')\\n  .style('display', 'flex').style('gap', '18px').style('flex-wrap', 'wrap')\\n  .style('align-items', 'flex-end').style('margin-bottom', '14px').style('font-family', 'inherit');\\n\\nfunction addSelect(label, options, defValue) {\\n  const grp = controls.append('div').style('display', 'flex').style('flex-direction', 'column').style('gap', '4px');\\n  grp.append('label').text(label).style('font-size', '12px').style('font-weight', '600').style('color', 'inherit');\\n  const sel = grp.append('select').attr('aria-label',label)\\n    .style('padding', '6px 10px').style('border', '1px solid #e7e5e4').style('border-radius', '6px')\\n    .style('font-size', '13px').style('background', '#fff').style('color', '#1c1917');\\n  sel.selectAll('option').data(options).enter().append('option').attr('value', d => d.value).text(d => d.label);\\n  if (defValue !== undefined) { sel.property('value', defValue); }\\n  return sel;\\n}\\n\\nconst algoSel = addSelect('Algorithm', [\\n  { value: 'kmeans', label: 'K-Means' },\\n  { value: 'hierarchical', label: 'Hierarchical' }\\n]);\\nconst countSel = addSelect('Clusters', [\\n  { value: '2', label: '2' },\\n  { value: '3', label: '3' },\\n  { value: '4', label: '4' }\\n], '3');\\nconst btnGrp = controls.append('div').style('display', 'flex').style('flex-direction', 'column').style('gap', '4px');\\nbtnGrp.append('label').html('&nbsp;').style('font-size', '12px');\\nconst genBtn = btnGrp.append('button').text('Generate new data')\\n  .style('padding', '7px 14px').style('border', 'none').style('border-radius', '6px')\\n  .style('background', '#0d6e6e').style('color', '#fff').style('font-size', '13px').style('cursor', 'pointer').style('font-weight', '600');\\n\\nconst svg = d3.select(container).append('svg').attr('viewBox', '85 80 430 240').attr('width', width).attr('height', 335)\\n  .style('background', '#fafaf9').style('border', '1px solid #e7e5e4').style('border-radius', '8px');\\n\\nconst info = d3.select(container).append('div')\\n  .style('margin-top', '12px').style('padding', '12px 14px')\\n  .style('background', '#fafaf9').style('border-left', '3px solid #0d6e6e').style('border-radius', '6px')\\n  .style('font-size', '13px').style('color', '#1c1917');\\n\\nlet clusteringData = [];\\n\\nfunction generate() {\\n  const clusterCount = parseInt(countSel.property('value'));\\n  clusteringData = [];\\n  const centers = [];\\n  if (clusterCount === 2) { centers.push({ x: 200, y: 180 }, { x: 400, y: 220 }); }\\n  else if (clusterCount === 3) { centers.push({ x: 180, y: 160 }, { x: 380, y: 170 }, { x: 280, y: 250 }); }\\n  else if (clusterCount === 4) { centers.push({ x: 170, y: 150 }, { x: 350, y: 140 }, { x: 200, y: 250 }, { x: 400, y: 260 }); }\\n  for (let cluster = 0; cluster < clusterCount; cluster++) {\\n    const center = centers[cluster];\\n    const pointsPerCluster = 18 + Math.floor(Math.random() * 8);\\n    for (let i = 0; i < pointsPerCluster; i++) {\\n      const angle = Math.random() * 2 * Math.PI;\\n      const radius = Math.random() * 35 + 15;\\n      const x = center.x + radius * Math.cos(angle) + (Math.random() - 0.5) * 20;\\n      const y = center.y + radius * Math.sin(angle) + (Math.random() - 0.5) * 20;\\n      if (x >= 110 && x <= 490 && y >= 110 && y <= 290) {\\n        clusteringData.push({ x, y, cluster, originalCluster: cluster });\\n      }\\n    }\\n  }\\n}\\n\\nfunction calculateCentroids(data, k) {\\n  let centroids = [];\\n  for (let cluster = 0; cluster < k; cluster++) {\\n    const clusterPoints = data.filter(d => d.cluster === cluster);\\n    if (clusterPoints.length > 0) {\\n      const centerX = clusterPoints.reduce((sum, d) => sum + d.x, 0) / clusterPoints.length;\\n      const centerY = clusterPoints.reduce((sum, d) => sum + d.y, 0) / clusterPoints.length;\\n      centroids.push({ x: centerX, y: centerY, cluster });\\n    }\\n  }\\n  return centroids;\\n}\\n\\nfunction performKMeans(data, k) {\\n  let result = data.map(d => ({ ...d }));\\n  let centroids = [];\\n  if (k === 2) { centroids = [{ x: 200, y: 180 }, { x: 400, y: 220 }]; }\\n  else if (k === 3) { centroids = [{ x: 180, y: 160 }, { x: 380, y: 170 }, { x: 280, y: 250 }]; }\\n  else if (k === 4) { centroids = [{ x: 170, y: 150 }, { x: 350, y: 140 }, { x: 200, y: 250 }, { x: 400, y: 260 }]; }\\n  result.forEach(point => {\\n    let minDist = Infinity, bestCluster = 0;\\n    centroids.forEach((centroid, idx) => {\\n      const dist = Math.sqrt(Math.pow(point.x - centroid.x, 2) + Math.pow(point.y - centroid.y, 2));\\n      if (dist < minDist) { minDist = dist; bestCluster = idx; }\\n    });\\n    point.cluster = bestCluster;\\n  });\\n  return result;\\n}\\n\\nfunction performHierarchical(data, k) {\\n  let result = data.map(d => ({ ...d }));\\n  result.forEach(point => {\\n    if (k === 2) { point.cluster = point.x < 300 ? 0 : 1; }\\n    else if (k === 3) {\\n      if (point.x < 220 && point.y < 200) { point.cluster = 0; }\\n      else if (point.x > 320) { point.cluster = 1; }\\n      else { point.cluster = 2; }\\n    } else if (k === 4) {\\n      if (point.x < 220 && point.y < 200) { point.cluster = 0; }\\n      else if (point.x > 320 && point.y < 200) { point.cluster = 1; }\\n      else if (point.x < 280 && point.y > 220) { point.cluster = 2; }\\n      else { point.cluster = 3; }\\n    }\\n  });\\n  return result;\\n}\\n\\nfunction createRoughHull(points) {\\n  if (points.length < 3) return points;\\n  const minX = Math.min(...points.map(p => p.x));\\n  const maxX = Math.max(...points.map(p => p.x));\\n  const minY = Math.min(...points.map(p => p.y));\\n  const maxY = Math.max(...points.map(p => p.y));\\n  return [\\n    { x: minX - 10, y: minY - 10 },\\n    { x: maxX + 10, y: minY - 10 },\\n    { x: maxX + 10, y: maxY + 10 },\\n    { x: minX - 10, y: maxY + 10 }\\n  ];\\n}\\n\\nfunction drawKMeans(data, clusterCount) {\\n  const centroids = calculateCentroids(data, clusterCount);\\n  centroids.forEach((centroid, idx) => {\\n    const clusterPoints = data.filter(d => d.cluster === idx);\\n    if (clusterPoints.length > 0) {\\n      const avgDistance = clusterPoints.reduce((sum, point) => sum + Math.sqrt(Math.pow(point.x - centroid.x, 2) + Math.pow(point.y - centroid.y, 2)), 0) / clusterPoints.length;\\n      svg.append('circle')\\n        .attr('cx', centroid.x).attr('cy', centroid.y).attr('r', avgDistance * 1.2)\\n        .attr('fill', colors[idx]).attr('stroke', colors[idx]).attr('stroke-width', 2)\\n        .attr('stroke-dasharray', '5,5').attr('opacity', 0.4);\\n    }\\n  });\\n  data.forEach(point => {\\n    const centroid = centroids[point.cluster];\\n    if (centroid) {\\n      svg.append('line')\\n        .attr('x1', point.x).attr('y1', point.y).attr('x2', centroid.x).attr('y2', centroid.y)\\n        .attr('stroke', colors[point.cluster]).attr('stroke-width', 1).attr('opacity', 0.3);\\n    }\\n  });\\n  svg.selectAll('circle.datapoint').data(data).enter().append('circle')\\n    .attr('class', 'datapoint')\\n    .attr('cx', d => d.x).attr('cy', d => d.y).attr('r', 5)\\n    .attr('fill', d => colors[d.cluster]).attr('stroke', 'white').attr('stroke-width', 2);\\n  svg.selectAll('circle.centroid').data(centroids).enter().append('circle')\\n    .attr('class', 'centroid')\\n    .attr('cx', d => d.x).attr('cy', d => d.y).attr('r', 10)\\n    .attr('fill', colors[3]).attr('stroke', '#1c1917').attr('stroke-width', 3);\\n  svg.selectAll('text.centroid-label').data(centroids).enter().append('text')\\n    .attr('class', 'centroid-label')\\n    .attr('x', d => d.x).attr('y', d => d.y + 4).attr('text-anchor', 'middle')\\n    .attr('font-size', '12px').attr('font-weight', 'bold').attr('fill', '#1c1917').text('C');\\n}\\n\\nfunction drawHierarchical(data, clusterCount) {\\n  const centroids = calculateCentroids(data, clusterCount);\\n  for (let cluster = 0; cluster < clusterCount; cluster++) {\\n    const clusterPoints = data.filter(d => d.cluster === cluster);\\n    if (clusterPoints.length > 2) {\\n      const hull = createRoughHull(clusterPoints);\\n      const line = d3.line().x(d => d.x).y(d => d.y).curve(d3.curveCatmullRomClosed);\\n      svg.append('path').datum(hull).attr('d', line)\\n        .attr('fill', colors[cluster]).attr('opacity', 0.2)\\n        .attr('stroke', colors[cluster]).attr('stroke-width', 2).attr('stroke-dasharray', '8,4');\\n    }\\n  }\\n  if (centroids.length > 1) {\\n    const rootX = centroids.reduce((sum, c) => sum + c.x, 0) / centroids.length;\\n    const rootY = centroids.reduce((sum, c) => sum + c.y, 0) / centroids.length;\\n    centroids.forEach((centroid) => {\\n      const midY = rootY + (centroid.y - rootY) * 0.5;\\n      svg.append('line').attr('x1', centroid.x).attr('y1', centroid.y).attr('x2', centroid.x).attr('y2', midY).attr('stroke', treeColor).attr('stroke-width', 3);\\n      svg.append('line').attr('x1', centroid.x).attr('y1', midY).attr('x2', rootX).attr('y2', midY).attr('stroke', treeColor).attr('stroke-width', 3);\\n    });\\n    svg.append('line').attr('x1', rootX).attr('y1', rootY).attr('x2', rootX).attr('y2', rootY + (centroids[0].y - rootY) * 0.5).attr('stroke', treeColor).attr('stroke-width', 3);\\n    svg.append('circle').attr('cx', rootX).attr('cy', rootY).attr('r', 8).attr('fill', treeColor).attr('stroke', 'white').attr('stroke-width', 2);\\n  }\\n  svg.selectAll('circle.datapoint').data(data).enter().append('circle')\\n    .attr('class', 'datapoint')\\n    .attr('cx', d => d.x).attr('cy', d => d.y).attr('r', 5)\\n    .attr('fill', d => colors[d.cluster]).attr('stroke', 'white').attr('stroke-width', 2);\\n  svg.selectAll('circle.cluster-center').data(centroids).enter().append('circle')\\n    .attr('class', 'cluster-center')\\n    .attr('cx', d => d.x).attr('cy', d => d.y).attr('r', 8)\\n    .attr('fill', d => colors[d.cluster]).attr('stroke', '#1c1917').attr('stroke-width', 2);\\n}\\n\\nfunction redraw() {\\n  const algorithm = algoSel.property('value');\\n  const clusterCount = parseInt(countSel.property('value'));\\n  svg.selectAll('*').remove();\\n  if (algorithm === 'kmeans') {\\n    const assigned = performKMeans(clusteringData, clusterCount);\\n    drawKMeans(assigned, clusterCount);\\n  } else {\\n    const assigned = performHierarchical(clusteringData, clusterCount);\\n    drawHierarchical(assigned, clusterCount);\\n  }\\n  const meta = algorithmInfo[algorithm];\\n  info.html('<strong style=\\"color:#0d6e6e\\">' + meta.title + '</strong> &mdash; ' + meta.description);\\n}\\n\\nfunction regenerate() { generate(); redraw(); }\\n\\nalgoSel.on('change', redraw);\\ncountSel.on('change', regenerate);\\ngenBtn.on('click', regenerate);\\n\\nregenerate();\\n"}
\`\`\`

Change the shape of the data. Where would you put two points in the same group? Compare your choice with the clusters on screen.

These pictures illustrate the shapes different methods can produce. Use held-out data to compare trained models.

## Mathematics

\`\`\`learninglab
{
  "kind": "neighbors"
}
\`\`\`

### Read the graph

Suppose ten nearby points vote on a new point’s label. Six choose A. The other four choose B.

Each vote counts for one tenth. A gets 6 ÷ 10 = 0.6 of the votes. A majority vote assigns the new point to A.

### Three questions for the same neighbors

For classification, count the votes for each label. For regression, average the neighbors’ values. If the three closest observations have values 2, 4 and 9, the average is $(2+4+9)/3=5$.

For clustering, a method like k-means assigns each point to the closest center. The mean of each group becomes its new center. Repeat until assignments settle.

### One neighborhood can answer three questions

Three previous deliveries in the neighborhood took 12, 16 and 26 minutes. The promised delivery time is twenty minutes. The labels for being late are 0, 0 and 1.

A vote gives an on-time prediction. Averaging gives eighteen minutes. The fraction late is one third. A majority vote throws away the size of the six-minute delay.

For clustering, hide the delivery times and keep only the input measurements. The groups can suggest delivery zones. You need the hidden times again to check whether those zones explain delays.

## In Practice

### Start with the decision

A store wants to plan deliveries. Predicting whether a parcel will arrive late is classification. Estimating its arrival time is regression. Grouping routes by similar delays is clustering.

### How could the result mislead you?

For rare delays, count missed cases. For arrival times, measure errors in minutes. For clusters, check whether changing the units or the sample changes the groups.

### Choose a baseline before training

Compare a classifier with always predicting the common outcome. Compare a time estimate with the historical median under [absolute error](/topic/loss-functions-article). For zones, check travel distances and driver workload before naming the clusters.

## Implementation

### Use the same input for three tasks

\`\`\`python
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import KMeans

X = [[1], [2], [3], [8], [9], [10]]
point = [[2.5]]
print(KNeighborsClassifier(3).fit(X, ["A","A","B","B","B","B"]).predict(point))
print(KNeighborsRegressor(3).fit(X, [2,4,9,11,12,14]).predict(point))
print(KMeans(2, random_state=0, n_init=10).fit(X).cluster_centers_)
\`\`\`

Find the three nearest inputs by hand. Check their majority label and their average value against the output.

## Test Yourself

\`\`\`quiz
{
  "id": "neighbors-quiz",
  "title": "Check your prediction",
  "description": "Try the calculation before you check the answer.",
  "passingScore": 65,
  "feedbackOnPass": "Try a different setting in the chart.",
  "feedbackOnFail": "Change the slider and check the calculation.",
  "questions": [
    {
      "id": "neighbors-calculation",
      "type": "multiple-choice",
      "question": "Two neighbors change their vote from A to B. What does the model predict now?",
      "options": [
        "A",
        "B",
        "A tie"
      ],
      "correctAnswer": 1,
      "explanation": "Moving two votes subtracts two from A and adds two to B. A ends with four and B with six, giving B the majority."
    },
    {
      "id": "minutes",
      "type": "multiple-choice",
      "question": "Which task predicts the number of minutes late?",
      "options": [
        "Regression",
        "Classification",
        "Clustering"
      ],
      "correctAnswer": 0,
      "explanation": "The answer is a quantity measured in minutes."
    }
  ]
}
\`\`\`

## Summary

Suppose ten nearby points vote on a new point’s label. Six choose A. The other four choose B.

Each vote counts for one tenth. A gets 6 ÷ 10 = 0.6 of the votes. A majority vote assigns the new point to A.

## Glossary

- **Classification**. Choosing a label from a set of options.
- **Regression**. Estimating a numerical value.

## References

[Nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html) · [Clustering](https://scikit-learn.org/stable/modules/clustering.html)

## Related Concepts

Start with [learning from labeled examples](/topic/learning-from-examples-article) or try [K-means](/topic/k-means-article) on unlabeled points. The [comparison playground](/compare) lets you switch between all three tasks.
`;export{t as default};
