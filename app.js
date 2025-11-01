const seqLen = 10;
const predictSteps = 20;

function linspace(start, end, num) {
  const arr = [];
  const step = (end - start) / (num - 1);
  for (let i = 0; i < num; i++) arr.push(start + step * i);
  return arr;
}

function generateSynthetic(timeSteps = 200) {
  const x = linspace(0, 20, timeSteps);
  const flow = x.map((v, i) => Math.sin(v) * 50 + 100 + randn() * 5);
  return flow;
}

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function minMaxFitTransform(arr) {
  const min = Math.min(...arr);
  const max = Math.max(...arr);
  const scaled = arr.map(v => (v - min) / (max - min));
  return { scaled, min, max };
}

function minMaxTransform(arr, min, max) {
  return arr.map(v => (v - min) / (max - min));
}

function minMaxInverse(arr, min, max) {
  return arr.map(v => v * (max - min) + min);
}

function createSequences(series, sl = seqLen) {
  const X = []; const y = [];
  for (let i = 0; i < series.length - sl; i++) {
    X.push(series.slice(i, i + sl));
    y.push(series[i + sl]);
  }
  return { X, y };
}

function ridgeFit(X, y, alpha = 1e-3) {
  const n = X.length; const p = X[0].length;
  const XtX = Array.from({ length: p }, () => Array(p).fill(0));
  const Xty = Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    const xi = X[i]; const yi = y[i];
    for (let a = 0; a < p; a++) {
      Xty[a] += xi[a] * yi;
      for (let b = 0; b < p; b++) XtX[a][b] += xi[a] * xi[b];
    }
  }
  for (let d = 0; d < p; d++) XtX[d][d] += alpha;
  const w = solveSymmetric(XtX, Xty);
  return { w };
}

function solveSymmetric(A, b) {
  const n = A.length;
  const L = Array.from({ length: n }, () => Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i][j];
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      if (i === j) L[i][j] = Math.sqrt(Math.max(sum, 1e-12)); else L[i][j] = sum / L[j][j];
    }
  }
  const y = Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i][k] * y[k];
    y[i] = s / L[i][i];
  }
  const x = Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k];
    x[i] = s / L[i][i];
  }
  return x;
}

function predictLin(model, x) {
  let s = 0;
  for (let i = 0; i < model.w.length; i++) s += model.w[i] * x[i];
  return s;
}

function mae(yTrue, yPred) {
  let s = 0; const n = yTrue.length;
  for (let i = 0; i < n; i++) s += Math.abs(yTrue[i] - yPred[i]);
  return s / n;
}

function rmse(yTrue, yPred) {
  let s = 0; const n = yTrue.length;
  for (let i = 0; i < n; i++) { const d = yTrue[i] - yPred[i]; s += d * d; }
  return Math.sqrt(s / n);
}

function optimizeTimings(points) {
  const edges = [
    { u: 'A', v: 'B', traffic: points[0] },
    { u: 'A', v: 'C', traffic: points[1] },
    { u: 'B', v: 'C', traffic: points[2] },
  ];
  return edges.map(e => ({
    ...e,
    optimized_time: Math.max(10, 100 - Math.floor(e.traffic / 2))
  }));
}

let chart;

function renderChart(ctx, hist, preds) {
  const labelsHist = Array.from({ length: hist.length }, (_, i) => i);
  const labelsPred = Array.from({ length: preds.length }, (_, i) => hist.length - 1 + i);
  const data = {
    labels: [...labelsHist, ...labelsPred],
    datasets: [
      { label: 'Actual Flow', data: [...hist, ...Array(preds.length).fill(null)], borderColor: '#4FC3F7', tension: 0.2, pointRadius: 0 },
      { label: 'Predicted Flow', data: [...Array(hist.length - 1).fill(null), hist[hist.length - 1], ...preds], borderColor: '#F48FB1', borderDash: [5, 5], tension: 0.2, pointRadius: 0 },
    ],
  };
  if (chart) chart.destroy();
  chart = new Chart(ctx, {
    type: 'line',
    data,
    options: {
      responsive: true,
      plugins: { legend: { labels: { color: '#c9d3e7' } } },
      scales: {
        x: { ticks: { color: '#9fb0ce' }, grid: { color: 'rgba(255,255,255,0.06)' } },
        y: { ticks: { color: '#9fb0ce' }, grid: { color: 'rgba(255,255,255,0.06)' } },
      },
    },
  });
}

function run() {
  const ab = parseInt(document.getElementById('ab').value || '0', 10);
  const ac = parseInt(document.getElementById('ac').value || '0', 10);
  const bc = parseInt(document.getElementById('bc').value || '0', 10);
  const points = [ab, ac, bc];

  const flows = generateSynthetic(200).map(v => Number(v));
  const meanFlow = flows.reduce((a, b) => a + b, 0) / flows.length;
  const refSum = 260.0;
  const sumPoints = points[0] + points[1] + points[2];
  const factor = sumPoints / refSum;
  const lastFlow = Math.max(0.0, meanFlow * factor);
  const flowsAdj = [...flows, lastFlow];

  const f = minMaxFitTransform(flowsAdj);
  const scaled = f.scaled;
  const seq = createSequences(scaled, seqLen);
  const X = seq.X; const y = seq.y;

  const model = ridgeFit(X, y, 1e-2);

  const predsTrainScaled = X.map(x => predictLin(model, x));
  const predsTrain = minMaxInverse(predsTrainScaled, f.min, f.max);
  const yTrue = flowsAdj.slice(seqLen);
  const MAE = mae(yTrue, predsTrain).toFixed(2);
  const RMSE = rmse(yTrue, predsTrain).toFixed(2);

  const history = scaled.slice(-seqLen);
  const futureScaled = [];
  let histArr = history.slice();
  for (let i = 0; i < predictSteps; i++) {
    const next = predictLin(model, histArr.slice(-seqLen));
    futureScaled.push(next);
    histArr.push(next);
  }
  const future = minMaxInverse(futureScaled, f.min, f.max);

  const predList = document.getElementById('predictions');
  predList.innerHTML = '';
  future.slice(0, 20).forEach((v, i) => {
    const li = document.createElement('li');
    li.textContent = `t+${String(i + 1).padStart(3, ' ')}: ${v.toFixed(2)} vehicles`;
    predList.appendChild(li);
  });

  const timings = optimizeTimings(points);
  const timingsDiv = document.getElementById('timings');
  timingsDiv.innerHTML = '';
  timings.forEach(t => {
    const d = document.createElement('div');
    d.className = 'timing-item';
    const h = document.createElement('h3');
    h.textContent = `Road ${t.u}→${t.v}`;
    const p1 = document.createElement('p');
    p1.textContent = `Traffic = ${t.traffic}`;
    const p2 = document.createElement('p');
    p2.textContent = `Optimized Green Time = ${t.optimized_time} sec`;
    d.appendChild(h); d.appendChild(p1); d.appendChild(p2);
    timingsDiv.appendChild(d);
  });

  const metrics = document.getElementById('metrics');
  metrics.textContent = `MAE = ${MAE}, RMSE = ${RMSE}`;

  const ctx = document.getElementById('flowChart').getContext('2d');
  renderChart(ctx, flowsAdj, future);
}

document.getElementById('runBtn').addEventListener('click', run);
window.addEventListener('DOMContentLoaded', run);
