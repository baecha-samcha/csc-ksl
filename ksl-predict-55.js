// KSL 지문자 추론 (55차원 특징) — 데모 페이지용
// ksl-convert.py의 features_from_landmarks와 완전히 동일해야 한다.
// 특징: 오른손 랜드마크 21개 (x, y) → 뼈 단위벡터 20개(40값) + 관절 각도 15개(/180)
// ksl-model.json 분류기: forest 또는 ensemble. 이전 k-NN 모델도 지원한다.
//
// 사용법:
//   const model = await fetch("ksl-model.json").then(r => r.json());
//   const result = predict(model, landmarks); // landmarks: HandLandmarker 결과 21개 [{x,y,z}]
//   result.label, result.confidence (0~1), result.top3
//   top3 항목: 최종 모델 {label, score}, 이전 k-NN 모델 {label, dist}

const PARENT = [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19];
const CHILD = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
const ANGLE_A = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18];
const ANGLE_B = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19];

function featuresFromLandmarks(landmarks) {
  if (!landmarks || landmarks.length !== 21) return null;
  const pts = landmarks.map(p => [p.x, p.y]);
  const vecs = [];
  for (let i = 0; i < 20; i++) {
    const dx = pts[CHILD[i]][0] - pts[PARENT[i]][0];
    const dy = pts[CHILD[i]][1] - pts[PARENT[i]][1];
    const n = Math.hypot(dx, dy);
    vecs.push(n < 1e-9 ? [0, 0] : [dx / n, dy / n]);
  }
  const out = [];
  for (const [vx, vy] of vecs) out.push(vx, vy);
  for (let i = 0; i < 15; i++) {
    const [ax, ay] = vecs[ANGLE_A[i]];
    const [bx, by] = vecs[ANGLE_B[i]];
    const dot = Math.max(-1, Math.min(1, ax * bx + ay * by));
    out.push(Math.acos(dot) * 180 / Math.PI / 180);
  }
  return out; // 55차원
}

function dist(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}

function predict(model, landmarks, k) {
  const vec = featuresFromLandmarks(landmarks);
  return vec ? predictKslFeatures(model, vec, k) : null;
}

function predictKslFeatures(model, vec, k) {
  if (model.model_type === "forest" || model.model_type === "ensemble") {
    const scores = model.model_type === "forest"
      ? scoreKslForest(model, vec.map(Math.fround), model.labels.length)
      : scoreKslEnsemble(model, vec);
    const top3 = model.labels.map((label, i) => ({ label, score: scores[i] }))
      .sort((a, b) => b.score - a.score)
      .slice(0, 3);
    return { label: top3[0].label, confidence: +top3[0].score.toFixed(3), top3 };
  }
  if (!Array.isArray(model.samples)) return null;
  k = k || model.k || 3;
  const scored = model.samples
    .map(s => ({ label: s.label, d: dist(vec, s.vec) }))
    .sort((a, b) => a.d - b.d)
    .slice(0, k);
  const votes = {};
  let wTotal = 0, wLabel = 0;
  for (const s of scored) {
    const w = 1 / (1 + s.d);
    votes[s.label] = (votes[s.label] || 0) + w;
    wTotal += w;
  }
  let label = null, best = -1;
  for (const [l, w] of Object.entries(votes)) {
    if (w > best) { best = w; label = l; }
  }
  wLabel = votes[label];
  // 글자별 최근접 거리 (top3 표시용)
  const bestByLabel = {};
  for (const s of scored) {
    if (!(s.label in bestByLabel) || s.d < bestByLabel[s.label]) bestByLabel[s.label] = s.d;
  }
  const top3 = Object.entries(bestByLabel)
    .map(([l, d]) => ({ label: l, dist: +d.toFixed(3) }))
    .sort((a, b) => a.dist - b.dist)
    .slice(0, 3);
  return { label, confidence: +(wLabel / wTotal).toFixed(3), top3 };
}

function scoreKslForest(model, input, classCount) {
  const scores = new Array(classCount).fill(0);
  const trees = model.trees ?? decodeKslTrees(model);
  for (const tree of trees) {
    let node = tree[0];
    while (typeof node[0] === 'number') {
      const [feature, threshold, left, right] = node;
      node = tree[input[feature] <= threshold ? left : right];
    }
    for (const [label, probability] of node) scores[label] += probability;
  }
  return scores.map(score => score / trees.length);
}

// Decode once per model. Split nodes store feature, right offset and float32 cutoff.
// Leaves store either one class or sparse float64 probabilities.
const kslDecodedTrees = new WeakMap();
function decodeKslTrees(model) {
  if (kslDecodedTrees.has(model)) return kslDecodedTrees.get(model);
  const bytes = Uint8Array.from(atob(model.tree_bytes), char => char.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  const trees = [];
  let offset = 0;
  while (offset < bytes.length) {
    const length = view.getUint16(offset, true);
    offset += 2;
    const tree = [];
    for (let index = 0; index < length; index++) {
      const tag = bytes[offset++];
      if (tag < 64) {
        const right = index + view.getUint16(offset, true);
        const cutoff = view.getFloat32(offset + 2, true);
        offset += 6;
        tree.push([tag, cutoff, index + 1, right]);
      } else if (tag < 128) {
        tree.push([[tag - 64, 1]]);
      } else {
        const probabilities = [];
        for (let i = 0; i < tag - 128; i++) {
          const label = bytes[offset++];
          probabilities.push([label, view.getFloat64(offset, true)]);
          offset += 8;
        }
        tree.push(probabilities);
      }
    }
    trees.push(tree);
  }
  kslDecodedTrees.set(model, trees);
  return trees;
}

function scoreKslEnsemble(model, vec) {
  const input = vec.map(Math.fround);
  const totals = model.labels.map(() => 0);
  for (const member of model.components) {
    const scores = member.model_type === "forest"
      ? scoreKslForest(member, input, totals.length)
      : scoreKslSvm(member, vec, totals.length);
    for (let i = 0; i < scores.length; i++) totals[i] += scores[i];
  }
  return totals.map(score => score / model.components.length);
}

function scoreKslSvm(model, vec, classCount) {
  const kernels = model.support.map(support => {
    let squared = 0;
    for (let i = 0; i < vec.length; i++) {
      const delta = vec[i] - support[i];
      squared += delta * delta;
    }
    return Math.exp(-model.gamma * squared);
  });
  const starts = [0];
  for (const count of model.counts) starts.push(starts.at(-1) + count);
  const q = Array.from({ length: classCount }, () => new Float64Array(classCount));
  let pair = 0;
  for (let i = 0; i < classCount; i++) {
    for (let j = i + 1; j < classCount; j++) {
      let margin = 0;
      // libsvm stores the pair's coefficients in rows j-1 and i, respectively.
      for (let s = starts[i]; s < starts[i + 1]; s++) {
        margin += model.dual[j - 1][s] * kernels[s];
      }
      for (let s = starts[j]; s < starts[j + 1]; s++) {
        margin += model.dual[i][s] * kernels[s];
      }
      const logit = (margin + model.bias[pair]) * model.prob_a[pair] + model.prob_b[pair];
      pair++;
      const sigmoid = 1 / (1 + Math.exp(logit));
      const p = Math.min(1 - 1e-7, Math.max(1e-7, sigmoid));
      const reverse = 1 - p;
      q[i][i] += reverse * reverse;
      q[j][j] += p * p;
      q[i][j] = q[j][i] = -p * reverse;
    }
  }
  return coupleKslProbabilities(q);
}

// Method 2 by Wu, Lin and Weng, used by libsvm to combine pairwise probabilities.
function coupleKslProbabilities(q) {
  const count = q.length;
  const p = new Float64Array(count).fill(1 / count);
  const qp = new Float64Array(count);
  for (let iteration = 0; iteration < Math.max(100, count); iteration++) {
    let pqp = 0;
    for (let i = 0; i < count; i++) {
      qp[i] = 0;
      for (let j = 0; j < count; j++) qp[i] += q[i][j] * p[j];
      pqp += p[i] * qp[i];
    }
    if (qp.every(value => Math.abs(value - pqp) < 0.005 / count)) break;
    for (let i = 0; i < count; i++) {
      const delta = (pqp - qp[i]) / q[i][i];
      const scale = 1 + delta;
      p[i] += delta;
      pqp = (pqp + delta * (delta * q[i][i] + 2 * qp[i])) / scale / scale;
      for (let j = 0; j < count; j++) {
        qp[j] = (qp[j] + delta * q[i][j]) / scale;
        p[j] /= scale;
      }
    }
  }
  return p;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { featuresFromLandmarks, predict, predictKslFeatures };
}
