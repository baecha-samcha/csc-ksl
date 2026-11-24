// KSL 지문자 추론 — 데모 페이지용 (ksl-train.py와 정규화 방식이 완전히 동일해야 함)
// 사용법:
//   const model = await fetch("ksl-model.json").then(r => r.json());
//   const result = predict(model, landmarks); // landmarks: MediaPipe detectForVideo 결과 21개 [{x,y,z}]
//   result.label, result.confidence (0~1), result.top3 [{label, dist}]

function normalize(landmarks) {
  if (!landmarks || landmarks.length !== 21) return null;
  const w = landmarks[0];
  const mcp = landmarks[9];
  const scale = Math.hypot(mcp.x - w.x, mcp.y - w.y, mcp.z - w.z);
  if (scale < 1e-6) return null;
  const vec = [];
  for (const p of landmarks) {
    vec.push((p.x - w.x) / scale, (p.y - w.y) / scale, (p.z - w.z) / scale);
  }
  return vec;
}

function dist(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}

// model: ksl-train.py가 만든 ksl-model.json 내용
function predict(model, landmarks, k) {
  const vec = normalize(landmarks);
  if (!vec) return null;
  k = k || model.k || 3;
  const scored = model.train_samples
    .map(s => ({ label: s.label, d: dist(vec, s.vec) }))
    .sort((a, b) => a.d - b.d);
  const top = scored.slice(0, k);
  const votes = {};
  for (const t of top) votes[t.label] = (votes[t.label] || 0) + 1;
  const bestCount = Math.max(...Object.values(votes));
  const winners = Object.keys(votes).filter(l => votes[l] === bestCount);
  const label = winners.length > 1 ? top[0].label : winners[0];
  const top3 = [];
  const seen = new Set();
  for (const s of scored) {
    if (!seen.has(s.label)) {
      seen.add(s.label);
      top3.push({ label: s.label, dist: +s.d.toFixed(3) });
    }
    if (top3.length === 3) break;
  }
  return { label, confidence: bestCount / k, top3 };
}

// 브라우저 전역 + Node 테스트용 export
if (typeof window !== "undefined") {
  window.kslPredict = predict;
  window.kslNormalize = normalize;
}
if (typeof module !== "undefined" && module.exports) {
  module.exports = { predict, normalize };
}
