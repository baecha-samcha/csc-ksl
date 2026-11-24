#!/usr/bin/env python3
"""KSL 지문자 분류기 학습 — ksl-capture.html이 만든 ksl-data.json을 학습한다.

사용법 (Pi 또는 크롬북 리눅스 터미널, 추가 설치 없음 — 표준 라이브러리만 사용):
    python3 ksl-train.py ksl-data.json            # ksl-model.json 생성 + 정확도 리포트 출력
    python3 ksl-train.py ksl-data.json my-model.json

방법:
  - 입력: 글자별 MediaPipe 손 랜드마크 21개 × (x, y, z)
  - 정규화: 손목(랜드마크 0) 기준 이동 + 손목→중지 MCP(랜드마크 9) 거리로 스케일
    (이 정규화는 ksl-predict.js와 완전히 동일해야 한다 — 데모 앱 추론용)
  - 분류기: k-NN (k=3), 유클리드 거리, 63차원 정규화 벡터
  - 평가: 글자별 20%를 테스트로 떼어 정확도 측정 (글자당 5개 미만이면 전부 학습용)
  - 출력: ksl-model.json (학습 샘플 + 라벨 + 정규화 방식) — 데모 페이지가 그대로 로드한다
"""

import json
import math
import random
import sys
from collections import Counter, defaultdict

K = 3
SEED = 42


def normalize(landmarks):
    """랜드마크 21개 [{x,y,z}, ...] -> 손목 기준·스케일 정규화된 63개 float 리스트."""
    if len(landmarks) != 21:
        return None
    try:
        pts = [(float(p["x"]), float(p["y"]), float(p["z"])) for p in landmarks]
    except (KeyError, TypeError, ValueError):
        return None
    wx, wy, wz = pts[0]
    scale = math.dist(pts[0], pts[9])
    if scale < 1e-6:
        return None
    vec = []
    for x, y, z in pts:
        vec.extend([(x - wx) / scale, (y - wy) / scale, (z - wz) / scale])
    return vec


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def knn_predict(train, vec, k=K):
    """train: [(label, vec), ...] -> (예측 라벨, 상위 3개 [(라벨, 거리)])"""
    scored = sorted(((dist(vec, tv), label) for label, tv in train), key=lambda t: t[0])
    top = scored[:k]
    votes = Counter(label for _, label in top)
    best_count = max(votes.values())
    # 동점이면 가장 가까운 이웃의 라벨
    winners = [label for label, c in votes.items() if c == best_count]
    pred = top[0][1] if len(winners) > 1 else winners[0]
    top3 = []
    seen = set()
    for d, label in scored:
        if label not in seen:
            seen.add(label)
            top3.append((label, round(d, 3)))
        if len(top3) == 3:
            break
    return pred, top3


def main():
    if len(sys.argv) < 2:
        print("사용법: python3 ksl-train.py ksl-data.json [ksl-model.json]")
        sys.exit(1)
    in_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "ksl-model.json"

    with open(in_path, encoding="utf-8") as f:
        raw = json.load(f)
    data = raw.get("data", {})
    chars = raw.get("chars", sorted(data.keys()))

    rng = random.Random(SEED)
    train, test = [], []
    per_char = {}
    for ch in chars:
        samples = data.get(ch, [])
        vecs = []
        for s in samples:
            v = normalize(s)
            if v is not None:
                vecs.append(v)
        per_char[ch] = len(vecs)
        rng.shuffle(vecs)
        n_test = max(1, round(len(vecs) * 0.2)) if len(vecs) >= 5 else 0
        test.extend((ch, v) for v in vecs[:n_test])
        train.extend((ch, v) for v in vecs[n_test:])

    print(f"글자 수: {len(chars)} | 학습 샘플: {len(train)} | 테스트 샘플: {len(test)}")
    thin = {c: n for c, n in per_char.items() if n < 10}
    if thin:
        print(f"주의 — 샘플 10개 미만 글자 (더 찍으면 정확도↑): {thin}")

    # 평가
    correct = 0
    per_char_correct = defaultdict(int)
    per_char_total = defaultdict(int)
    confusions = Counter()
    for label, vec in test:
        pred, _ = knn_predict(train, vec)
        per_char_total[label] += 1
        if pred == label:
            correct += 1
            per_char_correct[label] += 1
        else:
            confusions[(label, pred)] += 1

    acc = correct / len(test) if test else 0.0
    print(f"\n테스트 정확도: {acc:.1%} ({correct}/{len(test)})")
    worst = sorted(
        ((per_char_correct[c] / per_char_total[c], c) for c in per_char_total),
        key=lambda t: t[0],
    )[:5]
    print("가장 약한 글자 5개 (정확도, 글자):")
    for a, c in worst:
        print(f"  {c}: {a:.0%} ({per_char_correct[c]}/{per_char_total[c]})")
    if confusions:
        print("가장 자주 헷갈리는 쌍 5개 (실제 → 예측, 횟수):")
        for (a, b), n in confusions.most_common(5):
            print(f"  {a} → {b}: {n}회")

    # 모델 저장 — 데모 앱이 그대로 로드하는 형식
    model = {
        "version": 1,
        "chars": chars,
        "k": K,
        "normalization": "wrist-relative, scale = dist(landmark0, landmark9)",
        "train_samples": [{"label": label, "vec": [round(v, 4) for v in vec]} for label, vec in train],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False)
    print(f"\n모델 저장 완료: {out_path} ({len(train)}개 학습 샘플)")
    print("데모 페이지에서는 ksl-predict.js로 이 파일을 로드해 추론하면 된다.")


if __name__ == "__main__":
    main()
