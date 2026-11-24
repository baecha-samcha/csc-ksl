#!/usr/bin/env python3
"""KSL 지문자 분류기 학습 — 55차원 특징(k sl-55-v1)용 k-NN.

입력: ksl-convert.py가 만든 특징 JSON (하나 이상, 레포+본인 데이터 합치기 가능)
    python3 ksl-train-features.py ksl-yeseoung.json [ksl-own-features.json ...]
    → ksl-model.json 생성 + 정확도 리포트 출력

방법:
  - 분류기: k-NN (k=3), 유클리드 거리, 55차원 특징 벡터
  - 평가: 파일 기준 분할 — 글자당 파일 3개 중 2개는 학습, 1개는 테스트.
    (같은 영상에서 나온 겹치는 윈도우는 학습/테스트에 같이 들어가면
     정확도가 부풀려지므로, 파일 단위로 나눈다. 본인 데이터는 무작위 분할.)
  - 모델 파일은 학습 샘플만 포함 (글자당 최대 40개로 제한 — 데모 로딩 속도용).
    테스트 정확도는 제한된 모델 그대로 측정한 값이다.
"""

import json
import math
import random
import sys
from collections import Counter, defaultdict

K = 3
SEED = 42
MAX_TRAIN_PER_CHAR = 40
MAX_TEST_PER_CHAR = 20


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def knn_predict(train, vec, k=K):
    scored = sorted(((dist(vec, s["vec"]), s["label"]) for s in train))
    top = scored[:k]
    votes = Counter(label for _, label in top)
    label = votes.most_common(1)[0][0]
    w_total = sum(1.0 / (1.0 + d) for d, _ in top)
    w_label = sum(1.0 / (1.0 + d) for d, l in top if l == label)
    conf = w_label / w_total if w_total > 0 else 0.0
    return label, conf


def main(paths):
    all_samples = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        assert d["feature_kind"] == "ksl-55-v1", f"특징 종류 불일치: {p}"
        all_samples.extend(d["samples"])
        print(f"읽음: {p} — {len(d['samples'])}개 샘플")

    by_char = defaultdict(list)
    for s in all_samples:
        by_char[s["label"]].append(s)

    rng = random.Random(SEED)
    train, test = [], []
    for char, samples in sorted(by_char.items()):
        # 파일별로 묶기 (레포 데이터는 파일=영상 단위, 본인 데이터는 own:태그)
        by_file = defaultdict(list)
        for s in samples:
            by_file[s["source_file"]].append(s)
        files = sorted(by_file)
        if len(files) >= 3:
            test_files = {files[-1]}
            train_files = set(files[:-1])
        else:
            # 파일이 3개 미만이면 무작위 분할 (본인 데이터용)
            rng.shuffle(samples)
            n_test = max(1, len(samples) // 5)
            test.extend(samples[:n_test])
            train.extend(samples[n_test:])
            continue
        for fn in files:
            if fn in test_files:
                test.extend(by_file[fn])
            else:
                train.extend(by_file[fn])
        print(f"  {char}: 학습 파일 {len(train_files)}개, 테스트 파일 1개")

    # 모델용 학습 샘플 제한 (글자당 최대 40개)
    by_char_train = defaultdict(list)
    for s in train:
        by_char_train[s["label"]].append(s)
    model_train = []
    for char, samples in sorted(by_char_train.items()):
        rng.shuffle(samples)
        model_train.extend(samples[:MAX_TRAIN_PER_CHAR])
    rng.shuffle(model_train)

    # 테스트 샘플 제한 (글자당 최대 20개)
    by_char_test = defaultdict(list)
    for s in test:
        by_char_test[s["label"]].append(s)
    model_test = []
    for char, samples in sorted(by_char_test.items()):
        rng.shuffle(samples)
        model_test.extend(samples[:MAX_TEST_PER_CHAR])

    correct = 0
    per_char = defaultdict(lambda: [0, 0])
    for s in model_test:
        pred, _ = knn_predict(model_train, s["vec"])
        ok = pred == s["label"]
        correct += ok
        per_char[s["label"]][0] += ok
        per_char[s["label"]][1] += 1
    acc = correct / len(model_test) if model_test else 0.0
    print(f"\n정확도: {correct}/{len(model_test)} = {acc:.3f} "
          f"(학습 {len(model_train)}개, 테스트 {len(model_test)}개, k={K})")
    worst = sorted(per_char.items(), key=lambda kv: kv[1][0] / max(1, kv[1][1]))
    print("가장 약한 글자 5개:")
    for char, (c, n) in worst[:5]:
        print(f"  {char}: {c}/{n} = {c / n:.2f}")
    print("가장 강한 글자 5개:")
    for char, (c, n) in sorted(per_char.items(), key=lambda kv: -kv[1][0] / max(1, kv[1][1]))[:5]:
        print(f"  {char}: {c}/{n} = {c / n:.2f}")

    model = {"feature_kind": "ksl-55-v1", "feature_dim": 55, "k": K,
             "accuracy": round(acc, 4), "n_train": len(model_train),
             "samples": model_train}
    with open("ksl-model.json", "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False)
    print("\n저장: ksl-model.json "
          f"({len(model_train)}개 학습 샘플, {len(model_train) * 55}개 숫자)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
