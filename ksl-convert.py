#!/usr/bin/env python3
"""KSL 지문자 특징 변환 — 레포(.npy) 데이터와 본인 수집 데이터(ksl-data.json)를
하나의 55차원 특징 공간으로 통일한다.

특징 정의 (yeseoung/i_can_see_your_voice 의 Vector_Normalization과 동일):
  - 오른손 랜드마크 21개 (x, y)만 사용 (z 미사용)
  - 손가락 뼈 벡터 20개 → 단위벡터화 → 40개 값 (-1..1)
  - 인접 뼈 벡터 사이 각도 15개 → 도(degree) → /180 으로 0..1 정규화
  - 총 55차원. 각도 스케일(/180)은 학습·추론 양쪽에서 동일해야 한다.

사용법 (표준 라이브러리만 사용, 설치 불필요):
    python3 ksl-convert.py yeseoung <seq_*.npy 폴더> <출력.json>
        # 레포 데이터: (N, 10, 56) 시퀀스를 프레임 평균 내서 샘플 1개로
    python3 ksl-convert.py own <ksl-data.json> <출력.json>
        # 본인 수집 데이터: 21개 랜드마크(x,y,z) → 같은 55차원 특징으로

출력 JSON 스키마:
    {"feature_kind": "ksl-55-v1", "feature_dim": 55,
     "feature_spec": "...", "actions": [...],
     "samples": [{"label": "ㄱ", "source_file": "...", "vec": [55 floats]}]}
"""

import ast
import json
import math
import os
import struct
import sys

FEATURE_KIND = "ksl-55-v1"
FEATURE_DIM = 55
FEATURE_SPEC = (
    "first 40: 20 unit bone vectors (x,y) from MediaPipe 21 hand landmarks; "
    "next 15: 15 joint angles in degrees / 180; right hand only, z unused; "
    "method = Vector_Normalization from yeseoung/i_can_see_your_voice"
)

# yeseoung 레포의 actions 순서 (라벨 인덱스 매핑용, ㅆ 없음)
ACTIONS = ['ㄱ', 'ㄴ', 'ㄷ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅅ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
           'ㅏ', 'ㅑ', 'ㅓ', 'ㅕ', 'ㅗ', 'ㅛ', 'ㅜ', 'ㅠ', 'ㅡ', 'ㅣ',
           'ㅐ', 'ㅒ', 'ㅔ', 'ㅖ', 'ㅢ', 'ㅚ', 'ㅟ']

# Vector_Normalization과 동일한 인덱스
PARENT = [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
CHILD = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
ANGLE_A = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18]
ANGLE_B = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]


def features_from_landmarks(landmarks):
    """21개 랜드마크 [{x,y,z}, ...] -> 55차원 특징 벡터.
    ksl-predict-55.js의 featuresFromLandmarks와 완전히 동일해야 한다."""
    if len(landmarks) != 21:
        return None
    pts = [(float(p["x"]), float(p["y"])) for p in landmarks]
    vecs = []
    for pi, ci in zip(PARENT, CHILD):
        dx = pts[ci][0] - pts[pi][0]
        dy = pts[ci][1] - pts[pi][1]
        n = math.hypot(dx, dy)
        if n < 1e-9:
            vecs.append((0.0, 0.0))
        else:
            vecs.append((dx / n, dy / n))
    out = []
    for vx, vy in vecs:
        out.extend([vx, vy])
    for ai, bi in zip(ANGLE_A, ANGLE_B):
        ax, ay = vecs[ai]
        bx, by = vecs[bi]
        dot = max(-1.0, min(1.0, ax * bx + ay * by))
        out.append(math.degrees(math.acos(dot)) / 180.0)
    return out


def load_npy(path):
    """순수 표준 라이브러리 .npy 리더. (N, T, 56) float64 배열을 중첩 리스트로 반환."""
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"not a .npy file: {path}")
        ver = f.read(2)
        if ver == b"\x01\x00":
            hlen = struct.unpack("<H", f.read(2))[0]
        else:
            hlen = struct.unpack("<I", f.read(4))[0]
        header = ast.literal_eval(f.read(hlen).decode("latin1").strip())
        descr = header["descr"]
        fortran = header["fortran_order"]
        shape = tuple(header["shape"])
        raw = f.read()
    fmt = {"<f8": "d", "<f4": "f", "<i8": "q", "<i4": "i", "|u1": "B"}.get(descr)
    if fmt is None:
        raise ValueError(f"unsupported dtype {descr} in {path}")
    if fortran:
        raise ValueError(f"fortran-order .npy not supported: {path}")
    size = struct.calcsize(fmt)
    n = 1
    for s in shape:
        n *= s
    flat = list(struct.unpack("<%d%s" % (n, fmt), raw[: n * size]))

    def nest(vals, shp):
        if len(shp) == 1:
            return vals[: shp[0]]
        step = 1
        for s in shp[1:]:
            step *= s
        return [nest(vals[i * step:(i + 1) * step], shp[1:]) for i in range(shp[0])]

    return nest(flat, shape)


def convert_yeseoung(folder, out_path):
    files = sorted(f for f in os.listdir(folder)
                   if f.startswith("seq_") and f.endswith(".npy"))
    if not files:
        raise SystemExit(f".npy 파일이 없음: {folder}")
    samples = []
    per_char = {}
    for fname in files:
        char = fname.split("_")[1]
        if char not in ACTIONS:
            print(f"경고: 알 수 없는 글자 {char} ({fname}) — 건너뜀")
            continue
        arr = load_npy(os.path.join(folder, fname))  # (N, T, 56)
        for seq in arr:
            label_idx = seq[0][55]
            if int(round(label_idx)) != ACTIONS.index(char):
                print(f"경고: 라벨 불일치 {fname} (파일 글자 {char}, 내부 라벨 {label_idx})")
            # 프레임 평균 → 55차원 (각도는 도 단위이므로 /180)
            vec = []
            for d in range(55):
                vals = [frame[d] for frame in seq]
                m = sum(vals) / len(vals)
                if d >= 40:
                    m = m / 180.0
                vec.append(round(m, 4))
            samples.append({"label": char, "source_file": fname, "vec": vec})
            per_char[char] = per_char.get(char, 0) + 1
    result = {"feature_kind": FEATURE_KIND, "feature_dim": FEATURE_DIM,
              "feature_spec": FEATURE_SPEC, "actions": ACTIONS,
              "samples": samples}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(f"변환 완료: {len(samples)}개 샘플, {len(per_char)}자")
    for c in ACTIONS:
        if c in per_char:
            print(f"  {c}: {per_char[c]}개")
    print(f"저장: {out_path}")


def convert_own(data_path, out_path):
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    samples = []
    per_char = {}
    raw = data.get("data", {})
    for char, seqs in raw.items():
        for i, lm in enumerate(seqs):
            vec = features_from_landmarks(lm)
            if vec is None:
                print(f"경고: {char} #{i} — 랜드마크 21개가 아님, 건너뜀")
                continue
            samples.append({"label": char, "source_file": f"own:{char}#{i}",
                            "vec": [round(v, 4) for v in vec]})
            per_char[char] = per_char.get(char, 0) + 1
    result = {"feature_kind": FEATURE_KIND, "feature_dim": FEATURE_DIM,
              "feature_spec": FEATURE_SPEC, "actions": ACTIONS,
              "samples": samples}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(f"변환 완료: {len(samples)}개 샘플, {len(per_char)}자")
    for c in sorted(per_char):
        print(f"  {c}: {per_char[c]}개")
    print(f"저장: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("yeseoung", "own"):
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "yeseoung":
        convert_yeseoung(sys.argv[2], sys.argv[3])
    else:
        convert_own(sys.argv[2], sys.argv[3])
