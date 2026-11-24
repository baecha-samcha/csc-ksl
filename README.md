# 손글 · 한국수어 지문자

CSC Winter Sparkathon 출품작입니다. 웹캠으로 한국수어의 정적 지문자 31자를 인식하고, 자모를 한글로 조합하거나 단어를 따라 하며 연습할 수 있습니다. 동작이 필요한 ㅆ은 범위에서 제외했습니다.

## 사용법

저장소 루트에서 아래 명령을 실행한 뒤 `http://localhost:8000`을 엽니다. **카메라 켜기**를 누르고 권한을 허용하세요.

```sh
python3 -m http.server 8000 --bind localhost --directory ksl-demo
```

- **인식**에서는 손모양을 잠깐 유지하면 자모가 입력됩니다. 같은 글자를 연속으로 입력하려면 손을 잠시 화면 밖으로 내렸다가 다시 보여 주세요.
- **학습**에서는 단어에 표시된 자모를 순서대로 따라 하면 모델이 한 글자씩 채점합니다.

카메라 영상은 브라우저에서 처리합니다. MediaPipe를 불러오는 데 인터넷 연결이 필요합니다. Cloudflare Pages에서는 `ksl-demo`를 빌드 출력 디렉터리로 지정하면 됩니다. 별도의 빌드나 백엔드는 필요 없습니다.

## 데이터와 모델

55차원 특징을 사용하는 랜덤 포레스트·RBF SVM·엑스트라 트리 앙상블입니다. 파일 단위로 분리한 13,982개 표본에서 정확도는 87.95%였습니다. [평가 리포트](ksl-accuracy-report.md)에 모델 비교와 글자별 결과를 정리했습니다.

- 학습 데이터는 [AI Hub 수어영상](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&dataSetSn=103&topMenu=100)과 [yeseoung/i_can_see_your_voice](https://github.com/yeseoung/i_can_see_your_voice)에서 가져왔습니다.
- [변환 스크립트](ksl-convert.py)와 [k-NN 기준선 학습 스크립트](ksl-train-features.py)를 포함했습니다. 데모는 폴더에 포함된 [앙상블 모델](ksl-demo/ksl-model.json)을 사용합니다. 전체 학습용 데이터는 원본 출처에서 확인할 수 있습니다.
