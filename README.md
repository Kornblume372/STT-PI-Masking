# 한국어 상담 통화 전사문의 개인정보 가리기

한국어 상담 통화 전사문에서 개인정보를 가리는 필터입니다. 음성 인식(STT) 다음, 전사문을 저장하기 전 단계에 둡니다. 전사문을 받아 이름, 주소, 이메일 주소, 생년월일, 긴 번호(전화번호, 계좌번호, 카드번호, 주민번호 등)를 가림 문자로 바꾼 같은 글을 돌려줍니다. 음성 인식 모델이 숫자를 한글 읽기로 적은 경우(예: "공일공 …")나 번호를 여러 조각으로 나눠 적은 경우도 잡습니다.

저장소는 세 부분으로 나뉩니다.

| 폴더 | 내용 |
|---|---|
| `1_data_analysis/` | 발표 자료의 분석에 쓴 코드와 요약 표 |
| `2_filter/` | 필터 본체. 실행에 필요한 파일은 `mask_transcript.py` 하나입니다 |
| `3_others/` | 시연 페이지와 필터 상세 설명서 |

## 필터 쓰기

```python
import sys
sys.path.insert(0, "2_filter")
from mask_transcript import mask_transcript

text = "네 저는 홍길동이고요 생년월일은 1990년 5월 3일입니다"
print(mask_transcript(text))
```

- 한 줄이 발화 하나입니다. 가린 글자는 한 글자마다 `■` 하나로 바뀌므로 위치와 길이가 그대로입니다.
- 인자: `mask_char`(기본 `"■"`), `use_ner`(기본 `True`. `False`면 NER 모델 없이 규칙만 씁니다), `version`(기본 `"improved"`).
- `version="slides"`는 발표 자료에 결과가 실린 버전입니다. `"improved"`는 여기에 `mask_transcript.IMPROVEMENTS`에 적힌 변경을 더한 버전이고, 그 결과는 `3_others/docs/README.md`에 있습니다.
- `find_pii_spans(text)`는 가릴 구간을 `(start, end, category)`로 돌려줍니다. category는 NAME, ADDRESS, EMAIL, DATE, NUMBER 중 하나입니다.
- 명령줄: `python 2_filter/mask_transcript.py transcript.txt`. 선택 인자는 `--no-ner`, `--version slides`, `--mask-char "*"`입니다.

### 실행 요건

Python 3.11 이상이 필요합니다. 규칙 부분은 표준 라이브러리만 씁니다. 필터와 분석 코드에 필요한 패키지와 버전은 `requirements.txt`에 있습니다. NER 단계에는 `torch`와 `transformers`가 필요하고, 처음 실행할 때 Hugging Face에서 모델 `Leo97/KoELECTRA-small-v3-modu-ner`(고정 리비전 `bb9d5626`)를 내려받습니다. 내려받아 둔 모델을 쓰려면 환경 변수 `PII_MASK_NER_MODEL`에 그 폴더를 지정합니다. `use_ner=False`로 쓰면 아무것도 내려받지 않습니다.

## 1. 데이터 분석

| 폴더 | 내용 |
|---|---|
| `1_data_analysis/sampling/` | 데이터셋 라벨 읽기(`s0_load.py`), 글과 한글 숫자 읽기 정규화(`s0_norm.py`), 숫자형 개인정보 찾기(`s0_nums.py`)와 이름 후보 찾기(`s0_cand.py`), 최종 표본과 개인정보 정답 고르기(`s0_final.py`) |
| `1_data_analysis/stt/` | 데이터셋 압축 파일에서 음성 꺼내기(`extract_wavs.py`)와 전사: Whisper small·large-v3(`run_stt_main.py`), Cohere Transcribe 2(`run_stt_cohere.py`) |
| `1_data_analysis/alignment/` | 정답 전사와 음성 인식 결과를 맞대어 개인정보 구간마다 오류 종류를 붙이기(`s2_align.py`), 누출률과 과잉 가림률 요약(`s3_eval.py`) |
| `1_data_analysis/baseline/` | 기본 가림 규칙 R1과 누출 판정(`s3_mask.py`), 한글 숫자 읽기 변환기(`kornum.py`) |
| `1_data_analysis/feature_ranking/` | 놓친 번호의 특징 중요도(`e3_ranking.py`: 로지스틱 회귀, 깊이 3 의사결정나무, XGBoost, 순열 중요도, 통화 단위로 묶은 5-폴드 교차 검증), 보조 함수(`e3_interventions.py`), 통화 ID에 따른 개발·시험 분할(`W5_inventory.py`). `results/feature_ranking.csv`가 발표 자료의 표입니다 |
| `1_data_analysis/frozen_filter/` | 발표 자료에 쓴 필터 버전(`mask_new.py`와 `e2_ner.py`, `e6_numeric.py`, `e6_text.py`)과 기본 규칙 대비 채점(`run_test_once.py`). `results/`에 두 분할의 요약 표가 있습니다 |
| `1_data_analysis/cue_words/` | 단서어(예: 이름 앞의 "이름", "성함")와 번호 형태에 따른 누출 건수를 저장된 판정에서 다시 세는 코드(`e17_test_tables.py`), 단서어 정의와 단서어를 더한 개발용 순위(`e8_ranking.py`). `results/`에 발표 자료의 건수가 있습니다 |
| `1_data_analysis/filter_eval/` | `2_filter/mask_transcript.py`를 개발용(`score_dev.py`, `dev_scores.csv`)과 시험용(`score_test_once.py`, `test_once_scores.csv`)으로 채점한 코드와 결과. 건수만 들어 있습니다 |
| `1_data_analysis/config/` | 발표 자료에 쓴 필터 설정(`frozen_config.json`)과 그 체크섬. `run_test_once.py`가 실행 전에 확인합니다 |

## 3. 기타

브라우저에서 `index.html`(또는 `3_others/demo/demo.html`)을 열고 Space나 Play를 누릅니다. 한 통화의 짧은 발화 세 개를 재생하면서 전사문을 두 칸에 적고, 왼쪽은 기본 규칙으로, 오른쪽은 이 필터로 가립니다. 칸마다 읽을 수 있게 남은 개인정보 수를 셉니다. 자세한 내용은 `3_others/demo/README.md`에 있습니다.

`3_others/docs/README.md`는 필터 상세 설명서(한국어)입니다. 방법과 개발용·시험용 결과가 있고, 경로는 이 저장소 구조를 따릅니다.

## 재현 방법

스크립트는 AI Hub 데이터셋을 읽습니다. 데이터셋은 저장소에 들어 있지 않습니다. 환경 변수 두 개로 데이터 위치를 알려 줍니다.

- `PII_WORK`: 중간 파일(표본 목록, 전사문, 정렬 표)을 두는 작업 폴더.
- `PII_OUT`(선택): 결과 표를 쓸 폴더. 지정하지 않으면 각 스크립트가 자기 폴더에 씁니다.

모든 명령은 저장소 맨 위 폴더에서 `python -I`로 실행합니다(Python 3.11 이상, 패키지는 `requirements.txt`). 각 단계를 돌리기 전에 그 단계가 쓸 출력 폴더를 만들어 둡니다.

1. **표본.** `sampling/s0_load.py <AI Hub folder> $PII_WORK/base.pkl` 다음에 `sampling/s0_nums.py`, `sampling/s0_cand.py`, `sampling/s0_final.py $PII_WORK/stage0`를 실행합니다. 마지막 스크립트가 발화 4,072개를 고르고 `sample_list.csv`, `pii_gold.csv`, `value_dict.csv`를 씁니다.
2. **음성 인식**(CUDA GPU 필요). `stt/extract_wavs.py <AI Hub folder>`, `stt/run_stt_main.py --engines large-v3,small`, `stt/run_stt_cohere.py`. 그다음 `$PII_WORK/stt/stt_results.csv`와 `$PII_WORK/stt_cohere/stt_results.csv`의 행을 파일 하나 `$PII_WORK/tr2/stt/stt_results.csv`(열 `utt, engine, hyp`)로 합칩니다.
3. **정렬과 기본 규칙.**
   `alignment/s2_align.py $PII_WORK/stage0 $PII_WORK/tr2/stt/stt_results.csv $PII_WORK/tr2/stage2/error_events.csv`, 다음에
   `baseline/s3_mask.py $PII_WORK/stage0 $PII_WORK/tr2/stage2/error_events.csv $PII_WORK/tr2/stt/stt_results.csv $PII_WORK/tr2/stage3/leak_table.csv`, 다음에
   `alignment/s3_eval.py $PII_WORK/tr2/stage3/leak_table.csv $PII_WORK/tr2/stage3/summary.csv`.
4. **특징 순위**(개발용 절반만). `feature_ranking/e3_ranking.py`가 `feature_ranking.csv`를 씁니다.
5. **발표 자료에 쓴 필터.** `frozen_filter/e2_ner.py download`로 고정 리비전의 NER 모델을 내려받습니다(또는 그 파일이 있는 폴더를 `PII_MASK_NER_MODEL`에 지정합니다). 그다음 `frozen_filter/run_test_once.py`가 개발용 절반을 채점합니다. `--split test --confirm-test`를 붙이면 시험용 절반을 채점하고 `fixed_test.csv`와 `fixed_test_events.csv`를 씁니다.
6. **`2_filter/`의 필터.** `filter_eval/score_dev.py`가 `dev_scores.csv`를 씁니다. `filter_eval/score_test_once.py --split test --confirm-test`는 5단계의 `fixed_test_events.csv`(`PII_OUT` 안)를 읽고 `test_once_scores.csv`를 씁니다.
7. **단서어와 번호 형태별 건수.** 5단계의 `fixed_test_events.csv`와 `fixed_dev_events.csv`를 `PII_OUT`에 둔 상태에서 `cue_words/e17_test_tables.py`가 `b_bootstrap_rates.csv`와 `a_cue_side_by_side.csv`를 씁니다(신뢰구간과 다른 분류 표도 함께 씁니다). 이 단계는 필터를 돌리지 않습니다.

발표 자료 수치의 출처(시험용 절반, Transcribe 2):

| 슬라이드 | 수치 | 표 |
|---|---|---|
| 4 | 개인정보 1,827건, 음성 인식 모델 3개 | `filter_eval/test_once_scores.csv` (`events`, `engine`) |
| 4 | 발화 4,072개 | `sampling/s0_final.py`가 쓰는 `$PII_WORK/stage0/sample_list.csv` |
| 4 | 분류기 3개 | `feature_ranking/results/feature_ranking.csv` |
| 5 | 기본 규칙이 놓친 277건: 번호 142, 이름 102, 주소 29, 이메일 4. 한글로 적힌 번호 133건. 4조각 이상으로 나뉜 번호 23건 중 5건 | `test_once_scores.csv`, 행 `R1` |
| 5 | 한글로 적힌 번호 208건 중 133건, 숫자로 적힌 번호 570건 중 9건, 한 조각 363건 중 2건, 4조각 이상 23건 중 5건 | `cue_words/results/b_bootstrap_rates.csv`, method `R1`, subset `number_hangul_or_mixed`, `number_digits_only`, `digits_only_1_chunk`, `digits_only_4plus_chunks` |
| 5 | 단서어가 없는 이름 234건 중 78건, 맞는 단서어가 있는 이름 452건 중 24건 | `b_bootstrap_rates.csv`, method `R1`, subset `name_cue_matched_no`, `name_cue_matched_yes` |
| 7 | 단서어가 없는 이름 78 → 15, 있는 이름 24 → 5. 4조각 이상 5 → 0 | `b_bootstrap_rates.csv`, method `R1`과 `FINAL` |
| 7 | 277 → 29. 133 → 3. 5 → 0. 이름·주소·이메일 135 → 24 | `test_once_scores.csv`, 행 `R1`과 `slides` |

엔진별로 같은 건수가 `cue_words/results/a_cue_side_by_side.csv`에 있습니다. 슬라이드의 백분율은 이 건수를 나눈 값입니다.

## 데이터

실험에는 AI Hub 상담 음성 데이터셋(https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=100)을 썼습니다. 이 데이터셋은 한국지능정보사회진흥원(NIA) 사업으로 구축됐습니다. 시연에는 이 데이터셋의 짧은 음성 세 개(합계 11.7초)와 그 전사문이 설명용으로 들어 있습니다. 데이터셋 자체는 이 저장소에서 다시 배포하지 않으니 AI Hub에서 내려받습니다. 데이터 속 이름, 주소, 번호는 가상의 정보입니다.

## 글꼴 라이선스

시연 페이지는 Pretendard 글꼴을 씁니다. 라이선스는 SIL Open Font License 1.1이고, `3_others/demo/fonts/OFL.txt`에 있습니다.
