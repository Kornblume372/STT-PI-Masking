# 통화 전사 개인정보 마스킹 함수

STT가 만든 한국어 통화 전사문에서 개인정보를 가린다. STT 뒤, 저장 앞에 둔다. 전사 텍스트만 읽고, 가린 텍스트를 돌려준다.

| 파일 | 내용 |
|---|---|
| `2_filter/mask_transcript.py` | 함수. 이 파일 하나로 동작한다 |
| `1_data_analysis/filter_eval/score_dev.py`, `1_data_analysis/filter_eval/dev_scores.csv` | 개발용 자료 채점 코드와 결과 |
| `1_data_analysis/filter_eval/score_test_once.py`, `1_data_analysis/filter_eval/test_once_scores.csv` | 시험용 자료 채점 코드와 결과 |

## 사용법

```python
from mask_transcript import mask_transcript

text = "네 저는 홍길동이고요 생년월일은 1990년 5월 3일입니다\n계좌번호는 칠팔구 다시 육오사삼 다시 사십이요"
print(mask_transcript(text))
# 네 저는 ■■■이고요 생년월일은 ■■■■■■■■■■■입니다
# 계좌번호는 ■■■■■■■■■■■■■■■■■■요
```

한 줄을 한 발화로 본다. 가린 글자 수만큼 `■`를 넣으므로 글자 위치와 길이는 바뀌지 않는다. 위 예문은 지어낸 문장이다.

| 인자 | 기본값 | 뜻 |
|---|---|---|
| `text` | | 전사문. 발화마다 줄을 바꾼다 |
| `mask_char` | `"■"` | 가릴 때 쓰는 글자 하나 |
| `use_ner` | `True` | `False`면 NER 모델 없이 규칙만 쓴다 |
| `version` | `"improved"` | `"slides"`면 발표 자료의 수치를 낸 버전으로 동작한다 |

`find_pii_spans(text)`는 가릴 구간을 `(시작, 끝, 종류)`로 돌려준다. 종류는 NAME, ADDRESS, EMAIL, DATE, NUMBER다.

명령줄에서는 이렇게 쓴다.

```powershell
python 2_filter/mask_transcript.py transcript.txt
```

`--no-ner`, `--version slides`, `--mask-char "*"`를 붙일 수 있다.

## 설치

Python 3.11 이상. 규칙은 표준 라이브러리만 쓴다. 이름과 지명을 찾는 단계는 `torch`와 `transformers`가 필요하고, 처음 실행할 때 Hugging Face에서 `Leo97/KoELECTRA-small-v3-modu-ner`(고정 revision `bb9d5626`)를 내려받는다. 내려받은 폴더를 직접 쓰려면 환경 변수 `PII_MASK_NER_MODEL`에 그 경로를 넣는다. 모델 사용 조건은 모델 페이지에서 확인한다.

## 가리는 방법

실험에서 본 네 가지 특징에 규칙이 하나씩 대응한다.

| 특징 | 처리 |
|---|---|
| 번호가 한글로 적힘 ("공일공") | 숫자 읽기가 네 개 이상 이어지면 숫자로 바꾸지 않고 그 자리를 가린다 |
| 번호가 여러 덩어리로 쪼개짐 ("010, 1234, 5678") | 덩어리를 이어 붙인 뒤 번호 패턴을 적용한다 |
| 단서 말 없이 나오는 이름 | 한국어 NER 모델이 찾은 사람과 장소를 더한다 |
| 이름, 주소, 이메일 | 자기소개 꼴 확인, 주소 사슬, 말로 불러 준 이메일 규칙을 따로 둔다 |

금액, 기간, 퍼센트 같은 수량은 가리지 않는다.

## 두 버전

`version="slides"`는 발표 자료의 수치를 낸 필터(`1_data_analysis/frozen_filter/mask_new.py`)와 같은 글자를 가린다. 발표 자료의 수치(시험용, Transcribe 2, 1,827건 중 누출 277 → 29)는 이 버전의 결과다. 사건별 원본 결과는 사건 ID에 개인정보 값의 해시가 들어 있어 이 저장소에 넣지 않았다. `score_test_once.py`는 실행할 때 두 결과가 사건마다 같은지 확인하고, 다르면 멈춘다.

`version="improved"`(기본값)는 `slides`에 개량 14개를 모두 더한 것이다. `mask_transcript.IMPROVEMENTS`에 목록이 있다.

| 이름 | 바뀌는 점 |
|---|---|
| `extend_runs` | 가려진 번호에 바로 붙은 숫자 덩어리까지 가린다 |
| `place_value_tail` | 낱자리 읽기 끝에 "팔십오"처럼 자릿값 읽기가 붙어도 끝까지 가린다 |
| `digit_list` | "1, 2, 3, 4"처럼 한 자리씩 부른 숫자 네 개 이상을 가린다 |
| `leading_zero` | 0으로 시작하는 네 자리 이상 숫자를 가린다 |
| `address_phrase` | 주소 사이와 바로 뒤의 건물 이름, 동·호수를 가린다 |
| `email_zone` | 이메일 단서 뒤의 답을 가린다. "at"과 철자로 부른 "c o m"을 읽는다 |
| `birthday_zone` | 생년월일 단서 뒤 날짜를 첫 숫자부터 끝 숫자까지 가린다 |
| `name_repeat` | 한 번 가린 세 글자 이상 이름은 같은 발화의 다른 자리에서도 가린다 |
| `self_intro` | "전 OOO입니다"를 "저는 OOO입니다"처럼 읽는다 |
| `name_boundary` | 이름 규칙이 긴 낱말 한가운데에서 걸리지 않게 한다 |
| `road_particle` | 조사 "으로"와 소수를 도로명과 건물 번호로 읽지 않는다 |
| `addr_stop` | "다시", "대로" 같은 말을 주소 조각으로 세지 않는다 |
| `ner_fragments` | NER이 낸 한 글자짜리 조각을 버린다 |
| `lone_place` | 주소의 다른 흔적 없이 혼자 나온 지명은 가리지 않는다 |

## 결과 1: 개발용 자료

개발용 절반(개인정보 1,866건, 개인정보 표시가 없는 통제 문장 505개)에서 잰 값이다. 출처는 `1_data_analysis/filter_eval/dev_scores.csv`다.

| STT | 버전 | 남은 누출 | 번호 | 이름 | 주소 | 이메일 | 가려진 통제 문장 |
|---|---|---|---|---|---|---|---|
| transcribe2 | slides | 25 | 4 | 12 | 5 | 4 | 40 |
| transcribe2 | improved | 11 | 0 | 9 | 1 | 1 | 26 |
| small | slides | 120 | 30 | 36 | 35 | 19 | 56 |
| small | improved | 85 | 20 | 33 | 19 | 13 | 34 |
| large-v3 | slides | 35 | 6 | 15 | 2 | 12 | 62 |
| large-v3 | improved | 24 | 6 | 11 | 1 | 6 | 38 |

발표본이 막던 것을 개량본이 놓친 경우는 세 STT 모두 0건이다(같은 파일의 `new_leaks_vs_slides`). 개량 하나씩의 효과도 같은 파일에 있다.

개량 규칙을 개발용 자료에서 골랐으므로 위 값은 실제 성능보다 좋게 나온다. 아래 시험용 결과가 그 차이를 보여 준다.

## 결과 2: 시험용 자료

시험용 절반(개인정보 1,827건, 통제 문장 495개)에서 잰 값이다. 개량 규칙은 개발용 자료만 보고 정했다. R1은 비교 기준으로 쓴 기본 규칙(`1_data_analysis/baseline/s3_mask.py`)이다. R1과 `slides` 행은 발표 자료의 수치와 같다. 출처는 `1_data_analysis/filter_eval/test_once_scores.csv`다.

| STT | 버전 | 남은 누출 | 번호 | 이름 | 주소 | 이메일 | 가려진 통제 문장 |
|---|---|---|---|---|---|---|---|
| transcribe2 | R1 | 277 | 142 | 102 | 29 | 4 | 18 |
| transcribe2 | slides | 29 | 5 | 20 | 2 | 2 | 45 |
| transcribe2 | improved | 26 | 3 | 20 | 2 | 1 | 32 |
| small | slides | 133 | 41 | 34 | 47 | 11 | 73 |
| small | improved | 100 | 26 | 34 | 31 | 9 | 47 |
| large-v3 | slides | 44 | 12 | 20 | 2 | 10 | 61 |
| large-v3 | improved | 33 | 9 | 16 | 2 | 6 | 38 |

transcribe2 기준으로 누출은 29건에서 26건으로, 가려진 통제 문장은 45개에서 32개로 줄었다. 개발용(25 → 11)보다 누출 감소 폭이 작다. 발표본이 막던 것을 개량본이 놓친 경우도 있다. transcribe2 2건(주소 1, 이름 1), small 7건, large-v3 1건이다(`new_leaks_vs_slides`). 개발용에서는 0건이었다.

## 한계

- 실험 자료가 한 종류다. 다른 업종의 통화에서는 다시 확인해야 한다.
- 개인정보가 아닌 말도 가린다. 시험용 통제 문장 495개 중 32개에서 일부가 가려졌다(transcribe2).
- 이름이 가장 많이 남는다(시험용 transcribe2에서 남은 26건 중 20건).
- 개량본은 잘못 가리는 일을 줄이는 대신 발표본이 막던 주소와 이름 몇 건을 놓친다.
- `use_ner=False`면 단서 말 없는 이름과 지명을 찾지 못한다.
- 한 줄이 한 발화라고 가정한다. 2,000자가 넘는 줄은 띄어쓰기에서 잘라 처리한다.
- 가린 뒤에도 길이는 남는다. 가린 결과를 사람이 확인하는 절차를 대신하지 않는다.

## 자료

실험에 쓴 AI Hub 상담 음성 자료는 이 저장소에서 다시 배포하지 않는다(시연용 짧은 음성 3개와 그 전사만 들어 있다). `1_data_analysis/`의 스크립트는 `PII_WORK`가 가리키는 작업 자료가 있어야 실행된다(최상위 README의 "How to reproduce"). 결과 파일에는 건수만 있고 전사문은 없다.
