# Personal information masking for Korean call transcripts

A masking filter for Korean call-centre transcripts. It sits after speech-to-text and before the transcript is stored: it reads the transcript text and returns the same text with names, addresses, e-mail addresses, dates of birth and long numbers (phone, account, card, ID numbers) replaced by a mask character. It also catches numbers that the speech-to-text model wrote out as spoken Korean words (for example "공일공 …") or split into several pieces.

The repository has three parts:

| Folder | Contents |
|---|---|
| `1_data_analysis/` | The code and summary tables behind the analysis on the slides |
| `2_filter/` | The filter itself: `mask_transcript.py`, the only file needed to run it |
| `3_others/` | The demo page and the filter's detailed manual |

## Use the filter

```python
import sys
sys.path.insert(0, "2_filter")
from mask_transcript import mask_transcript

text = "네 저는 홍길동이고요 생년월일은 1990년 5월 3일입니다"
print(mask_transcript(text))
```

- One line is one utterance. Each masked character is replaced by one `■`, so positions and lengths do not change.
- Arguments: `mask_char` (default `"■"`), `use_ner` (default `True`; `False` uses the rules only, without the NER model), `version` (default `"improved"`).
- `version="slides"` is the version whose results are shown on the slides. `"improved"` adds the changes listed in `mask_transcript.IMPROVEMENTS`; its results are in `3_others/docs/README.md`.
- `find_pii_spans(text)` returns the spans to mask as `(start, end, category)`, with categories NAME, ADDRESS, EMAIL, DATE, NUMBER.
- Command line: `python 2_filter/mask_transcript.py transcript.txt`, with optional `--no-ner`, `--version slides`, `--mask-char "*"`.

### Requirements

Python 3.11 or later. The rules use only the standard library. `requirements.txt` lists the packages and versions for the filter and the analysis code. The NER step needs `torch` and `transformers`, and on first run it downloads the model `Leo97/KoELECTRA-small-v3-modu-ner` (pinned revision `bb9d5626`) from Hugging Face. To use a local copy, set the environment variable `PII_MASK_NER_MODEL` to its folder. With `use_ner=False` nothing is downloaded.

## 1. Data analysis

| Folder | Contents |
|---|---|
| `1_data_analysis/sampling/` | Reading the dataset labels (`s0_load.py`), normalising text and Korean number readings (`s0_norm.py`), finding numeric personal data (`s0_nums.py`) and name candidates (`s0_cand.py`), and selecting the final sample with its personal-data labels (`s0_final.py`) |
| `1_data_analysis/stt/` | Audio extraction from the dataset archives (`extract_wavs.py`) and transcription: Whisper small and large-v3 (`run_stt_main.py`), Cohere Transcribe 2 (`run_stt_cohere.py`) |
| `1_data_analysis/alignment/` | Aligning each reference transcript with the speech-to-text output and typing the error at each personal-data span (`s2_align.py`), and the summary of leak and over-masking rates (`s3_eval.py`) |
| `1_data_analysis/baseline/` | The baseline masking rule R1 and the leak judgement (`s3_mask.py`), with its Korean number reader (`kornum.py`) |
| `1_data_analysis/feature_ranking/` | Feature importance of missed numbers (`e3_ranking.py`: logistic regression, depth-3 decision tree and XGBoost, permutation importance, 5-fold cross-validation grouped by call), its helpers (`e3_interventions.py`) and the development/test split by call ID (`W5_inventory.py`). `results/feature_ranking.csv` is the table on the slides |
| `1_data_analysis/frozen_filter/` | The filter version used for the slides (`mask_new.py` with `e2_ner.py`, `e6_numeric.py`, `e6_text.py`) and its scoring against the baseline rules (`run_test_once.py`). `results/` holds its summary tables for both halves |
| `1_data_analysis/cue_words/` | Counts of missed items by cue word (for example 이름, 성함 before a name) and by number form, from the stored judgments (`e17_test_tables.py`), with the cue-word definitions and a development-half ranking that adds cue words (`e8_ranking.py`). `results/` holds the counts on the slides |
| `1_data_analysis/filter_eval/` | Scoring of `2_filter/mask_transcript.py` on the development half (`score_dev.py`, `dev_scores.csv`) and the test half (`score_test_once.py`, `test_once_scores.csv`). Counts only |
| `1_data_analysis/config/` | The filter settings used for the slides (`frozen_config.json`) and its checksum, which `run_test_once.py` checks before it runs |

## 3. Others

Open `index.html` (or `3_others/demo/demo.html`) in a browser and press Space or Play. The demo plays three short utterances of one call and types their transcripts into two panels, masked by the baseline rule on the left and by this filter on the right, and counts the personal information left readable in each. See `3_others/demo/README.md`.

`3_others/docs/README.md` is the filter's detailed description (in Korean), with the method and the development and test results. Paths in it follow this repository's layout.

## How to reproduce

The scripts read the AI Hub dataset, which is not included. Two environment variables point them at the data:

- `PII_WORK`: a working folder for intermediate files (sample lists, transcripts, alignment tables).
- `PII_OUT` (optional): where result tables are written. Without it, each script writes next to itself.

Run every command from the repository root with `python -I` (Python 3.11+, packages from `requirements.txt`). Create each output folder before the step that writes into it.

1. **Sample.** `sampling/s0_load.py <AI Hub folder> $PII_WORK/base.pkl`, then `sampling/s0_nums.py`, `sampling/s0_cand.py` and `sampling/s0_final.py $PII_WORK/stage0`, which selects the 4,072 utterances and writes `sample_list.csv`, `pii_gold.csv` and `value_dict.csv`.
2. **Speech to text** (CUDA GPU). `stt/extract_wavs.py <AI Hub folder>`, `stt/run_stt_main.py --engines large-v3,small`, `stt/run_stt_cohere.py`. Put the rows of `$PII_WORK/stt/stt_results.csv` and `$PII_WORK/stt_cohere/stt_results.csv` into one file, `$PII_WORK/tr2/stt/stt_results.csv` (columns `utt, engine, hyp`).
3. **Alignment and baseline.**
   `alignment/s2_align.py $PII_WORK/stage0 $PII_WORK/tr2/stt/stt_results.csv $PII_WORK/tr2/stage2/error_events.csv`, then
   `baseline/s3_mask.py $PII_WORK/stage0 $PII_WORK/tr2/stage2/error_events.csv $PII_WORK/tr2/stt/stt_results.csv $PII_WORK/tr2/stage3/leak_table.csv`, then
   `alignment/s3_eval.py $PII_WORK/tr2/stage3/leak_table.csv $PII_WORK/tr2/stage3/summary.csv`.
4. **Feature ranking** (development half only). `feature_ranking/e3_ranking.py` writes `feature_ranking.csv`.
5. **Filter used for the slides.** `frozen_filter/e2_ner.py download` fetches the NER model at the pinned revision (or set `PII_MASK_NER_MODEL` to a folder with those files). Then `frozen_filter/run_test_once.py` scores the development half; `--split test --confirm-test` scores the test half and writes `fixed_test.csv` and `fixed_test_events.csv`.
6. **Filter in `2_filter/`.** `filter_eval/score_dev.py` writes `dev_scores.csv`. `filter_eval/score_test_once.py --split test --confirm-test` reads `fixed_test_events.csv` from step 5 (in `PII_OUT`) and writes `test_once_scores.csv`.
7. **Counts by cue word and number form.** With `fixed_test_events.csv` and `fixed_dev_events.csv` from step 5 in `PII_OUT`, `cue_words/e17_test_tables.py` writes `b_bootstrap_rates.csv` and `a_cue_side_by_side.csv` (plus confidence intervals and other breakdowns). It runs no filter.

Where the slide numbers come from (test half, Transcribe 2):

| Slide | Numbers | Table |
|---|---|---|
| 4 | 1,827 personal data items, 3 speech-to-text models | `filter_eval/test_once_scores.csv` (`events`, `engine`) |
| 4 | 4,072 utterances | `$PII_WORK/stage0/sample_list.csv` written by `sampling/s0_final.py` |
| 4 | 3 classifiers | `feature_ranking/results/feature_ranking.csv` |
| 5 | 277 missed by the baseline: 142 numbers, 102 names, 29 addresses, 4 e-mails; 133 spelled out; 5 of 23 split into 4+ pieces | `test_once_scores.csv`, row `R1` |
| 5 | 133 of 208 spelled out, 9 of 570 in digits, 2 of 363 in one piece, 5 of 23 in 4+ pieces | `cue_words/results/b_bootstrap_rates.csv`, method `R1`, subsets `number_hangul_or_mixed`, `number_digits_only`, `digits_only_1_chunk`, `digits_only_4plus_chunks` |
| 5 | names without a cue word 78 of 234, with a matching cue word 24 of 452 | `b_bootstrap_rates.csv`, method `R1`, subsets `name_cue_matched_no`, `name_cue_matched_yes` |
| 7 | names without a cue word 78 → 15, with one 24 → 5; 4+ pieces 5 → 0 | `b_bootstrap_rates.csv`, methods `R1` and `FINAL` |
| 7 | 277 → 29; 133 → 3; 5 → 0; names, addresses and e-mails 135 → 24 | `test_once_scores.csv`, rows `R1` and `slides` |

The same counts per engine are in `cue_words/results/a_cue_side_by_side.csv`. Percentages on the slides are these counts divided.

## Data

The experiments used the AI Hub counselling speech dataset (https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=100), built in a project of the National Information Society Agency of Korea (NIA). The demo includes three short clips (11.7 s in total) and their transcripts from this dataset for illustration. The dataset itself is not redistributed here; download it from AI Hub. Names, addresses and numbers in it are fictional.

## Font licence

The demo uses Pretendard, licensed under the SIL Open Font License 1.1. See `3_others/demo/fonts/OFL.txt`.
