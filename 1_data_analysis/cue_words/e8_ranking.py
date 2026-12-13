"""Cue-word definitions, and a feature ranking with cue words on the development half.

e17_test_tables.py uses the definitions here (NUM_CUES, NAME_CUE, ADDR_CUE, MAIL_CUE, ANY_CUE,
group_of, matched_cue, event_key). main() extends feature_ranking/e3_ranking.py with cue-word
features (same models, grouped folds and permutation importance); it reads only development rows.
"""
import csv
import hashlib
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "feature_ranking"))
sys.path.insert(0, str(HERE.parent / "baseline"))
from W5_inventory import DATA, dev_rows
from s3_mask import NUMERIC
from e3_ranking import classifiers, META, REPEATS

ENGINES = ("transcribe2", "small")
FORM, CHUNKS, TYPE, LENGTH = "hyp_form", "hyp_chunks_extra", "type_group", "hyp_length_bin"

# Cue lexicons. Numeric cues are the sampling list (s0_nums.CUES) that produced the
# gold cue_src; here they are searched in the STT text of the current utterance only.
NUM_CUES = {
    "주민": r"주민", "카드": r"카드\s*번호|카드\s*넘버", "계좌": r"계좌|통장",
    "생년": r"생년월일|생일|년생|태어", "유효": r"유효\s*기간", "비번": r"비밀\s*번호|비번|패스워드",
    "cvc": r"CVC|cvc|씨브이씨|보안\s*코드",
    "전화": r"전화\s*번호|연락처|휴대폰|핸드폰|휴대전화|폰\s*번호|전화는",
    "주문번호": r"주문\s*번호", "고객번호": r"고객\s*번호|회원\s*번호|납부자\s*번호", "사업자번호": r"사업자",
    "운송장번호": r"운송장|송장", "승인번호": r"승인\s*번호|접수\s*번호|인증\s*번호",
    "증권번호": r"증권\s*번호|계약\s*번호", "면허·여권": r"면허|여권", "차량번호": r"차량\s*번호|차\s*번호",
}
TYPE_CUE = {"전화번호": "전화", "계좌번호": "계좌", "주민번호": "주민", "주민번호(부분)": "주민",
            "생년월일": "생년", "카드번호": "카드", "비밀번호": "비번", "유효기간": "유효", "CVC": "cvc",
            "승인번호": "승인번호", "고객번호": "고객번호", "사업자번호": "사업자번호", "주문번호": "주문번호"}
NUM_ANY = re.compile("|".join(NUM_CUES.values()))
NAME_CUE = re.compile(r"이름|성함|명의|예금주|상담원|상담사|상담가|담당자")   # name cue words of the sampling step without 저는/제가/본인/고객
ADDR_CUE = re.compile(r"주소|배송지|거주지")
MAIL_CUE = re.compile(r"이메일|메일")
ANY_CUE = re.compile("|".join([NUM_ANY.pattern, NAME_CUE.pattern, ADDR_CUE.pattern, MAIL_CUE.pattern]))


def group_of(kind):
    if kind in NUMERIC:
        return "number"
    return {"상담원 이름": "name", "고객 이름": "name", "주소": "address", "이메일": "email"}[kind]


def matched_cue(kind, text):
    group = group_of(kind)
    if group == "number":
        pattern = re.compile(NUM_CUES[TYPE_CUE[kind]]) if kind in TYPE_CUE else NUM_ANY
    else:
        pattern = {"name": NAME_CUE, "address": ADDR_CUE, "email": MAIL_CUE}[group]
    return bool(pattern.search(text))


def event_key(row):
    return hashlib.sha256("\0".join(row[k] for k in ("utt", "engine", "type", "num_s", "value")).encode()).hexdigest()


def write(name, rows):
    rows = list(rows)
    with (Path(os.environ.get("PII_OUT", HERE / "results")) / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load():
    calls = {r["utt"]: r["call"] for r in dev_rows(DATA / "stage0/sample_list.csv")}
    texts = {(r["utt"], r["engine"]): r["hyp"] for r in dev_rows(DATA / "tr2/stt/stt_results.csv", calls)}
    events = list(dev_rows(DATA / "tr2/stage3/leak_table.csv", calls))
    gold = {(r["utt"], r["type"], r["value"], r["num_s"]): r["cue_src"]
            for r in dev_rows(DATA / "stage0/pii_gold.csv", calls)}
    with (Path(os.environ.get("PII_OUT", HERE.parent / "frozen_filter")) / "fixed_dev_events.csv").open(encoding="utf-8-sig", newline="") as stream:
        final = {r["event_id"]: r for r in csv.DictReader(stream)}
    return calls, texts, events, gold, final


def frame(engine, calls, texts, events, gold, final):
    rows = []
    for r in events:
        if r["engine"] != engine:
            continue
        text = texts[r["utt"], engine]
        fixed = final[event_key(r)]
        assert fixed["R1"] == r["leak_R1"]
        group = group_of(r["type"])
        if group == "number":
            raw = text[int(r["hyp_s"]):int(r["hyp_e"])]
            chunks = len(re.findall(r"[0-9]+", raw))
            form = r["hyp_form"]
            extra = "none" if chunks <= 1 else "2-3" if chunks <= 3 else "4+"
        else:
            form = extra = "not_number"
        n = len(text)
        row = {f: r[f] or "(missing)" for f in META}
        row.update({
            "call": calls[r["utt"]], "type": r["type"], TYPE: group,
            "text_type": {"상담원 이름": "agent_name", "고객 이름": "customer_name",
                          "주소": "address", "이메일": "email"}.get(r["type"], "number"),
            FORM: form, CHUNKS: extra,
            LENGTH: "<=25" if n <= 25 else "26-50" if n <= 50 else "51-90" if n <= 90 else "91+",
            "cue_any_stt": "yes" if ANY_CUE.search(text) else "no",
            "cue_matched_stt": "yes" if matched_cue(r["type"], text) else "no",
            "gold_cue_src": gold[r["utt"], r["type"], r["value"], r["num_s"]],
            "R1": int(r["leak_R1"]), "FINAL": int(fixed["FINAL"]),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def shuffled(valid, strata, rng):
    if not strata:
        return rng.permutation(len(valid))
    order = np.arange(len(valid))
    for indices in valid.groupby(strata, sort=True).indices.values():
        order[indices] = rng.permutation(indices)
    return order


def fold_importance(train, valid, y_train, y_valid, fields, plan):
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    x_train = encoder.fit_transform(train[fields])
    x_valid = encoder.transform(valid[fields])
    offsets = np.cumsum([0] + [len(c) for c in encoder.categories_])
    section = {f: slice(offsets[i], offsets[i + 1]) for i, f in enumerate(fields)}
    for model_name, model in classifiers(y_train).items():
        model.fit(x_train, y_train)
        score = average_precision_score(y_valid, model.predict_proba(x_valid)[:, 1])
        for field in fields:
            strata, together = plan.get(field, ([], []))
            rng = np.random.default_rng(0)
            drops = []
            for _ in range(REPEATS):
                perturbed = x_valid.copy()
                index = shuffled(valid, strata, rng)
                for moved in [field, *together]:
                    perturbed[:, section[moved]] = x_valid[index, section[moved]]
                drops.append(score - average_precision_score(y_valid, model.predict_proba(perturbed)[:, 1]))
            yield model_name, field, float(score), float(np.mean(drops))


# Shuffle plans: feature -> (strata kept fixed, columns moved together).
NUM_PLAN = {FORM: ([CHUNKS], []), CHUNKS: ([FORM], [])}
ALL_PLAN = {TYPE: ([], [FORM, CHUNKS]), FORM: ([TYPE, CHUNKS], []), CHUNKS: ([TYPE, FORM], [])}


def analyses():
    for cue in ("cue_any_stt", "cue_matched_stt"):
        yield "numbers", cue, "R1", [cue, FORM, CHUNKS, LENGTH, *META], NUM_PLAN
        yield "all_types", cue, "R1", [TYPE, cue, FORM, CHUNKS, LENGTH, *META], ALL_PLAN
        yield "all_types", cue, "FINAL", [TYPE, cue, FORM, CHUNKS, LENGTH, *META], ALL_PLAN
        yield "text_types", cue, "R1", ["text_type", cue, LENGTH, *META], {}


def main():
    calls, texts, events, gold, final = load()
    folds, importances, denominators, inputs, concord, skipped = [], [], [], [], [], []
    effects = defaultdict(list)
    for engine in ENGINES:
        data = frame(engine, calls, texts, events, gold, final)
        for keys, part in data.groupby([TYPE, "cue_any_stt", "cue_matched_stt"]):
            denominators.append(dict(engine=engine, type_group=keys[0], cue_any_stt=keys[1], cue_matched_stt=keys[2],
                                     events=len(part), calls=part["call"].nunique(),
                                     r1_leaks=int(part["R1"].sum()), final_leaks=int(part["FINAL"].sum())))
        for keys, part in data.groupby([TYPE, "gold_cue_src", "cue_matched_stt"]):
            concord.append(dict(engine=engine, type_group=keys[0], gold_cue_src=keys[1], cue_matched_stt=keys[2],
                                events=len(part), r1_leaks=int(part["R1"].sum())))
        subsets = {"numbers": data[data[TYPE] == "number"], "all_types": data,
                   "text_types": data[data[TYPE] != "number"]}
        for subset, cue, target, fields, plan in analyses():
            part = subsets[subset].reset_index(drop=True)
            y, groups = part[target].to_numpy(), part["call"].to_numpy()
            key = (engine, subset, cue, target)
            splits = list(GroupKFold(n_splits=5).split(part, y, groups))
            if any(len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2 for tr, va in splits):
                skipped.append(dict(engine=engine, subset=subset, cue_definition=cue, target=target,
                                    events=len(y), leaks=int(y.sum()), reason="a fold has one class only"))
                continue
            seen = set()
            for fold, (tr, va) in enumerate(splits, 1):
                train_calls, valid_calls = set(groups[tr]), set(groups[va])
                assert not (train_calls & valid_calls or seen & valid_calls)
                seen.update(valid_calls)
                scores = {}
                for model, feature, score, effect in fold_importance(part.iloc[tr], part.iloc[va], y[tr], y[va], fields, plan):
                    scores[model] = score
                    effects[(*key, model, feature)].append(effect)
                    importances.append(dict(engine=engine, subset=subset, cue_definition=cue, target=target,
                                            model=model, fold=fold, feature=feature, ap_drop=effect))
                for model, score in scores.items():
                    folds.append(dict(engine=engine, subset=subset, cue_definition=cue, target=target, model=model,
                                      fold=fold, train_events=len(tr), valid_events=len(va),
                                      train_calls=len(train_calls), valid_calls=len(valid_calls), shared_calls=0,
                                      valid_leaks=int(y[va].sum()), valid_average_precision=score,
                                      valid_prevalence=y[va].mean()))
            assert seen == set(groups)
            inputs.append(dict(engine=engine, subset=subset, cue_definition=cue, target=target, events=len(y),
                               calls=len(seen), leaks=int(y.sum()), sklearn_version=sklearn.__version__,
                               xgboost_version=xgboost.__version__, numpy_version=np.__version__,
                               pandas_version=pd.__version__))
    records = []
    for (engine, subset, cue, target, model, feature), values in effects.items():
        assert len(values) == 5
        records.append(dict(engine=engine, subset=subset, cue_definition=cue, target=target, model=model,
                            feature=feature, ap_drop=np.mean(values), folds_positive=int(sum(v > 0 for v in values))))
    by_model = pd.DataFrame(records)
    spec = ["engine", "subset", "cue_definition", "target"]
    by_model["rank"] = by_model.groupby(spec + ["model"])["ap_drop"].rank(ascending=False, method="average")
    combined = by_model.groupby(spec + ["feature"], as_index=False).agg(
        mean_model_rank=("rank", "mean"), mean_ap_drop=("ap_drop", "mean"), models=("model", "size"))
    combined["rank"] = combined.groupby(spec)["mean_model_rank"].rank(method="min")
    combined = combined.sort_values(spec + ["rank", "feature"])
    write("e8_feature_ranking.csv", combined.to_dict("records"))
    write("e8_model_rank.csv", by_model.to_dict("records"))
    write("e8_fold_importance.csv", importances)
    write("e8_cv_folds.csv", folds)
    write("e8_denominators.csv", denominators)
    write("e8_cue_concordance.csv", concord)
    write("e8_inputs.csv", inputs)
    if skipped:
        write("e8_skipped.csv", skipped)


if __name__ == "__main__":
    main()
