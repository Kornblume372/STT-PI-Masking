"""Feature importance for numbers that the baseline rule R1 lets through.

Development calls only. Logistic regression, a depth-3 decision tree and XGBoost
are fitted in 5-fold cross-validation grouped by call; each feature is ranked by
permutation importance (drop in average precision). The final ranking is
feature_ranking.csv; tables go to PII_OUT, or results/ next to this file.
"""
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from e3_interventions import evaluate_text, load, write

ENGINES = ("transcribe2", "small")
META = ["role", "domain", "age", "gender", "residence"]
FORM, CHUNKS = "hyp_form", "hyp_chunks_extra"
FEATURES = [FORM, CHUNKS, "hyp_length_bin", *META]
REPEATS = 10


def inputs(engine, calls, texts, events):
    rows, groups, outcomes = [], [], []
    bins = Counter()
    for r in events:
        if r["engine"] != engine:
            continue
        text = texts[r["utt"], engine]
        start, end = int(r["hyp_s"]), int(r["hyp_e"])
        raw = text[start:end]
        assert raw == r["hyp_span"]
        absent = r["error"] == "누락" or start == end
        y = 0 if absent else evaluate_text(text, start, end, r, "R1")
        assert y == int(r["leak_R1"])
        chunks = len(re.findall(r"[0-9]+", raw))
        form = r["hyp_form"]
        if form == "한글":
            assert chunks == 0
            semantic_bin = "not_applicable_korean"
        else:
            assert chunks == int(r["hyp_chunks"]) and chunks > 0
            semantic_bin = "1" if chunks == 1 else "2-3" if chunks <= 3 else "4+"
        # The separate form column marks Korean. Coding "not applicable" as
        # a third Korean indicator in the chunk feature would duplicate form.
        extra_bin = "none" if chunks <= 1 else "2-3" if chunks <= 3 else "4+"
        length = len(text)
        length_bin = "<=25" if length <= 25 else "26-50" if length <= 50 else "51-90" if length <= 90 else "91+"
        row = {field: r[field] or "(missing)" for field in META}
        row.update({FORM: form, CHUNKS: extra_bin, "hyp_length_bin": length_bin,
                    "error": r["error"] or "(missing)"})
        rows.append(row)
        groups.append(calls[r["utt"]])
        outcomes.append(y)
        bins[form, semantic_bin, extra_bin, y] += 1
    return pd.DataFrame(rows), np.asarray(groups), np.asarray(outcomes), bins


def classifiers(y):
    return {
        "logistic": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0),
        "tree_d3": DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0),
        "xgboost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                 scale_pos_weight=(len(y) - y.sum()) / y.sum(),
                                 random_state=0, eval_metric="aucpr", n_jobs=1),
    }


def shuffled_rows(frame, feature, rng):
    # Restrict form/chunk shuffles so a Korean-only span cannot acquire digit
    # chunks and splitting cannot claim credit for distinguishing Korean script.
    strata = {FORM: CHUNKS, CHUNKS: FORM}.get(feature)
    if strata is None:
        return rng.permutation(len(frame))
    order = np.arange(len(frame))
    for indices in frame.groupby(strata, sort=True).indices.values():
        order[indices] = rng.permutation(indices)
    return order


def fold_importance(train, valid, y_train, y_valid, fields):
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    x_train = encoder.fit_transform(train[fields])
    x_valid = encoder.transform(valid[fields])
    offsets = np.cumsum([0] + [len(c) for c in encoder.categories_])
    for model_name, model in classifiers(y_train).items():
        model.fit(x_train, y_train)
        score = average_precision_score(y_valid, model.predict_proba(x_valid)[:, 1])
        for col, field in enumerate(fields):
            rng = np.random.default_rng(0)
            section = slice(offsets[col], offsets[col + 1])
            repeats = []
            for _ in range(REPEATS):
                perturbed = x_valid.copy()
                index = shuffled_rows(valid, field, rng)
                perturbed[:, section] = x_valid[index, section]
                changed = average_precision_score(y_valid, model.predict_proba(perturbed)[:, 1])
                repeats.append(score - changed)
            yield model_name, field, float(score), float(np.mean(repeats))


def main():
    calls, texts, events = load()
    folds, importances, counts, acceptance = [], [], [], []
    all_effects = defaultdict(list)
    for engine in ENGINES:
        X, groups, y, bins = inputs(engine, calls, texts, events)
        for form, bin_, encoded in sorted({key[:3] for key in bins}):
            counts.append(dict(engine=engine, hyp_form=form, arabic_chunks=bin_, model_encoding=encoded,
                               events=bins[form, bin_, encoded, 0]+bins[form, bin_, encoded, 1],
                               r1_leaks=bins[form, bin_, encoded, 1]))
        seen = set()
        for fold, (tr, va) in enumerate(GroupKFold(n_splits=5).split(X, y, groups), 1):
            train_calls, valid_calls = set(groups[tr]), set(groups[va])
            assert not (train_calls & valid_calls or seen & valid_calls)
            assert len(np.unique(y[tr])) == len(np.unique(y[va])) == 2
            seen.update(valid_calls)
            for spec, fields in [("without_error", FEATURES), ("with_error", FEATURES + ["error"])]:
                scores = {}
                for model, feature, score, effect in fold_importance(X.iloc[tr], X.iloc[va], y[tr], y[va], fields):
                    scores[model] = score
                    all_effects[engine, spec, model, feature].append(effect)
                    importances.append(dict(engine=engine, specification=spec, model=model, fold=fold,
                                            feature=feature, ap_drop=effect))
                for model, score in scores.items():
                    folds.append(dict(engine=engine, specification=spec, model=model, fold=fold,
                                      train_events=len(tr), valid_events=len(va), train_calls=len(train_calls),
                                      valid_calls=len(valid_calls), shared_calls=0, valid_r1_leaks=int(y[va].sum()),
                                      valid_average_precision=score, valid_prevalence=y[va].mean()))
        assert seen == set(groups)
        acceptance.append(dict(engine=engine, events=len(y), calls=len(seen), leaks=int(sum(y)),
                               sklearn_version=sklearn.__version__, xgboost_version=xgboost.__version__,
                               numpy_version=np.__version__, pandas_version=pd.__version__))
    records = []
    for (engine, spec, model, feat), effects in all_effects.items():
        assert len(effects) == 5
        records.append(dict(engine=engine, specification=spec, model=model, feature=feat,
                            ap_drop=np.mean(effects)))
    by_model = pd.DataFrame(records)
    by_model["rank"] = by_model.groupby(["engine", "specification", "model"])["ap_drop"].rank(ascending=False, method="average")
    combined = by_model.groupby(["engine", "specification", "feature"], as_index=False).agg(
        mean_model_rank=("rank", "mean"), mean_ap_drop=("ap_drop", "mean"), models=("model", "size"))
    combined["rank"] = combined.groupby(["engine", "specification"])["mean_model_rank"].rank(method="min")
    combined = combined.sort_values(["engine", "specification", "rank", "feature"])
    write("feature_ranking.csv", combined.to_dict("records"))
    write("e3_model_rank.csv", by_model.to_dict("records"))
    write("e3_fold_importance.csv", importances)
    write("e3_cv_folds.csv", folds)
    write("e3_chunks.csv", counts)
    write("e3_ranking_inputs.csv", acceptance)


if __name__ == "__main__":
    main()
