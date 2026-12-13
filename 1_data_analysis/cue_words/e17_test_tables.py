"""Counts of missed personal data by cue word and by number form, from stored judgments.

No filter is run here. The per-item judgments of the baseline rules and the filter come from
fixed_<split>_events.csv written by frozen_filter/run_test_once.py (read from PII_OUT if set,
else frozen_filter/), joined to the leak table of the alignment step by the same hashed item ID.
Cue words are looked up in the speech-to-text line with the definitions in e8_ranking.py.
Outputs go to PII_OUT if set, else results/ next to this file.
Usage: python -I e17_test_tables.py
"""
import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, beta

HERE = Path(__file__).resolve().parent
EVENTS = Path(os.environ.get("PII_OUT", HERE.parent / "frozen_filter"))
OUT = Path(os.environ.get("PII_OUT", HERE / "results"))
WORK = Path(os.environ["PII_WORK"])
sys.path.insert(0, str(HERE))
import e8_ranking as e8  # noqa: E402  (ANY_CUE, matched_cue, group_of, event_key)

SEED, B = 20261213, 2000
METHODS = ["R1", "R3", "R4", "FINAL"]


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def build(split, fixed_path):
    s5 = read(WORK / "tr2/stage3/leak_table.csv")
    s5 = s5[s5.dataset_set == split].copy()
    sample = read(WORK / "stage0/sample_list.csv")
    calls = dict(zip(sample.utt, sample.call))
    stt = read(WORK / "tr2/stt/stt_results.csv")
    texts = {(u, e): h for u, e, h in zip(stt.utt, stt.engine, stt.hyp)}
    fixed = read(fixed_path).set_index("event_id")
    rows, checks = [], []
    for r in s5.to_dict("records"):
        eid = e8.event_key(r)  # same item ID as frozen_filter/run_test_once.py
        text = texts[r["utt"], r["engine"]]
        group = e8.group_of(r["type"])
        f = fixed.loc[eid] if eid in fixed.index else None
        raw = text[int(r["hyp_s"]):int(r["hyp_e"])]
        chunks = len(re.findall(r"[0-9]+", raw))
        row = dict(engine=r["engine"], utt=r["utt"], call=calls[r["utt"]], type=r["type"], type_group=group,
                   hyp_form=(r["hyp_form"] or "(none)") if group == "number" else "not_number",
                   digit_chunks=chunks, error=r["error"],
                   cue_any_stt="yes" if e8.ANY_CUE.search(text) else "no",
                   cue_matched_stt="yes" if e8.matched_cue(r["type"], text) else "no",
                   linked=int(f is not None), s5_leak_R1=int(r["leak_R1"]))
        for m in METHODS:
            row[m] = int(f[m]) if f is not None else -1
        if f is not None:
            row["fixed_form"] = f.get("hyp_form", row["hyp_form"] if group == "number" else "")
        rows.append(row)
    d = pd.DataFrame(rows)
    for eng, part in d.groupby("engine"):
        lk = part[part.linked == 1]
        checks.append(dict(split=split, engine=eng, s5_events=len(part), linked_events=len(lk),
                           unique_ids_linked=lk.shape[0], fixed_events_for_engine=int((fixed.engine == eng).sum()) if "engine" in fixed else len(fixed),
                           r1_agree=int((lk.R1 == lk.s5_leak_R1).sum()),
                           form_agree=int(((lk.fixed_form.replace("", "(none)") == lk.hyp_form) | (lk.type_group != "number")).sum())))
    ids = [e8.event_key(r) for r in s5.to_dict("records")]
    assert len(set(ids)) == len(ids), "duplicate event ids"
    return d, pd.DataFrame(checks)


def denominators(d, split):
    out = []
    for keys, p in d.groupby(["engine", "type_group", "cue_any_stt", "cue_matched_stt"]):
        out.append(dict(split=split, engine=keys[0], type_group=keys[1], cue_any_stt=keys[2], cue_matched_stt=keys[3],
                        events=len(p), calls=p.call.nunique(),
                        **{f"{m.lower()}_leaks": int(p[m].sum()) for m in METHODS}))
    return pd.DataFrame(out)


def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def boot(d, masks, method, rng):
    """Call-cluster bootstrap. masks: dict name->bool array over d rows. Returns B x len(masks) rates."""
    codes, uniq = pd.factorize(d.call)
    y = d[method].to_numpy()
    M = np.stack([m for m in masks.values()])  # k x n
    num = np.stack([np.bincount(codes, weights=y * m, minlength=len(uniq)) for m in M])
    den = np.stack([np.bincount(codes, weights=m.astype(float), minlength=len(uniq)) for m in M])
    out = np.empty((B, len(M)))
    for b in range(B):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[b] = (num @ w) / (den @ w)
    return out


def exp_b(test):
    tr = test[test.engine == "transcribe2"].reset_index(drop=True)
    num = tr.type_group == "number"
    form = tr.hyp_form
    chunks = tr.digit_chunks
    name = tr.type_group == "name"
    specs = [  # (label, method, mask)
        ("number_hangul_or_mixed", "R1", num & form.isin(["한글", "혼합"])),
        ("number_digits_only", "R1", num & (form == "숫자")),
        ("digits_only_1_chunk", "R1", num & (form == "숫자") & (chunks <= 1)),
        ("digits_only_4plus_chunks", "R1", num & (form == "숫자") & (chunks >= 4)),
        ("digits_only_4plus_chunks", "R4", num & (form == "숫자") & (chunks >= 4)),
        ("digits_only_4plus_chunks", "FINAL", num & (form == "숫자") & (chunks >= 4)),
    ]
    for m in METHODS:
        specs.append(("number_hangul_only", m, num & (form == "한글")))
    for m in ("R1", "FINAL"):
        specs += [("name_cue_any_no", m, name & (tr.cue_any_stt == "no")),
                  ("name_cue_matched_yes", m, name & (tr.cue_matched_stt == "yes")),
                  ("name_cue_matched_no", m, name & (tr.cue_matched_stt == "no"))]
    rng = np.random.default_rng(SEED)
    rows, draws = [], {}
    for method in sorted({s[1] for s in specs}):
        sub = [s for s in specs if s[1] == method]
        res = boot(tr, {s[0]: s[2].to_numpy() for s in sub}, method, rng)
        for i, (lab, _, mask) in enumerate(sub):
            k, n = int(tr.loc[mask, method].sum()), int(mask.sum())
            col = res[:, i]
            lo, hi = cp(k, n)
            draws[lab, method] = col
            rows.append(dict(subset=lab, method=method, leaks=k, events=n, calls=tr.loc[mask, "call"].nunique(),
                             rate=k / n, boot_lo=np.nanpercentile(col, 2.5), boot_hi=np.nanpercentile(col, 97.5),
                             cp_lo=lo, cp_hi=hi))
    # control over-masking: only the aggregate count exists (frozen_filter/results/fixed_test.csv).
    ft = read(HERE.parent / "frozen_filter" / "results" / "fixed_test.csv")
    c = ft[(ft.engine == "transcribe2") & (ft.method == "FINAL") & (ft.scope == "all_pii")].iloc[0]
    k, n = int(c.masked_utts), int(c.controls)
    lo, hi = cp(k, n)
    rows.append(dict(subset="control_overmask_utts", method="FINAL", leaks=k, events=n, calls=np.nan, rate=k / n,
                     boot_lo=np.nan, boot_hi=np.nan, cp_lo=lo, cp_hi=hi))
    table = pd.DataFrame(rows)
    comps = [("number_hangul_or_mixed", "number_digits_only", "R1"),
             ("digits_only_4plus_chunks", "digits_only_1_chunk", "R1"),
             ("name_cue_any_no", "name_cue_matched_yes", "R1"),
             ("name_cue_matched_no", "name_cue_matched_yes", "R1"),
             ("name_cue_any_no", "name_cue_matched_yes", "FINAL"),
             ("name_cue_matched_no", "name_cue_matched_yes", "FINAL")]
    crows = []
    for a, b_, m in comps:
        ra = table[(table.subset == a) & (table.method == m)].iloc[0]
        rb = table[(table.subset == b_) & (table.method == m)].iloc[0]
        diff = draws[a, m] - draws[b_, m]
        _, p = fisher_exact([[ra.leaks, ra.events - ra.leaks], [rb.leaks, rb.events - rb.leaks]])
        crows.append(dict(a=a, b=b_, method=m, a_rate=ra.rate, b_rate=rb.rate, diff=ra.rate - rb.rate,
                          diff_boot_lo=np.nanpercentile(diff, 2.5), diff_boot_hi=np.nanpercentile(diff, 97.5),
                          fisher_p=p))
    # control calls count (metadata only)
    s = read(WORK / "stage0/sample_list.csv")
    ctrl = s[(s.kind == "control") & (s.dataset_set == "test")]
    return table, pd.DataFrame(crows), dict(control_utts=len(ctrl), control_calls=ctrl.call.nunique())


def mh(strata):
    """Mantel-Haenszel OR and CMH chi2 (no continuity correction) over 2x2 tables [[a,b],[c,d]]."""
    from scipy.stats import chi2
    num = den = ea = va = sa = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n < 2:
            continue
        num += a * d / n
        den += b * c / n
        r1, r2, c1, c2 = a + b, c + d, a + c, b + d
        ea += r1 * c1 / n
        va += r1 * r2 * c1 * c2 / (n * n * (n - 1))
        sa += a
    or_ = num / den if den else np.inf
    stat = (sa - ea) ** 2 / va if va else np.nan
    return or_, stat, 1 - chi2.cdf(stat, 1) if va else np.nan


def exp_d(d, split):
    rows, mrows = [], []
    for eng in ("transcribe2", "small", "large-v3"):
        part = d[(d.engine == eng) & (d.type_group == "number")]
        for cue in ("cue_any_stt", "cue_matched_stt"):
            strata = []
            for form in ("숫자", "혼합", "한글", "(none)"):
                cell = {}
                for val in ("no", "yes"):
                    p = part[(part.hyp_form == form) & (part[cue] == val)]
                    if len(p) == 0 and form == "(none)":
                        continue
                    rows.append(dict(split=split, engine=eng, cue=cue, hyp_form=form, cue_value=val, events=len(p),
                                     calls=p.call.nunique(), r1_leaks=int(p.R1.sum()),
                                     r1_rate=p.R1.mean() if len(p) else np.nan,
                                     final_leaks=int(p.FINAL.sum())))
                    cell[val] = (int(p.R1.sum()), len(p) - int(p.R1.sum()))
                if len(cell) == 2:
                    strata.append((*cell["no"], *cell["yes"]))  # exposure = no cue
            orr, stat, p = mh(strata)
            tot_no = part[part[cue] == "no"]
            tot_yes = part[part[cue] == "yes"]
            crude = (tot_no.R1.sum() * (len(tot_yes) - tot_yes.R1.sum())) / max(
                (len(tot_no) - tot_no.R1.sum()) * tot_yes.R1.sum(), 1e-9)
            mrows.append(dict(split=split, engine=eng, cue=cue, events=len(part),
                              no_cue=f"{int(tot_no.R1.sum())}/{len(tot_no)}", cue_yes=f"{int(tot_yes.R1.sum())}/{len(tot_yes)}",
                              crude_or_nocue_vs_cue=crude, mh_or_form_adjusted=orr, cmh_chi2=stat, cmh_p=p))
    return pd.DataFrame(rows), pd.DataFrame(mrows)


def main():
    test, chk_t = build("test", EVENTS / "fixed_test_events.csv")
    dev, chk_d = build("dev", EVENTS / "fixed_dev_events.csv")
    checks = pd.concat([chk_t, chk_d])
    checks.to_csv(OUT / "a_link_checks.csv", index=False, encoding="utf-8-sig")
    assert (test.linked == 1).all()
    den = pd.concat([denominators(test, "test"), denominators(dev, "dev")])
    den.to_csv(OUT / "a_cue_denominators.csv", index=False, encoding="utf-8-sig")
    # Compact side-by-side for name: cue_any=no vs cue_matched=yes
    side = []
    for split, dd in (("dev", dev), ("test", test)):
        for eng in ("transcribe2", "small", "large-v3"):
            for g in ("number", "name", "address", "email"):
                p = dd[(dd.engine == eng) & (dd.type_group == g)]
                for lab, q in (("cue_any_no", p[p.cue_any_stt == "no"]), ("cue_matched_no", p[p.cue_matched_stt == "no"]),
                               ("cue_matched_yes", p[p.cue_matched_stt == "yes"])):
                    side.append(dict(split=split, engine=eng, type_group=g, subset=lab, events=len(q),
                                     calls=q.call.nunique(), **{m: int(q[m].sum()) for m in METHODS}))
    pd.DataFrame(side).to_csv(OUT / "a_cue_side_by_side.csv", index=False, encoding="utf-8-sig")
    table, comps, ctrl = exp_b(test)
    table.to_csv(OUT / "b_bootstrap_rates.csv", index=False, encoding="utf-8-sig")
    comps.to_csv(OUT / "b_bootstrap_differences.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([dict(seed=SEED, reps=B, **ctrl)]).to_csv(OUT / "b_settings.csv", index=False)
    d_t, m_t = exp_d(test, "test")
    d_d, m_d = exp_d(dev, "dev")
    pd.concat([d_t, d_d]).to_csv(OUT / "d_form_by_cue.csv", index=False, encoding="utf-8-sig")
    pd.concat([m_t, m_d]).to_csv(OUT / "d_mantel_haenszel.csv", index=False, encoding="utf-8-sig")
    print(checks.to_string())


if __name__ == "__main__":
    main()
