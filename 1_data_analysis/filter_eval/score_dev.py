"""Score mask_transcript.py on the development half of the AI Hub counselling sample.

Only the development half is read (calls whose ID hash is even). The held-out half
is not read.

Inputs, in the working-data folder named by the environment variable PII_WORK
(without it: <root>/data/aihub_counsel/_work):

    stage0/sample_list.csv      sampled utterances
    tr2/stt/stt_results.csv     STT output, three engines
    tr2/stage3/leak_table.csv   annotated PII events

Code from the sibling folders: 2_filter/mask_transcript.py, baseline/s3_mask.py
(judge(): is an event still readable?) and feature_ranking/W5_inventory.py
(dev_rows(): development-half reader).

    python -B -X utf8 score_dev.py [--root <project folder>]

Writes dev_scores.csv to PII_OUT if set, else next to this file: counts only, no
transcript text.
"""
import argparse
import csv
import hashlib
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINES = ("transcribe2", "small", "large-v3")
NAME_TYPES = ("고객 이름", "상담원 이름")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=HERE.parents[1], help="project folder")
    args = parser.parse_args()
    work = Path(os.environ.get("PII_WORK", args.root / "data/aihub_counsel/_work"))
    sys.dont_write_bytecode = True
    for folder in (HERE.parents[1] / "2_filter", HERE.parent / "baseline", HERE.parent / "feature_ranking"):
        sys.path.insert(0, str(folder))
    import mask_transcript as mt
    import s3_mask
    from W5_inventory import dev_rows

    sample = {r["utt"]: r["kind"] for r in dev_rows(work / "stage0/sample_list.csv")}
    hyp = {(r["utt"], r["engine"]): r["hyp"] for r in dev_rows(work / "tr2/stt/stt_results.csv", sample)}
    events = list(dev_rows(work / "tr2/stage3/leak_table.csv", sample))
    texts = sorted(set(hyp.values()))
    entities = dict(zip(texts, mt._ner_entities(texts), strict=True))

    settings = {"slides": mt._SLIDES, "improved": mt._IMPROVED}
    settings.update({"slides+" + name: frozenset([name]) for name in mt.IMPROVEMENTS})
    settings.update({"improved-" + name: mt._IMPROVED - {name} for name in mt.IMPROVEMENTS})

    def decide(switches):
        masks = {t: s3_mask.maskset(mt._line_spans(t, entities[t], switches), len(t)) for t in texts}
        leaks, gold = {}, defaultdict(list)
        for i, row in enumerate(events):
            text = hyp[row["utt"], row["engine"]]
            s, e = int(row["hyp_s"]), int(row["hyp_e"])
            absent = row["error"] == "누락" or e <= s
            if not absent:
                gold[row["utt"], row["engine"]].append((s, e, "annotation"))
            label, _ = s3_mask.judge(row["type"], row["value"], text, s, e, masks[text])
            leaks[i] = (not absent) and "누출" in label
        return masks, leaks, gold

    base = None
    records = []
    for name, switches in settings.items():
        masks, leaks, gold = decide(switches)
        if base is None:
            base = leaks
        for engine in ENGINES:
            rows = [(i, r) for i, r in enumerate(events) if r["engine"] == engine]
            leaked = [r for i, r in rows if leaks[i]]
            numeric = [(i, r) for i, r in rows if r["type"] in s3_mask.NUMERIC]
            # A number written in digits only and split into four or more chunks.
            split4 = [i for i, r in numeric if r["hyp_form"] == "숫자" and int(r["hyp_chunks"]) >= 4]
            controls = [u for u, kind in sample.items() if kind == "control"]
            outside = 0
            for utt, kind in sample.items():
                if kind == "pii":
                    text = hyp[utt, engine]
                    inside = s3_mask.maskset(gold[utt, engine], len(text))
                    outside += sum(m and not g for m, g in zip(masks[text], inside))
            by_type = Counter(r["type"] for r in leaked)
            records.append({
                "setting": name, "engine": engine, "events": len(rows), "leaks": len(leaked),
                "new_leaks_vs_slides": sum(leaks[i] and not base[i] for i, _ in rows),
                "numeric_events": len(numeric),
                "numeric_leaks": sum(r["type"] in s3_mask.NUMERIC for r in leaked),
                "hangul_number_leaks": sum(r["type"] in s3_mask.NUMERIC and r["hyp_form"] in ("한글", "혼합")
                                           for r in leaked),
                "split4_events": len(split4), "split4_leaks": sum(leaks[i] for i in split4),
                "name_leaks": sum(by_type[t] for t in NAME_TYPES),
                "address_leaks": by_type["주소"], "email_leaks": by_type["이메일"],
                "controls": len(controls),
                "masked_controls": sum(any(masks[hyp[u, engine]]) for u in controls),
                "masked_control_chars": sum(sum(masks[hyp[u, engine]]) for u in controls),
                "masked_outside_chars": outside,
            })
        print(name, [(r["engine"], r["leaks"], r["masked_controls"]) for r in records[-3:]], flush=True)

    module = hashlib.sha256((HERE.parents[1] / "2_filter" / "mask_transcript.py").read_bytes()).hexdigest()
    for record in records:
        record["mask_transcript_sha256"] = module
    with (Path(os.environ.get("PII_OUT", HERE)) / "dev_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print("dev_scores.csv", module)


if __name__ == "__main__":
    main()
