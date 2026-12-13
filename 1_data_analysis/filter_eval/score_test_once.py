"""Score mask_transcript.py on the held-out half of the AI Hub counselling sample.

The module is identified by its SHA-256 before anything is read. Three settings are scored:
R1 (basic pattern), "slides" (the filter of frozen_filter/ with config/frozen_config.json)
and "improved" (all 14 improvements). R1 and "slides" must reproduce the event-level result
of frozen_filter/run_test_once.py (fixed_<split>_events.csv, read from PII_OUT if set, else
from frozen_filter/); if they do not, the script stops before the improved filter is scored.

Working data come from the folder named by PII_WORK (without it:
<root>/data/aihub_counsel/_work); code from 2_filter/, baseline/ and feature_ranking/.

    python -B -X utf8 score_test_once.py                       dry run on the development half, prints only
    python -B -X utf8 score_test_once.py --split test --confirm-test

The held-out run refuses to start a second time (test_started.json). It writes, to PII_OUT
if set, else next to this file, test_once_scores.csv and test_once_events.csv: counts and
hashed event IDs, no transcript text.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE_SHA256 = "8749724f086c98c19f9a2c240cc20ebf8df4b80e56ff1e8685c44f117f02ed41"
ENGINES = ("transcribe2", "small", "large-v3")
NAME_TYPES = ("고객 이름", "상담원 이름")


def heldout_rows(path, allowed=None):
    """Rows of the held-out half (calls whose ID hash is odd). Same reader as frozen_filter/run_test_once.py."""
    with path.open("rb") as stream:
        fields = next(csv.reader([stream.readline().decode("utf-8-sig")]))
        if fields[0] != "utt":
            raise ValueError("Expected utt as first column")
        for line in stream:
            utt = line.split(b",", 1)[0].strip(b'"').decode("ascii")
            call = utt.split("/")[2]
            keep = int(hashlib.md5(call.encode()).hexdigest(), 16) % 2 == 1
            keep = keep and (allowed is None or utt in allowed)
            parts = [line] if keep else []
            parity = line.count(b'"') % 2
            while parity:
                line = next(stream)
                parity ^= line.count(b'"') % 2
                if keep:
                    parts.append(line)
            if keep:
                records = list(csv.reader(io.StringIO(b"".join(parts).decode("utf-8"))))
                if len(records) != 1 or len(records[0]) != len(fields):
                    raise ValueError("Malformed record")
                row = dict(zip(fields, records[0]))
                if row.get("dataset_set", "test") != "test" or row.get("call", call) != call:
                    raise ValueError("Partition mismatch")
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=HERE.parents[1], help="project folder")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--confirm-test", action="store_true", help="confirms a run on the held-out test half")
    args = parser.parse_args()
    if (args.split == "test") != args.confirm_test:
        parser.error("The held-out run requires both --split test and --confirm-test")
    module_path = HERE.parents[1] / "2_filter" / "mask_transcript.py"
    if hashlib.sha256(module_path.read_bytes()).hexdigest() != MODULE_SHA256:
        raise RuntimeError("mask_transcript.py is not the version that was fixed for this measurement")
    scores_path, events_path = (Path(os.environ.get("PII_OUT", HERE)) / n for n in ("test_once_scores.csv", "test_once_events.csv"))
    if args.split == "test":
        if scores_path.exists() or events_path.exists():
            parser.error("A held-out result already exists")
        with (Path(os.environ.get("PII_OUT", HERE)) / "test_started.json").open("x", encoding="utf-8") as f:   # fails if it was started before
            json.dump({"started_utc": datetime.now(timezone.utc).isoformat(),
                       "mask_transcript_sha256": MODULE_SHA256}, f)

    work = Path(os.environ.get("PII_WORK", args.root / "data/aihub_counsel/_work"))
    archive = Path(os.environ.get("PII_OUT", HERE.parent / "frozen_filter"))
    sys.dont_write_bytecode = True
    for folder in (HERE.parents[1] / "2_filter", HERE.parent / "baseline", HERE.parent / "feature_ranking"):
        sys.path.insert(0, str(folder))
    import mask_transcript as mt
    import s3_mask
    from W5_inventory import dev_rows

    reader = dev_rows if args.split == "dev" else heldout_rows
    sample = {r["utt"]: r["kind"] for r in reader(work / "stage0/sample_list.csv")}
    hyp = {}
    for row in reader(work / "tr2/stt/stt_results.csv", sample):
        if (row["utt"], row["engine"]) in hyp:
            raise ValueError("Duplicate transcript key")
        hyp[row["utt"], row["engine"]] = row["hyp"]
    if set(hyp) != {(utt, engine) for utt in sample for engine in ENGINES}:
        raise ValueError("Incomplete transcript coverage")
    events = list(reader(work / "tr2/stage3/leak_table.csv", sample))
    texts = sorted(set(hyp.values()))
    entities = dict(zip(texts, mt._ner_entities(texts), strict=True))

    def event_id(row):
        return hashlib.sha256("\0".join(row[k] for k in ("utt", "engine", "type", "num_s", "value")).encode()).hexdigest()

    ids = [event_id(row) for row in events]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate event identifier")
    gold = defaultdict(list)
    for row in events:
        s, e = int(row["hyp_s"]), int(row["hyp_e"])
        if not (row["error"] == "누락" or e <= s):
            gold[row["utt"], row["engine"]].append((s, e, "annotation"))

    def decide(spans_of):
        masks = {}
        for text in texts:
            spans = spans_of(text)
            if any(not 0 <= s < e <= len(text) for s, e, _ in spans):
                raise ValueError("Mask outside transcript")
            masks[text] = s3_mask.maskset(spans, len(text))
        leaks = []
        for row in events:
            text = hyp[row["utt"], row["engine"]]
            s, e = int(row["hyp_s"]), int(row["hyp_e"])
            absent = row["error"] == "누락" or e <= s
            label, _ = s3_mask.judge(row["type"], row["value"], text, s, e, masks[text])
            leaks.append(int((not absent) and "누출" in label))
        return masks, leaks

    with (archive / f"fixed_{args.split}_events.csv").open(encoding="utf-8-sig", newline="") as f:
        archived = {r["event_id"]: r for r in csv.DictReader(f)}
    if set(archived) != set(ids):
        raise RuntimeError("The archived run covers a different set of events")

    results = {}
    for name, column, spans_of in (("R1", "R1", s3_mask.r1),
                                   ("slides", "FINAL", lambda t: mt._line_spans(t, entities[t], mt._SLIDES))):
        results[name] = decide(spans_of)
        differ = sum(leak != int(archived[i][column]) for i, leak in zip(ids, results[name][1]))
        print(f"{name}: {differ} of {len(ids)} event decisions differ from the archived {column} column", flush=True)
        if differ:
            raise RuntimeError("The archived result is not reproduced; the improved filter was not scored")
    results["improved"] = decide(lambda t: mt._line_spans(t, entities[t], mt._IMPROVED))

    records = []
    for name, (masks, leaks) in results.items():
        for engine in ENGINES:
            rows = [i for i, r in enumerate(events) if r["engine"] == engine]
            leaked = [events[i] for i in rows if leaks[i]]
            numeric = [i for i in rows if events[i]["type"] in s3_mask.NUMERIC]
            # A number written in digits only and split into four or more chunks.
            split4 = [i for i in numeric if events[i]["hyp_form"] == "숫자" and int(events[i]["hyp_chunks"]) >= 4]
            controls = [u for u, kind in sample.items() if kind == "control"]
            outside = 0
            for utt, kind in sample.items():
                if kind == "pii":
                    text = hyp[utt, engine]
                    inside = s3_mask.maskset(gold[utt, engine], len(text))
                    outside += sum(m and not g for m, g in zip(masks[text], inside))
            by_type = Counter(r["type"] for r in leaked)
            records.append({
                "split": args.split, "setting": name, "engine": engine, "events": len(rows), "leaks": len(leaked),
                "new_leaks_vs_slides": sum(leaks[i] and not results["slides"][1][i] for i in rows),
                "fixed_vs_slides": sum(results["slides"][1][i] and not leaks[i] for i in rows),
                "numeric_events": len(numeric), "numeric_leaks": sum(leaks[i] for i in numeric),
                "hangul_number_leaks": sum(leaks[i] for i in numeric if events[i]["hyp_form"] in ("한글", "혼합")),
                "split4_events": len(split4), "split4_leaks": sum(leaks[i] for i in split4),
                "name_leaks": sum(by_type[t] for t in NAME_TYPES),
                "address_leaks": by_type["주소"], "email_leaks": by_type["이메일"],
                "controls": len(controls),
                "masked_controls": sum(any(masks[hyp[u, engine]]) for u in controls),
                "masked_control_chars": sum(sum(masks[hyp[u, engine]]) for u in controls),
                "masked_outside_chars": outside,
                "mask_transcript_sha256": MODULE_SHA256,
            })
            print({k: v for k, v in records[-1].items() if k not in ("split", "mask_transcript_sha256")}, flush=True)
    if args.split == "dev":
        print("rehearsal on the development half: nothing written")
        return
    decisions = [{"event_id": i, "engine": r["engine"], "type": r["type"], "hyp_form": r["hyp_form"],
                  "hyp_chunks": r["hyp_chunks"], "R1": results["R1"][1][n], "slides": results["slides"][1][n],
                  "improved": results["improved"][1][n]} for n, (i, r) in enumerate(zip(ids, events))]
    for path, rows in ((events_path, decisions), (scores_path, records)):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(scores_path.name, events_path.name)


if __name__ == "__main__":
    main()
