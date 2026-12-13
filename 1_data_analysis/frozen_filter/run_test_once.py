"""Score the baseline rules and the filter on one split of the AI Hub sample. Development is the default. Run with -B -X utf8."""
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
# PII_WORK: the AI Hub working-data folder. PII_OUT: where results, cache/ and temp/ go
# (default: this folder).
ORCHESTRA = Path(os.environ.get("PII_OUT", HERE))
WORK = Path(os.environ["PII_WORK"])
OUTPUT_DIRECTORY = ORCHESTRA
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "feature_ranking"))
sys.path.insert(0, str(HERE.parent / "baseline"))
from W5_inventory import dev_rows
import s3_mask


def heldout_rows(path, allowed=None):
    """Complement the dev reader's call partition. Only decode accepted CSV records."""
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


def score(reader, split, config):
    from e2_ner import infer_entities, select_spans
    from mask_new import filter_spans, serial_spans

    sample = {r["utt"]: r["kind"] for r in reader(WORK / "stage0/sample_list.csv")}
    hyp = {}
    for row in reader(WORK / "tr2/stt/stt_results.csv", sample):
        key = (row["utt"], row["engine"])
        if key in hyp:
            raise ValueError("Duplicate transcript key")
        hyp[key] = row["hyp"]
    engines = {"transcribe2", "small", "large-v3"}
    if set(hyp) != {(utt, engine) for utt in sample for engine in engines}:
        raise ValueError("Incomplete transcript coverage")
    controls = [key for key in hyp if sample[key[0]] == "control"]
    events = list(reader(WORK / "tr2/stage3/leak_table.csv", sample))
    event_index = Counter((r["engine"], r["utt"], r["type"], r["value"]) for r in events)
    populations = [Counter({k[1:]: n for k, n in event_index.items() if k[0] == engine})
                   for engine in sorted(engines)]
    if not events or not controls or not all(p == populations[0] for p in populations):
        raise ValueError("Different or empty evaluation populations")
    texts = sorted(set(hyp.values()))
    methods = ("R1", "R2", "R3", "R4", "R4+D001", "FINAL")
    masks = {}
    for text, entities in zip(texts, infer_entities(texts), strict=True):
        ps_lc = select_spans(entities, labels="PS+LC")
        spans = {"R1": s3_mask.r1(text), "R2": s3_mask.r2(text), "R3": s3_mask.r3(text)}
        spans["R4"] = spans["R3"] + list(ps_lc)
        spans["R4+D001"] = spans["R4"] + serial_spans(text, 3, False, False)
        spans["FINAL"] = filter_spans(text, entities, config["settings"])
        masks[text] = {}
        for method, intervals in spans.items():
            if any(not 0 <= s < e <= len(text) for s, e, _ in intervals):
                raise ValueError("Mask outside transcript")
            masks[text][method] = s3_mask.maskset(intervals, len(text))
    control_counts = defaultdict(Counter)
    for key in controls:
        for method, bits in masks[hyp[key]].items():
            control_counts[key[1], method].update(controls=1, masked_utts=int(any(bits)),
                                                   chars=len(bits), masked_chars=sum(bits))
    decisions = []
    gold_spans = defaultdict(list)
    counts, unique, leaked = defaultdict(Counter), defaultdict(set), defaultdict(set)
    for row in events:
        engine, form = row["engine"], row["hyp_form"]
        text = hyp[row["utt"], engine]
        s, e = int(row["hyp_s"]), int(row["hyp_e"])
        if not 0 <= s <= e <= len(text):
            raise ValueError("Event outside transcript")
        absent = row["error"] == "누락" or e <= s
        pair = row["type"], row["value"]
        if not absent:
            gold_spans[row["utt"], engine].append((s, e, "annotation"))
        identity = [row[k] for k in ("utt", "engine", "type", "num_s", "value")]
        event = dict(event_id=hashlib.sha256("\0".join(identity).encode()).hexdigest(),
                     engine=engine, type=row["type"], hyp_form=form, hyp_chunks=row["hyp_chunks"])
        for method in methods:
            label, _ = s3_mask.judge(*pair, text, s, e, masks[text][method])
            leak = not absent and "누출" in label
            event[method] = int(leak)
            if method in ("R1", "R2", "R3") and leak != bool(int(row["leak_" + method])):
                raise ValueError(f"Archived {method} result differs")
            groups = [("all_pii", "ALL"), ("type", row["type"])]
            if row["type"] in s3_mask.NUMERIC:
                groups.extend((("numeric_form", "ALL"), ("numeric_form", form)))
            for scope, bucket in groups:
                key = engine, method, scope, bucket
                counts[key].update(events=1, leaks=int(leak), omissions=int(absent))
                unique[key].add(pair)
                if leak:
                    leaked[key].add(pair)
        decisions.append(event)
    if len({row["event_id"] for row in decisions}) != len(events):
        raise ValueError("Duplicate event identifier")
    outside = defaultdict(Counter)
    for (utt, engine), text in hyp.items():
        if sample[utt] != "pii":
            continue
        gold_bits = s3_mask.maskset(gold_spans[utt, engine], len(text))
        for method, bits in masks[text].items():
            outside[engine, method].update(outside_chars=len(text)-sum(gold_bits),
                masked_outside_chars=sum(b and not g for b, g in zip(bits, gold_bits)))
    records = []
    for key, count in sorted(counts.items()):
        engine, method, scope, form = key
        ctrl = control_counts[engine, method]
        records.append(dict(split=split, engine=engine, method=method, scope=scope, group=form, **count,
                   distinct_pairs=len(unique[key]), distinct_leaked_pairs=len(leaked[key]),
                   **ctrl, **outside[engine, method],
                   control_utt_pct=round(100 * ctrl["masked_utts"] / ctrl["controls"], 5),
                   control_char_pct=round(100 * ctrl["masked_chars"] / ctrl["chars"], 5)))
    return records, decisions


def stage_csv(path, records):
    temporary = path.with_suffix(".pending")
    with temporary.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return temporary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--confirm-test", action="store_true", help="Confirms a run on the held-out test half")
    args = parser.parse_args()
    if (args.split == "test") != args.confirm_test:
        parser.error("Held-out scoring requires both --split test and --confirm-test")
    for name, location in {"HF_HOME": "cache/hf", "TORCH_HOME": "cache/torch",
                           "MPLCONFIGDIR": "cache/mpl", "TEMP": "temp", "TMP": "temp"}.items():
        os.environ[name] = str(ORCHESTRA / location)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    config_bytes = (HERE.parent / "config" / "frozen_config.json").read_bytes()
    digest = hashlib.sha256(config_bytes).hexdigest()
    if (HERE.parent / "config" / "frozen_config.sha256").read_text(encoding="ascii").split() != [digest, "frozen_config.json"]:
        raise RuntimeError("Frozen configuration digest mismatch")
    config = json.loads(config_bytes)
    frozen_directory = Path(config["source_directory"])
    for path, expected in config["implementation_sha256"].items():
        original = Path(path)
        location = (HERE / original.relative_to(frozen_directory) if original.is_relative_to(frozen_directory)
                    else HERE.parent / {"data/aihub_counsel/_work/scripts": "baseline",
                                        "_orchestra/results/T001": "feature_ranking"}[original.parent.as_posix()] / original.name)
        if hashlib.sha256(location.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen implementation changed: {path}")
    output = OUTPUT_DIRECTORY / f"fixed_{args.split}.csv"
    event_output = OUTPUT_DIRECTORY / f"fixed_{args.split}_events.csv"
    if args.split == "test":
        if output.exists() or event_output.exists():
            parser.error("A held-out result already exists")
        with (OUTPUT_DIRECTORY / "test_started.json").open("x", encoding="utf-8") as f:
            json.dump({"started_utc": datetime.now(timezone.utc).isoformat(),
                       "config_sha256": digest}, f)
    reader = dev_rows if args.split == "dev" else heldout_rows
    records, decisions = score(reader, args.split, config)
    summary_tmp = stage_csv(output, records)
    events_tmp = stage_csv(event_output, decisions)
    events_tmp.replace(event_output)
    summary_tmp.replace(output)
    print(output.name, event_output.name)


if __name__ == "__main__":
    main()
