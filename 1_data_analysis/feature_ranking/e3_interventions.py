"""Paired, gold-localized development interventions. No raw text is written.

Also provides load(), evaluate_text() and write(), which e3_ranking.py uses.
Output folder: environment variable PII_OUT, or results/ next to this file.
"""
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("PII_OUT", HERE / "results"))
sys.path.insert(0, str(HERE.parent / "baseline"))
from W5_inventory import DATA, dev_rows
from kornum import DIG, canon_digits
from s3_mask import NUMERIC, judge, maskset, r1, r3

ENGINES = ("transcribe2", "small", "large-v3")
METHODS = {"R1": r1, "R3": r3}
KOREAN = "공일이삼사오육칠팔구"
TOKEN = re.compile("|".join(sorted(DIG, key=len, reverse=True)))
ARABIC_SPAN = re.compile(r"[0-9](?:[0-9\s,.-]*[0-9])?")


def write(name, rows):
    rows = list(rows)
    with (RESULTS / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load():
    samples = {r["utt"]: r["call"] for r in dev_rows(DATA / "stage0/sample_list.csv")}
    texts = {(r["utt"], r["engine"]): r["hyp"]
             for r in dev_rows(DATA / "tr2/stt/stt_results.csv", samples)}
    events = [r for r in dev_rows(DATA / "tr2/stage3/leak_table.csv", samples)
              if r["type"] in NUMERIC]
    keys = [(r["utt"], r["engine"], r["type"], r["num_s"], r["value"]) for r in events]
    assert len(set(keys)) == len(keys)
    return samples, texts, events


def interventions(raw, form, value):
    if form == "한글":
        # Substitute each spoken digit in situ, preserving every separator.
        converted = TOKEN.sub(lambda m: DIG[m[0]], raw)
        if not ARABIC_SPAN.fullmatch(converted) or converted == raw:
            return "non_serial_or_other_text", {}
        digits = re.sub(r"\D", "", converted)
        variants = {"ko_to_digits_keep_separators": converted}
    elif form == "숫자":
        if not ARABIC_SPAN.fullmatch(raw):
            return "contains_units_or_other_text", {}
        digits = re.sub(r"\D", "", raw)
        if raw == digits:
            words = [KOREAN[int(d)] for d in digits]
            variants = {
                "digits_joined_to_ko_joined": "".join(words),
                "digits_joined_to_ko_comma": ", ".join(words),
                "digits_joined_to_digits_comma": ", ".join(digits),
            }
        else:
            variants = {"digits_split_to_digits_joined": digits}
    else:
        return "mixed_form_outside_design", {}
    if len(digits) < 2:
        return "fewer_than_two_digits", {}
    # Never correct an STT digit, supply a missing digit, or change leading zeros.
    if digits != value or canon_digits(raw) != value:
        return "observed_digits_differ_from_gold", {}
    return "eligible", variants


def evaluate_text(text, start, end, row, tool):
    bits = maskset(METHODS[tool](text), len(text))
    status, _ = judge(row["type"], row["value"], text, start, end, bits)
    return int("누출" in status)


def main():
    calls, texts, events = load()
    reasons = Counter()
    observations = defaultdict(list)
    for r in events:
        engine, form = r["engine"], r["hyp_form"]
        original = texts[r["utt"], engine]
        start, end = int(r["hyp_s"]), int(r["hyp_e"])
        assert 0 <= start <= end <= len(original)
        raw = original[start:end]
        assert raw == r["hyp_span"]
        reason, variants = interventions(raw, form, r["value"])
        if r["error"] == "누락" or start == end:
            reason, variants = "omission", {}
        reasons[engine, form, reason] += 1
        for name, variant in variants.items():
            assert canon_digits(variant) == canon_digits(raw) == r["value"]
            changed = original[:start] + variant + original[end:]
            new_end = start + len(variant)
            assert changed[:start] == original[:start] and changed[new_end:] == original[end:]
            for tool in METHODS:
                before = evaluate_text(original, start, end, r, tool)
                assert before == int(r["leak_" + tool])
                after = evaluate_text(changed, start, new_end, r, tool)
                item = (calls[r["utt"]], (r["type"], r["value"]), before, after)
                observations[engine, name, tool, "all_eligible"].append(item)
                if name == "digits_split_to_digits_joined":
                    style = "all_chunks_single_digit" if all(len(x) == 1 for x in re.findall(r"\d+", raw)) else "contains_multidigit_chunk"
                    observations[engine, name, tool, style].append(item)
    rows = []
    for (engine, name, tool, subset), items in sorted(observations.items()):
        transitions = Counter((a, b) for _, _, a, b in items)
        n = len(items)
        before = sum(a for _, _, a, _ in items)
        after = sum(b for _, _, _, b in items)
        rows.append(dict(engine=engine, intervention=name, method=tool, subset=subset,
                         events=n, calls=len({c for c, *_ in items}),
                         distinct_pairs=len({p for _, p, _, _ in items}),
                         leaks_before=before, leaks_after=after, delta=after-before,
                         delta_percentage_points=round(100*(after-before)/n, 4),
                         blocked_to_leak=transitions[0, 1], leak_to_blocked=transitions[1, 0],
                         blocked_both=transitions[0, 0], leaked_both=transitions[1, 1]))
    write("e3_interventions.csv", rows)
    write("e3_eligibility.csv", (dict(engine=e, form=f, reason=r, events=n)
                                for (e, f, r), n in sorted(reasons.items())))


if __name__ == "__main__":
    main()
