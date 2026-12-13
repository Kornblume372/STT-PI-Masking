"""Development/test split by call ID, and counts of development labels.

dev_rows() reads the development half of a CSV without decoding held-out
(test) transcripts or annotations. main() writes summary counts.

Working data folder: environment variable PII_WORK (the aihub_counsel/_work folder).
Output folder: environment variable PII_OUT, or results/ next to this file.
"""
import csv
import hashlib
import io
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
DATA = Path(os.environ['PII_WORK'])
ROOT = DATA.parents[2]
RESULTS = Path(os.environ.get('PII_OUT', OUT / 'results'))
sys.path.insert(0, str(OUT.parent / 'baseline'))
from s3_mask import NUMERIC


def dev_rows(path, allowed=None):
    """Inspect only the non-sensitive leading ID before decoding an accepted record.

    The stage-0 generator splits by the MD5 parity of the call ID in the utt path.
    A skipped multiline CSV record is advanced by quote parity without decoding it.
    """
    with path.open('rb') as stream:
        fields = next(csv.reader([stream.readline().decode('utf-8-sig')]))
        assert fields[0] == 'utt'
        for first_line in stream:
            utt = first_line.split(b',', 1)[0].strip(b'"').decode('ascii')
            call = utt.split('/')[2]
            accept = int(hashlib.md5(call.encode()).hexdigest(), 16) % 2 == 0
            if allowed is not None:
                accept = accept and utt in allowed
            lines = [first_line] if accept else []
            line = first_line
            parity = line.count(b'"') % 2
            while parity:
                line = next(stream)
                parity ^= line.count(b'"') % 2
                if accept:
                    lines.append(line)
            if accept:
                parsed = list(csv.reader(io.StringIO(b''.join(lines).decode('utf-8'))))
                assert len(parsed) == 1 and len(parsed[0]) == len(fields)
                row = dict(zip(fields, parsed[0]))
                assert row.get('dataset_set', 'dev') == 'dev'
                assert row.get('call', call) == call
                yield row


def pairs(rows):
    return len({(r['type'], r['value']) for r in rows})


def main():
    s = {r['utt']: r for r in dev_rows(DATA / 'stage0' / 'sample_list.csv')}
    g = list(dev_rows(DATA / 'stage0' / 'pii_gold.csv'))
    h = list(dev_rows(DATA / 'tr2' / 'stt' / 'stt_results.csv', s))
    events = list(dev_rows(DATA / 'tr2' / 'stage3' / 'leak_table.csv', s))
    metrics = Counter()
    def count(name, value):
        metrics[name] = value
    def sizes(name, records):
        count(name + '.n', len(records))
        count(name + '.pairs', pairs(records))
        count(name + '.utts', len({r['utt'] for r in records}))
    count('sample.utts', len(s))
    count('sample.calls', len({r['call'] for r in s.values()}))
    for col in ['role', 'kind']:
        for v, n in Counter(r[col] for r in s.values()).items():
            count('sample.' + col + '.' + v, n)
    for k in ('pii', 'control'):
        count('sample.' + k + '.calls', len({r['call'] for r in s.values() if r['kind'] == k}))
        count('sample.' + k + '.with_gold', sum(int(r['n_gold']) > 0 for r in s.values() if r['kind'] == k))
    sampled = [r for r in g if r['in_sample'] == '1']
    numeric = [r for r in sampled if r['type'] in NUMERIC]
    sizes('gold.all_dev', g)
    sizes('gold.all_dev.numeric', [r for r in g if r['type'] in NUMERIC])
    sizes('gold.sampled', sampled)
    sizes('gold.sampled.numeric', numeric)
    sizes('gold.sampled.numeric.prev_cue', [r for r in numeric if r['cue_src'] == 'prev'])
    for typ in sorted({r['type'] for r in numeric}):
        sizes('gold.sampled.numeric.type.' + typ, [r for r in numeric if r['type'] == typ])
    indexed = {(r['utt'].rsplit('/', 1)[0], int(r['utt'].rsplit('/', 1)[1])): r for r in s.values()}
    def prev(r):
        stem, index = r['utt'].rsplit('/', 1)
        return indexed.get((stem, int(index) - 1))
    count('sample.with_previous_suffix', sum(prev(r) is not None for r in s.values()))
    count('sample.with_earlier_same_path', sum(any((r['utt'].rsplit('/', 1)[0], i) in indexed for i in range(int(r['utt'].rsplit('/', 1)[1]))) for r in s.values()))
    count('gold.sampled.numeric.prev_cue.with_previous_suffix', sum(prev(r) is not None for r in numeric if r['cue_src'] == 'prev'))
    turns = {(r['split'], r['domain'], r['call'], int(r['utt'].rsplit('/', 1)[1])) for r in s.values()}
    count('sample.distinct_split_domain_call_suffix', len(turns))
    count('sample.previous_suffix_any_path', sum((split, domain, call, n - 1) in turns for split, domain, call, n in turns))
    # Any training/assessment split keeping both calls and digit strings disjoint
    # must assign each connected component to a single side.
    graph = defaultdict(set)
    for r in numeric:
        call = ('call', r['call'])
        value = ('value', r['value'])
        graph[call].add(value)
        graph[value].add(call)
    component = {}
    for node in graph:
        if node in component:
            continue
        stack = [node]
        while stack:
            here = stack.pop()
            if here not in component:
                component[here] = node
                stack.extend(graph[here] - component.keys())
    size = Counter(component[('call', r['call'])] for r in numeric)
    count('gold.sampled.numeric.call_value_components', len(size))
    count('gold.sampled.numeric.largest_component_events', max(size.values()))
    engines = {r['engine'] for r in h}
    assert len(engines) == 3
    h_keys = {(r['utt'], r['engine']) for r in h}
    assert len(h_keys) == len(h)
    count('sample.utts_with_all_three', sum(all((u, e) in h_keys for e in engines) for u in s))
    for e in engines:
        he = [r for r in h if r['engine'] == e]
        count('stt.' + e + '.utts', len(he))
        count('stt.' + e + '.empty', sum(not r['hyp'].strip() for r in he))
        ctrl = [r for r in he if s[r['utt']]['kind'] == 'control']
        count('stt.' + e + '.controls', len(ctrl))
        count('stt.' + e + '.control_chars', sum(len(r['hyp']) for r in ctrl))
        ev = [r for r in events if r['engine'] == e and r['type'] in NUMERIC]
        assert len(ev) == len(numeric)
        for form in sorted({r['hyp_form'] for r in ev}):
            rows = [r for r in ev if r['hyp_form'] == form]
            prefix = 'events.' + e + '.' + form
            sizes(prefix, rows)
            count(prefix + '.absent', sum(r['error'] == '누락' or int(r['hyp_e']) <= int(r['hyp_s']) for r in rows))
            for tool in ['R1', 'R2', 'R3']:
                leaks = [r for r in rows if r['leak_' + tool] == '1']
                count(prefix + '.' + tool + '.leaks', len(leaks))
                count(prefix + '.' + tool + '.leak_pairs', pairs(leaks))
    with (ROOT / 'data' / 'dasancalldial' / 'train.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            text = r['STT인식문']
            metrics['dasan.train.utts'] += 1
            if text.strip() and not re.search(r'\*{3}|O{3}', text):
                metrics['dasan.train.nonempty_unmarked.utts'] += 1
                metrics['dasan.train.nonempty_unmarked.chars'] += len(text)
    with (RESULTS / 'W5_inventory.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'count'])
        writer.writerows(sorted(metrics.items()))


if __name__ == '__main__':
    main()
