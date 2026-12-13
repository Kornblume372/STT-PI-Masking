"""Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0, 오픈 가중치) 로컬 전사.
Whisper 실행(run_stt_main.py)과 같은 4,072발화, 같은 조건(한국어 고정, 16kHz, 발화 단위, 프롬프트 없음, greedy 대신 beam 5)을 맞춘다.
- 입력: $PII_WORK/stage0/sample_list.csv, $PII_WORK/stt/wav/*.wav (extract_wavs.py 결과)
- 출력: $PII_WORK/stt_cohere/hyp_<tag>.csv (utt,engine,hyp,audio_sec,proc_sec), run.log, run_meta.json, stt_results.csv
- 재개: 이미 쓴 발화는 건너뛴다. --limit N 으로 시험.
사용: python -I run_stt_cohere.py [--model CohereLabs/cohere-transcribe-2.0] [--tag transcribe2] [--batch 8] [--beams 5] [--limit N]
"""
import os, csv, json, time, argparse, platform, subprocess, threading
import numpy as np, soundfile as sf, torch, transformers
from scipy.signal import resample_poly
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='CohereLabs/cohere-transcribe-2.0'); ap.add_argument('--tag', default='transcribe2')
ap.add_argument('--batch', type=int, default=8); ap.add_argument('--beams', type=int, default=5)
ap.add_argument('--mode', default='verbatim'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--out', default=None)
a = ap.parse_args()
work = os.environ['PII_WORK']
out = a.out or os.path.join(work, 'stt_cohere'); os.makedirs(out, exist_ok=True)
R = list(csv.DictReader(open(os.path.join(work, 'stage0', 'sample_list.csv'), encoding='utf-8-sig')))
utts = [r['utt'] for r in R][: a.limit or None]
wav = lambda u: os.path.join(work, 'stt', 'wav', u.replace('/', '_') + '.wav')
logf = open(os.path.join(out, 'run.log'), 'a', encoding='utf-8')
def log(m):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + m; print(line, flush=True); logf.write(line + '\n'); logf.flush()
def load16k(p):
    x, sr = sf.read(p, dtype='float32')
    if x.ndim > 1: x = x.mean(1)
    return resample_poly(x, 16000, sr).astype(np.float32) if sr != 16000 else x

peak = [0]; stop = [False]
def mon():
    while not stop[0]:
        try: peak[0] = max(peak[0], int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits']).split()[0]))
        except Exception: pass
        time.sleep(2)
threading.Thread(target=mon, daemon=True).start()

part = os.path.join(out, f'hyp_{a.tag}.csv')
done = {r['utt'] for r in csv.DictReader(open(part, encoding='utf-8-sig'))} if os.path.exists(part) else set()
todo = [u for u in utts if u not in done]
log(f'start: model={a.model} tag={a.tag} utts={len(utts)} done={len(done)} todo={len(todo)} batch={a.batch} beams={a.beams} mode={a.mode}')
t0 = time.time()
proc = AutoProcessor.from_pretrained(a.model)
model = AutoModelForSpeechSeq2Seq.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda').eval()
log(f'model loaded {time.time()-t0:.1f}s')

new = not os.path.exists(part)
f = open(part, 'a', encoding='utf-8-sig' if new else 'utf-8', newline=''); w = csv.writer(f)
if new: w.writerow(['utt', 'engine', 'hyp', 'audio_sec', 'proc_sec'])
ta = tp = 0.0; t_start = time.time(); n = 0
for i in range(0, len(todo), a.batch):
    B = todo[i:i + a.batch]; X = [load16k(wav(u)) for u in B]
    s = time.time()
    try:
        inp = proc.apply_transcription_request(X, language='ko', transcript_mode=a.mode).to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            o = model.generate(**inp, num_beams=a.beams, max_new_tokens=448)
        H = proc.decode(o, skip_special_tokens=True, audio_chunk_index=inp['audio_chunk_index'])
    except Exception as e:
        log(f'ERROR batch {B[0]}..: {e!r}'); torch.cuda.empty_cache(); continue
    pt = (time.time() - s) / len(B)
    for u, x, h in zip(B, X, H):
        au = len(x) / 16000; ta += au; tp += pt
        w.writerow([u, a.tag, (h or '').strip(), round(au, 3), round(pt, 3)])
    f.flush(); n += len(B)
    if n % 200 < a.batch or n == len(todo):
        el = time.time() - t_start
        log(f'{n}/{len(todo)}  x{ta/tp:.1f} realtime  elapsed {el/60:.1f}m  eta {el/n*(len(todo)-n)/60:.1f}m  peakVRAM {peak[0]}MiB')
f.close(); stop[0] = True

metap = os.path.join(out, 'run_meta.json')
meta = json.load(open(metap, encoding='utf-8')) if os.path.exists(metap) else {}
meta.update({'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__,
             'model': a.model, 'dtype': 'bfloat16', 'decode': {'language': 'ko', 'transcript_mode': a.mode, 'num_beams': a.beams, 'batch': a.batch},
             'resample': 'scipy.signal.resample_poly 8k->16k', 'n_utts': len(utts)})
meta.setdefault('engines', {})[a.tag] = {'audio_sec': round(ta, 1), 'proc_sec': round(tp, 1), 'x_realtime': round(ta / tp, 2) if tp else None,
                                          'peak_vram_mib': peak[0], 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}
json.dump(meta, open(metap, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
us = set(utts)
rows = [(r['utt'], r['engine'], r['hyp']) for r in csv.DictReader(open(part, encoding='utf-8-sig')) if r['utt'] in us]
with open(os.path.join(out, 'stt_results.csv'), 'w', encoding='utf-8-sig', newline='') as g:
    cw = csv.writer(g); cw.writerow(['utt', 'engine', 'hyp']); cw.writerows(rows)
log(f'finished: {len(rows)} rows, empty hyp {sum(1 for r in rows if not r[2])} -> stt_results.csv')
