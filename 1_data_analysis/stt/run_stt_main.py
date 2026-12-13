"""본 STT 실행: sample_list.csv의 4,072발화를 Whisper large-v3, small 순서로 받아쓴다.
- 엔진별 중간 파일 hyp_<engine>.csv에 한 줄씩 저장(flush). 다시 실행하면 끝난 발화는 건너뛴다(재개).
- 입력: $PII_WORK/stage0/sample_list.csv, $PII_WORK/stt/wav/*.wav (extract_wavs.py 결과). 출력 폴더: $PII_WORK/stt/
- 진행 로그 run.log, 실행 정보 run_meta.json, 최종 stt_results.csv(utt,engine,hyp).
- 설정: 한국어 고정, beam 5, temperature 0, 이전 문맥 없음, 초기 프롬프트 없음, VAD 없음, 8k→16k(resample_poly).
사용: python -I run_stt_main.py [--engines large-v3,small] [--limit N]
"""
import os,sys,csv,json,time,site,argparse,subprocess,threading,platform
for sp in site.getsitepackages():
    for sub in ('cublas','cudnn','cuda_nvrtc'):
        p=os.path.join(sp,'nvidia',sub,'bin')
        if os.path.isdir(p): os.add_dll_directory(p); os.environ['PATH']=p+os.pathsep+os.environ['PATH']
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING','1')
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
import faster_whisper, ctranslate2
from faster_whisper import WhisperModel

ap=argparse.ArgumentParser(); ap.add_argument('--engines',default='large-v3,small')
ap.add_argument('--compute_type',default='float16'); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--out',default=None)
a=ap.parse_args()
base=os.environ['PII_WORK']; work=os.path.join(base,'stt')
out=a.out or work; os.makedirs(out,exist_ok=True)
R=list(csv.DictReader(open(os.path.join(base,'stage0','sample_list.csv'),encoding='utf-8-sig')))
utts=[r['utt'] for r in R][: a.limit or None]
wav=lambda u: os.path.join(work,'wav',u.replace('/','_')+'.wav')
KW=dict(language='ko',task='transcribe',beam_size=5,temperature=0.0,condition_on_previous_text=False,initial_prompt=None,vad_filter=False,without_timestamps=False)
logf=open(os.path.join(out,'run.log'),'a',encoding='utf-8')
def log(m):
    line=time.strftime('%Y-%m-%d %H:%M:%S ')+m; print(line,flush=True); logf.write(line+'\n'); logf.flush()
def load16k(p):
    x,sr=sf.read(p,dtype='float32')
    if x.ndim>1: x=x.mean(1)
    return resample_poly(x,16000,sr).astype(np.float32) if sr!=16000 else x
peak=[0]; stop=[False]
def mon():
    while not stop[0]:
        try: peak[0]=max(peak[0],int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']).split()[0]))
        except Exception: pass
        time.sleep(2)
threading.Thread(target=mon,daemon=True).start()
metap=os.path.join(out,'run_meta.json')
meta=json.load(open(metap,encoding='utf-8')) if os.path.exists(metap) else {}
meta.update({'python':platform.python_version(),'faster_whisper':faster_whisper.__version__,'ctranslate2':ctranslate2.__version__,
             'compute_type':a.compute_type,'decode':{k:v for k,v in KW.items()},'resample':'scipy.signal.resample_poly 8k->16k','n_utts':len(utts)})
meta.setdefault('engines',{})
log(f'start: {len(utts)} utts, engines={a.engines}')
for eng in a.engines.split(','):
    part=os.path.join(out,f'hyp_{eng}.csv')
    done=set()
    if os.path.exists(part):
        done={r['utt'] for r in csv.DictReader(open(part,encoding='utf-8-sig'))}
    todo=[u for u in utts if u not in done]
    log(f'[{eng}] done={len(done)} todo={len(todo)}')
    if not todo: continue
    t0=time.time(); model=WhisperModel(eng,device='cuda',compute_type=a.compute_type); log(f'[{eng}] model loaded {time.time()-t0:.1f}s')
    new=not os.path.exists(part)
    f=open(part,'a',encoding='utf-8-sig' if new else 'utf-8',newline=''); w=csv.writer(f)
    if new: w.writerow(['utt','engine','hyp','audio_sec','proc_sec','avg_logprob_min','no_speech_prob_max','compression_ratio_max'])
    peak[0]=0; ta=0.0; tp=0.0; t_start=time.time()
    for i,u in enumerate(todo,1):
        x=load16k(wav(u)); s=time.time()
        try:
            segs,_=model.transcribe(x,**KW); segs=list(segs)
            hyp=' '.join(g.text.strip() for g in segs).strip()
            lp=min((g.avg_logprob for g in segs),default=''); ns=max((g.no_speech_prob for g in segs),default=''); cr=max((g.compression_ratio for g in segs),default='')
        except Exception as e:
            log(f'[{eng}] ERROR {u}: {e!r}'); continue
        pt=time.time()-s; au=len(x)/16000; ta+=au; tp+=pt
        w.writerow([u,eng,hyp,round(au,3),round(pt,3),lp,ns,cr]); f.flush()
        if i%100==0 or i==len(todo):
            el=time.time()-t_start; eta=el/i*(len(todo)-i)
            log(f'[{eng}] {i}/{len(todo)}  x{ta/tp:.1f} realtime  elapsed {el/60:.1f}m  eta {eta/60:.1f}m  peakVRAM {peak[0]}MiB')
    f.close()
    meta['engines'][eng]={'audio_sec':round(ta,1),'proc_sec':round(tp,1),'x_realtime':round(ta/tp,2) if tp else None,'peak_vram_mib':peak[0],'finished':time.strftime('%Y-%m-%d %H:%M:%S')}
    json.dump(meta,open(metap,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
    del model
stop[0]=True
# 최종 3열 CSV
rows=[]
for eng in a.engines.split(','):
    p=os.path.join(out,f'hyp_{eng}.csv')
    if os.path.exists(p): rows+=[(r['utt'],r['engine'],r['hyp']) for r in csv.DictReader(open(p,encoding='utf-8-sig')) if r['utt'] in set(utts)]
with open(os.path.join(out,'stt_results.csv'),'w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f); w.writerow(['utt','engine','hyp']); w.writerows(rows)
empty=sum(1 for r in rows if not r[2]); log(f'finished: {len(rows)} rows, empty hyp {empty} -> stt_results.csv')
