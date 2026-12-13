"""표본 wav 4,072개를 sample_list.csv 기준으로 zip에서 꺼내고 CRC를 확인한다. 원본 zip은 읽기만.
사용: python -I extract_wavs.py <AI Hub 원본 폴더(Training/, Validation/가 있는 곳)>
입력 $PII_WORK/stage0/sample_list.csv, 출력 $PII_WORK/stt/wav/, $PII_WORK/stt/extract_report.json"""
import csv,os,sys,zipfile,time,json
import soundfile as sf
root=sys.argv[1]
base=root
out=os.path.join(os.environ['PII_WORK'],'stt','wav')
os.makedirs(out,exist_ok=True)
R=list(csv.DictReader(open(os.path.join(os.environ['PII_WORK'],'stage0','sample_list.csv'),encoding='utf-8-sig')))
zs={}; missing=[]; bad=[]; n=0; dur=0.0; sr=set(); t0=time.time()
for r in R:
    zp=os.path.join(base,*r['wav_zip'].split('/'))
    zf=zs.get(zp) or zs.setdefault(zp,zipfile.ZipFile(zp))
    dst=os.path.join(out,r['utt'].replace('/','_')+'.wav')
    try:
        data=zf.read(r['wav_path'])   # CRC 검사 포함
    except KeyError: missing.append(r['utt']); continue
    except zipfile.BadZipFile as e: bad.append((r['utt'],str(e))); continue
    if not os.path.exists(dst) or os.path.getsize(dst)!=len(data):
        open(dst,'wb').write(data)
    i=sf.info(dst); dur+=i.duration; sr.add(i.samplerate); n+=1
rep={'listed':len(R),'extracted':n,'missing':missing,'crc_bad':bad,'audio_hours':round(dur/3600,3),'samplerates':sorted(sr),'sec':round(time.time()-t0,1),
     'by_zip':{z:sum(1 for r in R if r['wav_zip']==z) for z in sorted(set(r['wav_zip'] for r in R))}}
json.dump(rep,open(os.path.join(os.environ['PII_WORK'],'stt','extract_report.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=1)
print(json.dumps({k:(v if not isinstance(v,list) or len(v)<5 else len(v)) for k,v in rep.items() if k!='by_zip'}))
