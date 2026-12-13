"""AI Hub 라벨 zip(Validation D60~D62, Training D61)에서 발화 문장과 화자 정보를 읽어 pickle로 저장한다.
사용: python -I s0_load.py <AI Hub 원본 폴더(Training/, Validation/가 있는 곳)> <출력 base.pkl>"""
import zipfile,json,pickle,sys,os
base=sys.argv[1]; out=sys.argv[2]
Z=[('valid','Validation/[라벨]KtelSpeech_valid_D60_label_0.zip'),('valid','Validation/[라벨]KtelSpeech_valid_D61_label_0.zip'),('valid','Validation/[라벨]KtelSpeech_valid_D62_label_0.zip'),('train','Training/[라벨]KtelSpeech_train_D61_label_0.zip')]
rows=[]
for split,p in Z:
  z=zipfile.ZipFile(os.path.join(base,p)); names=set(z.namelist())
  for n in sorted(names):
    if not n.endswith('.json'): continue
    d=json.loads(z.read(n).decode('utf-8-sig'))['dataSet']; ti=d['typeInfo']
    sp={s['id']:s for s in ti['speakers']}
    for i,x in enumerate(d['dialogs']):
      tp=x['textPath'].replace('KtelSpeech/','')
      if tp not in names: continue
      s=sp.get(x['speaker'],{})
      rows.append(dict(split=split,domain=ti['category'],call=tp.split('/')[2],utt=tp[:-4],order=i,speaker=x['speaker'],role=s.get('type'),gender=s.get('gender'),age=s.get('age'),residence=s.get('residence'),raw=z.read(tp).decode('utf-8-sig','replace').strip()))
pickle.dump(rows,open(out,'wb'))
import collections; print(len(rows),collections.Counter((r['split'],r['domain']) for r in rows), len(set(r['call'] for r in rows if r['split']=='train')))
