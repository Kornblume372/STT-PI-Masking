"""3·5단계 요약: 도구별 누출률(전체·STT로 인한)과 과잉 마스킹률을 엔진·개발/시험별로 표로 낸다.
사용: python -I s3_eval.py <leak_table.csv> <출력 summary.csv>"""
import csv,sys,collections
L=list(csv.DictReader(open(sys.argv[1],encoding='utf-8-sig')))
tools=[k[4:] for k in L[0] if k.startswith('ref_') and 'leak_'+k[4:] in L[0]]
om={(r['text'],r['tool']):r for r in csv.DictReader(open(sys.argv[1].replace('.csv','_overmask.csv'),encoding='utf-8-sig'))}
rows=[]
for eng in sorted(set(r['engine'] for r in L)):
    for ds in('dev','test','all'):
        X=[r for r in L if r['engine']==eng and (ds=='all' or r['dataset_set']==ds)]
        for t in tools:
            n=len(X); leak=sum(int(r['leak_'+t]) for r in X); full=sum(1 for r in X if r['hyp_'+t]=='완전 누출')
            blk=sum(1 for r in X if r['ref_'+t]=='차단'); sc=sum(int(r['stt_caused_'+t]) for r in X)
            rows.append(dict(engine=eng,set=ds,tool=t,n=n,leak_any=leak,leak_rate=round(leak/n,4),leak_full_rate=round(full/n,4),ref_blocked=blk,stt_caused=sc,stt_caused_rate=round(sc/max(1,blk),4),overmask_utt_rate=om.get((eng,t),{}).get('masked_utt_rate',''),overmask_char_rate=om.get((eng,t),{}).get('masked_char_rate','')))
with open(sys.argv[2],'w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for r in rows:
    if r['set']!='all': print(r['engine'],r['set'],r['tool'],'leak %.1f%%'%(100*r['leak_rate']),'stt %.1f%%'%(100*r['stt_caused_rate']),'over',r['overmask_utt_rate'])
