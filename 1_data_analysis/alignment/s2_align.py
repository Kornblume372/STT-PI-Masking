"""2단계: 정답문과 STT 출력을 글자 단위로 정렬하고, 개인정보 자리마다 오류 유형을 붙인다.
사용: python -I s2_align.py <stage0 폴더> <stt.csv (utt,engine,hyp)> <출력 error_events.csv>"""
import csv,re,sys,os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'baseline'))
from kornum import canon_digits,canon_date
NUMERIC={'전화번호','주민번호','주민번호(부분)','카드번호','계좌번호','비밀번호','CVC','유효기간','주문번호','고객번호','사업자번호','승인번호','기타 긴 번호','생년월일'}
KEEP=re.compile(r'[0-9A-Za-z가-힣@]')
def norm(s):
    """공백·문장부호를 뺀 글자열과 원문 위치 표"""
    ch=[];ix=[]
    for i,c in enumerate(s):
        if KEEP.match(c): ch.append(c.lower()); ix.append(i)
    return ''.join(ch),ix
def align(a,b):
    """편집거리 정렬. a의 각 글자에 대응하는 b 위치(없으면 None) 목록과 거리"""
    n,m=len(a),len(b)
    D=[list(range(m+1))]
    for i in range(1,n+1):
        p=D[-1]; r=[i]+[0]*m; ai=a[i-1]
        for j in range(1,m+1):
            c=p[j-1]+(ai!=b[j-1]); d=p[j]+1; e=r[j-1]+1
            r[j]=c if c<=d and c<=e else (d if d<=e else e)
        D.append(r)
    i,j=n,m; mp=[None]*n; bound=[0]*(n+1)  # bound[i]=a[:i]까지 소비한 b 길이
    bound[n]=m
    while i>0 or j>0:
        if i>0 and j>0 and D[i][j]==D[i-1][j-1]+(a[i-1]!=b[j-1]): mp[i-1]=j-1; i-=1; j-=1
        elif i>0 and D[i][j]==D[i-1][j]+1: i-=1
        else: j-=1
        bound[i]=j
    return mp,bound,D[n][m]
NUMCH=re.compile(r'[0-9공영일이삼사오육륙칠팔구십백천\-]')
def lev(a,b):
    return align(a,b)[2]
def numcanon(t,raw):
    if t=='생년월일' and re.search(r'년|월',raw): return canon_date(raw) or canon_digits(raw)
    return canon_digits(re.sub(r'다시|에(?=\s|\d)|번$','',raw))
def classify(g,hyp_span):
    t=g['type']; val=g['value']
    raw=hyp_span.strip()
    if t in NUMERIC:
        vr=numcanon(t,g.get('read_span','')) or val; ab=int(vr!=val)
        compact=re.sub(r'[\s\-.,]','',raw)
        d=numcanon(t,raw)
        form='숫자' if re.fullmatch(r'\d+',re.sub(r'[년월일생번]','',compact) or 'x') else ('한글' if not re.search(r'\d',raw) else '혼합')
        chunks=len(re.findall(r'\d+',raw)) if form!='한글' else len(raw.split())
        pv=int(bool(re.search(r'[십백천]',raw)))
        if ab and d and lev(d,vr)<lev(d,val): val=vr   # 숫자판과 읽기판이 다르면 가까운 쪽을 정답으로
        ok=(d==val) or (t=='생년월일' and d and (val.endswith(d) or d.endswith(val)) and min(len(d),len(val))>=6)
        if not d: err='누락'
        elif ok: err='정확(숫자 표기)' if form=='숫자' else '정확(한글·혼합 표기)'
        elif pv and form!='숫자' and lev(d,val)>1: err='자릿값으로 읽힘'
        elif len(d)<len(val): err='숫자 빠짐'
        elif len(d)>len(val): err='숫자 추가'
        else: err='숫자 치환'
        return dict(error=err,exact=int(bool(ok)),hyp_canon=d,hyp_form=form,hyp_chunks=chunks,edit=lev(d,val),placevalue=pv,label_ab_mismatch=ab)
    h,_=norm(raw)
    cands=[norm(x)[0] for x in (val,g.get('num_span',''),g.get('read_span','')) if x]
    if '이름' in t: h=min([h]+[h[:len(c)] for c in cands if h.startswith(c)],key=len) if h else h
    v=min(cands,key=lambda c:lev(h,c))
    if '이름' in t and h and any(h.startswith(c) for c in cands): v=h
    if not h: err='누락'
    elif h==v: err='정확' if len(raw.split())<=max(len(x.split()) for x in (val,g.get('num_span',''),g.get('read_span','')) if x) else '정확(쪼개짐)'
    else:
        e=lev(h,v); err='글자 치환' if len(h)==len(v) else ('글자 빠짐' if len(h)<len(v) else '글자 추가')
        if e>=max(2,len(v)*0.6): err='크게 깨짐'
    return dict(error=err,exact=int(h==v),hyp_canon=h,hyp_form='',hyp_chunks=len(raw.split()),edit=lev(h,v),placevalue='',label_ab_mismatch='')
def project(ref,hyp,s,e,numeric):
    """정답문 구간 [s,e)에 대응하는 STT 구간(원문 위치)"""
    a,ia=norm(ref); b,ib=norm(hyp)
    mp,bound,dist=align(a,b)
    ks=[k for k,i in enumerate(ia) if s<=i<e]
    if not ks: return 0,0,dist,len(a)
    js,je=bound[ks[0]],bound[ks[-1]+1]
    used=set(x for x in mp if x is not None)
    while js<je and js not in used and not (numeric and b[js].isdigit()): js+=1   # 앞에 끼어든 말 제거
    while je<len(b) and je not in used and numeric and b[je].isdigit(): je+=1      # 뒤에 붙은 추가 숫자 포함
    if js>=je: return (ib[js] if js<len(ib) else len(hyp),)*2+(dist,len(a))
    return ib[js],ib[je-1]+1,dist,len(a)
HALLU=re.compile(r'자막|구독|좋아요|시청해\s?주셔서|시청해주셔서|MBC|KBS|SBS|뉴스\s?[가-힣]{2,4}입니다|by\s|제공|번역')
def hallucination(ref,hyp):
    """STT 환각 표시: 자막·방송 문구, 같은 구절 반복, 정답보다 지나치게 긴 출력"""
    h=re.sub(r'\s','',hyp); r=re.sub(r'\s','',ref)
    if HALLU.search(hyp) and not HALLU.search(ref): return '자막·방송 문구'
    if re.search(r'(.{4,}?)\1{3,}',h) and not re.search(r'(.{4,}?)\1{3,}',r): return '반복'
    if len(h)>2.5*len(r)+20: return '과다 출력'
    if not h and len(r)>=4: return '빈 출력'
    return ''
def run(stage0,sttcsv,out):
    S={r['utt']:r for r in csv.DictReader(open(os.path.join(stage0,'sample_list.csv'),encoding='utf-8-sig'))}
    G={}
    for g in csv.DictReader(open(os.path.join(stage0,'pii_gold.csv'),encoding='utf-8-sig')):
        if g['in_sample']=='1': G.setdefault(g['utt'],[]).append(g)
    rows=[]; utt_rows=[]
    for h in csv.DictReader(open(sttcsv,encoding='utf-8-sig')):
        u=h['utt']; s=S.get(u)
        if not s: continue
        hyp=h['hyp']
        a1,_=norm(s['ref_num']); a2,_=norm(s['ref_read']); b,_=norm(hyp)
        d1=lev(a1,b); d2=lev(a2,b)
        use='num' if d1<=d2 else 'read'
        utt_rows.append(dict(utt=u,engine=h['engine'],kind=s['kind'],cer_num=round(d1/max(1,len(a1)),4),cer_read=round(d2/max(1,len(a2)),4),closer=use,hallucination=hallucination(s['ref_read'],hyp),hyp=hyp))
        hal=utt_rows[-1]['hallucination']
        for g in G.get(u,[]):
            ref=s['ref_num'] if use=='num' else s['ref_read']
            ss,ee=(int(g['num_s']),int(g['num_e'])) if use=='num' else (int(g['read_s'] or 0),int(g['read_e'] or 0))
            hs,he,_,_=project(ref,hyp,ss,ee,g['type'] in NUMERIC)
            c=classify(g,hyp[hs:he])
            rows.append(dict(utt=u,engine=h['engine'],dataset_set=g['dataset_set'],domain=g['domain'],speaker=g['speaker'],role=g['role'],gender=g['gender'],age=g['age'],residence=g['residence'],type=g['type'],value=g['value'],num_s=g['num_s'],hallucination=hal,n_chars=g['n_chars'],read_dasi=g['read_dasi'],read_zero=g['read_zero'],read_placevalue=g['read_placevalue'],n_chunks=g['n_chunks'],ref_used=use,ref_span=ref[ss:ee],hyp_s=hs,hyp_e=he,hyp_span=hyp[hs:he],**c))
    for path,data in((out,rows),(out.replace('.csv','_utt.csv'),utt_rows)):
        with open(path,'w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,list(data[0].keys())); w.writeheader(); w.writerows(data)
    return rows,utt_rows
if __name__=='__main__':
    rows,_=run(*sys.argv[1:4])
    import collections
    c=collections.Counter((r['engine'],r['error']) for r in rows)
    for k,v in sorted(c.items()): print(k,v)
