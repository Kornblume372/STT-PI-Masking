"""숫자형 개인정보 찾기: base.pkl의 각 발화를 정규화하고, 단서어(주민·카드·계좌·전화 등)와 자릿수로 번호 종류를 정해
rows_norm.pkl(정규화한 발화)과 gold_num.pkl(숫자형 개인정보 목록)을 저장한다. 작업 폴더는 환경 변수 PII_WORK.
사용: python -I s0_nums.py"""
import pickle,re,collections,os,sys,random
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'baseline')]
from s0_norm import build,map_span
W=os.path.join(os.environ['PII_WORK'],'')
rows=pickle.load(open(W+'base.pkl','rb'))
SEQ=re.compile(r'\d[\d\-]*(?:\s*(?:다시|에|-)?\s*\d[\d\-]*)*')
UNIT=re.compile(r'\s*(원|만|천|억|조|퍼센트|프로|%|년|월|일|개|시|분|초|회|건|명|세|살|층|호|동|번지|평|주|달|배|위|등|점|장|차|권|킬로|kg|GB|기가|메가|포인트|마일|달러|불|엔|유로|학년|교시|단지|가지|박|인|대|통|번째)')
CUES=[('주민',r'주민'),('카드',r'카드\s*번호|카드\s*넘버'),('계좌',r'계좌|통장'),('생년',r'생년월일|생일|년생|태어'),('유효',r'유효\s*기간'),('비번',r'비밀\s*번호|비번|패스워드'),('cvc',r'CVC|cvc|씨브이씨|보안\s*코드'),('전화',r'전화\s*번호|연락처|휴대폰|핸드폰|휴대전화|폰\s*번호|전화는'),
 ('주문번호',r'주문\s*번호'),('고객번호',r'고객\s*번호|회원\s*번호|납부자\s*번호'),('사업자번호',r'사업자'),('운송장번호',r'운송장|송장'),('승인번호',r'승인\s*번호|접수\s*번호|인증\s*번호'),('증권번호',r'증권\s*번호|계약\s*번호'),('면허·여권',r'면허|여권'),('차량번호',r'차량\s*번호|차\s*번호')]
CUES=[(k,re.compile(p)) for k,p in CUES]
def nearest(ctx):
    best=None;bp=-1
    for k,p in CUES:
        for m in p.finditer(ctx):
            if m.start()>bp: bp=m.start();best=k
    return best
PHONE=re.compile(r'0(1[016789]\d{7,8}|2\d{7,8}|[3-6]\d{8,9}|70\d{7,8})$')
def vdate(y,m,d): return 1<=int(m)<=12 and 1<=int(d)<=31
def classify(d,cue):
    n=len(d)
    if cue=='주민' and 12<=n<=14: return '주민번호'
    if cue=='주민' and 6<=n<=11 and not PHONE.match(d): return '주민번호(부분)'
    if cue=='계좌' and 7<=n<=16: return '계좌번호'
    if cue=='카드' and 12<=n<=16: return '카드번호'
    if PHONE.match(d): return '전화번호'
    if n==13 and d[6] in '1234' and vdate(0,d[2:4],d[4:6]): return '주민번호'
    if n==16: return '카드번호'
    if cue=='생년' and n in(6,8) and vdate(0,d[-4:-2],d[-2:]): return '생년월일'
    if cue=='유효' and 3<=n<=6: return '유효기간'
    if cue=='비번' and 2<=n<=8: return '비밀번호'
    if cue=='cvc' and n==3: return 'CVC'
    if cue=='전화' and 7<=n<=12: return '전화번호'
    if cue in('주문번호','고객번호','사업자번호','운송장번호','승인번호','증권번호','면허·여권','차량번호') and n>=5: return cue
    if n>=9: return '기타 긴 번호'
    return None
bycall=collections.defaultdict(dict)
U={}
for r in rows:
    nt,rt,segs=build(r['raw']); r['num']=nt; r['read']=rt; r['segs']=segs
    bycall[(r['split'],r['domain'],r['call'])][r['order']]=r
gold=[]
DATE=re.compile(r'(\d{2,4})년\s*(?:생\s*)?(\d{1,2})월\s*(\d{1,2})일')
EXP=re.compile(r'(\d{1,2})월\s*(\d{2,4})년|(\d{2,4})년\s*(\d{1,2})월')
for r in rows:
    nt=r['num']
    if not re.search(r'\d',nt): continue
    prev=bycall[(r['split'],r['domain'],r['call'])].get(r['order']-1)
    taken=[]
    def emit(t,val,s,e,cue,src):
        rs,re_=map_span(r['segs'],s,e)
        gold.append(dict(utt=r['utt'],split=r['split'],type=t,value=val,num_s=s,num_e=e,num_span=nt[s:e],read_span=r['read'][rs:re_] if rs is not None else '',read_s=rs,read_e=re_,cue=cue,cue_src=src)); taken.append((s,e))
    for m in DATE.finditer(nt):
        cue=nearest(nt[max(0,m.start()-40):m.start()])
        if cue=='생년':
            y,mo,d=m.groups(); emit('생년월일',f'{y}{int(mo):02d}{int(d):02d}',m.start(),m.end(),cue,'same')
    for m in EXP.finditer(nt):
        cue=nearest(nt[max(0,m.start()-40):m.start()])
        if cue=='유효':
            g=m.groups(); mo,y=(g[0],g[1]) if g[0] else (g[3],g[2])
            emit('유효기간',f'{int(mo):02d}{y[-2:]}',m.start(),m.end(),cue,'same')
    for m in SEQ.finditer(nt):
        s,e=m.start(),m.end()
        if any(a<e and s<b for a,b in taken): continue
        d=re.sub(r'\D','',m.group())
        if len(d)<3: continue
        u=UNIT.match(nt,e)
        if u and len(d)<9: continue
        if u and u.group(1) in('원','만','천','억','조','퍼센트','%','포인트','달러'): continue
        cue=nearest(nt[max(0,s-40):s]); src='same'
        if cue is None and prev is not None:
            cue=nearest(prev['num'][-60:]); src='prev'
        t=classify(d,cue)
        rs0,re0=map_span(r['segs'],s,e)
        if t and rs0 is not None and re.search(r'억|만|원|백|천',r['read'][rs0:re0]): t=None
        if t=='기타 긴 번호' and (re.search(r'은행',nt[max(0,s-20):s]) or re.search(r'계좌|통장',nt[e:e+15])): t='계좌번호'
        if t: emit(t,d,s,e,cue,src)
pickle.dump(rows,open(W+'rows_norm.pkl','wb')); pickle.dump(gold,open(W+'gold_num.pkl','wb'))

for sp in['valid','train']:
    G=[g for g in gold if g['split']==sp]
    c=collections.Counter(g['type'] for g in G); v=collections.defaultdict(set)
    for g in G: v[g['type']].add(g['value'])
    print(sp,{k:(c[k],len(v[k])) for k in c})
for t in ['기타 긴 번호','면허·여권','사업자번호','비밀번호','고객번호']:
    c=collections.Counter(g['value']+' | '+g['read_span'][:30] for g in gold if g['type']==t); print('##',t,c.most_common(12))
