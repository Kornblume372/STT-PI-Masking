"""이름 후보 모으기: rows_norm.pkl의 발화에서 이름 단서어(이름은·성함은·상담원 등) 뒤의 낱말과 @표시 낱말을 세어 name_cand.pkl로 저장한다.
작업 폴더는 환경 변수 PII_WORK. 사용: python -I s0_cand.py"""
import pickle,re,collections,os
W=os.path.join(os.environ['PII_WORK'],'')
rows=pickle.load(open(W+'rows_norm.pkl','rb'))
SUF=['였고요','였구요','였고','였구','이라고','이었습니다','였습니다','입니다','입니다만','이에요','이구요','이고요','이고','고요','구요','예요','에요','이며','라고','이요','이라','인데요','인데','님','씨','요','고','은','는','이','가']
def strip(tok):
    ch=True
    while ch:
        ch=False
        for s in SUF:
            if tok.endswith(s) and len(tok)-len(s)>=2: tok=tok[:-len(s)]; ch=True; break
    return tok
C=collections.Counter(); src=collections.defaultdict(collections.Counter)
P=[('cue',re.compile(r'(?:이름은|성함은|이름이|성함이|명의자는|예금주는|본인은|저는|제가)\s*([가-힣]{2,8})')),
   ('agent',re.compile(r'(?:상담원|상담사|담당자)\s+([가-힣]{2,8})')),
   ('agent',re.compile(r'([가-힣]{2,4})\s*(?:상담원|상담사)')),
   ('short',re.compile(r'^\s*(?:네|예|아)?[, ]*([가-힣]{2,6})(?:입니다|이에요|예요|이고요|이구요|요)?[. ]*$'))]
TAG=re.compile(r'@([가-힣]{2,8})')
for r in rows:
    t=r['num']
    for k,p in P:
        for m in p.finditer(t):
            n=strip(m.group(1))
            if 2<=len(n)<=4: C[n]+=1; src[n][k]+=1
    for m in TAG.finditer(r['raw']):
        n=strip(m.group(1))
        if 2<=len(n)<=4: C[n]+=1; src[n]['tag']+=1
pickle.dump((C,src),open(W+'name_cand.pkl','wb'))
SUR=set('김이박최정강조윤장임한오서신권황안송류유전홍고문양손배백허남심노하곽성차주우구민진엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용지나')
L=[(n,c) for n,c in C.most_common() if len(n) in(2,3,4) and n[0] in SUR and c>=2 and (len(n)==3 or src[n]['tag'] or src[n]['cue']+src[n]['agent']>=2)]
print(len(L))
print(' '.join(f'{n}{c}' for n,c in L if len(n)==3))
print('--2/4')
print(' '.join(f'{n}{c}' for n,c in L if len(n)!=3)[:6000])
