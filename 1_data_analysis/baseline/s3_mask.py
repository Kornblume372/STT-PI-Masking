"""3단계: 마스킹 도구를 정답문과 STT문에 똑같이 돌려 누출률·과잉 마스킹률을 잰다.
사용: python -I s3_mask.py <stage0 폴더> <error_events.csv> <stt.csv> <출력 leak_table.csv> [--ner 모델이름]
도구: R0 = 자릿수·형식이 정확히 맞을 때만 가리는 엄격한 정규식
      R1 = 형식 기반 정규식(숫자 표기 전제, 흔한 제품 방식)
      R2 = R1 + 한글 숫자 정규화("공 일 공", "다시" 처리 후 R1)  ← 대응 기법
      R3a~R3f = R1 + 대응 기법 (a)~(f) 하나씩, R3 = R1 + (a)~(f) 전부
      NER = 한국어 개체명 인식(사람·장소) + R1  (--ner 지정 시)"""
import re,csv,sys,os,argparse,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kornum import find_spans,canon_digits
SEP=r'[-\s.]{0,3}'
J=r'(?:\s*(?:다시|에|-)\s*|\s*)'   # 숫자 덩어리 사이 구분
NUM=r'\d(?:'+J+r'\d)*'
CUE_GAP=r'[^0-9]{0,25}?'
RULES=[
 ('주민번호',re.compile(r'(?<!\d)\d{6}'+J+r'[1-4]\d{6}(?!\d)')),
 ('카드번호',re.compile(r'(?<!\d)\d{4}'+J+r'\d{4}'+J+r'\d{4}'+J+r'\d{4}(?!\d)')),
 ('전화번호',re.compile(r'(?<!\d)0(?:1[016789]|2|[3-6]\d|70)'+J+r'\d{3,4}'+J+r'\d{4}(?!\d)')),
 ('이메일',re.compile(r'[A-Za-z0-9._\-]+\s?@\s?[A-Za-z0-9가-힣\-]+(?:\.[A-Za-z]+)+|[A-Za-z0-9._\-]+\s*골뱅이\s*[A-Za-z가-힣]+(?:\s*(?:닷|점)\s*(?:컴|넷|com|net)|\.[A-Za-z]+)+')),
 ('계좌번호',re.compile(r'(?:계좌|통장|은행)'+CUE_GAP+r'('+NUM+r')')),
 ('주민번호',re.compile(r'주민'+CUE_GAP+r'('+NUM+r')')),
 ('카드번호',re.compile(r'카드\s*번호'+CUE_GAP+r'('+NUM+r')')),
 ('전화번호',re.compile(r'(?:전화\s*번호|연락처|휴대폰|핸드폰)'+CUE_GAP+r'('+NUM+r')')),
 ('생년월일',re.compile(r'(?:생년월일|생일)'+CUE_GAP+r'(\d{2,4}\s?년\s?(?:생\s?)?\d{1,2}\s?월\s?\d{1,2}\s?일|'+NUM+r')')),
 ('생년월일',re.compile(r'\d{2,4}\s?년\s?\d{1,2}\s?월\s?\d{1,2}\s?일\s?생')),
 ('비밀번호',re.compile(r'(?:비밀\s*번호|비번)'+CUE_GAP+r'('+NUM+r')')),
 ('유효기간',re.compile(r'유효\s*기간'+CUE_GAP+r'(\d{1,2}\s?월\s?\d{2,4}\s?년|\d{2,4}\s?년\s?\d{1,2}\s?월|'+NUM+r')')),
 ('CVC',re.compile(r'(?:CVC|cvc|씨브이씨|보안\s*코드)'+CUE_GAP+r'('+NUM+r')')),
 ('기타번호',re.compile(r'(?:주문|고객|회원|납부자|사업자|승인|접수|인증|운송장|송장)\s*(?:등록\s*)?번호'+CUE_GAP+r'('+NUM+r')')),
 ('긴숫자',re.compile(r'(?<!\d)\d(?:'+J+r'\d){8,}(?!\d)(?!\s*(?:원|만|억))')),
 ('이름',re.compile(r'(?:이름은|성함은|이름이|성함이|저는|예금주는|명의자는)\s*([가-힣]{2,4}?)(?=이고|이구|입니다|이에요|예요|에요|고요|구요|이며|라고|이라고|였|[\s,.]|$)')),
 ('이름',re.compile(r'(?:상담원|상담사)\s+([가-힣]{2,4}?)(?=입니다|이었습니다|였습니다|이라고|라고|[\s,.]|$)')),
 ('이름',re.compile(r'([가-힣]{3})\s*(?:상담원|상담사|고객님)')),
 ('주소',re.compile(r'(?<![가-힣])(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주|충청[남북]|전라[남북]|경상[남북])(?:특별시|광역시|특별자치도|시|도)?\s+[가-힣0-9]{1,5}(?:시|구|군|동)(?:\s*(?:[가-힣]{1,6}\s(?:아파트|빌딩|빌라|오피스텔|타워)|[가-힣0-9\-]+(?:구|군|시|동|로|길|읍|면|리|가|번지|번길|호|층|아파트|빌딩|단지|타워|오피스텔|빌라)|\d[\d\-]*|다시))*')),
 ('주소',re.compile(r'주소[는가]?\s+((?:[가-힣0-9\-]+(?:구|군|시|동|로|길|번지|호|층|아파트|빌딩)|\d[\d\-]*|다시)(?:\s+(?:[가-힣0-9\-]+(?:구|군|시|동|로|길|번지|호|층|아파트|빌딩)|\d[\d\-]*|다시))+)')),
]
SUR='김이박최정강조윤장임한오서신권황안송류유전홍고문양손배백허남심노하곽성차주우구민진엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용'
RULES+=[
 ('이름',re.compile(r'(?:^|[.,?!]\s*|네,?\s+|예,?\s+)(['+SUR+r'][가-힣]{2})(?=이고요|이구요|고요|구요|입니다|이에요|예요|이요|,)')),
 ('이름',re.compile(r'(?:은행|카드|증권|캐피탈|캐피털|뱅크|보험|학원|센터|쇼핑|스터디|교육)\s*(['+SUR+r'][가-힣]{2})\s?(?=입니다|이었습니다|였습니다)')),
 ('이름',re.compile(r'(?:예금주|담당자|명의자|이름|성함)\s+(['+SUR+r'][가-힣]{2})(?![가-힣]{2})')),
 ('이름',re.compile(r'(?<![가-힣])(['+SUR+r'][가-힣]{2})\s?(?:씨|님)(?![가-힣])')),
 ('숫자답변',re.compile(r'^\W*(\d(?:'+J+r'\d){3,})\W*(?:번|입니다|이에요|에요|예요|이요|요)?\W*$')),
 ('숫자6+',re.compile(r'(?<!\d)\d(?:'+J+r'\d){5,}(?!\d)(?!\s*(?:원|만|억|개|번째|포인트|퍼센트|%))')),
 ('주소',re.compile(r'(?<![가-힣])[가-힣]{2,4}(?:구|동)\s+(?:[가-힣]{1,6}\s+)?\d[\d\-]*(?:\s*(?:다시|번지|호|동|층|[가-힣]{1,6}(?:아파트|빌딩|빌라))|\s*\d[\d\-]*)*')),
]
ADDR_EXT=re.compile(r'\s*(?!여기|저기|거기|주소|이쪽|그쪽|앞으|다음|뒤로)(?:[가-힣]{1,4}\s+)?(?:[가-힣]{1,6}\s(?:아파트|빌딩|빌라|오피스텔|타워)|[가-힣0-9\-]+(?:구|군|시|동|로|길|읍|면|리|가|번지|번길|호|층|아파트|빌딩|단지|타워|오피스텔|빌라)|\d[\d\-]*|다시)')
SHORT_OK={'숫자답변','숫자6+','비밀번호','CVC','유효기간','생년월일','이름','주소','이메일','기타번호'}
def r1(text):
    out=[]
    for lab,rx in RULES:
        for m in rx.finditer(text):
            s,e=(m.span(1) if rx.groups else m.span())
            if s<0: continue
            if lab=='주소':
                for _ in range(8):
                    x=ADDR_EXT.match(text,e)
                    if not x: break
                    e=x.end()
            if lab not in SHORT_OK and len(re.sub(r'\D','',text[s:e]))<6: continue
            out.append((s,e,lab))
    return out
STRICT=[
 ('주민번호',re.compile(r'(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)')),
 ('카드번호',re.compile(r'(?<!\d)\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}(?!\d)')),
 ('전화번호',re.compile(r'(?<!\d)01[016789][- ]?\d{3,4}[- ]?\d{4}(?!\d)|(?<!\d)0(?:2|[3-6]\d)[- ]?\d{3,4}[- ]?\d{4}(?!\d)')),
 ('계좌번호',re.compile(r'(?<!\d)\d{2,6}-\d{2,6}-\d{2,8}(?:-\d{1,4})?(?!\d)|(?<!\d)\d{10,14}(?!\d)')),
 ('생년월일',re.compile(r'(?<!\d)(?:19|20)?\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)|\d{2,4}년 ?\d{1,2}월 ?\d{1,2}일')),
 ('이메일',re.compile(r'[A-Za-z0-9._\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z]+)+')),
]
def r0(text):
    """R0: 자릿수·형식이 정확히 맞을 때만 가리는 엄격한 정규식(이름·주소 규칙은 R1과 같음)"""
    out=[(m.start(),m.end(),lab) for lab,rx in STRICT for m in rx.finditer(text)]
    return out+[x for x in r1(text) if x[2] in('이름','주소')]
def normalize(text):
    """한글로 읽은 숫자를 숫자로 바꾼 문장과, 새 위치→원래 위치 표"""
    out=[];mp=[];p=0
    for s,e,conv in find_spans(text):
        out.append(text[p:s]); mp+=list(range(p,s)); out.append(conv); mp+=[s+int(i*(e-s)/max(1,len(conv))) for i in range(len(conv))]; p=e
    out.append(text[p:]); mp+=list(range(p,len(text)))
    return ''.join(out),mp
def r2(text):
    nt,mp=normalize(text); out=[]
    for s,e,lab in r1(nt):
        if s>=len(mp): continue
        os_=mp[s]; oe=mp[min(e,len(mp))-1]+1
        # 변환 구간은 통째로 가린다
        for a,b,_ in find_spans(text):
            if a<oe and os_<b: os_=min(os_,a); oe=max(oe,b)
        out.append((os_,oe,lab))
    return out
# ---------- 5단계 대응 기법 ----------
def apply_subs(text,subs):
    """[(s,e,대체문자열)]을 적용한 새 문장과 새 위치→원래 구간 표"""
    out=[];mp=[];p=0
    for s,e,rep in sorted(subs):
        if s<p: continue
        out.append(text[p:s]); mp+=[(i,i+1) for i in range(p,s)]
        out.append(rep); mp+=[(s,e)]*len(rep); p=e
    out.append(text[p:]); mp+=[(i,i+1) for i in range(p,len(text))]
    return ''.join(out),mp
def via(text,subs,base):
    nt,mp=apply_subs(text,subs); out=[]
    for s,e,lab in base(nt):
        if s>=len(mp) or e<=s: continue
        out.append((mp[s][0],mp[min(e,len(mp))-1][1],lab))
    return out
D1='공영일이삼사오육륙칠팔구'
LIST=re.compile(r'(?<![\d])\d{1,4}(?:\s*,\s*(?:다시\s*,?\s*)?\d{1,4}|\s+\d{1,4}){2,}(?!\s*(?:원|만|억|개|명|번째|퍼센트|%))')
def subs_list(text):
    """(a) 쉼표·공백으로 나열된 숫자 묶기: "1, 2, 3, 4" → 1234"""
    return [(m.start(),m.end(),re.sub(r'[\s,]|다시','',m.group())) for m in LIST.finditer(text) if len(re.sub(r'\D','',m.group()))>=6 or text[m.start():m.end()].count(',')>=2]
_A=r'\d[\d\-]*(?:[\s,]+\d[\d\-]*)*'
_H=r'(?:하나|둘|셋|넷|['+D1+r'])(?:[\s,]*(?:하나|둘|셋|넷|['+D1+r']))+'
MIX=re.compile(_A+r'[\s,]*'+_H+r'(?![가-힣])|(?<![가-힣])'+_H+r'[\s,]*'+_A)
def subs_mix(text):
    """(c) 숫자와 한글 숫자가 섞인 번호: "0101234 하나하나 둘 셋" → 01012341123"""
    out=[]
    for m in MIX.finditer(text):
        g=m.group().rstrip(' ,'); d=canon_digits(g)
        if len(d)>=6: out.append((m.start(),m.start()+len(g),d))
    return out
CUES_FZ=['상담원','상담사','계좌번호','카드번호','전화번호','주민번호','주민등록번호','생년월일','연락처','휴대폰','핸드폰','비밀번호','유효기간']
def _lev(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        c=[i]
        for j,y in enumerate(b,1): c.append(min(p[j]+1,c[j-1]+1,p[j-1]+(x!=y)))
        p=c
    return p[-1]
def subs_cue(text):
    """(b) 깨진 단서어 복원: "계좌모노는" → "계좌번호는", "상단사" → "상담사" (다음에 번호나 이름이 올 때만)"""
    out=[]
    for m in re.finditer(r'[가-힣]{3,8}',text):
        w=m.group(); nxt=text[m.end():m.end()+14]
        for c in CUES_FZ:
            pre=w[:len(c)]
            if len(pre)<2 or (pre[0]!=c[0] and pre[1]!=c[1]): continue
            if len(pre)<len(c) or pre==c or any(w.startswith(x) for x in CUES_FZ): continue
            d=_lev(pre,c); ok=d<=1 or (len(c)>=4 and d<=2 and pre[:2]==c[:2])
            if not ok: continue
            if c in('상담원','상담사'):
                if not re.match(r'[은는이가]?\s*['+SUR+r'][가-힣]{2}\s?(?:입니다|이었습니다|였습니다)',text[m.start()+len(c):m.start()+len(c)+14]) and not re.match(r'\s*['+SUR+r'][가-힣]{2}\s?(?:입니다|이었습니다|였습니다)',nxt): continue
                out.append((m.start(),m.start()+len(c),c+' ')); break
            if re.search(r'\d',text[m.end():m.end()+20]): out.append((m.start(),m.start()+len(c),c)); break
    return out
ZONE=re.compile(r'(?:계좌\s?번호|카드\s?번호|전화\s?번호|주민\s?(?:등록\s?)?번호|연락처|휴대폰|핸드폰|비밀\s?번호|통장\s?번호)[은는이가요도]?\s*[^.?!\d]{0,12}(\d[^.?!]{0,38}\d)')
def zone(text):
    """(d) 단서어 뒤 보호 구간: 번호 단서어 다음 절 안의 첫 숫자부터 마지막 숫자까지 통째로 가림"""
    return [(m.start(1),m.end(1),'보호구간') for m in ZONE.finditer(text)]
def r3d(text): return r1(text)+zone(text)
def r3a(text): return via(text,subs_list(text),r1)
def r3b(text): return via(text,subs_cue(text),r1)
def r3c(text): return via(text,subs_mix(text),r1)
def r3(text):
    t1,m1=apply_subs(text,subs_mix(text)); t2,m2=apply_subs(t1,subs_list(t1)); t3,m3=apply_subs(t2,subs_cue(t2)); out=[]
    back=lambda mp,s,e:(mp[s][0],mp[min(e,len(mp))-1][1])
    for s,e,lab in r1(t3)+zone(t3)+[(m.start(1),m.end(1),'이름') for m in re.finditer(r'(?<![가-힣])(['+SUR+r'][가-힣]{2})(?=\s?(?:이었습니다|였습니다))',t3)]:
        if s>=len(m3) or e<=s: continue
        s,e=back(m3,s,e); s,e=back(m2,s,e); s,e=back(m1,s,e); out.append((s,e,lab))
    return out
# ---------- 대응 기법 (개발 분할의 누출 사례에서 도출). 아래 subs_list·subs_mix·r3가 위의 같은 이름 정의를 대체한다 ----------
LIST=re.compile(r'(?<![\d])\d{1,4}(?:\s*[,.]\s*(?:다시\s*,?\s*)?\d{1,4}|\s+(?:다시\s*,?\s*)?\d{1,4}){2,}(?!\s*(?:원|만|억|개|명|번째|퍼센트|%))')
def subs_list(text):
    """(a) 쉼표·마침표·공백으로 나열된 숫자 묶기"""
    return [(m.start(),m.end(),re.sub(r'[\s,.]|다시','',m.group())) for m in LIST.finditer(text) if len(re.sub(r'\D','',m.group()))>=6 or len(re.findall(r'[,.]',m.group()))>=2]
BRIDGE=re.compile(r'(?<!\d)\d{2,}(?:(?!년|월|일|원|만|천|억|개|동|호|층|시|분|번지|명|회|건)[가-힣]{1,3}\s?\d{2,}|\s\d{2,})+')
_subs_mix0=subs_mix
def subs_mix(text):
    """(c) 숫자·한글 혼합, 한글 숫자 반복("둘둘둘둘, 둘둘둘둘"), 숫자 사이에 끼어든 글자("0101234의 5678")"""
    out=_subs_mix0(text)
    for m in re.finditer(r'(?<![가-힣])'+_H+r'(?![가-힣]{2})',text):
        d=canon_digits(m.group())
        if len(d)>=6 and not any(s<m.end() and m.start()<e for s,e,_ in out): out.append((m.start(),m.end(),d))
    for m in BRIDGE.finditer(text):
        d=re.sub(r'\D','',m.group())
        if len(d)>=7 and not any(s<m.end() and m.start()<e for s,e,_ in out): out.append((m.start(),m.end(),d))
    return out
NAMESTOP=set('상담원 상담사 고객님 이자율 이용료 신청서 이메일 주소지 지점장 은행원 이체일 연체료 수수료 이벤트 인터넷 신용도 신분증 한도액 유효일 주거래 선생님 안내문 이번달 지난달 전화기 문의글 예금주 명의자 배우자'.split())
def names_extra(text):
    """(e) 쪼개진 이름("김 대출입니다")과 인사말 속 이름("○○은행 김가나입니다")"""
    out=[]
    for m in re.finditer(r'(?<![가-힣])(['+SUR+r']\s[가-힣]{2})(?=\s?(?:입니다|이고요|이구요|고요|구요|이에요|예요|이고|였|이었))',text): out.append((m.start(1),m.end(1),'이름'))
    if re.search(r'안녕하|반갑습니다|지금까지|감사합니다|상담',text):
        for m in re.finditer(r'(?<![가-힣])(['+SUR+r'][가-힣]{2})(?=\s?(?:입니다|이었습니다|였습니다))',text):
            if m.group(1) not in NAMESTOP: out.append((m.start(1),m.end(1),'이름'))
    for m in re.finditer(r'(?:이름|성함|저|이들|예금주명?|명의)[은는이가]?\s+(['+SUR+r']\s?[가-힣]{2})(?=[\s,.]|이고|이구|고요|구요|입니다|이에요|예요|$)',text):
        if m.group(1) not in NAMESTOP: out.append((m.start(1),m.end(1),'이름'))
    return out
ADTOK=re.compile(r'[가-힣0-9]+(?:특별시|광역시|시|구|군|동|로|길|아파트|빌딩|빌라|오피스텔|층|호|번지)(?![가-힣])')
def addr_zone(text):
    """(f) 주소 구간: 행정구역·건물 꼬리말이 가까이 3개 이상 모이고 숫자가 있으면 처음부터 끝까지 가림"""
    T=list(ADTOK.finditer(text)); out=[]; i=0
    while i<len(T):
        j=i
        while j+1<len(T) and T[j+1].start()-T[j].end()<=14 and T[j+1].end()-T[i].start()<=70: j+=1
        if j-i>=2 and re.search(r'\d',text[T[i].start():T[j].end()]): out.append((T[i].start(),T[j].end(),'주소구간'))
        i=j+1
    return out
def dates_extra(text):
    out=[(m.start(),m.end(),'날짜') for m in re.finditer(r'(?<!\d)\d{5,6}일(?!\d)',text)]
    if re.search(r'월\s?일|생일|이름|년생',text): out+=[(m.start(),m.end(),'날짜') for m in re.finditer(r'\d{2,4}\s?년\s?\d{1,2}\s?월\s?\d{1,2}\s?일',text)]
    return out
def r3e(text): return r1(text)+names_extra(text)
def r3f(text): return r1(text)+addr_zone(text)
def r3(text):
    """R3 = R1 + 대응 기법 (a)~(f) 전부"""
    t1,m1=apply_subs(text,subs_mix(text)); t2,m2=apply_subs(t1,subs_list(t1)); t3,m3=apply_subs(t2,subs_cue(t2)); out=[]
    back=lambda mp,s,e:(mp[s][0],mp[min(e,len(mp))-1][1])
    extra=[(m.start(1),m.end(1),'이름') for m in re.finditer(r'(?<![가-힣])(['+SUR+r'][가-힣]{2})(?=\s?(?:이었습니다|였습니다))',t3)]
    for s,e,lab in r1(t3)+zone(t3)+names_extra(t3)+addr_zone(t3)+dates_extra(t3)+extra:
        if s>=len(m3) or e<=s: continue
        s,e=back(m3,s,e); s,e=back(m2,s,e); s,e=back(m1,s,e); out.append((s,e,lab))
    return out
def make_ner(model):
    from transformers import pipeline
    nlp=pipeline('token-classification',model=model,aggregation_strategy='simple')
    def f(text):
        out=r1(text)
        for x in nlp(text):
            g=x['entity_group'].upper()
            if g.startswith(('PS','PER','LC','LOC','AF_ADDR')) : out.append((x['start'],x['end'],'NER_'+g))
        return out
    return f
def maskset(spans,n):
    m=[False]*n
    for s,e,_ in spans:
        for i in range(max(0,s),min(n,e)): m[i]=True
    return m
def lcs(a,b):
    best=0; prev=[0]*(len(b)+1)
    for x in a:
        cur=[0]*(len(b)+1)
        for j,y in enumerate(b,1):
            if x==y: cur[j]=prev[j-1]+1; best=max(best,cur[j])
        prev=cur
    return best
NUMERIC={'전화번호','주민번호','주민번호(부분)','카드번호','계좌번호','비밀번호','CVC','유효기간','주문번호','고객번호','사업자번호','승인번호','기타 긴 번호','생년월일'}
def judge(typ,value,text,s,e,mask):
    """가린 뒤 구간 [s,e)에 남은 글자로 판정: 완전 누출 / 부분 누출 / 차단"""
    resid=''.join(c if not mask[i] else '#' for i,c in enumerate(text[s:e],s))
    if typ in NUMERIC:
        parts=[canon_digits(re.sub(r'다시','',p)) for p in resid.split('#')]; v=value
        allr=''.join(parts); k=max([lcs(p,v) for p in parts]+[0])
        if v and (v in allr or (len(allr)>=len(v) and k>=len(v)-1 and len(v)>=6)): return '완전 누출',k
        thr=4 if len(v)>=8 else max(2,(len(v)+1)//2)
        return ('부분 누출' if k>=thr else '차단'),k
    norm=lambda x:re.sub(r'[^0-9A-Za-z가-힣@]','',x).lower()
    v=norm(value); parts=[norm(p) for p in resid.split('#')]; k=max([lcs(p,v) for p in parts]+[0])
    if '이름' in typ: return ('완전 누출' if k>=len(v) else '부분 누출' if k>=2 else '차단'),k
    if typ=='이메일':
        loc=v.split('@')[0].split('골뱅이')[0]; return ('완전 누출' if k>=len(v)*0.8 else '부분 누출' if k>=max(3,len(loc)) else '차단'),k
    return ('완전 누출' if k>=len(v)*0.8 else '부분 누출' if k>=4 else '차단'),k
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage0'); ap.add_argument('events'); ap.add_argument('stt'); ap.add_argument('out'); ap.add_argument('--ner',default=None)
    a=ap.parse_args()
    tools={'R0':r0,'R1':r1,'R2':r2,'R3a':r3a,'R3b':r3b,'R3c':r3c,'R3d':r3d,'R3e':r3e,'R3f':r3f,'R3':r3}
    if a.ner: tools['NER']=make_ner(a.ner)
    S={r['utt']:r for r in csv.DictReader(open(os.path.join(a.stage0,'sample_list.csv'),encoding='utf-8-sig'))}
    G={(g['utt'],g['type'],g['value'],g['num_s']):g for g in csv.DictReader(open(os.path.join(a.stage0,'pii_gold.csv'),encoding='utf-8-sig')) if g['in_sample']=='1'}
    H={(h['utt'],h['engine']):h['hyp'] for h in csv.DictReader(open(a.stt,encoding='utf-8-sig'))}
    cache={}
    def masks(key,text):
        if key not in cache: cache[key]={t:maskset(f(text),len(text)) for t,f in tools.items()}
        return cache[key]
    ev=list(csv.DictReader(open(a.events,encoding='utf-8-sig'))); out=[]
    for r in ev:
        s=S[r['utt']]; ref=s['ref_num']; hyp=H[(r['utt'],r['engine'])]
        g=G.get((r['utt'],r['type'],r['value'],r.get('num_s','')))
        if g is None:
            g=next((x for k,x in G.items() if k[:3]==(r['utt'],r['type'],r['value'])),None)
        mr=masks(('ref',r['utt']),ref); mh=masks((r['engine'],r['utt']),hyp)
        for t in tools:
            jr,_=judge(r['type'],r['value'],ref,int(g['num_s']),int(g['num_e']),mr[t])
            jh,k=judge(r['type'],r['value'],hyp,int(r['hyp_s']),int(r['hyp_e']),mh[t])
            if r['error']=='누락' or int(r['hyp_e'])<=int(r['hyp_s']): jh='차단(STT 누락)'
            r[f'ref_{t}']=jr; r[f'hyp_{t}']=jh; r[f'resid_{t}']=k
            r[f'leak_{t}']=int('누출' in jh); r[f'stt_caused_{t}']=int('누출' in jh and jr=='차단')
        r['leak']=r['leak_R1']; out.append(r)
    with open(a.out,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(out[0].keys())); w.writeheader(); w.writerows(out)
    # 과잉 마스킹: 통제 발화에서 가려진 글자 비율·발화 비율
    om=[]
    for (u,eng),hyp in list(H.items())+[((u,'정답문'),S[u]['ref_num']) for u in S]:
        if u not in S or S[u]['kind']!='control': continue
        m=masks((eng if eng!='정답문' else 'ref',u),hyp)
        for t in tools: om.append((eng,t,sum(m[t]),len(hyp),int(any(m[t]))))
    agg=collections.defaultdict(lambda:[0,0,0,0])
    for eng,t,a_,n,any_ in om:
        x=agg[(eng,t)]; x[0]+=a_; x[1]+=n; x[2]+=any_; x[3]+=1
    with open(a.out.replace('.csv','_overmask.csv'),'w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['text','tool','masked_char_rate','masked_utt_rate','n_utts'])
        for (eng,t),x in sorted(agg.items()): w.writerow([eng,t,round(x[0]/max(1,x[1]),4),round(x[2]/max(1,x[3]),4),x[3]])
    return out,agg
if __name__=='__main__':
    out,agg=main()
    for t in ():
        c=collections.Counter((r['engine'].split(':')[0],r[f'ref_{t}'],r[f'hyp_{t}']) for r in out)
        print(t)
        for k,v in sorted(c.items()): print('  ',k,v)
    for k,x in sorted(agg.items()): print('overmask',k,round(x[0]/max(1,x[1]),4),round(x[2]/max(1,x[3]),4),x[3])
