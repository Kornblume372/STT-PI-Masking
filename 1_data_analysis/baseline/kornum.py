"""한글로 읽은 숫자를 아라비아 숫자로 바꾸는 도구 (정답 보강·STT 출력 정규화 공용)"""
import re
DIG={'공':'0','영':'0','빵':'0','일':'1','하나':'1','이':'2','둘':'2','삼':'3','셋':'3','사':'4','넷':'4','오':'5','육':'6','륙':'6','칠':'7','팔':'8','구':'9'}
D1='공영일이삼사오육륙칠팔구'
_tok=r'(?:하나|둘|셋|넷|['+D1+r'])'
# 한 글자씩 읽은 숫자열: 공백으로 띄운 3개 이상, 또는 붙여 쓴 4개 이상 (다시/에 는 구분자로 허용)
RUN=re.compile(r'(?<![가-힣])(?:'+_tok+r'(?:\s+|\s*(?:다시|에)\s+)){2,}'+_tok+r'(?=$|[^가-힣]|입니다|이에요|이예요|이고|이구|예요|에요|이요|번|이라|인데|으로|로 |요|이네|이거|이며|입니|이었|였)|(?<![가-힣])['+D1+r']{4,}(?:\s*(?:다시|에)?\s*['+D1+r']{2,})*')
def run_to_digits(s):
    return ''.join(DIG[t] for t in re.findall(r'하나|둘|셋|넷|['+D1+r']',re.sub(r'다시|에','',s)))
N19='일이삼사오육륙칠팔구'
PV=re.compile(r'(?<![가-힣])(?=[^\s]*[십백천]|['+N19+r']?\s?[십백천])(?:(['+N19+r']?)\s?천)?\s?(?:(['+N19+r']?)\s?백)?\s?(?:(['+N19+r']?)\s?십)?\s?(['+N19+r']?)(?![십백천])')
def pv_to_int(m):
    a,b,c,d=m.groups(); t=m.group()
    v=0
    if '천' in t: v+=int(DIG.get(a,'1'))*1000
    if '백' in t: v+=int(DIG.get(b,'1'))*100
    if '십' in t: v+=int(DIG.get(c,'1'))*10
    if d: v+=int(DIG[d])
    return v
MONTH={'시':'10','유':'6'}
NUMW=r'(?:\d+|['+N19+r'공영십백천 ]+?)'
DATE=re.compile(r'(?<![가-힣])('+NUMW+r')\s?년\s?(?:생\s?)?('+NUMW+r'|시|유)\s?월\s?('+NUMW+r')\s?일')
def word_to_num(w):
    w=w.strip()
    if w.isdigit(): return w
    if w in MONTH: return MONTH[w]
    if re.search(r'[십백천]',w):
        m=PV.search(w); return str(pv_to_int(m)) if m and m.group().strip() else None
    d=run_to_digits(w); return d or None
def find_spans(text):
    """[(start,end,digits_text)] 변환 대상 구간. 날짜 → 숫자열 순."""
    out=[]
    for m in DATE.finditer(text):
        y,mo,d=(word_to_num(x) for x in m.groups())
        if y and mo and d and not all(x.strip().isdigit() for x in m.groups()): out.append((m.start(),m.end(),f'{y}년 {mo}월 {d}일'))
    for m in RUN.finditer(text):
        if any(a<m.end() and m.start()<b for a,b,_ in out): continue
        g=m.group().rstrip(); parts=re.split(r'\s*(다시|에)\s*',g)
        conv=''.join((' '+p+' ') if p in('다시','에') else run_to_digits(p) for p in parts)
        if len(re.sub(r'\D','',conv))>=3: out.append((m.start(),m.start()+len(g),conv.strip()))
    return sorted(out)
def canon_date(s):
    """날짜 표현 → (yy 또는 yyyy)+mm+dd, 못 읽으면 None"""
    m=re.search(r'('+NUMW+r')\s?년\s?(?:생\s?)?('+NUMW+r'|시|유)\s?월\s?(?:('+NUMW+r')\s?일)?',s)
    if not m: return None
    y,mo,d=(word_to_num(x) if x else None for x in m.groups())
    if not y or not mo: return None
    return f'{y}{int(mo):02d}'+(f'{int(d):02d}' if d else '')
def canon_digits(s):
    """개인정보 구간 하나를 최대한 숫자열로: 자릿값 읽기·한 글자 읽기·숫자 혼합 모두 처리"""
    s=re.sub(r'(시|유)\s?월',lambda m:MONTH[m.group(1)]+'월',s)
    def pv(m):
        return str(pv_to_int(m)) if m.group().strip() and re.search(r'[십백천]',m.group()) else m.group()
    s=PV.sub(pv,s)
    s=re.sub(r'하나|둘|셋|넷|['+D1+r']',lambda m:DIG[m.group()],s)
    return re.sub(r'\D','',s)
if __name__=='__main__':
    for t in ['계좌번호는 일 공 공 일 공 공 다시 일 공 다시 일 공 공 일 공 공 입니다','공일공삼사오육육오사삼 입니다','칠십 구 년 이 월 이십 이 일입니다','83년 1월 1일','이사를 가서 일이 많아요','통장 번호는 한국은행 일 일 공 삼 삼 삼 이 사 이 삼 일 일 공 이거구요','천 구백 구십 년 시 월 십 일','오 육 칠 팔이에요']:
        print(t,'=>',find_spans(t))
    for t in ['공 일 공 일 이 삼 사 오 육 칠 팔','이백 이 다시 이','천 구백 구십 년 시 월 십 일','010-1234 오륙칠팔','팔 공 팔 공 다시 공 팔','이천 사백 삼 호','십 삼 월 팔십 구 년']: print(t,'=>',canon_digits(t))
