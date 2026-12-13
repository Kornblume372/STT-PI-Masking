"""라벨 문장 정리: 이중 표기 "(숫자)/(읽기)"를 숫자판·읽기판 두 문장으로 나누고 위치 대응표를 만든다.
kornum(baseline/ 폴더)을 쓴다. s0_nums.py가 import 경로를 잡아 준다."""
import re
from kornum import find_spans
DUAL=re.compile(r'\(([^()]*)\)\s*/\s*\(([^()]*)\)|\(([^()]*\d[^()]*)\)\s*\??\s*\(([^()\d]*[가-힣][^()\d]*)\)|\(([^()/]*\d[^()/]*)/\(([^()]*)\)')
def clean(s):
    s=re.sub(r'(?<![A-Za-z0-9._])@','',s)
    s=re.sub(r'(?<![A-Za-z가-힣])[nboulNBOUL]/','',s); s=re.sub(r'/[nboul](?![A-Za-z])','',s)
    s=re.sub(r'([가-힣])/',r'\1',s)
    s=re.sub(r'[+*\[\]{}]','',s).replace('/',' ')
    return re.sub(r'\s+',' ',s)
def build(raw):
    """returns num_text, read_text, segs[(ns,ne,rs,re,is_dual)]"""
    num=[];rd=[];segs=[];np_=0;rp=0;pos=0
    def add(a,b,dual):
        nonlocal np_,rp
        if not a and not b: return
        segs.append((np_,np_+len(a),rp,rp+len(b),dual)); num.append(a); rd.append(b); np_+=len(a); rp+=len(b)
    def plain(c):
        p=0
        for s,e,conv in find_spans(c):
            add(c[p:s],c[p:s],False); add(conv,c[s:e],True); p=e
        add(c[p:],c[p:],False)
    for m in DUAL.finditer(raw):
        plain(clean(raw[pos:m.start()]))
        g=[x for x in m.groups() if x is not None]
        add(clean(g[0]).strip(),clean(g[1]).strip(),True); pos=m.end()
    plain(clean(raw[pos:]))
    return ''.join(num),''.join(rd),segs
def map_span(segs,s,e):
    rs=re_=None
    for ns,ne,r0,r1,d in segs:
        if rs is None and s<ne and ne>ns: rs=r0 if d else r0+max(0,s-ns)
        if ns<e: re_=r1 if d else r0+min(e-ns,r1-r0)
    return rs,re_
