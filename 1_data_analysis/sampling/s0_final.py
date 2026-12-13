"""표본 4,072개(개인정보 발화 3,072 + 통제 1,000)를 고르고 stage0/sample_list.csv, pii_gold.csv, value_dict.csv를 쓴다.
사용: python -I s0_final.py <출력 폴더, 예: $PII_WORK/stage0>. 입력: $PII_WORK의 rows_norm.pkl, gold_num.pkl, name_cand.pkl"""
import pickle,re,collections,os,sys,csv,hashlib,random
W=os.path.join(os.environ['PII_WORK'],''); OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from s0_norm import map_span
rows=pickle.load(open(W+'rows_norm.pkl','rb')); gold=pickle.load(open(W+'gold_num.pkl','rb'))
C,src=pickle.load(open(W+'name_cand.pkl','rb'))
STOP=set('''어떻게 이번에 이렇게 이해한 나중에 어차피 신청한 최근에 은행을 서울시 인터넷 최대한 한동안 주거래 안돼서 어디로 기존에 선택할 주소지 이자율 여기서 은행에 송금한 방문할 지정한 배우자 이용하 신청을 선택한 선택을 금액을 오히려 전에도 제대로 설명한 신용도 신분증 차라리 이해하 강아지 여보세 고양시 주식에 문자로 하기에 선착순 여기에 지난번 성북구 서류를 신청하 정수기 서류에 기계를 마음에 어디서 지정할 지출하 천천히 채워야 기억을 이자를 조회를 우연히 연결을 금리도 인출되 정리한 국세청 여쭤본 이전에 안내를 모아둔 신규로 연락받 이사를 이거에 마우저 제닉스 이번주 지금의 최초에 오해를 소비한 오지랖 소득도 지난달 소지하 기억하 하루에 어렵다 장사만 원하던 이메일 전해진 설정할 구매할 여윳돈 고민하 원한다 주유를 주소랑 지나간 지앤피 정해놓 한국어 주식을 안됐던 정보력 이해를 모바일 금융로 송금을 어디에 신규면 이사한 정말로 고려중 전화만 정하세 하기엔 소유하 안되면 제공되 지정해 유지돼 설명해 하지만 전화로 유치원 금담보 한글로 신청만 어플에 변경도 심하세 이쪽에 마포구 이용한 강남구 천만원 이름에 어렵죠 은행의 권리를 고마워 신입생 손녀딸 성남시 한번씩 신경을 기억력 한도도 제출받 은행동 소득을 주거하 이런게 이루어 전월에 선납한 명의자 백만원 연결해 이십만 한다면 편하게 신용평 안내도 어려워 진화하 안됐어 용산구 주문한 이름만 한번도 이해좀 어디다 여행사 어렵네 양화로 연희동 선결제 하구시 이름을 전화한 제출을 문의를 전화를 신림로 설치를 서초구 어플로 전화같 지그음 지금으 원금을 어쩌지 권선구 강북구 구매한 전화해 안된다 조율을 기존의 조금만 제공하 신규명 최고다 이편한 지난주 지금은 지금도 오백만 이백만 이천만 오천만 육백만 구백만 이십만 오십만'''.split())
AMB=set('이대출 이주민 한라봉 천혜향 이해결 김모두 최고기 한아름 한여름 이여름 김가을 김사랑 김행복 이사랑 이보람 장나라 신나라 금나라 이나라 김하나 정이름 강이지 김대출 한몰라 왕적금 김고객 박고객 이라오 백설양 최적금 김이자 김부자 김혼자 김금융 김삼성 이우리 김대한 고아성 한지원'.split())
SUR=set('김이박최정강조윤장임한오서신권황안송류유전홍고문양손배백허남심노하곽성차주우구민진엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용지나')
NAMES={n for n,c in C.items() if len(n)==3 and n[0] in SUR and c>=2 and n not in STOP}|{'김마리아'}
NRE=re.compile(r'(?<![가-힣])('+'|'.join(sorted(NAMES,key=len,reverse=True))+r')(?=(이라고|이었습니다|였습니다|입니다|이에요|이구요|이고요|이고|고요|구요|예요|에요|이며|라고|이요|인데|이라|였고요|였구요|였고|였구|님|씨|요|고|은|는|이|가|의|으로|로)?(?![가-힣]))')
NCUE=re.compile(r'이름|성함|저는|제가|상담원|상담사|상담가|명의|예금주|본인|담당자|고객')
PROV='서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주|충청[남북]|전라[남북]|경상[남북]'
ATOK=r'(?:[가-힣]{1,6}\s(?:아파트|빌딩|빌라|오피스텔|타워)|[가-힣0-9\-]+(?:구|군|시|동|로|길|읍|면|리|가|번지|번길|호|층|아파트|빌딩|단지|타워|오피스텔|빌라)|\d[\d\-]*|다시)'
ADDR=re.compile(r'(?<![가-힣])(?:(?:'+PROV+r')(?:특별시|광역시|특별자치도|시|도)?\s+[가-힣0-9]{1,5}(?:시|구|군|동)|[가-힣]{2,4}(?:구|동)\s+(?=[가-힣 ]{0,8}\d))(?:\s*'+ATOK+r')*')
EXT=re.compile(r'\s*(?!여기|저기|거기|주소|이쪽|그쪽|앞으|다음|뒤로)(?:[가-힣]{1,4}\s+)?(?!여기|저기|거기|주소|이쪽|그쪽|앞으|다음|뒤로)'+ATOK)
EM=re.compile(r'[A-Za-z0-9._\-]+\s?@\s?[A-Za-z0-9가-힣\-]+(?:\.[A-Za-z]+)+|[A-Za-z0-9._\-]+\s*골뱅이\s*[A-Za-z가-힣]+(?:\.[A-Za-z]+|\s*(?:닷|점)\s*(?:컴|넷|com|net))+')
R={r['utt']:r for r in rows}
def add(r,t,val,s,e,cue=''):
    rs,re_=map_span(r['segs'],s,e)
    gold.append(dict(utt=r['utt'],split=r['split'],type=t,value=val,num_s=s,num_e=e,num_span=r['num'][s:e],read_span=r['read'][rs:re_] if rs is not None else '',read_s=rs,read_e=re_,cue=cue,cue_src='same'))
for r in rows:
    t=r['num']
    for m in NRE.finditer(t):
        n=m.group(1); ctx=t[max(0,m.start()-14):m.end()+8]
        if n in AMB and not NCUE.search(ctx) and not re.fullmatch(r'\W*'+n+r'\S{0,4}\W*',t): continue
        near=t[max(0,m.start()-12):m.end()+7]
        kind='상담원 이름' if (r['role']=='상담원' or re.search(r'상담원|상담사|상담가',near) or re.search(r'(은행|카드|증권|캐피탈|캐피털|보험|뱅크|금융|센터)\s*$',t[max(0,m.start()-12):m.start(1)])) else '고객 이름'
        add(r,kind,n,m.start(1),m.end(1))
    for m in ADDR.finditer(t):
        end=m.end()
        for _ in range(8):
            x=EXT.match(t,end)
            if not x: break
            end=x.end()
        full=t[m.start():end]
        v=re.sub(r'(\s*다시)+\s*$','',full.strip()); 
        if len(v.split())<2: continue
        add(r,'주소',re.sub(r'\s*다시\s*','-',re.sub(r'\s+',' ',v)),m.start(),m.start()+len(v))
    for m in EM.finditer(t): add(r,'이메일',re.sub(r'\s','',m.group()).lower(),m.start(),m.end())
# features
for g in gold:
    r=R[g['utt']]; rd=g['read_span']
    g.update(domain=r['domain'],call=r['call'],speaker=r['speaker'],role=r['role'],gender=r['gender'],age=r['age'],residence=r['residence'])
    isnum=g['value'].isdigit()
    g['n_chars']=len(g['value']); g['read_dasi']=int('다시' in rd) if isnum else ''
    g['read_zero']=('공' if '공' in rd else '영' if '영' in rd else '') if isnum else ''
    g['read_placevalue']=int(bool(re.search(r'십|백|천',rd))) if isnum else ''
    g['n_chunks']=len(re.findall(r'\d+',g['num_span'])) if isnum else ''
    g['dataset_set']='dev' if int(hashlib.md5(g['call'].encode()).hexdigest(),16)%2==0 else 'test'
# sampling
random.seed(20261208)
byval=collections.defaultdict(list)
for g in gold: byval[(g['type'],g['value'])].append(g)
sel={}; 
def cap(k):
    t,v=k
    if t=='주소' and not re.search(r'\d',v): return 2
    return 5
for k in sorted(byval,key=lambda k:len(byval[k])):
    G=byval[k]; have=set(R[u]['speaker'] for u in sel if any(x['utt']==u for x in G)) if len(G)<2000 else set()
    utts_with=set(x['utt'] for x in G)
    have=set(R[u]['speaker'] for u in utts_with if u in sel)
    cand=sorted(utts_with-set(sel),key=lambda u:(R[u]['split']!='valid',random.random()))
    for u in cand:
        if len(have)>=cap(k): break
        sp=R[u]['speaker']
        if sp in have: continue
        sel[u]='pii'; have.add(sp)
gutts=set(g['utt'] for g in gold)
FROZEN=os.path.exists(OUT+'/sample_list.csv')
if FROZEN:
    sel={r['utt']:r['kind'] for r in csv.DictReader(open(OUT+'/sample_list.csv',encoding='utf-8-sig'))}
def ctrl(split,n):
    pool=[r for r in rows if r['split']==split and r['utt'] not in gutts and re.search(r'\d',r['num']) and 10<=len(r['num'])<=120]
    random.shuffle(pool); seen=set(); out=[]
    for r in pool:
        if r['call'] in seen: continue
        seen.add(r['call']); out.append(r['utt'])
        if len(out)>=n: break
    return out
for u in ([] if FROZEN else ctrl('valid',500)+ctrl('train',500)): sel[u]='control'
for g in gold: g['in_sample']=int(g['utt'] in sel)
def zipof(r):
    d={'교육':'D60','금융':'D61','통신판매':'D62'}[r['domain']]
    return ('Validation/[원천]KtelSpeech_valid_%s_wav_0.zip'%d) if r['split']=='valid' else 'Training/[원천]KtelSpeech_train_D61_wav_0.zip'
cols=['utt','split','dataset_set','domain','call','speaker','role','gender','age','residence','type','value','n_chars','num_s','num_e','num_span','read_s','read_e','read_span','cue','cue_src','read_dasi','read_zero','read_placevalue','n_chunks','in_sample']
with open(OUT+'/pii_gold.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,cols,extrasaction='ignore'); w.writeheader(); w.writerows(sorted(gold,key=lambda g:(g['utt'],g['num_s'])))
ng=collections.Counter(g['utt'] for g in gold)
with open(OUT+'/sample_list.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['utt','kind','split','dataset_set','domain','call','speaker','role','gender','age','residence','wav_zip','wav_path','n_gold','ref_num','ref_read','raw'])
    for u in sorted(sel):
        r=R[u]; ds='dev' if int(hashlib.md5(r['call'].encode()).hexdigest(),16)%2==0 else 'test'
        w.writerow([u,sel[u],r['split'],ds,r['domain'],r['call'],r['speaker'],r['role'],r['gender'],r['age'],r['residence'],zipof(r),u+'.wav',ng[u],r['num'],r['read'],r['raw']])
with open(OUT+'/value_dict.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['type','value','n_utts','n_speakers','n_sampled_utts'])
    for (t,v),G in sorted(byval.items(),key=lambda x:(x[0][0],-len(x[1]))):
        w.writerow([t,v,len(G),len(set(g['speaker'] for g in G)),len(set(g['utt'] for g in G if g['in_sample']))])
pickle.dump((gold,sel),open(W+'gold_all.pkl','wb'))
# report
print('frozen',FROZEN,'controls with gold',sum(1 for u in sel if sel[u]=='control' and u in gutts),'pii w/o gold',sum(1 for u in sel if sel[u]=='pii' and u not in gutts))
print('gold',len(gold),'utts',len(gutts),'sample',collections.Counter(sel.values()),collections.Counter((R[u]['split'],sel[u]) for u in sel))
print('type | all inst | all values | sample inst | sample values | sample speakers | dev/test values')
for t in sorted(set(g['type'] for g in gold)):
    G=[g for g in gold if g['type']==t]; S=[g for g in G if g['in_sample']]
    dv=set(g['value'] for g in S if g['dataset_set']=='dev'); tv=set(g['value'] for g in S if g['dataset_set']=='test')
    print(t,'|',len(G),'|',len(set(g['value'] for g in G)),'|',len(S),'|',len(set(g['value'] for g in S)),'|',len(set(g['speaker'] for g in S)),'|',len(dv),len(tv),'test-only',len(tv-dv))
