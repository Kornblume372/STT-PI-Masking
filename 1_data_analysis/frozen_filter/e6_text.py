"""Optional name, address and spoken-email spans in one Korean STT utterance."""
import re
from mask_new import ROOT
import sys

sys.path.insert(0, str(ROOT / "baseline"))
from s3_mask import SUR


# Existing project surname characters. No development names or places are used.
NAME = rf"[{SUR}][\s,·]*[가-힣][\s,·]*[가-힣]"
ENDING = r"(?:입니다|이에요|예요|이요|이라고|라고|이고요|이구요|고요|구요)"
NAME_RULES = [
    re.compile(rf"(?:성함|성명|예금주|명의자|가입자\s*이름|고객\s*이름|제\s*이름)"
               rf"(?:은|는|이|가|요)?[\s,:]*(?P<name>{NAME})(?={ENDING}|[\s.,?!]|$)"),
    re.compile(rf"(?<![가-힣])(?P<name>{NAME})\s*(?=고객\s*님|상담\s*(?:사|원)|님(?:께|이|은|과|이시|[,\s.!?]|$))"),
    re.compile(rf"(?:상담\s*(?:사|원)|담당자|예금주|저는|제가)\s*[,·:]?\s*(?P<name>{NAME})"
               rf"(?=\s*(?:{ENDING}|[.,?!]|$))"),
    re.compile(rf"^\s*(?:(?:네|예|아|어)[,\s]+)?(?P<name>{NAME})(?=\s*{ENDING}(?:[.,?!\s]|$))"),
]

NUMBER = r"(?:[0-9]+(?:,[0-9]{3})*(?:\s*[-의]\s*[0-9]+)?|[영공일이삼사오육륙칠팔구십백천]{1,10})"
ADDR_PREFIX = r"[가-힣0-9]{1,12}(?:특별자치시|특별시|광역시|특별자치도|도|시|군|구|읍|면|리|동|대로|번길|길|로|아파트|빌딩|빌라|타워|단지)"
ADDR_NUMBER = rf"{NUMBER}\s*(?:번지|번길|동|호|층)"
ADDRESS_CHAIN = re.compile(
    rf"(?<![가-힣0-9])(?P<addr>(?:(?:{ADDR_PREFIX})\s+){{0,5}}"
    rf"(?:{ADDR_NUMBER})(?:\s*[,·]?\s*{ADDR_NUMBER}){{0,4}})"
)
ROAD = re.compile(rf"(?<![가-힣0-9])(?P<addr>(?:(?:{ADDR_PREFIX})\s+){{0,4}}"
                  rf"[가-힣0-9]{{1,10}}(?:대로|번길|길|로)\s+[0-9]+(?:[,\-][0-9]+)*)")
ADDRESS_CUE = re.compile(r"(?:주소|거주지|배송지|자택|아파트|오피스텔|빌라|빌딩)\s*(?:은|는|이|가|요)?[\s,:]*$")
ADDRESS_DETAIL = re.compile(ADDR_NUMBER)


# ROAD already consumes the leading Arabic numeral. A Korean place-value
# continuation followed by won makes that numeral part of a price.
WON_CONTINUATION = re.compile(r"\s*[십백천만억조경][영공일이삼사오육륙칠팔구십백천만억조경0-9,\s]*원")


def address_spans(text, exclude_money=False):
    hits = []
    for m in ROAD.finditer(text):
        if exclude_money and WON_CONTINUATION.match(text, m.end()):
            continue
        if re.match(r"\s*(?:분|시간|초|원|명|개|년|개월|일간|회|%|퍼센트)", text[m.end():]):
            continue
        hits.append((m.start("addr"), m.end("addr"), "V7"))
    for m in ADDRESS_CHAIN.finditer(text):
        body = m["addr"]
        units = list(ADDRESS_DETAIL.finditer(body))
        if not units:
            continue
        # Require two units, an address prefix, a locative cue, or a substantial
        # room number. A free-standing "이동" or "일층" is too ambiguous.
        room = re.fullmatch(r"(?:[0-9]{3,}|[0-9]+(?:,[0-9]{3})+|[일이삼사오육칠팔구]?[백천][일이삼사오육칠팔구십백천]*)\s*호", body)
        if (len(units) > 1 or units[0].start() > 0 or room
                or ADDRESS_CUE.search(text[max(0,m.start()-15):m.start()])):
            hits.append((m.start("addr"), m.end("addr"), "V7"))
    return hits


# The Korean names of letters are an alphabet, not a list of email users.
SPELLED = (r"더블유|에이치|더블|더블류|제트|제이|에이|비|씨|시|디|이|에프|지|아이|케이|엘|"
           r"엠|엔|오|피|큐|알|에스|티|유|브이|엑스|와이|지드|"
           r"언더바|하이픈|대시|공|영|일|삼|사|육|칠|팔|구")
LOCAL_TOKEN = rf"(?:[A-Za-z0-9_+.-]++|{SPELLED})"
LOCAL_END = re.compile(rf"(?<![가-힣A-Za-z0-9])(?P<id>{LOCAL_TOKEN}(?:[ ,·]*+{LOCAL_TOKEN}){{0,30}}+)[\s,]*$")
MAIL_CUE = re.compile(r"(?:이?메일(?:\s*주소)?)(?:은|는|이|가|요)?\s*[,：:]?\s*")
DOMAIN_END = re.compile(r"(?:닷|점|도트|\.)\s*(?:com|net|org|kr|컴|넷|오알지|케이알)", re.I)
# A spaced-out label or a Korean rendering of a provider is accepted.
DOMAIN_LABEL = re.compile(r"[가-힣A-Za-z0-9-]+(?:\s+[A-Za-z0-9-]+){0,7}$")
MARKER = re.compile(r"@|골\s*뱅\s*이|[가-힣]{2,3}")


def near_at(word):
    if word == "@" or re.sub(r"\s", "", word) == "골뱅이":
        return True
    # Syllable substitution or one missing syllable. The independent domain
    # ending and user-ID evidence are required even when this test succeeds.
    if len(word) == 3:
        return sum(a != b for a, b in zip(word, "골뱅이")) <= 1
    return len(word) == 2 and word in ("골뱅", "골이", "뱅이")


def email_spans(text):
    hits = []
    for ending in DOMAIN_END.finditer(text):
        start = max(0, ending.start()-110)
        head = text[start:ending.start()].rstrip()
        # Look for a marker preceding a domain label. Inspect each possible
        # syllable start so a Korean marker joined to the provider is detected.
        for i in range(len(head)-1, -1, -1):
            marker = MARKER.match(head, i)
            if not marker:
                continue
            lengths = [marker.end()-i]
            if lengths[0] == 3:
                lengths.append(2)
            for length in lengths:
                if not near_at(head[i:i+length]):
                    continue
                suffix = head[i+length:].strip(" ,")
                if not DOMAIN_LABEL.fullmatch(suffix):
                    continue
                before = head[:i].rstrip(" ,")
                local = LOCAL_END.search(before)
                cues = list(MAIL_CUE.finditer(before))
                if cues:
                    value = before[cues[-1].end():]
                    if re.fullmatch(r"[가-힣A-Za-z0-9_+.\-]+(?:[ ,·]+[가-힣A-Za-z0-9_+.\-]+){0,8}", value):
                        pos = cues[-1].end()
                    elif local:
                        pos = local.start("id")
                    else:
                        continue
                elif local:
                    pos = local.start("id")
                else:
                    continue
                if not re.search(r"[가-힣A-Za-z0-9]", before[pos:]):
                    continue
                hits.append((start+pos, ending.end(), "V8"))
                break
            if hits and hits[-1][1] == ending.end():
                break
        else:
            # With a broken/missing marker require an explicit email prompt
            # and an ASCII local part; this avoids masking mentions of websites.
            cues = list(MAIL_CUE.finditer(head))
            if cues and re.fullmatch(r"[A-Za-z0-9][ A-Za-z0-9_.+-]{1,35}\s+[가-힣A-Za-z0-9]{1,15}(?:\s+[가-힣A-Za-z0-9]{1,15})?", head[cues[-1].end():]):
                hits.append((start+cues[-1].end(), ending.end(), "V8"))
    return hits


def text_parts(text, exclude_money=False):
    names = [(m.start("name"), m.end("name"), "V6")
             for rule in NAME_RULES for m in rule.finditer(text)
             if re.sub(r"[\s,·]", "", m["name"]) not in {"어떻게","무엇을","무엇이","누구신","누구를"}]
    return {"V6": names, "V7": address_spans(text, exclude_money), "V8": email_spans(text)}
