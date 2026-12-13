"""Independent numeric safeguards. Each detector consumes just the current STT string."""
import re

from mask_new import READING
import s3_mask as old
from kornum import DATE, word_to_num


def base_spans(text, v3=True):
    """Turn off only the list-normalization step in the original s3_mask.r3."""
    if v3:
        return old.r3(text)
    mixed, first_map = old.apply_subs(text, old.subs_mix(text))
    restored, cue_map = old.apply_subs(mixed, old.subs_cue(mixed))
    name = re.compile(r"(?<![가-힣])([" + old.SUR + r"][가-힣]{2})(?=\s?(?:이었습니다|였습니다))")
    rules = (old.r1, old.zone, old.names_extra, old.addr_zone, old.dates_extra)
    hits = [span for detector in rules for span in detector(restored)]
    hits += [(m.start(1), m.end(1), "이름") for m in name.finditer(restored)]
    result = []
    for start, end, label in hits:
        if start < len(cue_map) and end > start:
            a, b = cue_map[start][0], cue_map[end - 1][1]
            result.append((first_map[a][0], first_map[b - 1][1], label))
    return result


# Join only ordinary separators and a small grammatical class of spoken separators
# and hesitation words. This list contains neither identifiers nor their misreadings.
TOKEN = r"(?:\d+|하나|다섯|여섯|일곱|여덟|아홉|[공영빵일이삼사오육륙칠팔구둘셋넷])"
JOIN = r"(?:[\s,./·-]*(?:(?:다시|대시|하이픈|에|의|아|어|음)[\s,./·-]*)?)"
RUN = re.compile(r"(?<![가-힣\d])" + TOKEN + r"(?:" + JOIN + TOKEN + r")*")
CONNECTOR = re.compile(r"다시|대시|하이픈|[에의아어음]")
NUMBER_CUE = re.compile(r"(?:계좌|통장|카드|비밀|고객|회원|승인|인증|접수|주문|전화|등록|주민)\s*번호|"
                        r"연락처|휴대폰|핸드폰|계좌|비번|보안\s*코드|CVC", re.I)
NUMBER_LABELS = old.NUMERIC | {"숫자답변", "숫자6+", "긴숫자", "보호구간", "기타번호"}
UNIT = re.compile(r"\s*(?:퍼센트|포인트|시간|개월|년|월|원|억|만|천|백|십|분|초|명|개|건|회|층|호|%)")


def mixed_extensions(text):
    anchors = [(s,e) for s,e,label in old.r1(text) + old.zone(text) if label in NUMBER_LABELS]
    output = []
    for match in RUN.finditer(text):
        a, b = match.span()
        body = match.group()
        if not re.search(r"\d", body) or not re.search(r"[가-힣]", body):
            continue
        if UNIT.match(text,b) or len(READING.findall(CONNECTOR.sub("",body))) < 6:
            continue
        if b < len(text) and "가" <= text[b] <= "힣":
            if not re.match(r"(?:입니다|번|이에요|예요|이요|이네|이라|이고|으로|로|요|구요|고요)",text[b:]):
                continue
        cue_context = re.split(r"[.!?]",text[max(0,a-25):a])[-1]
        if NUMBER_CUE.search(cue_context) or any(s < b and a < e for s,e in anchors):
            output.append((a,b,"V2"))
    return output


SHORT_CUE = re.compile(r"(?:비밀\s*번호|비번|승인\s*번호|인증\s*(?:번호|코드)|"
                       r"보안\s*코드|유효\s*기간|CVC|CVV)\s*(?:은|는|이|가|요|를|을|이요)?\s*[:：,]?\s*",re.I)
SHORT_NUMBER = re.compile(r"(?:\d{3,5}(?!\d)|(?:(?:하나|둘|셋|넷|[공영빵일이삼사오육륙칠팔구])[ ,]*){3,5})")
ANSWER_END = re.compile(r"\s*(?:번)?\s*(?:입니다|이에요|예요|이요|요|이고요|이고|구요|고요|"
                        r"(?:으)?로\s*(?:할게요|하겠습니다))?[.!?\s]*$")


def short_codes(text):
    output = []
    for cue in SHORT_CUE.finditer(text):
        match = SHORT_NUMBER.match(text,cue.end())
        if match and not UNIT.match(text,match.end()):
            # Do not cut a longer identifier or Korean word at the five-token cap.
            tail = text[match.end():]
            if not tail or not tail[0].isalnum() or ANSWER_END.fullmatch(tail):
                output.append((match.start(),match.end(),"V4"))
    # A terse reply can mention a short code without naming it. Require the
    # complete utterance to consist of the number and a normal answer ending.
    lead = re.match(r"^\s*(?:(?:네|예)[,\s]+)?",text)
    match = SHORT_NUMBER.match(text,lead.end())
    if match and ANSWER_END.fullmatch(text[match.end():]):
        output.append((match.start(),match.end(),"V4"))
    return output


def calendar_dates(text):
    hits=[]
    for match in DATE.finditer(text):
        y, mo, d = (word_to_num(w) for w in match.groups())
        if y and mo and d and len(y) in (2,4) and 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            start = match.start()
            while start < match.end() and text[start].isspace():
                start += 1
            hits.append((start,match.end(),"V5"))
    return hits


def numeric_parts(text):
    return {"V2": mixed_extensions(text), "V4": short_codes(text),
            "V5": calendar_dates(text), "V10": old.r2(text)}
