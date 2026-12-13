"""Mask personal information in a Korean call transcript produced by speech-to-text.

The filter sits after STT and before storage. It reads only the transcript text:

    from mask_transcript import mask_transcript
    mask_transcript("네 제 번호는 공일공 일이삼사 오육칠팔입니다")
    # -> '네 제 번호는 ■■■■■■■■■■■■■입니다'

Four observations from the experiments shape the rules.

1. STT often writes a spoken number in Hangul ("공일공"), which digit-only
   patterns cannot see. A run of digit readings is masked where it stands, without
   converting it to digits first.
2. STT often splits one number into several chunks ("010, 1234, 5678"). Chunks are
   joined before the number patterns are applied.
3. Names frequently appear without a lead-in word such as "성함은". A Korean NER
   model supplies person and place spans.
4. Names, addresses and spoken e-mail addresses need their own rules.

`version="slides"` is the version whose results are shown on the slides. The
default `version="improved"` adds the changes listed under IMPROVEMENTS below.
They were chosen on the development half of the data only.

Python 3.11 or later. The rules use only the standard library; the NER step needs
`torch` and `transformers`. Command line: `python mask_transcript.py --help`.
"""
from __future__ import annotations

import os
import re
import threading
import unicodedata

__all__ = ["mask_transcript", "find_pii_spans", "IMPROVEMENTS"]
__version__ = "2.0"

Span = tuple[int, int, str]

# Changes in the default "improved" version over "slides". Each can be switched off.
IMPROVEMENTS = {
    "extend_runs": "A masked number is extended over number chunks that directly adjoin it.",
    "place_value_tail": "A digit run that ends in a place-value reading (…팔십오) is masked as a whole.",
    "digit_list": "Four or more single digits dictated one by one (1, 2, 3, 4) are masked.",
    "leading_zero": "A free-standing number of four or more digits that starts with 0 is masked.",
    "address_phrase": "Building names and unit numbers between or right after address parts are masked.",
    "email_zone": "The answer that follows an e-mail cue is masked; 'at' and spelled-out endings are read.",
    "birthday_zone": "A birth date after a birthday cue is masked from its first to its last digit.",
    "name_repeat": "Every further mention of a masked name of three or more syllables is masked.",
    "self_intro": "'전 <name>입니다' is read like '저는 <name>입니다'.",
    "name_boundary": "Name rules no longer fire in the middle of a longer word.",
    "road_particle": "The particle 으로 and decimals are no longer read as a road name and house number.",
    "addr_stop": "Function words such as 다시 or 대로 no longer count as address parts.",
    "ner_fragments": "One-syllable fragments predicted by the NER model are ignored.",
    "lone_place": "A place name with no other sign of an address around it is left readable.",
}
_NONE: frozenset = frozenset()
_SLIDES = _NONE
_IMPROVED = frozenset(IMPROVEMENTS)


# ---------------------------------------------------------------------------
# 1. Korean number words
# ---------------------------------------------------------------------------
_DIGIT = {"공": "0", "영": "0", "빵": "0", "일": "1", "하나": "1", "이": "2", "둘": "2",
          "삼": "3", "셋": "3", "사": "4", "넷": "4", "오": "5", "육": "6", "륙": "6",
          "칠": "7", "팔": "8", "구": "9"}
_D1 = "공영일이삼사오육륙칠팔구"
_TOK = r"(?:하나|둘|셋|넷|[" + _D1 + r"])"
# Digits read one by one: three or more separated by spaces, or four or more joined.
_SERIAL = re.compile(
    r"(?<![가-힣])(?:" + _TOK + r"(?:\s+|\s*(?:다시|에)\s+)){2,}" + _TOK
    + r"(?=$|[^가-힣]|입니다|이에요|이예요|이고|이구|예요|에요|이요|번|이라|인데|으로|로 |요|이네|이거|이며|입니|이었|였)"
    + r"|(?<![가-힣])[" + _D1 + r"]{4,}(?:\s*(?:다시|에)?\s*[" + _D1 + r"]{2,})*")
_N19 = "일이삼사오육륙칠팔구"
_PLACE_VALUE = re.compile(
    r"(?<![가-힣])(?=[^\s]*[십백천]|[" + _N19 + r"]?\s?[십백천])(?:([" + _N19 + r"]?)\s?천)?\s?(?:(["
    + _N19 + r"]?)\s?백)?\s?(?:([" + _N19 + r"]?)\s?십)?\s?([" + _N19 + r"]?)(?![십백천])")
_MONTH = {"시": "10", "유": "6"}
_NUMW = r"(?:\d+|[" + _N19 + r"공영십백천 ]+?)"
_DATE = re.compile(r"(?<![가-힣])(" + _NUMW + r")\s?년\s?(?:생\s?)?(" + _NUMW + r"|시|유)\s?월\s?(" + _NUMW + r")\s?일")


def _serial_to_digits(s: str) -> str:
    return "".join(_DIGIT[t] for t in re.findall(r"하나|둘|셋|넷|[" + _D1 + r"]", re.sub(r"다시|에", "", s)))


def _place_value_to_int(m: re.Match) -> int:
    a, b, c, d = m.groups()
    t = m.group()
    v = 0
    if "천" in t:
        v += int(_DIGIT.get(a, "1")) * 1000
    if "백" in t:
        v += int(_DIGIT.get(b, "1")) * 100
    if "십" in t:
        v += int(_DIGIT.get(c, "1")) * 10
    if d:
        v += int(_DIGIT[d])
    return v


def _word_to_num(w: str) -> str | None:
    w = w.strip()
    if w.isdigit():
        return w
    if w in _MONTH:
        return _MONTH[w]
    if re.search(r"[십백천]", w):
        m = _PLACE_VALUE.search(w)
        return str(_place_value_to_int(m)) if m and m.group().strip() else None
    return _serial_to_digits(w) or None


def _spoken_numbers(text: str) -> list[tuple[int, int, str]]:
    """(start, end, digits) for spoken dates and serial digit runs."""
    out = []
    for m in _DATE.finditer(text):
        y, mo, d = (_word_to_num(x) for x in m.groups())
        if y and mo and d and not all(x.strip().isdigit() for x in m.groups()):
            out.append((m.start(), m.end(), f"{y}년 {mo}월 {d}일"))
    for m in _SERIAL.finditer(text):
        if any(a < m.end() and m.start() < b for a, b, _ in out):
            continue
        g = m.group().rstrip()
        parts = re.split(r"\s*(다시|에)\s*", g)
        conv = "".join((" " + p + " ") if p in ("다시", "에") else _serial_to_digits(p) for p in parts)
        if len(re.sub(r"\D", "", conv)) >= 3:
            out.append((m.start(), m.start() + len(g), conv.strip()))
    return sorted(out)


def _canon_digits(s: str) -> str:
    """Best-effort digit string for a span that mixes readings and digits."""
    s = re.sub(r"(시|유)\s?월", lambda m: _MONTH[m.group(1)] + "월", s)

    def pv(m):
        return str(_place_value_to_int(m)) if m.group().strip() and re.search(r"[십백천]", m.group()) else m.group()

    s = _PLACE_VALUE.sub(pv, s)
    s = re.sub(r"하나|둘|셋|넷|[" + _D1 + r"]", lambda m: _DIGIT[m.group()], s)
    return re.sub(r"\D", "", s)


# ---------------------------------------------------------------------------
# 2. Basic pattern: digit-shaped numbers and cue words (the baseline rule R1)
# ---------------------------------------------------------------------------
_J = r"(?:\s*(?:다시|에|-)\s*|\s*)"   # separator between digit chunks
_NUM = r"\d(?:" + _J + r"\d)*"
_GAP = r"[^0-9]{0,25}?"
SURNAMES = ("김이박최정강조윤장임한오서신권황안송류유전홍고문양손배백허남심노하곽성차주우구민진엄채원천방공현함변"
            "염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용")
_SUR = SURNAMES
_REGION = (r"(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주|"
           r"충청[남북]|전라[남북]|경상[남북])")
_BASIC_RULES = [
    ("주민번호", re.compile(r"(?<!\d)\d{6}" + _J + r"[1-4]\d{6}(?!\d)")),
    ("카드번호", re.compile(r"(?<!\d)\d{4}" + _J + r"\d{4}" + _J + r"\d{4}" + _J + r"\d{4}(?!\d)")),
    ("전화번호", re.compile(r"(?<!\d)0(?:1[016789]|2|[3-6]\d|70)" + _J + r"\d{3,4}" + _J + r"\d{4}(?!\d)")),
    ("이메일", re.compile(r"[A-Za-z0-9._\-]+\s?@\s?[A-Za-z0-9가-힣\-]+(?:\.[A-Za-z]+)+|[A-Za-z0-9._\-]+\s*골뱅이\s*"
                       r"[A-Za-z가-힣]+(?:\s*(?:닷|점)\s*(?:컴|넷|com|net)|\.[A-Za-z]+)+")),
    ("계좌번호", re.compile(r"(?:계좌|통장|은행)" + _GAP + r"(" + _NUM + r")")),
    ("주민번호", re.compile(r"주민" + _GAP + r"(" + _NUM + r")")),
    ("카드번호", re.compile(r"카드\s*번호" + _GAP + r"(" + _NUM + r")")),
    ("전화번호", re.compile(r"(?:전화\s*번호|연락처|휴대폰|핸드폰)" + _GAP + r"(" + _NUM + r")")),
    ("생년월일", re.compile(r"(?:생년월일|생일)" + _GAP + r"(\d{2,4}\s?년\s?(?:생\s?)?\d{1,2}\s?월\s?\d{1,2}\s?일|" + _NUM + r")")),
    ("생년월일", re.compile(r"\d{2,4}\s?년\s?\d{1,2}\s?월\s?\d{1,2}\s?일\s?생")),
    ("비밀번호", re.compile(r"(?:비밀\s*번호|비번)" + _GAP + r"(" + _NUM + r")")),
    ("유효기간", re.compile(r"유효\s*기간" + _GAP + r"(\d{1,2}\s?월\s?\d{2,4}\s?년|\d{2,4}\s?년\s?\d{1,2}\s?월|" + _NUM + r")")),
    ("CVC", re.compile(r"(?:CVC|cvc|씨브이씨|보안\s*코드)" + _GAP + r"(" + _NUM + r")")),
    ("기타번호", re.compile(r"(?:주문|고객|회원|납부자|사업자|승인|접수|인증|운송장|송장)\s*(?:등록\s*)?번호" + _GAP + r"(" + _NUM + r")")),
    ("긴숫자", re.compile(r"(?<!\d)\d(?:" + _J + r"\d){8,}(?!\d)(?!\s*(?:원|만|억))")),
    ("이름", re.compile(r"(?:이름은|성함은|이름이|성함이|저는|예금주는|명의자는)\s*([가-힣]{2,4}?)"
                      r"(?=이고|이구|입니다|이에요|예요|에요|고요|구요|이며|라고|이라고|였|[\s,.]|$)")),
    ("이름", re.compile(r"(?:상담원|상담사)\s+([가-힣]{2,4}?)(?=입니다|이었습니다|였습니다|이라고|라고|[\s,.]|$)")),
    ("이름", re.compile(r"([가-힣]{3})\s*(?:상담원|상담사|고객님)")),
    ("주소", re.compile(
        r"(?<![가-힣])" + _REGION + r"(?:특별시|광역시|특별자치도|시|도)?\s+[가-힣0-9]{1,5}(?:시|구|군|동)"
        r"(?:\s*(?:[가-힣]{1,6}\s(?:아파트|빌딩|빌라|오피스텔|타워)|[가-힣0-9\-]+(?:구|군|시|동|로|길|읍|면|리|가|번지|번길|호|층|"
        r"아파트|빌딩|단지|타워|오피스텔|빌라)|\d[\d\-]*|다시))*")),
    ("주소", re.compile(r"주소[는가]?\s+((?:[가-힣0-9\-]+(?:구|군|시|동|로|길|번지|호|층|아파트|빌딩)|\d[\d\-]*|다시)"
                      r"(?:\s+(?:[가-힣0-9\-]+(?:구|군|시|동|로|길|번지|호|층|아파트|빌딩)|\d[\d\-]*|다시))+)")),
    ("이름", re.compile(r"(?:^|[.,?!]\s*|네,?\s+|예,?\s+)([" + _SUR + r"][가-힣]{2})(?=이고요|이구요|고요|구요|입니다|이에요|예요|이요|,)")),
    ("이름", re.compile(r"(?:은행|카드|증권|캐피탈|캐피털|뱅크|보험|학원|센터|쇼핑|스터디|교육)\s*([" + _SUR + r"][가-힣]{2})\s?(?=입니다|이었습니다|였습니다)")),
    ("이름", re.compile(r"(?:예금주|담당자|명의자|이름|성함)\s+([" + _SUR + r"][가-힣]{2})(?![가-힣]{2})")),
    ("이름", re.compile(r"(?<![가-힣])([" + _SUR + r"][가-힣]{2})\s?(?:씨|님)(?![가-힣])")),
    ("숫자답변", re.compile(r"^\W*(\d(?:" + _J + r"\d){3,})\W*(?:번|입니다|이에요|에요|예요|이요|요)?\W*$")),
    ("숫자6+", re.compile(r"(?<!\d)\d(?:" + _J + r"\d){5,}(?!\d)(?!\s*(?:원|만|억|개|번째|포인트|퍼센트|%))")),
    ("주소", re.compile(r"(?<![가-힣])[가-힣]{2,4}(?:구|동)\s+(?:[가-힣]{1,6}\s+)?\d[\d\-]*(?:\s*(?:다시|번지|호|동|층|[가-힣]{1,6}"
                      r"(?:아파트|빌딩|빌라))|\s*\d[\d\-]*)*")),
]
_ADDR_EXT = re.compile(
    r"\s*(?!여기|저기|거기|주소|이쪽|그쪽|앞으|다음|뒤로)(?:[가-힣]{1,4}\s+)?(?:[가-힣]{1,6}\s(?:아파트|빌딩|빌라|오피스텔|타워)|"
    r"[가-힣0-9\-]+(?:구|군|시|동|로|길|읍|면|리|가|번지|번길|호|층|아파트|빌딩|단지|타워|오피스텔|빌라)|\d[\d\-]*|다시)")
# name_boundary: the name must start a word. Two-syllable surnames keep four-syllable names whole.
_HONORIFIC = r"([가-힣]{3})\s*(?:상담원|상담사|고객님)"
_BASIC_RULES_V2 = [
    (label, re.compile(r"(?<![가-힣])([가-힣]{3}|(?:남궁|황보|제갈|선우|독고|사공|서문)[가-힣]{2})\s*(?:상담원|상담사|고객님)")
     if rx.pattern == _HONORIFIC else rx)
    for label, rx in _BASIC_RULES]
assert sum(a is not b for (_, a), (_, b) in zip(_BASIC_RULES, _BASIC_RULES_V2)) == 1
_SHORT_OK = {"숫자답변", "숫자6+", "비밀번호", "CVC", "유효기간", "생년월일", "이름", "주소", "이메일", "기타번호"}
_NUMERIC_LABELS = {"전화번호", "주민번호", "주민번호(부분)", "카드번호", "계좌번호", "비밀번호", "CVC", "유효기간",
                   "주문번호", "고객번호", "사업자번호", "승인번호", "기타 긴 번호", "생년월일"}


def _basic(text: str, on: frozenset = _NONE) -> list[Span]:
    out = []
    for label, rx in (_BASIC_RULES_V2 if "name_boundary" in on else _BASIC_RULES):
        for m in rx.finditer(text):
            s, e = m.span(1) if rx.groups else m.span()
            if s < 0:
                continue
            if label == "주소":
                for _ in range(8):
                    x = _ADDR_EXT.match(text, e)
                    if not x:
                        break
                    e = x.end()
            if label not in _SHORT_OK and len(re.sub(r"\D", "", text[s:e])) < 6:
                continue
            out.append((s, e, label))
    return out


# ---------------------------------------------------------------------------
# 3. Convert-then-mask steps
# ---------------------------------------------------------------------------
def _converted(text: str, on: frozenset = _NONE) -> list[Span]:
    """Convert spoken numbers to digits, apply the basic pattern, map back."""
    found = _spoken_numbers(text)
    out, mp, p = [], [], 0
    for s, e, conv in found:
        out.append(text[p:s])
        mp += list(range(p, s))
        out.append(conv)
        mp += [s + int(i * (e - s) / max(1, len(conv))) for i in range(len(conv))]
        p = e
    out.append(text[p:])
    mp += list(range(p, len(text)))
    result = []
    for s, e, label in _basic("".join(out), on):
        if s >= len(mp):
            continue
        a, b = mp[s], mp[min(e, len(mp)) - 1] + 1
        for x, y, _ in found:   # a converted run is masked as a whole
            if x < b and a < y:
                a, b = min(a, x), max(b, y)
        result.append((a, b, label))
    return result


def _substitute(text: str, subs):
    """Apply [(start, end, replacement)] and return the new text with a position map."""
    out, mp, p = [], [], 0
    for s, e, rep in sorted(subs):
        if s < p:
            continue
        out.append(text[p:s])
        mp += [(i, i + 1) for i in range(p, s)]
        out.append(rep)
        mp += [(s, e)] * len(rep)
        p = e
    out.append(text[p:])
    mp += [(i, i + 1) for i in range(p, len(text))]
    return "".join(out), mp


_LIST = re.compile(r"(?<![\d])\d{1,4}(?:\s*[,.]\s*(?:다시\s*,?\s*)?\d{1,4}|\s+(?:다시\s*,?\s*)?\d{1,4}){2,}"
                   r"(?!\s*(?:원|만|억|개|명|번째|퍼센트|%))")
_A = r"\d[\d\-]*(?:[\s,]+\d[\d\-]*)*"
_H = r"(?:하나|둘|셋|넷|[" + _D1 + r"])(?:[\s,]*(?:하나|둘|셋|넷|[" + _D1 + r"]))+"
_MIX = re.compile(_A + r"[\s,]*" + _H + r"(?![가-힣])|(?<![가-힣])" + _H + r"[\s,]*" + _A)
_H_RUN = re.compile(r"(?<![가-힣])" + _H + r"(?![가-힣]{2})")
_BRIDGE = re.compile(r"(?<!\d)\d{2,}(?:(?!년|월|일|원|만|천|억|개|동|호|층|시|분|번지|명|회|건)[가-힣]{1,3}\s?\d{2,}|\s\d{2,})+")


def _join_lists(text: str):
    """Chunks separated by commas, periods or spaces: "1, 2, 3, 4" -> 1234."""
    return [(m.start(), m.end(), re.sub(r"[\s,.]|다시", "", m.group())) for m in _LIST.finditer(text)
            if len(re.sub(r"\D", "", m.group())) >= 6 or len(re.findall(r"[,.]", m.group())) >= 2]


def _join_mixed(text: str):
    """Digits mixed with readings, repeated readings, and syllables between digit chunks."""
    out = []
    for m in _MIX.finditer(text):
        g = m.group().rstrip(" ,")
        d = _canon_digits(g)
        if len(d) >= 6:
            out.append((m.start(), m.start() + len(g), d))
    for m in _H_RUN.finditer(text):
        d = _canon_digits(m.group())
        if len(d) >= 6 and not any(s < m.end() and m.start() < e for s, e, _ in out):
            out.append((m.start(), m.end(), d))
    for m in _BRIDGE.finditer(text):
        d = re.sub(r"\D", "", m.group())
        if len(d) >= 7 and not any(s < m.end() and m.start() < e for s, e, _ in out):
            out.append((m.start(), m.end(), d))
    return out


_CUE_WORDS = ["상담원", "상담사", "계좌번호", "카드번호", "전화번호", "주민번호", "주민등록번호", "생년월일",
              "연락처", "휴대폰", "핸드폰", "비밀번호", "유효기간"]
_AGENT_NAME = (re.compile(r"[은는이가]?\s*[" + _SUR + r"][가-힣]{2}\s?(?:입니다|이었습니다|였습니다)"),
               re.compile(r"\s*[" + _SUR + r"][가-힣]{2}\s?(?:입니다|이었습니다|였습니다)"))


def _edit_distance(a: str, b: str) -> int:
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]


def _repair_cues(text: str):
    """Restore a misrecognised cue word when a number or a name follows it."""
    out = []
    for m in re.finditer(r"[가-힣]{3,8}", text):
        w = m.group()
        nxt = text[m.end():m.end() + 14]
        for c in _CUE_WORDS:
            pre = w[:len(c)]
            if len(pre) < 2 or (pre[0] != c[0] and pre[1] != c[1]):
                continue
            if len(pre) < len(c) or pre == c or any(w.startswith(x) for x in _CUE_WORDS):
                continue
            d = _edit_distance(pre, c)
            if not (d <= 1 or (len(c) >= 4 and d <= 2 and pre[:2] == c[:2])):
                continue
            if c in ("상담원", "상담사"):
                after = text[m.start() + len(c):m.start() + len(c) + 14]
                if not _AGENT_NAME[0].match(after) and not _AGENT_NAME[1].match(nxt):
                    continue
                out.append((m.start(), m.start() + len(c), c + " "))
                break
            if re.search(r"\d", text[m.end():m.end() + 20]):
                out.append((m.start(), m.start() + len(c), c))
                break
    return out


_ZONE = re.compile(r"(?:계좌\s?번호|카드\s?번호|전화\s?번호|주민\s?(?:등록\s?)?번호|연락처|휴대폰|핸드폰|비밀\s?번호|통장\s?번호)"
                   r"[은는이가요도]?\s*[^.?!\d]{0,12}(\d[^.?!]{0,38}\d)")
_NAME_STOP = set("상담원 상담사 고객님 이자율 이용료 신청서 이메일 주소지 지점장 은행원 이체일 연체료 수수료 이벤트 인터넷 "
                 "신용도 신분증 한도액 유효일 주거래 선생님 안내문 이번달 지난달 전화기 문의글 예금주 명의자 배우자".split())
_SPLIT_NAME = re.compile(r"(?<![가-힣])([" + _SUR + r"]\s[가-힣]{2})(?=\s?(?:입니다|이고요|이구요|고요|구요|이에요|예요|이고|였|이었))")
_GREETING = re.compile(r"안녕하|반갑습니다|지금까지|감사합니다|상담")
_GREETING_NAME = re.compile(r"(?<![가-힣])([" + _SUR + r"][가-힣]{2})(?=\s?(?:입니다|이었습니다|였습니다))")
_CUED_NAME = re.compile(r"(?:이름|성함|저|이들|예금주명?|명의)[은는이가]?\s+([" + _SUR + r"]\s?[가-힣]{2})"
                        r"(?=[\s,.]|이고|이구|고요|구요|입니다|이에요|예요|$)")
_CUED_NAME_V2 = re.compile(r"(?<![가-힣])" + _CUED_NAME.pattern)
# addr_stop: everyday words that only happen to end like an address part.
_ADDR_STOP = re.compile(
    r"다시|혹시|역시|잠시|즉시|수시|임시|동시|당시|표시|제시|무시|몇시|대로|그대로|바로|따로|서로|새로|주로|"
    r"실제로|별도로|추가로|무료로|유료로|번호|보호|신호|이동|자동|수동|활동|행동|변동|연동|작동|운동|감동|요구|청구|친구|"
    r"연구|누구|입구|출구|창구|가구|기구|도구|지구|복구|[0-9]+[일월]로|[0-9]+시")
_PAST_NAME = re.compile(r"(?<![가-힣])([" + _SUR + r"][가-힣]{2})(?=\s?(?:이었습니다|였습니다))")
_ADDR_TOKEN = re.compile(r"[가-힣0-9]+(?:특별시|광역시|시|구|군|동|로|길|아파트|빌딩|빌라|오피스텔|층|호|번지)(?![가-힣])")


def _zone(text: str) -> list[Span]:
    """From the first to the last digit in the clause that follows a number cue."""
    return [(m.start(1), m.end(1), "보호구간") for m in _ZONE.finditer(text)]


def _extra_names(text: str, on: frozenset = _NONE) -> list[Span]:
    out = [(m.start(1), m.end(1), "이름") for m in _SPLIT_NAME.finditer(text)]
    if _GREETING.search(text):
        out += [(m.start(1), m.end(1), "이름") for m in _GREETING_NAME.finditer(text) if m.group(1) not in _NAME_STOP]
    cued = _CUED_NAME_V2 if "name_boundary" in on else _CUED_NAME
    out += [(m.start(1), m.end(1), "이름") for m in cued.finditer(text) if m.group(1) not in _NAME_STOP]
    return out


def _address_zone(text: str, on: frozenset = _NONE) -> list[Span]:
    """Three or more administrative or building suffixes close together, with a digit."""
    tokens = list(_ADDR_TOKEN.finditer(text))
    if "addr_stop" in on:
        tokens = [t for t in tokens if not _ADDR_STOP.fullmatch(t.group())]
    out, i = [], 0
    while i < len(tokens):
        j = i
        while (j + 1 < len(tokens) and tokens[j + 1].start() - tokens[j].end() <= 14
               and tokens[j + 1].end() - tokens[i].start() <= 70):
            j += 1
        if j - i >= 2 and re.search(r"\d", text[tokens[i].start():tokens[j].end()]):
            out.append((tokens[i].start(), tokens[j].end(), "주소구간"))
        i = j + 1
    return out


def _extra_dates(text: str) -> list[Span]:
    out = [(m.start(), m.end(), "날짜") for m in re.finditer(r"(?<!\d)\d{5,6}일(?!\d)", text)]
    if re.search(r"월\s?일|생일|이름|년생", text):
        out += [(m.start(), m.end(), "날짜") for m in re.finditer(r"\d{2,4}\s?년\s?\d{1,2}\s?월\s?\d{1,2}\s?일", text)]
    return out


def _first_filter(text: str, on: frozenset = _NONE) -> list[Span]:
    """Join split numbers, repair cue words, then apply the basic pattern."""
    t1, m1 = _substitute(text, _join_mixed(text))
    t2, m2 = _substitute(t1, _join_lists(t1))
    t3, m3 = _substitute(t2, _repair_cues(t2))
    found = (_basic(t3, on) + _zone(t3) + _extra_names(t3, on) + _address_zone(t3, on) + _extra_dates(t3)
             + [(m.start(1), m.end(1), "이름") for m in _PAST_NAME.finditer(t3)])
    out = []
    for s, e, label in found:
        if s >= len(m3) or e <= s:
            continue
        for mp in (m3, m2, m1):
            s, e = mp[s][0], mp[min(e, len(mp)) - 1][1]
        out.append((s, e, label))
    return out


# ---------------------------------------------------------------------------
# 4. Mask in place: a run of digit readings is masked where it stands
# ---------------------------------------------------------------------------
_READING = re.compile(r"\d|하나|다섯|여섯|일곱|여덟|아홉|[공영빵일이삼사오육륙칠팔구둘셋넷]")
_SPOKEN_JOIN = re.compile(r"하이픈|대시|다시")
_QUANTITY = re.compile(
    r"\s*(?:퍼센트|퍼센츠|프로|포인트|시간|개월|킬로|미터|년|월|원|억|만|천|백|십|"
    r"분|초|시|명|개|건|회|번째|살|세|쪽|페이지|층|평|%|㎞|㎏|kg|km)")
# "삼오일이 소요" can consume the particle 이 as one more digit, so the word after
# the run is checked as well, optionally past a day word or a particle.
_DURATION = re.compile(r"\s*(?:일\s*)?(?:이|가|은|는|을|를)?\s*(?:소요|정도|후|이내|영업일)")
_MIN_READINGS = 4


def _hangul(ch: str) -> bool:
    return "가" <= ch <= "힣"


def _skip_punct(text: str, pos: int) -> int:
    while pos < len(text) and (text[pos].isspace() or unicodedata.category(text[pos]).startswith("P")):
        pos += 1
    return pos


_PLACE_TAIL = re.compile(r"(?:[십백천][일이삼사오육륙칠팔구]?)+")
_COUNTED = re.compile(
    r"\s*(?:퍼센트|퍼센츠|프로|포인트|시간|개월|킬로|미터|년|월|일|원|억|만|분|초|시|명|개|건|회|번째|살|세|쪽|페이지|층|평|%)")


def _in_place(text: str, on: frozenset = _NONE) -> list[Span]:
    out, pos = [], 0
    while first := _READING.search(text, pos):
        start, end = first.span()
        pos = end
        if start and _hangul(text[start]) and _hangul(text[start - 1]):
            continue
        parts = [first.group()]
        while True:
            pos = _skip_punct(text, end)
            join = _SPOKEN_JOIN.match(text, pos)
            if join:
                pos = _skip_punct(text, join.end())
            part = _READING.match(text, pos)
            if not part:
                break
            end = part.end()
            parts.append(part.group())
        pos = end
        if len(parts) < 3:
            continue
        if _QUANTITY.match(text, end):
            # place_value_tail: "…오칠삼육 다시 구십이요" ends in a two-digit reading, not in
            # a quantity. Four or more digit readings must come before it, and no counter after it.
            tail = _PLACE_TAIL.match(text, end) if "place_value_tail" in on and len(parts) > _MIN_READINGS else None
            if not tail or _COUNTED.match(text, tail.end()) or re.search(r"\d", text[start:end]):
                continue
            pos = tail.end()
            out.append((start, tail.end(), "낱자리열"))
            continue
        run = text[start:end]
        if re.search(r"\d", run):
            continue
        if len(parts) == 3 and all(map(_hangul, run)) and end < len(text) and _hangul(text[end]):
            continue
        # The onset of the next word can itself be a digit reading (이내, 영업일).
        duration = bool(_DURATION.match(text, end)) or text.startswith(("이내", "영업일"), end - 1)
        if len(parts) >= _MIN_READINGS and not duration:
            out.append((start, end, "낱자리열"))
    return out


# ---------------------------------------------------------------------------
# 5. Numeric safeguards: mixed runs next to a cue, short codes
# ---------------------------------------------------------------------------
_TOKEN = r"(?:\d+|하나|다섯|여섯|일곱|여덟|아홉|[공영빵일이삼사오육륙칠팔구둘셋넷])"
_JOIN = r"(?:[\s,./·-]*(?:(?:다시|대시|하이픈|에|의|아|어|음)[\s,./·-]*)?)"
_RUN = re.compile(r"(?<![가-힣\d])" + _TOKEN + r"(?:" + _JOIN + _TOKEN + r")*")
_CONNECTOR = re.compile(r"다시|대시|하이픈|[에의아어음]")
_NUMBER_CUE = re.compile(r"(?:계좌|통장|카드|비밀|고객|회원|승인|인증|접수|주문|전화|등록|주민)\s*번호|"
                         r"연락처|휴대폰|핸드폰|계좌|비번|보안\s*코드|CVC", re.I)
_NUMBER_SPAN_LABELS = _NUMERIC_LABELS | {"숫자답변", "숫자6+", "긴숫자", "보호구간", "기타번호"}
_UNIT = re.compile(r"\s*(?:퍼센트|포인트|시간|개월|년|월|원|억|만|천|백|십|분|초|명|개|건|회|층|호|%)")
_RUN_TAIL = re.compile(r"(?:입니다|번|이에요|예요|이요|이네|이라|이고|으로|로|요|구요|고요)")


def _mixed_runs(text: str, on: frozenset = _NONE) -> list[Span]:
    anchors = [(s, e) for s, e, label in _basic(text, on) + _zone(text) if label in _NUMBER_SPAN_LABELS]
    out = []
    for m in _RUN.finditer(text):
        a, b = m.span()
        body = m.group()
        if not re.search(r"\d", body) or not re.search(r"[가-힣]", body):
            continue
        if _UNIT.match(text, b) or len(_READING.findall(_CONNECTOR.sub("", body))) < 6:
            continue
        if b < len(text) and _hangul(text[b]) and not _RUN_TAIL.match(text, b):
            continue
        context = re.split(r"[.!?]", text[max(0, a - 25):a])[-1]
        if _NUMBER_CUE.search(context) or any(s < b and a < e for s, e in anchors):
            out.append((a, b, "V2"))
    return out


_SHORT_CUE = re.compile(r"(?:비밀\s*번호|비번|승인\s*번호|인증\s*(?:번호|코드)|"
                        r"보안\s*코드|유효\s*기간|CVC|CVV)\s*(?:은|는|이|가|요|를|을|이요)?\s*[:：,]?\s*", re.I)
_SHORT_NUMBER = re.compile(r"(?:\d{3,5}(?!\d)|(?:(?:하나|둘|셋|넷|[공영빵일이삼사오육륙칠팔구])[ ,]*){3,5})")
_ANSWER_END = re.compile(r"\s*(?:번)?\s*(?:입니다|이에요|예요|이요|요|이고요|이고|구요|고요|"
                         r"(?:으)?로\s*(?:할게요|하겠습니다))?[.!?\s]*$")
_ANSWER_LEAD = re.compile(r"^\s*(?:(?:네|예)[,\s]+)?")


def _short_codes(text: str) -> list[Span]:
    out = []
    for cue in _SHORT_CUE.finditer(text):
        m = _SHORT_NUMBER.match(text, cue.end())
        if m and not _UNIT.match(text, m.end()):
            # Do not cut a longer identifier or a Korean word at the five-token cap.
            tail = text[m.end():]
            if not tail or not tail[0].isalnum() or _ANSWER_END.fullmatch(tail):
                out.append((m.start(), m.end(), "V4"))
    # A terse reply can give a short code without naming it. The whole utterance
    # must then consist of the number and an ordinary answer ending.
    m = _SHORT_NUMBER.match(text, _ANSWER_LEAD.match(text).end())
    if m and _ANSWER_END.fullmatch(text[m.end():]):
        out.append((m.start(), m.end(), "V4"))
    return out


# ---------------------------------------------------------------------------
# 6. Text safeguards: addresses and spoken e-mail addresses
# ---------------------------------------------------------------------------
_ADDR_NUM = r"(?:[0-9]+(?:,[0-9]{3})*(?:\s*[-의]\s*[0-9]+)?|[영공일이삼사오육륙칠팔구십백천]{1,10})"
_ADDR_PREFIX = (r"[가-힣0-9]{1,12}(?:특별자치시|특별시|광역시|특별자치도|도|시|군|구|읍|면|리|동|대로|번길|길|로|"
                r"아파트|빌딩|빌라|타워|단지)")
_ADDR_UNIT = rf"{_ADDR_NUM}\s*(?:번지|번길|동|호|층)"
_ADDRESS_CHAIN = re.compile(
    rf"(?<![가-힣0-9])(?P<addr>(?:(?:{_ADDR_PREFIX})\s+){{0,5}}"
    rf"(?:{_ADDR_UNIT})(?:\s*[,·]?\s*{_ADDR_UNIT}){{0,4}})")
_ROAD = re.compile(rf"(?<![가-힣0-9])(?P<addr>(?:(?:{_ADDR_PREFIX})\s+){{0,4}}"
                   rf"[가-힣0-9]{{1,10}}(?:대로|번길|길|로)\s+[0-9]+(?:[,\-][0-9]+)*)")
_ADDRESS_CUE = re.compile(r"(?:주소|거주지|배송지|자택|아파트|오피스텔|빌라|빌딩)\s*(?:은|는|이|가|요)?[\s,:]*$")
_ADDRESS_DETAIL = re.compile(_ADDR_UNIT)
_ROOM = re.compile(r"(?:[0-9]{3,}|[0-9]+(?:,[0-9]{3})+|[일이삼사오육칠팔구]?[백천][일이삼사오육칠팔구십백천]*)\s*호")
# The road rule has consumed the leading digits. A place-value continuation that
# ends in 원 makes those digits part of a price.
_WON = re.compile(r"\s*[십백천만억조경][영공일이삼사오육륙칠팔구십백천만억조경0-9,\s]*원")
_ROAD_UNIT = re.compile(r"\s*(?:분|시간|초|원|명|개|년|개월|일간|회|%|퍼센트)")


# road_particle: "예탁금으로 1.5%" and "문자로 1번" are not a road name with a house number.
_ROAD_UNIT_V2 = re.compile(r"\.\d|\s*(?:분|시간|초|원|명|개|년|개월|월|일|주|달|회|번(?!\s*[지길])|차|가지|배|%|퍼센트|프로)")
_ROAD_STEM = re.compile(r"([가-힣0-9]{1,10})(?:대로|번길|길|로)\s+[0-9]+(?:[,\-][0-9]+)*$")


def _addresses(text: str, on: frozenset = _NONE) -> list[Span]:
    out = []
    for m in _ROAD.finditer(text):
        if _WON.match(text, m.end()) or _ROAD_UNIT.match(text, m.end()):
            continue
        if "road_particle" in on and (_ROAD_UNIT_V2.match(text, m.end())
                                      or _ROAD_STEM.search(m["addr"]).group(1).endswith("으")):
            continue
        out.append((m.start("addr"), m.end("addr"), "V7"))
    for m in _ADDRESS_CHAIN.finditer(text):
        body = m["addr"]
        units = list(_ADDRESS_DETAIL.finditer(body))
        if not units:
            continue
        # Two units, an address prefix, a cue or a substantial room number are
        # required. A free-standing "이동" or "일층" is too ambiguous.
        if (len(units) > 1 or units[0].start() > 0 or _ROOM.fullmatch(body)
                or _ADDRESS_CUE.search(text[max(0, m.start() - 15):m.start()])):
            out.append((m.start("addr"), m.end("addr"), "V7"))
    return out


# Korean names of Latin letters: an alphabet, not a list of e-mail users.
_SPELLED = (r"더블유|에이치|더블|더블류|제트|제이|에이|비|씨|시|디|이|에프|지|아이|케이|엘|"
            r"엠|엔|오|피|큐|알|에스|티|유|브이|엑스|와이|지드|"
            r"언더바|하이픈|대시|공|영|일|삼|사|육|칠|팔|구")
_LOCAL_TOKEN = rf"(?:[A-Za-z0-9_+.-]++|{_SPELLED})"
_LOCAL_END = re.compile(rf"(?<![가-힣A-Za-z0-9])(?P<id>{_LOCAL_TOKEN}(?:[ ,·]*+{_LOCAL_TOKEN}){{0,30}}+)[\s,]*$")
_MAIL_CUE = re.compile(r"(?:이?메일(?:\s*주소)?)(?:은|는|이|가|요)?\s*[,：:]?\s*")
_DOMAIN_END = re.compile(r"(?:닷|점|도트|\.)\s*(?:com|net|org|kr|컴|넷|오알지|케이알)", re.I)
_DOMAIN_LABEL = re.compile(r"[가-힣A-Za-z0-9-]+(?:\s+[A-Za-z0-9-]+){0,7}$")
_AT_MARKER = re.compile(r"@|골\s*뱅\s*이|[가-힣]{2,3}")
_CUED_LOCAL = re.compile(r"[가-힣A-Za-z0-9_+.\-]+(?:[ ,·]+[가-힣A-Za-z0-9_+.\-]+){0,8}")
_CUED_ASCII = re.compile(r"[A-Za-z0-9][ A-Za-z0-9_.+-]{1,35}\s+[가-힣A-Za-z0-9]{1,15}(?:\s+[가-힣A-Za-z0-9]{1,15})?")


# email_zone: endings spelled out letter by letter, "at" for the sign, and the cue-answer zone.
_DOMAIN_END_V2 = re.compile(r"(?:닷|점|도트|\.)\s*(?:c[\s-]*o[\s-]*m|n[\s-]*e[\s-]*t|o[\s-]*r[\s-]*g|k[\s-]*r|컴|넷|오알지|케이알)", re.I)
_AT_MARKER_V2 = re.compile(r"@|골\s*뱅\s*이|[가-힣]{2,3}|(?<![A-Za-z])at(?![A-Za-z])", re.I)
_MAIL_ZONE = re.compile(
    r"(?:(?:이?메일|매일)\s*주소|이메일)(?:은|는|이|가|요)?\s*[,：:]?\s*"
    r"(?P<value>[A-Za-z0-9][A-Za-z0-9가-힣@._+\-, ]{2,60}?)"
    r"(?=\s*(?:입니다|이에요|예요|에요|이요|이고요|고요|구요|(?:으)?로\s|요(?:[.?!\s]|$))|\s*[.?!]|\s*$)")
_MAIL_EVIDENCE = re.compile(r"[A-Za-z]{2}|[A-Za-z][ ,\-]+[A-Za-z][ ,\-]+[A-Za-z]|@|골\s*뱅\s*이|닷\s*컴|점\s*컴", re.I)


def _near_at(word: str, on: frozenset = _NONE) -> bool:
    if word == "@" or re.sub(r"\s", "", word) == "골뱅이" or ("email_zone" in on and word.lower() == "at"):
        return True
    # One substituted or one missing syllable. The domain ending and the user
    # part are still required when this test succeeds.
    if len(word) == 3:
        return sum(a != b for a, b in zip(word, "골뱅이")) <= 1
    return len(word) == 2 and word in ("골뱅", "골이", "뱅이")


def _emails(text: str, on: frozenset = _NONE) -> list[Span]:
    out = []
    improved = "email_zone" in on
    zone = [(m.start("value"), m.end("value"), "V8") for m in _MAIL_ZONE.finditer(text)
            if _MAIL_EVIDENCE.search(m["value"])] if improved else []
    at_marker = _AT_MARKER_V2 if improved else _AT_MARKER
    for ending in (_DOMAIN_END_V2 if improved else _DOMAIN_END).finditer(text):
        start = max(0, ending.start() - 110)
        head = text[start:ending.start()].rstrip()
        # Look for an at-sign word before a domain label. Every syllable start is
        # tried, so a marker written together with the provider is still found.
        for i in range(len(head) - 1, -1, -1):
            marker = at_marker.match(head, i)
            if not marker:
                continue
            lengths = [marker.end() - i]
            if lengths[0] == 3:
                lengths.append(2)
            for length in lengths:
                if not _near_at(head[i:i + length], on):
                    continue
                if not _DOMAIN_LABEL.fullmatch(head[i + length:].strip(" ,")):
                    continue
                before = head[:i].rstrip(" ,")
                local = _LOCAL_END.search(before)
                cues = list(_MAIL_CUE.finditer(before))
                if cues and _CUED_LOCAL.fullmatch(before[cues[-1].end():]):
                    pos = cues[-1].end()
                elif local:
                    pos = local.start("id")
                else:
                    continue
                if not re.search(r"[가-힣A-Za-z0-9]", before[pos:]):
                    continue
                out.append((start + pos, ending.end(), "V8"))
                break
            if out and out[-1][1] == ending.end():
                break
        else:
            # Without a recognisable marker an explicit e-mail prompt and an ASCII
            # user part are required, so that a website mention stays untouched.
            cues = list(_MAIL_CUE.finditer(head))
            if cues and _CUED_ASCII.fullmatch(head[cues[-1].end():]):
                out.append((start + cues[-1].end(), ending.end(), "V8"))
    return out + zone


# ---------------------------------------------------------------------------
# 7. Person and place names from a Korean NER model
# ---------------------------------------------------------------------------
NER_MODEL = "Leo97/KoELECTRA-small-v3-modu-ner"
NER_REVISION = "bb9d562674e260712d9779f140ff5564a9e44d36"
_NER_KEEP = ("PS", "PER", "LC", "LOC", "AF_ADDR")
_ner_lock = threading.Lock()
_ner_pipeline = None


def _load_ner():
    global _ner_pipeline
    with _ner_lock:
        if _ner_pipeline is None:
            try:
                from transformers import pipeline
            except ImportError as error:
                raise RuntimeError(
                    "The name and place step needs `torch` and `transformers`. Install them, "
                    "or call mask_transcript(text, use_ner=False) to apply the rules only.") from error
            source = os.environ.get("PII_MASK_NER_MODEL")   # optional local directory
            options = {} if source else {"revision": NER_REVISION}
            _ner_pipeline = pipeline("token-classification", model=source or NER_MODEL, device=-1,
                                     aggregation_strategy="simple", **options)
        return _ner_pipeline


def _split_long(line: str, fits) -> list[tuple[int, str]]:
    """(offset, piece) pairs. A line longer than the model input is cut at spaces."""
    if len(line) < 2 or fits(line):
        return [(0, line)]
    middle = len(line) // 2
    cut = line.rfind(" ", 1, middle + 1)
    if cut < 0:
        cut = line.find(" ", middle)
    if cut <= 0:
        cut = middle
    return _split_long(line[:cut], fits) + [(cut + o, piece) for o, piece in _split_long(line[cut:], fits)]


def _ner_entities(lines: list[str]) -> list[list[Span]]:
    """(start, end, label) of every entity the model predicts in each line."""
    unique = sorted({line for line in lines if line.strip()}, key=lambda line: (len(line), line))
    found = {}
    if unique:
        nlp = _load_ner()
        limit = min(int(getattr(nlp.tokenizer, "model_max_length", 512) or 512), 512)

        def fits(piece: str) -> bool:
            # A token covers at least one character, so a short piece always fits.
            return len(piece) <= limit - 12 or len(nlp.tokenizer(piece)["input_ids"]) <= limit

        pieces = {line: _split_long(line, fits) for line in unique}
        texts = sorted({piece for parts in pieces.values() for _, piece in parts if piece.strip()},
                       key=lambda piece: (len(piece), piece))
        with _ner_lock:
            predicted = dict(zip(texts, nlp(texts, batch_size=32, num_workers=0), strict=True))
        for line, parts in pieces.items():
            found[line] = [(offset + int(x["start"]), offset + int(x["end"]), x["entity_group"].upper())
                           for offset, piece in parts for x in predicted.get(piece, [])]
    return [found.get(line, []) for line in lines]


# ---------------------------------------------------------------------------
# 8. The filter
# ---------------------------------------------------------------------------
_SELF_CUE = re.compile(r"저[은는이가]?\s*\Z")
_INTRO_ENDING = re.compile(
    r"\s*(?:입니다|이었습니다|였습니다|이에요|예요|에요|이요|이고|이구|이고요|이구요|고요|구요|이며|"
    r"(?:이)?라고\s*(?:합니다|해요|하죠|하는데요|했습니다))(?![가-힣])")


def _recheck_names(text: str, spans: list[Span], on: frozenset = _NONE) -> list[Span]:
    """A name found only because "저는" precedes it must end like a self-introduction."""
    doubtful, cue_starts = set(), set()
    for span in spans:
        start, end, label = span
        if label != "이름" or _INTRO_ENDING.match(text, end):
            continue
        cue = _SELF_CUE.search(text, 0, start)
        if cue:
            doubtful.add(span)
            cue_starts.add(cue.start())
    if not doubtful:
        return spans
    # Neutralise only the first-person cue and replay the rules. Another rule,
    # such as an honorific, can still support the same name on its own.
    probe = list(text)
    for start in cue_starts:
        probe[start] = "흐"
    probe = "".join(probe)
    supported = {span for span in _first_filter(probe, on) + _converted(probe, on) if span in doubtful}
    return [span for span in spans if span not in doubtful or span in supported]


# --- improvements that add or extend spans ------------------------------------------------
_NUMBER_LABELS = _NUMBER_SPAN_LABELS | {"낱자리열", "V2", "V4"}
_ADDRESS_LABELS = {"주소", "주소구간", "V7"}
_PLACE_NER = ("NER_LC", "NER_LOC", "NER_AF_ADDR")
_PERSON_NER = ("NER_PS", "NER_PER")


def _merged(spans, keep) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted((s, e) for s, e, label in spans if keep(label) and e > s):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


_EXT_JOIN = r"[\s,.·\-]*(?:(?:다시|대시|하이픈|에|의)[\s,.·\-]*)?"
# A chunk that may continue a number: digits, native numerals, or three or more joined readings.
_EXT_HANGUL = r"(?:(?:하나|둘|셋|넷)+|[공영빵일이삼사오육륙칠팔구]{3,})"
_EXT_FORWARD = re.compile(_EXT_JOIN + r"(?:(?P<digits>\d+)|(?P<hangul>" + _EXT_HANGUL + r"))")
_EXT_BACKWARD = re.compile(r"(?<![가-힣A-Za-z\d])(?:\d+|" + _EXT_HANGUL + r")" + _EXT_JOIN + r"$")
_EXT_ENDING = re.compile(r"입니다|이에요|예요|에요|이요|이고|이구|고요|구요|으로|로|요|번|이라|인데|이네|이며")
_EXT_UNIT = re.compile(r"\s*(?:퍼센트|프로|포인트|시간|개월|년|월|일|원|억|만|천|백|십|분|초|시|명|개|건|회|%)")
_EXT_SMALL_UNIT = re.compile(r"\s*(?:번|호|동|층|차|위|등|급|살|세|주|달|배|가지|장|대|권)")


def _counted(text: str, end: int, digits: str) -> bool:
    """True when the digits at ...end are a quantity (3개, 50만 원, 2번)."""
    return bool(_EXT_UNIT.match(text, end) or (len(digits) <= 2 and _EXT_SMALL_UNIT.match(text, end))
                or (end < len(text) and text[end].isascii() and text[end].isalpha()))


def _extend_runs(text: str, spans: list[Span]) -> list[Span]:
    """extend_runs: "00001, ■■■■, ■■■■" leaves the first chunk readable; cover it too."""
    out = []
    for start, end in _merged(spans, lambda label: label in _NUMBER_LABELS):
        new_end = end
        while m := _EXT_FORWARD.match(text, new_end):
            if m["digits"]:
                if _counted(text, m.end(), m["digits"]):
                    break
            elif m.end() < len(text) and _hangul(text[m.end()]) and not _EXT_ENDING.match(text, m.end()):
                break
            new_end = m.end()
        new_start = start
        while m := _EXT_BACKWARD.search(text, 0, new_start):
            new_start = m.start()
        if new_end > end:
            out.append((end, new_end, "긴숫자"))
        if new_start < start:
            out.append((new_start, start, "긴숫자"))
    return out


_DIGIT_LIST = re.compile(r"(?<![\dA-Za-z가-힣\-.,])\d(?!\d)(?:\s*[,.\-]?\s*(?:(?:다시|대시|하이픈)\s*[,.]?\s*)?\d(?!\d)){3,}")
_LEADING_ZERO = re.compile(r"(?<![\dA-Za-z\-.,:])0\d{3,}(?!\d)")


def _dictated_digits(text: str, on: frozenset) -> list[Span]:
    out = []
    if "digit_list" in on:
        out += [(m.start(), m.end(), "낱자리열") for m in _DIGIT_LIST.finditer(text)
                if not _counted(text, m.end(), "0")]
    if "leading_zero" in on:
        out += [(m.start(), m.end(), "긴숫자") for m in _LEADING_ZERO.finditer(text)
                if not _counted(text, m.end(), m.group())]
    return out


# The date runs from the first digit after the cue to the last digit that follows within a few
# syllables, so a date that STT wrote partly in words ("90년 시월 3일") is covered as a whole.
_BIRTHDAY_ZONE = re.compile(
    r"(?:생년\s*월\s*일|생일)(?:은|는|이|가|요)?\s*[,：:]?\s*"
    r"(?P<value>\d(?:[^.?!\d]{0,8}\d)*(?:\s*(?:년|월|일)(?:\s*생)?)?)")


def _birthday_zone(text: str) -> list[Span]:
    return [(m.start("value"), m.end("value"), "생년월일") for m in _BIRTHDAY_ZONE.finditer(text)
            if len(m["value"]) > 1]


_SHORT_SELF = re.compile(r"(?<![가-힣])전\s+([" + _SUR + r"][가-힣]{2})(?=\s*(?:입니다|이에요|예요|이고요|이구요|고요|구요|(?:이)?라고\s*합니다))")


def _self_intro(text: str) -> list[Span]:
    # "전 고객이고요" is a two-syllable word and a copula, not a three-syllable name.
    return [(m.start(1), m.end(1), "이름") for m in _SHORT_SELF.finditer(text)
            if m.group(1) not in _NAME_STOP and not _INTRO_ENDING.match(text, m.start(1) + 2)]


_BUILDING = r"(?:아파트|빌라|빌딩|오피스텔|타워|맨션|단지|주공|상가)"
_ADDR_GAP = re.compile(r"[\s,·\-0-9일이삼사오육륙칠팔구십백천번지동호층길로의다시]+")
_ADDR_UNIT_TAIL = r"(?:[0-9]+(?:[-,][0-9]+)*|[일이삼사오육륙칠팔구십백천]{1,8})\s*(?:동|호|층|번지|단지)(?![가-힣])"
_ADDR_TAIL = re.compile(
    r"(?:[\s,·]*(?:(?:[가-힣A-Za-z0-9]{1,8}\s)?[가-힣A-Za-z0-9]{1,8}\s?" + _BUILDING + r"(?![가-힣])|" + _ADDR_UNIT_TAIL + r"))+"
    r"(?:[\s,·]*[0-9]+(?:-[0-9]+)*(?![0-9]))?")
_ADDR_CUE = re.compile(r"주소|거주|배송지|자택|우편|이사")
_PLACE_UNIT = re.compile(r"[가-힣](?:구|동|읍|면|리|로|길)(?![가-힣])")   # below city level
_HOUSE_NUMBER = re.compile(r"[\s,]*[0-9]")


def _address_phrase(text: str, spans: list[Span]) -> list[Span]:
    """address_phrase: an address is one phrase, so the names and numbers inside it go too."""
    anchors = _merged(spans, lambda label: label in _ADDRESS_LABELS or label.startswith(_PLACE_NER))
    ruled = _merged(spans, lambda label: label in _ADDRESS_LABELS)
    out = []
    for (_, a_end), (b_start, _) in zip(anchors, anchors[1:]):
        gap = text[a_end:b_start]
        if 0 < len(gap) <= 16 and not re.search(r"[.?!]", gap) and (re.search(_BUILDING, gap) or _ADDR_GAP.fullmatch(gap)):
            out.append((a_end, b_start, "주소"))
    filled = _merged(spans + out, lambda label: label in _ADDRESS_LABELS or label.startswith(_PLACE_NER))
    for start, end in filled:
        parts = sum(1 for s, e in anchors if start <= s and e <= end)
        strong = parts >= 2 or any(s < end and start < e for s, e in ruled)
        tail = _ADDR_TAIL.match(text, end) if strong else None
        if tail and not _counted(text, tail.end(), "000"):
            out.append((end, tail.end(), "주소"))
    return out


def _name_repeats(text: str, spans: list[Span]) -> list[Span]:
    """name_repeat: a name masked at one mention is masked at every mention."""
    names = {re.sub(r"\s", "", text[s:e]) for s, e, label in spans if label == "이름" or label.startswith(_PERSON_NER)}
    out = []
    for name in names:
        if 3 <= len(name) <= 4 and all(map(_hangul, name)):
            out += [(m.start(), m.end(), "이름") for m in re.finditer(r"(?<![가-힣])" + re.escape(name), text)]
    return out


def _ner_spans(text: str, entities: list[Span], spans: list[Span], on: frozenset) -> list[Span]:
    found = [(s, e, "NER_" + g) for s, e, g in entities if g.startswith(_NER_KEEP)]
    if "ner_fragments" in on:
        found = [x for x in found if len(text[x[0]:x[1]].strip()) > 1]
    if "lone_place" in on:
        places = [x for x in found if x[2].startswith(_PLACE_NER)]
        near = [(s, e) for s, e, _ in places] + [(s, e) for s, e, label in spans if label in _ADDRESS_LABELS]

        def in_address(span):
            s, e, _ = span
            a = max(text.rfind(c, 0, s) for c in ".?!") + 1
            ends = [i for i in (text.find(c, e) for c in ".?!") if i >= 0]
            b = min(ends) if ends else len(text)
            if _ADDR_CUE.search(text, a, b) or _PLACE_UNIT.search(text, s, e) or _HOUSE_NUMBER.match(text, e):
                return True
            return any((x, y) != (s, e) and a <= x and y <= b and x - e <= 16 and s - y <= 16 for x, y in near)

        found = [x for x in found if not x[2].startswith(_PLACE_NER) or in_address(x)]
    return found


def _line_spans(text: str, entities: list[Span], on: frozenset = _IMPROVED) -> list[Span]:
    """All spans to mask in one utterance. `entities` are the NER predictions for it."""
    spans = (_first_filter(text, on) + _in_place(text, on) + _mixed_runs(text, on) + _short_codes(text)
             + _addresses(text, on) + _emails(text, on) + _converted(text, on) + _dictated_digits(text, on))
    if "birthday_zone" in on:
        spans += _birthday_zone(text)
    if "self_intro" in on:
        spans += _self_intro(text)
    spans += _ner_spans(text, entities, spans, on)
    spans = _recheck_names(text, spans, on)
    if "address_phrase" in on:
        spans += _address_phrase(text, spans)
    if "extend_runs" in on:
        spans += _extend_runs(text, spans)
    if "name_repeat" in on:
        spans += _name_repeats(text, spans)
    return spans


_MAX_LINE = 2000
_CATEGORY = {"이름": "NAME", "주소": "ADDRESS", "주소구간": "ADDRESS", "V7": "ADDRESS",
             "이메일": "EMAIL", "V8": "EMAIL", "생년월일": "DATE", "날짜": "DATE"}


def _category(label: str) -> str:
    if label.startswith("NER_"):
        return "NAME" if label.startswith(("NER_PS", "NER_PER")) else "ADDRESS"
    return _CATEGORY.get(label, "NUMBER")


def find_pii_spans(text: str, *, use_ner: bool = True, version: str = "improved") -> list[Span]:
    """Return merged (start, end, category) spans; categories are NAME, ADDRESS, EMAIL, DATE, NUMBER.

    Offsets refer to `text`. Each line is treated as one utterance. A line longer than
    2,000 characters is cut at spaces first, because the rules are written for utterances.
    """
    if version not in ("improved", "slides"):
        raise ValueError('version must be "improved" or "slides"')
    units, offset = [], 0   # (offset in text, utterance)
    for raw in text.split("\n"):
        line = raw[:-1] if raw.endswith("\r") else raw
        units += [(offset + o, piece) for o, piece in _split_long(line, lambda piece: len(piece) <= _MAX_LINE)]
        offset += len(raw) + 1
    entities = _ner_entities([line for _, line in units]) if use_ner else [[] for _ in units]
    marks: list[str | None] = [None] * len(text)
    for (offset, line), found in zip(units, entities):
        for s, e, label in _line_spans(line, found, _IMPROVED if version == "improved" else _SLIDES):
            category = _category(label)
            for i in range(offset + max(0, s), offset + min(len(line), e)):
                # NUMBER is the fallback category; a more specific one wins.
                if marks[i] is None or marks[i] == "NUMBER":
                    marks[i] = category
    out, i = [], 0
    while i < len(marks):
        if marks[i] is None:
            i += 1
            continue
        j = i
        while j < len(marks) and marks[j] == marks[i]:
            j += 1
        out.append((i, j, marks[i]))
        i = j
    return out


def mask_transcript(text: str, *, mask_char: str = "■", use_ner: bool = True, version: str = "improved") -> str:
    """Return `text` with personal information replaced by `mask_char`, one per character.

    text       STT transcript. One utterance per line; line breaks are kept.
    mask_char  Replacement for each masked character. The length of the text does not change.
    use_ner    False skips the NER model: numbers, e-mail addresses and rule-based
               names and addresses are still masked, other names and places are not.
    version    "improved" (default) or "slides" (the version whose results are on the slides).
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if len(mask_char) != 1:
        raise ValueError("mask_char must be a single character")
    chars = list(text)
    for s, e, _ in find_pii_spans(text, use_ner=use_ner, version=version):
        chars[s:e] = mask_char * (e - s)
    return "".join(chars)


def _main(argv: list[str] | None = None) -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Mask personal information in a Korean STT transcript, one utterance per line.")
    parser.add_argument("file", nargs="?", help="UTF-8 text file; standard input when omitted")
    parser.add_argument("--no-ner", action="store_true", help="apply the rules only; do not load the NER model")
    parser.add_argument("--version", choices=["improved", "slides"], default="improved")
    parser.add_argument("--mask-char", default="■")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if args.file:
        with open(args.file, encoding="utf-8-sig") as stream:
            text = stream.read()
    else:
        sys.stdin.reconfigure(encoding="utf-8-sig")
        text = sys.stdin.read()
    sys.stdout.write(mask_transcript(text, mask_char=args.mask_char, use_ner=not args.no_ner, version=args.version))


if __name__ == "__main__":
    _main()
