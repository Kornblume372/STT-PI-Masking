"""Redact serial Hangul readings at their original offsets in a single STT transcript."""
import re
import sys
import unicodedata
from pathlib import Path

# ROOT is the 1_data_analysis folder; the baseline rules (s3_mask, kornum) are in ROOT/baseline.
ORCHESTRA = Path(__file__).resolve().parents[1]
ROOT = ORCHESTRA
sys.path.insert(0, str(ROOT / "baseline"))
from s3_mask import r3

READING = re.compile(r"\d|하나|다섯|여섯|일곱|여덟|아홉|[공영빵일이삼사오육륙칠팔구둘셋넷]")
SPOKEN_JOIN = re.compile(r"하이픈|대시|다시")
QUANTITY = re.compile(
    r"\s*(?:퍼센트|퍼센츠|프로|포인트|시간|개월|킬로|미터|년|월|원|억|만|천|백|십|"
    r"분|초|시|명|개|건|회|번째|살|세|쪽|페이지|층|평|%|㎞|㎏|kg|km)"
)
# '삼오일이 소요' can consume the particle 이 as another digit. Check the
# following word at the end of the maximal run, optionally past a day or particle.
EXTRA_QUANTITY = re.compile(r"\s*(?:일\s*)?(?:이|가|은|는|을|를)?\s*(?:소요|정도|후|이내|영업일)")


def hangul(char):
    return "가" <= char <= "힣"


def skip_punctuation(text, pos):
    while pos < len(text) and (text[pos].isspace() or unicodedata.category(text[pos]).startswith("P")):
        pos += 1
    return pos


def candidates(text):
    """Yield one maximal run, counted in spoken digits (not Unicode characters)."""
    pos = 0
    while first := READING.search(text, pos):
        start, end = first.span()
        pos = end
        if start and hangul(text[start]) and hangul(text[start - 1]):
            continue
        parts = [first.group()]
        while True:
            pos = skip_punctuation(text, end)
            join = SPOKEN_JOIN.match(text, pos)
            if join:
                pos = skip_punctuation(text, join.end())
            part = READING.match(text, pos)
            if not part:
                break
            end = part.end()
            parts.append(part.group())
        pos = end
        if len(parts) < 3 or QUANTITY.match(text, end):
            continue
        run = text[start:end]
        if re.search(r"\d", run):
            continue
        if len(parts) == 3 and all(map(hangul, run)) and end < len(text) and hangul(text[end]):
            continue
        is_short_repeat = len(parts) <= 4 and len(set(parts)) == 1
        # The onset of a suffix can itself be a digit reading (이내 or 영업일).
        # Check the onset that the maximal run may already have consumed.
        quantity = bool(EXTRA_QUANTITY.match(text, end)) or text.startswith(("이내", "영업일"), end - 1)
        yield (start, end, "낱자리열"), len(parts), quantity, is_short_repeat


def filter_candidates(found, min_readings, expanded, stutter):
    return [span for span, length, quantity, repeat in found
            if length >= min_readings and not (expanded and quantity) and not (stutter and repeat)]


def serial_spans(text, min_readings=3, expanded=False, stutter=False):
    return filter_candidates(candidates(text), min_readings, expanded, stutter)


def mask_spans(text, min_readings=3, expanded=False, stutter=False, *, ner_spans=()):
    """Return the union as a span list, for conversion with s3_mask.maskset."""
    return r3(text) + serial_spans(text, min_readings, expanded, stutter) + list(ner_spans)


SWITCHES = ("V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V10")


def component_spans(text, entities, *, exclude_money=False):
    """Detector inputs are the current transcript and its model-predicted entities."""
    from e2_ner import select_spans
    from e6_numeric import numeric_parts, base_spans
    from e6_text import text_parts
    parts = {"base0": base_spans(text, False), "base3": base_spans(text, True),
             "V1": serial_spans(text, 4, True, False), "PS+LC": select_spans(entities)}
    parts.update(numeric_parts(text))
    parts.update(text_parts(text, exclude_money))
    for group in ("DT", "QT", "TI"):
        parts[group] = [(s, e, "NER_" + tag) for s, e, tag in entities if tag.startswith(group)]
    return parts


def active_parts(settings):
    names = ["base3" if settings["V3"] else "base0"]
    names.extend(name for name in SWITCHES if name != "V3" and settings[name])
    labels = settings["V9"]
    if labels != "none":
        if not labels.startswith("PS+LC"):
            raise ValueError("Expanded NER labels require PS+LC")
        names.append("PS+LC")
        names.extend(token for token in labels.split("+")[2:])
    return names


SELF_CUE = re.compile(r"저[은는이가]?\s*\Z")
INTRO_ENDING = re.compile(
    r"\s*(?:입니다|이었습니다|였습니다|이에요|예요|에요|이요|이고|이구|이고요|이구요|고요|구요|이며|"
    r"(?:이)?라고\s*(?:합니다|해요|하죠|하는데요|했습니다))(?![가-힣])"
)


def checked_name_spans(text, spans, active):
    """Recheck names whose only evidence may be a first-person cue."""
    candidates = set()
    cue_starts = set()
    for span in spans:
        start, end, label = span
        if label not in {"이름", "V6"} or INTRO_ENDING.match(text, end):
            continue
        cue = SELF_CUE.search(text, 0, start)
        if cue:
            candidates.add(span)
            cue_starts.add(cue.start())
    if not candidates:
        return spans

    # Neutralize just the first-person cue and replay the detectors.
    # A second rule (e.g. an honorific) can independently support the same
    # name. Positions and all other detector outputs stay on the original text.
    probe = list(text)
    for start in cue_starts:
        probe[start] = "흐"
    independent = component_spans("".join(probe), [])
    supported = {span for name in active for span in independent[name] if span in candidates}
    return [span for span in spans if span not in candidates or span in supported]


def filter_spans(text, entities, settings):
    """Apply the selected service configuration to one STT utterance."""
    parts = component_spans(text, entities, exclude_money=settings.get("exclude_money", False))
    active = active_parts(settings)
    spans = [span for name in active for span in parts[name]]
    if settings.get("name_ending_required", False):
        return checked_name_spans(text, spans, active)
    return spans
