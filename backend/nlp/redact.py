"""Redact typed identifiers while retaining offsets into the original text."""

import re
import unicodedata
from dataclasses import dataclass

_WORD_EDGE = r"\w\u0900-\u0903\u093a-\u094f\u0951-\u0957\u0962-\u0963"
_LEFT = rf"(?<![{_WORD_EDGE}])"
_RIGHT = rf"(?![{_WORD_EDGE}])"
_SEPARATOR = r"[ -]*"
_NUMBER_WORD = r"(?:number|no\.?|num(?:ber)?|नंबर|नम्बर|नं\.?|संख्या)"
_FIELD_SEPARATOR = r"[ :=#-]*"
_COUNTRY_CODE = r"(?:\+ *91|\(\+?91\)|0091|91[ -]+)[ -]*"
_PHONE_DIGITS = rf"[0-9](?:{_SEPARATOR}[0-9]){{9}}"
_MOBILE_DIGITS = rf"[6-9](?:{_SEPARATOR}[0-9]){{9}}"
_SYNTHETIC_DIGITS = rf"0{_SEPARATOR}0{_SEPARATOR}0(?:{_SEPARATOR}[0-9]){{7}}"
_AREA_LINE = (
    rf"(?:\([0-9]{{2}}\){_SEPARATOR}[0-9](?:{_SEPARATOR}[0-9]){{7}}|"
    rf"\([0-9]{{3}}\){_SEPARATOR}[0-9](?:{_SEPARATOR}[0-9]){{6}}|"
    rf"\([0-9]{{4}}\){_SEPARATOR}[0-9](?:{_SEPARATOR}[0-9]){{5}})"
)
_NATIONAL = rf"(?:(?:\(0\)|0){_SEPARATOR})?(?:{_PHONE_DIGITS}|{_AREA_LINE})"
_PHONE_WITH_PREFIX = rf"{_COUNTRY_CODE}{_NATIONAL}"
_DOMESTIC_LINE = rf"(?:0[ -]*{_PHONE_DIGITS}|\(0[0-9]{{2,4}}\)[ -]*[0-9]{{6,8}})"
_PHONE_VALUE = rf"(?:{_PHONE_WITH_PREFIX}|{_DOMESTIC_LINE}|{_MOBILE_DIGITS}|{_SYNTHETIC_DIGITS})"
_PHONE = re.compile(rf"{_LEFT}{_PHONE_VALUE}{_RIGHT}")
_PHONE_FIELD = re.compile(
    rf"{_LEFT}(?:call(?: +me)? +back(?: +on| +at)?|contact(?: +me)?(?: +on| +at)?|"
    rf"phone|mobile|telephone|tel\.?|landline|फोन|फ़ोन|मोबाइल|दूरभाष)"
    rf"(?: +{_NUMBER_WORD})?{_FIELD_SEPARATOR}"
    rf"(?P<value>{_PHONE_VALUE}|91{_NATIONAL}|{_PHONE_DIGITS}|"
    rf"[0-9](?:{_SEPARATOR}[0-9]){{6,7}}){_RIGHT}",
    re.IGNORECASE,
)

_EMAIL = re.compile(
    r"(?<![\w.!#$%&'*+/=?^`{|}~@-])"
    r"[\w!#$%&'*+/=?^`{|}~-]+(?:\.[\w!#$%&'*+/=?^`{|}~-]+)*"
    r"@[\w](?:[\w-]*[\w])?(?:\.[\w](?:[\w-]*[\w])?)*\.[^\W\d_]{2,63}"
    r"(?![\w@-])",
    re.IGNORECASE,
)
_AADHAAR = re.compile(rf"{_LEFT}[0-9]{{4}}[ -]*[0-9]{{4}}[ -]*[0-9]{{4}}{_RIGHT}")
_AADHAAR_FIELD = re.compile(
    rf"{_LEFT}(?:aadhaar|aadhar|adhar|आधार)(?: +{_NUMBER_WORD})?{_FIELD_SEPARATOR}"
    rf"(?P<value>[0-9](?:{_SEPARATOR}[0-9]){{11}}){_RIGHT}",
    re.IGNORECASE,
)
_PAN = re.compile(rf"{_LEFT}[a-z]{{5}}[0-9]{{4}}[a-z]{_RIGHT}", re.IGNORECASE)
_PAN_FIELD = re.compile(
    rf"{_LEFT}(?:pan|पैन)(?: +{_NUMBER_WORD})?{_FIELD_SEPARATOR}"
    rf"(?P<value>[a-z]{{5}}[ -]*[0-9]{{4}}[ -]*[a-z]){_RIGHT}",
    re.IGNORECASE,
)

_ADDRESS_SUFFIX = r"(?:[a-z]|ए|बी|सी|डी)"
_ADDRESS_FIELD = re.compile(
    rf"{_LEFT}(?:house|plot|flat|unit|makaan|makan|ghar|मकान|घर|प्लॉट|फ्लैट)"
    rf"{_RIGHT}(?: +{_NUMBER_WORD})?{_FIELD_SEPARATOR}"
    rf"(?P<value>(?:[a-z]-?)?[0-9]{{1,5}}{_ADDRESS_SUFFIX}?"
    rf"(?:[-/][a-z]?[0-9]{{1,5}}{_ADDRESS_SUFFIX}?|[-/]{_ADDRESS_SUFFIX})?)"
    rf"{_RIGHT}(?![-/][0-9a-z\u0900-\u097f])",
    re.IGNORECASE,
)

_HONORIFIC = r"(?:shrimati|shri|sri|smt|kumari|mr|mrs|ms|श्रीमान|श्रीमती|श्री|कुमारी)\.?"
_RELATION = r"(?:[sdw] */ *o\.?|(?:son|daughter|wife) +of|पुत्र(?:ी)?|सुपुत्र(?:ी)?|पत्नी)"
_NAME_FIELD = re.compile(
    rf"{_LEFT}(?:"
    r"(?P<explicit>my +name(?: +is)?|name +is|name(?= *[:=])|"
    r"(?:mera|meri) +n(?:aa|a)m(?: +hai)?|n(?:aa|a)m +hai|नाम(?: +है)?)"
    rf"{_RIGHT}|(?P<relation>{_RELATION}){_RIGHT}|(?P<honorific>{_HONORIFIC}){_RIGHT})",
    re.IGNORECASE,
)
_WORD = re.compile(r"[\u0904-\u0939\u0958-\u0961][\u0900-\u0963]*|[^\W\d_]+(?:[’'-][^\W\d_]+)*")
_TITLE_AT_START = re.compile(rf"{_HONORIFIC}{_RIGHT}", re.IGNORECASE)
_FIELD_PREFIX = re.compile(r"[ :=#,'’\"“”-]*")
_PLACE_WORD = re.compile(rf" +(?:nagar|colony|road|नगर|कॉलोनी|रोड){_RIGHT}", re.IGNORECASE)
_NAME_BREAK = frozenset(
    """
    a an about address again and another at available bill broken called caller calling
    can case closed colony complaint contact could county details district due e-mail email even father
    filed for from gave given hand handpump has here house i in is issue last leak leaking
    lives main mam mam's may meter mobile mother my na nagar name near needs new next no none
    not number of old on open our out phone pipeline plot please problem received
    reported reporting request resident road said service since sir spoke staff street
    submitted supply tanker tap the their there they this ticket to today told tomorrow transfer
    unavailable unknown uses village ward was water we were which who will with yesterday
    ab aaj aur baat bhai bata band bhi bol call gaon hai hain hum jal ka kab kal kar
    karta karti ke ki ko mein mera meri msg nahi nala naam nal pani paani par pichle
    pls pump raha rahi report se tha thi wala wali yahan yeh
    अज्ञात अब अभी आज उपलब्ध और कर करता करती का की के कल को कोई गांव घर जल था थी
    कॉलोनी नगर नहीं नल नाम नंबर ने पर पानी पता फिर फोन बंद भी मैं मेरा मेरी नंबर रोड समस्या
    से शिकायत शुरू है हैं हस्ताक्षर
    """.split()
)
_FIRST_NAMES = frozenset(
    """
    aditi ajay akash amit anil anita anjali anu arun asha deepak divya geeta gita
    kavita kiran meena mohan neeraj neha pooja priya rahul raj rajesh rakesh ram
    ravi reena rita rohit sanjay seema shalini shyam sneha suresh sushil sunil vijay
    अजय अमित अनिल अनीता अंजलि अरुण आशा किरण कविता गीता दीपक दिव्या नेहा पूजा
    प्रिया मोहन राहुल राजेश राकेश राधा राम रवि रीना रोहित सीमा संजय सुरेश सुनील विजय श्याम
    """.split()
)
_SURNAMES = frozenset(
    """
    agrawal agarwal bhadoria bhardwaj chaturvedi chauhan gupta jain jatav joshi khan
    khare kumar kushwah mishra pal pandey patel saxena sharma shukla singh solanki tyagi
    verma yadav अग्रवाल कुशवाह कुमार खान गुप्ता चौहान जैन जोशी जाटव तिवारी त्यागी
    पांडे पटेल पाल भदौरिया भारद्वाज मिश्रा यादव वर्मा शर्मा शुक्ला सिंह सक्सेना
    """.split()
)
_DASHES = frozenset("‐‑‒–—―−")
_INVISIBLE = frozenset("\u034f\ufe0e\ufe0f")


@dataclass(frozen=True, slots=True)
class RedactionSpan:
    """Half-open code-point offsets into the source string."""

    start: int
    end: int
    kind: str


@dataclass(frozen=True, slots=True)
class RedactionResult:
    text: str
    spans: tuple[RedactionSpan, ...]


def _matching_form(text: str) -> tuple[str, list[int]]:
    characters = []
    offsets = []
    for position, character in enumerate(text):
        category = unicodedata.category(character)
        if category == "Cf" or character in _INVISIBLE:
            continue
        if category == "Nd":
            character = str(unicodedata.decimal(character))
        elif 0xFF01 <= ord(character) <= 0xFF5E:
            character = chr(ord(character) - 0xFEE0)
        elif character in _DASHES:
            character = "-"
        elif category == "Zs" or character == "\t":
            character = " "
        characters.append(character)
        offsets.append(position)
    return "".join(characters), offsets


def _scan_name(text: str, start: int) -> tuple[int, int] | None:
    start = _FIELD_PREFIX.match(text, start).end()
    title = _TITLE_AT_START.match(text, start)
    if title:
        start = _FIELD_PREFIX.match(text, title.end()).end()
    cursor = start
    name_end = start
    for _ in range(4):
        word = _WORD.match(text, cursor)
        if not word or _EMAIL.match(text, cursor):
            break
        next_character = text[word.end() : word.end() + 1]
        initial = len(word.group()) == 1 and text.startswith(". ", word.end())
        if (word.group().casefold() in _NAME_BREAK and not initial) or next_character.isdecimal():
            break
        name_end = word.end() + int(initial)
        cursor = name_end
        if text[cursor : cursor + 1] != " ":
            break
        while text[cursor : cursor + 1] == " ":
            cursor += 1
    return (start, name_end) if start < name_end else None


def _name_before_relation(text: str, relation_start: int) -> tuple[int, int] | None:
    end = len(text[:relation_start].rstrip(" ,-"))
    start = max(text.rfind(delimiter, 0, end) for delimiter in ".?!।|;:\r\n") + 1
    candidate = _scan_name(text, start)
    if candidate and candidate[1] == end:
        return candidate
    return None


def _name_ranges(text: str) -> list[tuple[int, int]]:
    spans = []
    for cue in _NAME_FIELD.finditer(text):
        candidate = _scan_name(text, cue.end())
        if candidate and not (cue["honorific"] and _PLACE_WORD.match(text, candidate[1])):
            spans.append(candidate)
        if cue["relation"]:
            child = _name_before_relation(text, cue.start())
            if child:
                spans.append(child)
    words = list(_WORD.finditer(text))
    for first, last in zip(words, words[1:]):
        if (
            first.group().casefold() in _FIRST_NAMES
            and last.group().casefold() in _SURNAMES
            and first.end() < last.start()
            and text[first.end() : last.start()].strip(" ") == ""
            and not text.startswith("@", last.end())
            and not _PLACE_WORD.match(text, last.end())
        ):
            spans.append((first.start(), last.end()))
    return spans


def redact_text(text: str) -> RedactionResult:
    """Replace recognized identifiers with typed tags and return their source intervals."""
    matching, offsets = _matching_form(text)
    matches = []
    for rank, kind, pattern, group in (
        (0, "EMAIL", _EMAIL, 0),
        (1, "ID_NUMBER", _AADHAAR_FIELD, "value"),
        (2, "PHONE", _PHONE_FIELD, "value"),
        (2, "PHONE", _PHONE, 0),
        (3, "ID_NUMBER", _AADHAAR, 0),
        (3, "ID_NUMBER", _PAN_FIELD, "value"),
        (3, "ID_NUMBER", _PAN, 0),
        (4, "ADDRESS_NO", _ADDRESS_FIELD, "value"),
    ):
        matches.extend((rank, kind, *match.span(group)) for match in pattern.finditer(matching))
    matches.extend((5, "PERSON", start, end) for start, end in _name_ranges(matching))

    # Resolve structured identifiers and explicit ID fields before less specific matches.
    selected = []
    for _, kind, start, end in sorted(matches, key=lambda item: (item[0], item[2] - item[3])):
        if any(start < other_end and other_start < end for _, other_start, other_end in selected):
            continue
        selected.append((kind, start, end))

    pieces = []
    spans = []
    previous = 0
    for kind, start, end in sorted(selected, key=lambda item: item[1]):
        source_start, source_end = offsets[start], offsets[end - 1] + 1
        spans.append(RedactionSpan(source_start, source_end, kind))
        pieces.extend((text[previous:source_start], f"[{kind}]"))
        previous = source_end
    pieces.append(text[previous:])
    return RedactionResult("".join(pieces), tuple(spans))
