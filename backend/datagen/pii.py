"""Plant fictional identifiers and record their exact spans for leak tests."""

from random import Random

DEVANAGARI = str.maketrans("0123456789", "०१२३४५६७८९")
NAMES = {
    "hi": [("निरवानी", "नवेशील", "लुमावती"), ("तालमेक", "विरंजक", "रैनमेर")],
    "en": [("Nirvani", "Naveshil", "Lumavati"), ("Talmek", "Viranjak", "Rainmer")],
    "hinglish": [("Nirvaani", "Navesheel", "Lumaavati"), ("Talmek", "Viranjak", "Rainmer")],
}
CUES = {
    "PERSON": ("मेरा नाम ", "Name: ", "mera naam "),
    "PHONE": ("फोन ", "Call back on ", "mera phone "),
    "ID_NUMBER": ("आधार नंबर ", "Aadhaar number ", "aadhaar no "),
    "EMAIL": ("ईमेल ", "Email: ", "email id "),
    "ADDRESS_NO": ("मकान नंबर ", "House no. ", "makaan no "),
}
LANG_INDEX = {"hi": 0, "en": 1, "hinglish": 2}


def plant_identifiers(
    rng: Random, complaint_id: str, sequence: int, text: str, lang: str
) -> tuple[str, list[dict]]:
    records = []
    count = 2 if rng.random() < 0.18 else 1
    for kind in rng.sample(list(CUES), count):
        if kind == "PERSON":
            first, last = NAMES[lang]
            value = f"{rng.choice(first)} {rng.choice(last)}"
        elif kind == "PHONE":
            digits = f"000{sequence:07d}"
            value = rng.choice((digits, f"{digits[:5]}-{digits[5:]}", f"+91 {digits}"))
        elif kind == "ID_NUMBER":
            digits = f"0000{sequence:08d}"
            value = rng.choice((digits, f"{digits[:4]} {digits[4:8]} {digits[8:]}"))
        elif kind == "EMAIL":
            value = f"demo-{sequence}@example.invalid"
        else:
            value = f"{rng.randint(101, 899)}{rng.choice(('A', 'B', '/2'))}"
        if lang == "hi" and kind in {"PHONE", "ID_NUMBER", "ADDRESS_NO"} and rng.random() < 0.5:
            value = value.translate(DEVANAGARI)
        text += f" | {CUES[kind][LANG_INDEX[lang]]}"
        start = len(text)
        text += value
        records.append(
            {
                "complaint_id": complaint_id,
                "pii_type": kind,
                "value": value,
                "start_offset": start,
                "end_offset": len(text),
            }
        )
    return text, records
