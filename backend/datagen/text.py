"""Render multilingual synthetic complaints from versioned phrase resources."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random

import yaml

LANGUAGES = ("hi", "en", "hinglish")
PHRASES_PATH = Path(__file__).with_name("phrases.yaml")
CHANNELS = {"phone_transcript": "phone", "sms_style": "sms"}
PUNCTUATION = str.maketrans("", "", ".,;:!?।—")
DEVANAGARI_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")
MATRAS = re.compile(r"[\u093e-\u094c]")
LETTERS = re.compile(r"[a-zA-Z\u0915-\u0939]")

SPELLINGS = {
    "hi": {
        "हैंडपंप": ("हैण्डपम्प", "हेण्डपंप"),
        "पाइपलाइन": ("पाईप लाइन", "पाइपलाईन"),
        "टैंकर": ("टेंकर", "टेन्कर"),
        "पानी": ("पानि", "पाणी"),
        "कनेक्शन": ("कनेकसन", "कनैक्शन"),
        "बिजली": ("बिज्ली", "बिजलीय"),
    },
    "en": {
        "handpump": ("hand pump", "hand-pump"),
        "pipeline": ("pipe line", "pipe-line"),
        "tanker": ("tankr", "tankar"),
        "water": ("watter", "waterr"),
        "connection": ("conection", "connexion"),
        "meter": ("metre", "metar"),
        "streetlight": ("street light", "street-lite"),
    },
    "hinglish": {
        "kharab": ("kharaab", "kharap"),
        "paani": ("pani", "paneee"),
        "nahi": ("nai", "nahin"),
        "tanker": ("tenkar", "tankarr"),
        "mohalla": ("mohalaa", "mohala"),
        "mein": ("me", "may"),
        "kal": ("kall", "kul"),
    },
}
VARIANT_FALLBACK = {"hi": "पानि की दिक्कत", "en": "plese check", "hinglish": "kharap haal hai"}
SMS = {
    "hi": {"कृपया": "pls", "पानी": "पनि", "नंबर": "no", "कनेक्शन": "कनेक्श्न"},
    "en": {"please": "pls", "today": "2day", "tomorrow": "tmrw", "number": "no", "your": "ur"},
    "hinglish": {"paani": "pni", "nahi": "nhi", "kal": "kl", "mein": "me", "kripya": "plz"},
}


@dataclass(frozen=True)
class Service:
    dept: str
    issues: dict[str, dict[str, list[str]]]


@dataclass(frozen=True)
class Template:
    template_id: str
    split: str
    pattern: str


@dataclass(frozen=True)
class TextCatalog:
    services: dict[str, Service]
    templates: dict[str, dict[str, tuple[Template, ...]]]
    fragments: dict[str, dict[str, list[str]]]
    causes: dict[str, dict[str, list[str]]]
    noise_weights: dict[str, dict[str, float]]


@dataclass(frozen=True)
class RenderedText:
    text: str
    template_id: str
    split: str
    noise_types: tuple[str, ...]


def load_catalog(
    seed: int,
    active_domains: Iterable[str] = ("public_health_engineering",),
) -> TextCatalog:
    """Load the configured services and assign entire templates to splits."""
    with PHRASES_PATH.open(encoding="utf-8") as file:
        resources = yaml.safe_load(file)
    services = {
        service: Service(dept, issues)
        for dept in active_domains
        for service, issues in resources["domains"][dept].items()
    }
    templates = {
        language: {
            kind: _partition(seed, language, kind, patterns) for kind, patterns in kinds.items()
        }
        for language, kinds in resources["templates"].items()
    }
    return TextCatalog(
        services, templates, resources["fragments"], resources["causes"], resources["noise_weights"]
    )


def _partition(
    seed: int, language: str, kind: str, patterns: Mapping[str, str]
) -> tuple[Template, ...]:
    identified = {f"{language}-{kind}-{name}": pattern for name, pattern in patterns.items()}
    ordered = sorted(identified, key=lambda key: sha256(f"{seed}:{key}".encode()).digest())
    train_end = len(ordered) * 7 // 10
    dev_end = train_end + max(1, len(ordered) * 15 // 100)
    splits = dict.fromkeys(ordered[:train_end], "train")
    splits.update(dict.fromkeys(ordered[train_end:dev_end], "dev"))
    splits.update(dict.fromkeys(ordered[dev_end:], "test"))
    return tuple(Template(key, splits[key], pattern) for key, pattern in identified.items())


def render_text(
    rng: Random,
    catalog: TextCatalog,
    *,
    service: str,
    lang_style: str,
    issue_type: str,
    cause_code: str | None = None,
    location: str,
    channel: str,
    noise_weights: Mapping[str, float] | None = None,
) -> RenderedText:
    """Render one report using the caller's seeded random stream."""
    weights = catalog.noise_weights[lang_style] if noise_weights is None else noise_weights
    mode = rng.choices(tuple(weights), tuple(weights.values()), k=1)[0]
    kind = "short" if mode == "short" else "normal"
    template = rng.choice(catalog.templates[lang_style][kind])
    variants = catalog.services[service].issues[issue_type][lang_style]

    if kind == "short":
        text = template.pattern.format(brief=variants[0])
        return RenderedText(text, template.template_id, template.split, (mode,))

    fragments = catalog.fragments[lang_style]
    channel = CHANNELS.get(channel, channel)
    text = template.pattern.format(
        issue=rng.choice(variants[1:]),
        location=location,
        opener=rng.choice(fragments[channel]),
        time=rng.choice(fragments["time"]),
        impact=rng.choice(fragments["impact"]),
        request=rng.choice(fragments["request"]),
    )
    if cause_code:
        text = f"{text} {rng.choice(catalog.causes[cause_code][lang_style])}"
    text = _add_noise(rng, mode, text, lang_style, fragments)
    marks = () if mode == "clean" else (mode,)
    return RenderedText(" ".join(text.split()), template.template_id, template.split, marks)


def _add_noise(
    rng: Random, mode: str, text: str, language: str, fragments: dict[str, list[str]]
) -> str:
    match mode:
        case "clean":
            return text
        case "spelling_variant":
            options = [word for word in SPELLINGS[language] if word in text]
            if options:
                word = rng.choice(options)
                return text.replace(word, rng.choice(SPELLINGS[language][word]), 1)
            return f"{text} {VARIANT_FALLBACK[language]}"
        case "dropped_matra":
            index = rng.choice(list(MATRAS.finditer(text))).start()
            return text[:index] + text[index + 1 :]
        case "typo":
            index = rng.choice(list(LETTERS.finditer(text))).start()
            return text[:index] + text[index] + text[index:]
        case "sms":
            compressed = text
            for original, short in SMS[language].items():
                compressed = compressed.replace(original, short)
            return compressed if text != compressed else f"{text} pls chk"
        case "mixed_numerals":
            digits = str(rng.randrange(10, 30))
            pair = f"{digits.translate(DEVANAGARI_DIGITS)}/{digits}"
            return f"{text} {rng.choice(fragments['numbers']).format(mixed=pair)}"
        case "punctuation":
            return text.translate(PUNCTUATION)
        case "all_caps":
            return text.upper()
        case "rambling":
            aside = " ".join(rng.sample(fragments["digression"], 2))
            return f"{aside} {text} {rng.choice(fragments['return_to_issue'])}"
        case _:
            raise ValueError(f"Unknown complaint noise mode {mode!r}")
