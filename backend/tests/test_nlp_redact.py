import pytest

from backend.nlp.redact import RedactionResult, redact_text


@pytest.mark.parametrize(
    ("text", "values"),
    [
        (
            "मेरा नाम लुमावती तालमेक है और मकान नंबर ४३६/२ पर नल बंद है।",
            [("लुमावती तालमेक", "PERSON"), ("४३६/२", "ADDRESS_NO")],
        ),
        (
            "mera naam navi talmek hai aur plot no. B-17 ka pump band hai",
            [("navi talmek", "PERSON"), ("B-17", "ADDRESS_NO")],
        ),
        (
            "Name: A. P. Verma. Call back on +91 00000-00001, please.",
            [("A. P. Verma", "PERSON"), ("+91 00000-00001", "PHONE")],
        ),
        (
            "Applicant: Neel Talmek, S/o Shri Pawan Yadav, brought the form.",
            [("Neel Talmek", "PERSON"), ("Pawan Yadav", "PERSON")],
        ),
        (
            "Smt. Kavita Sharma said that the streetlight flickers.",
            [("Kavita Sharma", "PERSON")],
        ),
        ("आशा त्यागी ने बताया कि पाइप लीक है।", [("आशा त्यागी", "PERSON")]),
        (
            "Address घर नं. १४-बी. Contact me at +91 (11) 0000-0000.",
            [("१४-बी", "ADDRESS_NO"), ("+91 (11) 0000-0000", "PHONE")],
        ),
        (
            "फोन ＋९१\u00a0०००\u200b००–००००२, आधार नंबर ०००० ०००० १२३४ है।",
            [("＋९१\u00a0०००\u200b००–००००२", "PHONE"), ("०००० ०००० १२३४", "ID_NUMBER")],
        ),
        (
            "PAN: abcde 1234 f. To contact, use de\u200bmo+2@example.invalid.",
            [("abcde 1234 f", "ID_NUMBER"), ("de\u200bmo+2@example.invalid", "EMAIL")],
        ),
        (
            "Name: Tara demo-2@example.invalid. PAN is ABCDE0000F.",
            [("Tara", "PERSON"), ("demo-2@example.invalid", "EMAIL"), ("ABCDE0000F", "ID_NUMBER")],
        ),
        ("मोबाइल ०००००००००० और पता मकान नंबर १२A", [("००००००००००", "PHONE"), ("१२A", "ADDRESS_NO")]),
        (
            "मेरा नाम लुमावती तालमेक है।हैंडपंप खराब है।फोन ००००००१२३४।मकान ४३६/२॥",
            [("लुमावती तालमेक", "PERSON"), ("००००००१२३४", "PHONE"), ("४३६/२", "ADDRESS_NO")],
        ),
        (
            "Write to demo@example.invalid... Next update after noon.",
            [("demo@example.invalid", "EMAIL")],
        ),
        ("contact 910000000007", [("910000000007", "PHONE")]),
        (
            "Aadhaar no: 91 00000 00007, contact 910000000007.",
            [("91 00000 00007", "ID_NUMBER"), ("910000000007", "PHONE")],
        ),
    ],
)
def test_redaction_types_and_source_offsets(text, values):
    result = redact_text(text)
    assert [(text[span.start : span.end], span.kind) for span in result.spans] == values
    expected = text
    for value, kind in values:
        expected = expected.replace(value, f"[{kind}]", 1)
    assert result.text == expected
    assert all(value not in result.text for value, _ in values)
    assert redact_text(result.text) == RedactionResult(result.text, ())


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Water was off on 12/01/2025. Ticket 181. Please relaunch the supply at 8:30.",
        "मेरा नाम उपलब्ध नहीं है। वार्ड १२ में कल 12 घर थे।",
        "My name is unavailable and my request has no details.",
        "Shri Ram Nagar has a shared hand pump. The plot needs a drain.",
        "Name: [PERSON] | phone [PHONE] | ईमेल [EMAIL] | मकान नंबर [ADDRESS_NO] | PAN [ID_NUMBER]",
        "Transfer due to routing. Phone service issue was fixed in 2 days.",
    ],
)
def test_non_identifiers_and_existing_tags_are_preserved(text):
    assert redact_text(text) == RedactionResult(text, ())
