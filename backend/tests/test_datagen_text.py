"""Check template isolation and that noise modes modify rendered complaints."""

from random import Random

from backend.datagen.text import LANGUAGES, load_catalog, render_text


def test_template_partitions_are_stable_and_disjoint() -> None:
    first = load_catalog(181)
    assert load_catalog(181).templates == first.templates
    assert load_catalog(182).templates != first.templates

    ids = set()
    for language in LANGUAGES:
        for kind in ("normal", "short"):
            templates = first.templates[language][kind]
            keys = {template.template_id for template in templates}
            assert not ids.intersection(keys)
            assert {template.split for template in templates} == {"train", "dev", "test"}
            ids.update(keys)
    assert len(ids) == 78


def test_configured_noise_modes_change_the_text() -> None:
    catalog = load_catalog(181, ("public_health_engineering", "municipal_services"))
    assert catalog.services["street_lighting"].dept == "municipal_services"
    for service, definition in catalog.services.items():
        for issue in definition.issues:
            for language in LANGUAGES:
                fields = dict(
                    service=service,
                    lang_style=language,
                    issue_type=issue,
                    location="Ramkheda block",
                    channel="phone_transcript",
                )
                baseline = render_text(Random(181), catalog, **fields, noise_weights={"clean": 1})
                assert baseline.noise_types == ()
                for mode in catalog.noise_weights[language].keys() - {"clean"}:
                    rendered = render_text(Random(181), catalog, **fields, noise_weights={mode: 1})
                    assert rendered.text != baseline.text
                    assert rendered.noise_types == (mode,)
                    if mode == "short":
                        assert len(rendered.text.split()) <= 9
                    else:
                        assert rendered.template_id == baseline.template_id
                        assert rendered.split == baseline.split
