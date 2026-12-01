from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from backend.analytics.themes import discover_themes, load_theme_names, set_theme_name


def _complaints() -> tuple[list[dict], np.ndarray]:
    rng = np.random.default_rng(181)
    complaints = []
    vectors = []
    for service in ("tanker", "street_lighting"):
        for group, text in enumerate(("Valve radiation leak [EMAIL]", "वाल्व में कीचड़ जाम [PHONE]")):
            for index in range(12):
                complaints.append(
                    {
                        "id": f"{service}-{group}-{index:02}",
                        "service": service,
                        "week": 30 + index % 2,
                        "text_redacted": f"{service} {text}",
                    }
                )
                center = np.eye(5)[group]
                vectors.append(center + rng.normal(0, 0.007, size=5))
    return complaints, np.asarray(vectors, dtype=np.float32)


def test_density_themes_are_scoped_and_keywords_use_redacted_multilingual_text() -> None:
    rows, vectors = _complaints()
    explained_id = rows[0]["id"]
    rows[1]["week"] = 8
    rows[2]["week"] = 32
    themes = discover_themes(rows, vectors, as_of_week=31, explained_ids=[explained_id])

    assert len(themes) == 4
    for theme in themes:
        assert all(key.startswith(theme.service) for key in theme.member_ids)
        assert theme.first_week == 30 and theme.last_week == 31
        assert {value for value in ("valve", "कीचड़") if value in " ".join(theme.keywords)}
        assert "phone" not in theme.label.casefold() and "email" not in theme.label.casefold()
        assert "tanker" not in theme.label.casefold()
    reports = {key for theme in themes for key in theme.member_ids}
    assert reports == {item["id"] for item in rows[3:]}


def test_deterministic_membership_applies_persisted_officer_names(tmp_path) -> None:
    rows, vectors = _complaints()
    themes = discover_themes(rows, vectors)
    store = tmp_path / "local" / "theme_names.sqlite3"
    assert load_theme_names(store) == {}

    names = ("Repeated valve failures", "Obstructed intake")
    with ThreadPoolExecutor(max_workers=2) as pool:
        writes = [
            pool.submit(set_theme_name, store, theme.id, name)
            for theme, name in zip(themes[:2], names, strict=True)
        ]
        for write in writes:
            write.result()
    loaded = load_theme_names(store)
    assert loaded == dict(zip((theme.id for theme in themes[:2]), names, strict=True))

    rebuilt = discover_themes(rows[::-1], vectors[::-1], names=loaded)
    assert [theme.id for theme in rebuilt] == [theme.id for theme in themes]
    assert [theme.officer_name for theme in rebuilt] == [*names, None, None]
    set_theme_name(store, themes[0].id, "Updated ward valve failures")
    assert load_theme_names(store)[themes[0].id] == "Updated ward valve failures"


def test_sampling_and_missing_embedding_behavior() -> None:
    rows, vectors = _complaints()
    assert discover_themes(rows, None) == ()
    assert discover_themes(rows, np.zeros_like(vectors)) == ()
    with pytest.raises(ValueError, match="aligned"):
        discover_themes(rows, vectors[:-1])
    themes = discover_themes(rows, vectors, min_cluster_size=4, max_rows_per_service=12)
    assert len(themes) == 4
    assert all(theme.service_window_count == 24 for theme in themes)
    assert all(theme.service_sample_count == 12 for theme in themes)


def test_invalid_name_preserves_local_store(tmp_path) -> None:
    store = tmp_path / "theme_names.sqlite3"
    with pytest.raises(ValueError, match="theme ID and a name"):
        set_theme_name(store, "THM-1122334455667788", "  ")
    assert not store.exists()
