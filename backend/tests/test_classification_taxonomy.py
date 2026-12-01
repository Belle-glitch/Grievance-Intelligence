import yaml

from backend.datagen.text import load_catalog
from backend.nlp.taxonomy import TAXONOMY_PATH, load_taxonomy


def test_taxonomy_covers_all_generated_issue_paths():
    catalog = load_catalog(
        seed=0, active_domains=("public_health_engineering", "municipal_services")
    )
    expected = {
        (service.dept, service_id, issue_id)
        for service_id, service in catalog.services.items()
        for issue_id in service.issues
    }
    taxonomy = load_taxonomy()

    assert set(taxonomy) == {"/".join(path) for path in expected}
    for key, taxon in taxonomy.items():
        assert taxon.path == tuple(key.split("/"))
        assert len(taxon.prototypes) == len(set(taxon.prototypes))


def test_every_taxonomy_node_has_bilingual_metadata_and_examples():
    departments = yaml.safe_load(TAXONOMY_PATH.read_text(encoding="utf-8"))["departments"]
    taxonomy = load_taxonomy()
    nodes = list(departments.values())
    for department_id, department in departments.items():
        nodes.extend(department["services"].values())
        for service_id, service in department["services"].items():
            nodes.extend(service["issues"].values())
            for issue_id, issue in service["issues"].items():
                taxon = taxonomy[f"{department_id}/{service_id}/{issue_id}"]
                assert set(issue["description"].values()).issubset(taxon.prototypes)
                for examples in issue["examples"].values():
                    assert set(examples).issubset(taxon.prototypes)

    for node in nodes:
        for language in ("en", "hi"):
            assert node["label"][language].strip()
            assert node["description"][language].strip()
            assert node["examples"][language]
            assert all(example.strip() for example in node["examples"][language])
