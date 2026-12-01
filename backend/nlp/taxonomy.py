"""Load complaint categories and their independently authored text prototypes."""

from dataclasses import dataclass
from pathlib import Path

import yaml

TAXONOMY_PATH = Path(__file__).with_name("taxonomy.yaml")


@dataclass(frozen=True, slots=True)
class Taxon:
    path: tuple[str, str, str]
    prototypes: tuple[str, ...]


def load_taxonomy() -> dict[str, Taxon]:
    """Return each issue's canonical path and its English, Hindi and Hinglish prototypes."""
    with TAXONOMY_PATH.open(encoding="utf-8") as source:
        departments = yaml.safe_load(source)["departments"]

    taxa = {}
    for department, department_node in departments.items():
        for service, service_node in department_node["services"].items():
            for issue, issue_node in service_node["issues"].items():
                path = department, service, issue
                descriptions = issue_node["description"]
                examples = issue_node["examples"]
                prototypes = (
                    descriptions["en"],
                    *examples["en"],
                    descriptions["hi"],
                    *examples["hi"],
                    *examples.get("hinglish", ()),
                )
                taxa["/".join(path)] = Taxon(path, prototypes)
    return taxa
