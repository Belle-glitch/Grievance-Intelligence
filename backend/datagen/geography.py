"""Create schematic hexagons around configured district reference points."""

from dataclasses import dataclass
from math import cos, radians, sin, sqrt
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Cell:
    ward_cell: str
    district: str
    block: str
    block_hi: str
    polygon: tuple[tuple[float, float], ...]


def make_cells(districts: list[str], source: Path) -> list[Cell]:
    geography = yaml.safe_load(source.read_text(encoding="utf-8"))
    cells = []
    radius = 0.022
    for district in districts:
        lon, lat = geography[district]["center"]
        longitude_scale = cos(radians(lat))
        for row, (block, block_hi) in enumerate(geography[district]["blocks"]):
            for column in range(4):
                center_x = 1.5 * radius * (column - 1.5)
                center_y = sqrt(3) * radius * (row - 1 + (column - 1.5) / 2)
                vertices = tuple(
                    (
                        round(lon + (center_x + radius * cos(radians(angle))) / longitude_scale, 6),
                        round(lat + center_y + radius * sin(radians(angle)), 6),
                    )
                    for angle in range(0, 360, 60)
                )
                cells.append(
                    Cell(
                        f"{district.upper()}-{row * 4 + column + 1:02d}",
                        district,
                        block,
                        block_hi,
                        (*vertices, vertices[0]),
                    )
                )
    return cells


def geojson(cells: list[Cell]) -> dict:
    return {
        "type": "FeatureCollection",
        "name": "Synthetic demo grid cells",
        "features": [
            {
                "type": "Feature",
                "id": cell.ward_cell,
                "properties": {
                    "ward_cell": cell.ward_cell,
                    "district": cell.district,
                    "block": cell.block,
                    "block_hi": cell.block_hi,
                    "synthetic": True,
                },
                "geometry": {"type": "Polygon", "coordinates": [cell.polygon]},
            }
            for cell in cells
        ],
    }
