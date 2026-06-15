"""
Generate rectangular benchmark grids without modifying the original 4x4 files.

Outputs, for a requested ROWS x COLS grid:
  nets/{name}grid/{name}.nod.xml
  nets/{name}grid/{name}.edg.xml
  nets/{name}grid/{name}.tll.xml
  nets/{name}grid/{name}.net.xml
  nets/{name}grid/{name}_{low,medium,high,ultra_stress}.rou.xml
  nets/{name}grid/{name}_{low,medium,high,ultra_stress}.sumocfg

The total network demand is scaled from the original 4x4 by intersection count:
  total per-hour demand = base_per_entry_from_4x4 * rows * cols

Hotspot rows/columns receive larger route weights but the weights are normalized,
so the total vehicle and pedestrian demand still follows the same proportional
scaling rule.  This creates a few extreme intersections while keeping benchmark
size comparable across maps.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


SPACING = 150
LANE_SPEED = 13.89
SIDEWALK_WIDTH = 2.0
NUM_VEH_LANES = 2
PRIORITY = 1
SIM_BEGIN = 0.0
SIM_END = 3600.0
PED_TYPE_ID = "ped_wait_hazard"

ORIGINAL_PHASES = [
    ("37", "gGGgrrrrgGGgrrrrrrrr"),
    ("37", "rrrrgGGgrrrrgGGgrrrr"),
    ("15", "rrrrrrrrrrrrrrrrGGGG"),
]

DEMAND = {
    "low": {"veh": 250.0, "ped": 60.0},
    "medium": {"veh": 500.0, "ped": 120.0},
    "high": {"veh": 750.0, "ped": 180.0},
    # Vehicle base follows the original 4x4 ultra_stress.  Pedestrians are
    # intentionally raised for violation-risk stress testing at hotspot nodes.
    "ultra_stress": {"veh": 650.0, "ped": 2.0 * 650.0 / 3.0},
}

CURRICULUMS = {
    # Match the original 4x4 LMHU staged demand intensity, then normalize
    # total network demand by rows * cols / 16 via per-entry weights.
    "curriculum_lmhu": [
        ("low", 0.0, 900.0, 250.0, 40.0),
        ("medium", 900.0, 1800.0, 350.0, 55.0),
        ("high", 1800.0, 2700.0, 450.0, 70.0),
        ("ultra_stress", 2700.0, 3600.0, 550.0, 85.0),
    ],
}


@dataclass(frozen=True)
class GridSpec:
    rows: int
    cols: int
    name: str
    hotspots: Tuple[Tuple[int, int], ...]

    @property
    def out_dir(self) -> str:
        return os.path.join("nets", f"{self.name}grid")

    @property
    def south_segment(self) -> int:
        return self.rows + 1

    @property
    def east_segment(self) -> int:
        return self.cols + 1

    def tl_x(self, col: int) -> int:
        return 300 + (col - 1) * SPACING

    def tl_y(self, row: int) -> int:
        return 300 + (self.rows - row) * SPACING


def hotspot_defaults(rows: int, cols: int) -> Tuple[Tuple[int, int], ...]:
    if rows == 3 and cols == 4:
        return ((2, 2), (2, 3), (3, 4))
    if rows == 5 and cols == 5:
        return ((2, 2), (2, 4), (4, 2), (4, 4), (3, 3))
    return ((max(1, rows // 2), max(1, cols // 2)),)


def write_nodes(spec: GridSpec) -> str:
    path = os.path.join(spec.out_dir, f"{spec.name}.nod.xml")
    north_y = spec.tl_y(1) + SPACING
    south_y = spec.tl_y(spec.rows) - SPACING
    west_x = spec.tl_x(1) - SPACING
    east_x = spec.tl_x(spec.cols) + SPACING
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<nodes>"]
    for row in range(1, spec.rows + 1):
        for col in range(1, spec.cols + 1):
            lines.append(
                f'  <node id="J{row}{col}" x="{spec.tl_x(col)}" y="{spec.tl_y(row)}" '
                f'type="traffic_light"/>'
            )
    for col in range(1, spec.cols + 1):
        lines.append(f'  <node id="N{col}" x="{spec.tl_x(col)}" y="{north_y}" type="dead_end"/>')
        lines.append(f'  <node id="S{col}" x="{spec.tl_x(col)}" y="{south_y}" type="dead_end"/>')
    for row in range(1, spec.rows + 1):
        lines.append(f'  <node id="W{row}" x="{west_x}" y="{spec.tl_y(row)}" type="dead_end"/>')
        lines.append(f'  <node id="E{row}" x="{east_x}" y="{spec.tl_y(row)}" type="dead_end"/>')
    lines.append("</nodes>")
    write_text(path, lines)
    return path


def write_edges(spec: GridSpec) -> str:
    path = os.path.join(spec.out_dir, f"{spec.name}.edg.xml")
    edges: List[Tuple[str, str, str]] = []
    for row in range(1, spec.rows + 1):
        west_to_east = [f"W{row}"] + [f"J{row}{col}" for col in range(1, spec.cols + 1)] + [f"E{row}"]
        for seg in range(1, spec.cols + 2):
            left_node = west_to_east[seg - 1]
            right_node = west_to_east[seg]
            edges.append((f"h{row}{seg}", right_node, left_node))
            edges.append((f"-h{row}{seg}", left_node, right_node))
    for col in range(1, spec.cols + 1):
        north_to_south = [f"N{col}"] + [f"J{row}{col}" for row in range(1, spec.rows + 1)] + [f"S{col}"]
        for seg in range(1, spec.rows + 2):
            top_node = north_to_south[seg - 1]
            bottom_node = north_to_south[seg]
            edges.append((f"v{col}{seg}", bottom_node, top_node))
            edges.append((f"-v{col}{seg}", top_node, bottom_node))
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<edges>"]
    for edge_id, src, dst in edges:
        lines.append(
            f'  <edge id="{edge_id}" from="{src}" to="{dst}" '
            f'priority="{PRIORITY}" numLanes="{NUM_VEH_LANES}" '
            f'speed="{LANE_SPEED}" sidewalkWidth="{SIDEWALK_WIDTH}"/>'
        )
    lines.append("</edges>")
    write_text(path, lines)
    return path


def write_tllogic(spec: GridSpec) -> str:
    path = os.path.join(spec.out_dir, f"{spec.name}.tll.xml")
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<additional>"]
    for row in range(1, spec.rows + 1):
        for col in range(1, spec.cols + 1):
            lines.append(f'  <tlLogic id="J{row}{col}" type="static" programID="0" offset="0">')
            for duration, state in ORIGINAL_PHASES:
                lines.append(f'    <phase duration="{duration}" state="{state}"/>')
            lines.append("  </tlLogic>")
    lines.append("</additional>")
    write_text(path, lines)
    return path


def write_text(path: str, lines: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def run_netconvert(spec: GridSpec, nod: str, edg: str, tll: str) -> str:
    net = os.path.join(spec.out_dir, f"{spec.name}.net.xml")
    cmd = [
        "netconvert",
        "--node-files",
        nod,
        "--edge-files",
        edg,
        "--tllogic-files",
        tll,
        "--crossings.guess",
        "--no-turnarounds",
        "true",
        "--no-internal-links",
        "false",
        "--offset.disable-normalization",
        "true",
        "--output-file",
        net,
    ]
    subprocess.run(cmd, check=True)
    sanity_check_net(net, spec.rows * spec.cols)
    return net


def sanity_check_net(path: str, expected_tls: int) -> None:
    root = ET.parse(path).getroot()
    tls = root.findall("tlLogic")
    if len(tls) != expected_tls:
        raise RuntimeError(f"{path}: expected {expected_tls} tlLogic blocks, found {len(tls)}")
    bad = []
    for tl in tls:
        for phase in tl.findall("phase"):
            state = phase.get("state", "")
            if len(state) != 20:
                bad.append((tl.get("id"), len(state), state))
    if bad:
        preview = ", ".join(f"{tl}:{length}" for tl, length, _ in bad[:5])
        raise RuntimeError(f"{path}: phase state length mismatch: {preview}")


def entries_and_exits(spec: GridSpec) -> Tuple[List[Tuple[str, str, int]], Dict[str, List[str]]]:
    entries: List[Tuple[str, str, int]] = []
    exits: Dict[str, List[str]] = {"W": [], "E": [], "N": [], "S": []}
    for row in range(1, spec.rows + 1):
        entries.append(("W", f"-h{row}1", row))
        exits["W"].append(f"h{row}1")
        entries.append(("E", f"h{row}{spec.east_segment}", row))
        exits["E"].append(f"-h{row}{spec.east_segment}")
    for col in range(1, spec.cols + 1):
        entries.append(("N", f"-v{col}1", col))
        exits["N"].append(f"v{col}1")
        entries.append(("S", f"v{col}{spec.south_segment}", col))
        exits["S"].append(f"-v{col}{spec.south_segment}")
    return entries, exits


def reverse_edge(edge_id: str) -> str:
    return edge_id[1:] if edge_id.startswith("-") else "-" + edge_id


def nearest_hotspot_by_axis(spec: GridSpec, axis: str, value: int) -> Tuple[int, int]:
    if axis == "row":
        return min(spec.hotspots, key=lambda rc: (abs(rc[0] - value), abs(rc[1] - (spec.cols + 1) / 2.0)))
    return min(spec.hotspots, key=lambda rc: (abs(rc[1] - value), abs(rc[0] - (spec.rows + 1) / 2.0)))


def opposite_or_perpendicular_exit(
    spec: GridSpec,
    side: str,
    index: int,
    exits: Dict[str, List[str]],
    pedestrian: bool,
) -> str:
    if side in {"W", "E"}:
        hot_row, hot_col = nearest_hotspot_by_axis(spec, "row", index)
        if pedestrian:
            target_side = "S" if hot_row <= (spec.rows + 1) / 2.0 else "N"
            target_index = max(1, min(spec.cols, hot_col))
            return exits[target_side][target_index - 1]
        target_side = "E" if side == "W" else "W"
        return exits[target_side][hot_row - 1]
    hot_row, hot_col = nearest_hotspot_by_axis(spec, "col", index)
    if pedestrian:
        target_side = "E" if hot_col <= (spec.cols + 1) / 2.0 else "W"
        target_index = max(1, min(spec.rows, hot_row))
        return exits[target_side][target_index - 1]
    target_side = "S" if side == "N" else "N"
    return exits[target_side][hot_col - 1]


def edge_weight(spec: GridSpec, side: str, index: int, level: str) -> float:
    hotspot_axis_values = [rc[0] if side in {"W", "E"} else rc[1] for rc in spec.hotspots]
    distance = min(abs(index - value) for value in hotspot_axis_values)
    if level == "ultra_stress":
        if distance == 0:
            return 3.2
        if distance == 1:
            return 1.4
        return 0.35
    if distance == 0:
        return 2.0
    if distance == 1:
        return 1.1
    return 0.55


def normalized_weights(spec: GridSpec, entries: Sequence[Tuple[str, str, int]], level: str) -> Dict[str, float]:
    raw = {edge: edge_weight(spec, side, index, level) for side, edge, index in entries}
    total = sum(raw.values())
    target = float(spec.rows * spec.cols)
    return {edge: value * target / max(total, 1e-9) for edge, value in raw.items()}


def route_pairs(spec: GridSpec, pedestrian: bool = False) -> List[Tuple[str, str]]:
    entries, exits = entries_and_exits(spec)
    pairs: List[Tuple[str, str]] = []
    for side, edge, index in entries:
        target = opposite_or_perpendicular_exit(spec, side, index, exits, pedestrian=pedestrian)
        if target == reverse_edge(edge):
            # Keep SUMO from creating a zero-distance in/out pair.
            alt_side = "S" if side in {"W", "E"} else "E"
            target = exits[alt_side][0]
        pairs.append((edge, target))
    return pairs


def write_rou(spec: GridSpec, level: str) -> str:
    entries, _exits = entries_and_exits(spec)
    weights = normalized_weights(spec, entries, level)
    veh_pairs = route_pairs(spec, pedestrian=False)
    ped_pairs = route_pairs(spec, pedestrian=True)
    base_v = DEMAND[level]["veh"]
    base_p = DEMAND[level]["ped"]
    total_v = sum(base_v * weights[edge] for edge, _ in veh_pairs)
    total_p = sum(base_p * weights[edge] for edge, _ in ped_pairs)
    path = os.path.join(spec.out_dir, f"{spec.name}_{level}.rou.xml")
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "",
        "<!-- generated by nets/generate_rect_grid_benchmarks.py -->",
        f"<!-- grid={spec.name}, rows={spec.rows}, cols={spec.cols}, hotspots={list(spec.hotspots)} -->",
        f"<!-- total scaled from 4x4 by intersections: {spec.rows * spec.cols}/16 -->",
        "<routes>",
        f'    <vType id="{PED_TYPE_ID}" vClass="pedestrian" '
        'impatience="0.0" jmIgnoreFoeProb="0.0" jmDriveAfterRedTime="-1"/>',
        f'    <!-- demand={level}: total {int(total_v)} veh/h + {int(total_p)} ped/h -->',
    ]
    for edge_in, edge_out in veh_pairs:
        per_hour = base_v * weights[edge_in]
        lines.append(
            f'    <flow id="f_{edge_in}_to_{edge_out}" '
            f'begin="{SIM_BEGIN:.2f}" end="{SIM_END:.2f}" '
            f'perHour="{per_hour:.2f}" from="{edge_in}" to="{edge_out}" '
            f'departLane="best" departSpeed="max"/>'
        )
    for edge_in, edge_out in ped_pairs:
        per_hour = base_p * weights[edge_in]
        lines.append(
            f'    <personFlow id="pf_{edge_in}_to_{edge_out}" type="{PED_TYPE_ID}" '
            f'begin="{SIM_BEGIN:.2f}" end="{SIM_END:.2f}" perHour="{per_hour:.2f}">'
        )
        lines.append(f'        <personTrip from="{edge_in}" to="{edge_out}"/>')
        lines.append("    </personFlow>")
    lines.append("</routes>")
    write_text(path, lines)
    return path


def write_curriculum_rou(spec: GridSpec, level: str) -> str:
    entries, _exits = entries_and_exits(spec)
    veh_pairs = route_pairs(spec, pedestrian=False)
    ped_pairs = route_pairs(spec, pedestrian=True)
    path = os.path.join(spec.out_dir, f"{spec.name}_{level}.rou.xml")
    expected_v = 0.0
    expected_p = 0.0
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "",
        "<!-- generated by nets/generate_rect_grid_benchmarks.py -->",
        f"<!-- grid={spec.name}, rows={spec.rows}, cols={spec.cols}, hotspots={list(spec.hotspots)} -->",
        f"<!-- total scaled from 4x4 by intersections: {spec.rows * spec.cols}/16 -->",
        "<routes>",
        f'    <vType id="{PED_TYPE_ID}" vClass="pedestrian" '
        'impatience="0.0" jmIgnoreFoeProb="0.0" jmDriveAfterRedTime="-1"/>',
        "    <!-- demand=curriculum_lmhu: staged 0-900 low, 900-1800 medium, "
        "1800-2700 high, 2700-3600 ultra_stress -->",
    ]
    for label, begin, end, base_v, base_p in CURRICULUMS[level]:
        weights = normalized_weights(spec, entries, label)
        duration_h = max(float(end) - float(begin), 0.0) / 3600.0
        seg_v_per_h = sum(base_v * weights[edge] for edge, _ in veh_pairs)
        seg_p_per_h = sum(base_p * weights[edge] for edge, _ in ped_pairs)
        expected_v += seg_v_per_h * duration_h
        expected_p += seg_p_per_h * duration_h
        lines.append(
            f'    <!-- segment={label}: begin={begin:.0f}, end={end:.0f}, '
            f'{int(seg_v_per_h)} veh/h + {int(seg_p_per_h)} ped/h -->'
        )
        for edge_in, edge_out in veh_pairs:
            per_hour = base_v * weights[edge_in]
            lines.append(
                f'    <flow id="f_{label}_{edge_in}_to_{edge_out}" '
                f'begin="{begin:.2f}" end="{end:.2f}" '
                f'perHour="{per_hour:.2f}" from="{edge_in}" to="{edge_out}" '
                f'departLane="best" departSpeed="max"/>'
            )
        for edge_in, edge_out in ped_pairs:
            per_hour = base_p * weights[edge_in]
            lines.append(
                f'    <personFlow id="pf_{label}_{edge_in}_to_{edge_out}" type="{PED_TYPE_ID}" '
                f'begin="{begin:.2f}" end="{end:.2f}" perHour="{per_hour:.2f}">'
            )
            lines.append(f'        <personTrip from="{edge_in}" to="{edge_out}"/>')
            lines.append("    </personFlow>")
    lines.append(
        f"    <!-- expected total over 3600s: {int(expected_v)} vehicles + {int(expected_p)} pedestrians -->"
    )
    lines.append("</routes>")
    write_text(path, lines)
    return path


def write_sumocfg(spec: GridSpec, level: str) -> str:
    path = os.path.join(spec.out_dir, f"{spec.name}_{level}.sumocfg")
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "",
        "<configuration>",
        "    <input>",
        f'        <net-file value="{spec.name}.net.xml"/>',
        f'        <route-files value="{spec.name}_{level}.rou.xml"/>',
        "    </input>",
        "    <time>",
        '        <begin value="0"/>',
        '        <end value="3600"/>',
        '        <step-length value="1"/>',
        "    </time>",
        "    <processing>",
        '        <time-to-teleport value="600"/>',
        "    </processing>",
        "</configuration>",
    ]
    write_text(path, lines)
    return path


def generate(spec: GridSpec, levels: Iterable[str]) -> None:
    os.makedirs(spec.out_dir, exist_ok=True)
    nod = write_nodes(spec)
    edg = write_edges(spec)
    tll = write_tllogic(spec)
    net = run_netconvert(spec, nod, edg, tll)
    print(f"Wrote {net}")
    for level in levels:
        rou = write_curriculum_rou(spec, level) if level in CURRICULUMS else write_rou(spec, level)
        cfg = write_sumocfg(spec, level)
        print(f"Wrote {rou}")
        print(f"Wrote {cfg}")


def parse_hotspots(values: Sequence[str], rows: int, cols: int) -> Tuple[Tuple[int, int], ...]:
    if not values:
        return hotspot_defaults(rows, cols)
    hotspots = []
    for value in values:
        token = value.strip().upper().replace("J", "")
        left, right = token.split(",", 1) if "," in token else (token[0], token[1:])
        row, col = int(left), int(right)
        if not (1 <= row <= rows and 1 <= col <= cols):
            raise ValueError(f"Hotspot J{row}{col} outside {rows}x{cols}")
        hotspots.append((row, col))
    return tuple(hotspots)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--cols", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--hotspot", action="append", default=[], help="Hotspot as 22, J22, or 2,2")
    parser.add_argument("--levels", nargs="+", default=["low", "medium", "high", "ultra_stress"])
    args = parser.parse_args()
    for level in args.levels:
        if level not in DEMAND and level not in CURRICULUMS:
            raise ValueError(f"Unknown level {level!r}; choose from {sorted([*DEMAND, *CURRICULUMS])}")
    hotspots = parse_hotspots(args.hotspot, args.rows, args.cols)
    generate(GridSpec(args.rows, args.cols, args.name, hotspots), args.levels)


if __name__ == "__main__":
    main()
