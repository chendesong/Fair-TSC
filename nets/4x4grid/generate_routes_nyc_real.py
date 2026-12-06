"""
Build 4x4 real-demand route files from the New York 28x7 CityFlow dataset.

Source: CoLight (Wei et al., 2019) New York 28x7 dataset
    nets/real_data/NewYork_vehicle_CityFlow/28_7/roadnet_28_7.json
    nets/real_data/NewYork_vehicle_CityFlow/28_7/anon_28_7_newyork_real_double.json
(per-vehicle paths derived from real NYC taxi trip records, Upper East Side, Manhattan).

Clipping one block:
1. Cut a 4x4 block of signalized intersections (x0..x0+3, y0..y0+3) from the 28x7 grid.
2. For every vehicle whose path enters the block, keep the first contiguous part of its
   path inside the block and map it onto the 4x4 grid edges (same topology):
       CityFlow column x -> grid column c = x - x0 + 1   (west -> east)
       CityFlow row y    -> grid row    r = 4 - (y - y0)  (north row = 1)
   The road entering the block becomes the matching boundary entry edge, the road
   leaving it the matching boundary exit edge; the real turning sequence is kept.
   Paths with a U-turn are dropped (the SUMO grid has no U-turn connections).
3. Departure time = original start time + free-flow travel time on the roads before
   the block + DELAY_PER_INT s per upstream intersection; departures >= horizon dropped.
4. Demand thinning: each vehicle is kept with probability `scale` (default 2/3) using
   RNG seed k, so timing and paths stay real and only the volume is reduced.
5. Pedestrians (approximation): the NYC vehicle data contain no pedestrians. NYC DOT
   Bi-Annual Pedestrian Counts, Madison Ave (E 71-72 St, Upper East Side), Oct 2024:
   AM 842 ped / 2 h (7-9am) = 421 ped/h, PM 2415 ped / 3 h (4-7pm) = 805 ped/h, both
   sidewalks -> about 600 ped/h per intersection. The real-demand files carry about
   460 veh/h per intersection on average, so pedestrians = PED_RATIO = 1.3 x vehicles.
   Total pedestrian demand = 1.3 x the file's vehicle count, split evenly over all 16
   entry edges (pedestrians do not follow the one-way avenue pattern), with the
   pedestrian OD pairs of 4x4_curriculum_mhu.rou.xml.

Modes:
    # one file (demo / sumo-gui), block x0=1,y0=1, k=0
    python generate_routes_nyc_real.py --x0 1 --y0 1
    # train / val / test split (spatially disjoint blocks), see SPLIT below
    python generate_routes_nyc_real.py --split

Split (demand seed omega = (block, k); k is both the thinning seed and the SUMO seed):
    train: blocks x0 in {1,4}, y0 in {1,5,9,13} (8 blocks), k = 0..4        -> 40 files
    val  : blocks x0 in {1,4}, y0 = 17          (2 blocks), k = 100..104    -> 10 files
    test : blocks x0 in {1,4}, y0 in {21,25}    (4 blocks), k = 1000..1007  -> 32 files
Output: real_split/{train,val,test}/blk_x{x0}_y{y0}_k{k}.rou.xml and real_split/manifest.csv
"""

import argparse
import csv
import json
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "real_data", "NewYork_vehicle_CityFlow", "28_7")
ROADNET = os.path.join(SRC, "roadnet_28_7.json")
FLOW = os.path.join(SRC, "anon_28_7_newyork_real_double.json")
EDG = os.path.join(HERE, "4x4.edg.xml")
PED_TEMPLATE = os.path.join(HERE, "4x4_curriculum_mhu.rou.xml")
SPLIT_DIR = os.path.join(HERE, "real_split")

DELAY_PER_INT = 10.0  # s, rough signal delay per upstream intersection
PED_RATIO = 1.3       # NYC DOT counts (Madison Ave, UES) ~600 ped/h vs ~460 veh/h per intersection

SPLIT = {
    "train": {"blocks": [(x, y) for y in (1, 5, 9, 13) for x in (1, 4)], "ks": range(0, 5)},
    "val":   {"blocks": [(x, 17) for x in (1, 4)], "ks": range(100, 105)},
    "test":  {"blocks": [(x, y) for y in (21, 25) for x in (1, 4)], "ks": range(1000, 1008)},
}


def node_xy(node_id):
    _, x, y = node_id.split("_")
    return int(x), int(y)


class Source:
    def __init__(self):
        roadnet = json.load(open(ROADNET))
        self.flows = json.load(open(FLOW))
        self.roads = {r["id"]: r for r in roadnet["roads"]}
        self.edge_of = {(e.get("from"), e.get("to")): e.get("id")
                        for e in ET.parse(EDG).getroot().iter("edge")}
        self.ped_od = {}
        for pt in ET.parse(PED_TEMPLATE).getroot().iter("personTrip"):
            self.ped_od.setdefault(pt.get("from"), pt.get("to"))

    def road_len(self, r):
        p = self.roads[r]["points"]
        return sum(((b["x"] - a["x"]) ** 2 + (b["y"] - a["y"]) ** 2) ** 0.5 for a, b in zip(p, p[1:]))

    def ends(self, r):
        return node_xy(self.roads[r]["startIntersection"]), node_xy(self.roads[r]["endIntersection"])

    def clip_block(self, x0, y0, horizon):
        """All vehicles of the block (before thinning): list of (depart, edges), raw records, #U-turns."""
        block = {(x, y) for x in range(x0, x0 + 4) for y in range(y0, y0 + 4)}

        def grid_node(x, y):
            c, r = x - x0 + 1, 4 - (y - y0)
            if (x, y) in block:
                return f"J{r}{c}"
            if x < x0:
                return f"W{r}"
            if x > x0 + 3:
                return f"E{r}"
            if y < y0:
                return f"S{c}"
            return f"N{c}"

        vehicles, raw, n_uturn = [], [], 0
        for v in self.flows:
            rt = v["route"]
            seg_start = next((k for k, r in enumerate(rt)
                              if self.ends(r)[0] in block or self.ends(r)[1] in block), None)
            if seg_start is None:
                continue
            seg_end = seg_start
            while seg_end + 1 < len(rt) and self.ends(rt[seg_end + 1])[0] in block:
                seg_end += 1
            sub = rt[seg_start:seg_end + 1]
            try:
                edges = [self.edge_of[(grid_node(*self.ends(r)[0]), grid_node(*self.ends(r)[1]))] for r in sub]
            except KeyError:
                continue
            if any(a == "-" + b or b == "-" + a for a, b in zip(edges, edges[1:])):
                n_uturn += 1
                continue
            pre = rt[:seg_start]
            t = v["startTime"] + sum(self.road_len(r) / v["vehicle"]["maxSpeed"] for r in pre) \
                + DELAY_PER_INT * len(pre)
            if t >= horizon:
                continue
            vehicles.append((t, edges))
            raw.append({**v, "route": sub, "startTime": round(t, 2), "endTime": round(t, 2)})
        vehicles.sort(key=lambda z: z[0])
        raw.sort(key=lambda z: z["startTime"])
        return vehicles, raw, n_uturn

    def write_routes(self, vehicles, out, x0, y0, scale, k, horizon):
        rng = random.Random(k)
        vehicles = [v for v in vehicles if rng.random() < scale]
        entry_vol = Counter(edges[0] for _, edges in vehicles)
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            "",
            "<!-- generated by generate_routes_nyc_real.py -->",
            f"<!-- source: CoLight New York 28x7 (anon_28_7_newyork_real_double.json), block x={x0}..{x0+3}, y={y0}..{y0+3} -->",
            f"<!-- {len(vehicles)} vehicles in {horizon:.0f} s (scale={scale:.3f}, k={k}); "
            f"pedestrians = {PED_RATIO:.2f} x vehicles, even over 16 entries (NYC DOT count approximation) -->",
            "<routes>",
            '    <vType id="ped_wait_hazard" vClass="pedestrian" impatience="0.0" jmIgnoreFoeProb="0.0" jmDriveAfterRedTime="-1"/>',
        ]
        ped_total_h = PED_RATIO * len(vehicles) * 3600.0 / horizon
        for e in sorted(self.ped_od):
            ph = ped_total_h / len(self.ped_od)
            lines += [
                f'    <personFlow id="pf_nyc_{e}_to_{self.ped_od[e]}" type="ped_wait_hazard" begin="0.00" end="{horizon:.2f}" perHour="{ph:.2f}">',
                f'        <personTrip from="{e}" to="{self.ped_od[e]}"/>',
                "    </personFlow>",
            ]
        # personFlows begin at 0, so they precede the depart-sorted vehicles.
        for i, (t, edges) in enumerate(vehicles):
            lines.append(f'    <vehicle id="nyc_{i}" depart="{t:.2f}" departLane="best" departSpeed="max">')
            lines.append(f'        <route edges="{" ".join(edges)}"/>')
            lines.append("    </vehicle>")
        lines.append("</routes>")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
        return len(vehicles), len(entry_vol)


def backup_block(x0, y0, raw, horizon, n_uturn):
    bdir = os.path.join(SRC, "..", f"28_7_block_x{x0}_y{y0}")
    os.makedirs(bdir, exist_ok=True)
    json.dump(raw, open(os.path.join(bdir, "flow_4x4_block.json"), "w"))
    json.dump({"x0": x0, "y0": y0, "horizon": horizon, "n_vehicles_unscaled": len(raw),
               "dropped_uturn": n_uturn,
               "mapping": "column c = x - x0 + 1 (west->east), row r = 4 - (y - y0) (north row = 1)"},
              open(os.path.join(bdir, "block_info.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", action="store_true", help="generate the train/val/test split")
    ap.add_argument("--x0", type=int, default=1)
    ap.add_argument("--y0", type=int, default=1)
    ap.add_argument("--k", type=int, default=0, help="thinning seed (single-file mode)")
    ap.add_argument("--horizon", type=float, default=3600.0)
    ap.add_argument("--scale", type=float, default=2.0 / 3.0,
                    help="keep each real vehicle with this probability")
    ap.add_argument("--out", default=os.path.join(HERE, "4x4_real_data.rou.xml"))
    args = ap.parse_args()

    src = Source()

    if not args.split:
        veh, raw, n_u = src.clip_block(args.x0, args.y0, args.horizon)
        backup_block(args.x0, args.y0, raw, args.horizon, n_u)
        n, n_entry = src.write_routes(veh, args.out, args.x0, args.y0, args.scale, args.k, args.horizon)
        print(f"block x0={args.x0} y0={args.y0} k={args.k}: {n} vehicles ({len(veh)} before thinning, "
              f"{n_u} U-turns dropped), {n_entry} active entries -> {os.path.abspath(args.out)}")
        return

    rows = []
    for split, spec in SPLIT.items():
        for x0, y0 in spec["blocks"]:
            veh, raw, n_u = src.clip_block(x0, y0, args.horizon)
            backup_block(x0, y0, raw, args.horizon, n_u)
            for k in spec["ks"]:
                name = f"blk_x{x0}_y{y0}_k{k}.rou.xml"
                n, n_entry = src.write_routes(veh, os.path.join(SPLIT_DIR, split, name),
                                              x0, y0, args.scale, k, args.horizon)
                rows.append({"omega_id": len(rows), "split": split, "x0": x0, "y0": y0, "k": k,
                             "sumo_seed": k, "n_vehicles": n, "active_entries": n_entry,
                             "route_file": f"{split}/{name}"})
            print(f"{split:5s} block x0={x0} y0={y0:2d}: {len(veh)} vehicles before thinning, "
                  f"{n_u} U-turns dropped, {len(spec['ks'])} files")
    with open(os.path.join(SPLIT_DIR, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for split in SPLIT:
        ns = [r["n_vehicles"] for r in rows if r["split"] == split]
        print(f"{split}: {len(ns)} files, vehicles per file {min(ns)}-{max(ns)}")
    print("manifest:", os.path.abspath(os.path.join(SPLIT_DIR, "manifest.csv")))


if __name__ == "__main__":
    main()
