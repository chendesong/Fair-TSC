"""
4 x 8 Manhattan grid (4 avenues x 8 streets, 32 signals) with real NYC demand.

Same construction as nets/4x4grid (generate.py + generate_routes_nyc_real.py), only taller:
    TL nodes   J{r}{c}, r = 1..8 (north row = 1), c = 1..4 (west column = 1)
    dead ends  N{c} S{c} W{r} E{r}
    edges      h{r}{s} westbound, s = 1..5;  v{c}{s} northbound, s = 1..9;  '-' prefix = opposite direction
    signals    NS green / yellow / EW green / yellow / exclusive pedestrian green / yellow (as 4x4_ped_yellow)
Demand: a block of 4 columns x 8 rows (x0..x0+3, y0..y0+7) cut from the CoLight New York 28x7 data,
    column c = x - x0 + 1, row r = 8 - (y - y0); thinning, departure times and pedestrians as in the 4x4 files.
Optional hot streets (--hot-rows, --hot-factor): vehicles whose path inside the block uses a street (h edge)
    of one of these rows are kept with probability scale x factor (copies with a time shift when > 1), so a
    few intersections get heavy conflicting flows.  Default: none (real proportions).

    python build_nyc_4x8.py --net                      # nod / edg / tll / net (needs netconvert)
    python build_nyc_4x8.py --split                    # real_split/{train,val,test} + manifest.csv
    python build_nyc_4x8.py --split --hot-rows 3,6 --hot-factor 3 --out-dir real_split_hot

Split (x0 = 1, the high-flow avenues, only):
    train  y0 in {1, 5}  (rows 1-12),  k = 0-9        -> 20 files
    val    y0 = 13       (rows 13-20), k = 100-104    ->  5 files
    test   y0 = 21       (rows 21-28), k = 1000-1007  ->  8 files
"""
import argparse, csv, json, os, random, subprocess, sys
import xml.etree.ElementTree as ET
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "real_data", "NewYork_vehicle_CityFlow", "28_7")
ROWS, COLS, SPACING, SPEED = 8, 4, 150, 13.89
PHASES = [("37", "gGGgrrrrgGGgrrrrrrrr"), ("5", "yyyyrrrryyyyrrrrrrrr"), ("37", "rrrrgGGgrrrrgGGgrrrr"),
          ("5", "rrrryyyyrrrryyyyrrrr"), ("15", "rrrrrrrrrrrrrrrrGGGG"), ("5", "rrrrrrrrrrrrrrrryyyy")]
DELAY_PER_INT, PED_RATIO = 10.0, 1.3
SPLIT = {"train": {"blocks": [(1, 1), (1, 5)], "ks": range(0, 10)},
         "val": {"blocks": [(1, 13)], "ks": range(100, 105)},
         "test": {"blocks": [(1, 21)], "ks": range(1000, 1008)}}


def edge_list():
    out = []
    for r in range(1, ROWS + 1):
        n = [f"W{r}"] + [f"J{r}{c}" for c in range(1, COLS + 1)] + [f"E{r}"]
        for s in range(1, COLS + 2):
            out += [(f"h{r}{s}", n[s], n[s - 1]), (f"-h{r}{s}", n[s - 1], n[s])]
    for c in range(1, COLS + 1):
        n = [f"N{c}"] + [f"J{r}{c}" for r in range(1, ROWS + 1)] + [f"S{c}"]
        for s in range(1, ROWS + 2):
            out += [(f"v{c}{s}", n[s], n[s - 1]), (f"-v{c}{s}", n[s - 1], n[s])]
    return out


def ped_od():
    """Entry edge -> exit edge for pedestrians, same pattern as the 4x4 files (entries from a side walk to a corner column / row)."""
    od = {}
    for r in range(1, ROWS + 1):
        c = 1 if r <= ROWS // 2 else COLS
        od[f"-h{r}1"] = f"-v{c}{ROWS + 1}"        # from west -> south end of column c
        od[f"h{r}{COLS + 1}"] = f"v{c}1"          # from east -> north end of column c
    for c in range(1, COLS + 1):
        r = 1 if c % 2 == 1 else ROWS
        od[f"-v{c}1"] = f"-h{r}{COLS + 1}"        # from north -> east end of row r
        od[f"v{c}{ROWS + 1}"] = f"h{r}1"          # from south -> west end of row r
    return od


def build_net():
    x = lambda c: 300 + (c - 1) * SPACING
    y = lambda r: 300 + (ROWS - r) * SPACING
    nod = ["<nodes>"] + [f'  <node id="J{r}{c}" x="{x(c)}" y="{y(r)}" type="traffic_light"/>'
                         for r in range(1, ROWS + 1) for c in range(1, COLS + 1)]
    for c in range(1, COLS + 1):
        nod += [f'  <node id="N{c}" x="{x(c)}" y="{y(1) + SPACING}" type="dead_end"/>',
                f'  <node id="S{c}" x="{x(c)}" y="{y(ROWS) - SPACING}" type="dead_end"/>']
    for r in range(1, ROWS + 1):
        nod += [f'  <node id="W{r}" x="{x(1) - SPACING}" y="{y(r)}" type="dead_end"/>',
                f'  <node id="E{r}" x="{x(COLS) + SPACING}" y="{y(r)}" type="dead_end"/>']
    edg = ["<edges>"] + [f'  <edge id="{e}" from="{a}" to="{b}" priority="1" numLanes="2" speed="{SPEED}" sidewalkWidth="2.0"/>'
                         for e, a, b in edge_list()]
    tll = ["<additional>"]
    for r in range(1, ROWS + 1):
        for c in range(1, COLS + 1):
            tll.append(f'  <tlLogic id="J{r}{c}" type="static" programID="0" offset="0">')
            tll += [f'    <phase duration="{d}" state="{s}"/>' for d, s in PHASES]
            tll.append("  </tlLogic>")
    f = {k: os.path.join(HERE, f"4x8.{k}.xml") for k in ("nod", "edg", "tll")}
    for k, lines, end in (("nod", nod, "</nodes>"), ("edg", edg, "</edges>"), ("tll", tll, "</additional>")):
        open(f[k], "w", encoding="utf-8").write("\n".join(lines + [end]) + "\n")
    net = os.path.join(HERE, "4x8_ped_yellow.net.xml")
    rc = subprocess.run(["netconvert", "--node-files", f["nod"], "--edge-files", f["edg"], "--tllogic-files", f["tll"],
                         "--crossings.guess", "--no-turnarounds", "true", "--no-internal-links", "false",
                         "--offset.disable-normalization", "true", "--output-file", net]).returncode
    if rc:
        sys.exit(rc)
    bad = [(t.get("id"), len(p.get("state"))) for t in ET.parse(net).getroot().findall("tlLogic")
           for p in t.findall("phase") if len(p.get("state")) != 20]
    n_tl = len(ET.parse(net).getroot().findall("tlLogic"))
    print(f"{net}: {n_tl} signals, {'all phase states 20 characters' if not bad else 'BAD ' + str(bad[:5])}")


class Source:
    def __init__(self):
        rn = json.load(open(os.path.join(SRC, "roadnet_28_7.json")))
        self.flows = json.load(open(os.path.join(SRC, "anon_28_7_newyork_real_double.json")))
        self.roads = {r["id"]: r for r in rn["roads"]}
        self.edge_of = {(a, b): e for e, a, b in edge_list()}

    def road_len(self, r):
        p = self.roads[r]["points"]
        return sum(((b["x"] - a["x"]) ** 2 + (b["y"] - a["y"]) ** 2) ** 0.5 for a, b in zip(p, p[1:]))

    def ends(self, r):
        xy = lambda n: tuple(int(t) for t in n.split("_")[1:])
        return xy(self.roads[r]["startIntersection"]), xy(self.roads[r]["endIntersection"])

    def clip(self, x0, y0, horizon):
        block = {(x, y) for x in range(x0, x0 + COLS) for y in range(y0, y0 + ROWS)}

        def node(x, y):
            c, r = x - x0 + 1, ROWS - (y - y0)
            if (x, y) in block:
                return f"J{r}{c}"
            return f"W{r}" if x < x0 else f"E{r}" if x > x0 + COLS - 1 else f"S{c}" if y < y0 else f"N{c}"

        out, n_u = [], 0
        for v in self.flows:
            rt = v["route"]
            a = next((k for k, r in enumerate(rt) if self.ends(r)[0] in block or self.ends(r)[1] in block), None)
            if a is None:
                continue
            b = a
            while b + 1 < len(rt) and self.ends(rt[b + 1])[0] in block:
                b += 1
            try:
                edges = [self.edge_of[(node(*self.ends(r)[0]), node(*self.ends(r)[1]))] for r in rt[a:b + 1]]
            except KeyError:
                continue
            if any(p == "-" + q or q == "-" + p for p, q in zip(edges, edges[1:])):
                n_u += 1
                continue
            t = v["startTime"] + sum(self.road_len(r) / v["vehicle"]["maxSpeed"] for r in rt[:a]) + DELAY_PER_INT * a
            if t < horizon:
                out.append((t, edges))
        out.sort(key=lambda z: z[0])
        return out, n_u


def write_routes(vehicles, out, x0, y0, scale, k, horizon, hot_rows, hot_factor):
    rng = random.Random(k)
    kept = []
    for t, edges in vehicles:
        hot = any(e.lstrip("-")[0] == "h" and int(e.lstrip("-")[1]) in hot_rows for e in edges)
        p = scale * (hot_factor if hot else 1.0)
        n = int(p) + (rng.random() < p - int(p))
        for j in range(n):                                  # copies: shifted by a few seconds each
            tt = t + (rng.uniform(3.0, 30.0) * j)
            if tt < horizon:
                kept.append((tt, edges))
    kept.sort(key=lambda z: z[0])
    od = ped_od()
    L = ['<?xml version="1.0" encoding="UTF-8"?>', "", "<!-- generated by build_nyc_4x8.py -->",
         f"<!-- source: CoLight New York 28x7, block x={x0}..{x0 + COLS - 1}, y={y0}..{y0 + ROWS - 1}; {len(kept)} vehicles in {horizon:.0f} s "
         f"(scale={scale:.3f}, k={k}, hot rows={sorted(hot_rows)} x{hot_factor}); pedestrians = {PED_RATIO:.2f} x vehicles, even over {len(od)} entries -->",
         "<routes>",
         '    <vType id="ped_wait_hazard" vClass="pedestrian" impatience="0.0" jmIgnoreFoeProb="0.0" jmDriveAfterRedTime="-1"/>']
    ph = PED_RATIO * len(kept) * 3600.0 / horizon / len(od)
    for e in sorted(od):
        L += [f'    <personFlow id="pf_nyc_{e}_to_{od[e]}" type="ped_wait_hazard" begin="0.00" end="{horizon:.2f}" perHour="{ph:.2f}">',
              f'        <personTrip from="{e}" to="{od[e]}"/>', "    </personFlow>"]
    for i, (t, edges) in enumerate(kept):
        L += [f'    <vehicle id="nyc_{i}" depart="{t:.2f}" departLane="best" departSpeed="max">',
              f'        <route edges="{" ".join(edges)}"/>', "    </vehicle>"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write("\n".join(L + ["</routes>"]) + "\n")
    passes = Counter()
    for _, edges in kept:
        for e in edges[:-1] if len(edges) > 1 else edges:
            passes[e] += 1
    return len(kept), kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", action="store_true")
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--horizon", type=float, default=3600.0)
    ap.add_argument("--scale", type=float, default=2.0 / 3.0)
    ap.add_argument("--hot-rows", default="")
    ap.add_argument("--hot-factor", type=float, default=1.0)
    ap.add_argument("--out-dir", default="real_split")
    a = ap.parse_args()
    if a.net:
        build_net()
    if not a.split:
        return
    hot = {int(z) for z in a.hot_rows.split(",") if z}
    src, rows, root = Source(), [], os.path.join(HERE, a.out_dir)
    to_node = {e: b for e, _, b in edge_list()}
    for split, spec in SPLIT.items():
        for x0, y0 in spec["blocks"]:
            veh, n_u = src.clip(x0, y0, a.horizon)
            for k in spec["ks"]:
                name = f"blk_x{x0}_y{y0}_k{k}.rou.xml"
                n, kept = write_routes(veh, os.path.join(root, split, name), x0, y0, a.scale, k, a.horizon, hot, a.hot_factor)
                rows.append({"omega_id": len(rows), "split": split, "x0": x0, "y0": y0, "k": k, "sumo_seed": k,
                             "n_vehicles": n, "active_entries": len({e[0] for _, e in kept}), "route_file": f"{split}/{name}"})
            cnt = Counter(to_node[e] for _, ed in kept for e in ed if to_node[e].startswith("J"))
            print(f"{split:5s} block x0={x0} y0={y0:2d}: {len(veh)} before thinning, {n} in last file, {n_u} U-turns dropped; vehicles per intersection (rows 1-8 north to south):")
            for r in range(1, ROWS + 1):
                print("     " + " ".join(f"{cnt[f'J{r}{c}']:5d}" for c in range(1, COLS + 1)))
    with open(os.path.join(root, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("manifest:", os.path.join(root, "manifest.csv"), len(rows), "files")


if __name__ == "__main__":
    main()
