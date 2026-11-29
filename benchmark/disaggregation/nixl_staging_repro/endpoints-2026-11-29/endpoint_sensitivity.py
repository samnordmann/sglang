"""Secondary analysis. Keep entire waves whose requests match both direct controls in every arm."""
import argparse
import json
from pathlib import Path
from statistics import median


def quantile(values, p):
    data = sorted(values)
    pos = p * (len(data)-1)
    i = int(pos)
    return (1 - (pos-i)) * data[i] + (pos-i) * data[min(len(data)-1, i+1)]


def inspect(analysis):
    cell = analysis["source"]["cases"]["L2048-D4"]
    arms = cell["runs"]
    bad = {room for comparisons in cell["comparisons"].values()
           for differing_rooms in comparisons.values() for room in differing_rooms}
    records = {name: {r["room"]: r for r in arm["measurements"]} for name, arm in arms.items()}
    baseline = next(iter(records.values()))
    # Room IDs encode the planned wave. The four requests occupy its final digits 0..3.
    waves = {room - room % 10 for room in baseline}
    valid = sorted(w for w in waves if not any(w+i in bad for i in range(4)))
    if len(waves) != 24 or any(set(baseline) != set(rows) for rows in records.values()):
        raise ValueError("Incomplete 24-by-4 measurement cohort")
    keep = [w+i for w in valid for i in range(4)]
    result = dict(primary_cell_qualified=cell["qualified"], retained_waves=len(valid),
                  planned_waves=len(waves), retained_requests=len(keep), orders=[])
    if not keep:
        return result
    for names in analysis["source"]["plan"]["orders"]:
        b = next(n for n in names if n.endswith("-baseline"))
        p = next(n for n in names if n.endswith("-patched"))
        base, patch = records[b], records[p]
        row = {"arm_order": names}
        for key, rows in (("main", base), ("patch", patch)):
            row[key + "_p50_ms"] = [median(rows[r]["ready_to_decode_us"][i] for r in keep)/1000 for i in (0,1)]
            row[key + "_p95_ms"] = [quantile([rows[r]["ready_to_decode_us"][i] for r in keep], .95)/1000 for i in (0,1)]
        row["paired_p50_ms"] = [
            median(patch[r]["ready_to_decode_us"][i] - base[r]["ready_to_decode_us"][1-i] for r in keep)/1000
            for i in (0,1)]
        result["orders"].append(row)
    return result


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("analysis", type=Path)
    args.add_argument("--out", required=True, type=Path)
    parsed = args.parse_args()
    parsed.out.write_text(json.dumps(inspect(json.loads(parsed.analysis.read_text())), indent=2) + "\n")
