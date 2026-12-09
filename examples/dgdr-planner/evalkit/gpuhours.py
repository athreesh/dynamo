"""Integrate GPUs held (worker Pods, any phase, from monitor.sh TSV) over time. Usage: gpuhours.py TSV [END_UTC]"""
import csv, sys, datetime as dt

p = lambda s: dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
rows = [
    r for r in csv.DictReader(open(sys.argv[1]), delimiter="\t") if r["utc"] != "utc"
]
end = p(sys.argv[2]) if len(sys.argv) > 2 else dt.datetime.utcnow()
tot = 0.0
peak = 0
for a, b in zip(rows, rows[1:] + [None]):
    t1 = p(b["utc"]) if b else end
    g = int(float(a["gpus"]))
    peak = max(peak, g)
    tot += g * (t1 - p(a["utc"])).total_seconds() / 3600
print(
    f"{tot:.2f} GPU-h, peak {peak} GPUs, {rows[0]['utc']} .. {end:%Y-%m-%dT%H:%M:%SZ}"
)
