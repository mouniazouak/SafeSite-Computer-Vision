"""Create a cleaned split manifest without changing the frozen raw split."""
from __future__ import annotations
import csv, json
from collections import Counter
from pathlib import Path

def main(project: Path = Path(__file__).resolve().parents[1]):
    clean = list(csv.DictReader((project/"results"/"cleaning"/"clean_manifest.csv").open(encoding="utf-8")))
    frozen = {r["image"]: r for r in csv.DictReader((project/"data"/"splits"/"manifest.csv").open(encoding="utf-8"))}
    rows=[]
    for r in clean:
        old=frozen.get(r["image"])
        if not old: continue
        rows.append({"source":r["source"],"image":r["image"],"split":old["split"],"sha256":r["sha256"],"split_origin":"frozen_shwd"})
    rows.sort(key=lambda x:(x["split"],x["source"],x["image"]))
    out=project/"data"/"splits"/"clean_manifest.csv"
    with out.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary={"frozen_manifest_preserved":True,"rows":len(rows),"counts":dict(Counter(r["split"] for r in rows)),"source_counts":dict(Counter(r["source"] for r in rows)),"raw_data_modified":False}
    (project/"results"/"cleaning"/"split_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary))

if __name__=="__main__": main()
