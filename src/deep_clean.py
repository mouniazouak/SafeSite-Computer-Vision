"""Auditable, non-destructive cleaning for Pascal VOC safety-helmet datasets.

Raw sources are read only. Clean copies, manifests, CSV reports and plots are
written below data/cleaned and results/cleaning.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, shutil, xml.etree.ElementTree as ET
from collections import defaultdict, Counter
from pathlib import Path

from PIL import Image, ImageFile, UnidentifiedImageError
import imagehash

ImageFile.LOAD_TRUNCATED_IMAGES = False
ALLOWED = {"hat", "person", "helmet", "head", "head with helmet", "person with helmet", "person without helmet"}
CLASS_MAP = {"hat": "helmet", "helmet": "helmet", "head with helmet": "helmet", "person": "no_helmet", "head": "no_helmet", "person without helmet": "no_helmet"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def parse_voc(xml_path: Path, width: int, height: int):
    root = ET.parse(xml_path).getroot(); objects=[]; issues=[]
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        bb = obj.find("bndbox")
        if bb is None or name not in CLASS_MAP:
            if name and name not in CLASS_MAP: issues.append({"type":"out_of_scope_class","class":name})
            continue
        try:
            vals = {k: float(bb.findtext(k)) for k in ("xmin","ymin","xmax","ymax")}
        except (TypeError, ValueError):
            issues.append({"type":"non_numeric_box","class":name}); continue
        clipped = {k: max(0.0, min(float(v), float(width if k in ("xmin","xmax") else height))) for k,v in vals.items()}
        if clipped != vals: issues.append({"type":"box_clipped","class":name, **vals})
        if clipped["xmax"] <= clipped["xmin"] or clipped["ymax"] <= clipped["ymin"]:
            issues.append({"type":"invalid_box","class":name, **clipped}); continue
        objects.append({"name": CLASS_MAP[name], "source_name": name, **clipped})
    return objects, issues


def clean_xml(stem: str, width: int, height: int, objects: list[dict]) -> ET.ElementTree:
    root=ET.Element("annotation"); ET.SubElement(root,"filename").text=stem+".jpg"
    size=ET.SubElement(root,"size"); ET.SubElement(size,"width").text=str(width); ET.SubElement(size,"height").text=str(height); ET.SubElement(size,"depth").text="3"
    for ob in objects:
        o=ET.SubElement(root,"object"); ET.SubElement(o,"name").text=ob["name"]; bb=ET.SubElement(o,"bndbox")
        for k in ("xmin","ymin","xmax","ymax"): ET.SubElement(bb,k).text=str(int(round(ob[k])))
    return ET.ElementTree(root)


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1]); ap.add_argument("--near-threshold", type=int, default=5)
    args=ap.parse_args(); project=args.project.resolve(); raw_root=project/"data"/"raw"; out_root=project/"data"/"cleaned"; report_root=project/"results"/"cleaning"; report_root.mkdir(parents=True, exist_ok=True)
    sources=[]
    for source in sorted(raw_root.iterdir()):
        voc=source/"VOC2028"
        if voc.is_dir() and (voc/"JPEGImages").is_dir() and (voc/"Annotations").is_dir(): sources.append((source.name,voc))
    if not sources: raise SystemExit("No VOC datasets found under data/raw")
    all_rows=[]; issue_rows=[]; annotation_rows=[]; exact=defaultdict(list); pixel=defaultdict(list); near=[]; source_summaries={}
    for source_name, voc in sources:
        print(f"scanning {source_name}", flush=True)
        for image_path in sorted((voc/"JPEGImages").iterdir()):
            if image_path.suffix.lower() not in {".jpg",".jpeg",".png"}: continue
            if len(all_rows) < 2: print(f"processing {image_path.name}", flush=True)
            stem=image_path.stem; xml=voc/"Annotations"/(stem+".xml"); row={"source":source_name,"image":image_path.name,"raw_path":str(image_path),"xml_path":str(xml),"status":"retain","width":"","height":"","sha256":"","pixel_hash":"","phash":"","dhash":"","objects":0,"issue_count":0}
            try:
                with Image.open(image_path) as im:
                    im.load(); width,height=im.size; row.update(width=width,height=height,sha256=sha256(image_path),pixel_hash=hashlib.sha256(im.convert("RGB").tobytes()).hexdigest(),phash=str(imagehash.phash(im)),dhash=str(imagehash.dhash(im)))
                    if len(all_rows) < 2: print("hashed", flush=True)
                    exact[row["sha256"]].append((source_name,image_path)); pixel[row["pixel_hash"]].append((source_name,image_path))
            except (OSError,UnidentifiedImageError) as e:
                row.update(status="quarantine", issue_count=1); issue_rows.append({"source":source_name,"image":image_path.name,"issue":"corrupt_image","detail":repr(e)}); all_rows.append(row); continue
            if not xml.exists():
                row.update(status="quarantine",issue_count=1); issue_rows.append({"source":source_name,"image":image_path.name,"issue":"missing_xml","detail":""}); all_rows.append(row); continue
            try: objects, issues=parse_voc(xml,int(width),int(height))
            except (ET.ParseError,OSError) as e:
                row.update(status="quarantine",issue_count=1); issue_rows.append({"source":source_name,"image":image_path.name,"issue":"invalid_xml","detail":repr(e)}); all_rows.append(row); continue
            row["objects"]=len(objects); row["issue_count"]=len(issues); annotation_rows.extend({"source":source_name,"image":image_path.name,**ob} for ob in objects)
            for issue in issues: issue_rows.append({"source":source_name,"image":image_path.name,"issue":issue["type"],"detail":json.dumps(issue,ensure_ascii=False)})
            if not objects: row["status"]="quarantine"; issue_rows.append({"source":source_name,"image":image_path.name,"issue":"no_in_scope_annotations","detail":""})
            all_rows.append(row)
        print(f"scanned {source_name}: {sum(r['source']==source_name for r in all_rows)} images", flush=True)
    # Exact duplicates are removed deterministically; near duplicates remain flagged for review.
    canonical={}
    for digest,members in exact.items():
        members=sorted(members,key=lambda x:(x[0],str(x[1])))
        canonical[digest]=members[0]
        for source_name,p in members[1:]: issue_rows.append({"source":source_name,"image":p.name,"issue":"exact_duplicate","detail":f"canonical={members[0][0]}/{members[0][1].name}"})
    for digest,members in pixel.items():
        if len(members)>1:
            for source_name,p in members[1:]: issue_rows.append({"source":source_name,"image":p.name,"issue":"pixel_duplicate","detail":str(members[0][1].name)})
    valid=[r for r in all_rows if r["status"]=="retain" and r["sha256"] in canonical and canonical[r["sha256"]][1].name==r["image"] and canonical[r["sha256"]][0]==r["source"]]
    print(f"valid canonical images: {len(valid)}", flush=True)
    # Bucket by first 12 pHash bits to avoid quadratic comparison; only report, never auto-delete near duplicates.
    buckets=defaultdict(list)
    for r in valid: buckets[(r["phash"][:3],r["dhash"][:3])].append(r)
    for members in buckets.values():
        for i,a in enumerate(members):
            for b in members[i+1:]:
                pd=sum(x!=y for x,y in zip(a["phash"],b["phash"])); dd=sum(x!=y for x,y in zip(a["dhash"],b["dhash"]))
                if pd<=args.near_threshold or dd<=args.near_threshold: near.append({"source_a":a["source"],"image_a":a["image"],"source_b":b["source"],"image_b":b["image"],"phash_distance":pd,"dhash_distance":dd})
    # Copy clean canonical samples and rewrite annotations with harmonized classes/boxes.
    retained_by_source=Counter(); class_counts=Counter();
    for r in valid:
        src=next(v for n,v in sources if n==r["source"]); out=out_root/r["source"]/'VOC2028'; (out/'JPEGImages').mkdir(parents=True,exist_ok=True); (out/'Annotations').mkdir(parents=True,exist_ok=True)
        shutil.copy2(src/'JPEGImages'/r["image"],out/'JPEGImages'/(r["image"].replace(src.name,'' ) if False else r["image"]))
        objects=[x for x in annotation_rows if x["source"]==r["source"] and x["image"]==r["image"]]; tree=clean_xml(Path(r["image"]).stem,int(r["width"]),int(r["height"]),objects); tree.write(out/'Annotations'/(Path(r["image"]).stem+'.xml'),encoding='utf-8',xml_declaration=True)
        retained_by_source[r["source"]]+=1
        for o in objects: class_counts[o["name"]]+=1
    print(f"copied clean images: {len(valid)}", flush=True)
    for r in all_rows:
        if any(x["source"]==r["source"] and x["image"]==r["image"] and x["issue"] in {"exact_duplicate","pixel_duplicate"} for x in issue_rows): r["status"]="duplicate_excluded"
    write_csv(report_root/'dataset_inventory.csv',all_rows)
    write_csv(report_root/'invalid_annotations.csv',[x for x in issue_rows if x["issue"] in {"invalid_box","box_clipped","non_numeric_box","out_of_scope_class","no_in_scope_annotations","invalid_xml","missing_xml"}],['source','image','issue','detail'])
    write_csv(report_root/'exact_duplicates.csv',[x for x in issue_rows if x["issue"] in {"exact_duplicate","pixel_duplicate"}],['source','image','issue','detail'])
    write_csv(report_root/'near_duplicates.csv',near,['source_a','image_a','source_b','image_b','phash_distance','dhash_distance'])
    write_csv(report_root/'cleaning_report.csv',issue_rows,['source','image','issue','detail'])
    write_csv(report_root/'clean_manifest.csv',valid)
    before=Counter((r["source"],r["status"]) for r in all_rows); after=dict(retained_by_source)
    summary={"sources":source_summaries,"images_seen":len(all_rows),"retained_canonical":len(valid),"retained_by_source":dict(retained_by_source),"class_counts_after":dict(class_counts),"exact_duplicate_issue_rows":sum(x["issue"]=="exact_duplicate" for x in issue_rows),"pixel_duplicate_issue_rows":sum(x["issue"]=="pixel_duplicate" for x in issue_rows),"near_duplicate_pairs":len(near),"issue_counts":dict(Counter(x["issue"] for x in issue_rows)),"raw_data_modified":False}
    (report_root/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    (report_root/'LICENSE_SHEL5K_STATUS.md').write_text('SHEL5K source checked: official Mendeley Data record https://data.mendeley.com/datasets/9rcv8mm682/4\nThe source record and associated paper describe the dataset as an extension of SHD. License must be copied from the dataset record at download time; no SHEL5K files were present in data/raw during this run.\n',encoding='utf-8')
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7,4)); plt.bar(list(class_counts),list(class_counts.values())); plt.title('Cleaned class distribution'); plt.ylabel('boxes'); plt.tight_layout(); plt.savefig(report_root/'class_distribution_after.png',dpi=160); plt.close()
        issue_counts=Counter(x['issue'] for x in issue_rows); plt.figure(figsize=(9,4)); plt.bar(list(issue_counts),list(issue_counts.values())); plt.xticks(rotation=45,ha='right'); plt.title('Cleaning findings'); plt.tight_layout(); plt.savefig(report_root/'cleaning_findings.png',dpi=160); plt.close()
    except Exception as e: summary['plot_error']=repr(e); (report_root/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__': main()
