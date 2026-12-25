"""Prepare leak-resistant data from the existing non-destructive cleaning outputs."""
import csv, json, random, hashlib, shutil, argparse, math
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image

CLASSES = ["helmet", "no_helmet"]
SPLITS = ["train", "val", "test"]
SEED = 20261207

def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def csv_out(path, data):
    if not data: raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader(); w.writerows(data)

def json_out(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def key(r): return (r["source"], r["image"])

def groups(records, threshold=5):
    """Exact SHA/pixel groups plus pHash AND dHash Hamming distance <= threshold.
    Pigeonhole bands of pHash guarantee candidates within threshold are examined.
    Transitive groups are kept together; nothing is deleted.
    """
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)] = min(a,b)
    exact = {}
    buckets = defaultdict(list)
    hashes = [(int(r["phash"],16),int(r["dhash"],16)) for r in records]
    pairs = 0
    for i,r in enumerate(records):
        for field in ("sha256","pixel_hash"):
            v = (field,r[field])
            if v in exact: union(i,exact[v])
            else: exact[v]=i
        p,d = hashes[i]; seen=set()
        for band in range(threshold+1):
            lo=64*band//(threshold+1); hi=64*(band+1)//(threshold+1)
            k=(band,(p>>lo)&((1<<(hi-lo))-1))
            for j in buckets[k]:
                if j in seen: continue
                seen.add(j); q,e=hashes[j]
                if (p^q).bit_count()<=threshold and (d^e).bit_count()<=threshold:
                    union(i,j); pairs+=1
            buckets[k].append(i)
    result=defaultdict(list)
    for i,r in enumerate(records): result[find(i)].append(r)
    return list(result.values()),pairs

def read_boxes(xml,w,h):
    root=ET.parse(xml).getroot(); out=[]
    for o in root.findall("object"):
        c=o.findtext("name")
        if c not in CLASSES: continue
        b=o.find("bndbox")
        x1,y1,x2,y2=[float(b.findtext(k)) for k in ("xmin","ymin","xmax","ymax")]
        # Existing cleaned VOC coordinates retained as supplied; clamp to image.
        x1=max(0,min(w,x1)); x2=max(0,min(w,x2))
        y1=max(0,min(h,y1)); y2=max(0,min(h,y2))
        if x2>x1 and y2>y1: out.append((CLASSES.index(c),x1,y1,x2,y2))
    return out

def partition(components):
    rng=random.Random(SEED); rng.shuffle(components)
    components.sort(key=len,reverse=True)
    total=[sum(len(g) for g in components),0,0]
    group_stats=[]
    for g in components:
        cc=Counter(c for r in g for c,*_ in r["boxes"])
        v=[len(g),cc[0],cc[1]]; group_stats.append(v)
        total[1]+=cc[0]; total[2]+=cc[1]
    targets={s:[x*f for x in total] for s,f in zip(SPLITS,[.7,.15,.15])}
    actual={s:[0,0,0] for s in SPLITS}
    assignment=[]
    for g,v in zip(components,group_stats):
        # Minimize increase in normalized squared error vs target.
        def cost(s):
            return sum(((actual[s][i]+v[i]-targets[s][i])**2-(actual[s][i]-targets[s][i])**2)/max(total[i],1)**2 for i in range(3))
        s=min(SPLITS,key=cost)
        actual[s]=[a+b for a,b in zip(actual[s],v)]
        gid=hashlib.sha256("|".join(sorted(r["source"]+"/"+r["image"] for r in g)).encode()).hexdigest()[:16]
        assignment.extend((r,s,gid) for r in g)
    for s in SPLITS:
        if min(actual[s])<=0: raise RuntimeError(f"Partition has missing classes: {actual}")
    return assignment,actual

def prepare(root, threshold=5, crop_size=160):
    root=Path(root).resolve(); out=root/"data"/"safesite_v2"
    inventory=rows(root/"results"/"cleaning"/"clean_manifest.csv")
    # Require images to exist, validate cleaned coordinates and compute class counts.
    records=[]
    for r in inventory:
        base=root/"data"/"cleaned"/r["source"]/"VOC2028"
        img=base/"JPEGImages"/r["image"]; xml=base/"Annotations"/(img.stem+".xml")
        if not img.is_file() or not xml.is_file(): raise FileNotFoundError(img if not img.is_file() else xml)
        with Image.open(img) as im: w,h=im.size
        r.update(img=img,boxes=read_boxes(xml,w,h),w=w,h=h)
        if r["boxes"]: records.append(r)
    if len({key(r) for r in records})!=len(records): raise ValueError("Duplicate source/image keys")
    components,pairs=groups(records,threshold)
    assigned,counts=partition(components)
    print("Grouped split:",counts,"near-duplicate pairs:",pairs,flush=True)
    image_rows=[]; crop_rows=[]
    for i,(r,s,gid) in enumerate(assigned):
        stem=r["source"]+"_"+Path(r["image"]).stem
        image=out/"images"/s/(stem+".jpg"); label=out/"labels"/s/(stem+".txt")
        image.parent.mkdir(parents=True,exist_ok=True); label.parent.mkdir(parents=True,exist_ok=True)
        # YOLO reads ordinary files; no symlink privileges required on Windows.
        shutil.copyfile(r["img"],image)
        txt=[]; w,h=r["w"],r["h"]
        with Image.open(r["img"]) as im0:
            im=im0.convert("RGB")
            for j,(c,x1,y1,x2,y2) in enumerate(r["boxes"]):
                txt.append(f"{c} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
                crop=out/"crops"/s/CLASSES[c]/f"{stem}_{j}.jpg"
                crop.parent.mkdir(parents=True,exist_ok=True)
                patch=im.crop((int(x1),int(y1),min(w,max(int(x1)+1,math.ceil(x2))),min(h,max(int(y1)+1,math.ceil(y2)))))
                patch.thumbnail((crop_size,crop_size),Image.Resampling.LANCZOS)
                canvas=Image.new("RGB",(crop_size,crop_size),(114,114,114)); canvas.paste(patch,((crop_size-patch.width)//2,(crop_size-patch.height)//2))
                canvas.save(crop,quality=90)
                crop_rows.append(dict(path=crop.relative_to(root).as_posix(),label=c,split=s,group=gid,image=stem))
        label.write_text("\n".join(txt)+"\n",encoding="utf-8")
        image_rows.append(dict(path=image.relative_to(root).as_posix(),label_path=label.relative_to(root).as_posix(),split=s,group=gid,source=r["source"],image=r["image"],width=w,height=h))
        if (i+1)%500==0: print(f"Prepared {i+1}/{len(assigned)} images",flush=True)
    csv_out(out/"images.csv",image_rows); csv_out(out/"crops.csv",crop_rows)
    # Ultralytics can use explicit image lists (not directory globs, avoiding stale files).
    for s in SPLITS:
        (out/f"{s}.txt").write_text("\n".join((root/r["path"]).as_posix() for r in image_rows if r["split"]==s)+"\n",encoding="utf-8")
    (out/"dataset.yaml").write_text("path: "+json.dumps(out.as_posix())+"\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames: {0: helmet, 1: no_helmet}\n",encoding="utf-8")
    group_splits=defaultdict(set)
    for r in image_rows: group_splits[r["group"]].add(r["split"])
    assert all(len(v)==1 for v in group_splits.values())
    summary=dict(images=len(image_rows),crops=len(crop_rows),counts={s:dict(images=v[0],helmet=v[1],no_helmet=v[2]) for s,v in counts.items()},groups=len(components),largest_group=max(map(len,components)),near_pairs=pairs,threshold=threshold,seed=SEED,zero_group_leakage=True,raw_modified=False)
    json_out(out/"summary.json",summary); print(summary,flush=True)
    return summary

def smoke_groups(records):
    """Split only the validation groups into two disjoint diagnostic pools."""
    ids=sorted({r["group"] for r in records if r["split"]=="val"})
    random.Random(SEED).shuffle(ids)
    if len(ids)<2: raise ValueError("Need at least two validation groups for smoke mode")
    mid=len(ids)//2
    return set(ids[:mid]),set(ids[mid:])

def select_training(records,max_per_class=6000,seed=SEED):
    rng=random.Random(seed); selected=[]
    for c in (0,1):
        items=[r for r in records if r["split"]=="train" and int(r["label"])==c]
        rng.shuffle(items); selected.extend(items[:max_per_class])
    rng.shuffle(selected); return selected

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--root",default="."); p.add_argument("--threshold",type=int,default=5); a=p.parse_args()
    if not 0<=a.threshold<=10: p.error("threshold must be 0..10")
    prepare(a.root,a.threshold)
