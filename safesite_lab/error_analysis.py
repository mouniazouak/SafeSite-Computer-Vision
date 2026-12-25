"""Post-hoc error audit on saved full test predictions; no training or tuning."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, csv, json
import numpy as np
from .metrics import iou
from .data import rows, CLASSES

MODELS = ("yolov8n", "faster_rcnn")
FP = ("class_confusion", "localization", "class_and_localization", "duplicate", "background")
FN = ("below_threshold", "overlap_without_tp", "missed")
NAMES = {
    "class_confusion": "Confusion de classe",
    "localization": "Localisation imprécise",
    "class_and_localization": "Classe et localisation incorrectes",
    "duplicate": "Prédiction redondante",
    "background": "Prédiction sans recouvrement significatif",
    "below_threshold": "Confiance insuffisante",
    "overlap_without_tp": "Recouvrement sans détection correcte",
    "missed": "Objet manqué",
}

def audit_image(gt, predictions, conf=.25, threshold=.5):
    """Greedy confidence-ordered class-aware matching, then error taxonomy.

    Returns prediction-level FP and annotation-level FN separately; they may refer
    to the same object and must not be summed as distinct incidents.
    """
    boxes = np.asarray([b for _, b in gt], float).reshape(-1, 4)
    labels = np.asarray([c for c, _ in gt], int)
    kept = sorted([p for p in predictions if p[1] >= conf], key=lambda p: -p[1])
    matched, events = set(), []
    def event(kind, cause, p=None, j=None, ov=0.):
        return dict(kind=kind, cause=cause, pred_class=None if p is None else CLASSES[p[0]],
                    score=None if p is None else float(p[1]), pred_box=None if p is None else p[2],
                    true_class=None if j is None else CLASSES[gt[j][0]],
                    true_box=None if j is None else gt[j][1], iou=float(ov))
    for p in kept:
        c, _, b = p
        overlaps = iou(b, boxes)
        candidates = [j for j in range(len(gt)) if labels[j] == c and j not in matched and overlaps[j] >= threshold]
        if candidates:
            matched.add(max(candidates, key=lambda j: overlaps[j]))
            continue
        same = [j for j in range(len(gt)) if labels[j] == c and overlaps[j] >= threshold]
        if same:
            j = max(same, key=lambda j: overlaps[j])
            cause = "duplicate"
        elif len(gt) and overlaps.max() >= threshold:
            j = int(overlaps.argmax())
            cause = "class_confusion"
        elif len(gt) and overlaps.max() >= .1:
            j = int(overlaps.argmax())
            cause = "localization" if labels[j] == c else "class_and_localization"
        else:
            j, cause = None, "background"
        events.append(event("FP", cause, p, j, 0 if j is None else overlaps[j]))
    for j, (c, b) in enumerate(gt):
        if j in matched:
            continue
        overlaps = iou(b, [p[2] for p in predictions])
        low = [i for i,p in enumerate(predictions) if p[0] == c and p[1] < conf and overlaps[i] >= threshold]
        active = [i for i,p in enumerate(predictions) if p[1] >= conf and overlaps[i] >= .1]
        if low:
            i, cause = max(low, key=lambda i: predictions[i][1]), "below_threshold"
        elif active:
            i, cause = max(active, key=lambda i: overlaps[i]), "overlap_without_tp"
        else:
            i, cause = None, "missed"
        events.append(event("FN", cause, None if i is None else predictions[i], j, 0 if i is None else overlaps[i]))
    return len(matched), events

def ground_truth(root, r):
    w,h = int(r["width"]), int(r["height"])
    gt=[]
    for line in (root/r["label_path"]).read_text().splitlines():
        c,x,y,bw,bh=map(float,line.split())
        gt.append((int(c), [(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]))
    return gt

def render_examples(root, examples, dest, local):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    for model in MODELS:
        chosen=[x for x in examples if x["model"]==model]
        fig,axes=plt.subplots(2,4,figsize=(14,7))
        for ax,e in zip(axes.flat,chosen):
            ax.set_facecolor("#eef2f6")
            w,h=e["width"],e["height"]
            displayed=[b for b in (e["true_box"],e["pred_box"]) if b is not None]
            x0=min(b[0] for b in displayed); y0=min(b[1] for b in displayed)
            x1=max(b[2] for b in displayed); y1=max(b[3] for b in displayed)
            pad=max(8,.2*max(x1-x0,y1-y0))
            ax.set_xlim(max(0,x0-pad),min(w,x1+pad))
            ax.set_ylim(min(h,y1+pad),max(0,y0-pad)); ax.set_aspect("equal")
            for field, color, label in [("true_box","#16803c","GT"),("pred_box","#dc2626","Pred.")]:
                b=e[field]
                if b is not None:
                    ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor=color,linewidth=2))
            ax.set_title(f"{e['id']} | {e['kind']}\n{NAMES[e['cause']]}",fontsize=9,wrap=True)
            ax.set_xticks([]); ax.set_yticks([])
            # Locally retain authentic annotated images for the presentation.
            im=Image.open(root/e["path"]).convert("RGB")
            from PIL import ImageDraw
            draw=ImageDraw.Draw(im)
            for field,color in [("true_box","#16803c"),("pred_box","#dc2626")]:
                if e[field] is not None: draw.rectangle(e[field],outline=color,width=max(3,int(w/250)))
            im.thumbnail((1200,1200))
            im.save(local/(e["id"]+".jpg"),quality=88)
        for ax in axes.flat[len(chosen):]: ax.axis("off")
        fig.suptitle(f"{model} — exemples réels, zoom sur les boîtes (vert: annotation; rouge: prediction)",fontsize=13)
        fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(dest/(model+"_examples.png"),dpi=150); plt.close(fig)

def main(root,conf=.25):
    root=Path(root).resolve()
    dest=root/"reports/final/error_analysis"; dest.mkdir(parents=True,exist_ok=True)
    local=root/"results/safesite_v2/error_analysis"; local.mkdir(parents=True,exist_ok=True)
    records={r["path"]:r for r in rows(root/"data/safesite_v2/images.csv") if r["split"]=="test"}
    d=root/"results/safesite_v2/detection/full"
    examples=[]; summaries={}
    for model in MODELS:
        pred=json.loads((d/(model+"_test_predictions.json")).read_text(encoding="utf-8"))
        assert set(pred)==set(records), "Prediction and test sets differ"
        counts=Counter(); tp=0; total=0; candidates={}
        for key,r in sorted(records.items()):
            gt=ground_truth(root,r); total+=len(gt)
            n,events=audit_image(gt,pred[key],conf); tp+=n
            for e in events:
                counts[e["cause"]]+=1
                e.update(model=model,path=key,image=r["image"],width=int(r["width"]),height=int(r["height"]))
                # Deterministic illustrative examples, not random prevalence estimates.
                rank=(e["score"] or 0) if e["kind"]=="FP" else (1 if e["true_class"]=="no_helmet" else 0)+e["iou"]
                old=candidates.get(e["cause"])
                if old is None or rank>old[0]: candidates[e["cause"]]=(rank,e)
        for i,cause in enumerate(FP+FN,1):
            if cause in candidates:
                e=candidates[cause][1]; e["id"]=f"{model}-{i:02d}"; examples.append(e)
        fpos=sum(counts[x] for x in FP); fneg=sum(counts[x] for x in FN)
        assert tp+fneg==total
        summaries[model]=dict(images=len(records),annotations=total,tp=tp,fp=fpos,fn=fneg,causes=dict(counts),precision=tp/(tp+fpos),recall=tp/total)
    # Public artifact: evaluation results and annotation geometry, no image pixels.
    fields=["id","model","kind","cause","image","true_class","pred_class","score","iou","true_box","pred_box","width","height"]
    with (dest/"examples.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); writer.writeheader(); writer.writerows(examples)
    (dest/"summary.json").write_text(json.dumps({"confidence_threshold":conf,"iou_threshold":.5,"models":summaries},indent=2),encoding="utf-8")
    render_examples(root,examples,dest,local)
    c=json.loads((root/"results/safesite_v2/classification/full/comparison.json").read_text(encoding="utf-8"))
    selected=next(m for m in c["models"] if m["name"]==c["selected"])
    cm=selected["test"]["confusion_matrix"]
    md=["# 6. Analyse des erreurs — SafeSite","",
        "Analyse post-hoc du test final, sans re-entrainement ni choix de seuil sur le test. Les deux detecteurs sont compares sur les memes 1 130 images.",
        "", "## Classification : CNN optimise", "",
        "| Verite / Prediction | helmet | no_helmet |","|---|---:|---:|",f"| helmet | {cm[0][0]} | {cm[0][1]} |",f"| no_helmet | {cm[1][0]} | {cm[1][1]} |","",
        f"- {cm[0][1]} regions avec casque predites sans casque : fausses alertes.",
        f"- {cm[1][0]} regions sans casque predites avec casque : erreurs critiques de non-detection du risque.",
        "- [Exemples réels d’erreurs du CNN](cnn_examples.md) (échantillon déterministe).",
        "- Hypotheses a verifier visuellement : petite taille, occultation, motifs similaires au casque, eclairage. La matrice seule ne prouve pas ces causes.",
        "", "## Detection : protocole et resultats", "",
        f"Seuil de confiance fixe {conf:.2f} (valeur par defaut de la demo), IoU >= 0.50, appariement un-a-un de meme classe par score decroissant.",
        "Les FP et FN sont comptes separement ; une meme erreur peut engendrer un FP et un FN. Cette analyse a seuil fixe ne remplace pas le mAP.",
        "", "| Indicateur | YOLOv8n | Faster R-CNN |","|---|---:|---:|"]
    for k in ("annotations","tp","fp","fn","precision","recall"):
        vals=[summaries[m][k] for m in MODELS]
        fmt=lambda x:f"{x:.2%}" if isinstance(x,float) else str(x)
        md.append(f"| {k} | {fmt(vals[0])} | {fmt(vals[1])} |")
    md+=["","### Causes operationnelles", "", "| Type | Cause | YOLOv8n | Faster R-CNN |","|---|---|---:|---:|"]
    for cause in FP+FN:
        md.append(f"| {'FP' if cause in FP else 'FN'} | {NAMES[cause]} | {summaries[MODELS[0]]['causes'].get(cause,0)} | {summaries[MODELS[1]]['causes'].get(cause,0)} |")
    md+=["","FP : doublon = bon recouvrement et classe, mais annotation deja appariee ; confusion = mauvaise classe et IoU >= .50 ; localisation = meme classe et .10 <= IoU < .50 ; classe et localisation = classe differente et .10 <= IoU < .50 ; fond = aucun recouvrement >= .10.",
         "FN : confiance insuffisante = prediction meme classe a IoU >= .50 sous le seuil ; recouvrement sans TP = prediction active a IoU >= .10 ; objet manque = aucun de ces cas.",
         "", "## Exemples reels par cause", "",
         "Les figures representent les boites des vraies annotations (vert) et predictions (rouge), zoomees autour des zones concernees, sans reproduire les pixels du dataset. Chaque exemple est traceable via le nom original de l'image et les coordonnees dans examples.csv.",
         "Les photos annotees sont generees uniquement sous results/safesite_v2/error_analysis/ (exclu de Git).",""]
    for model in MODELS:
        md += [f"### {model}", f"![Exemples {model}]({model}_examples.png)","","| ID | Cause | Image | Classe vraie | Prediction | Score | IoU |","|---|---|---|---|---|---:|---:|"]
        for e in examples:
            if e["model"]!=model: continue
            s="—" if e["score"] is None else f"{e['score']:.3f}"
            md.append(f"| {e['id']} | {NAMES[e['cause']]} | {e['image']} | {e['true_class'] or '—'} | {e['pred_class'] or '—'} | {s} | {e['iou']:.3f} |")
    md += ["","## Pistes d'amelioration","",
           "- Confusion : verifier le mapping des annotations, assurer une meilleure diversite des casques et des tetes sans casque.",
           "- Localisation et objets manques : tester une resolution plus elevee, un backbone degele et des augmentations adaptees aux petits objets.",
           "- Doublons et confiance : etudier NMS et calibration du seuil sur validation seulement.",
           "- Fausses alertes : ajouter des negatives difficiles ; examiner les cas de fond (une annotation manquante reste possible).",
           "- Les causes sont des categories d'appariement mesurables, pas des causes physiques prouvees. Les exemples sont choisis pour illustrer les categories, non pour estimer la frequence de chaque condition visuelle.",
           "- Prototype academique : les non-detections du risque exigent une vigilance humaine.",""]
    (dest/"README.md").write_text("\n".join(md),encoding="utf-8")
    print(json.dumps(summaries,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--root",default="."); p.add_argument("--conf",type=float,default=.25)
    a=p.parse_args(); main(a.root,a.conf)
