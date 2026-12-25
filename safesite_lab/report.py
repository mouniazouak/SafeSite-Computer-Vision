"""Generate measured tables, charts and a reproducible Markdown report."""
import argparse,json,csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import json_out

def load(p): return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
def chart(path,labels,series,title,ylabel):
    fig,ax=plt.subplots(figsize=(max(7,len(labels)*.65),4.5))
    import numpy as np
    x=np.arange(len(labels)); width=.8/len(series)
    for i,(name,values) in enumerate(series.items()): ax.bar(x+(i-(len(series)-1)/2)*width,values,width,label=name)
    ax.set_xticks(x,labels,rotation=35,ha="right"); ax.set_title(title); ax.set_ylabel(ylabel); ax.set_ylim(0,1); ax.legend(); fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)
def report(root,mode):
    root=Path(root).resolve(); base=root/"results"/"safesite_v2"; out=base/"report"/mode; out.mkdir(parents=True,exist_ok=True)
    lines=["# SafeSite — étude expérimentale","",f"Mode : **{mode}**. Les résultats quick servent exclusivement au test technique, pas aux conclusions scientifiques.","","## Préparation"]
    s=load(root/"data"/"safesite_v2"/"summary.json")
    if s:
        lines += [f"- {s['images']} images, {s['crops']} objets, {s['groups']} groupes; plus grand groupe : {s['largest_group']}.",f"- {s['near_pairs']} paires de proximité (pHash et dHash, seuil {s['threshold']}). Aucun groupe ne traverse les partitions.","","| Partition | Images | Casque | Sans casque |","|---|---:|---:|---:|"]
        for k,v in s["counts"].items(): lines.append(f"| {k} | {v['images']} | {v['helmet']} | {v['no_helmet']} |")
    else: lines.append("Préparation non exécutée.")
    for kind,title,keys in [("classification","Classification des régions annotées",["macro_f1","balanced_accuracy","recall_no_helmet","pr_auc"]),("detection","Détection d'objets",["map50","map50_95","ap50_no_helmet"])]:
        d=load(base/kind/mode/"comparison.json"); lines += ["",f"## {title}"]
        if not d: lines.append("Aucun résultat mesuré disponible."); continue
        lines += [f"Modèle sélectionné sur validation, avant test : **{d['selected']}**.","","| Modèle | "+" | ".join(keys)+" | Temps (s) |","|---|"+"---:|"*(len(keys)+1)]
        labels=[]; series={k:[] for k in keys}
        flat=[]
        for m in d["models"]:
            labels.append(m["name"]); t=m["test"]; v={k:t.get(k,float("nan")) for k in keys}
            lines.append("| "+m["name"]+" | "+" | ".join(f"{x:.4f}" for x in v.values())+f" | {m['seconds']:.1f} |")
            for k,x in v.items(): series[k].append(x)
            flat.append(dict(model=m["name"],**v,training_seconds=m["seconds"]))
        with (out/(kind+".csv")).open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
        chart(out/(kind+".png"),labels,series,title,"Score test")
        lines.append(f"![Comparaison]({kind}.png)")
        if d["failed_models"]: lines += ["","Échecs : "+json.dumps(d["failed_models"],ensure_ascii=False)]
        if kind=="detection" and d.get("settings"):
            cfg=d["settings"]
            lines += ["",f"Configuration : résolution YOLO {cfg['imgsz']} px, maximum {cfg['max_det']} détections, backbone gelé : {cfg['backbone_frozen']}."]
            if cfg.get("compact"):
                lines += ["- Couches neuronales sur GPU XPU ; pertes, sélection des régions et opérateurs incompatibles sur CPU. Les temps incluent ces transferts.","- La résolution réduite et le gel du backbone peuvent limiter la précision ; il ne s’agit pas d’un benchmark exclusivement GPU."]
    tune=load(base/"classification"/mode/"cnn_tuning.json")
    if tune:
        lines+=["","## Ablation CNN (validation uniquement)","","| Expérience | Macro-F1 | Accuracy équilibrée |","|---|---:|---:|"]
        for t in tune: lines.append(f"| {t['name']} | {t['validation']['macro_f1']:.4f} | {t['validation']['balanced_accuracy']:.4f} |")
        chart(out/"cnn_ablation.png",[t["name"] for t in tune],{"macro-F1 validation":[t["validation"]["macro_f1"] for t in tune]},"Ablation CNN","Macro-F1")
        lines.append("![Ablation](cnn_ablation.png)")
    robust=load(base/"classification"/mode/"robustness.json")
    if robust:
        lines += ["","## Robustesse du classifieur sélectionné","| Perturbation | Macro-F1 | Rappel sans casque |","|---|---:|---:|"]
        for k,v in robust.items(): lines.append(f"| {k} | {v['macro_f1']:.4f} | {v['recall_no_helmet']:.4f} |")
    lines += ["","## Limites","- Les classes helmet/no_helmet proviennent du mapping des annotations SHWD déjà appliqué; vérifier visuellement leur signification avant utilisation.","- Les duplications perceptuelles ne couvrent pas toutes les scènes dupliquées; splitter par chantier/séquence si métadonnées disponibles.","- La classification utilise des régions déjà localisées (oracle), pas une image complète. Ne pas comparer directement son F1 au mAP des détecteurs.","- Le plafonnement de l'entraînement par classe sacrifie une partie des exemples majoritaires; validation/test full gardent leur distribution naturelle.","- Comparaison exploratoire mono-graine; des répétitions et intervalles de confiance renforceraient la conclusion.","- Aucun usage de surveillance autonome ou décision de sécurité; validation terrain indispensable."]
    (out/"rapport.md").write_text("\n".join(lines)+"\n",encoding="utf-8"); print(out/"rapport.md")
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--root",default="."); p.add_argument("--mode",choices=["quick","full"],default="quick"); a=p.parse_args(); report(a.root,a.mode)
