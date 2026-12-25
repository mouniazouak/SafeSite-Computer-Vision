"""Find genuine high-confidence crop classification failures in a fixed test sample."""
from pathlib import Path
import csv, json, random
import torch
from PIL import Image
from torch.utils.data import DataLoader
from .classify import Crops, make_model, device
from .data import rows, CLASSES, SEED

def run(root=Path.cwd(), per_class=400):
    root=Path(root)
    base=root/"results/safesite_v2/classification/full"
    result=json.loads((base/"comparison.json").read_text(encoding="utf-8"))
    name=result["selected"]
    chosen=next(m for m in result["models"] if m["name"]==name)
    ck=torch.load(base/chosen["checkpoint"],map_location="cpu",weights_only=True)
    dev=device("auto")
    m=make_model(ck["config"],False).to(dev)
    m.load_state_dict(ck["state"]); m.eval()
    all_rows=rows(base/"test_examples.csv")
    rng=random.Random(SEED)
    sample=[]
    for label in (0,1):
        pool=[r for r in all_rows if int(r["label"])==label]
        sample.extend(rng.sample(pool,min(per_class,len(pool))))
    probabilities=[]
    with torch.inference_mode():
        for x,_ in DataLoader(Crops(root,sample),batch_size=16,num_workers=0):
            probabilities.extend(m(x.to(dev)).softmax(1).cpu().tolist())
    errors=[]
    local=root/"results/safesite_v2/error_analysis"; local.mkdir(parents=True,exist_ok=True)
    dest=root/"reports/final/error_analysis"
    for label in (0,1):
        wrong=[(p[1-label],r,p) for r,p in zip(sample,probabilities) if int(r["label"])==label and p[1-label]>p[label]]
        for i,(score,r,p) in enumerate(sorted(wrong,key=lambda x:-x[0])[:3],1):
            eid=f"cnn-{label}-{i}"
            errors.append(dict(id=eid,crop=Path(r["path"]).name,true_class=CLASSES[label],predicted_class=CLASSES[1-label],confidence=score,cause="fausse_alerte" if label==0 else "risque_non_detecte"))
            with Image.open(root/r["path"]) as im: im.convert("RGB").save(local/(eid+".jpg"))
    with (dest/"cnn_examples.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["id","crop","true_class","predicted_class","confidence","cause"]);w.writeheader();w.writerows(errors)
    lines=["# Exemples d'erreurs de classification", "",
           f"Modèle : {name}. Échantillon déterministe de {len(sample)} régions du jeu de test ({per_class} par classe), sans réentraînement. Les exemples sont les trois erreurs les plus confiantes trouvées par classe dans cet échantillon ; ce n'est pas un estimateur de fréquence.", "",
           "| ID | Région annotée | Classe vraie | Classe prédite | Confiance | Type d'échec |",
           "|---|---|---|---|---:|---|"]
    for e in errors:
        lines.append(f"| {e['id']} | {e['crop']} | {e['true_class']} | {e['predicted_class']} | {e['confidence']:.2%} | {e['cause']} |")
    lines.extend(["", "Les scores softmax ne sont pas des probabilités calibrées. Les fichiers images correspondants sont conservés localement (results/safesite_v2/error_analysis/) ; aucune image brute n'est publiée sur GitHub. Les conditions physiques sont des hypothèses à vérifier, pas des causes prouvées par le score."])
    (dest/"cnn_examples.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Sample:",len(sample),"examples:",len(errors),"device:",dev)
if __name__=="__main__": run()
