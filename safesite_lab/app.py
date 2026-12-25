"""Streamlit demonstration for local use, no upload to an external service."""
from pathlib import Path
import json
import streamlit as st
from PIL import Image,ImageDraw
import torch
from .data import CLASSES

def main():
    st.set_page_config(page_title="SafeSite | Inspection visuelle",page_icon="🦺",layout="wide")
    st.title("SafeSite — Inspection visuelle")
    st.caption("Prototype académique • Détection de casques • Ne remplace pas un contrôle humain")
    root=Path.cwd(); mode=st.sidebar.selectbox("Résultats",["full","quick"])
    base=root/"results"/"safesite_v2"; d=base/"detection"/mode
    report=base/"report"/mode
    tab1,tab2=st.tabs(["Analyser une image","Résultats des expériences"])
    with tab1:
        p=d/"comparison.json"
        if not p.exists():
            st.info("Aucun détecteur évalué. Exécuter d'abord run_safesite.ps1.")
            return_if_no_model=True
        else: return_if_no_model=False
        if not return_if_no_model:
            payload=json.loads(p.read_text()); models={x["name"]:x for x in payload["models"]}
            name=st.selectbox("Détecteur",list(models),index=list(models).index(payload["selected"]))
            threshold=st.slider("Seuil de confiance",.05,.95,.25,.05)
            f=st.file_uploader("Image JPG ou PNG",type=["jpg","jpeg","png"])
            if f:
                im=Image.open(f).convert("RGB"); im.thumbnail((1600,1600))
                ck=d/models[name]["checkpoint"]
                @st.cache_resource
                def load_model(name,path,compact=False):
                    if name=="yolov8n":
                        from ultralytics import YOLO
                        return YOLO(path)
                    from .detect import model_rcnn
                    m=model_rcnn(False,compact); m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)); return m.eval()
                compact=False
                if (d/"comparison.json").exists():
                    compact=json.loads((d/"comparison.json").read_text(encoding="utf-8")).get("settings",{}).get("compact",False)
                m=load_model(name,str(ck),compact)
                if name=="yolov8n":
                    o=m.predict(im,imgsz=224 if compact else 320,conf=threshold,device="cpu",max_det=300 if compact else 100,verbose=False)[0]
                    preds=[(int(c),float(s),b.tolist()) for c,s,b in zip(o.boxes.cls.cpu(),o.boxes.conf.cpu(),o.boxes.xyxy.cpu())]
                else:
                    from torchvision.transforms.functional import to_tensor
                    with torch.inference_mode(): o=m([to_tensor(im)])[0]
                    preds=[(int(c)-1,float(s),b.tolist()) for c,s,b in zip(o["labels"],o["scores"],o["boxes"]) if float(s)>=threshold]
                c=im.copy(); draw=ImageDraw.Draw(c)
                for label,score,b in preds:
                    color="#13965f" if label==0 else "#dc3030"; draw.rectangle(b,outline=color,width=3); draw.text((b[0],max(0,b[1]-14)),f"{CLASSES[label]} {score:.0%}",fill=color,stroke_width=1,stroke_fill="white")
                a,b=st.columns(2); a.image(im,caption="Image originale",use_container_width=True); b.image(c,caption="Prédictions",use_container_width=True)
                a,b,c=st.columns(3); a.metric("Casques détectés",sum(x[0]==0 for x in preds)); b.metric("Sans casque détectés",sum(x[0]==1 for x in preds)); c.metric("Total détecté",len(preds))
                st.warning("Une absence de détection ne prouve pas l'absence de danger.")
    with tab2:
        for kind in ["classification","detection"]:
            p=base/kind/mode/"comparison.json"
            if p.exists():
                st.subheader(kind.capitalize()); data=json.loads(p.read_text()); st.write("Sélection (validation) :",data["selected"]); st.dataframe([{"model":m["name"],**{k:v for k,v in m["test"].items() if isinstance(v,(int,float))}} for m in data["models"]])
                if data["failed_models"]: st.warning(str(data["failed_models"]))
            else: st.info(f"{kind}: aucune mesure disponible.")
        if (report/"rapport.md").exists(): st.download_button("Télécharger le rapport généré",(report/"rapport.md").read_bytes(),"rapport.md")
        for filename in ["classification.png","detection.png","cnn_ablation.png"]:
            if (report/filename).exists(): st.image(str(report/filename))
