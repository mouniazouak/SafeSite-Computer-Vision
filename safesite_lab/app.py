"""SafeSite: interactive, evidence-led dashboard for the completed academic study."""
from pathlib import Path
import json, csv, time, io
import streamlit as st
import pandas as pd
import altair as alt
from PIL import Image, ImageDraw, ImageFont
from .data import CLASSES

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"results/safesite_v2"
REPORT=ROOT/"reports/final"
ERRORS=REPORT/"error_analysis"
LABELS={"cnn_depth_4":"CNN optimisé","hog_svm":"HOG + SVM","hog_rf":"HOG + Random Forest","resnet18":"ResNet18","mobilenet_v3_small":"MobileNetV3","efficientnet_b0":"EfficientNet-B0","yolov8n":"YOLOv8n","faster_rcnn":"Faster R-CNN"}
TEAL="#007D75"; BLUE="#386B9D"; ORANGE="#E69A43"; RED="#C64343"
PAGES=["Vue d’ensemble","Démo intelligente","Données & préparation","Classification","Optimisation CNN","Détection d’objets","Robustesse","Analyse des erreurs","Rapport & projet"]
CSS="""
<style>
[data-testid="stAppViewContainer"] {background: #f5f7fa}
[data-testid="stMainBlockContainer"] {max-width: 1500px; padding: 2.1rem 2.5rem 3rem;}
[data-testid="stSidebar"] {background:#102C3F;}
[data-testid="stSidebar"] :is(p,span,label,h1,h2,h3) {color:#edf5fa!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:.55rem .25rem;border-radius:9px;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:#23465b}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] small {color:#b9d1df}
[data-testid="stMetric"] {background:white;border:1px solid #dfe6ed;border-radius:15px;padding:17px 18px;min-height:108px;box-shadow:0 3px 10px #12354a08;}
[data-testid="stMetricValue"] {color:#123b48;font-size:2.05rem;line-height:1.25;font-weight:750;}
[data-testid="stMetricLabel"] {font-weight:600;color:#455e6e;}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border-color:#dde6ec!important;border-radius:16px!important;}
div.stButton > button[kind="primary"], div.stDownloadButton > button {border-radius:9px;}
.safe-hero {background:linear-gradient(112deg,#122f45 0%,#154e59 72%,#007d75 135%);color:#fff;padding:32px 34px;border-radius:18px;margin-bottom:22px;box-shadow:0 8px 24px #16374c15;}
.safe-hero h1 {color:#fff!important;font-size:2.15rem;line-height:1.14;margin:10px 0 9px!important;padding:0}
.safe-hero p {color:#e4f0f1!important;font-size:1rem;margin:0;max-width:780px;}
.safe-kicker {font-size:.72rem;text-transform:uppercase;letter-spacing:.13em;font-weight:700;color:#8de9da;}
.safe-label {font-weight:bold;letter-spacing:.1em;color:#007d75;font-size:.77rem;text-transform:uppercase;}
.safe-card {border:1px solid #dce7eb;border-radius:14px;background:white;padding:19px;margin-bottom:8px;min-height:120px;}
.safe-card h3 {margin:0!important;font-size:1.1rem;color:#15384b}
.safe-card p {color:#536b7a;margin:6px 0 0;font-size:.91rem;line-height:1.6}
.safe-logo {background:#0c827c;color:white;font-size:1.56rem;padding:.45rem .64rem;border-radius:12px;margin-right:.5rem;display:inline-block;font-weight:800}
.safe-side {font-size:1.48rem;color:#fff;font-weight:750;letter-spacing:-.04em;margin:8px 0 16px}
.safe-key {display:flex;align-items:center;gap:.4rem;margin:4px 0 10px;color:#345267;font-size:.87rem;font-weight:600}.safe-dot {display:inline-block;width:11px;height:11px;border-radius:50%;}.safe-dot.green {background:#087F55}.safe-dot.red {background:#BE2635}
.safe-foot {font-size:.8rem;color:#667e8c;border-top:1px solid #dce5eb;padding-top:1rem;margin-top:2rem;}
@media(max-width:700px){[data-testid="stMainBlockContainer"]{padding:1rem;} .safe-hero{padding:20px;} .safe-hero h1{font-size:1.6rem;}}
</style>
"""

def load_json(path, default=None):
    try:return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError,ValueError):return default

def data():
    snap=load_json(REPORT/"dashboard_data.json",{})
    sources={"dataset":ROOT/"data/safesite_v2/summary.json","cleaning":ROOT/"results/cleaning/summary.json","classification":BASE/"classification/full/comparison.json","tuning":BASE/"classification/full/cnn_tuning.json","robustness":BASE/"classification/full/robustness.json","detection":BASE/"detection/full/comparison.json","rcnn_history":BASE/"detection/full/faster_rcnn_history.json"}
    for k,p in sources.items():
        v=load_json(p)
        if v is not None:snap[k]=v
    return snap

def fmt(v):return f"{v*100:.2f} %"
def n(v):return f"{v:,}".replace(","," ")
def title(section, heading, description):
    st.markdown(f'<div class="safe-label">{section}</div>',unsafe_allow_html=True)
    st.title(heading); st.caption(description)
def card(heading,description):
    st.markdown(f'<div class="safe-card"><h3>{heading}</h3><p>{description}</p></div>',unsafe_allow_html=True)
def chart(c):
    st.altair_chart(c.configure_view(strokeWidth=0).configure_axis(labelFontSize=11,titleFontSize=12,gridColor="#e5edf2").configure_legend(labelFontSize=11),width="stretch")
def bar(d,x,y, color=TEAL, fmt_axis=".0%"):
    return alt.Chart(d).mark_bar(cornerRadiusEnd=5,color=color).encode(x=alt.X(x+":Q",axis=alt.Axis(format=fmt_axis),title=None,scale=alt.Scale(zero=True)),y=alt.Y(y+":N",sort="-x",title=None),tooltip=[alt.Tooltip(y+":N"),alt.Tooltip(x+":Q",format=".2%" if fmt_axis==".0%" else ",.0f")]).properties(height=max(170,36*len(d)))
def models(d,key):return d.get(key,{}).get("models",[])
def selected(d,key):
    return next((m for m in models(d,key) if m["name"]==d.get(key,{}).get("selected")),None)
def overview(d):
    ds=d.get("dataset",{}); c=selected(d,"classification"); det=selected(d,"detection")
    st.markdown('<div class="safe-hero"><div class="safe-kicker">COMPUTER VISION · SAFE WORKSITE</div><h1>Une inspection visuelle plus intelligente.</h1><p>Détecter les casques de sécurité, comparer les modèles et comprendre leurs erreurs. Un prototype académique fondé sur des expériences reproductibles.</p></div>',unsafe_allow_html=True)
    if not c or not det: st.info("Les résultats de la campagne finale ne sont pas disponibles."); return
    cols=st.columns(4)
    for col,label,val,help in zip(cols,["Images nettoyées","Objets annotés","CNN · Macro-F1","YOLOv8 · mAP@50"],[n(ds.get("images",0)),n(ds.get("crops",0)),fmt(c["test"]["macro_f1"]),fmt(det["test"]["map50"])],["Dataset SHWD après nettoyage","Annotations helmet et no_helmet","Sur régions annotées du jeu de test","Sur images complètes du jeu de test"]):
        col.metric(label,val,help=help)
    st.subheader("Résultats de la campagne")
    l,r=st.columns([1.25,1])
    with l:
        with st.container(border=True):
            st.markdown("**Classification des régions · Macro-F1 test**")
            df=pd.DataFrame([{"Modèle":LABELS.get(m["name"],m["name"]),"F1":m["test"]["macro_f1"]} for m in models(d,"classification")])
            chart(bar(df,"F1","Modèle"))
    with r:
        with st.container(border=True):
            st.markdown("**Détection d’objets · mAP test**")
            df=pd.DataFrame([{"Modèle":LABELS.get(m["name"],m["name"]),"Métrique":k,"Score":m["test"][k2]} for m in models(d,"detection") for k,k2 in [("mAP@50","map50"),("mAP@50–95","map50_95")]])
            chart(alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(x=alt.X("Score:Q",axis=alt.Axis(format=".0%"),title=None),y=alt.Y("Modèle:N",title=None),yOffset="Métrique:N",color=alt.Color("Métrique:N",scale=alt.Scale(range=[TEAL,BLUE]),legend=alt.Legend(orient="bottom")),tooltip=["Modèle","Métrique",alt.Tooltip("Score",format=".2%")]).properties(height=205))
            st.caption("Le F1 de classification et le mAP de détection mesurent des tâches distinctes.")
    st.subheader("Explorer le projet")
    a,b,c1=st.columns(3)
    with a: card("Démo interactive","Importer une image ou sélectionner un exemple réel, choisir le détecteur et visualiser les prédictions.")
    with b: card("Expérimentation","Comparer six familles de classification, l’ablation CNN et les deux détecteurs.")
    with c1: card("Analyse scientifique","Explorer la robustesse, les erreurs et les limites, puis télécharger les rapports.")
    st.caption("Utiliser la navigation à gauche pour ouvrir chaque section.")

def dataset(d):
    title("Données","Du dataset brut au jeu de test","Préparation non destructive, contrôle des doublons et séparation groupée.")
    ds=d.get("dataset",{}); cl=d.get("cleaning",{})
    if not ds:st.info("Aucune synthèse de données disponible.");return
    cols=st.columns(4)
    for c,l,v in zip(cols,["Images initiales","Images retenues","Groupes indépendants","Groupes inter-splits"],[n(cl.get("images_seen",ds["images"])),n(ds["images"]),n(ds["groups"]),"0" if ds["zero_group_leakage"] else "À vérifier"]):c.metric(l,v)
    st.subheader("Pipeline de préparation")
    for c,l,t in zip(st.columns(4),["01 · Nettoyage","02 · Déduplication","03 · Split groupé","04 · Régions"],["Contrôle annotations et fichiers, harmonisation helmet/no_helmet.","SHA-256, pixels et similarité perceptuelle pHash/dHash.","Groupes entiers dans train, validation ou test ; proportions 70/15/15.","Régions annotées letterbox ; transformations sur train uniquement."]):
        with c:card(l,t)
    a,b=st.columns(2)
    rows1=[{"Partition":k,"Images":v["images"],"Avec casque":v["helmet"],"Sans casque":v["no_helmet"]} for k,v in ds["counts"].items()]
    with a:
        with st.container(border=True):
            st.markdown("**Nombre d’images par partition**")
            chart(bar(pd.DataFrame(rows1),"Images","Partition",fmt_axis=",d"))
    with b:
        with st.container(border=True):
            st.markdown("**Distribution des annotations**")
            x=pd.DataFrame(rows1).melt(id_vars=["Partition"],value_vars=["Avec casque","Sans casque"],var_name="Classe",value_name="Objets")
            chart(alt.Chart(x).mark_bar().encode(x=alt.X("Objets:Q",title="Annotations"),y=alt.Y("Partition:N",title=None),color=alt.Color("Classe:N",scale=alt.Scale(range=[TEAL,ORANGE])),tooltip=["Partition","Classe","Objets"]).properties(height=170))
    st.dataframe(pd.DataFrame(rows1),hide_index=True,width="stretch")
    st.info(f"{n(ds['near_pairs'])} paires proches ; plus grand groupe : {n(ds['largest_group'])} images. Aucun groupe identifié ne traverse les partitions. Les chaînes de similarité et le mapping des classes exigent une revue visuelle.")

def classification(d):
    title("Benchmark","Classification des régions","Comparaison sur le jeu de test ; sélection préalable par macro-F1 de validation.")
    ms=models(d,"classification")
    if not ms:st.info("Résultats absents.");return
    win=selected(d,"classification")
    for col,l,k in zip(st.columns(4),["Accuracy","Macro-F1","Balanced accuracy","Rappel sans casque"],["accuracy","macro_f1","balanced_accuracy","recall_no_helmet"]):col.metric(l,fmt(win["test"][k]))
    metric=st.selectbox("Métrique comparative",["macro_f1","accuracy","balanced_accuracy","recall_no_helmet","precision_no_helmet","pr_auc"],format_func=lambda k:{"macro_f1":"Macro-F1","accuracy":"Accuracy","balanced_accuracy":"Balanced accuracy","recall_no_helmet":"Rappel sans casque","precision_no_helmet":"Précision sans casque","pr_auc":"PR-AUC"}[k])
    a,b=st.columns([1.25,1])
    with a:
        with st.container(border=True):
            st.markdown("**Classement des six familles**")
            df=pd.DataFrame([{"Modèle":LABELS.get(m["name"],m["name"]),"Score":m["test"][metric]} for m in ms])
            chart(bar(df,"Score","Modèle"))
    with b:
        with st.container(border=True):
            st.markdown("**Matrice de confusion · modèle sélectionné**")
            cm=win["test"]["confusion_matrix"]
            df=pd.DataFrame([{"Vérité":CLASSES[i],"Prédiction":CLASSES[j],"Nombre":cm[i][j]} for i in range(2) for j in range(2)])
            heat=alt.Chart(df).encode(x=alt.X("Prédiction:N"),y=alt.Y("Vérité:N"))
            chart((heat.mark_rect().encode(color=alt.Color("Nombre:Q",scale=alt.Scale(scheme="teals"),legend=None),tooltip=["Vérité","Prédiction","Nombre"])+heat.mark_text(fontSize=17,fontWeight="bold").encode(text="Nombre:Q",color=alt.condition(alt.datum.Nombre>5000,alt.value("white"),alt.value("#15384b")))).properties(height=210))
    rows1=[{"Modèle":LABELS.get(m["name"],m["name"]),"Macro-F1 val.":m["validation"]["macro_f1"],"Macro-F1 test":m["test"]["macro_f1"],"Accuracy":m["test"]["accuracy"],"Rappel sans casque":m["test"]["recall_no_helmet"],"Temps (min)":m["seconds"]/60} for m in ms]
    st.dataframe(pd.DataFrame(rows1).style.format({k:"{:.2%}" for k in ["Macro-F1 val.","Macro-F1 test","Accuracy","Rappel sans casque"]}|{"Temps (min)":"{:.1f}"}),hide_index=True,width="stretch")
    st.caption("Ce test utilise des régions déjà localisées (oracle), et non des photos complètes.")

def tuning(d):
    title("Expérimentation","Optimisation du CNN","Ablation d’un facteur à la fois, suivie d’une combinaison des paramètres prometteurs.")
    trials=d.get("tuning",[])
    if not trials:return st.info("Résultats d’ablation absents.")
    best=max(trials,key=lambda m:m["validation"]["macro_f1"]); baseline=next(m for m in trials if m["name"]=="cnn_baseline")
    a,b,c=st.columns(3);a.metric("Configurations évaluées",len(trials));b.metric("Meilleur Macro-F1 validation",fmt(best["validation"]["macro_f1"]));c.metric("Gain sur référence",f"+{(best['validation']['macro_f1']-baseline['validation']['macro_f1'])*100:.2f} pts")
    df=pd.DataFrame([{"Expérience":m["name"].replace("cnn_",""),"Macro-F1":m["validation"]["macro_f1"]} for m in trials])
    with st.container(border=True):
        chart(bar(df,"Macro-F1","Expérience"))
    picked=st.selectbox("Inspecter une configuration",[m["name"] for m in trials],index=[m["name"] for m in trials].index(best["name"]))
    m=next(m for m in trials if m["name"]==picked);a,b=st.columns([1,1.2])
    with a:
        st.markdown("**Hyperparamètres**")
        st.dataframe(pd.DataFrame([{"Paramètre":k,"Valeur":str(v)} for k,v in m["config"].items()]),hide_index=True,width="stretch")
    with b:
        st.markdown("**Courbe de validation**")
        h=pd.DataFrame(m["history"])
        chart(alt.Chart(h).mark_line(point=True,color=TEAL).encode(x=alt.X("epoch:Q",title="Époque",axis=alt.Axis(tickMinStep=1)),y=alt.Y("macro_f1:Q",axis=alt.Axis(format=".0%"),title="Macro-F1"),tooltip=["epoch",alt.Tooltip("macro_f1",format=".2%")]).properties(height=280))
    st.caption("Le meilleur modèle est sélectionné exclusivement sur validation. Les interactions ne sont pas explorées exhaustivement.")

def detection(d):
    title("Benchmark","Détection de casques","YOLOv8n et Faster R-CNN évalués sur les mêmes 1 130 images.")
    ms=models(d,"detection")
    if not ms:return st.info("Résultats de détection absents.")
    win=selected(d,"detection")
    a,b,c=st.columns(3);a.metric("Modèle retenu",LABELS[win["name"]]);b.metric("mAP@50 test",fmt(win["test"]["map50"]));c.metric("mAP@50–95 test",fmt(win["test"]["map50_95"]))
    df=pd.DataFrame([{"Modèle":LABELS[m["name"]],"Métrique":lab,"Score":m["test"][key]} for m in ms for lab,key in [("mAP@50","map50"),("mAP@50–95","map50_95"),("AP sans casque","ap50_no_helmet")]])
    with st.container(border=True):
        chart(alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(x=alt.X("Score:Q",axis=alt.Axis(format=".0%"),title=None),y=alt.Y("Modèle:N",title=None),yOffset="Métrique:N",color=alt.Color("Métrique:N",scale=alt.Scale(range=[TEAL,BLUE,ORANGE])),tooltip=["Modèle","Métrique",alt.Tooltip("Score",format=".2%")]).properties(height=220))
    st.dataframe(pd.DataFrame([{"Modèle":LABELS[m["name"]],"mAP@50":fmt(m["test"]["map50"]),"mAP@50–95":fmt(m["test"]["map50_95"]),"AP casque":fmt(m["test"]["ap50_helmet"]),"AP sans casque":fmt(m["test"]["ap50_no_helmet"]),"Durée (min)":round(m["seconds"]/60,1)} for m in ms]),hide_index=True,width="stretch")
    st.subheader("Progression de l’entraînement")
    hist=[]
    for r in d.get("yolo_history",[]):hist.append({"Époque":int(r["epoch"]),"mAP":float(r["metrics/mAP50-95(B)"]),"Modèle":"YOLOv8n"})
    for r in d.get("rcnn_history",[]):hist.append({"Époque":r["epoch"],"mAP":r["map50_95"],"Modèle":"Faster R-CNN"})
    if hist:
        chart(alt.Chart(pd.DataFrame(hist)).mark_line(point=True).encode(x="Époque:Q",y=alt.Y("mAP:Q",axis=alt.Axis(format=".0%"),title="mAP@50–95 validation"),color=alt.Color("Modèle:N",scale=alt.Scale(range=[BLUE,TEAL])),tooltip=["Modèle","Époque",alt.Tooltip("mAP",format=".2%")]).properties(height=240))
        st.caption("Courbes issues des évaluations internes d’entraînement ; YOLO et Faster R-CNN utilisent des évaluateurs de validation différents ici. Le tableau de test ci-dessus utilise l’évaluateur commun.")
    st.info("GPU Intel XPU + opérations de compatibilité CPU ; résolution de YOLO 224 px et backbone gelé. Faster R-CNN : arrêt anticipé à 10 époques.")

def robustness(d):
    title("Évaluation","Robustesse aux perturbations","Effets du faible éclairage, du flou et de la résolution réduite sur le CNN sélectionné.")
    rob=d.get("robustness",{}); m=selected(d,"classification")
    if not rob or m is None:return st.info("Résultats absents.")
    conditions={"dark":"Faible éclairage","blur":"Flou","lowres":"Basse résolution"}
    cases={"Référence":m["test"]}|{conditions.get(k,k):v for k,v in rob.items()}
    df=pd.DataFrame([{"Condition":k,"Macro-F1":v["macro_f1"],"Rappel sans casque":v["recall_no_helmet"],"Rappel casque":v["recall_helmet"]} for k,v in cases.items()])
    a,b=st.columns(2)
    with a:
        with st.container(border=True):
            st.markdown("**Macro-F1 par condition**");chart(bar(df.rename(columns={"Macro-F1":"Score"}),"Score","Condition"))
    with b:
        with st.container(border=True):
            st.markdown("**Rappel par classe**")
            plot=df.melt(id_vars="Condition",value_vars=["Rappel sans casque","Rappel casque"],var_name="Classe",value_name="Score")
            chart(alt.Chart(plot).mark_bar().encode(x=alt.X("Score:Q",axis=alt.Axis(format=".0%"),title=None),y="Condition:N",yOffset="Classe:N",color=alt.Color("Classe:N",scale=alt.Scale(range=[TEAL,ORANGE])),tooltip=["Classe","Condition",alt.Tooltip("Score",format=".2%")]).properties(height=200))
    st.dataframe(df.style.format({k:"{:.2%}" for k in df.columns if k!="Condition"}),hide_index=True,width="stretch")
    st.warning("L’éclairage faible dégrade fortement la distinction des classes. Les performances en laboratoire ne garantissent pas une utilisation fiable sur un chantier.")

def errors(d):
    title("Diagnostic","Analyse des erreurs","Cas réels sur le jeu de test, catégorisés par cause opérationnelle.")
    summary=load_json(ERRORS/"summary.json",{}).get("models",{})
    if not summary:return st.info("Aucune analyse disponible.")
    cases=pd.read_csv(ERRORS/"examples.csv")
    names={"class_confusion":"Confusion de classe","localization":"Mauvaise localisation","class_and_localization":"Classe + localisation","duplicate":"Doublon","background":"Fond / sans recouvrement","below_threshold":"Confiance insuffisante","overlap_without_tp":"Recouvrement sans TP","missed":"Objet manqué"}
    model=st.selectbox("Détecteur analysé",list(summary),format_func=lambda k:LABELS[k])
    s=summary[model]
    for col,l,k in zip(st.columns(4),["Vrais positifs","Faux positifs","Faux négatifs","Précision"],["tp","fp","fn","precision"]):col.metric(l,fmt(s[k]) if k=="precision" else n(s[k]))
    data1=pd.DataFrame([{"Cause":names[k],"Nombre":v} for k,v in s["causes"].items()])
    with st.container(border=True):chart(bar(data1,"Nombre","Cause",fmt_axis=",d"))
    st.caption("Confiance ≥ 0,25 ; IoU ≥ 0,50. FP et FN sont des comptages séparés.")
    chosen=cases[cases["model"]==model]
    cause=st.selectbox("Choisir une cause",chosen["cause"].tolist(),format_func=lambda k:names[k])
    row=chosen[chosen["cause"]==cause].iloc[0]
    l,r=st.columns([1.1,1])
    with l:
        path=BASE/"error_analysis"/(row["id"]+".jpg")
        if path.exists():st.image(str(path),caption="Exemple local annoté · vert = annotation, rouge = prédiction.",width="stretch")
        else:st.image(str(ERRORS/(model+"_examples.png")),caption="Schémas de géométrie des boîtes",width="stretch")
    with r:
        st.markdown(f"**{names[cause]}**")
        st.write("Image :",row["image"]);st.write("Vérité :",row["true_class"] if pd.notna(row["true_class"]) else "Aucune")
        st.write("Prédiction :",row["pred_class"] if pd.notna(row["pred_class"]) else "Aucune")
        st.metric("IoU",f"{row['iou']:.3f}");st.metric("Confiance",fmt(row["score"]) if pd.notna(row["score"]) else "—")
    st.subheader("Erreurs de classification")
    cp=pd.read_csv(ERRORS/"cnn_examples.csv")
    st.dataframe(cp[["id","true_class","predicted_class","confidence","cause"]].style.format({"confidence":"{:.2%}"}),hide_index=True,width="stretch")
    with st.expander("Voir les six cas CNN"):
        for col,row in zip(st.columns(3),cp.iloc[:3].to_dict("records")):
            path=BASE/"error_analysis"/(row["id"]+".jpg")
            if path.exists():col.image(str(path),caption=f"{row['true_class']} → {row['predicted_class']}")
        for col,row in zip(st.columns(3),cp.iloc[3:].to_dict("records")):
            path=BASE/"error_analysis"/(row["id"]+".jpg")
            if path.exists():col.image(str(path),caption=f"{row['true_class']} → {row['predicted_class']}")
    st.caption("Les catégories d’appariement sont mesurables ; les causes physiques comme l’occlusion restent des hypothèses.")
    st.download_button("Télécharger les cas détaillés (CSV)",(ERRORS/"examples.csv").read_bytes(),"error_examples.csv","text/csv")

@st.cache_resource
def load_model(name,path,compact):
    import torch
    if name=="yolov8n":
        from ultralytics import YOLO
        return YOLO(path)
    from .detect import model_rcnn
    m=model_rcnn(False,compact);m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True));return m.eval()
def infer(im,name,checkpoint,threshold,compact):
    import torch
    m=load_model(name,str(checkpoint),compact);start=time.perf_counter()
    if name=="yolov8n":
        o=m.predict(im,imgsz=224 if compact else 320,conf=threshold,device="cpu",max_det=300 if compact else 100,verbose=False)[0]
        preds=[(int(c),float(s),b.tolist()) for c,s,b in zip(o.boxes.cls.cpu(),o.boxes.conf.cpu(),o.boxes.xyxy.cpu())]
    else:
        from torchvision.transforms.functional import to_tensor
        with torch.inference_mode():o=m([to_tensor(im)])[0]
        preds=[(int(c)-1,float(s),b.tolist()) for c,s,b in zip(o["labels"],o["scores"],o["boxes"]) if float(s)>=threshold]
    return preds,(time.perf_counter()-start)*1000
# Hand-selected photographs from the existing held-out SHWD test set.
DEMO_SCENES={
    "SHWD_part2_001690.jpg":("Atelier de production","Technicien au premier plan et opérateur en arrière-plan."),
    "SHWD_part2_001915.jpg":("Installation industrielle","Équipe en inspection devant les équipements d’une usine."),
    "SHWD_000357.jpg":("Maintenance mécanique","Opérateurs réunis autour d’une machine industrielle."),
    "SHWD_part2_002001.jpg":("Chantier de construction","Travaux de ferraillage sur un chantier extérieur."),
    "SHWD_000097.jpg":("Travaux intérieurs","Ouvriers en activité dans un bâtiment en construction."),
    "SHWD_001289.jpg":("Équipe en usine","Groupe devant des cuves et équipements industriels."),
}

def draw_detections(im,preds,reference=False):
    w,h=im.size; factor=max(1,900/w)
    canvas=im.resize((round(w*factor),round(h*factor)),Image.Resampling.LANCZOS) if factor>1 else im.copy()
    W,H=canvas.size; draw=ImageDraw.Draw(canvas)
    size=max(15,round(W/62)); pad=max(3,size//4); line=max(3,round(W/340))
    try:font=ImageFont.truetype("arialbd.ttf",size)
    except OSError:
        try:font=ImageFont.truetype("DejaVuSans-Bold.ttf",size)
        except OSError:font=ImageFont.load_default()
    used=[]; labels=[]
    def overlaps(a,b):return a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1]
    for label,score,box in sorted(preds,key=lambda p:p[1],reverse=True):
        color="#087F55" if label==0 else "#BE2635"
        x1,y1,x2,y2=[round(k*factor) for k in box]
        x1,x2=max(0,min(W-1,x1)),max(0,min(W-1,x2));y1,y2=max(0,min(H-1,y1)),max(0,min(H-1,y2))
        if x2<=x1 or y2<=y1:continue
        draw.rectangle((x1,y1,x2,y2),outline="#FFFFFF",width=line+2)
        draw.rectangle((x1,y1,x2,y2),outline=color,width=line)
        label_text=("Casque" if label==0 else "Sans casque")+("" if reference else f" {score:.0%}")
        bounds=draw.textbbox((0,0),label_text,font=font);tw=bounds[2]-bounds[0]+2*pad;th=bounds[3]-bounds[1]+2*pad
        labels.append((x1,y1,x2,y2,color,label_text,tw,th,bounds))
    for x1,y1,x2,y2,color,label_text,tw,th,bounds in labels:
        positions=[]
        for k in range(7):
            for x,y in [(x1,y1-th-2-k*(th+3)),(x1,y2+2+k*(th+3)),(x2+3+k*(tw+3),y1),(x1-tw-3-k*(tw+3),y1)]:
                x=max(0,min(x,W-tw));y=max(0,min(y,H-th));positions.append((x,y,x+tw,y+th))
        rect=next((r for r in positions if not any(overlaps(r,b) for b in used)),None)
        if rect is None:continue  # Exact scores are still listed in the prediction table.
        used.append(rect)
        if rect[1]<y1-th-5 or rect[1]>y2+5 or rect[0]>x2+5 or rect[2]<x1-5:
            draw.line((max(rect[0],min(x1,rect[2])),max(rect[1],min(y1,rect[3])),x1,y1),fill=color,width=line)
        draw.rounded_rectangle(rect,radius=pad,fill=color)
        draw.text((rect[0]+pad-bounds[0],rect[1]+pad-bounds[1]),label_text,font=font,fill="white")
    return canvas

def demo_reference(path,im):
    if not path or not path.startswith("data/safesite_v2/images/test/"):return None
    lab=ROOT/path.replace("/images/","/labels/");lab=lab.with_suffix(".txt")
    if not lab.is_file():return None
    w,h=im.size; boxes=[]
    for line in lab.read_text(encoding="utf-8").splitlines():
        parts=line.split()
        if len(parts)!=5:continue
        c,x,y,bw,bh=map(float,parts)
        boxes.append((int(c),1.,[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]))
    return boxes

def match_demo(preds,reference):
    # One-to-one class-aware greedy matching by confidence with IoU >= 0.5.
    def iou(a,b):
        inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
        return inter/union if union else 0
    used=set()
    for c,_,box in sorted(preds,key=lambda p:p[1],reverse=True):
        candidates=[(iou(box,b),i) for i,(cl,_,b) in enumerate(reference) if i not in used and c==cl]
        if candidates:
            score,i=max(candidates)
            if score>=.5:used.add(i)
    tp=len(used);return tp,len(preds)-tp,len(reference)-tp

def demo(d):
    st.markdown('<div class="safe-hero"><div class="safe-kicker">SAFESITE · INSPECTION VISUELLE</div><h1>Centre de contrôle industriel</h1><p>Analysez une scène réelle, comparez les détecteurs et vérifiez les prédictions à partir des annotations de référence.</p></div>',unsafe_allow_html=True)
    folder=BASE/"detection/full"
    available=[m for m in models(d,"detection") if (folder/m["checkpoint"]).is_file()]
    if not available:return st.info("Les poids entraînés ne sont pas disponibles localement.")
    manifest=ROOT/"data/safesite_v2/images.csv";items=[]
    if manifest.is_file():
        with manifest.open(encoding="utf-8") as f:
            items=[r["path"] for r in csv.DictReader(f) if r["split"]=="test" and (ROOT/r["path"]).is_file()]
    curated={Path(x).name:x for x in items if Path(x).name in DEMO_SCENES}
    im=None;token=None;reference=None;scene="Image importée";description="";selected_path=None
    with st.container(border=True):
        source=st.radio("Source de l’image",["Scènes industrielles","Tout le jeu de test","Importer une image"],horizontal=True,key="demo_source_pro")
        left,right=st.columns([1.6,1])
        with left:
            if source=="Importer une image":
                upload=st.file_uploader("Image JPG, JPEG ou PNG",type=["jpg","jpeg","png"])
                if upload:
                    try:im=Image.open(upload).convert("RGB");token=upload.file_id;scene=upload.name
                    except Exception:st.error("Image illisible.")
            elif source=="Scènes industrielles" and curated:
                names=[name for name in DEMO_SCENES if name in curated]
                chosen=st.selectbox("Scène à inspecter",names,format_func=lambda x:DEMO_SCENES[x][0],key="industrial_scene_pro")
                selected_path=curated[chosen];scene,description=DEMO_SCENES[chosen]
            elif source=="Scènes industrielles":st.info("Scènes industrielles locales indisponibles. Importez une image ou choisissez le jeu de test.")
            elif items:
                selected_path=st.selectbox("Image de test",items,format_func=lambda x:Path(x).name,key="all_test_scene_pro");scene=Path(selected_path).name
            else:st.info("Images de test locales indisponibles.")
        with right:
            model=st.selectbox("Détecteur",(["Comparer les deux"] if len(available)>1 else [])+[m["name"] for m in available],format_func=lambda x:LABELS.get(x,x),key="model_pro")
        if selected_path:
            im=Image.open(ROOT/selected_path).convert("RGB");token=selected_path
        l,r=st.columns([1.6,1]);threshold=l.slider("Seuil de confiance",.05,.95,.25,.05,format="%.2f",key="threshold_pro")
        go=r.button("Lancer l’inspection",type="primary",disabled=im is None,width="stretch",key="inspect_pro")
        st.caption("Modèles entraînés du projet · Inférence locale sur CPU · seuil commun aux détecteurs")
    if source=="Scènes industrielles" and curated:
        with st.expander("Galerie des scènes industrielles",expanded=False):
            names=[name for name in DEMO_SCENES if name in curated]
            for i in range(0,len(names),3):
                for col,name in zip(st.columns(3),names[i:i+3]):
                    col.image(str(ROOT/curated[name]),width="stretch")
                    col.button(DEMO_SCENES[name][0],key="scene_gallery_"+name,width="stretch",on_click=lambda f=name:st.session_state.update(industrial_scene_pro=f))
    if im is None:return
    im.thumbnail((1600,1600));reference=demo_reference(selected_path,im)
    key=(token,model,threshold)
    if go:
        outputs={}
        with st.spinner("Analyse de la scène en cours…"):
            for m in available:
                if model not in ["Comparer les deux",m["name"]]:continue
                try:
                    preds,elapsed=infer(im,m["name"],folder/m["checkpoint"],threshold,d["detection"].get("settings",{}).get("compact",False))
                    outputs[m["name"]]=(preds,elapsed)
                except Exception as exc:st.error(f"{LABELS[m['name']]} : {exc}")
        st.session_state["inspection_pro"]=(key,outputs)
    st.subheader(scene)
    if description:st.caption(description)
    result=st.session_state.get("inspection_pro")
    outputs=result[1] if result and result[0]==key else {}
    if not outputs:
        with st.container(border=True):
            st.image(im,width="stretch")
            st.caption("Image originale · "+f"{im.width} × {im.height} pixels"+(" · SHWD / test" if selected_path else " · Import utilisateur"))
    else:
        st.markdown('<div class="safe-key"><span class="safe-dot green"></span> Casque détecté &nbsp;&nbsp; <span class="safe-dot red"></span> Sans casque détecté</div>',unsafe_allow_html=True)
        panels=st.columns(len(outputs))
        summary=[]
        if reference is not None:
            summary.append({"Source":"Annotations SHWD","Casques":sum(c==0 for c,_,_ in reference),"Sans casque":sum(c==1 for c,_,_ in reference),"Total":len(reference),"Temps (ms)":None})
        for panel,(name,(preds,elapsed)) in zip(panels,outputs.items()):
            with panel:
                with st.container(border=True):
                    st.markdown(f"**{LABELS[name]}**")
                    annotated=draw_detections(im,preds)
                    st.image(annotated,width="stretch")
                    helmets=sum(c==0 for c,_,_ in preds);nohelmets=sum(c==1 for c,_,_ in preds)
                    x,y=st.columns(2);x.metric("Casques détectés",helmets);y.metric("Sans casque détecté",nohelmets)
                    st.caption(f"{len(preds)} détections au seuil {threshold:.0%} · {elapsed:.0f} ms")
                    row={"Source":LABELS[name],"Casques":helmets,"Sans casque":nohelmets,"Total":len(preds),"Temps (ms)":round(elapsed)}
                    if reference is not None:
                        tp,fp,fn=match_demo(preds,reference);row.update({"Appariées":tp,"Faux positifs":fp,"Manquées":fn})
                    summary.append(row)
                    out=io.BytesIO();annotated.save(out,format="PNG")
                    st.download_button("Exporter le résultat",out.getvalue(),f"safesite_{name}.png","image/png",key=f"pro_dl_{name}",width="stretch")
        st.subheader("Comparaison sur cette image")
        st.dataframe(pd.DataFrame(summary),hide_index=True,width="stretch",column_config={"Temps (ms)":st.column_config.NumberColumn(format="%.0f ms")})
        st.caption("Appariement unique par classe, IoU ≥ 0,50. Les temps excluent le chargement des poids. Ces mesures concernent uniquement cette image, et non tout le jeu de test." if reference is not None else "Sans annotation de référence, les comptages ne mesurent pas l’exactitude. Temps hors chargement des poids.")
        with st.expander("Voir l’image originale et les annotations de référence",expanded=False):
            if reference is not None:
                a,b=st.columns(2);a.image(im,caption="Image originale",width="stretch");b.image(draw_detections(im,reference,True),caption="Annotations SHWD (référence)",width="stretch")
            else:st.image(im,caption="Image originale · aucune annotation disponible",width="stretch")
        with st.expander("Détail de toutes les prédictions et niveaux de confiance"):
            rows=[{"Modèle":LABELS[name],"Classe":"Casque" if c==0 else "Sans casque","Confiance":s} for name,(preds,_) in outputs.items() for c,s,_ in preds]
            if rows:st.dataframe(pd.DataFrame(rows).sort_values(["Modèle","Confiance"],ascending=[True,False]),hide_index=True,width="stretch",column_config={"Confiance":st.column_config.ProgressColumn(min_value=0,max_value=1,format="%.2f")})
            else:st.info("Aucune prédiction au seuil sélectionné.")
    st.warning("Prototype académique : une absence d’alerte ne garantit pas la sécurité sur le terrain.")

def reports(d):
    title("Documentation","Rapport et reproductibilité","Accéder au rapport technique, aux graphiques et au code source.")
    docs=[("Rapport final","rapport.md"),("Comparaison classification","classification.csv"),("Comparaison détection","detection.csv"),("Analyse des erreurs","error_analysis/README.md"),("Détails des erreurs","error_analysis/examples.csv")]
    for label,f in docs:
        p=REPORT/f
        if p.exists():st.download_button(label,p.read_bytes(),p.name,"text/csv" if p.suffix==".csv" else "text/markdown",width="stretch",key=f)
    st.link_button("Ouvrir le dépôt GitHub","https://github.com/mouniazouak/SafeSite-Computer-Vision",width="stretch")
    with st.expander("Lire le rapport scientifique"):
        if (REPORT/"rapport.md").exists():st.markdown((REPORT/"rapport.md").read_text(encoding="utf-8"))
    st.subheader("Limites & recommandations")
    st.markdown("- Comparaison exploratoire mono-graine ; répéter les expériences.\n- Déséquilibre des classes et mapping SHWD à contrôler.\n- Détection à résolution réduite, métriques maison et opérations hybrides GPU/CPU.\n- Ne pas déployer comme système autonome de sécurité.")

def main():
    st.set_page_config(page_title="SafeSite | Computer Vision",page_icon="🦺",layout="wide",initial_sidebar_state="expanded")
    st.markdown(CSS,unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('<div class="safe-side"><span class="safe-logo">S</span>SafeSite</div>',unsafe_allow_html=True)
        st.caption("Inspection visuelle · Computer Vision")
        page=st.radio("Navigation",PAGES,label_visibility="collapsed")
        st.divider();st.caption("Campagne expérimentale finale · SHWD")
        st.caption("Prototype académique · 2026")
    d=data()
    {"Vue d’ensemble":overview,"Démo intelligente":demo,"Données & préparation":dataset,"Classification":classification,"Optimisation CNN":tuning,"Détection d’objets":detection,"Robustesse":robustness,"Analyse des erreurs":errors,"Rapport & projet":reports}[page](d)
    st.markdown('<div class="safe-foot">SafeSite · Advanced Computer Vision | Projet académique — assistance à l’inspection, non certifiée.</div>',unsafe_allow_html=True)
