"""Shared crop benchmark, CNN ablation and transfer learning."""
import argparse, copy, json, random, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision import models, transforms
import joblib
from .classic_numpy import hog, LinearHingeSVM, RandomForest
from .data import rows, json_out, select_training, smoke_groups, SEED
from .metrics import classification

BASE=dict(model="cnn",lr=.001,optimizer="Adam",batch=16,dropout=.25,depth=3,kernel=3,activation="relu",augmentation=True,bn=True,weight_decay=.0001,pretrained=False)

def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if hasattr(torch,"xpu") and torch.xpu.is_available(): torch.xpu.manual_seed_all(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def device(name="auto"):
    if name=="auto":
        if torch.cuda.is_available(): return torch.device("cuda")
        if hasattr(torch,"xpu") and torch.xpu.is_available(): return torch.device("xpu")
        return torch.device("cpu")
    return torch.device(name)

def transform(train=False,augment=True):
    t=[]
    if train and augment: t += [transforms.RandomHorizontalFlip(),transforms.RandomRotation(8),transforms.ColorJitter(brightness=.2,contrast=.2,saturation=.15)]
    t += [transforms.Resize((128,128)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
    return transforms.Compose(t)

class Crops(Dataset):
    def __init__(self,root,r,train=False,augment=True,stress=None):
        self.root=Path(root); self.r=r; self.t=transform(train,augment); self.stress=stress
    def __len__(self): return len(self.r)
    def __getitem__(self,i):
        r=self.r[i]
        with Image.open(self.root/r["path"]) as im: im=im.convert("RGB")
        if self.stress=="dark": im=ImageEnhance.Brightness(im).enhance(.45)
        if self.stress=="blur": im=im.filter(ImageFilter.GaussianBlur(2.5))
        if self.stress=="lowres": im=im.resize((32,32)).resize((160,160))
        return self.t(im),int(r["label"])

def make_model(c,load_pretrained=True):
    if c["model"]=="cnn":
        layers=[]; n=3
        for i in range(c["depth"]):
            ch=16*2**i
            layers.append(nn.Conv2d(n,ch,c["kernel"],padding=c["kernel"]//2,bias=not c["bn"]))
            if c["bn"]: layers.append(nn.BatchNorm2d(ch))
            layers += [nn.ReLU() if c["activation"]=="relu" else nn.LeakyReLU(.1),nn.MaxPool2d(2)]; n=ch
        return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(c["dropout"]),nn.Linear(n,2))
    w=c["pretrained"] and load_pretrained
    if c["model"]=="resnet18":
        m=models.resnet18(weights=models.ResNet18_Weights.DEFAULT if w else None)
        for p in m.parameters(): p.requires_grad=False
        m.fc=nn.Linear(m.fc.in_features,2)
    elif c["model"]=="mobilenet_v3_small":
        m=models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if w else None)
        for p in m.features.parameters(): p.requires_grad=False
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,2)
    elif c["model"]=="efficientnet_b0":
        m=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if w else None)
        for p in m.features.parameters(): p.requires_grad=False
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,2)
    else: raise ValueError(c["model"])
    return m

def sync(dev):
    if dev.type=="cuda": torch.cuda.synchronize()
    if dev.type=="xpu": torch.xpu.synchronize()

def eval_model(m,loader,dev):
    m.eval(); y=[]; prob=[]; elapsed=0
    with torch.inference_mode():
        for x,t in loader:
            x=x.to(dev); sync(dev); start=time.perf_counter()
            z=m(x); sync(dev); elapsed+=time.perf_counter()-start
            prob.extend(z.softmax(1).cpu().numpy()); y.extend(t.numpy())
    result=classification(y,prob); result["inference_ms_per_crop"]=1000*elapsed/max(len(y),1)
    return result

def train_deep(root,name,c,train,val,dev,epochs,patience,out):
    # Resume only completed runs with the exact configuration and run signature.
    existing=out/(name+'.json'); saved=out/(name+'.pt')
    sig=__import__('hashlib').sha256(json.dumps([c,epochs,patience,str(dev),[(r['path'],r['label']) for r in train],[(r['path'],r['label']) for r in val]],sort_keys=True).encode()).hexdigest()
    if existing.is_file() and saved.is_file():
        prev=json.loads(existing.read_text(encoding='utf-8'))
        if prev.get('signature')==sig:
            print('Reuse completed',name,flush=True); return prev
    seed_all(); m=make_model(c).to(dev)
    train_loader=DataLoader(Crops(root,train,True,c["augmentation"]),batch_size=c["batch"],shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(SEED))
    val_loader=DataLoader(Crops(root,val),batch_size=c["batch"],num_workers=0)
    params=[p for p in m.parameters() if p.requires_grad]
    opt={"Adam":torch.optim.Adam,"AdamW":torch.optim.AdamW,"SGD":torch.optim.SGD}[c["optimizer"]](params,lr=c["lr"],weight_decay=c["weight_decay"])
    # Weight by class frequencies in shared, capped training set.
    cnt=np.bincount([int(r["label"]) for r in train],minlength=2)
    if min(cnt)==0: raise ValueError("Training class missing")
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum()/(2*cnt),dtype=torch.float32,device=dev))
    best=-1; best_state=None; stale=0; history=[]; start=time.perf_counter()
    for epoch in range(epochs):
        m.train()
        # Frozen feature extractors keep their normalization statistics fixed.
        if c["model"]!="cnn":
            if c["model"]=="resnet18":
                m.eval(); m.fc.train()
            else: m.features.eval()
        loss=0
        for x,y in train_loader:
            x,y=x.to(dev),y.to(dev); opt.zero_grad(set_to_none=True); v=criterion(m(x),y); v.backward(); opt.step(); loss+=float(v.item())*len(y)
        val_metrics=eval_model(m,val_loader,dev)
        history.append(dict(epoch=epoch+1,train_loss=loss/len(train),**val_metrics)); json_out(out/(name+'_progress.json'),history); print(name,epoch+1,"val macro-F1",round(val_metrics["macro_f1"],4),flush=True)
        if val_metrics["macro_f1"]>best+1e-5:
            best=val_metrics["macro_f1"]; best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}; stale=0
            best_metrics=val_metrics
            torch.save({'config':c,'state':best_state},out/(name+'_best_interim.pt'))
        else: stale+=1
        if stale>=patience: break
    out.mkdir(parents=True,exist_ok=True); ck=out/(name+".pt")
    torch.save({"config":c,"state":best_state},ck)
    result=dict(name=name,signature=sig,config=c,validation=best_metrics,seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in m.parameters()),trainable_parameters=sum(p.numel() for p in params),checkpoint=str(ck.name),history=history,train_examples=len(train),val_examples=len(val),device=str(dev),max_epochs=epochs)
    json_out(out/(name+".json"),result); return result

def features(root,r):
    x=[]; y=[]
    for row in r:
        with Image.open(root/row["path"]) as im: x.append(hog(im))
        y.append(int(row["label"]))
    return np.asarray(x),np.asarray(y)

def classical(root,train,val,out):
    x,y=features(root,train); xv,yv=features(root,val)
    configs={'hog_svm':LinearHingeSVM(), 'hog_rf':RandomForest()}
    # NumPy baselines; sigmoid margins are uncalibrated ranking scores.
    result=[]
    for name,m in configs.items():
        sig=__import__('hashlib').sha256(json.dumps([name,[(r['path'],r['label']) for r in train],[(r['path'],r['label']) for r in val]],sort_keys=True).encode()).hexdigest()
        prior=out/(name+'.json')
        if prior.exists() and (out/(name+'.joblib')).exists():
            d=json.loads(prior.read_text(encoding='utf-8'))
            if d.get('signature')==sig:
                result.append(d); continue
        start=time.perf_counter(); m.fit(x,y); seconds=time.perf_counter()-start
        st=time.perf_counter(); p=m.predict_proba(xv); dt=time.perf_counter()-st
        v=classification(yv,p); v["classifier_ms_per_crop_excludes_hog"]=1000*dt/len(yv)
        ck=out/(name+".joblib"); joblib.dump(m,ck)
        d=dict(name=name,signature=sig,validation=v,seconds=seconds,checkpoint=ck.name,train_examples=len(train),val_examples=len(val),device="cpu"); json_out(out/(name+".json"),d); result.append(d)
    return result

def trials(quick=False):
    grid={"optimizer":["SGD","AdamW"],"lr":[.01,.0001],"batch":[8,32],"dropout":[0.,.5],"depth":[2,4],"kernel":[5],"activation":["leaky_relu"],"augmentation":[False],"bn":[False],"weight_decay":[0.,.001]}
    if quick: grid={"lr":[.0001],"dropout":[.5],"augmentation":[False]}
    yield "cnn_baseline",BASE.copy()
    for k,vs in grid.items():
        for v in vs: yield f"cnn_{k}_{v}",dict(BASE,**{k:v})

def benchmark(root,mode="quick",device_name="auto",skip_transfer=False,epochs_override=None):
    root=Path(root).resolve(); out=root/"results"/"safesite_v2"/"classification"/mode; out.mkdir(parents=True,exist_ok=True)
    r=rows(root/"data"/"safesite_v2"/"crops.csv")
    q=mode=="quick"; epochs=epochs_override or (2 if q else 20); patience=2 if q else 5
    train=select_training(r,300 if q else 6000)
    diag=smoke_groups(r) if q else None
    def subset(s,cap):
        a=[x for x in r if x["split"]==s] if not q else [x for x in r if x["split"]=="val" and x["group"] in diag[0 if s=="val" else 1]]
        if not q:return a
        rng=random.Random(SEED); rng.shuffle(a)
        return [x for c in (0,1) for x in [z for z in a if int(z["label"])==c][:cap]]
    val=subset("val",100); test=subset("test",100)
    if any(len({int(z["label"]) for z in rset})<2 for rset in (train,val,test)): raise ValueError("Both classes required in each benchmark partition")
    from .data import csv_out
    csv_out(out/"training_examples.csv",train); csv_out(out/"validation_examples.csv",val); csv_out(out/"test_examples.csv",test)
    dev=device(device_name); print("Device",dev,flush=True)
    tuning=[train_deep(root,name,c,train,val,dev,epochs,patience,out) for name,c in trials(q)]
    winner=max(tuning,key=lambda x:x["validation"]["macro_f1"])
    # Compare a joint configuration of individual improvements, selecting only on validation.
    joint=BASE.copy()
    for item in tuning[1:]:
        if item["validation"]["macro_f1"]>tuning[0]["validation"]["macro_f1"]:
            for k in BASE:
                if item["config"][k]!=BASE[k]:
                    if joint[k]==BASE[k] or item["validation"]["macro_f1"]>max((t["validation"]["macro_f1"] for t in tuning if t["config"][k]==joint[k]),default=-1): joint[k]=item["config"][k]
    if joint not in [t["config"] for t in tuning]:
        tuning.append(train_deep(root,"cnn_joint",joint,train,val,dev,epochs,patience,out)); winner=max(tuning,key=lambda x:x["validation"]["macro_f1"])
    json_out(out/"cnn_tuning.json",tuning)
    finalists=[winner]+classical(root,train,val,out)
    errors={}
    if not skip_transfer:
        for model in ["resnet18","mobilenet_v3_small","efficientnet_b0"]:
            try: finalists.append(train_deep(root,model,dict(BASE,model=model,pretrained=True),train,val,dev,epochs,patience,out))
            except Exception as exc:
                errors[model]=repr(exc); print("FAILED",model,repr(exc),flush=True)
    selected=max(finalists,key=lambda x:x["validation"]["macro_f1"])
    # Holdout test evaluated once for finalists; selected model is locked beforehand.
    json_out(out/"selection_before_test.json",dict(selected=selected["name"],criterion="validation macro-F1",failed_models=errors))
    xt,yt=features(root,test)
    results=[]
    for item in finalists:
        ck=out/item["checkpoint"]
        if ck.suffix==".joblib":
            m=joblib.load(ck); score=classification(yt,m.predict_proba(xt))
        else:
            saved=torch.load(ck,map_location="cpu",weights_only=True); m=make_model(saved["config"],False); m.load_state_dict(saved["state"]); m.to(dev)
            score=eval_model(m,DataLoader(Crops(root,test),batch_size=16),dev)
        results.append(dict(name=item["name"],validation=item["validation"],test=score,checkpoint=item["checkpoint"],seconds=item["seconds"],parameters=item.get("parameters"),train_examples=item["train_examples"]))
    json_out(out/"comparison.json",dict(mode=mode,selected=selected["name"],models=results,failed_models=errors,seed=SEED,quick_balanced_holdout=q,holdout_origin="validation diagnostic pool" if q else "test"))
    # Robustness on selected classifier, using same unmodified test identities.
    checks={}; ck=out/selected["checkpoint"]
    if ck.suffix==".pt":
        saved=torch.load(ck,map_location="cpu",weights_only=True); m=make_model(saved["config"],False); m.load_state_dict(saved["state"]); m.to(dev)
    else: m=joblib.load(ck)
    for stress in ["dark","blur","lowres"]:
        if ck.suffix==".pt": checks[stress]=eval_model(m,DataLoader(Crops(root,test,stress=stress),batch_size=16),dev)
        else:
            f=[]
            for z in test:
                with Image.open(root/z["path"]) as im:
                    im=im.convert("RGB")
                    if stress=="dark": im=ImageEnhance.Brightness(im).enhance(.45)
                    elif stress=="blur": im=im.filter(ImageFilter.GaussianBlur(2.5))
                    else: im=im.resize((32,32)).resize((160,160))
                    f.append(hog(im))
            checks[stress]=classification(yt,m.predict_proba(np.array(f)))
    json_out(out/"robustness.json",checks)
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--root",default="."); p.add_argument("--mode",choices=["quick","full"],default="quick"); p.add_argument("--device",default="auto"); p.add_argument("--skip-transfer",action="store_true"); p.add_argument("--epochs",type=int); a=p.parse_args()
    benchmark(a.root,a.mode,a.device,a.skip_transfer,a.epochs)
