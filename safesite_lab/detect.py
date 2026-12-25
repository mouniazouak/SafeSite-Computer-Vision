"""YOLOv8n vs Faster R-CNN MobileNetV3-FPN using the same split and AP evaluator."""
import argparse, json, random, time, gc
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms,models
from .data import rows, json_out, smoke_groups, SEED
from .metrics import detection
from .classify import device,seed_all,sync
from .xpu_compat import enable_xpu_detection_ops, release_accelerator

class Voc(Dataset):
    def __init__(self,root,records,train=False): self.root=Path(root); self.r=records; self.train=train
    def __len__(self): return len(self.r)
    def __getitem__(self,i):
        r=self.r[i]
        with Image.open(self.root/r["path"]) as im: im=im.convert("RGB")
        w,h=im.size; boxes=[]; lab=[]
        for line in (self.root/r["label_path"]).read_text().splitlines():
            c,x,y,bw,bh=map(float,line.split())
            boxes.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]); lab.append(int(c)+1)
        b=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4); labels=torch.tensor(lab,dtype=torch.int64)
        b[:,0::2].clamp_(0,w); b[:,1::2].clamp_(0,h)
        if self.train and random.random()<.5:
            im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT); b[:,[0,2]]=w-b[:,[2,0]]
        return transforms.functional.to_tensor(im),{"boxes":b,"labels":labels},r["path"]

def collate(batch): return tuple(zip(*batch))
def model_rcnn(pretrained=True,compact=False):
    # The XPU compatibility layer bridges missing native kernels where necessary.
    api=models.detection
    if pretrained:
        m=api.fasterrcnn_mobilenet_v3_large_320_fpn(weights=api.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT,box_detections_per_img=300 if compact else 100,box_score_thresh=.001)
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        m.roi_heads.box_predictor=FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features,3)
    else:
        m=api.fasterrcnn_mobilenet_v3_large_320_fpn(weights=None,weights_backbone=None,num_classes=3,box_detections_per_img=300 if compact else 100,box_score_thresh=.001)
    if compact:
        m.transform.min_size=(224,)
        m.transform.max_size=384
        m.rpn._pre_nms_top_n={"training":600,"testing":600}
        m.rpn._post_nms_top_n={"training":300,"testing":300}
        for p in m.backbone.parameters(): p.requires_grad=False
    return m

def truth(root, records):
    result={}
    for r in records:
        w,h=int(r["width"]),int(r["height"]); objects=[]
        for line in (root/r["label_path"]).read_text().splitlines():
            c,x,y,bw,bh=map(float,line.split()); objects.append((int(c),[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]))
        result[r["path"]]=objects
    return result

def eval_rcnn(m,root,records,dev):
    loader=DataLoader(Voc(root,records),batch_size=1,collate_fn=collate,num_workers=0)
    m.eval(); pred={}; elapsed=0
    with torch.inference_mode():
        for imgs,_,keys in loader:
            x=[im.to(dev) for im in imgs]; sync(dev); start=time.perf_counter(); out=m(x); sync(dev); elapsed+=time.perf_counter()-start
            for k,o in zip(keys,out): pred[k]=[(int(l)-1,float(s),b.tolist()) for b,l,s in zip(o["boxes"].cpu(),o["labels"].cpu(),o["scores"].cpu())]
    return dict(detection(truth(root,records),pred),inference_ms_per_image=elapsed*1000/len(records)),pred

def eval_yolo(m,root,records,dev,compact=False):
    pred={}; elapsed=0
    for r in records:
        start=time.perf_counter()
        o=m.predict(str(root/r["path"]),imgsz=224 if compact else 320,conf=.001,iou=.5,max_det=300 if compact else 100,device=dev,verbose=False)[0]
        pred[r["path"]]=[(int(c),float(s),b.tolist()) for c,s,b in zip(o.boxes.cls.cpu(),o.boxes.conf.cpu(),o.boxes.xyxy.cpu())]
        elapsed+=time.perf_counter()-start
    return dict(detection(truth(root,records),pred),end_to_end_ms_per_image=elapsed*1000/len(records)),pred

def run(root,mode="quick",detector_device="auto",epochs_override=None,which="both"):
    root=Path(root).resolve(); out=root/"results"/"safesite_v2"/"detection"/mode; out.mkdir(parents=True,exist_ok=True)
    records=rows(root/"data"/"safesite_v2"/"images.csv"); q=mode=="quick"
    epochs=epochs_override or (1 if q else 25); rng=random.Random(SEED)
    subsets={}; diag=smoke_groups(records) if q else None
    for s,cap in [("train",80),("val",30),("test",30)]:
        r=[r for r in records if r["split"]==s] if not q or s=="train" else [r for r in records if r["split"]=="val" and r["group"] in diag[0 if s=="val" else 1]]; rng.shuffle(r); subsets[s]=r[:cap] if q else r
    # YOLO determines labels by replacing /images/ with /labels/.
    for s,rr in subsets.items(): (out/f"{s}.txt").write_text("\n".join((root/r["path"]).as_posix() for r in rr)+"\n",encoding="utf-8")
    yaml=out/"dataset.yaml"; yaml.write_text("path: "+json.dumps(out.as_posix())+"\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames: {0: helmet, 1: no_helmet}\n",encoding="utf-8")
    policy = root/"results"/"safesite_v2"/"device_policy.json"
    # The already-running batch process passed CPU originally; honor the new user preference at the next stage.
    if mode=="full" and policy.exists():
        requested=json.loads(policy.read_text(encoding="utf-8")).get("detector_device")
        if requested: detector_device=requested
    if detector_device not in ("cpu","cuda","xpu","auto"): raise ValueError("Invalid detector device")
    dev=device(detector_device)
    if dev.type=="xpu" and not torch.xpu.is_available(): raise RuntimeError("Requested XPU unavailable")
    yd="0" if dev.type=="cuda" else "xpu:0" if dev.type=="xpu" else "cpu"
    bridges=enable_xpu_detection_ops() if dev.type=="xpu" else []
    compact=dev.type=="xpu"
    if compact:
        from .xpu_detection_hybrid import enable_hybrid
        if which in ("both","yolo"): enable_hybrid("yolo")
        if which in ("both","rcnn"): enable_hybrid("rcnn")
        bridges += ["YOLO loss/assignment, NMS and validation metrics on CPU","RCNN proposal filtering, target matching, ROI pooling, losses and postprocessing on CPU"]
    settings=dict(compact=compact,imgsz=224 if compact else 320,backbone_frozen=compact,epochs=epochs,batch=1 if compact else 2,max_det=300 if compact else 100)
    json_out(out/"device_plan.json",dict(training_device=str(dev),cpu_compatibility_ops=bridges,model_cpu_fallback=False,settings=settings))
    print("Detector training device:",dev,"CPU compatibility operations:",bridges,flush=True)
    finalists=[]; errors={}
    if which in ("both","yolo"):
        try:
            from ultralytics import YOLO
            seed_all(); start=time.perf_counter(); m=YOLO("yolov8n.pt")
            m.train(data=str(yaml),epochs=epochs,imgsz=settings["imgsz"],batch=settings["batch"],workers=0,device=yd,amp=not compact,seed=SEED,project=str(out),name="yolo_train",exist_ok=False,patience=5,verbose=True,plots=not compact,max_det=settings["max_det"],**(dict(freeze=10,mosaic=0.,mixup=0.,deterministic=False,cache=False) if compact else {}))
            best=Path(m.trainer.best)
            import shutil
            ck=out/"yolov8n.pt"; shutil.copyfile(best,ck)
            m=YOLO(str(ck)); val,_=eval_yolo(m,root,subsets["val"],yd,compact)
            finalists.append(dict(name="yolov8n",validation=val,checkpoint=ck.name,seconds=time.perf_counter()-start,device=str(dev),cpu_compatibility_ops=bridges))
            del m; release_accelerator(dev)
        except Exception as exc:
            errors["yolov8n"]=repr(exc); print("YOLO failed:",exc,flush=True)
            if "m" in locals(): del m
            release_accelerator(dev)
    if which in ("both","rcnn"):
        try:
            seed_all(); m=model_rcnn(True,compact).to(dev); start=time.perf_counter()
            dl=DataLoader(Voc(root,subsets["train"],True),batch_size=1,shuffle=True,collate_fn=collate,num_workers=0,generator=torch.Generator().manual_seed(SEED))
            opt=torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=.0025,momentum=.9,weight_decay=.0005)
            best=-1.; stale=0; history=[]
            for epoch in range(epochs):
                m.train(); total=0
                for batch_index,(imgs,targets,_) in enumerate(dl,1):
                    if batch_index % 100 == 0: print("RCNN batch",epoch+1,batch_index,"/",len(dl),flush=True)
                    opt.zero_grad(set_to_none=True); loss=sum(m([x.to(dev) for x in imgs],[{k:v.to(dev) for k,v in t.items()} for t in targets]).values()); loss.backward(); opt.step(); total+=float(loss.item())
                val,_=eval_rcnn(m,root,subsets["val"],dev); history.append(dict(epoch=epoch+1,loss=total/len(dl),**val)); print("RCNN",epoch+1,val,flush=True)
                if val["map50_95"]>best+1e-6:
                    best=val["map50_95"]; best_val=val; stale=0; torch.save({k:v.detach().cpu() for k,v in m.state_dict().items()},out/"faster_rcnn.pt")
                else: stale+=1
                json_out(out/"faster_rcnn_history.json",history)
                if stale>=5: break
            json_out(out/"faster_rcnn_history.json",history)
            finalists.append(dict(name="faster_rcnn",validation=best_val,checkpoint="faster_rcnn.pt",seconds=time.perf_counter()-start,device=str(dev),cpu_compatibility_ops=bridges))
            del m,opt,loss; release_accelerator(dev)
        except Exception as exc:
            errors["faster_rcnn"]=repr(exc); print("RCNN failed:",exc,flush=True)
            if "m" in locals(): del m
            release_accelerator(dev)
    if not finalists:
        json_out(out/"failed.json",errors); raise RuntimeError("No detector trained; see failed.json")
    best=max(finalists,key=lambda v:v["validation"]["map50_95"])
    json_out(out/("selection_before_test.json" if which=="both" else f"selection_before_test_{which}.json"),dict(selected=best["name"],criterion="validation mAP50:95",failed_models=errors))
    for item in finalists:
        if item["name"]=="yolov8n":
            from ultralytics import YOLO
            score,pred=eval_yolo(YOLO(str(out/item["checkpoint"])),root,subsets["test"],yd,compact)
        else:
            m=model_rcnn(False,compact); m.load_state_dict(torch.load(out/item["checkpoint"],map_location="cpu",weights_only=True)); m.to(dev); score,pred=eval_rcnn(m,root,subsets["test"],dev)
        item["test"]=score; json_out(out/(item["name"]+"_test_predictions.json"),pred)
    result=dict(mode=mode,selected=best["name"],models=finalists,failed_models=errors,counts={k:len(v) for k,v in subsets.items()},device=str(dev),cpu_compatibility_ops=bridges,seed=SEED,holdout_origin="validation diagnostic pool" if q else "test")
    result["settings"]=settings
    json_out(out/("comparison.json" if which=="both" else f"comparison_{which}.json"),result); return result
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--root",default="."); p.add_argument("--mode",choices=["quick","full"],default="quick"); p.add_argument("--device",default="auto"); p.add_argument("--epochs",type=int); p.add_argument("--which",choices=["both","yolo","rcnn"],default="both"); a=p.parse_args()
    run(a.root,a.mode,a.device,a.epochs,a.which)
