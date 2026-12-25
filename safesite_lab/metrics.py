"""NumPy-only metrics; avoids unavailable scikit-learn native extensions."""
import numpy as np

def classification(y,p):
    y=np.asarray(y,dtype=int); p=np.asarray(p,float); pred=p.argmax(axis=1)
    cm=np.zeros((2,2),dtype=int); np.add.at(cm,(y,pred),1)
    pr=np.divide(cm.diagonal(),cm.sum(axis=0),out=np.zeros(2),where=cm.sum(axis=0)>0)
    re=np.divide(cm.diagonal(),cm.sum(axis=1),out=np.zeros(2),where=cm.sum(axis=1)>0)
    f=np.divide(2*pr*re,pr+re,out=np.zeros(2),where=pr+re>0)
    z=dict(accuracy=float(np.mean(y==pred)),balanced_accuracy=float(re.mean()),macro_f1=float(f.mean()),precision_helmet=float(pr[0]),recall_helmet=float(re[0]),precision_no_helmet=float(pr[1]),recall_no_helmet=float(re[1]),f1_no_helmet=float(f[1]),support_helmet=int(cm[0].sum()),support_no_helmet=int(cm[1].sum()),confusion_matrix=cm.tolist())
    pos=int(y.sum()); neg=len(y)-pos
    if pos and neg:
        order=np.argsort(-p[:,1],kind="stable"); ys=y[order]; score=p[order,1]
        ends=np.r_[np.flatnonzero(score[:-1]!=score[1:]),len(score)-1]
        tp=np.cumsum(ys)[ends]; fp=ends+1-tp; recall=np.r_[0,tp/pos]; fpr=np.r_[0,fp/neg]
        z["roc_auc"]=float(np.sum(np.diff(fpr)*(recall[:-1]+recall[1:])/2))
        z["pr_auc"]=float(np.sum(np.diff(recall)*tp/(ends+1)))
    return z

def iou(box, boxes):
    b=np.asarray(boxes,float).reshape(-1,4); a=np.asarray(box,float)
    inter=np.maximum(0,np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2])).prod(axis=1)
    area=np.maximum(0,a[2:]-a[:2]).prod()+np.maximum(0,b[:,2:]-b[:,:2]).prod(axis=1)-inter
    return np.divide(inter,area,out=np.zeros_like(inter),where=area>0)

def ap_one(gt,pred,c,t):
    """101-point interpolated AP, one-to-one greedy matching, no crowd flags."""
    truth={k:np.array([b for label,b in v if label==c],float).reshape(-1,4) for k,v in gt.items()}
    n=sum(len(x) for x in truth.values())
    if not n: return float("nan")
    detections=sorted([(score,k,box) for k,v in pred.items() for label,score,box in v if label==c],key=lambda x:-x[0])
    matched={k:set() for k in truth}; tp=[]
    for score,k,box in detections:
        overlaps=iou(box,truth[k]); rest=[i for i in range(len(overlaps)) if i not in matched[k]]
        best=max(rest,key=lambda i:overlaps[i],default=None)
        ok=best is not None and overlaps[best]>=t
        if ok: matched[k].add(best)
        tp.append(int(ok))
    if not tp: return 0.0
    tp=np.cumsum(tp); recall=tp/n; precision=tp/np.arange(1,len(tp)+1)
    return float(np.mean([max(precision[recall>=r],default=0.) for r in np.linspace(0,1,101)]))

def detection(gt,pred):
    a=np.array([[ap_one(gt,pred,c,t) for t in np.arange(.5,.951,.05)] for c in (0,1)])
    return dict(map50=float(np.nanmean(a[:,0])),map50_95=float(np.nanmean(a)),ap50_helmet=float(a[0,0]),ap50_no_helmet=float(a[1,0]),images=len(gt))
