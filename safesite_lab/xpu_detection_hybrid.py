"""Local Intel XPU compatibility for detection's index-heavy operations.
Neural layers stay on GPU; CPU transfers remain differentiable for loss/pooling.
"""
import copy
import functools
import torch

def _move(x,device):
    if isinstance(x,torch.Tensor):return x.to(device)
    if isinstance(x,dict):return {k:_move(v,device) for k,v in x.items()}
    if isinstance(x,list):return [_move(v,device) for v in x]
    if isinstance(x,tuple):return tuple(_move(v,device) for v in x)
    return x

def _find(x):
    if isinstance(x,torch.Tensor):return x.device if x.device.type=='xpu' else None
    if isinstance(x,(dict,list,tuple)):
        for v in (x.values() if isinstance(x,dict) else x):
            d=_find(v)
            if d is not None:return d
    return None

def _wrap(fn,method=True,output_cpu=False):
    @functools.wraps(fn)
    def call(*args,**kwargs):
        prefix=args[:1] if method else ()
        rest=args[1:] if method else args
        dev=_find((rest,kwargs))
        if dev is None:return fn(*args,**kwargs)
        result=fn(*prefix,*_move(rest,'cpu'),**_move(kwargs,'cpu'))
        return result if output_cpu else _move(result,dev)
    return call

_enabled=set()
def enable_hybrid(which):
    if which in _enabled:return
    if which=='yolo':
        from ultralytics.utils.loss import v8DetectionLoss
        from ultralytics.utils import nms
        original=v8DetectionLoss.__call__
        @functools.wraps(original)
        def loss(self,preds,batch):
            if self.device.type!='xpu':return original(self,preds,batch)
            gpu=self.device
            if not hasattr(self,'_cpu_criterion'):
                shadow=copy.copy(self)
                shadow.device=torch.device('cpu')
                shadow.stride=self.stride.cpu()
                shadow.proj=self.proj.cpu()
                shadow.bbox_loss=copy.deepcopy(self.bbox_loss).cpu()
                shadow.assigner=copy.deepcopy(self.assigner).cpu()
                shadow.bce=copy.deepcopy(self.bce).cpu()
                shadow.class_weights=_move(self.class_weights,'cpu')
                self._cpu_criterion=shadow
            return _move(original(self._cpu_criterion,_move(preds,'cpu'),_move(batch,'cpu')),gpu)
        v8DetectionLoss.__call__=loss
        nms.non_max_suppression=_wrap(nms.non_max_suppression,method=False,output_cpu=True)
        from ultralytics.models.yolo.detect.val import DetectionValidator
        update=DetectionValidator.update_metrics
        def update_cpu(self,preds,batch):
            if self.device.type!='xpu':return update(self,preds,batch)
            dev=self.device
            self.device=torch.device('cpu')
            try:return update(self,_move(preds,'cpu'),_move(batch,'cpu'))
            finally:self.device=dev
        DetectionValidator.update_metrics=update_cpu
    elif which=='rcnn':
        from torchvision.models.detection.rpn import RegionProposalNetwork
        from torchvision.models.detection import roi_heads
        from torchvision.ops.poolers import MultiScaleRoIAlign
        for name in ('filter_proposals','assign_targets_to_anchors','compute_loss'):
            setattr(RegionProposalNetwork,name,_wrap(getattr(RegionProposalNetwork,name)))
        for name in ('select_training_samples','postprocess_detections'):
            setattr(roi_heads.RoIHeads,name,_wrap(getattr(roi_heads.RoIHeads,name)))
        roi_heads.fastrcnn_loss=_wrap(roi_heads.fastrcnn_loss,method=False)
        MultiScaleRoIAlign.forward=_wrap(MultiScaleRoIAlign.forward)
    else:raise ValueError(which)
    _enabled.add(which)
