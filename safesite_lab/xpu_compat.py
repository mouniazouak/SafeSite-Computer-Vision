"""Narrow compatibility bridge for torchvision operators without native XPU kernels.
CPU ROI Align remains differentiable through Tensor.to copies. Never moves an entire model to CPU.
"""
import gc
import torch
import torchvision
from torchvision.ops import boxes as box_ops
from torchvision.ops import poolers

_enabled=False

def enable_xpu_detection_ops():
    global _enabled
    if _enabled: return ["NMS", "ROIAlign"]
    bridges=[]
    if not torch._C._dispatch_has_kernel_for_dispatch_key("torchvision::nms","XPU"):
        native=box_ops.nms
        def nms(boxes,scores,iou_threshold):
            if boxes.device.type=="xpu":
                return native(boxes.cpu(),scores.cpu(),iou_threshold).to(boxes.device)
            return native(boxes,scores,iou_threshold)
        box_ops.nms=nms
        torchvision.ops.nms=nms
        bridges.append("NMS")
    if not torch._C._dispatch_has_kernel_for_dispatch_key("torchvision::roi_align","XPU") or not torch._C._dispatch_has_kernel_for_dispatch_key("torchvision::_roi_align_backward","XPU"):
        native_roi=poolers.roi_align
        def roi_align(input, boxes, output_size, spatial_scale=1.0,sampling_ratio=-1,aligned=False):
            if input.device.type=="xpu":
                original=input.device
                b=[v.to("cpu") for v in boxes] if isinstance(boxes,list) else boxes.to("cpu")
                return native_roi(input.to("cpu"),b,output_size,spatial_scale,sampling_ratio,aligned).to(original)
            return native_roi(input,boxes,output_size,spatial_scale,sampling_ratio,aligned)
        poolers.roi_align=roi_align
        torchvision.ops.roi_align=roi_align
        bridges.append("ROIAlign")
    _enabled=True
    return bridges

def release_accelerator(dev):
    gc.collect()
    if dev.type=="xpu":
        try: torch.xpu.empty_cache()
        except RuntimeError as exc: print("XPU cache cleanup failed:",exc,flush=True)
    elif dev.type=="cuda": torch.cuda.empty_cache()
