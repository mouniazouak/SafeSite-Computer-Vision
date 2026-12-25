"""Device selection compatible with the TP5VAC XPU workflow."""
from __future__ import annotations


def get_device(name: str = "auto"):
    import torch
    if name == "cpu":
        return torch.device("cpu")
    if name == "xpu":
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            raise RuntimeError("XPU indisponible")
        return torch.device("xpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponible")
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def report() -> dict:
    import torch
    info = {"torch_version": getattr(torch, "__version__", None), "xpu_namespace": hasattr(torch, "xpu"), "xpu_available": False, "xpu_device_count": 0}
    if info["xpu_namespace"]:
        try:
            info["xpu_available"] = bool(torch.xpu.is_available())
            info["xpu_device_count"] = int(torch.xpu.device_count()) if info["xpu_available"] else 0
        except Exception as exc:
            info["xpu_error"] = repr(exc)
    return info
