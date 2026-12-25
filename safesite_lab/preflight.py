import importlib,sys
from pathlib import Path
def main():
    missing=[]
    for name in ["torch","torchvision","numpy","PIL","joblib","matplotlib"]:
        try: m=importlib.import_module(name); print(name,getattr(m,"__version__","OK"))
        except Exception as e: missing.append(name); print(name,"FAILED",repr(e))
    if missing: raise SystemExit("Missing or broken modules: "+", ".join(missing))
    import torch
    print("Python",sys.executable,"CUDA",torch.cuda.is_available(),"XPU",hasattr(torch,"xpu") and torch.xpu.is_available())
    required=Path("results/cleaning/clean_manifest.csv")
    if not required.is_file(): raise SystemExit("Missing "+str(required))
if __name__=="__main__": main()
