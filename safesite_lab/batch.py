"""Run final experiments sequentially; keep progress and logs after the chat ends."""
from pathlib import Path
import json,sys,subprocess,os,datetime
from .data import json_out

def main():
    root=Path.cwd(); base=root/"results"/"safesite_v2"; base.mkdir(parents=True,exist_ok=True)
    state=base/"pipeline_status.json"
    status={"pid":os.getpid(),"status":"running","stages":{},"started":datetime.datetime.now().isoformat(timespec="seconds")}
    def step(name,args):
        status["current"]=name; status["stages"][name]={"status":"running","started":datetime.datetime.now().isoformat(timespec="seconds")}
        json_out(state,status); print("START",name,flush=True)
        code=subprocess.call([sys.executable,"-u","-m",*args],cwd=root)
        status["stages"][name].update(status="completed" if code==0 else "failed",exit_code=code,ended=datetime.datetime.now().isoformat(timespec="seconds"))
        json_out(state,status); print("END",name,code,flush=True); return code==0
    try:
        if not (root/"data/safesite_v2/summary.json").exists():
            if not step("prepare",["safesite_lab.data"]): raise RuntimeError("Data preparation failed")
        step("quick_report",["safesite_lab.report","--mode","quick"])
        ok1=step("full_classification",["safesite_lab.classify","--mode","full","--device","auto"])
        step("classification_report",["safesite_lab.report","--mode","full"])
        ok2=step("full_detection",["safesite_lab.detect","--mode","full","--device","xpu"])
        ok3=step("final_report",["safesite_lab.report","--mode","full"])
        failures={}
        for task in ("classification","detection"):
            result=base/task/"full"/"comparison.json"
            if result.exists(): failures.update(json.loads(result.read_text())["failed_models"])
            else: failures[task]="No full comparison file"
        status["failed_models"]=failures
        status["status"]="completed" if ok1 and ok2 and ok3 and not failures else "partial_or_failed"
    except Exception as e:
        status.update(status="failed",error=repr(e)); raise
    finally:
        status["ended"]=datetime.datetime.now().isoformat(timespec="seconds")
        json_out(state,status)
if __name__=="__main__": main()
