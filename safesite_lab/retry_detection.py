"""Resume detection only, preserving the completed classifier and original logs."""
from pathlib import Path
import subprocess,sys,os,datetime,json
from .data import json_out

def main():
    root=Path.cwd()
    base=root/'results/safesite_v2'
    out=base/'detection/full'
    state=base/'pipeline_status.json'
    status=json.loads(state.read_text(encoding='utf-8'))
    now=lambda:datetime.datetime.now().isoformat(timespec='seconds')
    if status.get('status')=='running':
        raise RuntimeError('A pipeline is already marked running; check its process first.')
    json_out(base/('pipeline_before_detection_retry_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.json'),status)
    status.update(pid=os.getpid(),status='running',current='full_detection',retry_started=now())
    status.pop('ended',None)
    status.pop('failed_models',None)
    status['stages']['full_detection']={'status':'running','started':now(),'retry':True}
    json_out(state,status)
    def stage(name,args):
        status['current']=name
        status['stages'][name]={'status':'running','started':now()}
        json_out(state,status)
        with (base/'pipeline_stdout.log').open('a',encoding='utf-8') as log,(base/'pipeline_stderr.log').open('a',encoding='utf-8') as err:
            log.write('\nSTART '+name+' '+now()+'\n');log.flush()
            rc=subprocess.call([sys.executable,'-u','-m',*args],cwd=root,stdout=log,stderr=err)
            log.write('\nEND '+name+' '+str(rc)+'\n')
        status['stages'][name].update(status='completed' if rc==0 else 'failed',exit_code=rc,ended=now())
        json_out(state,status)
        return rc
    successes=[]; failures={}
    for model,which in [('yolov8n','yolo'),('faster_rcnn','rcnn')]:
        path=out/f'comparison_{which}.json'
        if not path.exists():
            rc=stage('full_detection_'+which,['safesite_lab.detect','--mode','full','--device','xpu','--which',which])
        else:rc=0
        if rc==0 and path.exists():
            d=json.loads(path.read_text(encoding='utf-8'))
            successes.append(d)
            failures.update(d.get('failed_models',{}))
        else: failures[model]=f'Exit code {rc}; see pipeline_stderr.log'
    if successes:
        models=[m for s in successes for m in s['models']]
        result=dict(successes[0],models=models,selected=max(models,key=lambda m:m['validation']['map50_95'])['name'],failed_models=failures)
        json_out(out/'comparison.json',result)
    status['stages']['full_detection'].update(status='completed' if len(successes)==2 and not failures else 'failed',ended=now())
    status['current']='final_report';json_out(state,status)
    rc=stage('final_report',['safesite_lab.report','--mode','full'])
    status.update(status='completed' if len(successes)==2 and not failures and rc==0 else 'partial_or_failed',failed_models=failures,ended=now())
    json_out(state,status)

if __name__=='__main__':main()
