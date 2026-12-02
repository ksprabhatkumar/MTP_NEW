"""Isolated smoke supervisor: stop on any failed child; never launch full."""
import argparse,json,subprocess,sys,time,traceback
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[2];out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
    def save(name,value):(out/name).write_text(json.dumps(value,indent=2)+'\n')
    phases=[('dependencies',[sys.executable,'-m','pip','check']),
            ('contracts',[sys.executable,'-m','unittest','experiments.t13_comparators.test_contract']),
            ('checks',[sys.executable,'-m','experiments.t13_comparators.check','--device','cuda','--output',str(out/'checks')]),
            ('smoke',[sys.executable,'-m','experiments.t13_comparators.run','--stage','smoke','--checks',str(out/'checks/checks.json'),'--output',str(out/'smoke')]),
            ('audit',[sys.executable,'-m','experiments.t13_comparators.audit','--stage','smoke','--output',str(out/'smoke')])]
    exits=[]
    try:
        for phase,command in phases:
            save('status.json',dict(state='running',phase=phase,full_authorized=False))
            started=time.perf_counter()
            with (out/f'{phase}.log').open('w',encoding='utf8') as log:
                child=subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
            exits.append(dict(phase=phase,command=command,returncode=child.returncode,seconds=time.perf_counter()-started));save('child_exits.json',exits)
            if child.returncode:raise RuntimeError(f'{phase} failed ({child.returncode}); see {out/str(phase+".log")}')
        save('status.json',dict(state='complete',smoke_jobs=18,full_authorized=False))
    except BaseException:
        save('status.json',dict(state='failed',full_authorized=False,error=traceback.format_exc()));raise
if __name__=='__main__':main()
