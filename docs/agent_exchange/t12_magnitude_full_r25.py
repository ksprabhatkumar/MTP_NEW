"""One magnitude-only full recovery; original numerical code and gates intact."""
import argparse,ast,faulthandler,inspect,json,os,subprocess,sys,time,traceback,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/t12_representation_workstation_r3/magnitude'
RAW=ROOT/'results/t12_representation_workstation_r2/raw'

def write(p,v):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8');os.replace(tmp,p)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))

def reserve(out):
    out.mkdir(parents=True,exist_ok=False);token=uuid.uuid4().hex
    write(out/'reservation.json',dict(token=token));return token

def worker(out):
    faulthandler.enable(all_threads=True)
    stage=out/'first_epoch_stages.jsonl'
    def mark(value):
        with stage.open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(time=time.time(),pid=os.getpid(),stage=value))+'\n');f.flush();os.fsync(f.fileno())
        print('STAGE',value,flush=True)
    mark('import_runner_enter')
    sys.path.insert(0,str(ROOT))
    from experiments.t12_representation import run
    mark('import_runner_return')
    source,start=inspect.getsourcelines(run.run_job)
    needles=('seed_all(',"latest=",'for epoch in range','loss,parts,logits=','loss.backward()',"ideal,_,_=",'atomic_torch(latest',"atomic_json(path/'heartbeat.json'",'print(f')
    lines={start+i:line.strip() for i,line in enumerate(source) if any(n in line for n in needles)}
    seen=set();first_job=None
    watched={run.main.__code__,run.build_fold.__code__,run.run_job.__code__,run.configure.__code__}
    def trace(frame,event,arg):
        nonlocal first_job
        if frame.f_code not in watched:return None
        if event in ('call','return','exception'):
            mark(frame.f_code.co_name+':'+event)
        if frame.f_code==run.run_job.__code__ and event=='line':
            if first_job is None:first_job=str(frame.f_locals.get('path'))
            number=frame.f_lineno
            if number in lines and number not in seen:
                seen.add(number);mark('enter '+lines[number])
                # This line follows latest/heartbeat writes. Disable tracing
                # for remaining epochs/jobs so scientific throughput is normal.
                if lines[number].startswith('print(f'):
                    mark('first_epoch_checkpoint_and_heartbeat_written; tracing_disabled')
                    sys.settrace(None);return None
        return trace
    sys.argv=['experiments.t12_representation.run','--stage','full','--output',str(out/'full'),'--preflight',str(BASE/'preflight/preflight.json'),'--smoke-receipt',str(BASE/'smoke/receipt.json'),'--confirm-full','SMOKE_REVIEWED_BY_USER']
    sys.settrace(trace)
    try:run.main()
    finally:sys.settrace(None)
    mark('full_runner_returned')

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-root',required=True);p.add_argument('--detach',action='store_true');p.add_argument('--token');p.add_argument('--worker',action='store_true');a=p.parse_args()
    out=Path(a.output_root).resolve()
    if a.worker:return worker(out)
    if a.detach:
        token=reserve(out)
        args=[sys.executable,'-X','faulthandler','-u',str(Path(__file__).resolve()),'--output-root',str(out),'--token',token]
        options=dict(cwd=ROOT,stdin=subprocess.DEVNULL)
        if os.name=='nt':options['creationflags']=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP
        else:options['start_new_session']=True
        with (out/'supervisor.log').open('x',encoding='utf8') as log:child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,**options)
        write(out/'launch.json',dict(pid=child.pid,command=args));print(json.dumps(dict(pid=child.pid,status=str(out/'status.json'))));return
    token=a.token if a.token else reserve(out)
    assert read(out/'reservation.json')['token']==token
    with (out/'started.json').open('x',encoding='utf8') as f:json.dump(dict(pid=os.getpid()),f)
    sys.path.insert(0,str(ROOT))
    from experiments.t12_representation.common import queue_lock,inventory,data_hashes
    with queue_lock(ROOT/'results/.t12_batch.lock'),queue_lock(ROOT/'results/.t11_supervisor.lock'):
        try:
            raw=read(RAW/'full/receipt.json')
            assert raw['passed'] and raw['jobs_passed']==90 and read(RAW/'full/audit.json')['passed'] and read(RAW/'full/target_evaluation/audit.json')['passed']
            smoke=read(BASE/'smoke/receipt.json');pre=read(BASE/'preflight/preflight.json')
            assert smoke['passed'] and smoke['jobs_passed']==20 and pre['passed'] and pre['cases']==20
            assert smoke['fingerprint']==pre['fingerprint'] and read(BASE/'smoke/audit.json')['passed']
            assert inventory()==smoke['fingerprint']['sources'] and data_hashes()==smoke['fingerprint']['data']
            assert not list((BASE/'full/jobs').glob('*/result.json')),'Magnitude completed jobs now exist: stop for reuse review'
            assert not list((BASE/'full/jobs').glob('*/latest.pt')),'Magnitude checkpoints now exist: stop for resume review'
            assert not (out/'full').exists()
            env=os.environ.copy();env['MTP_T12_REPRESENTATION']='magnitude';env['PYTHONFAULTHANDLER']='1'
            command=[sys.executable,'-X','faulthandler','-u',str(Path(__file__).resolve()),'--output-root',str(out),'--worker']
            with (out/'worker.log').open('x',encoding='utf8') as log:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                write(out/'status.json',dict(state='running',pid=os.getpid(),child_pid=child.pid,command=command,raw_rerun=False))
                rc=child.wait()
            write(out/'child_exit.json',dict(returncode=rc,hex=f'0x{rc & 0xffffffff:08X}'))
            assert rc==0,f'Magnitude worker failed with {rc}; no automatic retry'
            receipt=read(out/'full/receipt.json');target=read(out/'full/target_evaluation/audit.json')
            assert receipt['passed'] and receipt['jobs_passed']==90 and receipt['fingerprint']==smoke['fingerprint']
            assert read(out/'full/audit.json')['passed'] and target['passed'] and target['primary_rows']==270 and target['paired_contrasts']==243
            write(out/'status.json',dict(state='complete',magnitude_jobs=90,raw_jobs_reused=90,receipt=str(out/'full/receipt.json')))
        except BaseException:
            write(out/'status.json',dict(state='failed',error=traceback.format_exc(),raw_rerun=False));raise

if __name__=='__main__':main()
