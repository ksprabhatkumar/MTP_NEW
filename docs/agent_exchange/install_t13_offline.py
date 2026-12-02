"""Verified offline T13 additions to the existing workstation environment."""
import argparse,hashlib,json,platform,subprocess,sys
from pathlib import Path
from importlib.metadata import version

def main():
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parents[2]
    bundle=root/'dependency_bundles/t13_windows_py311_r28'
    manifest=json.loads((bundle/'manifest.json').read_text())
    assert sys.version_info[:2]==(3,11),'Use existing Python 3.11 Prabhat'
    assert platform.system()=='Windows' and platform.machine().lower() in ('amd64','x86_64'),'Bundle is Windows x64 only'
    before=version('torch');assert before=='2.5.1+cu121',f'Unexpected torch: {before}'
    for name,expected in manifest['wheels'].items():
        assert hashlib.sha256((bundle/name).read_bytes()).hexdigest()==expected,f'Wheel missing/corrupt: {name}'
    for name in ('scipy','sympy','numpy','packaging','mpmath'):
        print('Existing prerequisite:',name,version(name),flush=True)
    print('All five wheel checksums verified; torch',before,flush=True)
    if a.verify_only:return
    subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--find-links',str(bundle),'-r',str(root/'experiments/t13_comparators/requirements.txt')],check=True)
    assert version('torch')==before,'PyTorch changed unexpectedly'
    for name,expected in manifest['versions'].items():assert version(name)==expected,(name,version(name))
    subprocess.run([sys.executable,'-m','pip','check'],check=True)
    import torch,einops,e3nn,yaml,opt_einsum,opt_einsum_fx
    assert torch.cuda.is_available(),'CUDA unavailable; stop before smoke'
    print('OFFLINE SETUP PASSED:',torch.__version__,torch.cuda.get_device_name(),flush=True)

if __name__=='__main__':main()
