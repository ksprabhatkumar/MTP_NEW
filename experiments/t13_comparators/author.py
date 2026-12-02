"""Load pinned author code in isolated namespaces; never edit vendor sources.

Explicit adaptations: omit unused optional imports; allocate unused Decompose
centers on CPU; route Mamba to its official unfused/reference implementation.
"""
import ast,hashlib,importlib.abc,importlib.util,json,math,sys,types
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange,repeat
ROOT=Path(__file__).resolve().parents[2]
VENDOR=Path(__file__).parent/'vendor'

def verify_sources():
    records=json.loads((VENDOR/'manifest.json').read_text())
    for row in records:
        content=(VENDOR/row['file']).read_bytes()
        assert hashlib.sha256(content).hexdigest()==row['sha256'] or hashlib.sha256(content.replace(b'\r\n',b'\n')).hexdigest()==row['sha256_lf'],row['file']
    ref=ROOT/'experiments/t11_core_confirmation/reference'
    meta=json.loads((ref/'reference.json').read_text())
    for path,digest in meta['hashes'].items():
        assert hashlib.sha256((ref/Path(path).name).read_bytes()).hexdigest()==digest
    return records

def reference_mamba():
    name='_t13_reference_mamba'
    if name in sys.modules:return sys.modules[name].Mamba
    ref=ROOT/'experiments/t11_core_confirmation/reference'
    env=dict(torch=torch,nn=nn,F=F,math=math,rearrange=rearrange,repeat=repeat,Tensor=torch.Tensor,
             causal_conv1d_fn=None,causal_conv1d_update=None,selective_state_update=None,mamba_inner_fn=None)
    tree=ast.parse((ref/'selective_scan_interface.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='selective_scan_ref')
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(ref/'selective_scan_interface.py'),'exec'),env)
    env['selective_scan_fn']=env['selective_scan_ref']
    tree=ast.parse((ref/'mamba_simple.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Mamba')
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(ref/'mamba_simple.py'),'exec'),env)
    module=types.ModuleType(name);module.Mamba=env['Mamba'];sys.modules[name]=module
    return module.Mamba

class Adapt(ast.NodeTransformer):
    def __init__(self,prefix,relative):self.prefix,self.relative=prefix,relative
    def visit_ImportFrom(self,node):
        if node.level:return node
        mod=node.module or ''
        if self.prefix=='_t13_decompose':
            if mod in ('utils.utils_attention','layers.Embed','reformer_pytorch'):return None
            if mod=='mamba_ssm':node.module='_t13_reference_mamba';return node
        if mod.split('.')[0] in ('models','utils','layers','models_layers','data'):
            node.module=self.prefix+'.'+mod
        return node
    def visit_Import(self,node):
        for alias in node.names:
            if alias.name.split('.')[0] in ('models','utils','layers','models_layers','data'):
                assert alias.asname,'Unscoped author import requires explicit adapter: '+alias.name
                alias.name=self.prefix+'.'+alias.name
        return node
    def visit_Call(self,node):
        node=self.generic_visit(node)
        if self.prefix=='_t13_dynamic' and isinstance(node.func,ast.Attribute) and node.func.attr=='squeeze' and not node.args and not node.keywords:
            # Author squeeze drops the batch dimension for a last batch of one.
            node.args=[ast.Constant(-1)]
        if self.prefix=='_t13_decompose' and self.relative=='modules.py' and isinstance(node.func,ast.Attribute) and node.func.attr=='cuda':
            assert not node.args and not node.keywords
            return node.func.value
        return node

class Loader(importlib.abc.MetaPathFinder,importlib.abc.Loader):
    mapping={'_t13_dynamic':'DynamicWHAR','_t13_decompose':'DecomposeWHAR','_t13_tri':'TRI-HAR'}
    def find_spec(self,fullname,path=None,target=None):
        prefix=fullname.split('.')[0]
        if prefix not in self.mapping:return None
        p=VENDOR/self.mapping[prefix]
        if '.' in fullname:p=p.joinpath(*fullname.split('.')[1:])
        package=p.is_dir();source=p/'__init__.py' if package else p.with_suffix('.py')
        if not package and not source.exists():return None
        spec=importlib.util.spec_from_loader(fullname,self,is_package=package)
        spec.loader_state=(prefix,source,package);return spec
    def create_module(self,spec):return None
    def exec_module(self,module):
        prefix,source,package=module.__spec__.loader_state
        module.__file__=str(source)
        if package:module.__path__=[str(source.parent)];return
        relative=source.relative_to(VENDOR/self.mapping[prefix]).as_posix()
        tree=Adapt(prefix,relative).visit(ast.parse(source.read_text(encoding='utf8')))
        exec(compile(ast.fix_missing_locations(tree),str(source),'exec'),module.__dict__)

def load(repo,module):
    if not any(isinstance(f,Loader) for f in sys.meta_path):sys.meta_path.insert(0,Loader())
    if repo=='decompose':reference_mamba()
    return __import__('_t13_'+repo+'.'+module,fromlist=['*'])
