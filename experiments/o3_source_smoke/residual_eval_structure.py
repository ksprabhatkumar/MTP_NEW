"""No-inference structural preflight for a separately approved target read.

This module is prepared for later review and must not be run as part of the
offline contract work. It only checks manifested bytes, source normalization,
window keys, labels, masks and normalized inputs; it does not load a model or
compute metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .residual_eval_loader import ARMS, CONDITIONS, SUBJECTS, SEEDS, load_paired_condition

CONFIRM="TARGET_STRUCTURE_REVIEWED_BY_USER"
APPROVED_MANIFEST_SHA256="DD027DCD8D5AEE2294129E50C0BADBC415C500A9B1B5D5A8B45ADB05CB350CBB"


def _read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def _array_sha(value):
    if torch.is_tensor(value): value=value.detach().cpu().contiguous().numpy()
    arr=np.ascontiguousarray(value)
    h=hashlib.sha256()
    h.update(str(arr.dtype).encode('ascii')); h.update(str(arr.shape).encode('ascii')); h.update(arr.tobytes())
    return h.hexdigest()


def run(manifest_path, inventory_path, project_root, output, confirmation):
    if confirmation!=CONFIRM:
        raise PermissionError(f'explicit structural review token required: --confirm-structure {CONFIRM}')
    root=Path(project_root).expanduser().resolve()
    manifest_path=Path(manifest_path).expanduser().resolve()
    inventory_path=Path(inventory_path).expanduser().resolve()
    out=Path(output).expanduser().resolve()
    if not root.is_dir() or not manifest_path.is_file() or not inventory_path.is_file():
        raise FileNotFoundError('project root, manifest, and inventory receipt are all required')
    if out.exists(): raise FileExistsError(f'structural output must be fresh: {out}')
    out.mkdir(parents=True,exist_ok=False)
    stage='manifest and inventory gate'
    partial=[]
    try:
        manifest_hash=_sha(manifest_path)
        if manifest_hash.lower()!=APPROVED_MANIFEST_SHA256.lower():
            raise ValueError(f'approved manifest SHA-256 mismatch: {manifest_hash}')
        manifest=_read(manifest_path); inventory=_read(inventory_path)
        if inventory.get('manifest_sha256','').lower()!=manifest_hash.lower():
            raise ValueError('manifest hash does not match inventory receipt')
        if (inventory.get('passed_inventory_presence') is not True or inventory.get('record_count')!=34
                or inventory.get('nonempty_count')!=34 or inventory.get('unique_path_count')!=34
                or inventory.get('role_counts')!={'original_log':17,'cached_npz':17}):
            raise ValueError('inventory receipt is not a passing 34-file/17+17 inventory')
        expected={}
        for group in manifest.get('target_artifact_map',[]):
            for artifact in group.get('recordings',[]):
                for role,key in (('original_log','original_expected_path'),('cached_npz','cached_expected_path')):
                    rel=Path(artifact[key]).as_posix()
                    if rel in expected: raise ValueError(f'duplicate manifested file: {rel}')
                    expected[rel]=(role,artifact,int(group['heldout_subject']),group['condition'])
        rows=inventory.get('records',[])
        if len(expected)!=34 or len(rows)!=34 or len({r.get('path','').casefold() for r in rows})!=34:
            raise ValueError('manifest/inventory does not reconcile to 34 unique file records')
        by_path={r['path']:(r['role'],r) for r in rows}
        if set(by_path)!=set(expected): raise ValueError('inventory paths differ from manifested paths')
        stage='inventory hash continuity'
        for rel,(role,artifact,subject,condition) in expected.items():
            observed_role,row=by_path[rel]
            if observed_role!=role or not row.get('exists') or not row.get('nonempty'):
                raise ValueError(f'inventory role/presence gate failed: {rel}')
            if int(row.get('expected_windows',-1))!=int(artifact['expected_windows']):
                raise ValueError(f'inventory count differs from manifest: {rel}')
            if row.get('historical_identity_verified') is not False or not row.get('first_observed_sha256'):
                raise ValueError(f'inventory provenance fields are incomplete: {rel}')
            path=(root/rel).resolve()
            if not path.is_relative_to(root): raise ValueError(f'path escapes project root: {rel}')
            if _sha(path).lower()!=row['first_observed_sha256'].lower():
                raise ValueError(f'file changed since inventory baseline: {rel}')
        groups=[]
        stage='27 paired structures'
        if len(manifest.get('target_artifact_map',[]))!=9:
            raise ValueError('expected nine subject/condition groups')
        for subject in SUBJECTS:
            for condition in CONDITIONS:
                group=[g for g in manifest['target_artifact_map']
                       if g.get('heldout_subject')==subject and g.get('condition')==condition]
                if len(group)!=1: raise ValueError(f'missing or duplicate group: {subject}/{condition}')
                for seed in SEEDS:
                    paired=load_paired_condition(manifest,root,root/'dataset/workstation_o1',subject,seed,condition)
                    left,right=paired[ARMS[0]],paired[ARMS[1]]
                    key_tuples=[(int(s),str(c),str(r),int(start)) for s,c,r,start in
                                zip(left['subjects'],left['scenarios'],left['recordings'],left['window_starts'],strict=True)]
                    if len(key_tuples)!=len(set(key_tuples)):
                        raise ValueError(f'duplicate window identity: {subject}/{condition}/seed{seed}')
                    partial.append({'subject':subject,'condition':condition,'seed':seed,
                        'windows':int(len(left['y'])),'recordings_in_manifest_order':list(dict.fromkeys(left['recordings'].tolist())),
                        'keys_sha256':hashlib.sha256(json.dumps(key_tuples,separators=(',',':')).encode()).hexdigest(),
                        'labels_sha256':_array_sha(left['y']),'availability_sha256':_array_sha(left['a']),
                        'normalized_input_sha256':_array_sha(left['x']),
                        'local_graph_inputs_equal':True,'source_normalization_equal':True,
                        'model_inference':False,'scoring':False})
        if len(partial)!=27: raise ValueError(f'expected 27 subject/condition/seed structures, found {len(partial)}')
        stage='cross-seed digest consistency'
        consistency=[]
        digest_fields=('keys_sha256','labels_sha256','availability_sha256','normalized_input_sha256')
        for subject in SUBJECTS:
            for condition in CONDITIONS:
                cell=[r for r in partial if r['subject']==subject and r['condition']==condition]
                if len(cell)!=len(SEEDS): raise ValueError(f'wrong seed count: {subject}/{condition}')
                reference=cell[0]
                for row in cell[1:]:
                    for field in digest_fields:
                        if row[field]!=reference[field]:
                            raise ValueError(f'cross-seed {field} mismatch: {subject}/{condition}/seed{row["seed"]}')
                consistency.append({'subject':subject,'condition':condition,'seeds':list(SEEDS),
                    'consistent_fields':list(digest_fields),'passed':True})
        result={'schema_version':1,'passed':True,'kind':'structural_only_no_model_inference_no_scoring',
          'manifest_path':manifest_path.as_posix(),'manifest_sha256':manifest_hash,
          'inventory_path':inventory_path.as_posix(),'inventory_manifest_sha256':inventory.get('manifest_sha256'),
          'inventory_hash_continuity_passed':True,'file_records_rechecked':34,
          'subject_condition_groups':9,'seed_pair_groups':len(partial),'cross_seed_consistency':consistency,
          'arms':list(ARMS),'target_evaluations':0,'model_inference':False,'scoring':False,'groups':partial,
          'historical_identity_verified':False,
          'provenance_note':'The inventory hash is a first-observed baseline only; continuity does not prove historical training used these bytes.'}
        (out/'structural_preflight.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        return result
    except BaseException as exc:
        failure={'schema_version':1,'passed':False,'stage':stage,'error':repr(exc),
            'manifest_path':manifest_path.as_posix(),'inventory_path':inventory_path.as_posix(),
            'manifest_sha256_observed':_sha(manifest_path) if manifest_path.is_file() else None,
            'partial_seed_pair_groups':partial,'model_inference':False,'scoring':False,
            'target_evaluations':0,'historical_identity_verified':False}
        (out/'failure.json').write_text(json.dumps(failure,indent=2)+'\n',encoding='utf-8')
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True); parser.add_argument('--inventory',required=True)
    parser.add_argument('--project-root',required=True); parser.add_argument('--output',required=True)
    parser.add_argument('--confirm-structure',required=True)
    args=parser.parse_args(argv)
    result=run(args.manifest,args.inventory,args.project_root,args.output,args.confirm_structure)
    print(json.dumps({'passed':result['passed'],'file_records_rechecked':result['file_records_rechecked'],
        'subject_condition_groups':result['subject_condition_groups'],'seed_pair_groups':result['seed_pair_groups'],
        'target_evaluations':result['target_evaluations']}))
    return 0


if __name__=='__main__': raise SystemExit(main())
