from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import torch

from experiments.o3_source_smoke import residual_eval_loader as loader
from o2_features import features


class ResidualEvaluationLoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.cache=self.root/'fixture_cache'
        self.cache.mkdir()
        self.project=self.root/'fixture_project'
        self.cache.mkdir(exist_ok=True)
        self.raw=np.arange(3*50*9*6,dtype=np.float32).reshape(3,50,9,6)/1000
        self.labels=np.asarray([0,4,2],dtype=np.int64)
        self.available=np.ones((3,9),dtype=np.bool_)
        self.starts=np.asarray([0,75,125],dtype=np.int64)
        self._write_cache()
        self.manifest=self._manifest()
        self.mean=torch.zeros((1,1,9,5),dtype=torch.float32)
        self.std=torch.ones((1,1,9,5),dtype=torch.float32)*2
        self._write_source_manifests(self.mean,self.std)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_cache(self, *, raw=None, labels=None, available=None, starts=None, path=None):
        np.savez(path or self.cache/'subject2_ideal.npz',
            x=self.raw if raw is None else raw,
            y=self.labels if labels is None else labels,
            availability=self.available if available is None else available,
            starts=self.starts if starts is None else starts)

    def _manifest(self):
        counts={str(k):int(v) for k,v in enumerate(np.bincount(self.labels,minlength=33)) if v}
        return {'target_data_accessed':False,'target_artifact_map':[{
            'heldout_subject':2,'condition':'ideal','expected_windows':3,
            'recordings':[{'manifest_source':'subject2_ideal.log',
                'cached_expected_path':'dataset/workstation_o1/subject2_ideal.npz',
                'expected_windows':3,'expected_class_counts':counts}]}],
            'window_eligibility':{'stride_samples':25}}

    def _write_source_manifests(self, mean, std):
        for arm in loader.ARMS:
            p=(self.project/'results/o3_residual_fedavg_full_ws_r1'/arm/'fold_02_seed_13'/'source_manifest.json')
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text(__import__('json').dumps({'fold':2,'target_evaluations':0,
                'heldout_test_npz_opened':False,'model':{'arm':arm,'representation':'mag_dot'},
                'counts':{'train_windows':3},
                'normalization':{'source':'all source ideal training clients only',
                    'feature_mode':'mag_dot','windows':3},
                'mean':mean.tolist(),'std':std.tolist()}),encoding='utf-8')

    def test_cached_identity_survives_label_zero_filter_and_uses_saved_normalization(self):
        part=loader.load_condition(self.manifest,2,'ideal',self.cache,self.mean,self.std)
        self.assertEqual(part['window_starts'].tolist(),[0,75,125])
        self.assertEqual(part['y'].tolist(),[0,4,2]) # class ID 0 is original activity label 1, not dropped
        self.assertEqual(part['recordings'].tolist(),['subject2_ideal.log']*3)
        expected=(features(torch.from_numpy(self.raw),'mag_dot')-self.mean)/self.std
        self.assertTrue(torch.equal(part['x'],expected))

    def test_both_arms_get_identical_ordered_inputs_and_saved_fold_norm(self):
        paired=loader.load_paired_condition(self.manifest,self.project,self.cache,2,13,'ideal')
        self.assertEqual(set(paired),set(loader.ARMS))
        loader.assert_paired_inputs(paired['local_repair'],paired['graph_repair'])
        self.assertTrue(torch.equal(paired['local_repair']['x'],paired['graph_repair']['x']))
        self.assertEqual(paired['local_repair']['window_starts'].tolist(),[0,75,125])

    def test_missing_recording_stops_without_fallback(self):
        (self.cache/'subject2_ideal.npz').unlink()
        with self.assertRaises(FileNotFoundError):
            loader.load_condition(self.manifest,2,'ideal',self.cache,self.mean,self.std)
        with self.assertRaises(ValueError):
            loader.load_condition(self.manifest,2,'ideal',None,self.mean,self.std)

    def test_duplicate_recording_allowlist_rejected(self):
        bad=__import__('copy').deepcopy(self.manifest)
        bad['target_artifact_map'][0]['recordings'].append(bad['target_artifact_map'][0]['recordings'][0])
        bad['target_artifact_map'][0]['expected_windows']=6
        with self.assertRaisesRegex(ValueError,'duplicate recording'):
            loader.load_condition(bad,2,'ideal',self.cache,self.mean,self.std)

    def test_recording_allowlist_order_is_preserved(self):
        records=[]
        for src,label,start in [('subject2_mutual4.log',1,75),('subject2_mutual5.log',2,125)]:
            raw=np.zeros((1,50,9,6),dtype=np.float32)
            avail=np.ones((1,9),dtype=np.bool_)
            np.savez(self.cache/f'{Path(src).stem}.npz',x=raw,
                y=np.asarray([label],dtype=np.int64),availability=avail,
                starts=np.asarray([start],dtype=np.int64))
            records.append({'manifest_source':src,
                'cached_expected_path':f'dataset/workstation_o1/{Path(src).stem}.npz',
                'expected_windows':1,'expected_class_counts':{str(label):1}})
        manifest={'target_data_accessed':False,'window_eligibility':{'stride_samples':25},'target_artifact_map':[{
            'heldout_subject':2,'condition':'induced','expected_windows':2,'recordings':records}]}
        part=loader.load_condition(manifest,2,'induced',self.cache,self.mean,self.std)
        self.assertEqual(part['recordings'].tolist(),['subject2_mutual4.log','subject2_mutual5.log'])
        self.assertEqual(part['window_starts'].tolist(),[75,125])

    def test_subject15_mutual4_is_rejected(self):
        manifest={'target_data_accessed':False,'window_eligibility':{'stride_samples':25},'target_artifact_map':[{
            'heldout_subject':15,'condition':'induced','expected_windows':1,
            'recordings':[{'manifest_source':'subject15_mutual4.log',
                'cached_expected_path':'dataset/workstation_o1/subject15_mutual4.npz',
                'expected_windows':1,'expected_class_counts':{'0':1}}]}]}
        with self.assertRaisesRegex(ValueError,'mutual4 is excluded'):
            loader.load_condition(manifest,15,'induced',self.cache,self.mean,self.std)

    def test_nonincreasing_or_misaligned_starts_rejected(self):
        self._write_cache(starts=np.asarray([0,125,75],dtype=np.int64))
        with self.assertRaisesRegex(ValueError,'not increasing'):
            loader.load_condition(self.manifest,2,'ideal',self.cache,self.mean,self.std)
        self._write_cache(starts=np.asarray([0,77,125],dtype=np.int64))
        with self.assertRaisesRegex(ValueError,'stride-aligned'):
            loader.load_condition(self.manifest,2,'ideal',self.cache,self.mean,self.std)

    def test_real_manifest_class_count_contract_uses_metadata_only(self):
        root=Path(__file__).resolve().parents[1]
        v1=json.loads((root/'results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest.json').read_text(encoding='utf-8'))
        v2=json.loads((root/'results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest_v2.json').read_text(encoding='utf-8'))
        audit=json.loads((root/'dataset/workstation_o1/audit.json').read_text(encoding='utf-8'))
        records={row['source']:row for row in audit['recordings']}
        old_entries=[item for condition in v1['target_artifact_map'] for item in condition['recordings']]
        new_entries=[item for condition in v2['target_artifact_map'] for item in condition['recordings']]
        self.assertEqual(len(old_entries),17)
        self.assertTrue(all('expected_class_counts' not in item for item in old_entries))
        self.assertEqual(len(new_entries),17)
        for item in new_entries:
            saved=records[item['manifest_source']]
            counts={str(k):int(v) for k,v in saved['class_counts'].items()}
            self.assertEqual(item['expected_class_counts'],counts)
            self.assertEqual(sum(counts.values()),item['expected_windows'])
            self.assertEqual(sum(counts.values()),saved['windows'])
            self.assertTrue(all(0<=int(k)<=32 for k in counts))
            self.assertEqual(item['expected_class_counts_provenance']['source'],'dataset/workstation_o1/audit.json')

    def test_reordered_arm_is_rejected(self):
        paired=loader.load_paired_condition(self.manifest,self.project,self.cache,2,13,'ideal')
        wrong={k:(v.clone() if torch.is_tensor(v) else v.copy())
               for k,v in paired['graph_repair'].items()}
        order=np.asarray([1,0,2])
        for key,value in list(wrong.items()):
            wrong[key]=value[torch.as_tensor(order)] if torch.is_tensor(value) else value[order]
        with self.assertRaisesRegex(ValueError,'paired arm input mismatch'):
            loader.assert_paired_inputs(paired['local_repair'],wrong)

    def test_wrong_saved_normalization_is_rejected(self):
        other=self.mean.clone(); other[...,0]+=1
        self._write_source_manifests(self.mean,self.std)
        self._write_source_manifests(other,self.std)
        # Rewrite only graph after both writes so the two saved manifests differ.
        self._write_source_manifests(self.mean,self.std)
        p=(self.project/'results/o3_residual_fedavg_full_ws_r1/graph_repair/fold_02_seed_13/source_manifest.json')
        data=__import__('json').loads(p.read_text(encoding='utf-8')); data['mean']=other.tolist()
        p.write_text(__import__('json').dumps(data),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'normalization differs'):
            loader.load_paired_condition(self.manifest,self.project,self.cache,2,13,'ideal')

    def test_count_label_mask_and_shape_mismatches_are_rejected(self):
        bad=__import__('copy').deepcopy(self.manifest)
        bad['target_artifact_map'][0]['recordings'][0]['expected_windows']=4
        bad['target_artifact_map'][0]['expected_windows']=4
        with self.assertRaisesRegex(ValueError,'shape/count'):
            loader.load_condition(bad,2,'ideal',self.cache,self.mean,self.std)
        bad_labels=self.labels.copy(); bad_labels[0]=33
        self._write_cache(labels=bad_labels)
        with self.assertRaisesRegex(ValueError,'class ID'):
            loader.load_condition(self.manifest,2,'ideal',self.cache,self.mean,self.std)
        bad_mask=self.available.copy(); bad_mask[0]=False
        self._write_cache(available=bad_mask)
        with self.assertRaisesRegex(ValueError,'no available sensor'):
            loader.load_condition(self.manifest,2,'ideal',self.cache,self.mean,self.std)

    def test_fixed33_metrics_match_hand_calculation(self):
        got=loader.fixed33_metrics(np.asarray([0,0,2]),np.asarray([0,1,2]))
        self.assertEqual(got['windows'],3)
        self.assertAlmostEqual(got['accuracy'],2/3)
        self.assertAlmostEqual(got['macro_f1'],(2/3+1)/33)
        self.assertEqual(got['support'][0],2)
        self.assertEqual(got['support'][1],0)

    def test_equal_subject_aggregation_matches_hand_calculation(self):
        rows=[{'subject':2,'seed':13,'delta':1.0},{'subject':2,'seed':29,'delta':3.0},
              {'subject':5,'seed':13,'delta':2.0},{'subject':5,'seed':29,'delta':4.0},
              {'subject':15,'seed':13,'delta':-2.0},{'subject':15,'seed':29,'delta':0.0}]
        got=loader.aggregate_equal_subject(rows,'delta',subjects=(2,5,15),seeds=(13,29))
        self.assertEqual(got['by_subject'],{'2':2.0,'5':3.0,'15':-1.0})
        self.assertAlmostEqual(got['equal_subject_mean'],4/3)


if __name__=='__main__':
    unittest.main()
