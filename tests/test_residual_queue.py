from contextlib import nullcontext
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.o3_source_smoke import residual_fedavg_full as q


class QueueTests(unittest.TestCase):
    def test_smoke_and_all_references(self):
        self.assertEqual(len(q.gates()),9)

    def test_isolated_failure_advances_but_shared_gate_stops(self):
        for shared in (False,True):
            with tempfile.TemporaryDirectory() as tmp:
                output=Path(tmp)/'queue'
                def fake(cmd, **kw):
                    arm,f,s,_=cmd[-4:]
                    if arm==q.ARMS[0] and (f,s)==('2','13'):
                        kw['stdout'].write('Source isolation failed' if shared else 'worker failed')
                        return SimpleNamespace(returncode=1)
                    d=output/arm/f'fold_{int(f):02d}_seed_{s}'
                    d.mkdir()
                    scores={k:dict(macro_f1=0.,accuracy=0.) for k in ('best','latest')}
                    q.atomic_json(d/'paired_audit.json',dict(passed=True,arm=arm,fold=int(f),seed=int(s),
                                  rounds=31,target_evaluations=0,repair_minus_none=scores))
                    return SimpleNamespace(returncode=0)
                with patch.object(q,'OUTPUT',output), patch.object(q,'queue_lock',return_value=nullcontext()), \
                     patch.object(q.common,'configure'),patch.object(q,'gates'), \
                     patch.object(q.subprocess,'run',side_effect=fake):
                    with self.assertRaises(RuntimeError if shared else SystemExit):
                        q.supervise()
                status=q.read(output/'status.json')
                self.assertEqual(len(status['completed']),0 if shared else 17)
