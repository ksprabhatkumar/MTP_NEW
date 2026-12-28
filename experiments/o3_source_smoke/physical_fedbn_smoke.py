"""Fixed physical graph with client-local BN. Source-only, two rounds and replay."""
import argparse
import time

from . import common
from .data import load_fold
from .physical_fedavg_smoke import run
from .remaining_queue_utils import verify_source_isolation
from experiments.t11_core_confirmation.common import atomic_json, queue_lock

OUTPUT = common.ROOT / 'results/o3_physical_fedbn_smoke_ws_r1'


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    with queue_lock(common.ROOT/'results/.t11_device.lock'):
        OUTPUT.mkdir(exist_ok=False)
        start = time.monotonic()
        try:
            common.configure('cuda')
            fold = load_fold(2,'mag_dot')
            isolation = verify_source_isolation(fold,2)
            if not isolation['passed']:
                raise RuntimeError(isolation['errors'])
            atomic_json(OUTPUT/'manifest.json',dict(fold=2, seed=13, source=fold['fold_fingerprint'],
                        isolation=isolation, counts=fold['counts'], method='fedbn', loss='clean_ce',
                        schedule_rounds=31, spatial='physical', evaluation_bn='source-window-weighted'))
            receipt = run(fold,OUTPUT,local_bn=True)
            atomic_json(OUTPUT/'smoke_audit.json',dict(receipt,elapsed_seconds=time.monotonic()-start))
        except Exception as exc:
            atomic_json(OUTPUT/'failure.json',dict(error=repr(exc)))
            raise


if __name__ == '__main__':
    main()
