"""Host bookkeeping checks; real CUDA route coverage lives in test_activation_io."""
import builtins
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared_gdn_cuda.torch.test_activation_io import expected_counters,main


class ActivationCounterChecks(unittest.TestCase):
    def counts(self,**kw):
        args=dict(batch=1,length=33,dim=16,loops=1,window=16,tile=0,stride=2,state_size=248,
                  element_size=2,training=True,overlap=False)
        return expected_counters(**dict(args,**kw))

    def test_one_loop_contiguous_skips_all_hidden_checkpoint_copies(self):
        r=self.counts()
        self.assertEqual(r['hidden_checkpoint_calls'],0)
        self.assertEqual(r['hidden_checkpoint_payload_bytes'],0)
        self.assertEqual(r['direct_final_calls'],3)
        self.assertEqual(r['direct_final_payload_bytes'],1056)
        self.assertEqual(r['initial_hidden_copy_payload_bytes'],1056)
        self.assertEqual(r['module_recompute_calls'],3)
        self.assertEqual(r['state_replay_calls'],1)

    def test_packed_batch_requires_copies_for_every_loop(self):
        r=self.counts(batch=8,loops=4)
        self.assertEqual(r['hidden_checkpoint_calls'],12)
        self.assertEqual(r['hidden_checkpoint_payload_bytes'],4*8*33*16*2)
        self.assertEqual(r['direct_final_calls'],0)

    def test_partial_batch_group_only_last_single_row_direct(self):
        r=self.counts(batch=3,tile=2,loops=4)
        self.assertEqual(r['hidden_checkpoint_calls'],21)
        self.assertEqual(r['direct_final_calls'],3)
        self.assertEqual(r['hidden_checkpoint_payload_bytes'],(4*3-1)*33*16*2)
        self.assertEqual(r['direct_final_payload_bytes'],33*16*2)

    def test_full_window_is_contiguous_for_entire_batch(self):
        r=self.counts(batch=8,loops=4,window=64)
        self.assertEqual(r['hidden_checkpoint_calls'],3)
        self.assertEqual(r['direct_final_calls'],1)
        self.assertEqual(r['direct_final_payload_bytes'],8*33*16*2)
        self.assertEqual(r['state_replay_calls'],0)

    def test_overlap_adds_global_staging_payload_not_dram_measurement(self):
        r=self.counts(batch=3,tile=2,loops=4,overlap=True)
        self.assertEqual(r['hidden_prefetch_calls'],24)
        self.assertEqual(r['hidden_prefetch_payload_bytes'],4*3*33*16*2)
        self.assertNotIn('dram_bytes',r)
        self.assertNotIn('overlap_duration',r)

    def test_prefill_has_no_training_tape_or_recompute(self):
        r=self.counts(batch=3,loops=4,training=False,overlap=True)
        for key in r:
            if key not in ('direct_final_calls','direct_final_payload_bytes'):
                self.assertEqual(r[key],0,key)

    def test_unavailable_has_no_fake_gpu_results(self):
        original=builtins.__import__
        def missing(name,*a,**kw):
            if name=='torch':raise ImportError('mock missing local torch')
            return original(name,*a,**kw)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'report.json'
            with mock.patch('builtins.__import__',side_effect=missing),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--report',str(path)]),2)
            result=json.loads(path.read_text())
            self.assertEqual(result['status'],'unavailable')
            self.assertFalse(result['gpu_executed'])
            self.assertEqual(result['cases'],[])


if __name__=='__main__':
    unittest.main()
