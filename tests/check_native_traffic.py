"""Host-only counter/timeline/provenance checks; no torch/CUDA/NSight execution."""
from pathlib import Path
import importlib
import json
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared_gdn_cuda.torch import native_traffic as m

PID=12<<24; OTHER=13<<24


def fixture(path,*,copy=True):
    db=sqlite3.connect(path)
    db.executescript('''CREATE TABLE StringIds(id INTEGER,value TEXT);
    CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,text TEXT,textId INTEGER);
    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,globalPid INTEGER,deviceId INTEGER,contextId INTEGER,streamId INTEGER,shortName INTEGER);
    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,end INTEGER,globalPid INTEGER,deviceId INTEGER,contextId INTEGER,streamId INTEGER,bytes INTEGER,copyKind INTEGER);''')
    db.executemany('INSERT INTO StringIds VALUES (?,?)',[(1,'steady'),(2,'kernel')])
    db.execute('INSERT INTO NVTX_EVENTS VALUES (100,500,?,NULL,1)',(PID+7,))
    db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?)',[
        (110,250,PID,0,1,1,2),(200,350,PID,0,1,2,2),
        (90,120,OTHER,0,1,1,2),(100,500,PID,1,1,1,2),(1,90,PID,0,1,1,2)])
    if copy:
        db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?,?,?,?)',[
            (200,300,PID,0,1,3,1024,8),(300,400,PID,0,1,3,2048,8),
            (410,450,PID,0,1,3,10,1),
            (100,500,OTHER,0,1,3,10000,8),(100,500,PID,0,9,3,10000,8)])
    db.commit(); db.close()


class Timeline(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.db=Path(self.temp.name)/'a.sqlite'; fixture(self.db)

    def test_union_intersection(self):
        self.assertEqual(m.union([(1,4),(2,3),(4,6),(9,10)]),[(1,6),(9,10)])
        self.assertEqual(m.intersection([(1,5),(3,7)],[(2,3),(6,9)]),2)

    def test_overlap_and_identity_filters(self):
        result=m.timeline_sqlite(self.db,'steady')
        self.assertEqual(result['kernel_invocations'],2)
        self.assertEqual(result['kernel_sum_ns'],290)
        self.assertEqual(result['kernel_union_ns'],240)
        self.assertEqual(result['d2d_union_ns'],200)
        self.assertEqual(result['copy_compute_intersection_ns'],150)
        self.assertEqual(result['d2d_time_overlapped_fraction'],.75)
        self.assertEqual(result['logical_d2d_bytes'],3072)
        self.assertEqual(result['uncovered_kernel_copy_time_ns'],70)
        self.assertEqual(result['logical_copy_bytes'],3082)

    def test_clipping_does_not_guess_partial_bytes(self):
        with sqlite3.connect(self.db) as db:
            db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (50,150,?,0,1,3,1000,8)',(PID,))
        result=m.timeline_sqlite(self.db,'steady')
        self.assertTrue(result['activity_bounds_clipped']); self.assertIsNone(result['logical_copy_bytes'])
        self.assertEqual(result['d2d_union_ns'],250)

    def test_empty_copies_are_zero_but_overlap_is_not_applicable(self):
        with sqlite3.connect(self.db) as db: db.execute('DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY')
        result=m.timeline_sqlite(self.db,'steady')
        self.assertEqual(result['logical_copy_bytes'],0); self.assertIsNone(result['d2d_time_overlapped_fraction'])

    def test_missing_memcpy_table_disclosed(self):
        with sqlite3.connect(self.db) as db: db.execute('DROP TABLE CUPTI_ACTIVITY_KIND_MEMCPY')
        result=m.timeline_sqlite(self.db,'steady')
        self.assertFalse(result['memcpy_table_present'])

    def test_duplicate_ranges_fail(self):
        with sqlite3.connect(self.db) as db: db.execute('INSERT INTO NVTX_EVENTS VALUES (100,500,?,"steady",NULL)',(PID+8,))
        with self.assertRaises(m.TrafficError): m.timeline_sqlite(self.db,'steady')

    def test_missing_identity_columns_fail(self):
        with sqlite3.connect(self.db) as db:
            db.execute('DROP TABLE CUPTI_ACTIVITY_KIND_KERNEL')
            db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER)')
        with self.assertRaises(m.TrafficError): m.timeline_sqlite(self.db,'steady')

    def test_multiple_kernel_contexts_fail_closed(self):
        with sqlite3.connect(self.db) as db:
            db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (110,150,?,0,9,1,2)',(PID,))
        with self.assertRaises(m.TrafficError): m.timeline_sqlite(self.db,'steady')

    def test_negative_copy_payload_fails(self):
        with sqlite3.connect(self.db) as db:
            db.execute('UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=-1 WHERE globalPid=?',(PID,))
        with self.assertRaises(m.TrafficError): m.timeline_sqlite(self.db,'steady')

    def test_no_kernels_fails(self):
        with self.assertRaises(m.TrafficError): m.timeline_sqlite(self.db,'steady',9)


class FrozenPlan(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'benchmark.json'
        self.source={'identity':'same'}
        self.doc={'status':'passed','source_identity':self.source,'configuration':dict(dim=128,heads=2,key_dim=64,value_dim=96,loops=4,conv_size=4),
                  'arguments':dict(repeats=2,accuracy_policy='strict',decode_steps=16,seed=7,device='cuda:0',batch_sizes=[1,8],lengths=[2048,8192]),
                  'environment':{},'results':[dict(variant='native_window_autotuned',phase='forward_backward',length=8192,batch_size=8,dtype='bfloat16',
                      native_accuracy_passed=True,samples_host_ms=[1.,1.],samples_event_ms=[.9,.9],
                      native_options=dict(overlap=False,matmul_precision='bf16',parallel_recurrence=True),
                      native_schedule=dict(chunk_size=64,window_size=2048,state_stride=2,batch_tile=8))]}
        self.save()
    def save(self): self.path.write_text(json.dumps(self.doc))
    def resolve(self,**kw):
        with patch.object(m,'source_identity',return_value=self.source):
            return m.resolve_row(self.path,'native_window_autotuned','forward_backward',8192,8,**kw)
    def test_exact_frozen_plan(self):
        frozen=self.resolve(); replay=m.replay_arguments(frozen)
        self.assertEqual(replay['batch_tile'],8); self.assertFalse(replay['overlap'])
        self.assertEqual(replay['state_stride'],2); self.assertFalse(replay['serial_recurrence'])
    def test_missing_or_changed_source_fails(self):
        self.doc['source_identity']={}; self.save()
        with self.assertRaises(m.TrafficError): self.resolve()
    def test_running_fails(self):
        self.doc['status']='running'; self.save()
        with self.assertRaises(m.TrafficError): self.resolve()
    def test_partial_measurement_fails(self):
        self.doc['results'][0]['samples_host_ms']=[1.]; self.save()
        with self.assertRaises(m.TrafficError): self.resolve()
    def test_duplicate_rows_fail(self):
        self.doc['results']*=2; self.save()
        with self.assertRaises(m.TrafficError): self.resolve()
    def test_diagnostic_requires_explicit_selection(self):
        self.doc['status']='failed'; self.doc['results'][0]['native_accuracy_passed']=False; self.save()
        with self.assertRaises(m.TrafficError): self.resolve()
        self.assertEqual(self.resolve(allow_diagnostic=True)['classification'],'diagnostic_accuracy_failed')
    def test_both_gate_failure_stays_diagnostic_even_if_native_fp64_passes(self):
        self.doc['arguments']['accuracy_gate']='both'
        self.doc['results'][0]['accuracy_passed']=False
        self.doc['results'][0]['fla_agreement_passed']=False
        self.save()
        with self.assertRaises(m.TrafficError): self.resolve()
        self.assertFalse(self.resolve(allow_diagnostic=True)['native_accuracy_qualified'])

    def test_distribution_policy_uses_its_selected_gate(self):
        self.doc['arguments']['accuracy_policy']='fla_distribution'
        self.doc['results'][0].update(native_accuracy_passed=False,policy_accuracy_passed=True,accuracy_passed=True)
        self.save()
        self.assertTrue(self.resolve()['accuracy_qualified'])
        self.doc['results'][0]['policy_accuracy_passed']=False;self.save()
        with self.assertRaises(m.TrafficError):self.resolve()
        self.assertFalse(self.resolve(allow_diagnostic=True)['accuracy_qualified'])

    def test_fla_replay_uses_benchmark_chunk_and_precision(self):
        row=self.doc['results'][0]
        row.update(variant='fla',native_options=None,native_schedule=None,native_accuracy_passed=None,
                   baseline_accuracy_passed=True,accuracy_passed=True)
        self.doc['arguments'].update(fla_chunk_size=32,allow_tf32=False,matmul_precision='bf16')
        self.save()
        with patch.object(m,'source_identity',return_value=self.source):
            frozen=m.resolve_row(self.path,'fla','forward_backward',8192,8)
        args=m.replay_arguments(frozen)
        self.assertEqual(args['fla_chunk_size'],32)
        self.assertEqual(args['matmul_precision'],'bf16')
        self.assertIsNone(frozen['native_accuracy_qualified'])
        self.assertTrue(frozen['accuracy_qualified'])
        self.assertEqual(frozen['implementation'],'official_fla')

    def test_fla_failed_oracle_requires_diagnostic(self):
        self.doc['results'][0].update(variant='fla',native_options=None,native_schedule=None,
                                      baseline_accuracy_passed=False,accuracy_passed=False)
        self.save()
        with patch.object(m,'source_identity',return_value=self.source):
            with self.assertRaises(m.TrafficError): m.resolve_row(self.path,'fla','forward_backward',8192,8)
            frozen=m.resolve_row(self.path,'fla','forward_backward',8192,8,allow_diagnostic=True)
        self.assertFalse(frozen['accuracy_qualified'])

    def test_fla_runtime_verifies_actual_fla_provenance_without_native_extension(self):
        frozen=self.resolve(); frozen['row']['variant']='fla'
        env=dict(torch='x',torch_cuda='y',gpu='gpu',capability=[10,0],fla={'sha256':'same','precision':'bf16'})
        frozen['environment']=dict(env)
        m.verify_runtime(frozen,env)
        with self.assertRaises(m.TrafficError): m.verify_runtime(frozen,dict(env,fla={'sha256':'different'}))

    def test_fla_actual_forward_and_decode_dispatch(self):
        from types import SimpleNamespace
        from shared_gdn_cuda.torch.profile_cache import execute_forward
        calls=[]
        def native(*a,**k): self.fail('FLA must not call the native kernel')
        def fla(*a,**k): calls.append((a,k)); return 'y','s'
        args=SimpleNamespace(fla_chunk_size=32)
        for decode in (False,True):
            self.assertEqual(execute_forward(native,fla,args,'x','p','cfg','s',None,None,decode=decode),('y','s'))
        self.assertEqual(calls,[ (('x','p','cfg'),dict(initial='s',mode='chunk',chunk_size=32)),
                                (('x','p','cfg'),dict(initial='s',mode='decode',chunk_size=32))])

    def test_native_actual_dispatch_unchanged(self):
        from types import SimpleNamespace
        from shared_gdn_cuda.torch.profile_cache import execute_forward
        calls=[]
        args=SimpleNamespace(chunk_size=64,window_size=2048,batch_tile=2,state_stride=4)
        def native(*a,**k): calls.append(k); return 1
        execute_forward(native,None,args,'x','p','cfg','s','session',dict(overlap=True),decode=True)
        self.assertEqual(calls,[dict(initial='s',chunk_size=1,window_size=1,batch_tile=2,state_stride=4,session='session',overlap=True)])

    def test_nonfinite_timing_fails(self):
        self.doc['results'][0]['samples_host_ms']=[float('nan'),1.]; self.save()
        with self.assertRaises(m.TrafficError): self.resolve()
    def test_runtime_binary_provenance(self):
        frozen=self.resolve(); binary=Path(self.temp.name)/'extension.so'; binary.write_bytes(b'v1')
        extension=type('Ext',(),{'__file__':str(binary),'binding_api_version':staticmethod(lambda:4)})
        environment=dict(torch='x',torch_cuda='y',gpu='gpu',capability=[10,0])
        frozen['environment']=dict(environment,native_binding_api_version=4,native_extension_sha256=m.sha(binary))
        m.verify_runtime(frozen,environment,extension)
        binary.write_bytes(b'v2')
        with self.assertRaises(m.TrafficError): m.verify_runtime(frozen,environment,extension)
    def test_absent_tool_is_unavailable(self):
        args=type('Args',(),dict(output_prefix=Path(self.temp.name)/'p',benchmark_report=self.path,variant='native_window_autotuned',phase='forward_backward',length=8192,batch_size=8,allow_diagnostic=False,tool='nsys'))()
        with patch.object(m,'source_identity',return_value=self.source),patch.object(m.shutil,'which',return_value=None):
            self.assertEqual(m.collect(args),2)
        self.assertFalse(json.loads((Path(self.temp.name)/'p.json').read_text())['traffic_measured'])


if __name__=='__main__': unittest.main()
