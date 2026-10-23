"""Host policy tests plus live-worker acceptance. Run with KERNEL_RACE_ASSETS pointing at a release build."""
import json,math,os,pathlib,struct,subprocess,tempfile,unittest
import race
import energy

class PolicyTests(unittest.TestCase):
    def test_statistics_report_median_iqr_and_tail_not_only_best(self):
        result=race.summary([1,2,3,4,100])
        self.assertEqual(result["median"],3);self.assertEqual(result["p95"],100);self.assertEqual(result["iqr"],2)
    def test_invalid_clocks_refuse(self):
        for values in [[],[0],[float("nan")],[-1],[float("inf")]]:
            with self.assertRaises(race.Refusal):race.summary(values)
    def test_wrong_output_count_cannot_be_timed(self):
        record={"status":"ok","iterations":32,"verified_outputs":4096,"host_ns":5,"gpu_ns":None}
        race.validate_sample(record,32)
        for key,value in [("verified_outputs",4095),("iterations",31),("status","error"),("host_ns",0),("gpu_ns",float("nan"))]:
            with self.assertRaises(race.Refusal):race.validate_sample(record|{key:value},32)
    def test_zero_or_noisy_idle_energy_cannot_be_published(self):
        zero={'seconds':1,'cpu_j':0,'gpu_j':0,'ane_j':0,'dram_j':0}
        with self.assertRaises(race.Refusal):energy.idle_power([zero]*7)
        with self.assertRaises(race.Refusal):energy.idle_power([zero|{'cpu_j':x} for x in [1,1,1,1,1,1,3]])
        self.assertEqual(energy.idle_power([zero|{'cpu_j':1}]*7),1)
        with self.assertRaises(race.Refusal):energy.net_per_eval(zero|{'cpu_j':.5},1,100)
    def test_output_reports_never_overwrite_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path=pathlib.Path(directory)/"report.json";race.dump(path,{"status":"original"})
            with self.assertRaises(FileExistsError):race.dump(path,{"status":"replaced"})
            self.assertEqual(json.loads(path.read_text()),{"status":"original"})

@unittest.skipUnless(os.environ.get("KERNEL_RACE_ASSETS"),"set KERNEL_RACE_ASSETS for live release workers")
class WorkerTests(unittest.TestCase):
    def setUp(self):self.directory=pathlib.Path(os.environ["KERNEL_RACE_ASSETS"]).resolve()
    def worker(self,key,commands,elements=4096,workload='scale'):
        result=subprocess.run([str(self.directory/"kernel-race"),"--worker",key,str(self.directory)],
            input=commands,text=True,capture_output=True,timeout=60,env=os.environ|{'KERNEL_RACE_ELEMENTS':str(elements),'KERNEL_RACE_WORKLOAD':workload})
        return result,[json.loads(line) for line in result.stdout.splitlines()]
    def test_integer_oracle_matches_all_independent_half_goldens(self):
        result,records=self.worker("cpu-f16","resident 1 0\n")
        self.assertEqual(result.returncode,0)
        payload=bytearray()
        for i in range(4096):
            word=0x3000+4*(i%256)+(0x8000 if (i//256)%2 else 0)
            value=struct.unpack("<e",struct.pack("<H",word))[0]
            payload.extend(struct.pack("<e",value*1.5))
        digest=0xcbf29ce484222325
        for byte in payload:digest=((digest^byte)*0x100000001b3)&((1<<64)-1)
        self.assertEqual(records[0]["oracle_expected_fnv64"],digest)
    def test_corrupted_output_exits_nonzero_instead_of_publishing_a_timing(self):
        for key in ["cpu-f16","cpu-f32"]:
            result,records=self.worker(key,"corrupt 1 0\n")
            self.assertNotEqual(result.returncode,0);self.assertEqual(records[-1]["status"],"error")
            self.assertIn("oracle mismatch",records[-1]["reason"]);self.assertNotIn("host_ns",records[-1])
    def test_all_available_routes_and_modes_verify(self):
        for key in race.ROUTES:
            with self.subTest(route=key):
                result,records=self.worker(key,"resident 1 0\nresident 32 1\nbatch 32 0\ntransfer 1 1\n")
                if records[0]["status"]=="unavailable":
                    self.assertEqual(result.returncode,3);continue
                self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(len(records),5)
                for record in records[1:]:
                    if record["status"]=="unsupported":
                        self.assertFalse(records[0]["batch_supported"]);continue
                    race.validate_sample(record,record["iterations"])
    def test_wide_map_boundaries_and_unaligned_ane_rows(self):
        for n in [8,248,256,264,65536]:
            for key in ['agx-map-f32','agx-wide-f32x4','agx-wide-f16x8','metal-f16x8']:
                result,records=self.worker(key,'resident 1 0\ntransfer 1 1\n',n)
                if records[0]['status']=='unavailable':self.assertEqual(result.returncode,3);continue
                self.assertEqual(result.returncode,0,result.stderr)
                for record in records[1:]:race.validate_sample(record,1,n)
        result,records=self.worker('ane-jit-f16','resident 1 0\ntransfer 1 1\n',64)
        if records[0]['status']!='unavailable':
            self.assertEqual(result.returncode,0,result.stderr)
            for record in records[1:]:race.validate_sample(record,1,64)
    def test_dense_integer_oracle_and_all_implemented_routes(self):
        result,records=self.worker('cpu-f16','resident 1 0\n',4096,'dense');self.assertEqual(result.returncode,0)
        def weight(i):return 1+(((i*2654435761)&0xffffffff)>>31)
        def inp(i):return 1+(((i*2246822519)&0xffffffff)>>31)
        digest=0xcbf29ce484222325
        for o in range(256):
            for s in range(16):
                total=sum(weight(o*256+c)*inp(c*16+s) for c in range(256))
                self.assertLessEqual(total,1024)
                for byte in struct.pack('<e',total):digest=((digest^byte)*0x100000001b3)&((1<<64)-1)
        self.assertEqual(records[0]['oracle_expected_fnv64'],digest)
        for key in ['cpu-f32','blas-f32','mps-f32','metal-f32','metal-f16','ane-conv-f16','ane-matmul-f16','agx-dense-f32','agx-dense4-f32','agx-dense-loop-f32','agx-dense4-loop-f32','agx-dense-tiled2-f32','metal-dense4-f32','metal-dense-tiled2-f32']:
            result,records=self.worker(key,'resident 1 0\ntransfer 1 1\n',4096,'dense')
            if records[0]['status']=='unavailable':self.assertEqual(result.returncode,3);continue
            self.assertEqual(result.returncode,0,result.stderr)
            for record in records[1:]:race.validate_sample(record,1)
    def test_packed_tiles_and_matched_compiler_controls(self):
        keys=['agx-dense4-loop-f32','agx-dense-tiled2-f32','metal-dense4-f32','metal-dense-tiled2-f32']
        commands=''.join(f'{mode} {count} {seed}\n' for seed in [0,1,17,255]
                         for mode,count in [('resident',1),('batch',3),('transfer',1)])
        for key in keys:
            with self.subTest(route=key):
                result,records=self.worker(key,commands,4096,'dense')
                if records[0]['status']=='unavailable':self.assertEqual(result.returncode,3);continue
                self.assertEqual(result.returncode,0,records[-1])
                self.assertEqual(len(records),13)
                for record in records[1:]:race.validate_sample(record,record['iterations'])
                for n,workload in [(8192,'dense'),(4096,'scale')]:
                    refused,report=self.worker(key,'',n,workload)
                    self.assertEqual(refused.returncode,3,report)
                    self.assertEqual(report[0]['status'],'unavailable')
    def test_unknown_routes_do_not_silently_choose_a_kernel(self):
        result,records=self.worker("metal-unknown","")
        self.assertNotEqual(result.returncode,0);self.assertEqual(records[-1]["status"],"error")

if __name__=="__main__":unittest.main()
