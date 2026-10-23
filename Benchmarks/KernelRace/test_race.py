"""Host policy tests plus live-worker acceptance. Run with KERNEL_RACE_ASSETS pointing at a release build."""
import json,math,os,pathlib,struct,subprocess,tempfile,unittest
import race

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
    def test_output_reports_never_overwrite_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path=pathlib.Path(directory)/"report.json";race.dump(path,{"status":"original"})
            with self.assertRaises(FileExistsError):race.dump(path,{"status":"replaced"})
            self.assertEqual(json.loads(path.read_text()),{"status":"original"})

@unittest.skipUnless(os.environ.get("KERNEL_RACE_ASSETS"),"set KERNEL_RACE_ASSETS for live release workers")
class WorkerTests(unittest.TestCase):
    def setUp(self):self.directory=pathlib.Path(os.environ["KERNEL_RACE_ASSETS"]).resolve()
    def worker(self,key,commands):
        result=subprocess.run([str(self.directory/"kernel-race"),"--worker",key,str(self.directory)],
            input=commands,text=True,capture_output=True,timeout=60)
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
    def test_unknown_routes_do_not_silently_choose_a_kernel(self):
        result,records=self.worker("metal-unknown","")
        self.assertNotEqual(result.returncode,0);self.assertEqual(records[-1]["status"],"error")

if __name__=="__main__":unittest.main()
