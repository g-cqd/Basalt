#!/usr/bin/env python3
"""Interleaved persistent-worker kernel race. smoke never publishes performance figures."""
import argparse,contextlib,datetime,hashlib,importlib.util,json,math,os,pathlib,statistics,subprocess,sys,time,select

HERE=pathlib.Path(__file__).resolve().parent
ROUTES=["cpu-f16","cpu-f32","vdsp-f32","metal-f32","metal-f32x4","metal-f16","metal-f16x2","agx-f32","agx-f16x2","agx-map-f32","agx-map-f16x2","agx-wide-f32x4","agx-wide-f16x8","metal-f16x8","ane-jit-f16","ane-conv-f16","ane-matmul-f16","blas-f32","mps-f32","agx-native-f32x4","agx-native-f16x8","agx-dense-f32","agx-dense4-f32","agx-dense-loop-f32","agx-dense4-loop-f32","agx-dense-tiled2-f32","metal-dense4-f32","metal-dense-tiled2-f32"]
MODES={"resident-single":("resident",1),"resident-serial32":("resident",32),"resident-batch32":("batch",32),"native-copy-single":("transfer",1)}
LEASE=pathlib.Path.home()/".basalt-coord/locks/machine-measure.lock"
class Refusal(RuntimeError):pass

def dump(path,record):
    with pathlib.Path(path).open("x") as out:json.dump(record,out,indent=2,allow_nan=False);out.write("\n")
def digest(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def artifact_hashes(directory):
    return {p.name:digest(p) for p in sorted(directory.iterdir()) if p.name in ("kernel-race","diestate","compiled.metallib","interface.metallib","agx-target") or p.suffix==".metalar"}
def summary(values):
    if not values or any(not math.isfinite(x) or x<=0 for x in values):raise Refusal("invalid timing sample")
    ordered=sorted(values)
    def percentile(p):return ordered[min(len(ordered)-1,math.ceil(p*len(ordered))-1)]
    q=statistics.quantiles(values,n=4,method="inclusive") if len(values)>1 else [values[0]]*3
    return {"median":statistics.median(values),"iqr":q[2]-q[0],"p95":percentile(.95),"min":ordered[0],"max":ordered[-1]}
def validate_sample(record,iterations,elements=4096):
    if record.get("status")!="ok" or record.get("verified_outputs")!=elements or record.get("iterations")!=iterations:
        raise Refusal(f"correctness/iteration gate: {record}")
    if type(record.get("host_ns")) is not int or record["host_ns"]<=0:raise Refusal("nonpositive or invalid clock")
    gpu=record.get("gpu_ns")
    if gpu is not None and (not isinstance(gpu,(int,float)) or not math.isfinite(gpu) or gpu<=0):raise Refusal("invalid device clock")

class Worker:
    def __init__(self,key,directory,meter=False,elements=4096,workload='scale'):
        self.key=key;self.directory=directory;self.elements=elements
        self.log=open(directory/f"{key}.stderr.log","a")
        argv=[str(directory/"kernel-race"),"--worker",key,str(directory)]+(["--meter"] if meter else [])
        start=time.monotonic_ns()
        self.process=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1,env=os.environ|{"KERNEL_RACE_ELEMENTS":str(elements),"KERNEL_RACE_WORKLOAD":workload})
        try:self.ready=self.read()
        except BaseException:
            self.close();raise
        self.ready["spawn_to_ready_ns"]=time.monotonic_ns()-start
    def read(self):
        if not select.select([self.process.stdout],[],[],60)[0]:raise Refusal(f"{self.key}: worker response timed out")
        line=self.process.stdout.readline(131072)
        if not line:raise Refusal(f"{self.key}: worker ended; inspect stderr log")
        try:return json.loads(line)
        except json.JSONDecodeError as e:raise Refusal(f"{self.key}: invalid worker record {line[:256]}") from e
    def request(self,mode,count,seed):
        self.process.stdin.write(f"{mode} {count} {seed}\n");self.process.stdin.flush()
        return self.read()
    def sample(self,mode,count,seed):
        record=self.request(mode,count,seed);validate_sample(record,count,self.elements);return record
    def close(self):
        if self.process.stdin and not self.process.stdin.closed:self.process.stdin.close()
        try:self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        self.process.stdout.close();self.log.close()

@contextlib.contextmanager
def lease():
    LEASE.parent.mkdir(parents=True,exist_ok=True)
    temporary=LEASE.with_name(f".kernel-race-{os.getpid()}.tmp")
    record={"owner":"claude-kernel-race","pid":os.getpid(),"started":datetime.datetime.now().astimezone().isoformat(),"expected_minutes":5}
    try:
        with temporary.open("x") as out:json.dump(record,out)
        try:os.link(temporary,LEASE)
        except FileExistsError as e:raise Refusal("measurement lease already exists; no stale-lock removal attempted") from e
        try:yield
        finally:
            # Never remove a lease replaced by somebody else.
            if LEASE.exists() and os.path.samefile(LEASE,temporary):LEASE.unlink()
    finally:
        if temporary.exists():temporary.unlink()

def comparison(directory):
    spec=importlib.util.spec_from_file_location("kernel_race_comparison_gate",HERE.parent/"Comparison/bench.py")
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    module.DIESTATE=directory/"diestate"
    module.CALIBRATION_FILE=directory/"calibration.json"
    return module
def calibration(module,directory):
    if (directory/"sanitized").exists():raise Refusal("sanitized builds are correctness-only")
    record=module.load_calibration()
    if record is None:raise Refusal("no calibration; run calibrate on a quiet machine")
    age=time.time()-datetime.datetime.strptime(record["recorded_at"],"%Y-%m-%dT%H:%M:%S%z").timestamp()
    if not 0<=age<=4*3600:raise Refusal("calibration is not current (four-hour maximum)")
    if record.get("artifacts")!=artifact_hashes(directory):raise Refusal("calibration does not match these binaries/assets")
    return record
def state_gate(module,record):
    state=module.read_die_state(record["probe_ns"])
    reasons=module.gate(state,record)
    if reasons:raise Refusal("; ".join(reasons))
    return state
def calibrate(directory):
    module=comparison(directory)
    state=module.read_die_state()
    reasons=module.gate(state,None)
    # The only deliberately absent condition during calibration is its own not-yet-created floor.
    reasons=[r for r in reasons if not r.startswith("No speed-of-light calibration")]
    if reasons:raise Refusal("; ".join(reasons))
    with lease():
        result=subprocess.run([str(directory/"diestate"),"--calibrate","--reps","31"],capture_output=True,text=True,check=True)
        record=json.loads(result.stdout);record.update(machine=module.machine_fingerprint(),
            recorded_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),artifacts=artifact_hashes(directory))
        # Calibration is deliberate replacement, unlike immutable measurement reports.
        temporary=directory/f".calibration-{os.getpid()}.json";dump(temporary,record);os.replace(temporary,directory/"calibration.json")
    return record

def execute(args):
    directory=args.assets.resolve();smoke=args.command=="smoke"
    report={"schema":1,"workload":{"name":"scale-1.5" if args.workload=="scale" else "dense-256","elements":args.elements,"input_domain":"normal binary16 significands divisible by four; alternating signs" if args.workload=="scale" else "integer inputs and dense nonzero weights in 1...2; all partial sums <=1024","oracle":"independent integer product/accumulation; FP16 and FP32 checked bit-for-bit","native_dtypes":["fp16","fp32"],"scope":"dispatch/transport microbenchmark, not LLM inference"},
        "validity":"INVALID-correctness-only" if smoke else "pending","artifacts":artifact_hashes(directory),
        "setup_scope":"first-process runtime initialization, including ANE JIT; prebuilt Metal/AGX artifact creation and uncontrolled disk caches are not cold-compile comparisons",
        "native_copy_scope":"preallocated native-wire-format copies plus execution; no cross-dtype/native-layout conversion, allocation or verification costs",
        "workers":[],"results":[],"fastest_observed":{},"net_energy":None,
        "energy_reason":"No stable idle subtraction; optional raw counters are diagnostic, never net energy or a ranking",
        "harness_sha256":digest(__file__),"meter_enabled":args.meter,
        "load_before":os.getloadavg(),"recorded_at":datetime.datetime.now().astimezone().isoformat()}
    workers=[];samples={}
    module=None;cal=None
    try:
        if not smoke:
            if args.samples<7:raise Refusal("at least seven measured samples required")
            module=comparison(directory);cal=calibration(module,directory);report["preflight"]=state_gate(module,cal)
        context=contextlib.nullcontext() if smoke else lease()
        with context:
            selected=ROUTES if args.routes is None else args.routes.split(',')
            if not selected or len(set(selected))!=len(selected) or any(key not in ROUTES for key in selected):raise Refusal('unknown or duplicate route selection')
            report['requested_routes']=selected
            for key in selected:
                worker=Worker(key,directory,args.meter,args.elements,args.workload);workers.append(worker)
                if worker.ready.get("status") not in ("ready","unavailable"):raise Refusal(f"initialization failed: {worker.ready}")
                ready=dict(worker.ready)
                if smoke:ready["setup_ns"]=None;ready["spawn_to_ready_ns"]=None
                report["workers"].append(ready)
            available=[w for w in workers if w.ready.get("status")=="ready"]
            if not available:raise Refusal("no execution route available")
            # Verify before any timing is eligible; workers each own one pipeline identity.
            for w in available:w.sample("resident",1,0)
            start=time.monotonic();warm_round=0
            while True:
                for w in available:w.sample("resident",32,warm_round)
                warm_round+=1
                if smoke or time.monotonic()-start>=90:break
            rounds=2 if smoke else args.samples
            cells=[(w,mode) for w in available for mode,(operation,_) in MODES.items() if operation!="batch" or w.ready["batch_supported"]]
            sample_seeds={w.key:0 for w in available}
            for round_index in range(rounds):
                if module:state_gate(module,cal)
                order=cells[round_index%len(cells):]+cells[:round_index%len(cells)]
                if round_index%2:order=list(reversed(order))
                for w,mode in order:
                    operation,count=MODES[mode];sample_seeds[w.key]+=1
                    record=w.sample(operation,count,sample_seeds[w.key])
                    if not smoke and record["thermal_state"]!=0:raise Refusal("thermal state changed during sample")
                    samples.setdefault((w.key,mode),[]).append(record)
                if module:state_gate(module,cal)
            for key,mode in samples:
                count=MODES[mode][1];records=samples[key,mode]
                info=next(w.ready for w in available if w.key==key)
                row={"route":key,"wire_dtype":info["wire_dtype"],"native_buffer_bytes":info["native_buffer_bytes"],"native_layout":info.get("native_layout","not_recorded"),
                    "latency_semantics":"single-call latency" if count==1 else "amortized block cost; p95 is not individual-call p95",
                    "bootstrap_unused_y_read_bytes":args.elements*(2 if info["wire_dtype"]=="fp16" else 4) if key in ("agx-f32","agx-f16x2") else 0,
                    "mode":mode,"iterations_per_block":count,"sample_count":len(records),"verified_outputs_per_block":args.elements,
                    "host_block_ns":None if smoke else [r["host_ns"] for r in records],
                    "host_ns_per_eval":None if smoke else summary([r["host_ns"]/count for r in records]),
                    "gpu_ns_per_eval":None if smoke or any(r["gpu_ns"] is None for r in records) else summary([r["gpu_ns"]/count for r in records]),
                    "raw_energy":[r["raw_energy"] for r in records] if args.meter else None}
                report["results"].append(row)
            report["unsupported"]=[{"route":w.key,"mode":"resident-batch32","reason":"no batched submission API"} for w in available if not w.ready["batch_supported"]]
            if not smoke:
                if artifact_hashes(directory)!=report["artifacts"]:raise Refusal("benchmark artifacts changed during the run")
                report["validity"]="VALID-scoped-microbenchmark"
                for mode in MODES:
                    eligible=[r for r in report["results"] if r["mode"]==mode]
                    if eligible:report["fastest_observed"][mode]=min(eligible,key=lambda r:r["host_ns_per_eval"]["median"])["route"]
            report["load_after"]=os.getloadavg()
    except (Refusal,subprocess.SubprocessError,OSError,ValueError) as error:
        report.update(validity="REFUSED" if not smoke else "FAILED-correctness",failure=str(error),fastest_observed={})
        if not smoke:report["invalid_diagnostic_samples"]=[{"route":key,"mode":mode,"samples":rows} for (key,mode),rows in samples.items()]
        # A failing late gate cannot leave publishable partial timing summaries.
        for row in report["results"]:row["host_block_ns"]=row["host_ns_per_eval"]=row["gpu_ns_per_eval"]=None
    finally:
        for worker in workers:worker.close()
    dump(args.output,report)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("command",choices=["smoke","measure","calibrate"])
    parser.add_argument("--assets",type=pathlib.Path,required=True);parser.add_argument("--output",type=pathlib.Path)
    parser.add_argument("--workload",choices=["scale","dense"],default="scale")
    parser.add_argument("--elements",type=int,default=4096);parser.add_argument("--routes",help="comma-separated subset, recorded explicitly")
    parser.add_argument("--samples",type=int,default=11);parser.add_argument("--meter",action="store_true");args=parser.parse_args()
    try:
        if args.elements<8 or args.elements>1<<24 or args.elements%8:raise Refusal("elements must be eight-aligned in 8...16777216")
        if args.workload=="dense" and (args.elements<4096 or args.elements%4096 or args.elements>1<<20):raise Refusal("dense elements must be 4096-aligned through 1M")
        if args.command=="calibrate":print(json.dumps(calibrate(args.assets.resolve()),indent=2));return 0
        if args.output is None:parser.error("--output NEW_REPORT.json is required")
        if args.output.exists():raise Refusal("output must not exist")
        record=execute(args);print(f"{record['validity']}: {len(record['results'])} checked route/mode cells -> {args.output}")
        if "failure" in record:print(record["failure"],file=sys.stderr);return 1
        return 0
    except (Refusal,OSError,subprocess.SubprocessError) as e:print(str(e),file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
