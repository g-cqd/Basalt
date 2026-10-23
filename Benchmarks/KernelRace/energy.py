#!/usr/bin/env python3
"""Long-window energy diagnostics. Net energy is refused without measurable, stable idle counters."""
import argparse,contextlib,math,os,statistics,time
import race

def raw_total(sample):
    if not sample or not math.isfinite(sample.get("seconds",float("nan"))) or sample["seconds"]<=0:
        raise race.Refusal("energy counters unavailable")
    fields=[sample.get(key) for key in ("cpu_j","gpu_j","ane_j","dram_j")]
    if any(not isinstance(x,(float,int)) or not math.isfinite(x) or x<0 for x in fields):
        raise race.Refusal("invalid energy counter value")
    total=sum(fields)
    if total<=0:raise race.Refusal("no measurable energy-counter delta; zero is not proof of zero energy")
    return total
def idle_power(samples):
    if len(samples)!=7:raise race.Refusal("seven idle windows required")
    values=[raw_total(row)/row["seconds"] for row in samples]
    median=statistics.median(values)
    if (max(values)-min(values))/median>.25:raise race.Refusal("idle energy baseline too noisy to subtract")
    return median
def net_per_eval(sample,baseline,iterations):
    if iterations<=0 or sample["seconds"]<.5:raise race.Refusal("energy window or work count too small")
    net=raw_total(sample)-baseline*sample["seconds"]
    if net<=0:raise race.Refusal("work energy not resolved above idle")
    return net/iterations
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=race.pathlib.Path,required=True)
    p.add_argument("--output",type=race.pathlib.Path,required=True);p.add_argument("--routes",default="cpu-f16,agx-wide-f16x8,ane-jit-f16")
    p.add_argument("--elements",type=int,default=65536);p.add_argument("--workload",choices=["scale","dense"],default="scale")
    p.add_argument("--diagnostic",action="store_true",help="no lease/validity claim; never publishes net energy")
    args=p.parse_args();directory=args.assets.resolve()
    if args.output.exists():raise race.Refusal("output must not exist")
    report={"validity":"INVALID-diagnostic" if args.diagnostic else "pending","idle":[],"active":[],
        "net_joules_per_eval":{},"energy_units_status":"inherited CBasaltMeter mapping; independent per-build unit calibration remains required",
        "elements":args.elements,"workload":args.workload,"load_before":os.getloadavg(),"artifacts":race.artifact_hashes(directory)}
    workers=[]
    try:
        if args.elements<8 or args.elements>1<<20 or args.elements%8:raise race.Refusal("energy elements must be eight-aligned through1M")
        module=race.comparison(directory);cal=None
        if not args.diagnostic:cal=race.calibration(module,directory);race.state_gate(module,cal)
        with contextlib.nullcontext() if args.diagnostic else race.lease():
            for key in args.routes.split(","):
                if key not in race.ROUTES:raise race.Refusal("unknown route")
                worker=race.Worker(key,directory,True,args.elements,args.workload);workers.append(worker)
                if worker.ready["status"]!="ready":raise race.Refusal(str(worker.ready))
                worker.sample("resident",1,0)
            start=time.monotonic()
            while True:
                for worker in workers:worker.sample("resident",32,1)
                if args.diagnostic or time.monotonic()-start>=90:break
            for i in range(7):
                row=workers[0].request("idle",1000 if args.diagnostic else 5000,i)
                if row.get("status")!="idle":raise race.Refusal("idle capture failed")
                report["idle"].append(row["raw_energy"])
            baseline=None
            try:baseline=idle_power(report["idle"])
            except race.Refusal as error:report["baseline_refusal"]=str(error)
            for round_index in range(3):
                for worker in workers[round_index%len(workers):]+workers[:round_index%len(workers)]:
                    if cal:race.state_gate(module,cal)
                    row=worker.request("energy",1000,round_index+2)
                    race.validate_sample(row,row.get("iterations"),args.elements)
                    entry={"route":worker.key,"sample":row}
                    if baseline is not None:
                        try:net_per_eval(row["raw_energy"],baseline,row["iterations"]);entry["resolved_above_idle"]=True
                        except race.Refusal as error:entry["resolved_above_idle"]=False;entry["resolution_refusal"]=str(error)
                    report["active"].append(entry)
            # Even a stable idle baseline does not independently establish the private counter units.
            # Preserve raw activity; no net-energy ranking until that calibration has evidence.
            report["idle_watts_diagnostic"]=baseline
            report["refusal"]="per-build IOReport unit/non-overlap calibration has not been established; no net energy adopted"
            if not args.diagnostic:report["validity"]="REFUSED-net-energy"
    except (race.Refusal,OSError,ValueError) as error:
        report.update(validity="INVALID-diagnostic" if args.diagnostic else "REFUSED",refusal=str(error),net_joules_per_eval={})
    finally:
        for worker in workers:worker.close()
    report["load_after"]=os.getloadavg();race.dump(args.output,report)
    print(f"{report['validity']}: {report.get('refusal','raw energy only')} -> {args.output}")
    return 0 if args.diagnostic else 1
if __name__=="__main__":raise SystemExit(main())
