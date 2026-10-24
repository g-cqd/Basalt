"""Paired observations under shared load, never quiet-machine absolute claims."""
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import resource
import signal
import statistics
import subprocess
import time


def validate_policy(repetitions, soak):
    if repetitions < 6 or repetitions % 2:
        raise ValueError("use an even repetition count >= 6 for balanced AB/BA pairs")
    if not math.isfinite(soak) or soak < 90:
        raise ValueError("the workload soak must be at least 90 seconds")


def pair_orders(count):
    validate_policy(count, 90)
    return [("before", "after") if i % 2 == 0 else ("after", "before") for i in range(count)]


def same_work(before, after, requested):
    try:
        for record in (before, after):
            if not isinstance(record["config"], dict) or not all(
                key in record["config"] for key in ("context_capacity", "prefill_chunk", "requested_backends")
            ):
                return False
            prompt = record["prompt"]["tokens"]
            generated = record["generated"]
            if not prompt or not all(type(x) is int and x >= 0 for x in prompt):
                return False
            if len(generated["tokens"]) != requested or generated["token_count"] != requested:
                return False
            if not all(type(x) is int and x >= 0 for x in generated["tokens"]):
                return False
            if generated["finish_reason"] != "budget_reached":
                return False
            if not isinstance(generated["text"], str) or type(generated["byte_count"]) is not int:
                return False
        keys = ("context_capacity", "prefill_chunk", "requested_backends", "add_bos", "ignore_eos",
                "layer_count", "embedding_dimension", "head_count", "vocabulary_size")
        return (before["prompt"]["tokens"] == after["prompt"]["tokens"]
                and before["generated"]["tokens"] == after["generated"]["tokens"]
                and before["generated"]["text"] == after["generated"]["text"]
                and before["generated"]["byte_count"] == after["generated"]["byte_count"]
                and before.get("architecture") == after.get("architecture")
                and all(before["config"].get(k) == after["config"].get(k) for k in keys))
    except (KeyError, TypeError, AttributeError):
        return False


def percentile(values, fraction):
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summary(values):
    values = [x for x in values if isinstance(x, (int, float)) and math.isfinite(x)]
    if not values:
        return {"n": 0}
    return {"n": len(values), "median": statistics.median(values),
            "q1": percentile(values, .25), "q3": percentile(values, .75),
            "iqr": percentile(values, .75) - percentile(values, .25),
            "p95": percentile(values, .95), "p99": percentile(values, .99)}


def paired_summary(pairs):
    ratios, missing = [], []
    for index, (before, after) in enumerate(pairs):
        if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in (before, after)):
            missing.append(index)
        else:
            ratios.append(after / before)
    interval = None
    if ratios:
        rng = random.Random(0)
        draws = [statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(4000)]
        interval = [percentile(draws, .025), percentile(draws, .975)]
    return {"n": len(ratios), "missing_pairs": missing,
            "median_after_over_before": statistics.median(ratios) if ratios else None,
            "ratio_distribution": summary(ratios), "bootstrap_95_percent_interval": interval}


def time_counter(stderr, label):
    matches = re.findall(r"(\d+)\s+" + re.escape(label), stderr)
    return int(matches[-1]) if matches else None


def execute(argv, cwd, timeout):
    process = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except BaseException:
        # /usr/bin/time has a child: killing only the wrapper would leave inference running.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
        raise
    return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


def artifact_files(binaries, model, prompt, bench_path):
    files = {**binaries, "model": model, "prompt": prompt,
             "harness": Path(__file__), "bench": Path(bench_path)}
    for arm, binary in binaries.items():
        bundles = sorted(path for path in binary.parent.glob("*.bundle") if path.is_dir())
        if not bundles:
            raise ValueError(f"preserve adjacent release .bundle resources beside {binary}")
        for bundle in bundles:
            for path in sorted(bundle.rglob("*")):
                if path.is_file() and path.name != ".DS_Store":
                    files[f"{arm}_resource:{path.relative_to(binary.parent)}"] = path
        for path in sorted(binary.parent.glob("*.dylib")):
            if not path.is_file():
                continue
            files[f"{arm}_library:{path.name}"] = path
    return files


def command_compare_loaded(args, bench):
    validate_policy(args.repetitions, args.soak)
    if len(args.models) != 1:
        raise bench.Refusal("compare-loaded takes exactly one GGUF model")
    model, prompt = Path(args.models[0]).resolve(), Path(args.prompt).resolve()
    binaries = {"before": Path(args.before).resolve(), "after": Path(args.after).resolve()}
    if not model.is_file() or model.suffix.lower() != ".gguf" or not prompt.is_file():
        raise bench.Refusal("a readable GGUF checkpoint and prompt file are required")
    if not all(path.is_file() for path in binaries.values()):
        raise bench.Refusal("both release BasaltRun artifacts must exist; this command does not build")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise bench.Refusal("the per-child timeout must be finite and positive")
    if args.tokens < 2 or args.context < 1 or args.batch < 1 or args.decode_batch < 1:
        raise bench.Refusal("invalid token/context/batch counts (tokens must be >= 2)")
    output = Path(args.output).resolve() if args.output else bench.RESULTS / f"loaded-{time.time_ns()}.json"
    directory = output.with_suffix(".runs")
    if output.exists() or directory.exists():
        raise bench.Refusal("choose an unused output path; existing evidence is never overwritten")
    directory.mkdir(parents=True)
    artifacts = artifact_files(binaries, model, prompt, bench.__file__)
    hashes = {name: bench.sha256(path) for name, path in artifacts.items()}
    report = {"protocol": "under-load-paired-v1", "status": "incomplete",
              "started_at_unix_seconds": time.time(),
              "resource_binding": "adjacent release bundles/dylibs; system frameworks bound by OS build",
              "valid_for_quiet_absolute_claims": False, "exclusive_machine_lease": False,
              "claim_scope": "paired observations under recorded shared load, not an idle hardware floor",
              "calibration": "quiet calibration is not used by this distinct protocol",
              "energy_comparison": None,
              "energy_note": "whole-SoC energy cannot be attributed under uncontrolled shared load",
              "machine": bench.machine_fingerprint(), "os": platform.mac_ver()[0],
              "checkout_commit": bench.git_commit(bench.BASALT_ROOT),
              "artifact_paths": {k: str(v) for k, v in artifacts.items()}, "sha256": hashes,
              "workload": {"model": str(model), "prompt": str(prompt), "tokens": args.tokens,
                           "context": args.context, "prefill_chunk": args.batch,
                           "decode_batch": args.decode_batch, "profile_steps": 1},
              "scope_note": "fresh process with warmed files/GPU, driver warm-up and one post-generation host-profile step",
              "percentile_note": "empirical process/batch-amortized samples, not service-level tail guarantees",
              "metric_definitions": {
                  "wall_seconds": "whole fresh-process invocation, including driver warm-up/profile instrumentation",
                  "generation_ttft_seconds": "from generation start, excludes model/tokenizer initialization",
                  "decode_batch_amortized_seconds": "median per-token batch service time, not individual token tails",
                  "gpu_decode_seconds": "generation-window mean per decoded step from device counter deltas"},
              "warmup_runs": [], "pairs": []}

    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    reference = None
    serial = 0

    def run(arm, phase):
        nonlocal serial, reference
        serial += 1
        destination = directory / f"{serial:04d}-{phase}-{arm}.json"
        argv = ["/usr/bin/time", "-l", str(binaries[arm]), "--model", str(model),
                "--prompt-file", str(prompt), "--tokens", str(args.tokens), "--ctx", str(args.context),
                "--prefill-chunk", str(args.batch), "--decode-batch", str(args.decode_batch),
                "--ignore-eos", "--profile-host", "1", "--backends", args.backends,
                "--label", "under-load-paired-v1",
                "--json", str(destination)]
        state_before = bench.read_die_state()
        cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        started_unix = time.time()
        started = time.monotonic()
        process = execute(argv, cwd=bench.BASALT_ROOT, timeout=args.timeout)
        wall = time.monotonic() - started
        cpu_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        destination.with_suffix(".stderr").write_text(process.stderr)
        if process.returncode:
            raise bench.Refusal(f"{arm} exited {process.returncode}; see {destination.with_suffix('.stderr')}")
        driver = json.loads(destination.read_text())
        if reference is None:
            reference = driver
        if not same_work(reference, driver, args.tokens):
            raise bench.Refusal(f"{arm} did not produce identical complete prompt/output IDs and configuration")
        timing = driver["timing"]
        profile = driver.get("host_profile") or {}
        decode = timing.get("decode_step_seconds", [])
        measurements = {
            "wall_seconds": wall,
            # Runs are serial; state-probe children are outside this CPU-accounting interval.
            "cpu_seconds": cpu_after.ru_utime + cpu_after.ru_stime - cpu_before.ru_utime - cpu_before.ru_stime,
            "driver_process_seconds": timing.get("process_seconds"),
            "generation_ttft_seconds": timing.get("time_to_first_token_seconds"),
            "generation_seconds": timing.get("generation_seconds"),
            "decode_batch_amortized_seconds": statistics.median(decode) if decode else None,
            "gpu_decode_seconds": profile.get("device_seconds") or None,
            "gpu_encode_seconds": profile.get("encode_seconds") or None,
            "peak_footprint_bytes": time_counter(process.stderr, "peak memory footprint"),
            "max_rss_bytes": time_counter(process.stderr, "maximum resident set size"),
            "instructions_retired": time_counter(process.stderr, "instructions retired"),
        }
        return {"arm": arm, "started_at_unix_seconds": started_unix,
                "driver_record": str(destination), "measurements": measurements,
                "state_before": state_before, "state_after": bench.read_die_state(),
                "selected_backends": driver["config"].get("selected_backends"),
                "region": driver.get("region")}

    save()
    try:
        started = time.monotonic()
        print(f"Under-load A/B: soaking both real workloads for >= {args.soak:g}s; no quiet-window wait", flush=True)
        while True:
            for arm in ("before", "after"):
                report["warmup_runs"].append(run(arm, "soak"))
            if time.monotonic() - started >= args.soak:
                break
        report["soak_actual_seconds"] = time.monotonic() - started
        save()
        for index, order in enumerate(pair_orders(args.repetitions)):
            pair = {"index": index, "order": order}
            for arm in order:
                pair[arm] = run(arm, "sample")
            report["pairs"].append(pair)
            save()
            print(f"pair {index + 1}/{args.repetitions}: {'/'.join(order)}", flush=True)
        final_artifacts = artifact_files(binaries, model, prompt, bench.__file__)
        if hashes != {name: bench.sha256(path) for name, path in final_artifacts.items()}:
            raise bench.Refusal("an artifact changed during the comparison")
        report["work_equivalent"] = True
        report["artifacts_stable"] = True
        report["metrics"] = {}
        for metric in report["pairs"][0]["before"]["measurements"]:
            values = [(p["before"]["measurements"][metric], p["after"]["measurements"][metric])
                      for p in report["pairs"]]
            result = paired_summary(values)
            result["before"] = summary([a for a, _ in values])
            result["after"] = summary([b for _, b in values])
            result["by_order"] = {
                first: paired_summary([values[i] for i, p in enumerate(report["pairs"]) if p["order"][0] == first])
                for first in ("before", "after")}
            report["metrics"][metric] = result
        regime = ("power_source", "low_power_mode", "thermal_state", "cpu_speed_limit")
        report["pairs_with_regime_changes"] = [p["index"] for p in report["pairs"] if any(
            len({str(p[arm][where].get(key)) for arm in ("before", "after")
                 for where in ("state_before", "state_after")}) > 1 for key in regime)]
        report["interval_note"] = "95% percentile bootstrap of observed paired medians, seed 0; not proof of causality"
        report["status"] = "complete"
        report["finished_at_unix_seconds"] = time.time()
        save()
    except Exception as error:
        report["status"] = "failed"
        report["finished_at_unix_seconds"] = time.time()
        report["failure"] = str(error)
        save()
        raise
    print(f"Under-load paired observations: {output}")
    for name in ("wall_seconds", "cpu_seconds", "generation_ttft_seconds", "decode_batch_amortized_seconds", "peak_footprint_bytes"):
        result = report["metrics"][name]
        print(f"  {name}: after/before={result['median_after_over_before']}, interval={result['bootstrap_95_percent_interval']}")
    if report["pairs_with_regime_changes"]:
        print("  WARNING: power/thermal regime changed inside recorded pairs; inspect them before interpreting ratios")
    return 0
