#!/usr/bin/env python3
"""Itemise one `basalt-run --profile-host` record.

Device terms come from the generation the wall clock timed; host terms come from
the profile loop that follows it. See `HostProfile.swift` for why those are two
windows and not one.
"""
import json
import statistics
import sys


def main() -> None:
    with open(sys.argv[1]) as handle:
        record = json.load(handle)
    steps = record["timing"]["decode_step_seconds"]
    step = statistics.median(steps)
    profile = record.get("host_profile")
    print(f"decode step (stream)  {step * 1000:8.4f} ms   caller wall clock, median")
    if profile:
        device = profile["device_seconds"]
        submission = profile["submission_seconds"]
        boundary = profile["boundary_seconds"]
        sampling = profile["sampling_seconds"]
        print(f"  submission          {submission * 1000:8.4f} ms   "
              f"(generation, n={profile['generation_steps']})")
        print(f"    device            {device * 1000:8.4f} ms   GPU clock")
        print(f"    encode+commit     {profile['encode_seconds'] * 1000:8.4f} ms")
        print(f"    round trip        {profile['round_trip_seconds'] * 1000:8.4f} ms   "
              "commit->start, end->wake")
        print(f"  boundary            {boundary * 1000:8.4f} ms   "
              f"gather/rope/readback/widen (n={profile['iterations']})")
        print(f"  sampling            {sampling * 1000:8.4f} ms   distribution + draw")
        residual = step - submission - boundary - sampling
        print(f"  stream overhead     {residual * 1000:8.4f} ms   yield, allocs, stop checks")
        print(f"  HOST TOTAL          {(step - device) * 1000:8.4f} ms")
    prefill = record["timing"]["prefill_seconds"]
    if prefill is not None:
        print(f"prefill wall          {prefill * 1000:8.3f} ms")
    print(f"prefill device        {record['region']['prefill_device_seconds'] * 1000:8.3f} ms")


if __name__ == "__main__":
    main()
