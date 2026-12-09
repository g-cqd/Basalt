#!/bin/bash
# Prints a one-line machine-state snapshot (load, memory pressure, power source, thermal speed) before/after a
# benchmark so a noisy run on a busy or paging Mac cannot be mistaken for a code change.
env_snapshot() {
    local tag="${1:-env}"
    local load mem pressure power therm warn=""
    load="$(sysctl -n vm.loadavg 2>/dev/null | awk '{print $2, $3, $4}')"
    mem="$(sysctl -n kern.memorystatus_level 2>/dev/null || echo '?')"
    pressure="$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || echo '?')"
    power="$(pmset -g batt 2>/dev/null | head -n 1 | sed -E "s/.*'([^']+)'.*/\1/" || echo '?')"
    therm="$(pmset -g therm 2>/dev/null | awk '/CPU_Speed_Limit/ {print $NF}' | head -n 1 || true)"
    [ -z "$therm" ] && therm="100"
    local load1="${load%% *}"
    if awk -v l="${load1:-0}" -v p="${pressure:-1}" -v m="${mem:-100}" 'BEGIN { exit !(l > 6.0 || p > 1 || m < 35) }' 2>/dev/null; then
        warn=" [WARN: noisy/pressured machine]"
    fi
    printf '[%s] load=(%s) mem_level=%s%% vm_pressure=%s power=%s cpu_limit=%s%%%s\n' \
        "$tag" "$load" "$mem" "$pressure" "$power" "$therm" "$warn"
}
