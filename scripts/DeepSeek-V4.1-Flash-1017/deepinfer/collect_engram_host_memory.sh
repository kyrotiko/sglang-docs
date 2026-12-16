#!/usr/bin/env bash
# Read-only snapshot for MemFabric MallocFromHost failures on single-node A5.
set -eu
shopt -s nullglob

output=$(mktemp -d "${PWD}/engram-host-memory-XXXXXXXX")
report="$output/host-memory.txt"

read_cgroup() {
    local path=$1 file
    shift
    for file in "$@"; do
        if [[ -r "$path/$file" ]]; then
            printf '%s\n' "$path/$file"
            cat "$path/$file"
        fi
    done
}

{
    date -Is
    uname -sr
    printf 'Base page size (bytes): %s\n' "$(getconf PAGESIZE)"
    grep -E '^(MemTotal|MemAvailable|MemFree|HugePages_[A-Za-z]+|Hugepagesize|Hugetlb):' /proc/meminfo
    grep -E '^(Cpus|Mems)_allowed_list:' /proc/self/status
    grep 'Max locked memory' /proc/self/limits
    for node in /sys/devices/system/node/node[0-9]*; do
        printf '\n%s CPUs %s\n' "${node##*/}" "$(<"$node/cpulist")"
        grep -E ' (MemTotal|MemFree|FilePages|SReclaimable):' "$node/meminfo"
        for page in "$node"/hugepages/hugepages-*; do
            printf '%s free=%s total=%s\n' "${page##*/}" "$(<"$page/free_hugepages")" "$(<"$page/nr_hugepages")"
        done
    done

    while IFS=: read -r hierarchy controllers rel; do
        case ",$controllers," in
            ,,) mount=/sys/fs/cgroup ;;
            *,memory,*) mount=/sys/fs/cgroup/memory ;;
            *,hugetlb,*) mount=/sys/fs/cgroup/hugetlb ;;
            *) continue ;;
        esac
        path="$mount${rel%/}"
        [[ -d "$path" ]] || path=$mount
        while [[ -d "$path" ]]; do
            read_cgroup "$path" memory.current memory.max memory.events memory.usage_in_bytes memory.limit_in_bytes memory.failcnt
            for file in "$path"/hugetlb.*.current "$path"/hugetlb.*.max "$path"/hugetlb.*.events "$path"/hugetlb.*.failcnt "$path"/hugetlb.*.limit_in_bytes "$path"/hugetlb.*.usage_in_bytes; do
                read_cgroup "$path" "${file##*/}"
            done
            [[ "$path" != "$mount" ]] || break
            path=${path%/*}
        done
    done < /proc/self/cgroup

    if [[ -r /proc/buddyinfo ]]; then
        printf '\nBuddy free blocks by NUMA node, zone and order\n'
        cat /proc/buddyinfo
    fi
    if command -v mfcli >/dev/null; then
        printf '\nMemFabric estimate for 2 MiB allocations\n'
        mfcli mem scan -m 2 || printf 'mfcli scan returned %s\n' "$?"
    else
        printf '\nmfcli unavailable\n'
    fi
    printf '\nLargest visible processes (RSS in KiB)\n'
    ps -eo pid,comm,rss --sort=-rss | head -n 12 || true
    printf '\nNPU usage and topology\n'
    if command -v npu-smi >/dev/null; then
        npu-smi info || true
        npu-smi info -t topo -i 0 || true
    fi
} > "$report" 2>&1

tar -czf "$output.tar.gz" -C "$output" host-memory.txt
printf 'Report: %s.tar.gz\n' "$output"
