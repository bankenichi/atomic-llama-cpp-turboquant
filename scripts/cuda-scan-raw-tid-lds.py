#!/usr/bin/env python3
# Scan CUDA SASS for shared-memory loads addressed by the raw thread index register.
#
# Why: nvcc 12.8 (NVVM) miscompiled the FlashAttention vec kernel's q8_1 Q staging for sm_120a. A store made
# only by lane 0 of each 8-lane group was simplified with that lane condition, and the unconditional load after
# __syncthreads reused the simplified address, so the kernel read `[KQ + tid + 128]` instead of
# `[KQ + (tid & 120) + 128]` (wrong scale for 7 lanes in 8, misaligned for 3 in 4). In SASS that shows up as an
# `LDS Rx, [Rtid+...]` where Rtid still holds `S2R Rtid, SR_TID.X`. The source no longer has the lane condition
# (fattn-common.cuh, quantize_q8_1_to_shared), so a new compiler should produce no such load in the vec kernels;
# this script is how to check that after a CUDA toolkit upgrade, without a GPU.
#
# A hit is a lead, not a verdict: a kernel may legitimately index shared memory by the plain thread index (one
# float per thread at byte offset tid would not be aligned, but a byte array would). Every hit in a fattn-vec
# instance is suspect, because that kernel never indexes shared memory by the raw thread id in bytes.
#
# Usage (no GPU needed):
#   1. Build ggml-cuda for the architecture to check (e.g. CMAKE_CUDA_ARCHITECTURES=120a).
#   2. Dump the SASS of the vec FlashAttention instances, one file per object:
#        cuobjdump -sass <build>/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/Release/template-instances/fattn-vec-instance-<K>-<V>.cu.obj > <K>-<V>.sass
#      (Ninja builds; with other generators find the object files under the build tree. cuobjdump also reads the
#      whole ggml-cuda DLL/.so, which is slower but covers every kernel.)
#   3. python scripts/cuda-scan-raw-tid-lds.py *.sass
#      Or let the script call cuobjdump itself:
#        python scripts/cuda-scan-raw-tid-lds.py --cuobjdump <file.obj|ggml-cuda.dll> [...]
#   The script prints every suspicious load with its kernel name and one summary line per input; it exits with 1
#   if any input has a hit, 0 otherwise.
#
# Written by an AI agent (Claude Opus 5.5) for this fork.
import argparse
import re
import subprocess
import sys

FUNC_RE = re.compile(r'Function : (\S+)')
S2R_RE  = re.compile(r'S2R (R\d+), SR_TID\.X')
LDS_RE  = re.compile(r'\bLDS(\.\w+)? (R\d+), \[(R\d+)(\+UR\d+)?(\+0x[0-9a-f]+)?\]')
# first destination register of an instruction line, optionally predicated
DEF_RE  = re.compile(r'^\s+/\*[0-9a-f]+\*/\s+(?:@!?P\d\s+)?\S+\s+(R\d+)[,\s]')


def scan_lines(name, lines):
    func, tid_reg, tid_live = '?', None, False
    hits = 0
    for line in lines:
        m = FUNC_RE.search(line)
        if m:
            func, tid_reg, tid_live = m.group(1), None, False
            continue
        m = S2R_RE.search(line)
        if m:
            tid_reg, tid_live = m.group(1), True
            continue
        if not tid_live:
            continue
        m = LDS_RE.search(line)
        if m and m.group(3) == tid_reg:
            hits += 1
            print('%s: %s: %s' % (name, func[:90], line.strip()[:110]))
        d = DEF_RE.match(line)
        if d and d.group(1) == tid_reg and 'S2R' not in line:
            tid_live = False  # the register now holds something else
    print('%s: %d raw-tid shared loads' % (name, hits))
    return hits


def main():
    ap = argparse.ArgumentParser(description='Find shared loads addressed by the raw thread index in CUDA SASS.')
    ap.add_argument('--cuobjdump', action='store_true',
                    help='inputs are binaries (object files, DLL/.so); run cuobjdump -sass on each')
    ap.add_argument('--cuobjdump-exe', default='cuobjdump', help='cuobjdump to run (default: from PATH)')
    ap.add_argument('inputs', nargs='+', help='SASS text files, or binaries with --cuobjdump')
    args = ap.parse_args()

    total = 0
    for path in args.inputs:
        if args.cuobjdump:
            out = subprocess.run([args.cuobjdump_exe, '-sass', path], check=True,
                                 capture_output=True, text=True, errors='replace').stdout
            total += scan_lines(path, out.splitlines())
        else:
            with open(path, encoding='utf-8', errors='replace') as f:
                total += scan_lines(path, f)
    return 1 if total else 0


if __name__ == '__main__':
    sys.exit(main())
