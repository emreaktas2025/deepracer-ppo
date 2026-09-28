"""
Per-job simulator identity on a shared ICE node (Revision 8 spec §7.2).

The simulator harness derives every port from hash($USER) and names every
Apptainer instance `deepracer`, so two jobs from one account on one node
collide. Array tasks get a deterministic, disjoint port triple (base from the
array job id, offset by task id). A bind probe then steps past any port some
other process already holds. Two unrelated jobs probing in the same instant
can still race; the per-array layout makes that the only case.

    eval "$(python pace/jobenv.py)"
"""
from __future__ import annotations

import os
import re
import socket
import sys
from typing import Callable, Mapping

# Every port stays below 32768, where Linux's ephemeral range (the kernel's
# client ports) begins: the highest probe is
# BASE + (SLOTS-1)*SLOT_WIDTH + 120 + 2997 + 2 = 32191. A slot holds the 35
# array tasks (offsets 0..104) and the non-array triple at +120.
BASE, SLOTS, SLOT_WIDTH, SPAN = 10000, 150, 128, 3
PROBE_RANGE = 3000


def job_key(environ: Mapping[str, str]) -> str:
    if environ.get('SLURM_ARRAY_JOB_ID') and environ.get('SLURM_ARRAY_TASK_ID'):
        return f"{environ['SLURM_ARRAY_JOB_ID']}_{environ['SLURM_ARRAY_TASK_ID']}"
    if environ.get('SLURM_JOB_ID'):
        return environ['SLURM_JOB_ID']
    return f'local{os.getpid()}'


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(('127.0.0.1', port))
            return True
        except OSError:
            return False


def allocate_ports(environ: Mapping[str, str],
                   is_free: Callable[[int], bool] = port_free) -> tuple[int, int, int]:
    if environ.get('SLURM_ARRAY_JOB_ID') and environ.get('SLURM_ARRAY_TASK_ID'):
        slot = int(environ['SLURM_ARRAY_JOB_ID']) % SLOTS
        start = BASE + slot * SLOT_WIDTH + int(environ['SLURM_ARRAY_TASK_ID']) * SPAN
    else:
        seed = int(environ.get('SLURM_JOB_ID', os.getpid()))
        start = BASE + (seed % SLOTS) * SLOT_WIDTH + 120      # clear of array offsets 0..119
    for offset in range(0, PROBE_RANGE, SPAN):
        triple = tuple(start + offset + i for i in range(SPAN))
        if all(is_free(p) for p in triple):
            return triple
    raise RuntimeError(f'no free port triple near {start}')


def instance_name(key: str) -> str:
    return 'deepracer_' + re.sub(r'[^A-Za-z0-9]', '_', key)


if __name__ == '__main__':
    key = job_key(os.environ)
    gym, gazebo, ros = allocate_ports(os.environ)
    sys.stdout.write(
        f'export DR_INSTANCE={instance_name(key)} DR_GYM_PORT={gym} '
        f'DR_GAZEBO_PORT={gazebo} DR_ROS_PORT={ros}\n'
    )
