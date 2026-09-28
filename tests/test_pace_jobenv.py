import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'jobenv', Path(__file__).resolve().parents[1] / 'pace' / 'jobenv.py')
jobenv = importlib.util.module_from_spec(spec); spec.loader.exec_module(jobenv)


def _array_env(task, job='4412007'):
    return {'SLURM_ARRAY_JOB_ID': job, 'SLURM_ARRAY_TASK_ID': str(task),
            'SLURM_JOB_ID': str(int(job) + task + 1)}


def test_all_35_array_tasks_get_disjoint_ports():
    ports = [p for t in range(35) for p in jobenv.allocate_ports(_array_env(t), is_free=lambda p: True)]
    assert len(ports) == len(set(ports)) == 105
    assert all(1024 < p < 65536 for p in ports)


def test_busy_ports_are_skipped():
    busy = set(jobenv.allocate_ports(_array_env(0), is_free=lambda p: True))
    got = jobenv.allocate_ports(_array_env(0), is_free=lambda p: p not in busy)
    assert not busy & set(got)


def test_instance_names_are_unique_and_apptainer_safe():
    names = {jobenv.instance_name(jobenv.job_key(_array_env(t))) for t in range(35)}
    assert len(names) == 35
    assert all(n.replace('_', '').isalnum() for n in names)


def test_non_slurm_key_falls_back_to_the_process():
    assert jobenv.job_key({}).startswith('local')


def test_every_probed_port_is_below_the_linux_ephemeral_range():
    # 32768+ is where the kernel hands out client ports (net.ipv4.ip_local_port_range)
    probed = []

    def record_busy(p):
        probed.append(p)
        return False

    top_slot = str(jobenv.SLOTS - 1)                  # job id whose slot is the last one
    for environ in (_array_env(34, job=top_slot), {'SLURM_JOB_ID': top_slot}):
        try:
            jobenv.allocate_ports(environ, is_free=record_busy)
        except RuntimeError:
            pass
    assert min(probed) >= jobenv.BASE > 1024
    assert max(probed) < 32768
