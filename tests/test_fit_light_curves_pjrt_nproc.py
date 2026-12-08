"""The light-curve fitter enlarges XLA's CPU thread pools when it runs parallel chains."""

import os
import subprocess
import sys

import pytest

CHECK = (
    "import os; from qvc.light_curve import fit_light_curves; "
    "print(os.environ.get('PJRT_NPROC', 'unset'))"
)


def _pjrt_nproc_after_import(env_updates):
    env = {k: v for k, v in os.environ.items() if k != "PJRT_NPROC"}
    env.update(env_updates)
    env.setdefault("MPLBACKEND", "Agg")
    out = subprocess.run(
        [sys.executable, "-c", CHECK], env=env, capture_output=True, text=True, check=True
    )
    return out.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize(
    "env_updates, expected",
    [
        ({"NUM_CORES": "1"}, "unset"),
        ({"NUM_CORES": "3"}, "6"),
        ({"NUM_CORES": "3", "PJRT_NPROC": "8"}, "8"),
    ],
)
def test_pjrt_nproc_set_only_for_several_host_devices(env_updates, expected):
    assert _pjrt_nproc_after_import(env_updates) == expected
