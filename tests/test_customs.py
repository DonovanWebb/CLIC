import os

import click
import pytest

from clic.utils.customs import WildCardType, get_n_workers


def test_get_n_workers_uses_first_configured_slurm_variable(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16(x2)")
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "8")

    assert get_n_workers() == 16


def test_get_n_workers_falls_back_to_cpu_count(monkeypatch):
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.delenv("SLURM_JOB_CPUS_PER_NODE", raising=False)
    monkeypatch.delenv("SLURM_CPUS_ON_NODE", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)

    assert get_n_workers() == 6


def test_wildcard_path_accepts_a_matching_glob(tmp_path):
    (tmp_path / "particle.mrc").touch()
    pattern = str(tmp_path / "*.mrc")
    path_type = WildCardType(exists=True)

    assert path_type.convert(pattern, None, None) == pattern


def test_wildcard_path_rejects_missing_path_when_required():
    path_type = WildCardType(exists=True)

    with pytest.raises(click.BadParameter, match="does not exist"):
        path_type.convert("missing-particle.mrc", None, None)
