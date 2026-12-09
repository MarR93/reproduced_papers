"""Every named config overlays the defaults into a complete, placeholder-free config."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest
from common import PROJECT_DIR, load_project_defaults

from runtime_lib.config import deep_update

CONFIG_FILES = sorted(
    path
    for path in (PROJECT_DIR / "configs").glob("*.json")
    if path.name != "defaults.json"
)
SWEEP_FILES = sorted((PROJECT_DIR / "configs" / "sweeps").glob("*.json"))


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda path: path.stem)
def test_named_config_is_complete(path):
    cfg = deep_update(deepcopy(load_project_defaults()), json.loads(path.read_text()))
    assert "<<" not in json.dumps(cfg)
    assert cfg["experiment"]["kind"] in ("qka", "classical_grid")
    assert cfg["experiment"]["validity_label"]
    if cfg["experiment"]["kind"] == "qka":
        assert cfg["training"]["optimizer"] in ("SPSA", "ADAM", "GD")
        kernel = cfg["kernel"]
        if kernel["backend"] == "statevector":
            assert kernel["feature_map"] in ("zz", "covariant", "iqp")
            assert kernel["ansatz"] in ("HE", "RA")
        else:
            assert kernel["backend"] == "merlin"
            assert path.stem.endswith("_merlin")
            assert kernel["ansatz"] == "mesh"
            assert kernel["num_photons"] >= 2
            assert len(kernel["mixer_seeds"]) == len(kernel["encoding_layers"])
            assert cfg["experiment"]["validity_label"].startswith("MerLin adaptation")
    else:
        assert set(cfg["classical_grid"]) >= {
            "kernels",
            "c_values",
            "gamma_values",
            "poly_gamma_values",
            "validation_fraction",
        }


@pytest.mark.parametrize("path", SWEEP_FILES, ids=lambda path: path.stem)
def test_sweep_spec_points_to_a_config(path):
    spec = json.loads(path.read_text())
    base = json.loads((PROJECT_DIR / spec["base_config"]).read_text())
    assert spec["seeds"]
    if base["experiment"]["kind"] == "classical_grid":
        # Classical baselines expand to one run per seed.
        assert "cells" not in spec and "ansatze" not in spec
        return
    assert spec["ansatze"] and spec["cells"]
    for cell in spec["cells"]:
        assert cell[0] == "full" or (isinstance(cell[0], int) and cell[0] % 2 == 0)


def test_paper_optimizer_settings_match_appendix_a():
    for dataset, maxiter in (("zz", 200), ("coset", 400)):
        spsa = json.loads(
            (PROJECT_DIR / f"configs/{dataset}_spsa_original.json").read_text()
        )["training"]
        assert spsa["optimizer_options"] == {
            "maxiter": maxiter,
            "learning_rate": 0.01,
            "perturbation": 0.05,
        }
        adam = json.loads(
            (PROJECT_DIR / f"configs/{dataset}_adam_original.json").read_text()
        )["training"]
        assert (
            adam["optimizer_options"]["tol"] == 1e-6
            and adam["optimizer_options"]["learning_rate"] == 0.01
        )
        gd = json.loads(
            (PROJECT_DIR / f"configs/{dataset}_gd_original.json").read_text()
        )["training"]
        assert (
            gd["optimizer_options"]["tol"] == 1e-7
            and gd["optimizer_options"]["perturbation"] is None
        )
