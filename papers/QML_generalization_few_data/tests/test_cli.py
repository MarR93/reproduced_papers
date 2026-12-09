from __future__ import annotations

import pytest
from common import build_project_cli_parser


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_sweep_flags_parse():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(
        ["--n-qubits", "12", "--n-train", "14", "--train-distribution", "haar"]
    )
    assert (
        args.n_qubits == 12 and args.n_train == 14 and args.train_distribution == "haar"
    )
