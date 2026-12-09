from __future__ import annotations

import pytest
from common import build_project_cli_parser


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_schema_belongs_to_qka_subsampling():
    parser, _ = build_project_cli_parser()
    assert "QKA_subsampling" in parser.description


def test_cli_parses_paper_flags():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(
        [
            "--optimizer",
            "ADAM",
            "--ansatz",
            "RA",
            "--subkernel-size",
            "full",
            "--num-subkernels",
            "4",
        ]
    )
    assert (
        args.optimizer == "ADAM"
        and args.subkernel_size == "full"
        and args.num_subkernels == 4
    )
