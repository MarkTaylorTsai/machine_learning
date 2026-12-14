from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

import train

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib


def test_parse_args_defaults_point_next_to_the_script() -> None:
    args = train.parse_args([])

    assert args.data == train.HERE / "train.ft.txt"
    assert args.model.name == "trained_model.h5"
    assert args.tokenizer.name == "tokenizer.json"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--test-size", "1"], "--test-size"),
        (["--epochs", "0"], "--epochs must be at least 1"),
        (["--batch-size", "-3"], "--batch-size must be at least 1"),
        (["--patience", "-1"], "--patience"),
        (["--data", "missing.ft.txt"], "data file not found"),
    ],
)
def test_parse_args_rejects_bad_values(argv: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        train.parse_args(argv)
    assert message in capsys.readouterr().err


def test_requirements_match_pyproject(root: Path) -> None:
    with (root / "pyproject.toml").open("rb") as handle:
        declared = tomllib.load(handle)["project"]["dependencies"]
    lines = (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
    pinned = [line.strip() for line in lines if line.strip() and not line.startswith("#")]

    def normalise(spec: str) -> str:
        return re.sub(r"\s+", "", spec).lower()

    assert sorted(map(normalise, pinned)) == sorted(map(normalise, declared))


@pytest.mark.tensorflow
def test_short_training_run_writes_all_outputs(tmp_path: Path, root: Path) -> None:
    data = tmp_path / "small.ft.txt"
    lines = (root / "train.ft.txt").read_text(encoding="utf-8").splitlines()
    data.write_text("\n".join(lines[:400]) + "\n", encoding="utf-8")
    outputs = {name: tmp_path / name for name in ("model.h5", "tokenizer.json", "meta.json")}

    code = train.main(
        [
            "--data", str(data),
            "--model", str(outputs["model.h5"]),
            "--tokenizer", str(outputs["tokenizer.json"]),
            "--meta", str(outputs["meta.json"]),
            "--epochs", "1",
            "--vocab-size", "500",
            "--max-len", "50",
        ]
    )  # fmt: skip

    assert code == 0
    assert all(path.is_file() for path in outputs.values())
