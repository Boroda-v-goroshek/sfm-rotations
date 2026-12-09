"""
ONNX export of the embedding model and the `--backend onnx` path of the pipeline.

The parity test uses the tiny random DINOv2 stand-in from tests.contracts.synthetic:
export and onnxruntime run offline on CPU, and cosine(torch, onnx) must be ~1 —
that is the contract of the embeddings stage: the backend may be faster, it may
not be different.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from sfm_rotations import export_onnx
from tests.contracts.synthetic import TinyAutoModel
from tests.test_reconstruct_cli import base_args
from tests.test_reconstruct_cli import make_input


@pytest.fixture
def tiny_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Tiny-DINOv2 checkpoint in the train.py format (model_config inside)."""
    from sfm_rotations import model as model_module
    from sfm_rotations.model import SfMModel

    monkeypatch.setattr(model_module, "AutoModel", TinyAutoModel)
    path = tmp_path / "tiny.pt"
    torch.save(
        {
            "model": SfMModel(embedding_dim=256).state_dict(),
            "model_config": {"backbone": "tiny", "embedding_dim": 256, "pooling": "cls", "image_size": 224},
            "postprocess": {"cluster_distance": 0.3, "min_cluster_size": 3, "linkage": "average"},
        },
        path,
    )
    return path


def test_export_and_parity(tiny_checkpoint: Path, tmp_path: Path):
    onnx_path = tmp_path / "tiny.onnx"
    written = export_onnx.export(tiny_checkpoint, onnx_path)
    assert written.is_file() and written.stat().st_size > 0

    worst_cosine = export_onnx.verify(tiny_checkpoint, onnx_path)
    assert worst_cosine > 0.999, f"torch и onnx расходятся: cosine {worst_cosine}"


def test_default_onnx_path_next_to_checkpoint():
    assert export_onnx.onnx_path_for("checkpoints/dinov2-large/best.pt") == Path(
        "checkpoints/dinov2-large/best.onnx",
    )


def test_session_missing_file_hint(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="export-onnx"):
        export_onnx.load_session(tmp_path / "absent.onnx")


def test_pipeline_onnx_backend_matches_torch(
    tmp_path: Path,
    tiny_checkpoint: Path,
    fake_reconstructor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Full CLI run with --backend onnx == run with --backend torch.

    Real tiny model through both backends (no fake embeddings here): the JSONs
    must be numerically identical, which is exactly what the cache contract
    claims about backends (execution-only, not in the fingerprint).
    """
    from sfm_rotations import cli
    from sfm_rotations import model as model_module

    monkeypatch.setattr(model_module, "AutoModel", TinyAutoModel)
    input_dir = make_input(tmp_path)
    export_onnx.export(tiny_checkpoint, tmp_path / "tiny.onnx")

    outputs = {}
    for backend in ("torch", "onnx"):
        output = tmp_path / f"result_{backend}.json"
        code = cli.main(
            [
                *base_args(input_dir, output, tiny_checkpoint),
                "--backend",
                backend,
                "--onnx-path",
                str(tmp_path / "tiny.onnx"),
            ],
        )
        assert code == 0
        outputs[backend] = output

    import json

    with open(outputs["torch"], encoding="utf-8") as file:
        torch_result = json.load(file)
    with open(outputs["onnx"], encoding="utf-8") as file:
        onnx_result = json.load(file)
    assert onnx_result["meta"]["backend"] == "onnx"

    def poses(result: dict) -> list:
        return [
            [image["scene"], image["rotation_matrix"], image["translation_vector"]]
            for dataset in result["datasets"]
            for image in dataset["images"]
        ]

    torch_poses, onnx_poses = poses(torch_result), poses(onnx_result)
    assert len(torch_poses) == len(onnx_poses) == 10
    for (scene_a, rot_a, trans_a), (scene_b, rot_b, trans_b) in zip(torch_poses, onnx_poses, strict=True):
        assert scene_a == scene_b
        assert np.allclose(np.array(rot_a if rot_a else 0), np.array(rot_b if rot_b else 0), atol=1e-5)
        assert np.allclose(np.array(trans_a if trans_a else 0), np.array(trans_b if trans_b else 0), atol=1e-5)


def test_pipeline_backend_not_in_fingerprint(
    tmp_path: Path,
    tiny_checkpoint: Path,
    fake_reconstructor: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
):
    """Backend — параметр исполнения: кэш torch-прогона валиден для onnx-прогона."""
    from sfm_rotations import cli
    from sfm_rotations import model as model_module

    monkeypatch.setattr(model_module, "AutoModel", TinyAutoModel)
    input_dir = make_input(tmp_path)
    output = tmp_path / "result.json"
    export_onnx.export(tiny_checkpoint, tmp_path / "tiny.onnx")
    args = base_args(input_dir, output, tiny_checkpoint)

    assert cli.main(args) == 0
    # --resume с другим backend обязан отработать, а не упасть "кэш не соответствует":
    # fingerprint не включает backend/device/num_threads.
    assert cli.main([*args, "--backend", "onnx", "--onnx-path", str(tmp_path / "tiny.onnx"), "--resume"]) == 0
