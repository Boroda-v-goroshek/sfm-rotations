"""
ONNX export of the scene-embedding model (production preparation).

The embeddings stage of the pipeline is the only neural part that runs without
the native geometry stack, so it is what ships as ONNX: a frozen graph
images [B,3,H,W] -> L2-unnormalized descriptors [B,D]. The pose heads are not
exported (unused at inference), clustering and geometry stay in Python.

    export-onnx --checkpoint checkpoints/dinov2-large/best.pt \
        --output checkpoints/dinov2-large/best.onnx

The export is one-off per checkpoint; the resulting file lives next to the .pt
in DVC. reconstruct --backend onnx then runs the embeddings stage through
onnxruntime instead of torch (numerically equivalent, checked by tests).
"""

import logging
from pathlib import Path
from typing import Any

import click
import numpy as np
import torch
from omegaconf import OmegaConf

from sfm_rotations import __version__

logger = logging.getLogger("export-onnx")

# Opset 17: достаточно для ViT (LayerNorm/GELU/matmul) и поддерживается onnxruntime 1.x.
ONNX_OPSET = 17
ONNX_INPUT_NAME = "images"
ONNX_OUTPUT_NAME = "embeddings"


class EmbeddingGraph(torch.nn.Module):
    """Model forward narrowed to embeddings only: the ONNX graph's single output."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images)[0]


def export(
    checkpoint: str | Path,
    output: str | Path,
    image_size: int | None = None,
    opset: int = ONNX_OPSET,
) -> Path:
    """
    Export the checkpoint's embedding model to an ONNX file.

    Parameters
    ----------
    checkpoint:
        Trained checkpoint with model_config (see train.py).
    output:
        Where to write the .onnx file.
    image_size:
        Input side; default: model_config["image_size"] from the checkpoint.
    opset:
        ONNX opset version.

    Returns
    -------
    path of the written file

    """
    from sfm_rotations.infer import load_model

    cfg = OmegaConf.create({"checkpoint": str(checkpoint)})
    model, checkpoint_dict = load_model(cfg, "cpu")
    size = int(image_size or checkpoint_dict["model_config"].get("image_size", 224))

    graph = EmbeddingGraph(model).eval()
    sample = torch.zeros(1, 3, size, size)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        graph,
        (sample,),
        str(output_path),
        input_names=[ONNX_INPUT_NAME],
        output_names=[ONNX_OUTPUT_NAME],
        dynamic_axes={ONNX_INPUT_NAME: {0: "batch"}, ONNX_OUTPUT_NAME: {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )

    import onnx

    onnx.checker.check_model(str(output_path))
    logger.info("exported %s -> %s (input %s [batch,3,%d,%d])", checkpoint, output_path, ONNX_INPUT_NAME, size, size)
    return output_path


def onnx_path_for(checkpoint: str | Path) -> Path:
    """Default ONNX location: next to the checkpoint with the .onnx suffix."""
    path = Path(checkpoint)
    return path.with_suffix(".onnx")


def load_session(onnx_path: str | Path) -> Any:
    """
    Create an onnxruntime session for the exported graph.

    Raises
    ------
    FileNotFoundError
        With a hint to run export-onnx first.

    """
    import onnxruntime

    path = Path(onnx_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"нет ONNX-модели {path}; сначала: export-onnx --checkpoint <best.pt> --output {path}",
        )
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run_embeddings(session: Any, images: torch.Tensor) -> np.ndarray:
    """Embed a torch batch [B,3,H,W] through the session, returning numpy [B,D]."""
    return session.run([ONNX_OUTPUT_NAME], {ONNX_INPUT_NAME: images.cpu().numpy()})[0]


def verify(checkpoint: str | Path, onnx_path: str | Path, image_size: int | None = None) -> float:
    """
    Numerical parity of the exported graph: cosine(torch, onnx) on random inputs.

    Returns
    -------
    worst cosine over batch rows (1.0 = identical)

    """
    from sfm_rotations.infer import load_model

    cfg = OmegaConf.create({"checkpoint": str(checkpoint)})
    model, checkpoint_dict = load_model(cfg, "cpu")
    size = int(image_size or checkpoint_dict["model_config"].get("image_size", 224))
    batch = torch.randn(4, 3, size, size)
    with torch.no_grad():
        torch_embeddings = model(batch)[0].numpy()
    onnx_embeddings = run_embeddings(load_session(onnx_path), batch)
    norm = np.linalg.norm(torch_embeddings, axis=1) * np.linalg.norm(onnx_embeddings, axis=1)
    cosine = (torch_embeddings * onnx_embeddings).sum(axis=1) / norm
    return float(cosine.min())


@click.command(name="export-onnx")
@click.option("--checkpoint", required=True, metavar="PT", help="чекпоинт с model_config (best.pt)")
@click.option(
    "--output",
    default=None,
    metavar="ONNX",
    help="куда писать (default: <checkpoint>.onnx)",
)
@click.option("--image-size", type=int, default=None, help="сторона входа (default: из model_config)")
@click.option(
    "--verify",
    "do_verify",
    is_flag=True,
    help="после экспорта проверить численное совпадение torch/onnx",
)
@click.version_option(__version__, prog_name="export-onnx")
def export_onnx(checkpoint: str, output: str | None, image_size: int | None, do_verify: bool) -> int:
    """
    Экспортировать модель эмбеддингов чекпоинта в ONNX (этап embeddings для --backend onnx).

    Returns
    -------
    process exit code: 0 ok, 2 usage error, 1 unexpected failure

    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    output_path = Path(output) if output else onnx_path_for(checkpoint)
    try:
        export(checkpoint, output_path, image_size)
        if do_verify:
            worst = verify(checkpoint, output_path, image_size)
            logger.info("verify: min cosine(torch, onnx) = %.8f", worst)
            if worst < 0.999:
                logger.error("verify: torch и onnx расходятся (cosine %.6f < 0.999)", worst)
                return 1
        return 0
    except (FileNotFoundError, KeyError) as error:
        logger.error("%s", error)
        return 2
    except Exception:  # noqa: BLE001
        logger.exception("unexpected failure")
        return 1


def run_console() -> None:
    """Console-script wrapper: export_onnx() -> sys.exit."""
    import sys

    sys.exit(export_onnx())


if __name__ == "__main__":
    run_console()
