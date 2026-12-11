import math
import operator
import typing as tp

import torch
from torch import nn

import neuralset as ns


class EMAConfig(ns.BaseModel):
    decay: float = 0.999
    tau: int = 0
    update_every_n_steps: int = 1
    use_buffers: bool = False

    def decay_at(self, n_updates: int) -> float:
        if self.tau > 0:
            return self.decay * (1 - math.exp(-n_updates / self.tau))
        return self.decay


@torch.no_grad()
def update_ema(
    ema_model: nn.Module, model: nn.Module, decay: float, use_buffers: bool
) -> None:
    """In-place ``ema = decay * ema + (1 - decay) * live`` for parameters (and buffers)."""
    torch._foreach_lerp_(
        list(ema_model.parameters()), list(model.parameters()), 1.0 - decay
    )
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
        if use_buffers and buffer.is_floating_point():
            ema_buffer.lerp_(buffer, 1.0 - decay)
        else:  # integer buffers (e.g. num_batches_tracked), or live buffers
            ema_buffer.copy_(buffer)


def merge_ema_test_results(
    regular: dict[str, tp.Any],
    ema: dict[str, tp.Any],
    regular_score: float | torch.Tensor | None,
    ema_score: float | torch.Tensor | None,
    mode: str,
) -> dict[str, tp.Any]:
    """Name the EMA test results and pick the best total.

    Parameters
    ----------
    regular, ema : dict
        ``test/*`` results of the best live checkpoint, and of the best EMA
        checkpoint tested with its EMA weights as the model.
    regular_score, ema_score : float | Tensor | None
        Validation scores that selected each checkpoint (``best_model_score``).
    mode : "min" | "max"
        Whether a lower or a higher score is better.

    Returns
    -------
    dict
        ``test_ema/*`` from ``ema``, ``test_total/*`` from whichever checkpoint
        validated better (ties and a missing EMA score keep the regular one),
        and ``best_total_is_ema`` (0.0 or 1.0).
    """
    if mode not in ("min", "max"):
        raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
    better = operator.gt if mode == "max" else operator.lt
    is_ema = ema_score is not None and (
        regular_score is None or better(float(ema_score), float(regular_score))
    )

    def rename(results: dict[str, tp.Any], split: str) -> dict[str, tp.Any]:
        # split="test_ema": test/acc -> test_ema/acc; keys not under test/ are dropped
        return {
            f"{split}/{key.removeprefix('test/')}": value
            for key, value in results.items()
            if key.startswith("test/")
        }

    return {
        **rename(ema, "test_ema"),
        **rename(ema if is_ema else regular, "test_total"),
        "best_total_is_ema": float(is_ema),
    }
