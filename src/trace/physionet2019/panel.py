"""Frozen-panel selection and scoring for separately authorized array inputs."""
import numpy as np
import torch

from .forecasting import persistence, trajectories
from .proper_scores import STREAMS, score

PANEL_SIZE = 64
CHUNK = 16
DRAWS = 200


def panel_origins(eligible_origin_counts):
    """Select from patient rows in frozen sorted order, with first origin at index 3."""
    counts = np.asarray(eligible_origin_counts)
    eligible = np.flatnonzero(counts > 0)
    rng = np.random.default_rng(4317)
    origins = {int(i): int(rng.integers(3, 3 + counts[i])) for i in eligible}
    selected = np.sort(rng.choice(eligible, min(PANEL_SIZE, len(eligible)), replace=False))
    return selected, np.array([origins[int(i)] for i in selected], dtype=np.int64)


@torch.no_grad()
def score_model_panel(model_name, model, context, truth, observed):
    """Return [stream, patient, horizon, metric/count] using frozen chunk streams."""
    result = []
    for stream in STREAMS:
        blocks = []
        for at in range(0, len(context), CHUNK):
            sl = slice(at, at + CHUNK)
            substream = int(np.random.SeedSequence([stream, at]).generate_state(1)[0])
            paths = trajectories(model_name, model, context[sl], 48, draws=DRAWS,
                                 generator=torch.Generator().manual_seed(substream))
            if not torch.isfinite(paths).all():
                raise FloatingPointError("Nonfinite frozen paths")
            blocks.append(score(paths, truth[sl], observed[sl]))
        result.append(np.concatenate(blocks))
    return np.stack(result)


def score_point_mass_panel(context, truth, observed):
    return score(persistence(context, 48)[None], truth, observed)
