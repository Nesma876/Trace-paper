"""Synthetic checks for target-free forecasts and paired distributions."""
import numpy as np
import torch

from trace.physionet2019.forecasting import persistence, trajectories
from trace.physionet2019.internal import make_model
from trace.physionet2019.probabilistic_inference import ALL, paired_probabilistic_scores
from trace.physionet2019.panel import panel_origins
from trace.physionet2019.multiplicity import adjusted_percentile_limits


def test_persistence_fallback_and_seeded_rssm_reset_window():
    x=torch.zeros((2,4,99))
    x[...,66:]=-1
    x[:, -1, 1]=2
    x[:, -1,67]=0
    p=persistence(x,4)
    assert p.shape==(2,4,33)
    assert (p[...,0]==0).all() and (p[...,1]==2).all()
    model=make_model("rssm").eval()
    def sample(seed):
        return trajectories("rssm", model, x, 4, draws=2,
                            generator=torch.Generator().manual_seed(seed))
    torch.testing.assert_close(sample(4317),sample(4317),rtol=0,atol=0)
    assert not torch.equal(sample(4317),sample(4973))


def test_score_report_preserves_patient_seed_and_stream_pairing():
    counts=np.broadcast_to(np.array([2,4,6])[:,None],(3,4))
    values=np.random.default_rng(13).uniform(.3,.7,(5,4,3,4,2))
    grid={m:values.copy() for m in ALL}
    grid["rssm"][...,0]+=.5*counts
    grid["rssm"][...,1]+=.5
    rows, contrasts=paired_probabilistic_scores({k:(grid,counts,9) for k in ("internal","external")})
    assert len(rows)==80 and len(contrasts)==160
    paired=[r for r in contrasts if r["model"]=="rssm" and r["reference"]=="persistence"]
    for r in paired:
        np.testing.assert_allclose([r["difference"],r["ci_low"],r["ci_high"]],.5)


def test_eligibility_and_adjustment_keep_frozen_support():
    counts = np.r_[0, np.arange(1, 100)]
    patients, origins = panel_origins(counts)
    assert len(patients) == 64 and np.all(np.diff(patients) > 0)
    assert np.all((origins >= 3) & (origins < 3 + counts[patients]))
    np.testing.assert_array_equal(panel_origins(counts), (patients, origins))
    lo, hi, finite = adjusted_percentile_limits([1., 2., np.nan])
    np.testing.assert_allclose([lo, hi], [1+.05/32, 2-.05/32])
    assert finite == 2
