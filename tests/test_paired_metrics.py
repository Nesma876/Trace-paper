import numpy as np

from trace.physionet2019.paired_metrics import bootstrap_deltas, indicators
from trace.physionet2019.paired_metrics import chunk
from trace.physionet2019.paired_metrics import add_stats
from trace.physionet2019.internal_evaluation import F, FIELDS, add_statistics
from trace.physionet2019.paired_metrics import FIELDS as REDUCED_FIELDS, HORIZONS


def test_state_and_change_eligibility_use_shared_observed_cells():
    x=np.zeros((52,99),dtype=np.float32)
    x[:,66:]=-1
    y=np.tile(np.arange(52,dtype=np.float32)[:,None],(1,33))
    m=np.ones_like(y,dtype=bool)
    stats=np.zeros((2,5,1,33,8))
    flow=np.zeros((2,5,1),dtype=int)
    chunk(stats,flow,0,x,y,m)
    assert flow[1,4,0]==1 and stats[1,4,0,0,1]==51
    a=indicators(stats[1,4,0],np.ones(33,dtype=bool),1)
    assert a["macro_mae"]==51 and a["dynamic_mae"]==1
    assert np.isnan(a["change_variance_ratio"])


def test_pair_bootstrap_reuses_baseline_and_native_scale():
    base=np.zeros((100,1,8))
    base[:,:,0]=1
    base[:,:,1]=2
    model=np.broadcast_to(base,(5,*base.shape)).copy()
    model[:,:,:,1]=3
    rng=np.random.default_rng(4317)
    p=np.stack([np.bincount(rng.integers(0,100,100),minlength=100) for _ in range(10)])
    seeds=rng.integers(0,5,(10,5))
    native=[None]
    rows=bootstrap_deltas(model,base,p,seeds,"fixed_48",48,np.array([True]),native,["HR"],[3.])
    assert rows[0]["difference"]==rows[0]["ci_low"]==rows[0]["ci_high"]==1
    assert native[1]["difference"]==native[1]["ci_low"]==native[1]["ci_high"]==3


def test_fresh_replay_matches_historical_sufficient_statistics():
    rng=np.random.default_rng(4317)
    y=rng.normal(size=(3,48,33)).astype(np.float32)
    p=rng.normal(size=(3,48,33)).astype(np.float32)
    m=rng.random(y.shape)>.4
    owner=np.array([0,0,1])
    fresh=np.zeros((5,2,33,8))
    add_stats(fresh,p,y,m,owner)
    for k,h in enumerate(HORIZONS):
        original=np.zeros((2,33,len(FIELDS)))
        add_statistics(original,owner,y[:,:h],p[:,:h].astype(float),np.ones_like(y[:,:h]),m[:,:h],
                       np.zeros((3,33)),np.zeros((3,33),dtype=bool))
        np.testing.assert_allclose(fresh[k],original[...,[F[field] for field in REDUCED_FIELDS]],rtol=1e-6,atol=3e-5)
