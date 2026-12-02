import unittest
import numpy as np
import evaluate_multiscale as r
from clinical_statistics import patient_statistics

class AuditTests(unittest.TestCase):
    def test_adjacent_identity_and_common_support(self):
        rng=np.random.default_rng(42)
        y=rng.normal(size=(4,48,33))
        pred=rng.normal(size=y.shape)
        mask=rng.random(y.shape)>.6
        got=r.kernels(pred,y,mask)
        expected=patient_statistics(pred,y,mask,np.arange(len(y)),len(y))
        np.testing.assert_allclose(got[:,:,2,:,0],expected[...,3])
        np.testing.assert_allclose(got[:,:,2,:,1],expected[...,2],atol=1e-12)

    def test_lag_without_pairs_and_missing_values(self):
        y=np.zeros((1,48,33)); p=np.zeros_like(y); m=np.zeros_like(y,bool)
        m[0,[0,4],0]=True; y[0,4,0]=2
        v=r.kernels(p,y,m)
        self.assertEqual(v[0,0,3,0,0],1)
        self.assertEqual(v[0,0,3,0,1],2)
        self.assertEqual(v[0,0,5,0,0],0)

    def test_three_weightings(self):
        c=np.array([[5.,1.],[2.,4.]])
        e=np.array([[1.,2.],[3.,1.]])
        np.testing.assert_allclose(r.estimate(e,c),[(4/7+3/5)/2,(.5+4/6)/2,7/12])

    def test_patient_bootstrap_constant_contrast(self):
        previous=r.N; r.N=512
        try:
            count=np.array([[4.,2.],[3.,5.],[2.,4.]])
            delta=np.stack([count*1,count*2,count*3])
            seeds=r.seed_indices()
            out=r.endpoint_inference(delta,count,seeds,"external")
            expected=np.broadcast_to((seeds+1).mean(1,keepdims=True),out.shape)
            np.testing.assert_allclose(out,expected)
        finally:
            r.N=previous

    def test_gaussian_projection(self):
        sd=np.array([[1,2],[3,4]])
        rt=np.array([[1,.5],[.5,1]])
        rv=np.array([[1,.1],[.1,1]])
        w=np.array([[1,0],[1,-1]])*sd
        np.testing.assert_allclose((w*(rt@w@rv)).sum(),w.ravel()@np.kron(rt,rv)@w.ravel())

if __name__=="__main__":unittest.main()

def test_archived_masked_energy_score():
    import torch
    from probability_scores import score

    truth = torch.zeros((1, 48, 3))
    mask = torch.zeros_like(truth, dtype=torch.bool)
    mask[0, 0, :2] = True
    forecasts = torch.zeros((2, 1, 48, 3))
    forecasts[1, 0, 0] = torch.tensor([3.0, 4.0, 100.0])
    result = score(forecasts, truth, mask)[0, 0]
    np.testing.assert_allclose(result, [1.75, 1.25 / np.sqrt(2.0), 2])
