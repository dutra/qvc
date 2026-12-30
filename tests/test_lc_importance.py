"""Check adaptive light-curve quadrature with analytical Gaussian integrals."""
import numpy as np
import pytest
from scipy.stats import multivariate_normal as normal, multivariate_t
from scipy.special import logsumexp, ndtr
from qvc.hubble.lc_importance import adaptive_lc, refined_lc, _log_proposal
from qvc.hubble.conditional_eiv import Nodes


def test_mixture_normalization():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(40,6))
    components = []
    for i in range(8):
        A = rng.normal(size=(6,6))
        components.append((rng.normal(size=6), np.linalg.cholesky(A@A.T + np.eye(6))))
    expected = logsumexp([multivariate_t.logpdf(x, m, L@L.T, df=9)
                          for m,L in components],axis=0)-np.log(8)
    np.testing.assert_allclose(_log_proposal(x,components),expected,atol=1e-12)


@pytest.mark.parametrize('integrate',[adaptive_lc,refined_lc])
def test_lc_and_remote_guides(integrate):
    V = np.diag([.09,.21,.4,.2,.5,.1])
    loc = np.zeros(6)
    bounds = np.tile([-10.,10.],(6,1))
    means = np.array([[.1,.2,.1],[-1.5,1.4,.9]])
    covs = np.stack([np.eye(3)*.04,np.eye(3)*.05])
    def likelihood(x):
        return normal.logpdf(x,loc,V).reshape(-1)
    x, weight = integrate(likelihood,bounds,loc,V,means,covs,seed=731,
                          power=14,pilot_power=11)
    assert len(weight)<=2**14
    table = Nodes(x[:,:3],weight)
    for mu,cov in zip(means,covs):
        exact = normal.logpdf(mu,loc[:3],V[:3,:3]+cov)
        est, ess = table.evaluate(mu,cov)
        assert abs(est-exact)<.03
        assert ess>250


def test_pilot_is_discarded_and_outside_support_counts():
    bounds = np.tile([-8.,8.],(6,1))
    bounds[3,1] = .1
    means = np.zeros((1,3))
    covs = np.eye(3)[None]
    calls = []
    def target(x):
        calls.append(x.copy())
        return normal.logpdf(x,np.zeros(6),np.eye(6)).reshape(-1)
    x,lw = adaptive_lc(target,bounds,np.zeros(6),np.eye(6),means,covs,
                       seed=525,power=14,pilot_power=10)
    assert len(calls)==2 and len(x)<2**14
    np.testing.assert_array_equal(x,calls[-1])
    got,ess = Nodes(x[:,:3],lw).evaluate(means[0],covs[0])
    assert abs(got-(np.log(ndtr(.1))-1.5*np.log(4*np.pi)))<.025
    assert ess>1000


def test_pooled_nodes_reproducible_and_reusable():
    from qvc.hubble.lc_importance import light_curve_nodes
    def target(x):
        return normal.logpdf(x,np.zeros(6),np.eye(6)).reshape(-1)
    args = target, np.tile([-10.,10.],(6,1)), np.zeros(6), np.eye(6), np.zeros((1,3)), np.eye(3)[None]
    nodes, diag = light_curve_nodes(*args, seed=321)
    repeat, again = light_curve_nodes(*args, seed=321)
    np.testing.assert_array_equal(nodes.x,repeat.x)
    np.testing.assert_array_equal(nodes.log_weight,repeat.log_weight)
    assert diag==again and diag[-1]['pooled_ess']>=240
    mu = np.full(3,.35)
    est,ess = nodes.evaluate(mu,np.eye(3))
    assert abs(est-normal.logpdf(mu,np.zeros(3),2*np.eye(3)))<.02
    assert ess>100
