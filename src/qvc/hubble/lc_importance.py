"""Adaptive randomized importance integration for the conditional LC numerator.

The first three dimensions are the EIV population coordinates. All others
are nuisance coordinates with their priors INCLUDED in log_likelihood.
Input log_likelihood must exclude interim priors on the first three.
Only the returned nodes (never pilot points) enter the final likelihood.
"""
import numpy as np
from scipy.special import gammaincinv, gammaln, logsumexp, ndtri, softmax
from scipy.stats import qmc


def _log_proposal(x, components, df=9.0):
    d = x.shape[1]
    const = gammaln((df+d)/2)-gammaln(df/2)-d/2*np.log(df*np.pi)
    terms = []
    for mu, chol in components:
        y = (x-mu) @ np.linalg.inv(chol).T
        terms.append(const-np.log(chol.diagonal()).sum() -
                     (df+d)/2*np.log1p((y*y).sum(1)/df))
    return logsumexp(terms, axis=0)-np.log(len(terms))


def _sample(log_likelihood, components, bounds, seed, power):
    d = len(bounds)
    assert len(components) == 8 and power >= 5
    # Equal stratification. Each component gets exactly 1/8 of the proposals.
    a = qmc.Sobol(d+2, seed=int(seed), scramble=True).random_base2(power)
    idx = (a[:, 0]*8).astype(int)
    u = np.clip(a[:, 1:], 1e-15, 1-1e-15)
    noise = ndtri(u[:, :d])*np.sqrt(4.5/gammaincinv(4.5, u[:, -1:]))
    x = np.empty_like(noise)
    for i, (mu, chol) in enumerate(components):
        use = idx == i
        x[use] = mu + noise[use] @ chol.T
    x = x[((x >= bounds[:, 0]) & (x <= bounds[:, 1])).all(1)]
    if len(x) < 1:
        raise ValueError("No light-curve proposals inside support")
    # Count all proposals, including rejected draws, and evaluate the full mixture.
    weight = log_likelihood(x)-_log_proposal(x, components)-np.log(len(a))
    if weight.shape != (len(x),) or np.isnan(weight).any() or np.isposinf(weight).any() or not np.isfinite(weight).any():
        raise ValueError("Invalid light-curve likelihood weights")
    return x, weight


def adaptive_lc(log_likelihood, bounds, center, covariance, means, covs, *, seed, power=11, pilot_power=10):
    """Return coordinates and log base masses. Population guides affect sampling only."""
    bounds, center, covariance, means, covs = map(
        np.asarray, (bounds, center, covariance, means, covs))
    d = len(center)
    if (bounds.shape != (d, 2) or np.any(bounds[:,0] >= bounds[:,1])
            or not np.isfinite(bounds).all() or not len(means)
            or means.shape != (len(means),3) or covs.shape != (len(means),3,3)):
        raise ValueError("Invalid population guide or support")
    prior = np.linalg.inv(covs)
    prec = np.broadcast_to(np.linalg.inv(covariance), (len(means),d,d)).copy()
    prec[:,:3,:3] += prior
    var = np.linalg.inv(prec)
    shift = np.einsum('nij,njk,nk->ni',var[:,:,:3],prior,means-center[:3])
    centers = np.clip(center+shift,*bounds.T)
    # Retain the local LC mode and a defensive broad component even for remote guides.
    L = np.linalg.cholesky(covariance)
    base = [(center,L), (center,1.65*L)]
    rank = np.argsort(centers[:,0])
    choices = rank[np.round(np.linspace(0,len(rank)-1,3)).astype(int)]
    guides = [(centers[i],np.linalg.cholesky(var[i])) for i in choices]
    components = base + guides + [(u,1.6*A) for u,A in guides]
    s0, s1 = np.random.SeedSequence(seed).generate_state(2)
    x, lw = _sample(log_likelihood, components, bounds, s0, pilot_power)
    y = x[None,:,:3]-means[:,None,:]
    log_pop = -.5*np.sum((y@prior)*y,axis=2)
    w = softmax(log_pop+lw,axis=1)
    def adapt(weights, floor, scale):
        mu = weights@x
        dx = x-mu
        reg = min(.35, 3.*(weights@weights))
        V = (dx.T*weights)@dx + reg*floor
        return mu, np.linalg.cholesky(V)*scale
    mean_w = w.mean(0)
    lc_w = softmax(lw-.5*x[:,2]**2)
    result = base[:1] + [guides[0],guides[-1],
        adapt(lc_w,covariance,1.12),
        adapt(mean_w,var.mean(0),1.0),
        adapt(mean_w,var.mean(0),1.45),
        adapt(w[choices[0]],var[choices[0]],1.1),
        adapt(w[choices[-1]],var[choices[-1]],1.1)]
    return _sample(log_likelihood, result, bounds, s1, power)


def refined_lc(log_likelihood, bounds, center, covariance, means, covs, *, seed, power, pilot_power=11):
    """Independent second stage for weak objects with repeated pilot adaptation."""
    seeds = np.random.SeedSequence(seed).generate_state(7)
    x, lw = adaptive_lc(log_likelihood,bounds,center,covariance,means,covs,
                        seed=int(seeds[0]),power=11,pilot_power=10)
    inv = np.linalg.inv(covs)
    floor = np.linalg.inv(covariance)
    floor[:3,:3] += inv.mean(0)
    floor = np.linalg.inv(floor)
    for step, rnd in enumerate(seeds[1:]):
        delta = x[None,:,:3]-means[:,None,:]
        pop = lw - .5*((delta@inv)*delta).sum(2)
        def guide(w, V, s=1.0):
            mean = w@x
            dx = x-mean
            reg = min(1.25, max(.0001,6*(w@w)))
            return mean,s*np.linalg.cholesky((dx.T*w)@dx+reg*V)
        def scale(comp, a):
            return comp[0],comp[1]*a
        lc = guide(softmax(lw-.5*x[:,2]**2-.5*((x[:,1]-.672)/.55)**2),covariance)
        w = softmax(pop,axis=1)
        loc = guide(w.mean(0),floor)
        r = np.argsort(w@x[:,0])
        components = [(center,np.linalg.cholesky(covariance)),lc,scale(lc,1.5),
                      loc,scale(loc,.85),scale(loc,1.45),
                      guide(w[r[0]],floor),guide(w[r[-1]],floor)]
        x,lw = _sample(log_likelihood,components,bounds,rnd,power if step==5 else pilot_power)
    return x,lw


def light_curve_nodes(log_likelihood, bounds, center, covariance, means, covs, *, seed):
    """Make a fixed table for conditional_loglike and return convergence diagnostics.

    The prior on the three population coordinates must be absent from
    log_likelihood. Give it the full n x d proposal, including nuisance
    coordinates. Supply one or more population guides from earlier fits.
    The two scrambles each adapt independently. If either is weak, replace
    both with fresh scrambles using additional pilots and more final nodes.
    """
    from .conditional_eiv import Nodes
    history = []
    for power in range(11, 16):
        integrate = adaptive_lc if power == 11 else refined_lc
        draws = [
            integrate(log_likelihood, bounds, center, covariance, means, covs,
                      seed=[int(seed), rep, power], power=power,
                      pilot_power=min(power-1, 11))
            for rep in range(2)
        ]
        tables = [Nodes(x[:, :3], w) for x,w in draws]
        table = Nodes(np.concatenate([s.x for s in tables]),
                      np.concatenate([s.log_weight for s in tables])-np.log(2.))
        stats = np.array([[s.evaluate(mu, V) for mu,V in zip(means, covs)]
                          for s in [*tables,table]])
        difference = np.max(abs(stats[0,:,0]-stats[1,:,0]))
        min_ess = np.min(stats[:2,:,1])
        pooled_ess = np.min(stats[2,:,1])
        history.append(dict(proposed=2**(power+1), log_gap=float(difference),
                            min_ess=float(min_ess), pooled_ess=float(pooled_ess)))
        if power == 11:
            passed = min_ess >= 180 and difference <= .14
        else:
            passed = pooled_ess >= 240 and difference <= .12
        if passed:
            return table, history
    raise ArithmeticError(f"Unresolved light-curve integral. Diagnostics {history}")
