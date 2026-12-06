"""Fast checks of the closed-form results the papers rely on (run: pytest -q)."""
import numpy as np
import pytest

from execdrl.model import (ACParams, HestonParams, ac_inventory, heston_excess_kurtosis_theory,
                           perm_discrete_nash, perm_mfg, perm_nash_general, perm_nash_general_fd,
                           perm_nash_symmetric, simulate_heston)
from execdrl.game_env import GameEnv, schedule_objective

P = ACParams()


def test_ac_kappa_and_boundary():
    assert P.kappa == pytest.approx(np.sqrt(80), rel=1e-12)
    t = np.linspace(0, 1, 101)
    I = ac_inventory(t, 100, P.kappa)
    assert I[0] == pytest.approx(100) and I[-1] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("N,g", [(2, 1e-6), (5, 1e-6), (10, 5e-7)])
def test_discrete_nash_converges_first_order(N, g):
    errs = []
    for n in (100, 400):
        t, I = perm_discrete_nash(n, 100, P.eta, g, P.lam, P.sigma, N)
        errs.append(np.abs(I - perm_nash_symmetric(t, 100, P.eta, g, P.lam, P.sigma, N)).max())
    assert errs[1] < errs[0] / 3          # O(1/n): factor ~4 per quadrupling


def test_heterogeneous_solvers_agree_and_reduce_to_closed_form():
    t = np.linspace(0, 1, 201)
    lams = [0.0, 0.01, 0.05, 0.10, 0.20]
    a = perm_nash_general(t, 100, P.eta, 1e-6, lams, P.sigma)
    b = perm_nash_general_fd(t, 100, P.eta, 1e-6, lams, P.sigma)
    assert np.abs(a - b).max() < 1e-3
    c = perm_nash_general(t, 100, P.eta, 1e-6, [P.lam] * 5, P.sigma)[0]
    assert np.abs(c - perm_nash_symmetric(t, 100, P.eta, 1e-6, P.lam, P.sigma, 5)).max() < 1e-6


@pytest.mark.parametrize("lam", [0.0, 0.05, 0.2])
@pytest.mark.parametrize("N", [2, 10])
def test_competition_sells_faster(lam, N):
    t = np.linspace(0, 1, 1001)
    m = perm_nash_symmetric(t, 1.0, P.eta, 1e-6, lam, P.sigma, N)
    k = np.sqrt(lam * P.sigma ** 2 / P.eta)
    ac = ac_inventory(t, 1.0, k) if k > 0 else 1 - t
    assert np.all(m <= ac + 1e-12) and np.all(np.diff(m) < 0)


def test_best_response_to_nash_is_nash():
    t, I = perm_discrete_nash(50, 100, P.eta, 1e-6, P.lam, P.sigma, 5)
    x = -np.diff(I)
    env = GameEnv(4 * x)
    from execdrl.model import perm_best_response
    Ib = perm_best_response(t, 100, P.eta, 1e-6, P.lam, P.sigma, 4 * x)
    assert np.abs(Ib - I).max() < 1e-8
    assert schedule_objective(env, x) <= schedule_objective(env, -np.diff(ac_inventory(t, 100, P.kappa)))


def test_mfg_limit_rate():
    t = np.linspace(0, 1, 201)
    I0 = np.random.default_rng(0).normal(100, 5, 50)
    e = [np.abs(perm_nash_general(t, I0[:N], P.eta, 1e-5 / N, [P.lam] * N, P.sigma)
                - perm_mfg(t, I0[:N], P.eta, 1e-5, P.lam, P.sigma)).max() for N in (10, 40)]
    assert e[1] < e[0] / 2.5               # O(1/N)


def test_heston_kurtosis_stationary_close_to_limit():
    hp = HestonParams()
    t = np.linspace(0, 1, 101)[:-1]
    k = heston_excess_kurtosis_theory(ac_inventory(t, 1, 1.5) ** 2 / 100, hp)
    assert k == pytest.approx(3 * hp.xi ** 2 / (2 * hp.kappa * hp.theta), rel=0.02)


def test_heston_simulator_shapes():
    dP, V = simulate_heston(HestonParams(), 0.02, 10, 50, np.random.default_rng(0))
    assert dP.shape == (10, 50) and V.shape == (10, 51) and np.all(V >= 0)
