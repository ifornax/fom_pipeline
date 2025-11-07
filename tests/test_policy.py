import numpy as np
from fomlib.policy import PolicyMultiplier


def test_policy_multiplier_masks():
    pm = PolicyMultiplier(green_mult=0.9, amber_mult=1.1, red_mult=1.5)
    g = np.array([True, False, False])
    a = np.array([False, True, False])
    r = np.array([False, False, True])
    M = pm(green=g, amber=a, red=r)
    assert np.allclose(M, np.array([0.9, 1.1, 1.5]))
