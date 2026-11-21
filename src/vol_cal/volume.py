"""Gravimetric volume equations (NIST SOP 14, Option A).

    V_t  = (m_full - m_empty) * k_bal * (1 - rho_a / rho_s) / (rho_w - rho_a)
    V_20 = V_t * [1 - alpha * (t_w - 20)]

Masses are balance readings in g, densities in kg m-3, volumes in mL.
"""

import numpy as np

from vol_cal.density import air_density, water_density

RHO_S_DEFAULT = 8000.0  # kg m-3, conventional-mass reference density (NIST SOP 2)
ALPHA_BOROSILICATE = 1.0e-5  # degC-1, cubical expansion (NIST SOP 14/16)
ALPHA_SODA_LIME = 2.5e-5  # degC-1
T_REF_C = 20.0


def buoyancy_factor(rho_a, rho_s=RHO_S_DEFAULT):
    """Air-buoyancy factor on the reference weights, (1 - rho_a/rho_s)."""
    return 1.0 - np.asarray(rho_a, dtype=float) / rho_s


def volume_tc(net_g, rho_w, rho_a, rho_s=RHO_S_DEFAULT, k_bal=1.0):
    """Volume contained [mL] at the water temperature."""
    net = np.asarray(net_g, dtype=float)
    # kg m-3 == g L-1, so g / (kg m-3) gives L; x1000 -> mL
    return net * k_bal * buoyancy_factor(rho_a, rho_s) / (rho_w - rho_a) * 1000.0


def volume_20(v_t, t_w, alpha=ALPHA_BOROSILICATE, t_ref=T_REF_C):
    """Correct a volume measured at glass temperature ``t_w`` to ``t_ref`` (20 degC)."""
    return np.asarray(v_t, dtype=float) * (1.0 - alpha * (np.asarray(t_w) - t_ref))


def volume_at(v_20, t_c, alpha=ALPHA_BOROSILICATE, t_ref=T_REF_C):
    """Flask volume at sample temperature ``t_c`` (Langdon 2010, Eqn 10 first term)."""
    return np.asarray(v_20, dtype=float) * (1.0 + alpha * (np.asarray(t_c) - t_ref))


def v20_from_inputs(
    m_empty_g,
    m_full_g,
    t_water_c,
    t_air_c,
    p_air_hpa,
    rh_pct,
    *,
    alpha=ALPHA_BOROSILICATE,
    k_bal=1.0,
    rho_s=RHO_S_DEFAULT,
    air_saturated=True,
    air_method="cipm2007",
    rho_w_offset=0.0,
    rho_a_rel=0.0,
):
    """Full chain from raw readings to V_20 [mL].

    ``rho_w_offset`` [kg m-3] and ``rho_a_rel`` [fraction] are zero-mean perturbation
    hooks used to propagate the uncertainty of the density formulas themselves.
    """
    rho_w = water_density(t_water_c, air_saturated=air_saturated) + rho_w_offset
    rho_a = air_density(t_air_c, p_air_hpa, rh_pct, method=air_method) * (
        1.0 + rho_a_rel
    )
    net = np.asarray(m_full_g, dtype=float) - np.asarray(m_empty_g, dtype=float)
    v_t = volume_tc(net, rho_w, rho_a, rho_s=rho_s, k_bal=k_bal)
    return volume_20(v_t, t_water_c, alpha=alpha)
