"""Densities of water and air for gravimetric volume calibration.

All functions accept scalars or numpy arrays.

References
----------
- Tanaka, M. et al. (2001) Metrologia 38, 301-309: water density (air-free).
- NIST GLP 10 (NISTIR 7383-2019): Tanaka coefficients and air-saturation correction.
- Picard, A. et al. (2008) Metrologia 45, 149-155: CIPM-2007 air density.
- NIST SOP 2 (NISTIR 6969, 2019): Option A (Jones 1978) and Option B (CIPM-2007).
- Millero, F. J. and Poisson, A. (1981) Deep-Sea Res. 28A, 625-629: seawater
  density at 1 atm (UNESCO EOS-80), used when converting O2 results to per kg.
"""

import numpy as np

# Tanaka et al. (2001), air-free SMOW-composition water, 0-40 degC, ITS-90.
_TANAKA_A1 = -3.983035  # degC
_TANAKA_A2 = 301.797  # degC
_TANAKA_A3 = 522528.9  # degC^2
_TANAKA_A4 = 69.34881  # degC
_TANAKA_A5 = 999.974950  # kg m-3

# Air-saturation correction (Bignell 1983, as given in NIST GLP 10), 1e-3 kg m-3.
_SAT_S0 = -4.612
_SAT_S1 = 0.106


def water_density_tanaka(t_c):
    """Density of air-free pure water [kg m-3] at temperature ``t_c`` [degC]."""
    t = np.asarray(t_c, dtype=float)
    return _TANAKA_A5 * (
        1.0 - (t + _TANAKA_A1) ** 2 * (t + _TANAKA_A2) / (_TANAKA_A3 * (t + _TANAKA_A4))
    )


def air_saturation_correction(t_c):
    """Change in water density [kg m-3] when water is air-saturated (valid 0-25 degC+)."""
    t = np.asarray(t_c, dtype=float)
    return (_SAT_S0 + _SAT_S1 * t) * 1e-3


def water_density(t_c, air_saturated: bool = True):
    """Density of pure water [kg m-3]; optionally air-saturated."""
    rho = water_density_tanaka(t_c)
    if air_saturated:
        rho = rho + air_saturation_correction(t_c)
    return rho


# CIPM-2007 constants (Picard et al. 2008)
_R = 8.314472  # J mol-1 K-1
_MV = 18.01528e-3  # kg mol-1, water
_PSV_A = 1.2378847e-5  # K-2
_PSV_B = -1.9121316e-2  # K-1
_PSV_C = 33.93711047
_PSV_D = -6.3431645e3  # K
_F_ALPHA = 1.00062
_F_BETA = 3.14e-8  # Pa-1
_F_GAMMA = 5.6e-7  # K-2
_Z_A0 = 1.58123e-6  # K Pa-1
_Z_A1 = -2.9331e-8  # Pa-1
_Z_A2 = 1.1043e-10  # K-1 Pa-1
_Z_B0 = 5.707e-6  # K Pa-1
_Z_B1 = -2.051e-8  # Pa-1
_Z_C0 = 1.9898e-4  # K Pa-1
_Z_C1 = -2.376e-6  # Pa-1
_Z_D = 1.83e-11  # K2 Pa-2
_Z_E = -0.765e-8  # K2 Pa-2


def air_density_cipm2007(t_c, p_hpa, rh_pct, x_co2=420e-6):
    """Moist-air density [kg m-3] by the CIPM-2007 equation.

    Parameters
    ----------
    t_c : air temperature [degC]
    p_hpa : barometric pressure [hPa]
    rh_pct : relative humidity [%]
    x_co2 : CO2 mole fraction [mol mol-1]
    """
    t = np.asarray(t_c, dtype=float)
    p = np.asarray(p_hpa, dtype=float) * 100.0  # Pa
    h = np.asarray(rh_pct, dtype=float) / 100.0
    tk = t + 273.15

    ma = (28.96546 + 12.011 * (x_co2 - 0.0004)) * 1e-3
    psv = np.exp(_PSV_A * tk**2 + _PSV_B * tk + _PSV_C + _PSV_D / tk)
    f = _F_ALPHA + _F_BETA * p + _F_GAMMA * t**2
    xv = h * f * psv / p
    z = (
        1.0
        - (p / tk)
        * (
            _Z_A0
            + _Z_A1 * t
            + _Z_A2 * t**2
            + (_Z_B0 + _Z_B1 * t) * xv
            + (_Z_C0 + _Z_C1 * t) * xv**2
        )
        + (p / tk) ** 2 * (_Z_D + _Z_E * xv**2)
    )
    return p * ma / (z * _R * tk) * (1.0 - xv * (1.0 - _MV / ma))


_MMHG_PER_HPA = 0.750061683


def air_density_jones(t_c, p_hpa, rh_pct):
    """Moist-air density [kg m-3] by the simplified Jones (1978) equation (NIST SOP 2, Option A)."""
    t = np.asarray(t_c, dtype=float)
    p_mmhg = np.asarray(p_hpa, dtype=float) * _MMHG_PER_HPA
    u = np.asarray(rh_pct, dtype=float)
    es_mmhg = 1.3146e9 * np.exp(-5315.56 / (t + 273.15))
    # Eqn gives g cm-3 * 1e-3, i.e. mg cm-3 == kg m-3
    return 0.46460 * (p_mmhg - 0.0037960 * u * es_mmhg) / (t + 273.15)


def air_density(t_c, p_hpa, rh_pct, method: str = "cipm2007"):
    """Dispatch to the chosen air-density equation [kg m-3]."""
    if method == "cipm2007":
        return air_density_cipm2007(t_c, p_hpa, rh_pct)
    if method == "jones":
        return air_density_jones(t_c, p_hpa, rh_pct)
    raise ValueError(f"unknown air density method: {method!r}")


def seawater_density_eos80(t_c, s_psu):
    """Density of seawater at 1 atm [kg m-3], UNESCO EOS-80 (Millero & Poisson 1981).

    ``t_c`` in degC (IPTS-68 in the original; the difference is negligible here),
    ``s_psu`` practical salinity.
    """
    t = np.asarray(t_c, dtype=float)
    s = np.asarray(s_psu, dtype=float)
    rho_smow = (
        999.842594
        + 6.793952e-2 * t
        - 9.095290e-3 * t**2
        + 1.001685e-4 * t**3
        - 1.120083e-6 * t**4
        + 6.536332e-9 * t**5
    )
    a = (
        8.24493e-1
        - 4.0899e-3 * t
        + 7.6438e-5 * t**2
        - 8.2467e-7 * t**3
        + 5.3875e-9 * t**4
    )
    b = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * t**2
    return rho_smow + a * s + b * s**1.5 + 4.8314e-4 * s**2
