import numpy as np
import pytest

from vol_cal.density import (
    air_density_cipm2007,
    air_density_jones,
    seawater_density_eos80,
    water_density,
    water_density_tanaka,
)


def test_tanaka_20c():
    # Tanaka et al. 2001, air-free water at 20 degC
    assert water_density_tanaka(20.0) == pytest.approx(998.2067, abs=1e-4)


def test_tanaka_max_density_near_4c():
    t = np.linspace(0, 10, 10001)
    assert t[np.argmax(water_density_tanaka(t))] == pytest.approx(3.98, abs=0.01)


def test_air_saturated_20c():
    # NIST GLP 10 check value 0.99820426 g/cm3
    assert water_density(20.0, air_saturated=True) == pytest.approx(998.20426, abs=2e-5)


def test_cipm_dry_air_standard_conditions():
    # Dry air, 20 degC, 101325 Pa, 400 ppm CO2: ideal gas 1.20412, Z ~ 0.99960
    assert air_density_cipm2007(20.0, 1013.25, 0.0, 400e-6) == pytest.approx(
        1.2046, abs=2e-4
    )


@pytest.mark.parametrize(
    "t,p,rh", [(20, 1013.25, 50), (18, 1020, 70), (23, 990, 30), (21, 1005, 45)]
)
def test_jones_agrees_with_cipm(t, p, rh):
    assert air_density_jones(t, p, rh) == pytest.approx(
        air_density_cipm2007(t, p, rh), abs=3e-4
    )


def test_humidity_lowers_air_density():
    assert air_density_cipm2007(20, 1013.25, 80) < air_density_cipm2007(20, 1013.25, 20)


@pytest.mark.parametrize(
    ("t", "s", "rho"),
    [(5.0, 0.0, 999.96675), (5.0, 35.0, 1027.67547), (25.0, 35.0, 1023.34306)],
)
def test_eos80_unesco_check_values(t, s, rho):
    # UNESCO (1983) Tech. Pap. Mar. Sci. 44 check values at p = 0
    assert seawater_density_eos80(t, s) == pytest.approx(rho, abs=1e-5)
