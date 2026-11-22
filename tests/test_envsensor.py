import pytest

from vol_cal.envsensor import EnvSensorError, parse_env


def test_parse_env_keeps_text():
    r = parse_env("ENV t_air_c=21.80 p_air_hpa=1027.30 n=30 span_s=30\r\n")
    assert (r.t_air_c, r.p_air_hpa, r.n, r.span_s) == ("21.80", "1027.30", 30, 30)


def test_parse_env_without_span():
    assert parse_env("ENV t_air_c=-1.5 p_air_hpa=990 n=5").span_s is None


@pytest.mark.parametrize(
    "line", ["ENV E not_ready", "E unknown", "E", "", "junk", "ENV t_air_c=21.8"]
)
def test_parse_env_rejects(line):
    with pytest.raises(EnvSensorError):
        parse_env(line)
