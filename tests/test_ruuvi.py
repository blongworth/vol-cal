import pytest

from vol_cal.envsensor import EnvSensorError
from vol_cal.ruuvi import RuuviSample, RuuviTag, decode_df5, normalize_mac

MAC = "CB:B8:33:4C:88:4F"

# Official test vectors, docs.ruuvi.com data format 5 (RAWv2)
VALID = "0512FC5394C37C0004FFFC040CAC364200CDCBB8334C884F"
MAXIMUM = "057FFFFFFEFFFE7FFF7FFF7FFFFFDEFEFFFECBB8334C884F"
MINIMUM = "058001000000008001800180010000000000CBB8334C884F"
INVALID = "058000FFFFFFFF800080008000FFFFFFFFFFFFFFFFFFFFFF"


def test_decode_valid_vector():
    s = decode_df5(bytes.fromhex(VALID))
    assert s.t_air_c == pytest.approx(24.3)
    assert s.rh_pct == pytest.approx(53.49)
    assert s.p_air_hpa == pytest.approx(1000.44)
    assert s.acc_mg == (4, -4, 1036)
    assert (s.battery_mv, s.tx_dbm, s.movement, s.seq) == (2977, 4, 66, 205)
    assert s.mac == MAC


def test_decode_max_and_min_vectors():
    hi = decode_df5(bytes.fromhex(MAXIMUM))
    assert (hi.t_air_c, hi.rh_pct, hi.p_air_hpa) == pytest.approx(
        (163.835, 163.835, 1155.34)
    )
    assert (hi.battery_mv, hi.tx_dbm, hi.movement, hi.seq) == (3646, 20, 254, 65534)
    lo = decode_df5(bytes.fromhex(MINIMUM))
    assert (lo.t_air_c, lo.rh_pct, lo.p_air_hpa) == pytest.approx((-163.835, 0, 500))
    assert (lo.battery_mv, lo.tx_dbm, lo.movement, lo.seq) == (1600, -40, 0, 0)


@pytest.mark.parametrize(
    "hexstr", [INVALID, VALID[:-2], "03" + VALID[2:], ""], ids=str.__len__
)
def test_decode_rejects(hexstr):
    with pytest.raises(EnvSensorError):
        decode_df5(bytes.fromhex(hexstr))


@pytest.mark.parametrize(
    "mac", ["cb:b8:33:4c:88:4f", "CBB8334C884F", "cb-b8-33-4c-88-4f"]
)
def test_normalize_mac(mac):
    assert normalize_mac(mac) == MAC


def test_normalize_mac_rejects():
    with pytest.raises(ValueError):
        normalize_mac("CB:B8:33")


def _sample(t, rh, p, seq, mac=MAC):
    return RuuviSample(t, rh, p, mac, seq, 3000, 4, 0, (0, 0, 1000))


def test_window_mean_dedup_and_other_tags():
    now = [100.0]
    tag = RuuviTag(MAC.lower(), window_s=30, clock=lambda: now[0], start=False)
    tag.add(_sample(25.0, 50.0, 1000.0, 1), t=60.0)  # outside the window
    tag.add(_sample(21.0, 40.0, 1020.0, 2), t=75.0)
    tag.add(_sample(99.0, 99.0, 999.0, 2), t=76.0)  # repeat of seq 2: dropped
    tag.add(_sample(22.0, 42.0, 1021.0, 3), t=85.0)
    tag.add(_sample(23.0, 44.0, 1022.0, 4), t=95.0)
    tag.add(_sample(50.0, 50.0, 900.0, 5, mac="AA:BB:CC:DD:EE:FF"), t=96.0)
    e = tag.read()
    assert (e.t_air_c, e.rh_pct, e.p_air_hpa) == ("22.00", "42.0", "1021.00")
    assert (e.n, e.span_s) == (3, 25)


def test_too_few_samples_raises():
    tag = RuuviTag(MAC, clock=lambda: 10.0, start=False)
    tag.add(_sample(21.0, 40.0, 1020.0, 1), t=9.0)
    with pytest.raises(EnvSensorError, match="only 1 reading"):
        tag.read()


def test_ident_times_out_without_data():
    with pytest.raises(EnvSensorError, match="nothing heard"):
        RuuviTag(MAC, start=False).ident(timeout_s=0.01)


def test_pick_tag_one_none_many():
    from vol_cal.ruuvi import pick_tag

    assert pick_tag({MAC: -60}, 20) == MAC
    with pytest.raises(EnvSensorError, match="no RuuviTag"):
        pick_tag({}, 20)
    with pytest.raises(EnvSensorError, match="2 RuuviTags.*F6:70.*CB:B8"):
        pick_tag({MAC: -80, "F6:70:E3:89:EC:9F": -50}, 20)


def test_autodetect_adopts_tag_from_own_scanner():
    from types import SimpleNamespace

    adv = SimpleNamespace(rssi=-55, manufacturer_data={0x0499: bytes.fromhex(VALID)})
    tag = RuuviTag(None, start=False)
    tag._on_advert(None, adv)
    assert not tag._samples  # nothing kept before a tag is chosen
    assert tag.autodetect(seconds=0) == MAC
    tag._on_advert(None, adv)
    assert tag.latest().mac == MAC
