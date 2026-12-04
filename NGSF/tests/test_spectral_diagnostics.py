"""Unit and synthetic-benchmark tests for NGSF.spectral_diagnostics.

No template bank or PyAstronomy required: every test exercises the pure
numpy/scipy routines on synthetic ground-truth spectra and on the bundled
real Keck/LRIS test spectrum.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from NGSF.spectral_diagnostics import (
    BALMER_INTRINSIC_RATIO,
    C_KM_S,
    CCM89_DELTA_K_HB_HA,
    FWHM_FACTOR,
    HC_OVER_KB_ANG_K,
    classify_sn_family,
    compute_spectral_diagnostics,
    fit_continuum,
    measure_absorption_lines,
    measure_host_emission_lines,
    relativistic_absorption_velocity,
    velocity_to_blueshifted_wavelength,
)

REPO = Path(__file__).resolve().parents[2]
REAL_SPECTRUM = REPO / "NGSF/tests/data/SN2021urb_2021-08-06_00-00-00_Keck1_LRIS_TNS.flm"


def _planck(lam_a: np.ndarray, temp_k: float, lam_piv: float = 5500.0) -> np.ndarray:
    x = HC_OVER_KB_ANG_K / (lam_a * temp_k)
    x0 = HC_OVER_KB_ANG_K / (lam_piv * temp_k)
    return (lam_piv / lam_a) ** 5 * (np.expm1(x0) / np.expm1(x))


def test_classify_sn_family_maps_ngsf_template_names():
    assert classify_sn_family("Ia-norm/2009Y/WFCCD phase-band : 12.36B") == "Ia"
    assert classify_sn_family("Ca-Ia") == "Ia"
    assert classify_sn_family("Ic-BL") == "Ic-BL"
    assert classify_sn_family("FBOT") == "Ic-BL"
    assert classify_sn_family("Ic") == "Ic"
    assert classify_sn_family("SLSN-I") == "Ic"
    assert classify_sn_family("Ib") == "Ib"
    assert classify_sn_family("IIb") == "II"
    assert classify_sn_family("SLSN-II") == "II"
    assert classify_sn_family("SLSN-IIn") == "II"
    assert classify_sn_family(None) == "default"


def test_relativistic_velocity_roundtrip():
    rest_a = 7774.0
    v_true = 15000.0
    lam_blue = velocity_to_blueshifted_wavelength(rest_a, v_true)
    v_meas, v_err = relativistic_absorption_velocity(lam_blue, rest_a, lam_rest_err_a=5.0)
    assert v_meas == pytest.approx(v_true, rel=1e-6)
    assert 150.0 < v_err < 250.0


def test_continuum_identifies_pure_blackbody():
    rng = np.random.default_rng(1)
    lam = np.linspace(3200.0, 9500.0, 650)
    flux = 1e-16 * _planck(lam, 7800.0)
    flux *= 1.0 + rng.normal(0.0, 0.015, size=lam.shape)

    res = fit_continuum(lam, flux)
    assert res is not None
    assert res["model"] == "blackbody"
    assert res["temperature_k"] == pytest.approx(7800.0, rel=0.03)
    assert res["temperature_err_k"] > 0
    assert res["powerlaw_beta_lambda"] is None


def test_continuum_identifies_pure_powerlaw():
    rng = np.random.default_rng(2)
    lam = np.linspace(3200.0, 9500.0, 650)
    flux = 1e-16 * (lam / 5500.0) ** (-1.6)
    flux *= 1.0 + rng.normal(0.0, 0.015, size=lam.shape)

    res = fit_continuum(lam, flux)
    assert res is not None
    assert res["model"] == "powerlaw"
    assert res["powerlaw_beta_lambda"] == pytest.approx(-1.6, abs=0.05)
    assert res["temperature_k"] is None


def test_continuum_identifies_joint_powerlaw_plus_blackbody():
    """GRB afterglow + thermal SN (e.g. AT 2026fgk-like): a reddened power-law
    component combined with a ~6700 K blackbody bump."""
    rng = np.random.default_rng(3)
    lam = np.linspace(3200.0, 12000.0, 900)
    flux_pl = 0.6e-16 * (lam / 6000.0) ** 0.9
    flux_bb = 0.8e-16 * _planck(lam, 6700.0, lam_piv=6000.0)
    flux = (flux_pl + flux_bb) * (1.0 + rng.normal(0.0, 0.01, size=lam.shape))

    res = fit_continuum(lam, flux)
    assert res is not None
    assert res["model"] == "powerlaw+blackbody"
    assert res["delta_bic_vs_2p"] > 6.0
    assert res["temperature_k"] == pytest.approx(6700.0, rel=0.08)
    assert res["powerlaw_beta_lambda"] == pytest.approx(0.9, abs=0.15)


def test_continuum_returns_none_on_short_spectrum():
    lam = np.linspace(5000.0, 5400.0, 50)
    flux = np.ones_like(lam)
    assert fit_continuum(lam, flux) is None


def test_sn_ia_si_ii_pcygni_profile_recovery():
    """Synthetic SN Ia with a classic Si II 6355 P-Cygni profile (absorption at
    11,500 km/s, FWHM 7,000 km/s, plus redward P-Cygni emission near rest)."""
    rng = np.random.default_rng(10)
    z = 0.08
    lam_rest = np.linspace(3500.0, 9200.0, 1140)  # 5 A rest sampling
    cont = _planck(lam_rest, 9500.0)

    rest_si = 6355.0
    v_true = 11500.0
    mu_abs = velocity_to_blueshifted_wavelength(rest_si, v_true)
    sig_abs = rest_si * (7000.0 / C_KM_S) / FWHM_FACTOR
    depth_true = 0.45
    expected_pew = math.sqrt(2.0 * math.pi) * depth_true * sig_abs

    mu_em = rest_si * (1.0 + 500.0 / C_KM_S)
    sig_em = rest_si * (5000.0 / C_KM_S) / FWHM_FACTOR
    amp_em = 0.25

    profile = (
        1.0
        - depth_true * np.exp(-0.5 * ((lam_rest - mu_abs) / sig_abs) ** 2)
        + amp_em * np.exp(-0.5 * ((lam_rest - mu_em) / sig_em) ** 2)
    )
    flux_rest = cont * profile * (1.0 + rng.normal(0.0, 0.015, size=lam_rest.shape))

    diag = compute_spectral_diagnostics(
        lam_obs=lam_rest * (1.0 + z),
        flux_obs=flux_rest / (1.0 + z),
        redshift=z,
        sn_type="Ia-norm",
        mask_telluric=True,
    )

    by_line = {entry["line"]: entry for entry in diag["absorption_lines"]}
    assert "Si II 6355" in by_line
    si = by_line["Si II 6355"]
    assert si["velocity_km_s"] == pytest.approx(v_true, abs=400.0)
    assert si["fwhm_km_s"] == pytest.approx(7000.0, rel=0.15)
    assert si["pew_a"] == pytest.approx(expected_pew, rel=0.15)
    assert si["obs_min_wavelength_a"] == pytest.approx(mu_abs * (1.0 + z), abs=10.0)
    assert si["pcygni_emission_v_km_s"] is not None
    assert si["pcygni_emission_v_km_s"] == pytest.approx(500.0, abs=700.0)
    assert si["pcygni_em_to_abs_ratio"] == pytest.approx(
        (amp_em * sig_em) / (depth_true * sig_abs), rel=0.25
    )
    assert si["snr"] > 10.0
    assert diag["summary"]["v_phot_line"] == "Si II 6355"
    assert diag["summary"]["v_phot_km_s"] == pytest.approx(v_true, abs=400.0)


def test_grb_sn_ic_bl_full_diagnostics_like_at2026fgk():
    """End-to-end synthetic GRB-SN Ic-BL at z=0.153 with powerlaw+blackbody
    continuum, broad O I 7774 (~15,000 km/s) and Ca II NIR (~16,500 km/s)
    troughs, plus narrow host Halpha & Hbeta emission lines."""
    rng = np.random.default_rng(26)
    z = 0.153
    lam_rest = np.linspace(3500.0, 10500.0, 2800)  # 2.5 A rest sampling
    cont_pl = 0.5e-16 * (lam_rest / 6000.0) ** 0.9
    cont_bb = 0.9e-16 * _planck(lam_rest, 6720.0, lam_piv=6000.0)
    cont = cont_pl + cont_bb

    # Broad O I 7774 (v = 15,000 km/s) and Ca II NIR (v = 16,500 km/s).
    mu_oi = velocity_to_blueshifted_wavelength(7774.0, 15000.0)
    sig_oi = 7774.0 * (11500.0 / C_KM_S) / FWHM_FACTOR
    mu_ca = velocity_to_blueshifted_wavelength(8579.0, 16500.0)
    sig_ca = 8579.0 * (12000.0 / C_KM_S) / FWHM_FACTOR

    abs_profile = (
        1.0
        - 0.35 * np.exp(-0.5 * ((lam_rest - mu_oi) / sig_oi) ** 2)
        - 0.40 * np.exp(-0.5 * ((lam_rest - mu_ca) / sig_ca) ** 2)
    )
    flux_rest = cont * abs_profile

    # Add narrow host Halpha & Hbeta in observed frame with E(B-V)_host = 0.25.
    lam_obs = lam_rest * (1.0 + z)
    flux_obs = flux_rest / (1.0 + z)
    ebv_true = 0.25
    ha_hb_ratio = BALMER_INTRINSIC_RATIO * 10.0 ** (0.4 * CCM89_DELTA_K_HB_HA * ebv_true)
    sig_host = 4.0  # narrow (~160 km/s)
    f_hb = 8.0e-16
    f_ha = f_hb * ha_hb_ratio
    flux_obs += (f_ha / (math.sqrt(2.0 * math.pi) * sig_host)) * np.exp(
        -0.5 * ((lam_obs - 6562.8 * (1.0 + z)) / sig_host) ** 2
    )
    flux_obs += (f_hb / (math.sqrt(2.0 * math.pi) * sig_host)) * np.exp(
        -0.5 * ((lam_obs - 4861.3 * (1.0 + z)) / sig_host) ** 2
    )
    flux_obs *= 1.0 + rng.normal(0.0, 0.012, size=lam_obs.shape)

    diag = compute_spectral_diagnostics(
        lam_obs=lam_obs,
        flux_obs=flux_obs,
        redshift=z,
        sn_type="Ic-BL",
        mask_telluric=True,
    )

    # Continuum decomposition
    assert diag["continuum"]["model"] == "powerlaw+blackbody"
    assert diag["continuum"]["temperature_k"] == pytest.approx(6720.0, rel=0.12)

    # Broad Ic-BL absorption lines
    by_abs = {entry["line"]: entry for entry in diag["absorption_lines"]}
    assert "O I 7774" in by_abs
    assert "Ca II NIR" in by_abs
    assert by_abs["O I 7774"]["velocity_km_s"] == pytest.approx(15000.0, abs=700.0)
    assert by_abs["Ca II NIR"]["velocity_km_s"] == pytest.approx(16500.0, abs=700.0)
    assert by_abs["O I 7774"]["fwhm_km_s"] == pytest.approx(11500.0, rel=0.2)

    # Narrow host lines + Balmer decrement
    by_host = {entry["line"]: entry for entry in diag["host_emission_lines"]}
    assert "Halpha" in by_host and "Hbeta" in by_host
    assert by_host["Halpha"]["z_measured"] == pytest.approx(z, abs=2e-4)
    assert diag["balmer_ebv_host"] == pytest.approx(ebv_true, abs=0.05)


def test_featureless_powerlaw_has_no_spurious_lines():
    rng = np.random.default_rng(7)
    lam_obs = np.linspace(3800.0, 9200.0, 1080)
    flux_obs = 1e-16 * (lam_obs / 5500.0) ** (-1.2)
    flux_obs *= 1.0 + rng.normal(0.0, 0.02, size=lam_obs.shape)

    diag = compute_spectral_diagnostics(
        lam_obs=lam_obs,
        flux_obs=flux_obs,
        redshift=0.2,
        sn_type="Ic-BL",
    )
    assert diag["continuum"]["model"] == "powerlaw"
    assert diag["absorption_lines"] == []
    assert diag["host_emission_lines"] == []
    assert diag["balmer_ebv_host"] is None


def test_broad_sn_halpha_is_not_misclassified_as_narrow_host_line():
    """Type II SN with broad Halpha P-Cygni (FWHM 7,500 km/s) and NO narrow
    host lines: must detect broad P-Cygni Halpha and zero narrow host lines."""
    rng = np.random.default_rng(14)
    z = 0.03
    lam_rest = np.linspace(4000.0, 8500.0, 900)
    cont = _planck(lam_rest, 7500.0)
    mu_abs = velocity_to_blueshifted_wavelength(6562.8, 8000.0)
    sig_abs = 6562.8 * (6000.0 / C_KM_S) / FWHM_FACTOR
    sig_em = 6562.8 * (7500.0 / C_KM_S) / FWHM_FACTOR
    prof = (
        1.0
        - 0.35 * np.exp(-0.5 * ((lam_rest - mu_abs) / sig_abs) ** 2)
        + 0.45 * np.exp(-0.5 * ((lam_rest - 6562.8) / sig_em) ** 2)
    )
    flux_rest = cont * prof * (1.0 + rng.normal(0.0, 0.015, size=lam_rest.shape))

    diag = compute_spectral_diagnostics(
        lam_obs=lam_rest * (1.0 + z),
        flux_obs=flux_rest / (1.0 + z),
        redshift=z,
        sn_type="II",
    )
    abs_lines = {e["line"]: e for e in diag["absorption_lines"]}
    assert "Halpha" in abs_lines
    assert abs_lines["Halpha"]["pcygni_emission_v_km_s"] is not None
    assert diag["host_emission_lines"] == []


def test_host_subtraction_recovers_true_sn_temperature_and_pew():
    rng = np.random.default_rng(42)
    z = 0.05
    lam_rest = np.linspace(3500.0, 9000.0, 1100)
    sn_cont = _planck(lam_rest, 11000.0)
    mu_si = velocity_to_blueshifted_wavelength(6355.0, 10500.0)
    sig_si = 6355.0 * (6000.0 / C_KM_S) / FWHM_FACTOR
    sn_flux = sn_cont * (1.0 - 0.50 * np.exp(-0.5 * ((lam_rest - mu_si) / sig_si) ** 2))

    # Bright red host galaxy (T_eff ~ 3800 K) that equals the SN at 6000 A.
    host_flux = 1.0 * _planck(lam_rest, 3800.0)
    total_obs = (sn_flux + host_flux) / (1.0 + z)
    total_obs *= 1.0 + rng.normal(0.0, 0.01, size=lam_rest.shape)

    diag = compute_spectral_diagnostics(
        lam_obs=lam_rest * (1.0 + z),
        flux_obs=total_obs,
        redshift=z,
        sn_type="Ia-norm",
        host_flux_obs=host_flux / (1.0 + z),
    )
    assert diag["host_subtracted"] is True
    assert diag["continuum"]["temperature_k"] == pytest.approx(11000.0, rel=0.05)
    si = {e["line"]: e for e in diag["absorption_lines"]}["Si II 6355"]
    assert si["depth"] == pytest.approx(0.50, abs=0.06)


def test_host_subtraction_falls_back_when_host_overshoots():
    lam_obs = np.linspace(4000.0, 9000.0, 500)
    flux_obs = np.ones_like(lam_obs)
    bad_host = np.full_like(lam_obs, 2.0)  # would drive SN flux negative

    diag = compute_spectral_diagnostics(
        lam_obs=lam_obs,
        flux_obs=flux_obs,
        redshift=0.05,
        sn_type="Ia",
        host_flux_obs=bad_host,
    )
    assert diag["host_subtracted"] is False


def test_telluric_band_does_not_create_spurious_absorption_line():
    """An O2 A-band dip at 7630 A in observed frame (z=0.0 -> ~7630 A rest,
    right inside O I 7774's blueshift window) must be masked, not reported."""
    rng = np.random.default_rng(9)
    lam_obs = np.linspace(4000.0, 9500.0, 1100)
    flux_obs = _planck(lam_obs, 8000.0) * (1.0 + rng.normal(0.0, 0.01, size=lam_obs.shape))
    # Inject deep fake telluric absorption inside O2 A-band (7590-7700 A).
    flux_obs *= 1.0 - 0.8 * np.exp(-0.5 * ((lam_obs - 7635.0) / 18.0) ** 2)

    diag = compute_spectral_diagnostics(
        lam_obs=lam_obs,
        flux_obs=flux_obs,
        redshift=0.0,
        sn_type="Ic",
        mask_telluric=True,
    )
    names = [e["line"] for e in diag["absorption_lines"]]
    assert "O I 7774" not in names


def test_o2_b_red_wing_and_weak_chip_gap_rejected_on_ic_bl_afterglow():
    """O2 B-band red wing (6860-6930 A obs -> ~5980 A rest at z=0.153) and weak
    chip-gap dips (pEW < 15 A) must not produce false Si II / Fe II detections
    on a featureless Ic-BL afterglow."""
    rng = np.random.default_rng(31)
    z = 0.153
    lam_obs = np.linspace(4000.0, 9500.0, 2200)
    flux_obs = 1e-16 * (lam_obs / 6000.0) ** (-1.25)
    # O2 B-band red wing at 6910 A obs (~5993 A rest -> Si II 6355 @ 17,500 km/s)
    flux_obs *= 1.0 - 0.35 * np.exp(-0.5 * ((lam_obs - 6910.0) / 12.0) ** 2)
    # Weak narrow chip-gap dip at 4900 A rest (~Fe II 5169 @ 16,000 km/s, pEW ~ 6 A)
    flux_obs *= 1.0 - 0.25 * np.exp(-0.5 * ((lam_obs - 4900.0 * (1.0 + z)) / 10.0) ** 2)
    flux_obs *= 1.0 + rng.normal(0.0, 0.01, size=lam_obs.shape)

    diag = compute_spectral_diagnostics(
        lam_obs=lam_obs,
        flux_obs=flux_obs,
        redshift=z,
        sn_type="Ic-BL",
        mask_telluric=True,
    )
    assert diag["continuum"]["model"] == "powerlaw"
    assert diag["absorption_lines"] == []


def test_host_emission_lines_include_optical_and_nir():
    rng = np.random.default_rng(19)
    z = 0.06
    lam_obs = np.linspace(3600.0, 22000.0, 9200)  # 2 A sampling
    flux_obs = np.full_like(lam_obs, 1e-16)
    sig = 3.0
    for rest_a, f_line in (
        (3727.4, 4e-16),
        (4861.3, 3e-16),
        (5006.8, 7e-16),
        (6562.8, 12e-16),
        (6583.5, 4e-16),
        (18751.0, 5e-16),
    ):
        flux_obs += (f_line / (math.sqrt(2.0 * math.pi) * sig)) * np.exp(
            -0.5 * ((lam_obs - rest_a * (1.0 + z)) / sig) ** 2
        )
    flux_obs += rng.normal(0.0, 1e-18, size=lam_obs.shape)

    lines, ebv = measure_host_emission_lines(lam_obs, flux_obs, redshift=z)
    by_name = {entry["line"]: entry for entry in lines}
    for expected in ("[O II] 3727", "Hbeta", "[O III] 5007", "Halpha", "[N II] 6584", "Paalpha"):
        assert expected in by_name, f"missing host line {expected}"
        assert by_name[expected]["z_measured"] == pytest.approx(z, abs=2e-4)
        assert by_name[expected]["ew_a"] > 0

    expected_ebv = (2.5 / CCM89_DELTA_K_HB_HA) * math.log10((12.0 / 3.0) / BALMER_INTRINSIC_RATIO)
    assert ebv == pytest.approx(expected_ebv, abs=0.04)


def test_host_emission_line_clipped_by_telluric_edge_is_skipped():
    """At z=0.05, Halpha sits at 6890.9 A — 0.9 A off the O2 B-band edge
    (6860-6890 A) — so it must be skipped rather than returning a biased flux."""
    lam_obs = np.linspace(4000.0, 8000.0, 2000)
    flux_obs = np.full_like(lam_obs, 1e-16)
    flux_obs += 1e-15 * np.exp(-0.5 * ((lam_obs - 6562.8 * 1.05) / 3.0) ** 2)
    lines, ebv = measure_host_emission_lines(lam_obs, flux_obs, redshift=0.05)
    assert "Halpha" not in {entry["line"] for entry in lines}
    assert ebv is None


def test_real_keck_lris_spectrum_produces_valid_json_diagnostics():
    """Smoke-test on the bundled real Keck1/LRIS spectrum of SN2021urb."""
    data = np.loadtxt(REAL_SPECTRUM, comments="#")
    diag = compute_spectral_diagnostics(
        lam_obs=data[:, 0],
        flux_obs=data[:, 1],
        redshift=0.127,
        sn_type="Ia-norm",
        mask_telluric=True,
    )
    # Must round-trip cleanly through strict JSON (no NaN/Inf).
    serialized = json.dumps(diag, allow_nan=False)
    loaded = json.loads(serialized)
    assert loaded["redshift_used"] == pytest.approx(0.127, abs=1e-5)
    assert loaded["continuum"] is not None
    assert loaded["continuum"]["model"] in ("blackbody", "powerlaw", "powerlaw+blackbody")
    assert isinstance(loaded["absorption_lines"], list)
    assert isinstance(loaded["host_emission_lines"], list)
    assert "summary" in loaded


def test_measure_absorption_lines_handles_all_nan_gracefully():
    lam = np.linspace(4000.0, 9000.0, 500)
    flux = np.full_like(lam, np.nan)
    assert measure_absorption_lines(lam, flux, redshift=0.1, sn_type="Ia") == []
