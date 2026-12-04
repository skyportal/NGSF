"""Post-fit spectroscopic diagnostics for NGSF.

Measures physical spectroscopic properties on the NGSF best-fit decomposition:
1. Narrow host-galaxy emission lines and Balmer-decrement reddening E(B-V)_host
   on the unmasked observed spectrum.
2. Rest-frame continuum decomposition (blackbody, power-law, and joint
   power-law + blackbody with BIC model selection) on the host-subtracted
   spectrum.
3. P-Cygni and broad absorption-line kinematics (relativistic Doppler velocity,
   FWHM, pseudo-equivalent width, optional P-Cygni emission peak velocity and
   emission-to-absorption ratio, and local detection SNR) guided by the
   classified supernova subtype.

This module intentionally avoids importing ``NGSF.sf_class`` or
``NGSF.SF_functions`` at import time (both read config / ``sys.argv`` on
import) and depends only on ``numpy`` and ``scipy``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

C_KM_S = 299792.458
HC_OVER_KB_ANG_K = 1.438776877e8  # h*c / k_B in Angstrom * Kelvin
FWHM_FACTOR = 2.0 * math.sqrt(2.0 * math.log(2.0))

# Observed-frame telluric absorption bands (including O2 A/B red wings so
# residual telluric troughs cannot mimic high-velocity SN features).
TELLURIC_BANDS: tuple[tuple[float, float], ...] = (
    (6860.0, 6930.0),  # O2 B + red wing
    (7160.0, 7350.0),  # H2O
    (7590.0, 7700.0),  # O2 A + red wing
    (8100.0, 8400.0),  # H2O
    (8900.0, 9200.0),  # H2O
)

# Cardelli, Clayton & Mathis (1989) R_V = 3.1 extinction difference
# k(Hbeta 4861.3 A) - k(Halpha 6562.8 A) = 3.609 - 2.535 = 1.074,
# with Case B intrinsic Balmer ratio (Halpha / Hbeta)_0 = 2.86.
BALMER_INTRINSIC_RATIO = 2.86
CCM89_DELTA_K_HB_HA = 1.074

# Canonical broad SN absorption / P-Cygni features: rest wavelength (air, A)
# and default blueshift search range (v_min, v_max) in km/s.
ABSORPTION_LINE_CATALOG: dict[str, dict[str, Any]] = {
    "Ca II H&K": {"rest_a": 3945.2, "v_range": (5000.0, 26000.0)},
    "Hbeta": {"rest_a": 4861.3, "v_range": (2000.0, 18000.0)},
    "Fe II 5169": {"rest_a": 5169.0, "v_range": (2000.0, 22000.0)},
    "He I 5876": {"rest_a": 5875.6, "v_range": (2000.0, 18000.0)},
    "Si II 5972": {"rest_a": 5972.0, "v_range": (4000.0, 20000.0)},
    "Si II 6355": {"rest_a": 6355.0, "v_range": (4000.0, 22000.0)},
    "Halpha": {"rest_a": 6562.8, "v_range": (2000.0, 20000.0)},
    "He I 6678": {"rest_a": 6678.2, "v_range": (2000.0, 18000.0)},
    "He I 7065": {"rest_a": 7065.2, "v_range": (2000.0, 18000.0)},
    "O I 7774": {"rest_a": 7774.0, "v_range": (3000.0, 22000.0)},
    "Ca II NIR": {"rest_a": 8579.0, "v_range": (5000.0, 26000.0)},
}

# Extended high-velocity windows for broad-lined Ic (GRB-SNe) / SLSN-I / FBOT.
HIGH_VELOCITY_OVERRIDES: dict[str, tuple[float, float]] = {
    "Fe II 5169": (5000.0, 35000.0),
    "Si II 6355": (5000.0, 32000.0),
    "O I 7774": (5000.0, 35000.0),
    "Ca II NIR": (6000.0, 35000.0),
}

# Ordered diagnostic line lists by SN class family. The first detected line
# in each list serves as the canonical photospheric velocity indicator.
CLASS_LINE_LISTS: dict[str, tuple[str, ...]] = {
    "Ia": ("Si II 6355", "Si II 5972", "Ca II H&K", "Ca II NIR", "Fe II 5169"),
    "Ic-BL": ("Fe II 5169", "O I 7774", "Ca II NIR", "Si II 6355"),
    "Ic": ("Fe II 5169", "O I 7774", "Ca II NIR", "Si II 6355"),
    "Ib": ("He I 5876", "He I 6678", "He I 7065", "Fe II 5169", "Ca II NIR"),
    "II": ("Fe II 5169", "Halpha", "Hbeta", "He I 5876", "Ca II NIR"),
    "default": (
        "Fe II 5169",
        "Si II 6355",
        "Halpha",
        "Hbeta",
        "He I 5876",
        "O I 7774",
        "Ca II NIR",
    ),
}

# Narrow host-galaxy emission lines (rest-frame air wavelengths in Angstrom).
# ``exclude_neighbors`` lists nearby rest wavelengths masked when fitting the
# local continuum sidebands so blended doublets do not bias the baseline.
HOST_EMISSION_LINES: tuple[dict[str, Any], ...] = (
    {"line": "[O II] 3727", "rest_a": 3727.4, "exclude_neighbors": ()},
    {"line": "Hbeta", "rest_a": 4861.3, "exclude_neighbors": ()},
    {"line": "[O III] 4959", "rest_a": 4958.9, "exclude_neighbors": (5006.8,)},
    {"line": "[O III] 5007", "rest_a": 5006.8, "exclude_neighbors": (4958.9,)},
    {"line": "Halpha", "rest_a": 6562.8, "exclude_neighbors": (6548.0, 6583.5)},
    {"line": "[N II] 6584", "rest_a": 6583.5, "exclude_neighbors": (6548.0, 6562.8)},
    {"line": "[S II] 6717", "rest_a": 6716.4, "exclude_neighbors": (6730.8,)},
    {"line": "[S II] 6731", "rest_a": 6730.8, "exclude_neighbors": (6716.4,)},
    {"line": "Pabeta", "rest_a": 12818.1, "exclude_neighbors": ()},
    {"line": "Paalpha", "rest_a": 18751.0, "exclude_neighbors": ()},
    {"line": "Brgamma", "rest_a": 21655.3, "exclude_neighbors": ()},
    {"line": "Bralpha", "rest_a": 40511.6, "exclude_neighbors": ()},
)


def _round_or_none(value: float | None, ndigits: int = 4) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), ndigits)


def classify_sn_family(sn_type: str | None) -> str:
    """Map an NGSF SN type string (e.g. ``'Ic-BL'``, ``'Ia-norm'``, ``'IIb'``)
    onto one of the diagnostic line families."""
    if not sn_type:
        return "default"
    s = str(sn_type).strip()
    if "/" in s:
        s = s.split("/", 1)[0].strip()
    su = s.upper()
    if "IC-BL" in su or "FBOT" in su:
        return "Ic-BL"
    if su.startswith("IA") or "CA-IA" in su or "SUPER_CHANDRA" in su:
        return "Ia"
    if su.startswith("IB") or "CA-IB" in su or "SLSN-IB" in su:
        return "Ib"
    if su.startswith("IC") or "SLSN-I" in su:
        # Note: SLSN-II / SLSN-IIn are caught below because "SLSN-II" contains "SLSN-I"
        if "SLSN-II" not in su:
            return "Ic"
    if su.startswith("II") or "SLSN-II" in su:
        return "II"
    return "default"


def relativistic_absorption_velocity(
    lam_rest_a: float, rest_wavelength_a: float, lam_rest_err_a: float = 0.0
) -> tuple[float, float]:
    """Relativistic blueshift velocity (km/s, positive for blueshift) and
    propagated 1-sigma uncertainty from rest-frame wavelength ``lam_rest_a``."""
    r = lam_rest_a / rest_wavelength_a
    denom = 1.0 + r * r
    vel = C_KM_S * (1.0 - r * r) / denom
    dv_dr = C_KM_S * 4.0 * r / (denom * denom)
    vel_err = abs(dv_dr) * abs(lam_rest_err_a) / rest_wavelength_a
    return float(vel), float(vel_err)


def relativistic_signed_velocity(lam_rest_a: float, rest_wavelength_a: float) -> float:
    """Signed relativistic Doppler velocity (km/s): negative for blueshift,
    positive for redshift (used for P-Cygni emission peaks)."""
    r = lam_rest_a / rest_wavelength_a
    return float(C_KM_S * (r * r - 1.0) / (r * r + 1.0))


def velocity_to_blueshifted_wavelength(rest_wavelength_a: float, v_km_s: float) -> float:
    """Rest-frame wavelength corresponding to a relativistic blueshift ``v_km_s``."""
    beta = v_km_s / C_KM_S
    return float(rest_wavelength_a * math.sqrt((1.0 - beta) / (1.0 + beta)))


def telluric_mask(
    lam_obs: np.ndarray, bands: tuple[tuple[float, float], ...] = TELLURIC_BANDS
) -> np.ndarray:
    """Boolean mask that is True for observed wavelengths inside telluric bands."""
    lam = np.asarray(lam_obs, dtype=float)
    masked = np.zeros(lam.shape, dtype=bool)
    for lo, hi in bands:
        masked |= (lam >= lo) & (lam <= hi)
    return masked


def estimate_flux_error(lam: np.ndarray, flux: np.ndarray) -> np.ndarray:
    """Estimate per-pixel 1-sigma flux noise using Savitzky-Golay high-pass
    residuals and a rolling MAD estimator.

    Rolling MAD stays insensitive to narrow host emission lines and sharp
    absorption cores that would otherwise inflate a rolling RMS error.
    """
    lam = np.asarray(lam, dtype=float)
    flux = np.asarray(flux, dtype=float)
    err = np.full_like(flux, np.nan, dtype=float)

    finite = np.isfinite(lam) & np.isfinite(flux)
    n = int(np.sum(finite))
    if n < 5:
        return err

    y = flux[finite]
    scale = float(np.nanmedian(np.abs(y)))
    if not math.isfinite(scale) or scale <= 0.0:
        scale = float(np.nanmax(np.abs(y))) if n > 0 else 1.0
    if not math.isfinite(scale) or scale <= 0.0:
        scale = 1.0

    # Savitzky-Golay smooth to isolate high-frequency pixel noise.
    win = min(21, n if n % 2 == 1 else n - 1)
    poly = 3 if win >= 7 else 1
    if win >= 5:
        smooth = savgol_filter(y, win, poly, mode="interp")
        resid = y - smooth
        # Adjust for degrees of freedom absorbed by the local polynomial.
        dof_corr = math.sqrt(max(1.0 - (poly + 1.0) / win, 0.25))
    else:
        resid = np.diff(y, prepend=y[0]) / math.sqrt(2.0)
        dof_corr = 1.0

    # Rolling MAD over half-window of ~25 pixels (capped to spectrum size).
    half = min(25, max(4, n // 10))
    abs_resid = np.abs(resid)
    sigma = np.empty(n, dtype=float)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        mad = float(np.median(abs_resid[lo:hi]))
        sigma[i] = 1.4826 * mad / dof_corr

    # Global fallback for flat/noiseless regions; relative floor prevents
    # zero-division without breaking flux-calibrated spectra (~1e-16 cgs).
    global_sigma = 1.4826 * float(np.median(abs_resid)) / dof_corr
    floor = 1e-4 * scale
    sigma = np.where(sigma > floor, sigma, max(global_sigma, floor))
    err[finite] = sigma
    return err


def subtract_host_spectrum(
    lam_obs: np.ndarray,
    flux_obs: np.ndarray,
    host_flux_obs: np.ndarray | None,
) -> tuple[np.ndarray, bool]:
    """Subtract the best-fit host galaxy component when it is well-defined and
    leaves a positive supernova continuum; otherwise fall back to ``flux_obs``."""
    flux_obs = np.asarray(flux_obs, dtype=float)
    if host_flux_obs is None:
        return flux_obs.copy(), False

    host = np.asarray(host_flux_obs, dtype=float)
    if host.shape != flux_obs.shape:
        return flux_obs.copy(), False

    valid_obs = np.isfinite(lam_obs) & np.isfinite(flux_obs)
    valid_both = valid_obs & np.isfinite(host)
    n_obs = int(np.sum(valid_obs))
    if n_obs == 0 or np.sum(valid_both) < 0.5 * n_obs:
        return flux_obs.copy(), False

    med_host = float(np.nanmedian(host[valid_both]))
    if not math.isfinite(med_host) or med_host <= 0.0:
        return flux_obs.copy(), False

    med_obs = float(np.nanmedian(flux_obs[valid_both]))
    sn_flux = np.where(np.isfinite(host), flux_obs - host, np.nan)
    med_sn = float(np.nanmedian(sn_flux[valid_both]))
    if not math.isfinite(med_sn) or (med_obs > 0 and med_sn <= 0.05 * med_obs):
        return flux_obs.copy(), False

    return sn_flux, True


def _planck_norm(lam_a: np.ndarray, temp_k: float, lam_piv: float) -> np.ndarray:
    """Planck function B_lambda(lam, T) normalized to 1 at ``lam_piv``."""
    x = np.clip(HC_OVER_KB_ANG_K / (lam_a * temp_k), 1e-6, 700.0)
    x_piv = float(np.clip(HC_OVER_KB_ANG_K / (lam_piv * temp_k), 1e-6, 700.0))
    # Work in log-space to avoid overflow/underflow across broad T ranges.
    log_b = -5.0 * np.log(lam_a / lam_piv) - np.log(np.expm1(x)) + math.log(math.expm1(x_piv))
    return np.exp(np.clip(log_b, -500.0, 500.0))


def _cov_from_jac(jac: np.ndarray, chi2: float, dof: int) -> np.ndarray:
    """Parameter covariance matrix from a least-squares Jacobian, inflated by
    ``max(chi2/dof, 1)`` so errors reflect model-data scatter."""
    jtj = jac.T @ jac
    try:
        inv_jtj = np.linalg.inv(jtj)
    except np.linalg.LinAlgError:
        inv_jtj = np.linalg.pinv(jtj)
    scale = max(chi2 / max(dof, 1), 1.0)
    return inv_jtj * scale


def _effective_ic(chi2: float, n: int, k: int) -> tuple[float, float]:
    """Scale-invariant Gaussian AIC and BIC (handles imperfectly scaled sigma)."""
    mse = max(chi2 / max(n, 1), 1e-30)
    base = n * math.log(mse)
    return base + 2.0 * k, base + k * math.log(max(n, 1))


def _fit_continuum_with_curve(
    lam_rest: np.ndarray,
    flux_rest: np.ndarray,
    flux_err: np.ndarray | None = None,
) -> tuple[dict[str, Any] | None, np.ndarray | None]:
    """Internal continuum fitter returning ``(summary_dict, model_flux_on_lam_rest)``."""
    lam = np.asarray(lam_rest, dtype=float)
    flux = np.asarray(flux_rest, dtype=float)
    if flux_err is None:
        err = estimate_flux_error(lam, flux)
    else:
        err = np.asarray(flux_err, dtype=float)

    mask = np.isfinite(lam) & np.isfinite(flux) & np.isfinite(err) & (lam > 0) & (err > 0)
    if int(np.sum(mask)) < 20:
        return None, None

    x = lam[mask]
    y_raw = flux[mask]
    e_raw = err[mask]

    if float(np.max(x) - np.min(x)) < 800.0:
        return None, None

    pos = y_raw > 0
    if int(np.sum(pos)) < 15:
        return None, None

    scale = float(np.median(y_raw[pos]))
    if not math.isfinite(scale) or scale <= 0.0:
        return None, None

    y = y_raw / scale
    e = np.maximum(e_raw / scale, 1e-4)
    lam_piv = float(np.median(x))

    # One-pass asymmetric sigma clipping against a smooth 3rd-order log-lambda
    # polynomial to keep deep broad SN absorption troughs (e.g. Si II, O I,
    # Ca II) from pulling the continuum fit downward. All three models are
    # evaluated on this identical pixel mask so AIC/BIC stay strictly comparable.
    log_x = np.log(x / lam_piv)
    poly_y = np.polyval(np.polyfit(log_x, y, deg=3), log_x)
    resid_p = y - poly_y
    med_r = float(np.median(resid_p))
    mad_r = 1.4826 * float(np.median(np.abs(resid_p - med_r)))
    if mad_r > 0:
        keep = (resid_p >= med_r - 2.2 * mad_r) & (resid_p <= med_r + 3.0 * mad_r)
        if int(np.sum(keep)) >= max(20, int(0.55 * len(x))):
            x = x[keep]
            y = y[keep]
            e = e[keep]
            pos = y > 0

    n = len(x)

    # --- 1. Blackbody (k = 2) ---
    best_bb = None
    for t0 in (3500.0, 6500.0, 11000.0, 22000.0):
        res = least_squares(
            lambda p: (p[0] * _planck_norm(x, p[1], lam_piv) - y) / e,
            x0=[1.0, t0],
            bounds=([1e-3, 1500.0], [1e3, 100000.0]),
            method="trf",
            max_nfev=400,
        )
        if best_bb is None or res.cost < best_bb.cost:
            best_bb = res

    chi2_bb = float(np.sum(best_bb.fun**2))
    dof_bb = max(n - 2, 1)
    cov_bb = _cov_from_jac(best_bb.jac, chi2_bb, dof_bb)
    a_bb, t_bb = float(best_bb.x[0]), float(best_bb.x[1])
    t_bb_err = float(math.sqrt(max(cov_bb[1, 1], 0.0)))
    aic_bb, bic_bb = _effective_ic(chi2_bb, n, 2)

    bb_summary = {
        "temperature_k": _round_or_none(t_bb, 1),
        "temperature_err_k": _round_or_none(t_bb_err, 1),
        "reduced_chi2": _round_or_none(chi2_bb / dof_bb, 3),
        "aic": _round_or_none(aic_bb, 2),
        "bic": _round_or_none(bic_bb, 2),
    }

    # --- 2. Power-law F_lambda ~ (lam / lam_piv)^beta_lambda (k = 2) ---
    try:
        slope0 = float(np.polyfit(np.log(x[pos] / lam_piv), np.log(y[pos]), 1)[0])
        slope0 = float(np.clip(slope0, -6.0, 6.0))
    except Exception:
        slope0 = -1.5

    res_pl = least_squares(
        lambda p: (p[0] * (x / lam_piv) ** p[1] - y) / e,
        x0=[1.0, slope0],
        bounds=([1e-3, -8.0], [1e3, 8.0]),
        method="trf",
        max_nfev=400,
    )
    chi2_pl = float(np.sum(res_pl.fun**2))
    dof_pl = max(n - 2, 1)
    cov_pl = _cov_from_jac(res_pl.jac, chi2_pl, dof_pl)
    a_pl, beta_pl = float(res_pl.x[0]), float(res_pl.x[1])
    beta_pl_err = float(math.sqrt(max(cov_pl[1, 1], 0.0)))
    aic_pl, bic_pl = _effective_ic(chi2_pl, n, 2)

    pl_summary = {
        "powerlaw_beta_lambda": _round_or_none(beta_pl, 3),
        "powerlaw_beta_lambda_err": _round_or_none(beta_pl_err, 3),
        "reduced_chi2": _round_or_none(chi2_pl / dof_pl, 3),
        "aic": _round_or_none(aic_pl, 2),
        "bic": _round_or_none(bic_pl, 2),
    }

    # --- 3. Joint Power-law + Blackbody (k = 4) ---
    best_joint = None
    starts = (
        (0.5, slope0, 0.5, min(max(t_bb, 2500.0), 40000.0)),
        (0.5, 0.5, 0.5, 6500.0),
        (0.5, -1.5, 0.5, 7000.0),
        (0.7, -1.0, 0.3, 12000.0),
        (0.3, 1.0, 0.7, 5000.0),
    )
    for a_pl0, b0, a_bb0, t0 in starts:
        res = least_squares(
            lambda p: (
                (p[0] * (x / lam_piv) ** p[1] + p[2] * _planck_norm(x, p[3], lam_piv) - y) / e
            ),
            x0=[a_pl0, float(np.clip(b0, -7.0, 7.0)), a_bb0, t0],
            bounds=([0.0, -8.0, 0.0, 1500.0], [1e3, 8.0, 1e3, 100000.0]),
            method="trf",
            max_nfev=600,
        )
        if best_joint is None or res.cost < best_joint.cost:
            best_joint = res

    chi2_j = float(np.sum(best_joint.fun**2))
    dof_j = max(n - 4, 1)
    cov_j = _cov_from_jac(best_joint.jac, chi2_j, dof_j)
    a_pl_j, beta_j, a_bb_j, t_j = [float(v) for v in best_joint.x]
    beta_j_err = float(math.sqrt(max(cov_j[1, 1], 0.0)))
    t_j_err = float(math.sqrt(max(cov_j[3, 3], 0.0)))
    aic_j, bic_j = _effective_ic(chi2_j, n, 4)

    comp_pl = a_pl_j * (x / lam_piv) ** beta_j
    comp_bb = a_bb_j * _planck_norm(x, t_j, lam_piv)
    total_j = comp_pl + comp_bb
    tot_med = float(np.median(total_j))
    frac_pl = float(np.median(comp_pl) / tot_med) if tot_med > 0 else 0.0
    frac_bb = float(np.median(comp_bb) / tot_med) if tot_med > 0 else 0.0

    joint_summary = {
        "temperature_k": _round_or_none(t_j, 1),
        "temperature_err_k": _round_or_none(t_j_err, 1),
        "powerlaw_beta_lambda": _round_or_none(beta_j, 3),
        "powerlaw_beta_lambda_err": _round_or_none(beta_j_err, 3),
        "blackbody_fraction": _round_or_none(frac_bb, 3),
        "powerlaw_fraction": _round_or_none(frac_pl, 3),
        "reduced_chi2": _round_or_none(chi2_j / dof_j, 3),
        "aic": _round_or_none(aic_j, 2),
        "bic": _round_or_none(bic_j, 2),
    }

    # --- Model selection ---
    best_2p_name = "blackbody" if bic_bb <= bic_pl else "powerlaw"
    best_2p_bic = min(bic_bb, bic_pl)
    delta_bic = best_2p_bic - bic_j

    joint_physical = (
        delta_bic > 6.0
        and min(frac_pl, frac_bb) >= 0.10
        and 1600.0 < t_j < 90000.0
        and -7.5 < beta_j < 7.5
    )

    lam_pos = np.where(np.isfinite(lam) & (lam > 0), lam, lam_piv)
    if joint_physical:
        selected = "powerlaw+blackbody"
        model_curve = scale * (
            a_pl_j * (lam_pos / lam_piv) ** beta_j + a_bb_j * _planck_norm(lam_pos, t_j, lam_piv)
        )
        headline = {
            "model": selected,
            "temperature_k": joint_summary["temperature_k"],
            "temperature_err_k": joint_summary["temperature_err_k"],
            "powerlaw_beta_lambda": joint_summary["powerlaw_beta_lambda"],
            "powerlaw_beta_lambda_err": joint_summary["powerlaw_beta_lambda_err"],
            "reduced_chi2": joint_summary["reduced_chi2"],
            "aic": joint_summary["aic"],
            "bic": joint_summary["bic"],
        }
    elif best_2p_name == "blackbody":
        selected = "blackbody"
        model_curve = scale * (a_bb * _planck_norm(lam_pos, t_bb, lam_piv))
        headline = {
            "model": selected,
            "temperature_k": bb_summary["temperature_k"],
            "temperature_err_k": bb_summary["temperature_err_k"],
            "powerlaw_beta_lambda": None,
            "powerlaw_beta_lambda_err": None,
            "reduced_chi2": bb_summary["reduced_chi2"],
            "aic": bb_summary["aic"],
            "bic": bb_summary["bic"],
        }
    else:
        selected = "powerlaw"
        model_curve = scale * (a_pl * (lam_pos / lam_piv) ** beta_pl)
        headline = {
            "model": selected,
            "temperature_k": None,
            "temperature_err_k": None,
            "powerlaw_beta_lambda": pl_summary["powerlaw_beta_lambda"],
            "powerlaw_beta_lambda_err": pl_summary["powerlaw_beta_lambda_err"],
            "reduced_chi2": pl_summary["reduced_chi2"],
            "aic": pl_summary["aic"],
            "bic": pl_summary["bic"],
        }

    model_curve = np.where(np.isfinite(lam) & (lam > 0), model_curve, np.nan)
    headline["delta_bic_vs_2p"] = _round_or_none(delta_bic, 2)
    headline["models"] = {
        "blackbody": bb_summary,
        "powerlaw": pl_summary,
        "powerlaw+blackbody": joint_summary,
    }
    return headline, model_curve


def fit_continuum(
    lam_rest: np.ndarray,
    flux_rest: np.ndarray,
    flux_err: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Fit blackbody, power-law, and joint power-law + blackbody continuum
    models to a rest-frame spectrum and select the preferred model via BIC."""
    headline, _ = _fit_continuum_with_curve(lam_rest, flux_rest, flux_err)
    return headline


def _measure_single_absorption_line(
    lam_rest: np.ndarray,
    flux_rest: np.ndarray,
    err_rest: np.ndarray,
    redshift: float,
    line_name: str,
    rest_a: float,
    v_range: tuple[float, float],
    high_velocity: bool = False,
    continuum_flux_rest: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Fit a local linear pseudo-continuum + Gaussian absorption trough (and
    optional redward P-Cygni Gaussian emission) to one canonical SN line."""
    v_min, v_max = v_range
    lam_blue = velocity_to_blueshifted_wavelength(rest_a, v_max)
    lam_red = velocity_to_blueshifted_wavelength(rest_a, v_min)

    # Continuum shoulders flanking the full P-Cygni profile. When a global
    # continuum model is available, keep the red edge tighter so adjacent broad
    # troughs (e.g. O I 7774 next to Ca II NIR in Ic-BL SNe) do not overlap.
    blue_sh_lo = lam_blue - (0.035 if continuum_flux_rest is not None else 0.045) * rest_a
    blue_sh_hi = lam_blue + 0.005 * rest_a
    red_sh_lo = rest_a * (1.0 + 0.025)
    red_sh_hi = rest_a * (1.0 + (0.045 if continuum_flux_rest is not None else 0.095))

    valid = np.isfinite(lam_rest) & np.isfinite(flux_rest) & np.isfinite(err_rest) & (err_rest > 0)
    in_search = valid & (lam_rest >= lam_blue) & (lam_rest <= lam_red)
    n_search = int(np.sum(in_search))
    if n_search < 8:
        return None

    # Guard against telluric-gutted troughs: require decent sampling coverage
    # and no giant interior gap across the absorption window.
    lam_s = lam_rest[in_search]
    dlam_med = float(np.median(np.diff(lam_s)))
    if not math.isfinite(dlam_med) or dlam_med <= 0.0:
        return None
    expected_pts = (lam_red - lam_blue) / max(dlam_med, 1.0)
    if n_search < 0.50 * expected_pts:
        return None
    max_gap = float(np.max(np.diff(lam_s)))
    if max_gap > 0.45 * (lam_red - lam_blue):
        return None

    # Require both blue and red continuum shoulders so a monotonic spectral edge
    # cannot impersonate a broad absorption trough.
    blue_sh = valid & (lam_rest >= blue_sh_lo) & (lam_rest <= blue_sh_hi)
    red_sh = valid & (lam_rest >= red_sh_lo) & (lam_rest <= red_sh_hi)
    if int(np.sum(blue_sh)) < 3 or int(np.sum(red_sh)) < 3:
        return None

    in_fit = valid & (lam_rest >= blue_sh_lo) & (lam_rest <= red_sh_hi)
    xf = lam_rest[in_fit]

    use_global = (
        continuum_flux_rest is not None
        and continuum_flux_rest.shape == lam_rest.shape
        and np.all(np.isfinite(continuum_flux_rest[in_fit]))
        and np.all(continuum_flux_rest[in_fit] > 0)
    )
    if use_global:
        cont = continuum_flux_rest[in_fit]
    else:
        x_b = float(np.median(lam_rest[blue_sh]))
        y_b = float(np.percentile(flux_rest[blue_sh], 75))
        x_r = float(np.median(lam_rest[red_sh]))
        y_r = float(np.percentile(flux_rest[red_sh], 75))
        if not (math.isfinite(y_b) and math.isfinite(y_r)) or y_b <= 0 or y_r <= 0 or x_r <= x_b:
            return None
        slope_c = (y_r - y_b) / (x_r - x_b)
        cont = y_b + slope_c * (xf - x_b)
        if np.any(cont <= 0):
            return None

    yf = flux_rest[in_fit] / cont
    ef = np.maximum(err_rest[in_fit] / cont, 1e-4)
    n_fit = len(xf)
    if n_fit < 15:
        return None

    # Smooth normalized flux to seed the absorption minimum robustly.
    smooth_pix = max(1.0, 15.0 / max(dlam_med, 1.0))
    y_smooth = gaussian_filter1d(yf, sigma=smooth_pix, mode="nearest")

    # Redward of rest wavelength (lam > 1.01 * rest_a), a P-Cygni profile can
    # only sit at continuum or in emission; a deep absorption dip there belongs
    # to a neighboring line (e.g. Ca II NIR redward of O I 7774) and must not
    # pull this line's continuum baseline downward.
    if use_global:
        neighbor_abs = (xf > rest_a * 1.01) & (y_smooth < 0.90)
        if np.any(neighbor_abs) and int(np.sum(~neighbor_abs)) >= 15:
            keep_f = ~neighbor_abs
            xf = xf[keep_f]
            yf = yf[keep_f]
            ef = ef[keep_f]
            y_smooth = y_smooth[keep_f]
            n_fit = len(xf)

    search_idx = np.where((xf >= lam_blue) & (xf <= lam_red))[0]
    if len(search_idx) < 5:
        return None

    min_rel = int(search_idx[int(np.argmin(y_smooth[search_idx]))])
    lam_abs0 = float(xf[min_rel])
    depth0 = float(np.clip(1.0 - y_smooth[min_rel], 0.05, 0.95))

    # Width bounds in rest-frame Angstroms. Broad-lined Ic-BL features have
    # larger minimum widths than narrow chip-gap or telluric residuals.
    fwhm_min_km_s = 3000.0 if high_velocity else 1500.0
    fwhm_max_km_s = 32000.0 if high_velocity else 25000.0
    sig_min = max(dlam_med, rest_a * (fwhm_min_km_s / C_KM_S) / FWHM_FACTOR)
    sig_max = rest_a * (fwhm_max_km_s / C_KM_S) / FWHM_FACTOR
    sig0 = float(np.clip(rest_a * (8000.0 / C_KM_S) / FWHM_FACTOR, sig_min * 1.2, sig_max * 0.8))

    dx = (xf - rest_a) / rest_a

    # --- Model A: linear baseline - Gaussian absorption (k = 5) ---
    a0_lo, a0_hi = (0.90, 1.10) if use_global else (0.6, 1.4)
    a1_lim = 0.35 if use_global else 2.0

    def resid_a(p: np.ndarray) -> np.ndarray:
        a0, a1, amp, mu, sig = p
        model = (a0 + a1 * dx) - amp * np.exp(-0.5 * ((xf - mu) / sig) ** 2)
        return (model - yf) / ef

    res_a = least_squares(
        resid_a,
        x0=[1.0, 0.0, depth0, lam_abs0, sig0],
        bounds=([a0_lo, -a1_lim, 0.0, lam_blue, sig_min], [a0_hi, a1_lim, 1.5, lam_red, sig_max]),
        method="trf",
        max_nfev=600,
    )
    chi2_a = float(np.sum(res_a.fun**2))
    _, bic_a = _effective_ic(chi2_a, n_fit, 5)

    # --- Model B: Model A + redward Gaussian P-Cygni emission (k = 8) ---
    a0_a, a1_a, amp_a, mu_a, sig_a = [float(v) for v in res_a.x]
    em_lo = max(mu_a + 0.8 * sig_a, rest_a * (1.0 - 6000.0 / C_KM_S))
    em_hi = rest_a * (1.0 + 6000.0 / C_KM_S)
    em_sig_min = max(dlam_med, rest_a * (1500.0 / C_KM_S) / FWHM_FACTOR)
    em_sig_max = rest_a * (22000.0 / C_KM_S) / FWHM_FACTOR

    use_pcygni = False
    res_b = None
    if em_hi > em_lo + em_sig_min:
        em_idx = np.where((xf >= em_lo) & (xf <= em_hi))[0]
        if len(em_idx) >= 5 and float(np.max(y_smooth[em_idx])) > max(a0_a, 1.0) + 0.05:
            peak_rel = int(em_idx[int(np.argmax(y_smooth[em_idx]))])
            mu_em0 = float(np.clip(xf[peak_rel], em_lo + 1e-3, em_hi - 1e-3))
            amp_em0 = float(np.clip(y_smooth[peak_rel] - 1.0, 0.05, 2.0))
            sig_em0 = float(
                np.clip(
                    rest_a * (5000.0 / C_KM_S) / FWHM_FACTOR, em_sig_min * 1.2, em_sig_max * 0.8
                )
            )

            def resid_b(p: np.ndarray) -> np.ndarray:
                a0, a1, amp, mu, sig, amp_e, mu_e, sig_e = p
                model = (
                    (a0 + a1 * dx)
                    - amp * np.exp(-0.5 * ((xf - mu) / sig) ** 2)
                    + amp_e * np.exp(-0.5 * ((xf - mu_e) / sig_e) ** 2)
                )
                return (model - yf) / ef

            res_b = least_squares(
                resid_b,
                x0=[a0_a, a1_a, amp_a, mu_a, sig_a, amp_em0, mu_em0, sig_em0],
                bounds=(
                    [a0_lo, -a1_lim, 0.0, lam_blue, sig_min, 0.0, em_lo, em_sig_min],
                    [a0_hi, a1_lim, 1.5, lam_red, sig_max, 5.0, em_hi, em_sig_max],
                ),
                method="trf",
                max_nfev=800,
            )
            chi2_b = float(np.sum(res_b.fun**2))
            _, bic_b = _effective_ic(chi2_b, n_fit, 8)
            delta_bic_em = bic_a - bic_b

            a0_b, a1_b, _, _, _, amp_eb, mu_eb, sig_eb = [float(v) for v in res_b.x]
            em_core = np.abs(xf - mu_eb) <= 2.0 * sig_eb
            if (
                delta_bic_em > 6.0
                and amp_eb / max(a0_b, 1e-6) >= 0.05
                and int(np.sum(em_core)) >= 4
            ):
                em_margin = 0.015 * (em_hi - em_lo)
                if mu_eb < em_hi - em_margin:
                    base_em = a0_b + a1_b * dx[em_core]
                    dlam_e = np.gradient(xf[em_core])
                    em_area = float(np.sum((yf[em_core] - base_em) * dlam_e))
                    em_area_err = float(math.sqrt(np.sum((ef[em_core] * dlam_e) ** 2)))
                    em_snr = em_area / em_area_err if em_area_err > 0 else 0.0
                    if em_snr >= 3.0:
                        use_pcygni = True

    active = res_b if (use_pcygni and res_b is not None) else res_a
    k_active = 8 if use_pcygni else 5
    chi2_active = float(np.sum(active.fun**2))
    cov = _cov_from_jac(active.jac, chi2_active, max(n_fit - k_active, 1))

    a0, a1, amp, mu, sig = [float(v) for v in active.x[:5]]

    # Reject fits pinned against the search boundaries or too shallow.
    margin = 0.015 * (lam_red - lam_blue)
    if mu <= lam_blue + margin or mu >= lam_red - margin:
        return None
    rel_depth = amp / max(a0, 1e-6)
    if rel_depth < 0.05:
        return None

    # Compute local absorption SNR over the +/- 2 sigma core directly from data.
    core = np.abs(xf - mu) <= 2.0 * sig
    if int(np.sum(core)) < 4:
        return None
    base_core = a0 + a1 * dx[core]
    dlam_core = np.gradient(xf[core])
    abs_deficit = float(np.sum((1.0 - yf[core] / base_core) * dlam_core))
    abs_deficit_err = float(math.sqrt(np.sum(((ef[core] / base_core) * dlam_core) ** 2)))
    snr = abs_deficit / abs_deficit_err if abs_deficit_err > 0 else 0.0
    if not math.isfinite(snr) or snr < 3.0:
        return None

    # Propagate uncertainties (floor wavelength uncertainty by pixel resolution).
    mu_err = max(math.sqrt(max(cov[3, 3], 0.0)), dlam_med / math.sqrt(12.0))
    amp_err = math.sqrt(max(cov[2, 2], 0.0))
    sig_err = math.sqrt(max(cov[4, 4], 0.0))

    vel, vel_err = relativistic_absorption_velocity(mu, rest_a, mu_err)
    fwhm_km_s = FWHM_FACTOR * (sig / rest_a) * C_KM_S

    # Pseudo-equivalent width from fitted Gaussian area (normalized to baseline).
    pew_a = math.sqrt(2.0 * math.pi) * (amp / max(a0, 1e-6)) * sig
    min_pew_a = 15.0 if high_velocity else 8.0
    if not math.isfinite(pew_a) or pew_a < min_pew_a:
        return None
    pew_err_fit = pew_a * math.sqrt(
        (amp_err / max(amp, 1e-9)) ** 2 + (sig_err / max(sig, 1e-9)) ** 2
    )
    pew_err_a = max(pew_err_fit, abs_deficit_err)

    pcygni_em_v: float | None = None
    pcygni_ratio: float | None = None
    if use_pcygni:
        amp_e, mu_e, sig_e = [float(v) for v in active.x[5:8]]
        pcygni_em_v = relativistic_signed_velocity(mu_e, rest_a)
        pcygni_ratio = (amp_e * sig_e) / max(amp * sig, 1e-12)

    return {
        "line": line_name,
        "rest_wavelength_a": round(rest_a, 2),
        "rest_min_wavelength_a": _round_or_none(mu, 2),
        "obs_min_wavelength_a": _round_or_none(mu * (1.0 + redshift), 2),
        "velocity_km_s": _round_or_none(vel, 1),
        "velocity_err_km_s": _round_or_none(vel_err, 1),
        "fwhm_km_s": _round_or_none(fwhm_km_s, 1),
        "pew_a": _round_or_none(pew_a, 2),
        "pew_err_a": _round_or_none(pew_err_a, 2),
        "depth": _round_or_none(rel_depth, 3),
        "pcygni_emission_v_km_s": _round_or_none(pcygni_em_v, 1),
        "pcygni_em_to_abs_ratio": _round_or_none(pcygni_ratio, 3),
        "snr": _round_or_none(snr, 2),
    }


def measure_absorption_lines(
    lam_rest: np.ndarray,
    flux_rest: np.ndarray,
    redshift: float,
    sn_type: str | None = None,
    flux_err: np.ndarray | None = None,
    continuum_flux_rest: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Measure P-Cygni and broad absorption features for the canonical
    diagnostic lines of ``sn_type``."""
    lam = np.asarray(lam_rest, dtype=float)
    flux = np.asarray(flux_rest, dtype=float)
    err = estimate_flux_error(lam, flux) if flux_err is None else np.asarray(flux_err, dtype=float)

    family = classify_sn_family(sn_type)
    high_vel = family == "Ic-BL"
    line_names = CLASS_LINE_LISTS.get(family, CLASS_LINE_LISTS["default"])

    detected: list[dict[str, Any]] = []
    for name in line_names:
        spec = ABSORPTION_LINE_CATALOG[name]
        v_range = (
            HIGH_VELOCITY_OVERRIDES.get(name, spec["v_range"]) if high_vel else spec["v_range"]
        )
        meas = _measure_single_absorption_line(
            lam_rest=lam,
            flux_rest=flux,
            err_rest=err,
            redshift=redshift,
            line_name=name,
            rest_a=spec["rest_a"],
            v_range=v_range,
            high_velocity=high_vel,
            continuum_flux_rest=continuum_flux_rest,
        )
        if meas is not None:
            detected.append(meas)
    return detected


def measure_host_emission_lines(
    lam_obs: np.ndarray,
    flux_obs: np.ndarray,
    redshift: float,
    flux_err: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], float | None]:
    """Measure narrow host-galaxy emission lines on the unmasked observed
    spectrum and derive the Balmer-decrement reddening ``E(B-V)_host`` when
    both Halpha and Hbeta are detected at >= 3 sigma."""
    lam = np.asarray(lam_obs, dtype=float)
    flux = np.asarray(flux_obs, dtype=float)
    err = estimate_flux_error(lam, flux) if flux_err is None else np.asarray(flux_err, dtype=float)

    valid = np.isfinite(lam) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
    if int(np.sum(valid)) < 20:
        return [], None

    lam_v = lam[valid]
    flux_v = flux[valid]
    err_v = err[valid]
    tell_v = telluric_mask(lam_v)

    lam_min, lam_max = float(np.min(lam_v)), float(np.max(lam_v))
    one_plus_z = 1.0 + redshift

    detected: list[dict[str, Any]] = []
    flux_by_line: dict[str, float] = {}

    for entry in HOST_EMISSION_LINES:
        name = entry["line"]
        rest_a = float(entry["rest_a"])
        obs_exp = rest_a * one_plus_z

        # Require spectrum coverage with margin and no telluric overlap (+/- 5 A
        # buffer so lines clipped on a telluric band edge are not biased).
        margin_obs = 25.0 * one_plus_z
        if obs_exp < lam_min + margin_obs or obs_exp > lam_max - margin_obs:
            continue
        if bool(np.any(telluric_mask(np.array([obs_exp - 5.0, obs_exp, obs_exp + 5.0])))):
            continue

        # Local window +/- 80 A rest frame.
        win_half = 80.0 * one_plus_z
        in_win = (lam_v >= obs_exp - win_half) & (lam_v <= obs_exp + win_half) & (~tell_v)
        if int(np.sum(in_win)) < 12:
            continue

        xw = lam_v[in_win]
        yw = flux_v[in_win]
        ew = err_v[in_win]
        dlam = float(np.median(np.diff(xw)))
        if not math.isfinite(dlam) or dlam <= 0.0:
            continue

        # Narrow host lines cannot be resolved on very coarse spectra (> 35 A/pix).
        if dlam > 35.0 * one_plus_z:
            continue

        # Fit local linear continuum in sidebands, excluding the line core and
        # neighboring companion lines (e.g. [N II] around Halpha).
        line_excl = max(18.0 * one_plus_z, 2.5 * dlam)
        sb_mask = (np.abs(xw - obs_exp) >= line_excl) & (np.abs(xw - obs_exp) <= 75.0 * one_plus_z)
        for nb_rest in entry["exclude_neighbors"]:
            nb_obs = nb_rest * one_plus_z
            sb_mask &= np.abs(xw - nb_obs) >= line_excl

        if int(np.sum(sb_mask)) < 6:
            continue

        # Fit a low-order polynomial continuum when both blue and red sidebands
        # are populated (quadratic removes local curvature bias on blackbody or
        # broad SN wings); if a telluric band blanks one sideband, use a
        # constant median baseline rather than extrapolating across the line.
        xb, yb = xw[sb_mask], yw[sb_mask]
        n_blue = int(np.sum(xb < obs_exp))
        n_red = int(np.sum(xb > obs_exp))
        if n_blue >= 3 and n_red >= 3:
            deg = 2 if (n_blue >= 5 and n_red >= 5) else 1
            c_coeffs = np.polyfit(xb - obs_exp, yb, deg)
            c_res = yb - np.polyval(c_coeffs, xb - obs_exp)
            mad_c = 1.4826 * float(np.median(np.abs(c_res - np.median(c_res))))
            if mad_c > 0:
                keep = np.abs(c_res - np.median(c_res)) <= 3.0 * mad_c
                if int(np.sum(keep)) >= deg + 3:
                    c_coeffs = np.polyfit(xb[keep] - obs_exp, yb[keep], deg)
            cont = np.polyval(c_coeffs, xw - obs_exp)
            cont_at_line = float(c_coeffs[-1])
        else:
            near_sb = sb_mask & (np.abs(xw - obs_exp) <= 45.0 * one_plus_z)
            cont_at_line = float(np.median(yw[near_sb] if np.sum(near_sb) >= 3 else yb))
            cont = np.full_like(xw, cont_at_line)
        y_sub = yw - cont

        # Search core +/- 500 km/s, capped below half the distance to any close
        # doublet neighbor (e.g. [S II] 6717/6731), while always spanning >= 3 px.
        dv_search = obs_exp * (500.0 / C_KM_S)
        if entry["exclude_neighbors"]:
            min_nb_sep = min(abs(rest_a - nb) * one_plus_z for nb in entry["exclude_neighbors"])
            dv_search = min(dv_search, 0.45 * min_nb_sep)
        dv_search = max(dv_search, 1.6 * dlam)
        core_lo = obs_exp - dv_search
        core_hi = obs_exp + dv_search
        in_core = (xw >= core_lo) & (xw <= core_hi)
        if int(np.sum(in_core)) < 3:
            continue

        # Fit region: +/- 30 A rest (excluding tight cores of neighbor lines).
        fit_half = max(30.0 * one_plus_z, 4.0 * dlam)
        fit_mask = np.abs(xw - obs_exp) <= fit_half
        for nb_rest in entry["exclude_neighbors"]:
            nb_obs = nb_rest * one_plus_z
            fit_mask &= np.abs(xw - nb_obs) >= max(5.0 * one_plus_z, 1.0 * dlam)

        xf = xw[fit_mask]
        yf = y_sub[fit_mask]
        ef = ew[fit_mask]
        if len(xf) < 4:
            continue

        # Initial peak inside core.
        core_idx = np.where((xf >= core_lo) & (xf <= core_hi))[0]
        if len(core_idx) == 0:
            continue
        peak_i = int(core_idx[int(np.argmax(yf[core_idx]))])
        amp0 = float(yf[peak_i])
        if not math.isfinite(amp0) or amp0 <= 0.0:
            continue
        mu0 = float(xf[peak_i])

        # Restrict width to genuine narrow host lines (FWHM <= ~1050 km/s or
        # instrument resolution) so broad SN emission never triggers a host line.
        sig_min = max(0.4 * dlam, 0.5)
        sig_max = max(obs_exp * (450.0 / C_KM_S), 2.2 * dlam)
        if sig_max <= sig_min * 1.05:
            sig_max = sig_min * 2.0
        sig0 = float(np.clip(max(dlam, obs_exp * (150.0 / C_KM_S)), sig_min * 1.1, sig_max * 0.8))

        scale_y = max(amp0, float(np.median(ef)), 1e-30)
        yf_s = yf / scale_y
        ef_s = np.maximum(ef / scale_y, 1e-4)

        res = least_squares(
            lambda p, _x=xf, _y=yf_s, _e=ef_s: (
                (p[0] * np.exp(-0.5 * ((_x - p[1]) / p[2]) ** 2) - _y) / _e
            ),
            x0=[amp0 / scale_y, mu0, sig0],
            bounds=([0.0, core_lo, sig_min], [10.0, core_hi, sig_max]),
            method="trf",
            max_nfev=400,
        )

        amp_fit = float(res.x[0]) * scale_y
        mu_fit = float(res.x[1])
        sig_fit = float(res.x[2])

        # Reject fits pinned to centroid edges or below local peak significance.
        edge_margin = 0.02 * (core_hi - core_lo)
        if mu_fit <= core_lo + edge_margin or mu_fit >= core_hi - edge_margin:
            continue

        local_err = float(np.median(ef))
        if amp_fit < 2.5 * local_err:
            continue

        # Reject hits pinned to sig_max when width is broad (likely SN feature).
        if sig_fit >= 0.98 * sig_max and sig_max > 3.0 * dlam:
            continue

        # Compute integrated flux and SNR directly over +/- 2.5 sigma.
        line_flux = math.sqrt(2.0 * math.pi) * amp_fit * sig_fit
        chi2_l = float(np.sum(res.fun**2))
        cov_l = _cov_from_jac(res.jac, chi2_l, max(len(xf) - 3, 1))
        amp_err = math.sqrt(max(cov_l[0, 0], 0.0)) * scale_y
        sig_err = math.sqrt(max(cov_l[2, 2], 0.0))
        flux_err_fit = line_flux * math.sqrt(
            (amp_err / max(amp_fit, 1e-30)) ** 2 + (sig_err / max(sig_fit, 1e-30)) ** 2
        )

        # Also cross-check against data-noise integrated SNR.
        int_mask = np.abs(xf - mu_fit) <= 2.5 * sig_fit
        if int(np.sum(int_mask)) >= 2:
            dlam_i = np.gradient(xf[int_mask])
            data_flux = float(np.sum(yf[int_mask] * dlam_i))
            data_err = float(math.sqrt(np.sum((ef[int_mask] * dlam_i) ** 2)))
            if data_flux <= 0:
                continue
            snr_data = data_flux / data_err if data_err > 0 else 0.0
        else:
            data_err = flux_err_fit
            snr_data = line_flux / flux_err_fit if flux_err_fit > 0 else 0.0

        flux_err_final = max(flux_err_fit, data_err)
        snr = min(
            line_flux / flux_err_final if flux_err_final > 0 else 0.0,
            snr_data,
        )
        if not math.isfinite(snr) or snr < 3.0:
            continue

        z_meas = (mu_fit / rest_a) - 1.0
        ew_rest = (line_flux / one_plus_z) / cont_at_line if cont_at_line > 0 else None
        fwhm_km_s = FWHM_FACTOR * (sig_fit / mu_fit) * C_KM_S

        detected.append(
            {
                "line": name,
                "rest_wavelength_a": round(rest_a, 2),
                "obs_wavelength_a": _round_or_none(mu_fit, 2),
                "z_measured": _round_or_none(z_meas, 5),
                "flux": float(f"{line_flux:.4e}"),
                "flux_err": float(f"{flux_err_final:.4e}"),
                "ew_a": _round_or_none(ew_rest, 2),
                "fwhm_km_s": _round_or_none(fwhm_km_s, 1),
                "snr": _round_or_none(snr, 2),
            }
        )
        flux_by_line[name] = line_flux

    balmer_ebv: float | None = None
    if "Halpha" in flux_by_line and "Hbeta" in flux_by_line:
        f_ha = flux_by_line["Halpha"]
        f_hb = flux_by_line["Hbeta"]
        if f_ha > 0 and f_hb > 0:
            ratio = f_ha / f_hb
            ebv = (2.5 / CCM89_DELTA_K_HB_HA) * math.log10(ratio / BALMER_INTRINSIC_RATIO)
            balmer_ebv = _round_or_none(max(0.0, ebv), 3)

    return detected, balmer_ebv


def compute_spectral_diagnostics(
    lam_obs: np.ndarray,
    flux_obs: np.ndarray,
    redshift: float,
    sn_type: str | None = None,
    host_flux_obs: np.ndarray | None = None,
    flux_err_obs: np.ndarray | None = None,
    mask_telluric: bool = True,
) -> dict[str, Any]:
    """Compute the full ``spectral_diagnostics`` payload for an NGSF fit.

    Parameters
    ----------
    lam_obs : array-like
        Observed-frame wavelengths in Angstroms (sorted ascending).
    flux_obs : array-like
        Unmasked observed-frame flux array (original flux units if available).
    redshift : float
        Redshift used for the rest-frame transformation (e.g., NGSF best-fit z).
    sn_type : str or None
        Classified SN type/subtype string from NGSF (e.g. ``'Ic-BL'``,
        ``'Ia-norm/2009Y/...'``). Guides the diagnostic absorption line list.
    host_flux_obs : array-like or None
        Best-fit host-galaxy model evaluated on ``lam_obs`` in the same flux
        units as ``flux_obs``. Subtracted before continuum and P-Cygni fitting.
    flux_err_obs : array-like or None
        Optional 1-sigma flux uncertainties on ``lam_obs``. Estimated via
        Savitzky-Golay + rolling MAD when omitted.
    mask_telluric : bool
        If True (default), blank Earth atmospheric absorption bands before
        continuum and broad absorption-line fitting.

    Returns
    -------
    dict
        JSON-serializable ``spectral_diagnostics`` dictionary matching the
        SkyPortal / Valency / BOOM contract.
    """
    lam = np.asarray(lam_obs, dtype=float)
    flux = np.asarray(flux_obs, dtype=float)
    z = float(redshift)
    one_plus_z = 1.0 + z

    # Ensure ascending wavelength order and finite coordinates.
    order = np.argsort(lam)
    lam = lam[order]
    flux = flux[order]
    host = None if host_flux_obs is None else np.asarray(host_flux_obs, dtype=float)[order]
    err_in = None if flux_err_obs is None else np.asarray(flux_err_obs, dtype=float)[order]

    err = estimate_flux_error(lam, flux) if err_in is None else err_in.copy()

    # 1. Narrow host emission lines on the unmasked observed spectrum.
    host_lines, balmer_ebv = measure_host_emission_lines(
        lam_obs=lam,
        flux_obs=flux,
        redshift=z,
        flux_err=err,
    )

    # 2. Host-galaxy subtraction for supernova continuum and broad lines.
    sn_flux_obs, host_subtracted = subtract_host_spectrum(lam, flux, host)

    # Mask telluric bands and any detected narrow host emission lines so they
    # cannot contaminate the broad SN continuum or P-Cygni profiles.
    clean_flux_obs = sn_flux_obs.copy()
    if mask_telluric:
        clean_flux_obs[telluric_mask(lam)] = np.nan
    for hline in host_lines:
        obs_c = hline.get("obs_wavelength_a")
        fwhm_v = hline.get("fwhm_km_s") or 300.0
        if obs_c is not None:
            half_w = max(1.5 * obs_c * (fwhm_v / C_KM_S), 10.0 * one_plus_z)
            clean_flux_obs[np.abs(lam - obs_c) <= half_w] = np.nan

    # Transform to rest frame: F_lambda,rest = F_lambda,obs * (1 + z).
    lam_rest = lam / one_plus_z
    flux_rest = clean_flux_obs * one_plus_z
    err_rest = err * one_plus_z

    # 3. Rest-frame continuum decomposition.
    continuum, continuum_curve = _fit_continuum_with_curve(
        lam_rest=lam_rest, flux_rest=flux_rest, flux_err=err_rest
    )

    # 4. P-Cygni and broad absorption-line kinematics.
    absorption_lines = measure_absorption_lines(
        lam_rest=lam_rest,
        flux_rest=flux_rest,
        redshift=z,
        sn_type=sn_type,
        flux_err=err_rest,
        continuum_flux_rest=continuum_curve,
    )

    # Headline summary values for SkyPortal/BOOM annotations.
    v_phot_km_s = None
    v_phot_err_km_s = None
    v_phot_line = None
    if absorption_lines:
        # Lines are already ordered by photospheric priority for the SN family.
        lead = absorption_lines[0]
        v_phot_km_s = lead["velocity_km_s"]
        v_phot_err_km_s = lead["velocity_err_km_s"]
        v_phot_line = lead["line"]

    summary = {
        "v_phot_km_s": v_phot_km_s,
        "v_phot_err_km_s": v_phot_err_km_s,
        "v_phot_line": v_phot_line,
        "continuum_model": continuum["model"] if continuum else None,
        "continuum_temp_k": continuum["temperature_k"] if continuum else None,
        "powerlaw_beta_lambda": continuum["powerlaw_beta_lambda"] if continuum else None,
        "balmer_ebv_host": balmer_ebv,
    }

    return {
        "redshift_used": _round_or_none(z, 6),
        "sn_type_used": sn_type,
        "sn_family": classify_sn_family(sn_type),
        "host_subtracted": host_subtracted,
        "continuum": continuum,
        "absorption_lines": absorption_lines,
        "host_emission_lines": host_lines,
        "balmer_ebv_host": balmer_ebv,
        "summary": summary,
    }
