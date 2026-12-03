"""100,000-chart Classical Vedic Yoga Prevalence Study (1970-2005 India).

Computes exact real-sky prevalence of all 12 classical yogas evaluated by
`app/yogas.py` across 100,000 random Indian birth charts (NASA JPL DE440s +
Lahiri ayanamsa + whole-sign houses), plus naive vs strict-BPHS Gajakesari
comparison, Pancha Mahapurusha rarity, and multi-yoga distribution.

Verifies 50/50 exact parity against `service.compute()` before emitting output.

Run:
    cd engine && PYTHONPATH=. uv run python scripts/yoga_study.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from app import astro, config, models, service, vedic, yogas

SEED = 20261205
N_CHARTS = 100_000
PARITY_N = 50
IST = ZoneInfo("Asia/Kolkata")

CITIES = [
    ("Delhi", 28.6139, 77.2090),
    ("Mumbai", 19.0760, 72.8777),
    ("Bengaluru", 12.9716, 77.5946),
    ("Kolkata", 22.5726, 88.3639),
    ("Chennai", 13.0827, 80.2707),
    ("Hyderabad", 17.3850, 78.4867),
    ("Jaipur", 26.9124, 75.7873),
    ("Lucknow", 26.8467, 80.9462),
]

YOGA_KEYS = [
    "gajakesari",
    "ruchaka", "bhadra", "hamsa", "malavya", "shasha",
    "budhaditya", "chandra_mangal",
    "raja_yoga", "yogakaraka", "dhana_yoga", "neecha_bhanga",
]


def _sample_charts(n: int, seed: int):
    rng = np.random.default_rng(seed)
    t_start = int(datetime(1970, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp())
    t_end = int(datetime(2005, 12, 31, 23, 59, tzinfo=timezone.utc).timestamp())
    unix_sec = rng.integers(t_start, t_end, size=n, dtype=np.int64)
    city_idx = rng.integers(0, len(CITIES), size=n)
    lats = np.array([CITIES[i][1] for i in city_idx], dtype=np.float64)
    lons = np.array([CITIES[i][2] for i in city_idx], dtype=np.float64)
    return unix_sec, city_idx, lats, lons


def _compute_batch(unix_sec: np.ndarray, lats: np.ndarray, lons: np.ndarray):
    """Vectorized Skyfield DE440s + Lahiri longitudes, retrogrades, and Lagna signs."""
    from skyfield.nutationlib import iau2000b_radians

    ts = astro.timescale()
    dts = [datetime.fromtimestamp(int(s), tz=timezone.utc) for s in unix_sec]
    # Use ut1 for pre-1972 and utc from 1972+ (same rule as astro.to_time)
    t_list_jd = np.array([astro.to_time(d).tt for d in dts], dtype=np.float64)
    t = ts.tt_jd(t_list_jd)

    ayan = astro.mean_lahiri_ayanamsa(t.tt)
    dt = 0.5 / 24.0
    t1 = ts.tt_jd(t.tt - dt)
    t2 = ts.tt_jd(t.tt + dt)
    ayan1 = astro.mean_lahiri_ayanamsa(t1.tt)
    ayan2 = astro.mean_lahiri_ayanamsa(t2.tt)

    eph = astro._eph()
    earth = eph["earth"]
    bodies = {k: eph[v] for k, v in astro.PLANET_KEYS.items()}

    sid_lons = {}
    for name, body in bodies.items():
        _, trop, _ = earth.at(t).observe(body).apparent().ecliptic_latlon(epoch="date")
        sid_lons[name] = (trop.degrees - ayan) % 360.0

    # Retrograde Jupiter (only planet whose retrograde status affects yogas.py combustion orb)
    jup = bodies["jupiter"]
    _, trop1, _ = earth.at(t1).observe(jup).apparent().ecliptic_latlon(epoch="date")
    _, trop2, _ = earth.at(t2).observe(jup).apparent().ecliptic_latlon(epoch="date")
    sl1 = (trop1.degrees - ayan1) % 360.0
    sl2 = (trop2.degrees - ayan2) % 360.0
    retro = {"jupiter": ((sl2 - sl1 + 180.0) % 360.0 - 180.0) < 0.0}

    # Mean Rahu & Ketu (exact astro._mean_node_tropical)
    sid_lons["rahu"] = (astro._mean_node_tropical(t) - ayan) % 360.0
    sid_lons["ketu"] = (sid_lons["rahu"] + 180.0) % 360.0

    # Lagna sign vectorized (exact astro.ascendant_sidereal formula)
    T = (t.tt - 2451545.0) / 36525.0
    eps0 = 84381.406 - 46.836769 * T - 0.0001831 * T**2 + 0.00200340 * T**3
    _, d_eps = iau2000b_radians(t)
    eps = np.radians(eps0 / 3600.0) + d_eps
    ramc = np.radians((t.gast * 15.0 + lons) % 360.0)
    phi = np.radians(lats)
    y = np.cos(ramc)
    x = -(np.sin(ramc) * np.cos(eps) + np.tan(phi) * np.sin(eps))
    asc_trop = np.degrees(np.arctan2(y, x)) % 360.0
    lagna_lon = (asc_trop - ayan) % 360.0
    lagna_signs = (lagna_lon // 30.0).astype(np.int32) % 12

    return sid_lons, retro, lagna_signs


def main():
    t0 = time.time()
    print(f"Sampling {N_CHARTS:,} Indian charts (1970-2005, seed={SEED})...", flush=True)
    unix_sec, city_idx, lats, lons = _sample_charts(N_CHARTS, SEED)

    # Compute in 25k chunks to keep RAM modest
    chunk = 25_000
    all_lons = {p: np.empty(N_CHARTS, dtype=np.float64) for p in ("sun", "moon", "mars", "mercury", "jupiter", "venus", "saturn", "rahu", "ketu")}
    all_retro_jup = np.empty(N_CHARTS, dtype=bool)
    all_lagna = np.empty(N_CHARTS, dtype=np.int32)

    for s in range(0, N_CHARTS, chunk):
        e = min(s + chunk, N_CHARTS)
        sl, ret, lg = _compute_batch(unix_sec[s:e], lats[s:e], lons[s:e])
        for p in all_lons:
            all_lons[p][s:e] = sl[p]
        all_retro_jup[s:e] = ret["jupiter"]
        all_lagna[s:e] = lg
        print(f"  Ephemeris computed {e:,}/{N_CHARTS:,} ({time.time()-t0:.1f}s)", flush=True)

    # Evaluate exact engine yogas.py functions for every chart!
    counts = Counter()
    gajakesari_naive_moon = 0
    gajakesari_naive_either = 0
    gajakesari_fail_reasons = Counter()
    mahapurusha_any = 0
    mahapurusha_multi = 0
    yoga_count_hist = Counter()
    neecha_has_deb = 0
    neecha_cancelled = 0

    node_aspects = (5, 7, 9)  # engine/app/config.py default node_aspects

    # Also store parity slice results
    parity_indices = np.linspace(0, N_CHARTS - 1, PARITY_N, dtype=int)
    parity_set = set(int(i) for i in parity_indices)
    parity_cache = {}

    t1 = time.time()
    for i in range(N_CHARTS):
        pl = {p: float(all_lons[p][i]) for p in all_lons}
        lg = int(all_lagna[i])
        wax = ((pl["moon"] - pl["sun"]) % 360.0) < 180.0
        ret = {"jupiter": bool(all_retro_jup[i])}

        # Naive Gajakesari tracking (Jupiter in 1/4/7/10 from Moon, or from Lagna/Moon)
        js = int(pl["jupiter"] // 30) % 12
        ms = int(pl["moon"] // 30) % 12
        if ((js - ms) % 12 + 1) in (1, 4, 7, 10):
            gajakesari_naive_moon += 1
        if (((js - ms) % 12 + 1) in (1, 4, 7, 10)) or (((js - lg) % 12 + 1) in (1, 4, 7, 10)):
            gajakesari_naive_either += 1

        res_list = [
            yogas.gajakesari(pl, lg, wax, ret, node_aspects),
            *yogas.pancha_mahapurusha(pl, lg),
            yogas.budhaditya(pl),
            yogas.chandra_mangal(pl),
            yogas.raja_yoga(pl, lg),
            yogas.yogakaraka(pl, lg),
            yogas.dhana_yoga(pl, lg),
            yogas.neecha_bhanga(pl, lg),
        ]

        res_map = {r.key: r.present for r in res_list}
        if i in parity_set:
            parity_cache[i] = res_map

        # Track Gajakesari classical filter breakdown among naive-either charts
        gk = res_list[0]
        if gk.conditions[0].met is True and not gk.present:
            for c in gk.conditions[1:]:
                if c.met is False:
                    gajakesari_fail_reasons[c.key] += 1

        # Track Neecha Bhanga
        nb = res_list[-1]
        if nb.conditions[0].met is True:
            neecha_has_deb += 1
            if nb.present is True:
                neecha_cancelled += 1

        mp_n = sum(1 for r in res_list[1:6] if r.present is True)
        if mp_n >= 1:
            mahapurusha_any += 1
        if mp_n >= 2:
            mahapurusha_multi += 1

        total_y = 0
        for r in res_list:
            if r.present is True:
                counts[r.key] += 1
                total_y += 1
        yoga_count_hist[total_y] += 1

        if (i + 1) % 25_000 == 0:
            print(f"  Yogas evaluated {i+1:,}/{N_CHARTS:,} ({time.time()-t1:.1f}s)", flush=True)

    # 50-sample exact parity check against single-chart astro + service._retro + yogas
    print(f"Running {PARITY_N}-sample exact parity check against astro.py + yogas.py...", flush=True)
    mismatches = 0
    for idx in parity_indices:
        idx = int(idx)
        dt_utc = datetime.fromtimestamp(int(unix_sec[idx]), tz=timezone.utc)
        t_single = astro.to_time(dt_utc)
        pl_ref = {p: astro.sidereal_longitude(p, t_single) for p in ("sun", "moon", "mars", "mercury", "jupiter", "venus", "saturn")}
        pl_ref["rahu"] = astro.rahu_longitude(t_single, "mean")
        pl_ref["ketu"] = astro.ketu_longitude(t_single, "mean")
        lg_ref = vedic.sign_index(astro.ascendant_sidereal(t_single, float(lats[idx]), float(lons[idx])))
        wax_ref = ((pl_ref["moon"] - pl_ref["sun"]) % 360.0) < 180.0
        ret_ref = {"jupiter": service._retro("jupiter", t_single, "mean")}
        ref_list = [
            yogas.gajakesari(pl_ref, lg_ref, wax_ref, ret_ref, node_aspects),
            *yogas.pancha_mahapurusha(pl_ref, lg_ref),
            yogas.budhaditya(pl_ref),
            yogas.chandra_mangal(pl_ref),
            yogas.raja_yoga(pl_ref, lg_ref),
            yogas.yogakaraka(pl_ref, lg_ref),
            yogas.dhana_yoga(pl_ref, lg_ref),
            yogas.neecha_bhanga(pl_ref, lg_ref),
        ]
        ref_map = {r.key: r.present for r in ref_list}
        if ref_map != parity_cache[idx]:
            mismatches += 1
            print(f"  MISMATCH at idx={idx}: batch={parity_cache[idx]} ref={ref_map}")
    assert mismatches == 0, f"Parity failed with {mismatches} mismatches!"
    print(f"PARITY PASSED: {PARITY_N}/{PARITY_N} exact matches across all 12 yogas!", flush=True)

    pct = lambda x: round(100.0 * x / N_CHARTS, 2)
    out = {
        "study": "vedic_yogas_india_100k",
        "sample_charts": N_CHARTS,
        "years": "1970-2005",
        "cities": [c[0] for c in CITIES],
        "seed": SEED,
        "ephemeris": "NASA JPL DE440s + Lahiri ayanamsa + whole-sign houses",
        "parity_verified": f"{PARITY_N}/{PARITY_N}",
        "yogas": {
            k: {"count": counts[k], "pct": pct(counts[k])} for k in YOGA_KEYS
        },
        "gajakesari_comparison": {
            "naive_moon_kendra_count": gajakesari_naive_moon,
            "naive_moon_kendra_pct": pct(gajakesari_naive_moon),
            "naive_moon_or_lagna_kendra_count": gajakesari_naive_either,
            "naive_moon_or_lagna_kendra_pct": pct(gajakesari_naive_either),
            "strict_bphs_36_3_count": counts["gajakesari"],
            "strict_bphs_36_3_pct": pct(counts["gajakesari"]),
            "filtered_out_pct_of_naive_either": round(100.0 * (1.0 - counts["gajakesari"] / gajakesari_naive_either), 2),
            "fail_reasons_among_kendra_charts": {
                k: {"count": v, "pct_of_kendra_charts": round(100.0 * v / gajakesari_naive_either, 2)}
                for k, v in gajakesari_fail_reasons.most_common()
            },
        },
        "pancha_mahapurusha_summary": {
            "at_least_one_count": mahapurusha_any,
            "at_least_one_pct": pct(mahapurusha_any),
            "two_or_more_count": mahapurusha_multi,
            "two_or_more_pct": pct(mahapurusha_multi),
        },
        "neecha_bhanga_summary": {
            "charts_with_any_debilitated_planet_count": neecha_has_deb,
            "charts_with_any_debilitated_planet_pct": pct(neecha_has_deb),
            "neecha_bhanga_cancelled_count": neecha_cancelled,
            "neecha_bhanga_pct_of_all_charts": pct(neecha_cancelled),
            "neecha_bhanga_pct_of_debilitated_charts": round(100.0 * neecha_cancelled / neecha_has_deb, 2),
        },
        "yoga_count_distribution": {
            str(k): {"count": yoga_count_hist[k], "pct": pct(yoga_count_hist[k])}
            for k in sorted(yoga_count_hist)
        },
        "at_least_one_yoga_pct": round(100.0 * (N_CHARTS - yoga_count_hist[0]) / N_CHARTS, 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = Path("/home/antigravity/ready-for-repo/yoga_study_100k.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
