"""100,000-pair Ashtakoota Kundli Milan & Manglik dosha-samya study across Indian births (1970-2005).

Uses the exact same JPL DE440s ephemeris, Lahiri (Chitrapaksha) ayanamsa, Meeus ascendant formula,
whole-sign houses, Ashtakoota tables (Muhurta Chintamani), Nadi/Bhakoot classical cancellations
(Jyotirnibandha, Muhurta Chintamani), and Manglik cancellation rules (Jataka Parijata, Muhurta
Chintamani, Garga) as `engine/app/astro.py`, `engine/app/manglik.py`, and `engine/app/reports/milan.py`.
Cross-checks 50 sampled pairs directly against `service.compute()` + `milan.match()` for 100% parity.

Usage (from engine/): PYTHONPATH=. uv run python scripts/milan_study.py
"""
from __future__ import annotations

import json
import time as _t
from datetime import date, datetime, time, timedelta, timezone

import numpy as np
from skyfield.nutationlib import iau2000b_radians

from app import astro, places, service, vedic
from app.config import DEFAULT
from app.models import BirthInput
from app.reports import milan

N_PAIRS = 100_000
SEED = 20261204
CITIES = ("Delhi", "Mumbai", "Kolkata", "Chennai", "Lucknow", "Jaipur", "Patna", "Ahmedabad")
START_DATE = date(1970, 1, 1)
SPAN_DAYS = (date(2005, 12, 31) - START_DATE).days + 1  # 36 full years (1970-2005)

# Vectorized lookup tables built directly from app.vedic and app.reports.milan so there is one source of truth.
SIGN_VARNA_RANK = np.array([milan.VARNA_RANK[vedic.VARNA[s]] for s in vedic.SIGNS], dtype=np.int8)
VASHYA_NAMES = ["chatushpad", "manav", "jalchar", "vanchar", "keet"]
VASHYA_IDX = {name: i for i, name in enumerate(VASHYA_NAMES)}
VASHYA_MAT = np.array(
    [[milan.VASHYA[g][b] for b in VASHYA_NAMES] for g in VASHYA_NAMES],
    dtype=np.float64,
)

NAK_YONI_IDX = np.array([milan.YONIS.index(vedic.YONI[n]) for n in vedic.NAKSHATRAS], dtype=np.int8)
YONI_MAT = np.array(
    [[milan.YONI[(a, b)] for b in milan.YONIS] for a in milan.YONIS],
    dtype=np.float64,
)

LORDS = ["sun", "moon", "mars", "mercury", "jupiter", "venus", "saturn"]
LORD_IDX = {p: i for i, p in enumerate(LORDS)}
SIGN_LORD_IDX = np.array([LORD_IDX[vedic.SIGN_LORDS[s]] for s in vedic.SIGNS], dtype=np.int8)
MAITRI_MAT = np.array(
    [
        [
            milan.MAITRI[tuple(sorted((milan._relation(g, b), milan._relation(b, g))))]
            for b in LORDS
        ]
        for g in LORDS
    ],
    dtype=np.float64,
)
MUTUAL_FRIENDS_MAT = np.array(
    [
        [milan._relation(g, b) == milan._relation(b, g) == "friend" and g != b for b in LORDS]
        for g in LORDS
    ],
    dtype=bool,
)

GANA_NAMES = ["deva", "manushya", "rakshasa"]
GANA_IDX = {name: i for i, name in enumerate(GANA_NAMES)}
NAK_GANA_IDX = np.array([GANA_IDX[vedic.GANA[n]] for n in vedic.NAKSHATRAS], dtype=np.int8)
GANA_MAT = np.array(
    [[milan.GANA[g][b] for b in GANA_NAMES] for g in GANA_NAMES],
    dtype=np.float64,
)

NADI_NAMES = ["adi", "madhya", "antya"]
NADI_IDX = {name: i for i, name in enumerate(NADI_NAMES)}
NAK_NADI_IDX = np.array([NADI_IDX[vedic.NADI[n]] for n in vedic.NAKSHATRAS], dtype=np.int8)


def _vashya_idx_vec(moon_lon: np.ndarray) -> np.ndarray:
    """Vectorized mirror of vedic.vashya(lon)."""
    s = (moon_lon // 30.0).astype(np.int8) % 12
    d = moon_lon % 30.0
    base = np.array([
        VASHYA_IDX["chatushpad"],  # aries
        VASHYA_IDX["chatushpad"],  # taurus
        VASHYA_IDX["manav"],       # gemini
        VASHYA_IDX["jalchar"],     # cancer
        VASHYA_IDX["vanchar"],     # leo
        VASHYA_IDX["manav"],       # virgo
        VASHYA_IDX["manav"],       # libra
        VASHYA_IDX["keet"],        # scorpio
        VASHYA_IDX["manav"],       # sagittarius (<15)
        VASHYA_IDX["chatushpad"],  # capricorn (<15)
        VASHYA_IDX["manav"],       # aquarius
        VASHYA_IDX["jalchar"],     # pisces
    ], dtype=np.int8)
    out = base[s]
    out[(s == 8) & (d >= 15.0)] = VASHYA_IDX["chatushpad"]
    out[(s == 9) & (d >= 15.0)] = VASHYA_IDX["jalchar"]
    return out


def _compute_charts(
    day_offsets: np.ndarray,
    minutes: np.ndarray,
    city_idx: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute sidereal Moon, Mars, Jupiter, and Lagna longitudes matching app.astro."""
    n = len(day_offsets)
    base_utc = datetime(START_DATE.year, START_DATE.month, START_DATE.day, 0, 0, tzinfo=timezone.utc) - timedelta(hours=5, minutes=30)
    total_mins = day_offsets.astype(np.int64) * 1440 + minutes.astype(np.int64)
    dts = [base_utc + timedelta(minutes=int(m)) for m in total_mins]
    years = np.array([d.year for d in dts])
    months = np.array([d.month for d in dts])
    days = np.array([d.day for d in dts])
    hours = np.array([d.hour for d in dts])
    mins = np.array([d.minute for d in dts])

    ts = astro.timescale()
    eph = astro._eph()
    earth = eph["earth"]

    moon_lon = np.empty(n)
    mars_lon = np.empty(n)
    jup_lon = np.empty(n)
    asc_lon = np.empty(n)

    pre = years < 1972
    post = ~pre
    for mask, is_ut1 in ((pre, True), (post, False)):
        if not np.any(mask):
            continue
        t = (
            ts.ut1(years[mask], months[mask], days[mask], hours[mask], mins[mask], 0.0)
            if is_ut1
            else ts.utc(years[mask], months[mask], days[mask], hours[mask], mins[mask], 0.0)
        )
        ay = astro.mean_lahiri_ayanamsa(t.tt)
        for key, target in (("moon", moon_lon), ("mars", mars_lon), ("jupiter", jup_lon)):
            _, lon, _ = earth.at(t).observe(eph[astro.PLANET_KEYS[key]]).apparent().ecliptic_latlon(epoch="date")
            target[mask] = (lon.degrees - ay) % 360.0

        ramc = np.radians((t.gast * 15.0 + lons[city_idx[mask]]) % 360.0)
        T = (t.tt - 2451545.0) / 36525.0
        eps0 = 84381.406 - 46.836769 * T - 0.0001831 * T**2 + 0.00200340 * T**3
        _, d_eps = iau2000b_radians(t)
        eps = np.radians(eps0 / 3600.0) + d_eps
        phi = np.radians(lats[city_idx[mask]])
        y = np.cos(ramc)
        x = -(np.sin(ramc) * np.cos(eps) + np.tan(phi) * np.sin(eps))
        asc_trop = np.degrees(np.arctan2(y, x)) % 360.0
        asc_lon[mask] = (asc_trop - ay) % 360.0

    return {"moon": moon_lon, "mars": mars_lon, "jupiter": jup_lon, "asc": asc_lon}


def _manglik_vec(ch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    lagna_s = (ch["asc"] // 30).astype(int) % 12
    moon_s = (ch["moon"] // 30).astype(int) % 12
    mars_s = (ch["mars"] // 30).astype(int) % 12
    jup_s = (ch["jupiter"] // 30).astype(int) % 12

    mh = np.array(DEFAULT.manglik_houses)
    m_lagna = np.isin((mars_s - lagna_s) % 12 + 1, mh)
    m_moon = np.isin((mars_s - moon_s) % 12 + 1, mh)
    raw = m_lagna | m_moon

    own_sign = np.isin(mars_s, [0, 7])
    exalted = mars_s == 9
    debilitated = mars_s == 3
    rel_jup = (mars_s - jup_s) % 12 + 1
    jup_conj = rel_jup == 1
    jup_asp = np.isin(rel_jup, [5, 7, 9])

    cancelled = raw & (own_sign | exalted | debilitated | jup_conj | jup_asp)
    stays = raw & (~cancelled)
    return {"raw": raw, "cancelled": cancelled, "stays": stays}


def main() -> None:
    t0 = _t.time()
    rng = np.random.default_rng(SEED)
    city_objs = [places.search(c, 1)[0] for c in CITIES]
    lats = np.array([c.lat for c in city_objs])
    lons = np.array([c.lon for c in city_objs])

    g_days = rng.integers(0, SPAN_DAYS, size=N_PAIRS)
    g_mins = rng.integers(0, 24 * 60, size=N_PAIRS)
    g_city = rng.integers(0, len(city_objs), size=N_PAIRS)

    b_days = rng.integers(0, SPAN_DAYS, size=N_PAIRS)
    b_mins = rng.integers(0, 24 * 60, size=N_PAIRS)
    b_city = rng.integers(0, len(city_objs), size=N_PAIRS)

    g_ch = _compute_charts(g_days, g_mins, g_city, lats, lons)
    b_ch = _compute_charts(b_days, b_mins, b_city, lats, lons)

    g_rashi = (g_ch["moon"] // 30.0).astype(np.int8) % 12
    b_rashi = (b_ch["moon"] // 30.0).astype(np.int8) % 12
    g_nak = (g_ch["moon"] // vedic.NAKSHATRA_SPAN).astype(np.int8) % 27
    b_nak = (b_ch["moon"] // vedic.NAKSHATRA_SPAN).astype(np.int8) % 27

    # 8 Kootas (exact mirror of app.reports.milan.KOOTAS)
    varna = (SIGN_VARNA_RANK[g_rashi] >= SIGN_VARNA_RANK[b_rashi]).astype(np.float64)
    vashya = VASHYA_MAT[_vashya_idx_vec(g_ch["moon"]), _vashya_idx_vec(b_ch["moon"])]
    tara_bg = (((g_nak - b_nak) % 27 + 1) % 9)
    tara_gb = (((b_nak - g_nak) % 27 + 1) % 9)
    tara = 1.5 * (~np.isin(tara_bg, [3, 5, 7])) + 1.5 * (~np.isin(tara_gb, [3, 5, 7]))
    yoni = YONI_MAT[NAK_YONI_IDX[g_nak], NAK_YONI_IDX[b_nak]]
    g_lord = SIGN_LORD_IDX[g_rashi]
    b_lord = SIGN_LORD_IDX[b_rashi]
    graha_maitri = MAITRI_MAT[g_lord, b_lord]
    gana = GANA_MAT[NAK_GANA_IDX[g_nak], NAK_GANA_IDX[b_nak]]

    bhakoot_dist = (g_rashi - b_rashi) % 12 + 1
    bhakoot_2_12 = np.isin(bhakoot_dist, [2, 12])
    bhakoot_5_9 = np.isin(bhakoot_dist, [5, 9])
    bhakoot_6_8 = np.isin(bhakoot_dist, [6, 8])
    bhakoot_dosha = np.isin(bhakoot_dist, list(milan.BHAKOOT_DOSHA_DISTANCES))
    bhakoot = np.where(bhakoot_dosha, 0.0, 7.0)

    nadi_dosha = NAK_NADI_IDX[g_nak] == NAK_NADI_IDX[b_nak]
    nadi = np.where(nadi_dosha, 0.0, 8.0)

    total = varna + vashya + tara + yoni + graha_maitri + gana + bhakoot + nadi

    # Classical Nadi cancellations (exact mirror of milan._doshas, Jyotirnibandha)
    nadi_cancel_same_rashi = nadi_dosha & (g_rashi == b_rashi) & (g_nak != b_nak)
    nadi_cancel_same_nak = nadi_dosha & (g_nak == b_nak) & (g_rashi != b_rashi)
    nadi_cancelled = nadi_cancel_same_rashi | nadi_cancel_same_nak
    nadi_stays = nadi_dosha & (~nadi_cancelled)

    # Classical Bhakoot cancellations (exact mirror of milan._doshas, Muhurta Chintamani)
    bhakoot_cancel_same_lord = bhakoot_dosha & (g_lord == b_lord)
    bhakoot_cancel_friends = bhakoot_dosha & MUTUAL_FRIENDS_MAT[g_lord, b_lord]
    bhakoot_cancelled = bhakoot_cancel_same_lord | bhakoot_cancel_friends
    bhakoot_stays = bhakoot_dosha & (~bhakoot_cancelled)

    # Manglik & dosha-samya (exact mirror of app.manglik + milan._balanced)
    mg_g = _manglik_vec(g_ch)
    mg_b = _manglik_vec(b_ch)
    both_non_manglik = (~mg_g["stays"]) & (~mg_b["stays"])
    both_manglik = mg_g["stays"] & mg_b["stays"]
    manglik_balanced = both_non_manglik | both_manglik
    manglik_balanced_raw = mg_g["raw"] == mg_b["raw"]

    # 50-sample parity check directly against service.compute() + milan.match()
    sample_indices = rng.integers(0, N_PAIRS, size=50)
    for idx in sample_indices:
        g_dt = datetime.combine(START_DATE + timedelta(days=int(g_days[idx])), time(int(g_mins[idx] // 60), int(g_mins[idx] % 60)))
        b_dt = datetime.combine(START_DATE + timedelta(days=int(b_days[idx])), time(int(b_mins[idx] // 60), int(b_mins[idx] % 60)))
        kg = service.compute(BirthInput(date=g_dt.date(), time=g_dt.time(), time_confidence="exact", place_id=city_objs[int(g_city[idx])].id))
        kb = service.compute(BirthInput(date=b_dt.date(), time=b_dt.time(), time_confidence="exact", place_id=city_objs[int(b_city[idx])].id))
        res = milan.match(kg, kb)
        assert res.teaser is not None and res.full is not None
        by_k = {s.key: s.points for s in res.full.kootas}
        expected_k = {
            "varna": float(varna[idx]), "vashya": float(vashya[idx]), "tara": float(tara[idx]),
            "yoni": float(yoni[idx]), "graha_maitri": float(graha_maitri[idx]), "gana": float(gana[idx]),
            "bhakoot": float(bhakoot[idx]), "nadi": float(nadi[idx]),
        }
        assert by_k == expected_k, f"Koota mismatch at idx={idx}: engine={by_k} vec={expected_k}"
        assert res.teaser.total == float(total[idx]), f"Total mismatch at idx={idx}: engine={res.teaser.total} vec={total[idx]}"

        d_nadi = next(d for d in res.full.doshas if d.key == "nadi")
        d_bhak = next(d for d in res.full.doshas if d.key == "bhakoot")
        assert d_nadi.present == bool(nadi_dosha[idx]), f"Nadi present mismatch at idx={idx}"
        assert (bool(d_nadi.cancelled) if d_nadi.present else False) == bool(nadi_cancelled[idx]), f"Nadi cancel mismatch at idx={idx}"
        assert d_bhak.present == bool(bhakoot_dosha[idx]), f"Bhakoot present mismatch at idx={idx}"
        assert (bool(d_bhak.cancelled) if d_bhak.present else False) == bool(bhakoot_cancelled[idx]), f"Bhakoot cancel mismatch at idx={idx}"

        exp_g = "not_manglik" if not mg_g["raw"][idx] else "cancelled" if mg_g["cancelled"][idx] else "manglik"
        exp_b = "not_manglik" if not mg_b["raw"][idx] else "cancelled" if mg_b["cancelled"][idx] else "manglik"
        assert kg.manglik.status == exp_g, f"Groom Manglik mismatch at idx={idx}"
        assert kb.manglik.status == exp_b, f"Bride Manglik mismatch at idx={idx}"
        assert res.full.manglik_balanced == bool(mg_g["raw"][idx] and mg_b["raw"][idx]), f"Dosha-samya mismatch at idx={idx}"

    def pct(arr: np.ndarray) -> float:
        return round(100.0 * float(np.mean(arr)), 2)

    pass_18 = total >= 18.0
    pass_25 = total >= 25.0
    n_nadi_raw = int(np.sum(nadi_dosha))
    n_bhak_raw = int(np.sum(bhakoot_dosha))

    out = {
        "sample_pairs": N_PAIRS,
        "charts_sampled": N_PAIRS * 2,
        "years": "1970-2005",
        "cities": list(CITIES),
        "seed": SEED,
        "verified_against_engine_milan_match": 50,
        "elapsed_seconds": round(_t.time() - t0, 2),
        "guna_score": {
            "mean": round(float(np.mean(total)), 2),
            "median": round(float(np.median(total)), 1),
            "std": round(float(np.std(total)), 2),
            "min": round(float(np.min(total)), 1),
            "max": round(float(np.max(total)), 1),
            "p10": round(float(np.percentile(total, 10)), 1),
            "p25": round(float(np.percentile(total, 25)), 1),
            "p75": round(float(np.percentile(total, 75)), 1),
            "p90": round(float(np.percentile(total, 90)), 1),
            "buckets_pct": {
                "lt_18": pct(total < 18.0),
                "18_to_24_5": pct((total >= 18.0) & (total <= 24.5)),
                "25_to_32_5": pct((total >= 25.0) & (total <= 32.5)),
                "33_to_36": pct(total >= 33.0),
            },
            "buckets_count": {
                "lt_18": int(np.sum(total < 18.0)),
                "18_to_24_5": int(np.sum((total >= 18.0) & (total <= 24.5))),
                "25_to_32_5": int(np.sum((total >= 25.0) & (total <= 32.5))),
                "33_to_36": int(np.sum(total >= 33.0)),
            },
            "pass_18_plus_pct": pct(pass_18),
            "pass_25_plus_pct": pct(pass_25),
            "exact_36_count": int(np.sum(total == 36.0)),
            "exact_36_pct": round(100.0 * float(np.mean(total == 36.0)), 4),
        },
        "koota_averages": {
            name: {
                "max": mx,
                "mean": round(float(np.mean(arr)), 2),
                "full_pct": pct(arr == mx),
                "zero_pct": pct(arr == 0.0),
            }
            for name, mx, arr in (
                ("varna", 1.0, varna),
                ("vashya", 2.0, vashya),
                ("tara", 3.0, tara),
                ("yoni", 4.0, yoni),
                ("graha_maitri", 5.0, graha_maitri),
                ("gana", 6.0, gana),
                ("bhakoot", 7.0, bhakoot),
                ("nadi", 8.0, nadi),
            )
        },
        "nadi_dosha": {
            "raw_count": n_nadi_raw,
            "raw_pct": pct(nadi_dosha),
            "cancelled_count": int(np.sum(nadi_cancelled)),
            "cancelled_of_raw_pct": round(100.0 * float(np.sum(nadi_cancelled)) / n_nadi_raw, 2),
            "cancelled_of_all_pairs_pct": pct(nadi_cancelled),
            "stays_nadi_dosha_pct": pct(nadi_stays),
            "rule_same_rashi_diff_nak_of_raw_pct": round(100.0 * float(np.sum(nadi_cancel_same_rashi)) / n_nadi_raw, 2),
            "rule_same_nak_diff_rashi_of_raw_pct": round(100.0 * float(np.sum(nadi_cancel_same_nak)) / n_nadi_raw, 2),
        },
        "bhakoot_dosha": {
            "raw_count": n_bhak_raw,
            "raw_pct": pct(bhakoot_dosha),
            "type_2_12_pct": pct(bhakoot_2_12),
            "type_5_9_pct": pct(bhakoot_5_9),
            "type_6_8_pct": pct(bhakoot_6_8),
            "cancelled_count": int(np.sum(bhakoot_cancelled)),
            "cancelled_of_raw_pct": round(100.0 * float(np.sum(bhakoot_cancelled)) / n_bhak_raw, 2),
            "cancelled_of_all_pairs_pct": pct(bhakoot_cancelled),
            "stays_bhakoot_dosha_pct": pct(bhakoot_stays),
            "rule_same_rashi_lord_of_raw_pct": round(100.0 * float(np.sum(bhakoot_cancel_same_lord)) / n_bhak_raw, 2),
            "rule_rashi_lords_friends_of_raw_pct": round(100.0 * float(np.sum(bhakoot_cancel_friends)) / n_bhak_raw, 2),
        },
        "manglik_and_combined": {
            "individual_raw_manglik_pct": pct(np.concatenate([mg_g["raw"], mg_b["raw"]])),
            "individual_stays_manglik_pct": pct(np.concatenate([mg_g["stays"], mg_b["stays"]])),
            "pair_both_non_manglik_pct": pct(both_non_manglik),
            "pair_both_manglik_dosha_samya_pct": pct(both_manglik),
            "pair_manglik_balanced_pct": pct(manglik_balanced),
            "pass_18_and_manglik_balanced_pct": pct(pass_18 & manglik_balanced),
            "pass_25_and_manglik_balanced_pct": pct(pass_25 & manglik_balanced),
            "pass_18_and_manglik_balanced_and_no_nadi_dosha_pct": pct(pass_18 & manglik_balanced & (~nadi_stays)),
            "pass_18_and_manglik_balanced_and_no_nadi_or_bhakoot_pct": pct(
                pass_18 & manglik_balanced & (~nadi_stays) & (~bhakoot_stays)
            ),
            "pass_18_and_raw_manglik_balanced_no_raw_doshas_pct": pct(
                pass_18 & manglik_balanced_raw & (~nadi_dosha) & (~bhakoot_dosha)
            ),
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
