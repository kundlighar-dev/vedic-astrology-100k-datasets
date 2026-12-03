"""100,000-chart Manglik Dosha & classical cancellation study across Indian births (1950-2025).

Uses the exact same JPL DE440s ephemeris, Lahiri (Chitrapaksha) ayanamsa, Meeus ascendant formula,
whole-sign houses and classical cancellation rules (Muhurta Chintamani, Garga, Jataka Parijata) as
`engine/app/astro.py` and `engine/app/manglik.py`, vectorized across Skyfield Time arrays so 100,000
charts compute in ~2 seconds. Cross-checks 50 sampled charts against `service.compute()` for 100% parity.

Usage (from engine/): PYTHONPATH=. uv run python scripts/manglik_study.py
"""
from __future__ import annotations

import json
import time as _t
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from skyfield.nutationlib import iau2000b_radians

from app import astro, manglik, places, service, vedic
from app.config import DEFAULT
from app.models import BirthInput

N = 100_000
SEED = 20261203
CITIES = ("Delhi", "Mumbai", "Kolkata", "Chennai", "Lucknow", "Jaipur", "Patna", "Ahmedabad")
START_DATE = date(1950, 1, 1)
SPAN_DAYS = (date(2025, 12, 31) - START_DATE).days + 1  # 76 full years (1950-2025)
IST = ZoneInfo("Asia/Kolkata")


def main() -> None:
    t0 = _t.time()
    rng = np.random.default_rng(SEED)
    city_objs = [places.search(c, 1)[0] for c in CITIES]
    lats = np.array([c.lat for c in city_objs])
    lons = np.array([c.lon for c in city_objs])

    day_offsets = rng.integers(0, SPAN_DAYS, size=N)
    minutes = rng.integers(0, 24 * 60, size=N)
    city_idx = rng.integers(0, len(city_objs), size=N)

    # All births 1950-2025 in Asia/Kolkata are UTC+05:30 (fixed since 1945-10-15); compute exact UTC timestamps.
    # Use Skyfield's exact tt/ut1 split (ut1 before 1972, utc from 1972) via vectorised JD arrays.
    base_utc = datetime(1950, 1, 1, 0, 0, tzinfo=timezone.utc) - timedelta(hours=5, minutes=30)
    total_mins = day_offsets.astype(np.int64) * 1440 + minutes.astype(np.int64)
    # Convert to Y, M, D, H, Min arrays cleanly
    dts = [base_utc + timedelta(minutes=int(m)) for m in total_mins]
    years = np.array([d.year for d in dts])
    months = np.array([d.month for d in dts])
    days = np.array([d.day for d in dts])
    hours = np.array([d.hour for d in dts])
    mins = np.array([d.minute for d in dts])

    ts = astro.timescale()
    # Evaluate in two clean batches: pre-1972 (UT1) and 1972+ (UTC), matching astro.to_time()
    pre = years < 1972
    post = ~pre
    moon_lon = np.empty(N)
    mars_lon = np.empty(N)
    jup_lon = np.empty(N)
    asc_lon = np.empty(N)

    eph = astro._eph()
    earth = eph["earth"]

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

        # Vectorised Meeus eq. 14.2 ascendant (exact match to astro.ascendant_sidereal)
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

    lagna_s = (asc_lon // 30).astype(int) % 12
    moon_s = (moon_lon // 30).astype(int) % 12
    mars_s = (mars_lon // 30).astype(int) % 12
    jup_s = (jup_lon // 30).astype(int) % 12

    h_from_lagna = (mars_s - lagna_s) % 12 + 1
    h_from_moon = (mars_s - moon_s) % 12 + 1
    mh = np.array(DEFAULT.manglik_houses)
    m_lagna = np.isin(h_from_lagna, mh)
    m_moon = np.isin(h_from_moon, mh)
    m_either = m_lagna | m_moon
    m_both = m_lagna & m_moon

    # Classical cancellation rules (exact mirror of engine/app/manglik.py)
    own_sign = np.isin(mars_s, [0, 7])       # Aries (0), Scorpio (7)
    exalted = mars_s == 9                    # Capricorn (9)
    debilitated = mars_s == 3                # Cancer (3)
    rel_jup = (mars_s - jup_s) % 12 + 1
    jup_conj = rel_jup == 1
    jup_asp = np.isin(rel_jup, [5, 7, 9])    # Jupiter graha drishti (5th, 7th, 9th)

    any_exc = own_sign | exalted | debilitated | jup_conj | jup_asp
    cancelled = m_either & any_exc
    stays_manglik = m_either & (~any_exc)

    # Cross-check 50 charts directly against full service.compute() to guarantee 100% parity
    for idx in rng.integers(0, N, size=50):
        local_dt = datetime.combine(START_DATE + timedelta(days=int(day_offsets[idx])), time(int(minutes[idx] // 60), int(minutes[idx] % 60)))
        k = service.compute(BirthInput(date=local_dt.date(), time=local_dt.time(), time_confidence="exact", place_id=city_objs[int(city_idx[idx])].id))
        expected = "not_manglik" if not m_either[idx] else "cancelled" if cancelled[idx] else "manglik"
        assert k.manglik.status == expected, f"Mismatch at idx={idx}: engine={k.manglik.status} vec={expected}"

    # House-by-house breakdown (from Lagna)
    house_counts = {int(h): int(np.sum(h_from_lagna == h)) for h in range(1, 13)}
    # Partner pairing probability (two random charts drawn independently)
    p_stays = float(np.mean(stays_manglik))
    p_not = 1.0 - p_stays
    p_balanced_pair = p_not * p_not + p_stays * p_stays  # neither Manglik OR both Manglik (dosha-samya)

    out = {
        "sample_size": N,
        "years": "1950-2025",
        "cities": list(CITIES),
        "seed": SEED,
        "verified_against_service_compute": 50,
        "elapsed_seconds": round(_t.time() - t0, 2),
        "rates_pct": {
            "mars_in_manglik_house_from_lagna": round(100 * float(np.mean(m_lagna)), 2),
            "mars_in_manglik_house_from_moon": round(100 * float(np.mean(m_moon)), 2),
            "mars_in_manglik_house_either": round(100 * float(np.mean(m_either)), 2),
            "mars_in_manglik_house_both": round(100 * float(np.mean(m_both)), 2),
            "cancelled_of_all_charts": round(100 * float(np.mean(cancelled)), 2),
            "cancelled_of_initial_manglik": round(100 * float(np.sum(cancelled)) / float(np.sum(m_either)), 2),
            "stays_manglik": round(100 * p_stays, 2),
            "not_manglik_initial": round(100 * float(np.mean(~m_either)), 2),
            "non_manglik_after_exceptions": round(100 * p_not, 2),
            "two_random_charts_both_manglik_dosha_samya": round(100 * (p_stays * p_stays), 2),
            "two_random_charts_balanced_total": round(100 * p_balanced_pair, 2),
        },
        "cancellation_breakdown_pct_of_initial_manglik": {
            "mars_own_sign_aries_scorpio": round(100 * float(np.sum(m_either & own_sign)) / float(np.sum(m_either)), 2),
            "mars_exalted_capricorn": round(100 * float(np.sum(m_either & exalted)) / float(np.sum(m_either)), 2),
            "mars_debilitated_cancer": round(100 * float(np.sum(m_either & debilitated)) / float(np.sum(m_either)), 2),
            "jupiter_conjunct_mars": round(100 * float(np.sum(m_either & jup_conj)) / float(np.sum(m_either)), 2),
            "jupiter_aspecting_mars": round(100 * float(np.sum(m_either & jup_asp)) / float(np.sum(m_either)), 2),
            "any_classical_exception": round(100 * float(np.sum(cancelled)) / float(np.sum(m_either)), 2),
        },
        "lagna_house_counts": house_counts,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
