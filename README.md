# Vedic Astrology 100,000-Chart Empirical Datasets (NASA JPL DE440s + Lahiri)

Open, reproducible astronomical and classical Jyotish datasets computed across **100,000 uniformly sampled Indian birth charts** using Python, [Skyfield](https://rhodesmill.org/skyfield/), **NASA JPL DE440s** ephemeris, **Lahiri (Chitrapaksha) ayanamsa**, whole-sign North Indian houses, and historical IANA Indian time zones (`Asia/Kolkata`).

Published by **[KundliGhar (कुंडली घर)](https://kundlighar.com)** under the MIT License.

---

## 1. Datasets Included

| Folder | Study | Sample Size | Key Empirical Findings | Full Bilingual Analysis |
|---|---|---|---|---|
| `manglik-100k/` | **Manglik Dosha & 5 Classical Cancellations** (*Muhurta Chintamani, Garga, Jataka Parijata*) | `100,000` Indian charts (`1950–2025`, full 7 MB CSV included) | **75.17%** raw Manglik (`50.18%` Lagna, `50.05%` Moon) → **55.38%** cancelled (Jupiter aspect alone: **24.70%**) → **33.54%** remain active; **55.42%** random pairs balanced (`11.25%` *dosha-samya*) | [EN Study](https://kundlighar.com/guides/manglik-dosha-statistics-india) · [हिंदी](https://kundlighar.com/hi/guides/manglik-dosha-statistics-india) |
| `milan-100k/` | **Ashtakoota 36-Guna Kundli Milan, Nadi & Bhakoot Cancellations** (*Muhurta Chintamani, Jyotirnibandha*) | `100,000` random Indian chart pairs (`1970–2005`, 8 cities) | Mean **`20.73`**, Median **`21.0/36`**; **`69.24%`** score `18+`, **`1.40%`** hit `33–36`, **`0.06%`** hit `36/36`; Bhakoot raw **`50.16%`** → **`47.29%`** cancelled (`26.44%` active); Nadi raw **`33.38%`** → **`5.24%`** cancelled (`31.63%` active); **`37.56%`** pass `18+` & balanced Manglik | [EN Study](https://kundlighar.com/guides/kundli-milan-statistics-india) · [हिंदी](https://kundlighar.com/hi/guides/kundli-milan-statistics-india) |
| `yoga-100k/` | **12 Classical Vedic Yogas** (*BPHS 34.11, 36.3, 41.16, 75.1; Phaladeepika 7.26*) | `100,000` Indian charts | Strict *BPHS 36.3* **Gajakesari Yoga = `9.40%`** (vs `33.43%` naive Moon-kendra; `83.07%` filtered out); **`46.63%`** have a debilitated planet and **`87.81%`** of those qualify for **Neecha Bhanga Raja Yoga** (`40.94%` of all charts); Pancha Mahapurusha: Malavya `9.78%`, Hamsa `7.83%`, Ruchaka `7.66%`, Shasha `7.14%`, Bhadra `5.18%` | [EN Study](https://kundlighar.com/guides/vedic-yoga-statistics-india) · [हिंदी](https://kundlighar.com/hi/guides/vedic-yoga-statistics-india) |

---

## 2. Methodology & Verification

- **Ephemeris:** NASA JPL DE440s (`de440s.bsp`) via Skyfield (no AGPL dependencies).
- **Ayanamsa:** Sidereal Lahiri (Chitrapaksha).
- **Houses:** Whole-sign North Indian houses (`Lagna sign = 1st house`).
- **Parity Verification:** Every vectorized script cross-checks 50 sampled charts against single-chart engine outputs with **50/50 exact parity**.
- **Fixed Seeds:** Deterministic sampling for 100% reproducibility.

---

## 3. Free Zero-Ad Embeddable Calculators

Researchers, bloggers, and webmasters can embed KundliGhar's zero-ad, no-login EN + HI calculators (powered by the same DE440s + Lahiri engine) via a single `<iframe>`:
- **Nakshatra & 108 Namakshar Widget:** `https://kundlighar.com/embed/nakshatra?lang=en` (`?lang=hi`)
- **Manglik & Classical Cancellation Widget:** `https://kundlighar.com/embed/manglik?lang=en` (`?lang=hi`)
- **Shani Sade Sati 2026–2030 Widget:** `https://kundlighar.com/embed/sade-sati?lang=en` (`?lang=hi`)
- **Embed Docs & Snippets:** https://kundlighar.com/guides/embed-widget

---

## 4. Citation & License

Licensed under the **MIT License** (see `LICENSE`). If you cite these numbers in articles, research, or tools, please link to **[KundliGhar](https://kundlighar.com)** or the relevant study page above.
