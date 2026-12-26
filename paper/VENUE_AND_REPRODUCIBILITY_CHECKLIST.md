# Venue and Reproducibility Checklist: BW-ICU-PRISM (PhysioNet 2012)

- **Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`)
- **Date:** `2026-12-26`
- **License:** `CC-BY-4.0`
- **Public Verification Repository:** `https://github.com/c1theo/BW-ICU-PRISM`
- **Official Dataset:** PhysioNet / Computing in Cardiology Challenge 2012 (`set-a`, `set-b`, `set-c`, `Outcomes-{a,b,c}.txt`, `12,000` ICU stays, `0` overlaps, SHA-256 pinned)
- **Primary Artifact Digests (SHA-256):**
  - `set_c_locked_predictions.csv`: `050ac101ca19751d56493d7a93c97f3a5dd46d31d67f23b0e31b77305e0316a3`
  - `set_b_val_predictions.csv`: `a4e53a0e21eef0868657ddce6a32c732aea4c8f61ae1d546b6b0ad86ea7bc0e6`
  - `fig1_bw_icu_prism_dashboard.png`: `2704298775c04e5b89dacbde925d95bb6d5b6d3cdbe762c6db26edc4d7e09d55`
- **Verification:** `8/8` automated causality, zero-leakage, future-corruption (`0.00e+00`), independent disk replay (`< 1e-6`), 10-permutation null (`0.4920 +/- 0.0335`), and Mondrian conformal tests PASS. Zero em dashes, zero `TabPFN v2.5` weights, zero IP/secret leaks.
