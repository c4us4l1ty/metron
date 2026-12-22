# Metron — Test Record

Every test performed during this development session (branch
`arena/97bee98a-new-project` → merged `main` at `727e4f6`, PR #9), with the
exact commands, assertions, and observed numbers. Re-run any section with the
commands in [§7](#7-how-to-run-everything).

---

## 1. Full regression suite

```
.venv/bin/python -m unittest discover -s tests -q
```

**Result (final run, after PR #9): `Ran 224 tests in 25.090s — OK`**

| Test module | Tests | Focus |
|---|---:|---|
| `test_api` | 14 | HTTP API routes, request/response contracts |
| `test_depth_surface` | 1 | Depth-surface world reconstruction |
| `test_domains` | 15 | Spectrum, growth, decay, oscillation, calibration ops |
| `test_graphs_and_world3d` | 19 | Graph generation + 3D world payloads |
| `test_ground_truth_physics` | 5 | Physics against known ground truth |
| `test_hardening` | 24 | Malformed inputs, fuzzing, adversarial CSV/video |
| `test_knowledge_persistence` | 3 | Saved analyses / history persistence |
| `test_motion_si_targeting` | 35 | Pendulum/bounce tracking, SI conversion, oscillator fits |
| `test_multi` | 1 | Multi-object tracking |
| `test_new_capabilities` | 7 | Recent capability additions |
| `test_plausibility` | 15 | Physical-plausibility guards on outputs |
| `test_production_api` | 8 | Production API behaviour |
| `test_real_data_regressions` | 10 | Parsing/accuracy regressions on real-data shapes |
| `test_real_datasets` | **4** | **New: real published datasets (see §2)** |
| `test_real_footage` | 2 | Real-footage handling |
| `test_roadmap_completion` | 8 | Roadmap feature acceptance |
| `test_stress` | 8 | Stress/large-input behaviour |
| `test_video_lab` | 8 | Video lab core flows |
| `test_video_lab_workflow` | 18 | End-to-end lab workflows |
| `test_video_multidomain` | 6 | Multi-domain video analysis |
| `test_video_tracking` | 12 | Object tracking accuracy |
| `test_world_advice_audio` | 1 | World advice/audio feature |
| **Total** | **224** | **all green** |

Pre-round baseline: the same suite ran `220 OK` before this round; the 4 new
real-dataset tests bring it to 224 with no regressions.

---

## 2. Real-dataset acceptance tests — `tests/test_real_datasets.py`

The executable form of ABOUT.md's claim ("a video, a spectrum, a growth curve,
a light curve, a sensor log"). Each fixture is a real, citable dataset in
`tests/fixtures/` and runs through the same `analyze_domain` code path the HTTP
API serves. All tests also assert `validate_domain_result(...)` is true and
that every uncertainty is `None` or `≥ 0`.

```
.venv/bin/python -m unittest tests.test_real_datasets -v
# Ran 4 tests in 0.282s — OK
```

| Test | Fixture → source | Key assertions | Observed result |
|---|---|---|---|
| `test_blue_led_emission_spectrum_matches_published_peak_and_width` | `blue_led_spectrum.csv` — Nakamura et al., *Appl. Phys. Lett.* **67**, 1868 (1995), InGaN SQW blue-LED EL spectrum (`sblisesivdin/aestimo`) | ≥ 1 peak; nearest peak within **450.0 ± 3 nm**; fitted FWHM within **25.0 ± 6 nm** (paper's published values) | peak count = 1; peak ≈ 450 nm; FWHM ≈ 25 nm — pass |
| `test_chick_weight_growth_curve_has_positive_growth_rate` | `chickweight_growth.csv` — R `datasets::ChickWeight`, 578 observations (`vincentarelbundock/Rdatasets`) | `growth-rate` present and `> 0`; `doubling-time > 0` when present | `growth-rate = 0.077918276128275 /day` — pass |
| `test_mauna_loa_co2_sensor_log_trend_and_season` | `maunaloa_co2_sensor.csv` — R `datasets::co2`, monthly Mauna Loa CO₂ 1959–1997 | trend slope in **(0.5, 5.0) ppm/yr** (CO₂ must rise, plausibly); seasonal amplitude `> 0` | `trend-slope = 1.3107701402503145 ppm/yr` — pass |
| `test_sunspot_light_curve_recovers_schwabe_cycle` | `sunspots_lightcurve.csv` — R `datasets::sunspots`, monthly sunspot numbers 1749–1983 | `periodicity-period` in **(9, 13) yr** (Schwabe cycle ≈ 11 yr); uncertainty `> 0` when present | `periodicity-period = 11.07863341938832 yr` — pass |

**Same four datasets also run live through the HTTP proxy** (see §5) and
return the identical values.

---

## 3. Physics measurement verification

### 3.1 New damping descriptors (damped-sinusoid fit)

Script: build `_damped_pendulum_series()` → `fit_track_models(...)` →
`_oscillator_measurements(...)` (the exact code path `video_lab` uses):

| Measurement | Formula | Observed (± propagated σ) | Sanity assertion |
|---|---|---|---|
| Damping ratio ζ | `β / ω` | **0.0218 ± 0.00019** | `0 < ζ < 1` (underdamped) ✓ |
| Quality factor Q | `ω / (2β)` | **22.9335 ± 0.19650** | `Q > 1` ✓ |
| Energy retained / cycle | `e^(−2βT)` | **0.7604 ± 0.00178** | `0 < E < 1` ✓ |

Internal consistency: `ζ · 2Q = 1.0` (exact by construction) — verified.
Full measurement id set emitted: `damping-ratio`, `energy-per-cycle`,
`oscillation-amplitude`, `oscillation-damping-rate`, `oscillation-frequency`,
`oscillation-period`, `oscillation-period-small-angle`, `quality-factor`.

### 3.2 Bounce height-decay logic

Median of apex-height ratios `h′/h` from `restitution_fit.height_pairs`
(`[0.64, 0.625, 0.625]`) → **0.625**, robust MAD σ path exercised; block guarded
for `None`/short pairs (edge cases).

### 3.3 Suite-locked ground-truth physics (regressions, still green)

| Quantity | Truth | Metron fit | Error |
|---|---:|---:|---:|
| Gravity (px/s²) | 12164 | 12123.33 | **0.34 %** |
| Pendulum period (s) | 0.9995 | 0.9993 ± 0.0001 | < 0.03 % |

---

## 4. Gaussian-splat unit checks (`metron_3d.py`)

Script: synthetic 40 × 30 depth-surface grid with colours → `gaussian_splats_from_world3d` → `gaussian_splats_to_ply`.

| Check | Result |
|---|---|
| Dense surface preferred over sparse cloud | `source = "depth_surface"`, **1200 splats** (rows × cols) ✓ |
| Anisotropic covariance | median scales `[0.0866, 0.0866, 0.0217]` — normal axis ≈ 4× thinner than tangential ✓ |
| Quaternion extraction (batched Shepperd) | all norms = 1 ± 1e-6 ✓ |
| Rotation round-trip (quat → matrix vs PCA axes) | `allclose atol=1e-6` exact ✓ |
| PLY contract | header `element vertex 1200`, INRIA layout, **82,014 bytes** ✓ |
| `pyflakes` after edit | no new warnings (pre-existing ones only) ✓ |

---

## 5. Live HTTP end-to-end (Next proxy `:8080` → API `:8000`)

### 5.1 This round — multi-input console

| Request | Result |
|---|---|
| `POST /v1/domains/chemistry/spectrum` (LED CSV) | 200 · `spectrum-peak-count = 1.0`, 6 measurements |
| `POST /v1/domains/biology/growth` (ChickWeight) | 200 · `growth-rate = 0.077918276128275`, 3 measurements |
| `POST /v1/domains/earth/seasonal_trend` (Mauna Loa) | 200 · `trend-slope = 1.3107701402503145`, 5 measurements |
| `POST /v1/domains/astronomy/periodicity` (sunspots) | 200 · `periodicity-period = 11.07863341938832`, 4 measurements |
| `GET /`, `/domains`, `/worlds` | 200 · 200 · 200 |
| `GET /v1/lab/analyses/does-not-exist/splats.ply` | 404 (clean, no500) |
| `GET /v1/world3d/viewer` | 200 |

### 5.2 Previous round (PR #8, A+++ sweep) — recorded for completeness

| Check | Result |
|---|---|
| Video pipeline stages | `tracking → inferring → reconstructing_3d → complete` |
| Wall time | **8.55 s** |
| SI conversion | `2406.2255 px/s → 1.69702 ± 0.04268 m/s` (basis: tennis ball 0.067 m / 95.0 px) |
| Gravity | `8.550 ± 0.215 m/s²` (synthetic truth 8.55) |
| Restitution | `0.754975`, 5 arcs |
| Depth provider | `midas_depth_cpu`, 37 × 65 surface |
| API catalogue | 44 endpoints; 12 app routes probed → all 200 |
| Context-cache | exact → `(None, start)` → `(None, 0.0)` 3-candidate chain, save-on-miss verified |

---

## 6. Static checks

| Check | Command | Result |
|---|---|---|
| TypeScript | `npx tsc --noEmit` | **0 errors** (run after every frontend edit batch) |
| Production build | `npx next build` | **clean** (~9–12 s, all routes emitted) |
| Python lint | `python -m pyflakes <edited modules>` | no new warnings |
| Secrets | `git grep` for API key patterns | 0 hits in tracked files |

---

## 6.5 Publication bug-hunt sweep (round 3)

| Check | Result |
|---|---|
| Full suite (after redesign) | `Ran 224 tests in 31.385s — OK` |
| `npx tsc --noEmit` | 0 errors |
| `npx next build` | clean, 15 routes (incl. `/icon.png`, `/_not-found`) |
| Route sweep (13 URLs) | `/`, `/lab`, `/domains`, `/history`, `/explore`, `/developers`, `/analysis`, `/overview`, `/worlds`, `/tools`, `/media`, `/knowledge` → **200**; unknown `/nope` → **404** |
| Assets | `/logo.png` 200 (42,163 B, new app icon), `/icon.png` 200 (22,186 B) |
| `/health` via proxy | 200 |
| Domain smoke via proxy | `POST /v1/domains/astronomy/periodicity` → valid result, `observation_count: 12` |
| Internal links | every `href`/NAV target resolves to a real `page.tsx` (no orphan routes) |
| Debug leftovers in `src/` | no `console.log`, `debugger`, `TODO`, `FIXME` |
| Secrets | `git grep "sk-or-"` → only dummy `"sk-or-test"` in tests; no real keys tracked |
| Meta description | updated to the multi-input claim (video **and** dataset) |
| Modal positioning bug | fixed — example detail + analysis overlay now portal to `<body>` (same pattern as the graph fullscreen), with body scroll lock and Esc/backdrop close |
| Reduced-motion | analysis-overlay sweep/draw animations now disabled under `prefers-reduced-motion` |

---

## 6.6 Production-readiness sweep (round 4)

Run against the **production server** (`next start` on :8080 + uvicorn on :8000), not dev:

| Check | Result |
|---|---|
| `npx tsc --noEmit` | 0 errors |
| `npx next build` | clean — 15 static routes, generated in 479 ms |
| Prod server boot | `next start` ready in **281 ms** (fully static shell) |
| Route sweep | `/`, `/lab`, `/domains`, `/history`, `/explore`, `/developers`, `/analysis`, `/overview`, `/worlds`, `/tools`, `/media`, `/knowledge` → **200**; unknown → **404** |
| Assets | `/logo.png` 200 (42,163 B), `/icon.png` 200 (22,186 B) |
| `/health` via proxy | 200 |
| Domain smoke via proxy | `POST /v1/domains/chemistry/spectrum` → valid result |
| Full suite | `Ran 224 tests in 27.625s — OK` |
| Bundle budget | total static JS **1.1 MB** raw; largest chunk 229 KB; `ascii-sharks` engine lazy-split into its own chunks (loaded only where the ocean renders) |
| ASCII ocean visibility | Home + Video-Lab empty state at opacity **0.85**; all ten `PageOcean` pages raised **+0.12** (0.44–0.62) |
| Ocean on Analyze page | `SharkOcean` layer added behind the lab empty state (`z-0` layer, content `z-10`), removed automatically once a clip loads |

---

## 7. How to run everything

```bash
# one-time environment
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,api]"
cd frontend && npm install && cd ..

# full suite (224 tests)
.venv/bin/python -m unittest discover -s tests -q

# real-dataset acceptance tests only
.venv/bin/python -m unittest tests.test_real_datasets -v

# static checks
cd frontend && npx tsc --noEmit && npx next build

# live servers (used for §5)
.venv/bin/uvicorn metron_api.app:app --host 0.0.0.0 --port 8000 &
cd frontend && npx next dev -p 8080 --hostname 0.0.0.0
```

Fixtures for §2 live in `tests/fixtures/` (< 100 KB each) and were fetched
from `github.com/vincentarelbundock/Rdatasets` and
`github.com/sblisesivdin/aestimo`.
