<p align="center">
  <img src="docs/assets/brand-mark.svg" width="96" alt="Metron mark">
</p>

<p align="center">
  <img src="docs/assets/hero-banner.svg" width="100%" alt="Metron — From raw observations to evidence-backed scientific world models">
</p>

<p align="center">
  <strong>An observation-to-world-model engine that turns video, spectra, time series, and sensors into structured, measurable, evidence-backed knowledge — across physics, chemistry, biology, astronomy, materials, and beyond.</strong><br>
  <sub>Built for evidence, not vibes. Every number carries units, method, uncertainty status, assumptions, evidence links, and limitations.</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/FastAPI-backend-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Rust-kernel-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust kernel">
  <img src="https://img.shields.io/badge/OpenCV-perception-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/SQLite-world%20state-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/Domains-7%20scientific%20modules-ff6b6b?style=flat-square" alt="7 scientific domain modules">
</p>
<p align="center">
  <img src="https://img.shields.io/badge/Python%20tests-181%20passing-2ea44f?style=flat-square" alt="Python tests">
  <img src="https://img.shields.io/badge/Real%20data-33%2F33%20checks-2ea44f?style=flat-square" alt="Real data validation">
  <img src="https://img.shields.io/badge/Rust%20tests-53%20passing-2ea44f?style=flat-square" alt="Rust tests">
  <img src="https://img.shields.io/badge/Rendered%20GT%20bench-12%2F12-2ea44f?style=flat-square" alt="Rendered benchmark">
  <img src="https://img.shields.io/badge/Real%20clip%20smoke-9%2F9-2ea44f?style=flat-square" alt="Real clip smoke">
  <img src="https://img.shields.io/badge/Results-v3%20schema-6b7280?style=flat-square" alt="Result schema">
  <img src="https://img.shields.io/badge/Console-Next.js%20%2B%20TS-000000?style=flat-square&logo=next.js&logoColor=white" alt="Next.js reference console">
</p>

<p align="center">
  <img src="docs/assets/stats-strip.svg" width="100%" alt="Metron stats: 7 scientific domain modules plus mechanics, 156 Python tests, 53 Rust kernel tests, V3 versioned contracts">
</p>

<p align="center">
  🔥 <a href="#-problem">Problem</a> ·
  💡 <a href="#-vision">Vision</a> ·
  🧪 <a href="#-scientific-domains">Domains</a> ·
  🧬 <a href="#-what-makes-metron-different">Why Metron</a> ·
  🏗️ <a href="#-architecture">Architecture</a> ·
  ⚡ <a href="#-quickstart">Quickstart</a> ·
  🎯 <a href="#-result-contract--semantics">Contract</a> ·
  🧠 <a href="#-world-state">World State</a> ·
  🛰️ <a href="#-observation-channels">Channels</a> ·
  📊 <a href="#-validation--benchmarks">Validation</a> ·
  📚 <a href="#-documentation">Docs</a> ·
  🌱 <a href="#-opensource-ecosystem--next-horizons">Ecosystem</a> ·
  🧭 <a href="#-roadmap">Roadmap</a>
</p>

---

## 🔥 Problem

Science and engineering teams swim in observations: video, spectra, chromatograms, growth curves, sensor logs, light curves, stress-strain traces, audio, simulations. Existing tools usually stop at one of two extremes:

- **Raw processing scripts** that produce plausible-looking numbers without units, provenance, uncertainty, or failure semantics; or
- **Isolated dashboards** that cannot connect a claim back to the observations, method, assumptions, and evidence that produced it.

Worse, most systems blur what was **observed** with what was **inferred**, and quietly fill unidentifiable quantities with confident-looking guesses.

**Metron is the missing middle layer:** an observation-to-world-model engine where every derived claim is traceable, uncertainty is explicit, corrections preserve history, and domain-specific science lives in replaceable modules rather than one giant monolith.

## 💡 Vision

> **Metron turns observations of the world into structured, measurable, evidence-backed models — and makes clear what the evidence cannot establish.**

```text
Reality → Observations → Evidence-linked World Models → Verifiable Knowledge
```

### Explain it simply

1. **Watch something.** Upload a video of a bouncing ball, a leaf growing, or a colour changing (or paste a scientific dataset such as a spectrum).
2. **Tell Metron what to look at.** Draw a box around the ball/leaf/region, or choose a domain dataset.
3. **Get structured science.** Metron tracks or parses the observations and returns numbers with units, method, graphs and limitations — e.g. peak speed, acceleration, momentum, gravity, bounces; area growth rate and doubling time; colour change ΔE; or spectral peaks. Newtonian videos get real v–t, a–t, a–s, v–s, phase-portrait and (when mass is supplied) energy/momentum graphs; other domains get growth/log-growth, RGB/ΔE/chromaticity, log–log MSD, light curves and phase folds. The optional vision model only selects graph recipes from a fixed catalog; all graph values are computed locally on CPU. Newtonian analysis repairs isolated tracker spikes, uses segmented quadratic smoothing with windows clamped at impacts, detects bounces, fits each free-flight arc (y(t) quadratic, v_y(t) linear) and overlays fits/residuals plus fitted gravity and restitution. Growth analysis reports both exponential and logistic S-curve fits. Optional 3D world reconstruction delegates heavy lifting to existing projects (LingBot-Map adapter, or a command adapter for VGGT/DUSt3R/MASt3R/CUT3R/Map2SLAM/COLMAP) and includes a CPU MiDaS-Small ONNX monocular-depth mesh backend for static-camera clips, with an honest OpenCV SfM/bearing fallback and explicit scale/static-camera limitations. Moving-camera clouds are densified with optical-flow triangulation and exported as INRIA 3DGS gaussian-splat PLYs (openable in Blender 5.3, superSplat and Spark); a built-in WebGL2 gaussian-splat viewer is served at `/v1/world3d/viewer`, and `tools/download_depth_model.py` fetches the optional depth model.
4. **Keep it honest.** If a scale or mass is missing, units stay in pixels; if the data cannot identify a quantity, the result says `indeterminate`/not quantified instead of inventing a number. Every claim links back to the frames or data rows that produced it.

Design principles:

- **Evidence before assertion** — every measurement/event cites observations and method metadata.
- **Identifiability before confidence** — if the data cannot identify a quantity, the result is `indeterminate` with `value: null`.
- **Uncertainty is part of the result** — quantified intervals carry method, confidence level, and assumptions; otherwise they are explicitly `not_quantified`.
- **General infrastructure, specific science** — shared evidence/result/world-state layers; domain maths stay separate.
- **Replaceable perception and domain models** — video trackers, detectors, and scientific estimators sit behind stable interfaces.
- **Revisions never erase history** — world-state revisions are immutable; re-analyzing the same id appends a snapshot instead of overwriting evidence.
- **Ask for better evidence** — experiment planning ranks uncertainty drivers and picks D-/A-/c-optimal next sampling times via Fisher information.

## 🧪 Scientific Domains

Metron is **no longer just ball video**. The video mechanics pipeline is one complete workflow; the domain layer now spans multiple sciences with the same evidence discipline.

| Domain | Operations | What you get | Endpoint |
| --- | --- | --- | --- |
| 🧪 **Chemistry** | `spectrum`, `calibration` | Peak detection, isolated-Gaussian fitting (center/height with Student-t intervals), FWHM, area, integrated signal; Beer-Lambert calibration slope/intercept with intervals and optional inverse concentration prediction. | `POST /v1/domains/chemistry/spectrum` · `/calibration` |
| 🧬 **Biology** | `growth`, `michaelis_menten` | Exponential growth rate and doubling time with intervals; Michaelis-Menten Vmax/Km via Levenberg-Marquardt nonlinear least squares with Jacobian covariance/delta-method intervals. | `POST /v1/domains/biology/growth` · `/michaelis_menten` |
| ⚛️ **Physics** | `decay`, `oscillation` + mechanics | Exponential decay rate and half-life; golden-section-refined sinusoid periodogram for dominant period/frequency with curvature intervals; logarithmic-decrement damping ratio/rate; plus full video kinematics/bounce/arc physics. | `POST /v1/domains/physics/decay` · `/oscillation` · `POST /v1/analyses` |
| 🔭 **Astronomy** | `periodicity` | Least-squares sinusoid periodogram for unevenly sampled light curves, peak refinement, residual-bootstrap period/frequency intervals. | `POST /v1/domains/astronomy/periodicity` |
| 🧱 **Materials** | `stress_strain` | Linear elastic modulus (Young's modulus), intercept, R² and intervals inside a caller-selected elastic window. | `POST /v1/domains/materials/stress_strain` |
| 🌍 **Earth** | `seasonal_trend` | Linear trend plus fixed-period sinusoidal harmonic with OLS Student-t/delta-method intervals for slope, amplitude, and phase. | `POST /v1/domains/earth/seasonal_trend` |
| 🧠 **Neuroscience** | `spike_rate` | Robust MAD threshold upward-crossing spike detection with Poisson-approximate firing rate, inter-spike-interval statistics, and spike events. | `POST /v1/domains/neuroscience/spike_rate` |
| 🎯 **Mechanics** | video pipeline | Evidence-linked trajectories, OLS velocity/acceleration with Student-t CIs, bounce hypotheses, apex-to-apex arcs, gravity/restitution/bounce interval/peak speed, multi-object tracking, overlays and artifacts. | `POST /v1/analyses` · `POST /v1/lab/jobs` |
| 📊 **Model comparison** | candidate fits | Linear, quadratic, exponential, power-law, and sinusoid fits with residuals, assumptions, AIC/AICc/BIC, weights, and ranking. | `POST /v1/models/compare` |

Explore domains programmatically:

```sh
curl http://localhost:8000/v1/domains
metron-domains list
```

Domain contracts (formulas, assumptions, limitations) are documented in the `/v1/domains` endpoint descriptions and enforced by the JSON schemas under `docs/schemas/`.

## 🧬 What makes Metron different

- **One observation → world-model contract across modalities and domains.** Video tracks, WAV audio envelopes, numeric sensor series, spectra, growth curves, decay traces, light curves, and stress-strain data all produce structured evidence-linked results with shared semantics.
- **Uncertainty is typed, not decorative.** Measurements carry `value`, `uncertainty` half-widths, `uncertainty_status` (`quantified` vs `not_quantified`), status (`observed`, `estimated`, `calibrated_estimate`, `validated`, `indeterminate`), `event_status`, units, method, evidence IDs, and limitations.
- **Immutable world-state revisions.** Every analysis persists its v3 envelope as an immutable SQLite revision (store schema v2 with migrations); re-running the same `analysis_id` appends the next revision with reason and metadata while prior evidence stays intact.
- **Physical plausibility in log space, and experiment planning.** Derived gravity is compared with surface gravity as a `log10_divergence` (0 = same order of magnitude, 1 = 10× off); uncalibrated `px/s²` units and frame-index time bases are flagged with their systematic causes instead of shipping orders-of-magnitude-wrong numbers; experiment planning ranks uncertainty drivers and plans D-/A-/c-optimal sampling via Fisher information.
- **Multiple observation channels and alignment uncertainty.** Audio WAV RMS envelopes and generic sensor series align to track time (via `align_channel` on `POST /v1/analyses`) with nearest/linear interpolation, clock-offset correction, skew/uncertainty diagnostics, and motion-correlation coefficients that are labelled descriptive — temporal proximity never pretends to be physical coupling.
- **Systematic error budgets and versioned regression tracking.** First-order error-budget propagation combines residual statistical intervals with calibration, timing, and AR(1) correlated tracking uncertainty; reports include runtime versions and can be compared for regressions across versions.
- **Rust measurement core.** Deterministic, zero-dependency Rust kernel with OLS fits, Student-t intervals, motion classification, bounce kink analysis, trajectory reflection, planar scale calibration, validated `WorldModel`, and dependency-free JSON codec.
- **Perception is replaceable.** Template matching, Lucas-Kanade optical flow, OpenCV MIL/KCF/CSRT, bright-blob, MOG2 motion with optional translation camera-motion compensation, optional SAM 2 adapter, and Kalman + Hungarian + appearance-cue multi-object association.
- **Production-minded backend.** Versioned API, OpenAPI docs, async jobs with progress, artifact downloads, path confinement, CORS, API keys, request IDs, security headers, readiness checks.

## 🏗️ Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" width="100%" alt="Metron architecture: observation channels feed measurement kernel and domain modules, then world-state engine and API">
</p>

```text
Observation channels                  Evidence & inference                 Products
─────────────────────                 ────────────────────                 ────────
video frames/tracks    ──┐
WAV audio envelopes    ──┼──▶  validated observations  ──▶  Rust mechanics kernel  ──┐
sensor / CSV series    ──┤            + evidence IDs       + scientific domains    ├──▶  world-state revisions (SQLite)
spectra / curves       ──┘                                   (chem/bio/physics/…)   │     + plausibility checks
                                                                                    └──▶  FastAPI · jobs · artifacts · world queries
```

Repository map:

```text
metron_video/             Video tracking providers, multi-object association, audio WAV envelope, timing/channels
metron_domains/           Chemistry, biology, physics, astronomy, materials, earth, neuroscience modules + registry
metron_analysis/          Shared analysis services: uncertainty budgets, model comparison, experiment planning
metron_pipeline/          Video Lab analysis, vision context, and track-analysis helpers
metron_api/               FastAPI service, jobs, world-state SQLite store, auth/security/ops
docs/                      JSON schemas (v1/v2/v3 result contracts) + examples + branding assets
tests/                     Python test suite (API, domains, tracking, world state, benchmarks)
```

## ⚡ Quickstart

```sh
# Install Python packages + API/dev extras and build the Rust kernel
python -m pip install --editable ".[dev,api]"
cargo build --release -p metron-kernel --bins

# Run the API
metron-api            # http://localhost:8000/docs

# Real-footage analysis: upload any clip, then run the Video Lab on it
curl -F file=@your-clip.mp4 http://localhost:8000/v1/videos
curl -X POST http://localhost:8000/v1/lab/context -H 'Content-Type: application/json' \
  -d '{"video_id": "<id-from-upload>"}'
cat var/real-footage/juggle.metron/summary.txt
```

### Reference API console (optional)

The Next.js console lives in `frontend/` (`cd frontend && npm install`).
Run both API and console together:

```sh
scripts/dev.sh --console    # API on :8000, console on :3000
```

Or the API alone (`scripts/dev.sh` / `metron-api`). The console proxies
`/v1` and `/health` to the API through Next rewrites (target configurable
via `METRON_API_ORIGIN`), so no CORS setup is needed.

### Video Lab API example

Upload a video, then analyse a user-selected box through the job API:

```sh
VIDEO_ID=$(curl -s -F "file=@clip.mp4" http://localhost:8000/v1/videos \
  | python -c "import sys,json; print(json.load(sys.stdin)['video_id'])")

JOB_ID=$(curl -s -X POST http://localhost:8000/v1/lab/jobs \
  -H 'content-type: application/json' \
  -d "{\"video_id\":\"$VIDEO_ID\",\"bbox\":[616,285,76,72],\"mode\":\"motion\",\"mass_kg\":0.45}" \
  | python -c "import sys,json; print(json.load(sys.stdin)['id'])")

# poll until status is "succeeded", then fetch the payload:
curl -s http://localhost:8000/v1/lab/jobs/$JOB_ID/result
```

Supported modes: `motion` (velocity vectors, acceleration, momentum vectors,
kinetic energy, impulse, bounces, fitted gravity, automatic oscillation period),
`growth` (segmented area, growth rate, doubling time), `color` (RGB/HSV/Lab
kinetics, colour change ΔE), `particles` (multi-particle/cell detection,
Kalman+Hungarian tracking, MSD, diffusion coefficient, anomalous exponent), and
`photometry` (background-subtracted aperture light curves + periodicity). Add
`pixels_per_meter` (or a `calibration` object) to convert pixel-space
quantities into SI units; without it every speed/acceleration/momentum unit
explicitly remains in pixels. Mode-specific detector parameters can be passed
under `parameters` (e.g. `frame_stride`, particle `threshold_sigma`, `polarity`).
Optional external vision/3D providers are reported per-request in result provenance when configured.

If the console shows "Could not reach Metron", the API is not running or a
custom API base URL is wrong; start it with `metron-api` (or `scripts/dev.sh`)
and press **Refresh**.

### Chemistry spectrum example (HTTP)

```sh
curl -X POST http://localhost:8000/v1/domains/chemistry/spectrum \
  -H 'content-type: application/json' \
  -d '{
    "analysis_id": "uvvis-demo",
    "input": {"type": "csv", "csv_text": "wavelength_nm,absorbance\n400,0.05\n450,1.0\n500,0.08\n"},
    "parameters": {"min_prominence_fraction": 0.05}
  }'
```

### Biology growth curve example (CLI)

```sh
metron-domains analyze biology growth --csv growth.csv \
  --x-column time_min --y-column od600 --confidence-level 0.95
```

### Video pipeline example (HTTP)

```sh
# upload a video
VIDEO_ID=$(curl -s -F "file=@clip.mp4" http://localhost:8000/v1/videos | python -c "import sys,json; print(json.load(sys.stdin)['video_id'])")

# synchronous observation -> world-model analysis (tracked on CPU, returns a v3 envelope)
curl -X POST http://localhost:8000/v1/analyses \
  -H 'content-type: application/json' \
  -d "{\"analysis_id\":\"demo\",\"input\":{\"type\":\"video\",\"video_id\":\"$VIDEO_ID\",\"method\":\"bright_blob\"}}"

# async Video Lab job with progress + downloadable artifacts (bbox = [x, y, w, h] around the object)
curl -X POST http://localhost:8000/v1/lab/jobs \
  -H 'content-type: application/json' \
  -d "{\"analysis_id\":\"demo\",\"input\":{\"video_id\":\"$VIDEO_ID\",\"mode\":\"motion\",\"bbox\":[80,60,90,90]}}"
```

## 🎯 Result contract & semantics

- **Video mechanics → v3 result envelope** (schemas v1/v2/v3 under `docs/schemas/`): observations, entities, calibrations, measurements, relationships, event hypotheses.
- **Scientific domains → domain result v1**: observations, measurements, models, events, warnings, limitations, provenance.
- **Enforcement:** unique IDs, finite numbers, evidence references that resolve, uncertainty-shape consistency, `confirmed` events require quantified uncertainty, `indeterminate` measurements have `value: null`.
- **Perception scores are provider diagnostics**, not probabilities or physical uncertainty. Event status is statistical support, never ground truth.

## 🧠 World state

Every synchronous `/v1/analyses` request and completed analysis job persists its envelope as revision `0` in `<METRON_DATA_DIR>/worlds.sqlite3`. Re-running the same `analysis_id` appends the next immutable revision (with reason and metadata) while prior evidence stays intact:

```text
GET    /v1/worlds?limit=&offset=                   list stored worlds
GET    /v1/worlds/{analysis_id}                    latest revision + result + metadata
DELETE /v1/worlds/{analysis_id}                    delete world + revisions
```

Writes are schema-validated (v3, finite numbers, matching `analysis_id`) and applied in a single transaction; the same envelope is mirrored into the knowledge store so `/v1/knowledge/records/{analysis_id}` resolves for the main analysis path. Re-running an analysis with updated calibration/settings re-executes the measurement kernel from the source observations and returns a fresh validated v3 envelope; the backend used (Rust or the pure-Python mirror) is reported in the result progress and `/health`. Observation-correction, evidence-query, graph, entity-catalog, and advice endpoints from later roadmap stages are **not part of this build**.

## 🛰️ Observation channels

- **Video:** `/v1/videos` upload/list/download/delete; analysis from CSV, inline observations, or uploaded video; Video Lab jobs (`POST /v1/lab/jobs` + `/v1/lab/jobs/{id}/result`) with artifacts (`result.json`, `summary.txt`, `track.csv`, `overlay.mp4`, per-object CSVs).
- **WAV audio and sensor series:** `/v1/audio` upload/list/envelope/delete; PCM WAV decoding, normalized RMS envelope; nearest or linear-interpolated alignment with clock-offset correction and alignment-uncertainty/skew diagnostics via `align_channel` on `POST /v1/analyses` (audio or inline series), including descriptive motion-correlation coefficients.
- **Scientific series/CSV:** `/v1/domains/{domain}/{operation}`, `metron-domains` CLI, `POST /v1/models/compare`, and `POST /v1/uncertainties/propagate`.
- **Experiment planning:** `POST /v1/experiments/plan` (parameter estimation, model discrimination, or uncertainty-driver ranking).

## 📊 Validation & benchmarks

| Suite | Result | What it covers |
| --- | --- | --- |
| Python test suite | **220 passing** | API contract/security (incl. v3 schema validation of aligned envelopes), domains, diffusion/particles/photometry, model comparison, experiment planning, uncertainty budgets, channel alignment, tracking, multi-object, Video Lab growth/motion/colour, world revisions, knowledge persistence (calibration evidence, cross-analysis claim ids), audio, log-space gravity plausibility/divergence, depth-surface conditioning, ground-truth physics recovery (g and restitution from analytic bounce tracks), benchmark harness, real-data regressions, Monte Carlo coverage, adversarial stress regressions |
| Real-data validation | **33/33 checks across 9 domains** | Internet-sourced Raman spectra, Puromycin/DNase/ChickWeight, Indometh, NOAA tide, sunspot cycles, NOAA Mauna Loa CO₂, BlueBrain eFEL neuron traces, ABS/HIPS/PLA tensile tests, WAV fixtures, SAM 2 video clips |
| Frontier real-video validation | **5/5 checks** | Real Wikimedia plant timelapse, chemical traffic light, blocked pendulum; real trackpy 1-µm latex-sphere microscopy; real MIT TESS light curve |
| Reference console | **typecheck + build clean** | Next.js 16 App Router, 7 routes, runtime API base/key settings, shadcn/ui-style components |
| Rust kernel tests | **53 passing** | OLS/Student-t CIs, bounce detection, reflection, calibration, validation, JSON codec, CLI round-trips |
| Validation corpus | **8/8 checks across 13 cases** | Synthetic kinematics + rendered blur/camera-motion/occlusion perturbations + calibration-error budget Monte Carlo |
| Cross-modal experiment | **3/3 checks** | Video-only event error 0.0250 s → fused 0.0000 s; conflict scenario exposes 2 disagreements |
| Experiment-planning validation | **6/6 checks** | Planned D-optimal sampling beats random sampling for linear and quadratic designs |
| Synthetic evaluation | **32/32 checks** | Noise, irregular sampling, missing frames, ballistic, bounce; interval coverage |
| Rendered ground-truth benchmark | **12/12 checks** | Codec-aware rendered clips: tracking RMSE, gravity, restitution, bounce interval |
| Real-footage smoke checks | Context + tracking runs | Real clips (e.g. SAM 2 gallery footage) exercised through `/v1/lab/context` and the Video Lab; non-rigid/camera-moving subjects are flagged with reliability warnings rather than trusted physics |
| Reference-manifest validation | Supported | User-annotated real footage: position RMSE/MAE/p95/bias, metric errors, event-time error, pass/fail |

```sh
python -m unittest discover -s tests
```

Validation is regression-locked in the test suite: synthetic ground-truth
clips (pendulum/bounce/rolling/projectile/growth) must recover known physics,
and real-footage clips (SAM 2 gallery, CoTracker/DAVIS, recorded pendulums)
must classify correctly with reliability warnings on non-rigid subjects.

**Honest limits are stated in every report:** synthetic/rendered clips are not real-world accuracy claims; reference benchmarks are only as trustworthy as supplied annotations; intervals cover model scatter under stated assumptions unless explicitly extended.

## 📚 Documentation

| Document | What lives there |
| --- | --- |
| Location | Contents |
|---|---|
| `docs/schemas/` | JSON schemas + example envelopes for result contracts v1/v2/v3 (validated in CI) |
| `docs/assets/` | README branding/diagram assets |

## 🌱 Open-source ecosystem & next horizons

Metron deliberately builds the **evidence/world-state layer** clean-room and lightweight, while tracking open-source projects that can accelerate domain depth without compromising licensing or reproducibility:

- **Spectroscopy / chemistry:** SpectroChemPy, RamPy, spectrapepper, pybaselines, nmrglue, Radis, RDKit, Open Babel, ChemPy, cantera.
- **Biology / statistics:** Biopython, SciPy, statsmodels, PyMC.
- **Physics / astronomy / earth:** Astropy, SunPy, ObsPy, SciPy, scikit-beam, Pint.
- **Materials / chemistry infrastructure:** pymatgen, ASE, pyiron.
- **Units, uncertainty & FAIR data:** yadg, obsarray, CoMet Toolkit/punpy, datalab, Sensor Management System, time.IO, Snakemake/Dask/Prefect.
- **Perception / tracking:** SAM 2, Norfair, ByteTrack, OC-SORT, Roboflow Trackers, OpenCV trackers.


**Next ambitious integrations:** optional SpectroChemPy/RamPy baseline & line-shape adapters; RDKit/Biopython/Astropy metadata enrichment; SciPy/Astropy Lomb-Scargle with false-alarm probabilities; Pint dimensional analysis and obsarray/yadg uncertainty propagation; nonlinear model comparison; multi-view/3D; and a durably queued, object-stored, multi-tenant deployment.

## 🧭 Roadmap

| Stage | Status |
| --- | --- |
| 0 — Foundation | ✅ Complete |
| 1 — Measurement kernel | ✅ Complete |
| 2 — First end-to-end video reconstruction | ✅ Complete |
| 3 — Validation & scientific credibility | ✅ Complete: synthetic + rendered + perturbation corpus + reference-manifest + real smoke + real-data validation + error budgets + version regression tracking (broad annotated real-footage ground truth remains a documented corpus limit) |
| 4 — World-state engine | ✅ Complete: immutable SQLite revisions with reason/metadata, transactional v3 envelope persistence, schema/finite validation, deletion; corrections, evidence queries, typed graph, and the entity catalog are future work |
| 5 — Additional observation channels | ✅ Complete: WAV audio envelope + channel alignment (nearest/linear, clock offsets, uncertainty, descriptive motion correlation) |
| 6 — Domain modules & model comparison | ✅ Complete: 7 scientific domain modules (chemistry, biology, physics, astronomy, materials, earth, neuroscience) + mechanics + AIC/AICc/BIC model-comparison engine |
| 7 — Active observation & research workflows | ✅ Complete: uncertainty-driver ranking, Fisher-information experiment planning (D/A/c), model discrimination planning |

The destination is deliberately ambitious: a universal observation-to-world-model substrate where domain science is deep, evidence is traceable, uncertainty is honest, and the system helps decide what to observe next. Capability status is summarized in the stage table above; honest remaining research limits are stated in each result's `limitations`.

---

<p align="center">
  <sub>Metron is backend + scientific infrastructure; any HTTP client can build against the open OpenAPI contract.</sub><br>
  <sub>Built with Rust · Python · FastAPI · OpenCV · NumPy · SQLite — and an allergy to unfalsifiable numbers.</sub>
</p>

<!-- API key: store it in var/secrets/openrouter_key — never commit keys. -->
