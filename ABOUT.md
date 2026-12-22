# Metron

**From raw observations to evidence-backed scientific world models — on a laptop CPU, in seconds.**

> Metron is an *observation-to-world-model engine*. You hand it a video, a
> spectrum, a growth curve, a light curve, a sensor log — it returns structured
> science: numbers **with units, uncertainties, methods, evidence links and
> stated limitations**, plus the graphs and models that explain them. Where a
> quantity cannot be identified from the data, Metron says `indeterminate`
> instead of inventing a confident-looking answer.

This document explains what Metron is, the problems it solves, how the
technology works down to the algorithms, and why it is different from anything
else in measurement software today.

---

## 1 · The problem: observation is cheap, *measurement* is the bottleneck

Modern life produces observations at an extraordinary rate. Cameras, sensors,
spectrometers and microscopes are cheaper than ever. And yet — converting an
observation into a **defensible number** remains slow, expensive, specialist
work. The bottleneck is not seeing. The bottleneck is *measuring what you saw,
honestly*.

Consider how often real questions die at exactly this step:

- A physics teacher asks a class to measure *g* from a pendulum. Twenty
  students film twenty videos on twenty phones. Each then spends an hour
  clicking points in legacy tracker software, exporting spreadsheets, and
  hand-fitting quadratics — and half of them mislabel frame indices as seconds
  or forget to divide by scale, producing answers that are 100× off with no
  indication anything is wrong.
- A field biologist has camera-trap footage of an animal moving and wants
  *speed in metres per second*. There is no ruler in the frame, no motion
  capture suit, no lab. Today the options are: skip the measurement, or spend
  a day in ImageJ with a hand-placed scale bar and no uncertainty estimate.
- A QA engineer runs a drop test and wants the **restitution** of a component.
  Instrumented rigs cost thousands; the alternative is eyeballing slow-motion
  footage and guessing.
- A clinician wants an objective measure of a patient's **tremor frequency**
  from a webcam clip — a digital biomarker — but "the video looks better this
  week" is not a clinical measurement.
- A chemist records a colour-change reaction or a UV-Vis spectrum and needs a
  rate constant or a Beer–Lambert calibration **with a confidence interval**,
  not a line drawn by eye.
- An astronomer has an unevenly sampled light curve and needs a period with
  honest bootstrap intervals before claiming a planet candidate.
- A forensic analyst must testify about a vehicle's speed from dashcam
  footage. The number must be traceable: which frames, which method, which
  assumptions, what are the limitations?

In every one of these cases the *observation already exists*. What's missing
is the layer that turns observations into **knowledge**: tracking, fitting,
unit conversion, uncertainty propagation, provenance, and the intellectual
honesty to distinguish what was measured from what was assumed.

### The two failure modes of existing tools

Almost every current solution falls into one of two camps — and both are
broken:

**1. Raw processing scripts and spreadsheets.** They produce numbers, fast —
and those numbers arrive naked: no units, no provenance, no uncertainty, no
failure semantics. Frame indices silently become seconds. Pixel distances
silently become metres. Unidentifiable quantities get filled in with whatever
the analyst assumed. This is how orders-of-magnitude errors ship in reports,
how "results" become unfalsifiable, and how irreproducible science is born.

**2. Black-box dashboards and AI tools.** They wrap the same pipeline in a
pretty chart — or worse, let a large language model *narrate* numbers it
computed by pattern-matching. Observed and inferred are blurred. When the
model is wrong, nothing in the output says so. When data cannot identify a
quantity, the system confidently reports one anyway.

Between these lies a missing middle: a system that treats **measurement as an
engineering discipline** — typed uncertainty, explicit assumptions, evidence
chains, revision history, and a stated refusal to guess.

**Metron is that missing middle layer.**

---

## 2 · What problems Metron solves — by the people who have them

Metron is deliberately general-purpose. The same observation-to-world-model
contract serves every domain below. The leverage is the same in all of them:
*the measurement that used to take equipment, expertise and hours now takes a
video and seconds*.

### 🎓 Education & research labs
- **The lab report problem.** A phone video of a pendulum, a ball drop, a
  spring, an incline plane becomes a complete, graded-quality analysis:
  fitted period with standard error, gravity estimates with uncertainties,
  phase portraits, fitted arcs with R², and a limitations section that teaches
  students what their data *cannot* show. No $5,000 motion-capture cart, no
  logger-pro dongles, no license server.
- **Equity of instrumentation.** Every school has phones; not every school has
  lab-grade sensors. Metron turns the device already in the student's pocket
  into a metrology instrument — and runs entirely offline on CPU hardware, so
  the constraint is never compute budget.
- **Teaching honesty.** The output visibly separates *estimate* from
  *measurement*, shows σ on every quantity, and flags uncalibrated units —
  which makes the epistemology of measurement itself part of the lesson.

### 🌿 Field biology, ecology & citizen science
- **Locomotion without instruments.** Speed, stride, pause structure and
  travel distance from camera-trap or phone footage — in metres, because a
  standard object in the scene (a leaf, a coin, a specimen of known size)
  supplies the scale with a catalogued size and honest σ.
- **Growth and development.** Plant timelapses, wound healing, colony
  expansion: segmented area curves with exponential *and* logistic fits,
  growth rates and doubling times with intervals — the kind of numbers
  normally reserved for ImageJ pipelines run by specialists.
- **Scale of observation.** A citizen-science network can submit clips and get
  back structured, comparable measurements instead of subjective notes.
  Evidence IDs and immutable revisions mean an observation can be re-analyzed
  later without ever losing the original result.

### ⚽ Sports science & biomechanics (on a phone)
- Ball release speed, launch angle, spin-implied curvature, jump height,
  pedal cadence — from ordinary video. Coaches get laboratory numbers without
  a laboratory; the v–s loop and phase portrait that a biomechanist would
  request are produced automatically.

### 🏭 Manufacturing, QA & field engineering
- **Drop-test QC:** restitution, peak impact speed, bounce-height decay —
  component-to-component comparison with intervals, straight from a phone
  video of the test bench.
- **Cycle-time and motion audit:** detect stalls, jerks and trajectory drift
  on a production line from an existing CCTV feed — no retrofit of sensors.
- **Vibration & oscillation:** damping ratios and dominant periods from a
  phone clip of a machine, using the logarithmic-decrement and
  golden-section-refined sinusoid periodogram modules.

### 🔬 Chemistry, biology, physics — the desktop sciences
- **Spectroscopy:** peak detection, isolated-Gaussian fitting with Student-t
  intervals, FWHM, integrated area, and Beer–Lambert calibration with slope /
  intercept intervals and inverse concentration prediction — from a CSV of a
  spectrum. (Validated on real internet-sourced Raman data.)
- **Enzyme kinetics:** Michaelis–Menten V<sub>max</sub>/K<sub>m</sub> via
  Levenberg–Marquardt with Jacobian-covariance and delta-method intervals.
- **Growth curves:** exponential rate, doubling time, logistic S-curve — with
  intervals (validated on classic Puromycin, DNase and ChickWeight datasets).
- **Radioactive decay & oscillation:** half-life with intervals;
  golden-section-refined periodogram with curvature intervals;
  logarithmic-decrement damping.
- **Astronomy:** least-squares sinusoid periodogram for unevenly sampled
  light curves with residual-bootstrap period intervals (validated on real
  TESS data).
- **Materials:** Young's modulus from stress–strain inside a caller-selected
  elastic window, with R² and intervals (validated on real ABS/HIPS/PLA
  tensile tests).
- **Earth science:** seasonal trend = linear trend + fixed-period harmonic
  with Student-t intervals for slope, amplitude and phase (validated on NOAA
  tide and CO₂-style series).
- **Neuroscience:** robust MAD spike detection with Poisson-approximate firing
  rates and ISI statistics (validated on BlueBrain eFEL traces).

### 🔍 Forensics, accident reconstruction & journalism
- Speed and acceleration estimates from existing footage (dashcam, CCTV)
  where the alternative is *no estimate at all* — but with the provenance a
  defensible analysis requires: exact frames used, method stated, scale
  assumptions explicit, limitations enumerated, and an immutable revision
  history so opposing experts can see exactly what was done and when.

### 🏥 Clinical & rehabilitation measurement
- Tremor frequency and regularity from a hand video; range-of-motion and gait
  speed from a markerless clip; posture oscillation periods — objective,
  repeatable digital biomarkers captured with the camera that already exists
  in the exam room. Metron's oscillator machinery (damped sinusoid fits,
  period ± SE, damping ratio) is exactly the analysis such markers need.

### 🧪 Chemistry teaching & reaction monitoring
- "Traffic-light" reaction videos become colour-kinetics curves: RGB/HSV/Lab
  trajectories, ΔE colour change, rate structure — with the same evidence
  discipline as every other Metron result.

### 📊 The meta-problem: decisions under uncertainty
Every one of the above feeds a decision — grade the lab, approve the batch,
advance the hypothesis, treat the patient, publish the number. Metron's
leverage is not just speed; it is **decision quality**:

- every number carries its uncertainty, so decisions can weigh it;
- every number carries its limitations, so failure modes are visible *before*
  they matter;
- every number links to the observations that produced it, so claims can be
  audited;
- and when the data cannot support the quantity, the system refuses — the
  single most valuable feature in measurement software.

---

## 3 · What Metron is — the architecture of an observation

```text
Observation channels                  Evidence & inference                 Products
─────────────────────                 ────────────────────                 ────────
video frames/tracks    ──┐
WAV audio envelopes    ──┼──▶  validated observations  ──▶  Rust mechanics kernel  ──┐
sensor / CSV series    ──┤            + evidence IDs       + scientific domains    ├──▶  world-state revisions (SQLite)
spectra / curves       ──┘                                   (chem/bio/physics/…)  │     + plausibility checks
                                                                                    └──▶  FastAPI · jobs · artifacts · world queries
```

Five layers, each replaceable:

1. **Observation channels** — video uploads, WAV audio envelopes, inline or
   CSV sensor series, spectra, growth curves, light curves, stress–strain
   traces. Everything is normalized into observations with stable IDs.
2. **Evidence layer** — every observation, measurement and event receives
   evidence IDs; claims cite them. The common-evidence projection guarantees a
   measurement can always resolve back to the frames or data rows behind it.
3. **Measurement kernel** — a deterministic **Rust kernel** (with a
   pure-Python mirror for portability) that performs the actual science: OLS
   fits with Student-t intervals, bounce detection, trajectory reflection,
   planar scale calibration, motion classification, and a validated
   `WorldModel` JSON codec. The backend actually used is reported in every
   result — never a silent fallback.
4. **Domain modules** — seven scientific domains plus mechanics, model
   comparison and experiment planning (details in §6), each with its own
   formulas, assumptions and limitations documented in its API contract and
   enforced by JSON schemas under `docs/schemas/`.
5. **World-state engine** — every completed analysis persists as an
   **immutable SQLite revision**. Re-running an analysis appends revision *n+1*
   with reason and metadata; prior evidence is never overwritten. Corrections
   improve the record without erasing history — the audit trail scientific
   work deserves.

The whole thing is served by a versioned FastAPI service (async jobs with
progress, artifact downloads, path confinement, API keys, security headers,
OpenAPI docs) with a Next.js reference console for interactive use.

---

## 4 · Deep dive: how the video analysis actually works

The video pipeline is Metron's flagship workflow — a complete
observation → world-model loop for Newtonian scenes. Here is what happens
between "upload a clip" and "peer-review-shaped numbers", and why each step
is built the way it is.

### 4.1 Ingestion & sampling
Videos are decoded with OpenCV and analysed on **proxy frames** (e.g. a
320-px working resolution) with coordinates scaled back to source resolution —
this is how Metron keeps 1080p/720p clips fast on CPU-only machines. Frame
stride, coverage and stop reasons are recorded in the result, so "99 frames
analyzed" always comes with the *why* (start offset, stride, tracking
degradation). Short clips, long clips, portrait phone video, and clips whose
codec behaves badly are all handled — with explicit warnings rather than
silent truncation.

### 4.2 Scene context (the only place AI is allowed near the numbers)
`POST /v1/lab/context` classifies the scene and suggests what to track. Local
heuristics (motion saliency, blob geometry, skin-fraction guards) run first
and always produce a candidate; an optional **OpenRouter vision model** may
re-rank candidates and name the object — but it is structurally restricted:

- the model only answers *"what should be tracked"* and *"which graph recipe
  from the fixed catalog fits"*; it never computes, adjusts or narrates a
  measured value;
- its selection is validated against local candidate boxes, and unusable
  responses degrade gracefully to local ranking **with a visible warning**;
- the provenance of the choice (`local_heuristics` vs `openrouter:<model>`)
  is surfaced in the UI before you press Analyze;
- results are cached per video/box so the Scene estimate, the frontend and
  the analysis job never run vision twice (the job reuses the cached context
  through an exact → bbox-less → start-zero key fallback chain).

This is the deliberate answer to "LLMs in science": let the model do the
*semantic* pointing, keep the *arithmetic* deterministic, testable and
CPU-only.

### 4.3 Tracking (replaceable perception)
Metron's tracker stack sits behind stable interfaces — template matching,
Lucas–Kanade optical flow, OpenCV MIL/KCF/CSRT, bright-blob detection, MOG2
motion with translation camera-motion compensation, an optional SAM 2
adapter, and Kalman + Hungarian + appearance-cue association for
**multi-object** scenes. The Video Lab's region tracker additionally:

- repairs isolated tracker **spikes** before kinematic fitting (one glitched
  frame otherwise invents a 50,000 px/s² acceleration spike — a bug class the
  suite explicitly regression-locks);
- records coverage and a `degraded` status when confidence drops, surfaced in
  the UI as "partial coverage" instead of a raw enum;
- warns when the selected box is dominated by skin tones — i.e. *"you may be
  tracking a hand, not the pendulum bob"* — because that is the single most
  common field failure of automated video measurement.

### 4.4 Kinematics with honest statistics
Positions become velocities and accelerations through **segmented quadratic
smoothing with windows clamped at impacts**, then OLS fits with Student-t
confidence intervals. Units stay in `px/s`, `px/s²` until a real scale exists
— pixel units are a *feature*, not an embarrassment: they are the truthful
answer in the absence of calibration, and every downstream consumer can see
that.

### 4.5 Model discrimination: arcs vs oscillators (no physics hallucination)
A bouncing ball and a pendulum both move up and down. Naive systems fit a
parabola to both — and produce a "free-flight gravity" for a pendulum, which
is flatly false. Metron discriminates:

- a **dominant-axis** analysis (velocity-based, not displacement-based)
  decides whether motion is ballistic, oscillatory, rolling or mixed;
- free-flight arcs are only accepted when they are *credible*: enough interior
  points, impact-clamped windows, arc-level R², and cross-arc consistency of
  fitted acceleration (pooled shared-acceleration fits with per-arc values
  reported);
- periodic motion routes to a **parametric damped-oscillator** fit instead —
  period with standard error, damping structure, and (when a pivot is fitted)
  `g = 4π²L/T₀²` with propagated uncertainty and a stated small-angle
  correction when the amplitude warrants it;
- the Physics tab shows both worlds: fitted `|a|` free flight with R² and arc
  count, *or* the oscillation period with fit R² — and explicitly says when
  ballistic arcs were skipped and why.

The suite locks this in with **ground-truth recovery tests**: synthetic
analytic tracks must recover known *g* and restitution; a rendered pendulum
with true period 0.9995 s must come back as **T = 0.9993 ± 0.0001 s** — and a
pendulum must *never* report free-flight gravity.

### 4.6 Restitution, bounces & impact physics
Bounce detection combines trajectory maxima with kernel arc hypotheses;
events carry statistical support (`confirmed` / `provisional`), never the word
"truth". Restitution is estimated two independent ways — pooled apex-height
ratio against a shared impact baseline (which avoids impact-frame centroid
bias) and local pre/post vertical-speed kernels — with the method, count and
per-impact values reported. Peak speed, median speed, impulse (when mass is
supplied) and momentum/energy states complete the mechanics picture.

### 4.7 Metrology: where SI units come from (and where they refuse to)
Every metric quantity needs a scale. Metron's chain of authority:

1. **User calibration** (reference length in pixels → metres) — highest
   authority; results become `calibrated`.
2. **User size reference** — you assert *"this box tightly wraps a tennis
   ball"*; Metron's 44-object standard catalogue (balls, coins, cards, A4,
   phones, door heights, petri dishes, …) supplies a nominal size **with its
   catalogue σ**, and the scale inherits that uncertainty. Works with zero
   vision involvement.
3. **Standard-object size prior from the vision model** — if the VLM names a
   catalogued object, the same catalogue fires automatically.

From the chosen scale, `si_convert` stamps every convertible measurement —
length, speed, acceleration, area, MSD rate, **momentum**
(`kg·px/s → kg·m/s`) and **energy** (`kg·px²/s² → kg·m²/s² ≡ J`) — with full
σ propagation (catalogue σ ⊕ pixel-localisation σ). The result-level
`si_estimation` block records `m_per_px`, its σ, the source, the exact basis
string ("tennis_ball nominal size 0.067 ± 0.0016 m spanning 95.0 px"), and
the limitations. The UI shows a dedicated **SI estimates card** with
value ± σ per quantity, a `calibrated` vs `estimate · not a measurement`
badge, and a clear unlock guide when no scale exists.

Two invariants make this trustworthy:

- **Metric units are never multiplied by the scale twice** — only pixel forms
  are convertible, and "already metric" detection is explicit (including
  `J` and `kg·m/s` forms that don't start with `m` — while seconds and hertz
  are *not* treated as evidence of calibration, because periods are always in
  seconds);
- **Mass is never guessed.** Without a supplied mass, momentum and kinetic
  energy are reported *indeterminate* (`value: null`) — not fabricated.

### 4.8 Plausibility guardrails (orders-of-magnitude sanity)
Derived gravity is compared with Earth surface gravity **in log space**:
`log10_divergence` = 0 means same order of magnitude, 1 means 10× off. When
the result is uncalibrated (`px/s²`) or the time base looks like frame
indices mislabelled as seconds, the result says so and names the systematic
cause and the remediation — instead of shipping a number that is quietly
100× wrong. This single guardrail addresses the classic "app result vs real
data" chasm.

### 4.9 Graphs: a fixed recipe catalog, computed locally
Graph selection chooses from a **fixed, documented recipe catalog**
(v–t, a–t, v–s loop, a–s, phase portrait, position/velocity/acceleration with
fit overlays, growth/log-growth, RGB/ΔE kinetics, log–log MSD, light curves,
phase folds, …) — the optional vision model may only pick *from the catalog*;
all plotted values are computed locally on CPU. Every graph carries its notes,
limitations, recommended-recipe flag, and CSV/SVG export. Clicking a point on
a time-axis graph seeks the video to that exact moment; every graph can be
opened in a **fullscreen overview panel** for close reading.

### 4.10 3D world reconstruction (honest by construction)
For static-camera clips, a **MiDaS v2.1 small monocular-depth prior** (ONNX,
CPU via onnxruntime, ~1–2 s) lifts a dense textured surface mesh to 3D and
projects the tracked trajectory through the same depth field — with temporal
keyframe interpolation so the object doesn't step between frames. Moving-camera
clouds are densified with optical-flow triangulation and exported as
**INRIA 3DGS gaussian-splat PLYs**, viewable in the built-in **WebGL2
gaussian-splat viewer** (`/v1/world3d/viewer`) as well as Blender, superSplat
and Spark. Depth is labelled `scale-arbitrary` everywhere it appears, camera
pose is reported, and the honest fallback (OpenCV SfM / bearing-only) is
flagged with its own limitations when a learned depth model is unavailable.
Heavy external adapters (VGGT/DUSt3R/MASt3R/COLMAP-class models,
LingBot-Map) plug in behind the same interface.

### 4.11 Artifacts you can actually use
Every job can emit `result.json`, `summary.txt`, `track.csv`, `overlay.mp4`
(the tracked box drawn on the frames), per-object CSVs, `splats.ply`, and
per-graph CSV/SVG exports. The console's Details tab shows the raw envelope;
Knowledge and History surfaces keep every analysis retrievable and re-openable
without re-analysis.

---

## 5 · The honesty layer — Metron's actual product

Most software optimizes for the *appearance* of answers. Metron optimizes for
**trustworthy** answers, which sometimes means answering "we can't know this
from this data". That is engineered in, not editorialized on:

| Mechanism | What it does |
|---|---|
| **Typed uncertainty** | Every quantified interval carries method, confidence level and assumptions; unquantified quantities are explicitly `uncertainty_status: not_quantified` — never implied. |
| **Status vocabulary** | `observed` / `estimated` / `calibrated_estimate` / `validated` / `indeterminate` — a measurement's epistemic grade is part of its data type. |
| **Indeterminate = `value: null`** | If the data cannot identify it (no mass → no momentum), the value is structurally null. The schema forbids confident nulls and confirmed events without quantified uncertainty. |
| **Evidence IDs** | Measurements and events cite the observations behind them; the projection guarantees resolvability. |
| **Limitations arrays** | Every result ships the conditions under which it fails — depth mismatch, catalogue variation, impact-timing sensitivity, non-rigid subjects. |
| **Immutable revisions** | World-state history is append-only; re-analysis never destroys the prior claim. |
| **Perception ≠ probability** | Tracker confidence scores are labelled provider diagnostics, not physical uncertainty; event status is statistical support, never ground truth. |
| **Correlation ≠ causation** | Cross-channel motion-correlation coefficients are labelled *descriptive* — temporal proximity never masquerades as physical coupling. |
| **AI containment** | The vision model selects targets and recipes from a fixed catalog; it cannot author numbers. Provenance of every selection is recorded. |

The test suite encodes these principles as executable contracts — including
adversarial stress regressions, Monte Carlo interval-coverage checks, and
schema validation of every persisted envelope.

---

## 6 · Domain breadth — one contract, many sciences

| Domain | Signature operations | What you get |
|---|---|---|
| 🧪 **Chemistry** | `spectrum`, `calibration` | Peak detection, Gaussian peak fits with Student-t intervals, FWHM, area; Beer–Lambert calibration with intervals and inverse prediction. |
| 🧬 **Biology** | `growth`, `michaelis_menten` | Exponential rate & doubling time with intervals; Michaelis–Menten via Levenberg–Marquardt with Jacobian-covariance/delta-method intervals. |
| ⚛️ **Physics** | `decay`, `oscillation` + mechanics | Half-life with intervals; golden-section-refined sinusoid periodogram with curvature intervals; logarithmic-decrement damping; full video kinematics/restitution/arc physics. |
| 🔭 **Astronomy** | `periodicity` | Least-squares sinusoid periodogram for uneven sampling, peak refinement, residual-bootstrap period intervals. |
| 🧱 **Materials** | `stress_strain` | Young's modulus, intercept, R² and intervals inside a caller-selected elastic window. |
| 🌍 **Earth** | `seasonal_trend` | Linear trend + fixed-period harmonic with Student-t/delta-method intervals for slope, amplitude, phase. |
| 🧠 **Neuroscience** | `spike_rate` | Robust MAD spike detection, Poisson-approximate firing rate, ISI statistics, spike events. |
| 🎯 **Mechanics** | video pipeline | Evidence-linked trajectories, OLS v/a with Student-t CIs, bounce hypotheses, gravity/restitution with intervals, multi-object tracking, overlays & artifacts. |
| 📊 **Model comparison** | `POST /v1/models/compare` | Linear/quadratic/exponential/power-law/sinusoid candidates with residuals, AIC/AICc/BIC, weights, ranking. |
| 🎯 **Experiment planning** | `POST /v1/experiments/plan` | Ranks uncertainty drivers; picks **D-/A-/c-optimal** next sampling times via Fisher information — the system tells you *what to measure next*. |
| 📐 **Uncertainty propagation** | `POST /v1/uncertainties/propagate` | Systematic + statistical error budgets (calibration, timing, AR(1) correlated tracking noise). |
| 🛰️ **Cross-modal alignment** | `align_channel` on `POST /v1/analyses` | WAV/sensor series aligned to track time with clock-offset correction, skew diagnostics, descriptive motion correlation. |

Cross-cutting services — model comparison, uncertainty budgets, experiment
planning — live in `metron_analysis/` and are available to every domain.

---

## 7 · Validation — why the confidence is earned

Metron does not ask to be trusted; it ships evidence:

| Suite | Result | Covers |
|---|---|---|
| Python test suite | **220 passing** | API contract & security, all domains, tracking, multi-object, Video Lab modes, world revisions, knowledge persistence, audio, plausibility, depth conditioning, **ground-truth physics recovery**, benchmark harness, Monte Carlo coverage, adversarial stress |
| Real-data validation | **33/33 across 9 domains** | Real Raman spectra, Puromycin/DNase/ChickWeight, Indometh, NOAA tide, sunspots, Mauna Loa CO₂, BlueBrain neuron traces, ABS/HIPS/PLA tensile tests, WAV fixtures |
| Frontier real-video | **5/5** | Real plant timelapse, chemical traffic-light, blocked pendulum, trackpy 1-µm latex spheres, MIT TESS light curve |
| Rendered ground-truth benchmark | **12/12** | Codec-aware rendered clips: tracking RMSE, gravity, restitution, bounce-interval recovery |
| Rust kernel tests | **53 passing** | OLS/Student-t, bounce detection, reflection, calibration, validation, JSON codec, CLI round-trips |
| Synthetic evaluation | **32/32** | Noise, irregular sampling, missing frames, ballistic, bounce; interval coverage |
| Validation corpus | **8/8 (13 cases)** | Synthetic kinematics + rendered blur/camera-motion/occlusion perturbations + calibration-error-budget Monte Carlo |
| Experiment planning | **6/6** | Planned D-optimal sampling beats random sampling (linear & quadratic designs) |
| Cross-modal experiment | **3/3** | Video-only event error 0.0250 s → fused **0.0000 s**; conflict scenario exposes disagreements |

**Real runs tell the same story.** On a synthetic pendulum whose ground truth
is T = 0.9995 s, Metron's damped-oscillator fit returns **0.9993 ± 0.0001 s**
with no free-flight gravity claimed anywhere. On a bouncing-ball clip with
known scale, the pooled ballistic fit recovers gravity to ~0.4% and
restitution across five arcs with per-impact values — on CPU, in seconds.

And the limits are stated as loudly as the wins: synthetic clips are not
real-world accuracy claims; reference benchmarks are only as good as their
annotations; size-prior scales are estimates (never measurements) unless the
user calibrated; monocular depth is scale-arbitrary. Honesty about limits is
part of the validation story, not an embarrassment in it.

---

## 8 · How Metron is different (the leverage, precisely)

| | Typical tracker (Tracker, Logger Pro, ImageJ) | Cloud "AI video analysis" | **Metron** |
|---|---|---|---|
| Input | Manual point-clicking, per session | Opaque upload | Box + mode; fully automatic context |
| Numbers | Bare values, analyst's units | Narrated, unauditable | Units, σ, method, evidence IDs, limitations — typed into the schema |
| Unidentifiable quantities | Silently assumed | Confidently invented | `indeterminate`, `value: null` |
| Physics model | Usually none / manual fitting | Black box | Arc-vs-oscillator discrimination, pooled fits, R², ground-truth locked |
| Scale | Manual ruler, easy to forget | Often guessed | Calibration → user size reference → catalogued prior, with σ propagation |
| AI's role | N/A | Computes & narrates | **Only** selects target/recipe from a fixed catalog; numbers are deterministic CPU |
| Reproducibility | File exports, lost context | Gone on re-run | Immutable revisions, schema-validated envelopes, versioned regression tracking |
| Cost / hardware | Licenses, lab carts, GPUs | Per-minute cloud | Free, open source, **CPU-only**, offline-capable |
| Breadth | One instrument | One vertical | Video + audio + sensors + 7 science domains + experiment planning, one contract |
| Next-step advice | None | None | Fisher-information D/A/c-optimal experiment planning |

**The compounding asset:** because every analysis lands in an append-only
world-state store with evidence links, Metron gets more valuable with use.
Today's pendulum clip and tomorrow's re-analysis with a better calibration
coexist as revisions; cross-analysis claims resolve; the knowledge layer
becomes a queryable history of *what was observed, what was concluded, and
why* — the beginning of a personal or institutional scientific record.

**The speed asset:** a workflow that was equipment + expertise + hours
becomes video + seconds on hardware you already own. When measurement is
cheap, people measure more — and measuring more is how better decisions are
made.

---

## 9 · Honest limits (read this part — it's why the rest is believable)

- **Size priors are estimates.** A catalogued object size with catalogue σ
  produces SI values labelled `estimate_not_measurement` — correct and useful,
  but not a calibrated instrument reading. For calibration-grade work, supply
  a reference length (or mass).
- **Monocular depth is relative.** 3D surfaces are labelled `scale-arbitrary`;
  gaussian-splat exports are for visualization, not metrology.
- **The vision model is advisory and optional.** When it is unreachable,
  local heuristics take over with a visible warning — and the user
  size-reference path keeps SI working regardless.
- **Non-rigid or camera-moving subjects get reliability warnings**, not
  trusted physics. The system is designed to under-claim rather than
  over-claim.
- **Synthetic/benchmark numbers are regression locks**, not field accuracy
  guarantees; broad annotated real-footage ground truth remains a documented
  corpus limit.
- **CPU-only by design** (no GPU required) trades some throughput for
  accessibility — and the pipeline is engineered around that constraint
  (proxy frames, cached context, model warm-starts).

---

## 10 · The stack, and where things live

```text
metron_video/        Tracking providers, multi-object association, audio envelopes, channels
metron_domains/      Chemistry · biology · physics · astronomy · materials · earth · neuroscience
metron_analysis/     Uncertainty budgets · model comparison · experiment planning
metron_pipeline/     Video Lab analysis · vision context · track analysis
metron_api/          FastAPI service · jobs · world-state SQLite · security/ops
crates/metron-kernel Rust measurement core (OLS, Student-t, bounces, calibration, WorldModel)
frontend/            Next.js reference console (Video Lab, History, Knowledge, Explore, Worlds)
docs/schemas/        Versioned result contracts (v1/v2/v3) enforced in CI
tests/               220 Python tests · 53 Rust tests · real-data & rendered benchmarks
```

**Stack:** Rust · Python 3.10+ · FastAPI · OpenCV · NumPy · SQLite ·
onnxruntime/MiDaS · Next.js/TypeScript — chosen for openness, CPU-friendliness
and auditability. No GPU required. No cloud required. No license server.

```sh
python -m pip install --editable ".[dev,api]"
metron-api                      # http://localhost:8000/docs
cd frontend && npm install && npx next dev   # reference console
```

---

## 11 · In one paragraph

Metron exists because the world does not lack observations — it lacks a
trustworthy path from observation to measurement. It solves the everyday
physics lab and the field biologist's missing ruler; the chemist's interval
and the astronomer's period; the QA restitution check and the clinician's
tremor biomarker; the forensic speed estimate and the student's first honest
error bar. It does so with a deterministic, schema-enforced, evidence-linked,
CPU-only pipeline where artificial intelligence is allowed to *point* but
never to *compute*, where missing information produces `null` rather than
fiction, and where every number can walk you back to the exact frames that
made it. In short: **Metron turns what you can see into what you can defend.**

---

*Built for evidence, not vibes.*
