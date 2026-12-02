# Fast neural surrogate for solid-particle stratospheric aerosol injection

This project is a CPU-only demonstration of a simplified latitude–altitude aerosol simulator, a generated simulation dataset, neural and tree-based surrogates, and surrogate-guided injection-strategy search. It is designed to make it quick to explore how latitude, altitude, particle size, material, season, and injection rate interact—not to make climate predictions or recommend deployment. **This is not a calibrated climate model.**

![Hero: simulator aerosol field and surrogate forcing predictions](results/hero.png)

### Headline measured results

| Metric | Full-pipeline result |
|---|---:|
| Single-query speedup | 73.1× |
| Measured 10,000-scenario surrogate throughput | 357,429 scenarios/s |
| Forcing ID test RMSE / conformal coverage | 0.1952 W/m² / 92.75% |

These are measurements from the generated full dataset and model run described below. OOD forcing coverage is lower (77.46%); the intervals are not reliable at nominal coverage outside the training distribution.

## Why this problem matters

Exploring an intervention design space with a detailed atmospheric model can be expensive. A fast surrogate can screen many combinations, expose trade-offs, and identify cases worth checking in a reference simulator. Here, the surrogate is explicitly paired with true-simulator verification, out-of-distribution (OOD) testing, and uncertainty checks so that fast predictions are not mistaken for reliable ones.

## Quick start

Requires Python 3.10+ and GNU Make. On Windows, install a Make executable (for example `winget install --id ezwinports.make --scope user`) and reopen the terminal so it is on `PATH`.

```sh
make setup
make all       # quick 500-run dataset, training, optimization, evaluation, tests
make demo      # starts the Streamlit app after training
```

`make all` also installs dependencies. To run the full-sized workflow, run these in order:

```sh
make setup
make data      # 5,000 deterministic simulation runs
make train
make optimize
make evaluate
make test
make demo
```

`make data` and `make train` use full settings; the `--quick` flags used by `make all` select a 500-run dataset and shorter training. Dataset generation uses a seeded Latin hypercube and a four-process pool by default. Change its worker count with `python -m sai.dataset --workers N`; change the number of runs with `--count N`. Generated datasets, checkpoints, metrics, and figures are written to `results/`.

GNU Make does not accept a trailing `--quick` option; `make all` is the quick-mode target and passes `--quick` to the data and training commands.

## Limitations

- The simulator is an educational 2-D latitude–altitude model, not a calibrated climate or chemistry-climate model.
- Circulation, seasonal forcing, and diffusion are prescribed; weather, longitude, clouds, ozone chemistry, aerosol-water interactions, and ocean/surface feedbacks are omitted.
- Particles are spherical, with simplified Stokes-Cunningham settling and equal-size Brownian coagulation in discrete bins; plume behavior, nucleation, condensation, and cross-bin collisions are not represented.
- Visible forcing uses a single wavelength and a linear AOD approximation. Infrared heating uses assumed coefficients and a fixed upward flux; neither is calibrated against GCM results.
- Training and OOD coverage are finite: forcing, heating, and lifetime intervals under-cover on the held-out OOD set, and optimization candidates require simulator verification.
- The optimizer searches a finite candidate pool and does not establish a safe or global optimum. No output is a deployment recommendation.

## Architecture

```text
Injection design
      |
      v
2-D split-operator simulator ----> Latin-hypercube runs + held-out OOD cases
      |                                         |
      |                                         v
      |                              5-member scalar MLP ensemble + GBM
      |                              FNO field decoder + CNN baseline
      |                                         |
      +<------ true verification <---- constrained Bayesian search
                                                |
                                                v
                                      Streamlit surrogate explorer
```

The default grid is 36 latitude cells by 20 altitude cells (15–35 km) and 8 logarithmically spaced particle-radius sections (20 nm–1 μm). Each run injects a three-month seasonal pulse that repeats yearly, spins up the model, and reports final-year means. The training input encodes latitude, altitude, log-rate, material, injected radius, and month; scalar outputs are shortwave forcing, layer-mean absorbed IR power, lifetime, and mass-weighted effective radius. A derived layer-mean temperature tendency is also shown in K/day. The field models predict the latitude–altitude aerosol mass distribution.

The field model is a compact pure-PyTorch Fourier Neural Operator (FNO); the CNN decoder is its spatial baseline. Five independently seeded MLPs form the scalar ensemble. Optuna TPE is used when BoTorch is unavailable (as on Python 3.14); BoTorch is preferred when installed, with a scikit-learn Gaussian-process expected-improvement fallback if neither optimizer package is available. MiePython is used for visible-band extinction when available; otherwise a simple analytic approximation is used.

## Results from the executed full pipeline

These are measurements from the full 5,000-run dataset and trained models, generated by `python -m sai.dataset`, `python -m sai.train`, `python -m sai.optimize`, `python -m sai.benchmark`, and `python -m sai.evaluate`. Machine-dependent timings are from this run. They are demonstration results, not climate predictions.

| Measurement | Observed |
|---|---:|
| Runs / train / validation / calibration / ID test / OOD | 5,000 / 2,788 / 398 / 398 / 400 / 1,016 |
| Surrogate single query (scalar ensemble + FNO, 100 calls) | 1.545 ms |
| True simulator, sequential mean over 20 random runs | 0.1130 s/scenario |
| Measured single-query speedup | 73.1× |
| 10,000 scalar predictions, measured as one batch | 0.02798 s (357,429 scenarios/s) |
| One-time dataset generation + model training | 396.69 s |
| Minimum queries to amortize data generation and training | 3,560 |
| Tropical 20 km lifetime check | 1.893 years |
| Relative mass-budget residual | 0 |
| Coarse-vs-fine grid forcing difference | 0.0689 W/m² |
| Silica/calcite absorbed-power ratio at equal burden and size distribution | 10.00× |
| Mass-weighted mean altitude for a 20 km injection | 22.22 km (lower boundary: 15 km) |

The measured 10,000-scenario surrogate batch took 0.02798 s (357,429 scenarios/s). The measured single-query comparison was 1.545 ms for the combined scalar ensemble and FNO versus 0.1130 s per simulator run (73.1×). Our simplified simulator is cheap, so absolute savings are modest; the method matters for expensive 2-D/3-D models, where the one-time training cost is amortized over far more valuable queries. Dataset-generation and ensemble-training time are measured by the pipeline and summed below; the reported break-even uses the combined single-query cost. The earlier demo timing (about 33 ms, 0.289 s, 8.8×) is not a controlled before/after measurement on identical hardware state. Only after these measured results, the 10,000-run simulator figure is shown as a **linear extrapolation from 20 runs using two multiprocessing workers**, not an execution of that many simulator runs. The surrogate sweep batches scalar inference only; the single-query measurement includes the FNO field prediction.

| Amortization measurement | Observed |
|---|---:|
| Dataset generation time | 254.34 s |
| Training time (all ensemble members and other models) | 142.35 s |
| One-time data + training cost | 396.69 s |
| Break-even query count | 3,560 |

The break-even is the first integer `N` satisfying `C + N × t_surrogate < N × t_simulator`, where `C` is measured data-generation plus training time; equivalently, `floor(C / (t_simulator − t_surrogate)) + 1` when simulator time exceeds surrogate time. It does not include software installation or optimization costs.

The extrapolated two-worker simulator time for 10,000 scenarios is **914.0 s**, or **32,669×** the measured 0.02798 s scalar batch. It is presented only as a linear extrapolation from 20 measured simulator runs.

The warmed batched scalar ensemble throughput was measured as follows:

| Batch size | Mean batch time | Throughput |
|---:|---:|---:|
| 1 | 0.664 ms | 1,507 scenarios/s |
| 100 | 1.012 ms | 98,808 scenarios/s |
| 1,000 | 3.461 ms | 288,895 scenarios/s |
| 10,000 | 27.978 ms | 357,429 scenarios/s |

`results/benchmark.json` contains the repeat counts, per-batch timings, sequential and multiprocessing simulator timing, and explicit sweep extrapolation note. `python -m sai.benchmark` regenerates it and `results/benchmark.png`.

### Split-conformal uncertainty

An absolute-residual split-conformal interval is calibrated on 398 held-out calibration runs, separate from training and test. Ensemble SD remains a diagnostic only. At nominal 90% coverage, ID test coverage is within five percentage points for every target. The same calibration widths are evaluated without adjustment on the OOD set; **OOD undercoverage is substantial for forcing, heating, and lifetime, so these intervals should not be trusted as 90% OOD coverage.** No tuning was performed to make OOD coverage look better.

Conformal intervals provide marginal coverage over the full input range, so a single query can have a much smaller actual error than the interval half-width.

| Target | 90% half-width | ID coverage | ID mean width | OOD coverage | OOD mean width |
|---|---:|---:|---:|---:|---:|
| Forcing (W/m²) | 0.3260 | 92.75% | 0.6521 | 77.46% | 0.6521 |
| Layer absorbed IR power (W/m²) | 5.682 × 10⁻⁴ | 92.75% | 1.136 × 10⁻³ | 72.93% | 1.136 × 10⁻³ |
| Lifetime (years) | 0.08376 | 91.00% | 0.1675 | 79.63% | 0.1675 |
| Effective radius (nm) | 32.43 | 90.00% | 64.87 | 93.90% | 64.87 |

For the fixed silica scenario (0° latitude, 20 km, 5 Tg/year, injected radius 100 nm), the current demo comparison reports true − surrogate differences of +0.0531 W/m² forcing, −6.39 × 10⁻⁵ W/m² absorbed power, +0.0636 years lifetime, and +0.744 nm effective radius. All four true values fall inside their displayed 90% intervals for this example. Lifetime ensemble SD is 0.0116 years; ensemble spread alone remains unreliable, covering only 41.0% of ID lifetime test points in the nominal 90% diagnostic.

### Heating proxy

For each latitude–altitude grid cell intersecting 15–25 km, the simulator computes aerosol optical depth `tau_ij = kappa * mass_ij / area_i`, applies Beer–Lambert absorption of an assumed 240 W/m² upward IR flux through the layer, then calculates local tendency as `absorbed_flux_ij / (rho(z_j) * dz_j * cp) * 86400` K/day. Here `rho(z_j)` is the local reference-atmosphere density and `cp = 1004 J/(kg K)` is applied per cell. The whole-grid global mean is the air-mass-weighted mean over the complete 15–35 km grid, including zero-heating cells above 25 km; the layer mean is weighted over 15–25 km only. The peak is the maximum cell rate in the final-year mean field. The global average is necessarily smaller than the localized peak.

The coefficients are silica **1.0 m²/kg** and calcite **0.1 m²/kg**. These are order-of-magnitude assumptions representing the qualitative finding that silica is more absorbing in the thermal IR, not calibrated or measured values. The equal-burden, equal-size test confirms the expected contrast without tuning: the measured whole-grid global-mean ratio is **9.9998×**, layer-mean ratio is **9.9998×**, and peak-rate ratio is **9.9996×**. In the 5 Tg/year reference runs the measured peak heating rates are **0.003026 K/day** for silica and **0.0003036 K/day** for calcite (ratio **9.9656×**); their whole-grid global means are **0.0003944** and **0.00004006 K/day**, and 15–25 km layer means are **0.0004984** and **0.00005062 K/day**, respectively. **Absolute heating rates are not calibrated against published GCM results.**

### Forcing audit and simulator sanity checks

The reproducible audit is `python scripts/debug_forcing.py`. For silica injected at 0°, 20 km, 5 Tg/year, and 100 nm:

#### Sanity checks vs literature orders of magnitude

| Check | Measured / model result | Order-of-magnitude comparison |
|---|---:|---|
| Silica MEE at the 187 nm radius bin | 3.146 m²/g | A few m²/g for optically efficient submicron particles |
| Silica MEE at the 327 nm radius bin | 4.127 m²/g | A few m²/g for optically efficient submicron particles |
| Global-mean AOD, fixed 5 Tg/year case | 0.08809 | Near the ∼0.1 aerosol optical-depth scale |
| Forcing at AOD 0.08809 | −2.202 W/m² | `−25 × AOD`; AOD 0.1 gives −2.5 W/m², a rough Pinatubo-scale cross-check |
| Burden vs. injection rate × lifetime | 14.298 vs. 14.298 Tg | Steady-state mass budget agrees in this simulator |
| Mass-weighted radius, injected at 100 nm | 236.65 nm | Grows under coagulation, but not to the prior ∼460 nm result |

These are comparisons of model outputs with broad optical/radiative orders of magnitude, not validation against observations.

The simulator grid is ordered from 15.5 km upward to 34.5 km. In the fixed 20 km injection run, the altitude-integrated mass profile peaks at 21.5 km—not at the bottom cell; the 15.5 km cell contains 2.61% of the burden, and mass-weighted mean altitude is 22.22 km. The lower boundary is an outflow sink for downward sedimentation, not a reflecting boundary. This confirms the field plot's vertical orientation and that the test burden is not trapped in the lowest cell.

| Quantity in the fixed silica scenario | Measured |
|---|---:|
| Steady burden | 14.298 Tg |
| Injection rate × measured lifetime | 14.298 Tg |
| Mass-weighted effective radius | 236.65 nm |
| Global-mean, altitude-integrated AOD | 0.08809 |
| Forcing from the corrected response | −2.202 W/m² |
| Old forcing response applied to the same AOD | −0.00704 W/m² |

The stale browser process, before restart, displayed −0.003583 W/m² for the same simulator comparison. Inspection found the forcing response `−2(1−exp(−0.04 AOD))` strongly suppressed its magnitude; the replacement is the stated, deliberately simple `forcing ≈ −25 × AOD` W/m² approximation. The code computes per-bin mass-extinction efficiency in m²/kg (divide by 1,000 for m²/g), sums mass over altitude to obtain column mass, divides by spherical latitude-cell area (including cosine-latitude weighting), then applies MEE and global/seasonal weighting. For example, MEE is 3.146 m²/g at the 187 nm bin and 4.127 m²/g at 327 nm, an order of a few m²/g; AOD 0.1 maps to approximately −2.5 W/m² in this linear cross-check. This is an order-of-magnitude sanity check, not radiative-transfer calibration.

The earlier 460 nm effective-radius symptom also exposed a coagulation implementation error: cell-total number density was used for every size bin, and sequential transfers let newly moved mass collide again in the same step. The corrected calculation uses size-bin number density and accumulates transfers from a pre-step state. At 5 Tg/year the measured effective radius is now 236.65 nm. A rate check gives 255.13 nm at 10 Tg/year versus 389.06 nm at 50 Tg/year, while absolute forcing efficiency falls from 0.2987 to 0.2605 W/m² per Tg/year. The direction of that size-growth trend is qualitatively consistent with SAI modeling literature (including Niemeier & Timmreck, 2015), but the modeled solid-particle values are not calibrated against that work.

`python scripts/debug_heating.py` prints the 0° latitude, 20 km, 5 Tg/year, 100 nm scenario for both materials. The old diagnostic returned a column-mass-times-coefficient number while labelling it W/m²: silica was 2.803 × 10⁻⁵ and calcite 2.788 × 10⁻⁶. Those numbers were not power or a temperature rate. The previously displayed silica value near 0.0005 K/day was the 15–25 km layer mean, not the peak. The revised diagnostic applies Beer–Lambert absorption sequentially over altitude cells and uses each cell's reference-air density and heat capacity to produce a local K/day tendency; it then reports the global air-mass-weighted mean and the maximum grid-cell rate. The updated 5 Tg/year silica run has a 0.0004984 K/day layer mean and a 0.003026 K/day peak.

| Material (same 5 Tg/year scenario) | Burden | Effective radius | IR coefficient (assumption) | Absorbed layer IR power | Whole-grid mean | 15–25 km layer mean | Peak-cell heating |
|---|---:|---:|---:|---:|---:|---:|---:|
| Silica | 14.298 Tg | 237.50 nm | 1.0 m²/kg | 0.005299 W/m² | 0.0003944 K/day | 0.0004984 K/day | 0.003026 K/day |
| Calcite | 14.221 Tg | 225.06 nm | 0.1 m²/kg | 0.0005382 W/m² | 0.00004006 K/day | 0.00005062 K/day | 0.0003036 K/day |

The two independently simulated 5 Tg/year cases give global-mean and peak-rate ratios of 9.8468× and 9.9656× because their burdens and size distributions differ slightly. This diagnostic is physically unit-consistent but is not a calibrated radiative model. The optimization heating cap is **0.002 W/m² of area-mean absorbed power in the 15–25 km layer**. This illustrative screening threshold is not a safety limit or empirical climate constraint.

### Predictive accuracy and optimization

Scalar RMSE is in each target's natural units:

| Target | ID RMSE | OOD RMSE |
|---|---:|---:|
| Forcing (W/m²) | 0.1952 | 0.3745 |
| Layer absorbed IR power (W/m²) | 3.750 × 10⁻⁴ | 8.810 × 10⁻⁴ |
| Lifetime (years) | 0.05314 | 0.07003 |
| Effective radius (nm) | 18.65 | 16.56 |

The OOD set is the union of runs with rate ≥42 Tg/year or absolute latitude ≥50°, held out from fitting. On ID tests, normalized RMSE was 0.1377 for the scalar MLP ensemble and 0.1123 for the GBM baseline; field normalized RMSE was 0.193 for FNO and 0.452 for CNN. Thus the neural models do not outperform every baseline.

Optuna TPE searched a finite candidate pool under the 0.002 W/m² layer absorbed-power cap, and the top five candidates per material were re-run in the simulator. The best silica candidate predicted −0.6636 W/m² and verified at −0.5057 W/m² (absolute disagreement 0.1578 W/m²); the best calcite candidate predicted −0.9051 W/m² and verified at −0.7449 W/m² (disagreement 0.1603 W/m²). These errors are material and the search does not establish a reliable global optimum.

Figures below are created by the evaluation code from generated data and actual model/simulator outputs.

### Predicted vs. true scalar targets

![Predicted versus true scalar targets](results/predicted_vs_true.png)

### Field prediction and absolute-error maps

![Aerosol field and FNO error maps](results/field_error_maps.png)

### Measured runtime

![Batched surrogate benchmark and simulator extrapolation](results/benchmark.png)

### Model and data-size comparisons

![Normalized error comparison and accuracy versus training size](results/model_comparison.png)

### ID vs. OOD and uncertainty calibration

![ID versus OOD error](results/id_vs_ood.png)

![Split-conformal ID and OOD uncertainty calibration](results/calibration.png)

### Validation and optimized proposals

![Simulator sanity and convergence checks](results/validation.png)

![Predicted Pareto proposals and true-simulator verification](results/pareto_verified.png)

## Detailed assumptions

- **Educational, not predictive:** no parameter is calibrated against observations or a chemistry-climate model. The forcing and heating equations are proxies, not estimates suitable for policy or deployment.
- **Reduced geometry:** the model has latitude and altitude only; it has no longitude, resolved weather, clouds, ozone chemistry, aerosol-water interactions, or explicit coupling to the ocean or surface climate.
- **Transport:** a prescribed residual-circulation streamfunction supplies tropical ascent, poleward flow, high-latitude descent, and a seasonal amplitude modulation. Monthly operator splitting uses conservative upwind transfers with capped donor fractions. Eddy diffusivities are fixed at 5 × 10⁵ m²/s horizontally and 0.25 m²/s vertically. Latitude and top boundaries are closed; settling through the 15 km lower boundary is the only removal process.
- **Injection:** the source is distributed with fixed Gaussian widths of 7° latitude and 1.2 km altitude. Three equal monthly pulses per year sum to the requested annual rate; there is no plume-scale or local injection model.
- **Sedimentation:** spherical particles use Stokes terminal velocity with a Cunningham slip correction derived from an exponential reference air-density profile (7.5 km scale height). Air viscosity and particle density are held fixed with altitude; non-spherical particle drag is omitted.
- **Coagulation:** Brownian self-collisions use equal-size section kernels and move colliding mass conservatively to a larger discrete radius section. The representation omits cross-section collision products, nucleation, condensational growth, chemistry, and size-distribution moments between bins.
- **Optics and forcing:** visible extinction is evaluated at one wavelength (550 nm) using MiePython or a simple analytic fallback. Global forcing uses area and seasonal insolation weighting and the approximate linear response −25 × AOD; this is only an order-of-magnitude cross-check, not full radiative transfer. Spectral forcing, clouds, longwave feedbacks, and radiative saturation are absent.
- **Heating proxy:** this diagnostic estimates Beer-Lambert absorption of an assumed 240 W/m² upward IR flux in a 15–25 km layer. It computes a local heating tendency with each altitude cell's reference air density and cp = 1004 J/(kg K), then reports an air-mass-weighted global mean and a peak cell rate. The IR mass absorption coefficients (silica 1.0 m²/kg, calcite 0.1 m²/kg) are order-of-magnitude assumptions based on qualitative findings that silica absorbs much more strongly in the thermal infrared than calcite; they are not calibrated measurements. Absolute heating rates are not calibrated against published GCM results. The 0.002 W/m² optimization cap is a demonstration screening choice, not a safety threshold. The model omits spectral transfer, IR scattering, clouds, and material-property variability.
- **Runtime comparison:** surrogate timings are measured on warmed CPU models; simulator throughput is measured from 20 random three-year scenarios. The 10,000-scenario true-simulator runtime is an explicitly labelled two-worker linear extrapolation, not a run of that size. The scalar-only batch sweep and combined scalar-plus-FNO single-query timing are different workloads.
- **Surrogates and uncertainty:** quick mode uses 500 runs and abbreviated training; full mode uses 5,000. Conformal intervals attain approximately nominal coverage on the held-out ID test set, but OOD coverage is below nominal for forcing, heating, and lifetime. Errors and optimization disagreement remain nonzero, and this training set is too small to establish reliable climate behavior.

## How to extend this with a production-grade model

Replace the prescribed circulation and proxy radiation with a validated 2-D or 3-D chemistry-climate model; include plume-resolved source terms, observed meteorology, aerosol chemistry and interactions, spectral radiative transfer, ozone and hydrological responses, and a documented material-property database. Calibrate and validate against laboratory measurements, field observations, and model intercomparisons. Generate training data across model uncertainty and boundary conditions, use nested OOD evaluation and calibrated uncertainty methods, then verify every optimization proposal with the production model and independent reviewers. The present code is only a software/method prototype for that workflow.

## References

- Crutzen, P. J. (2006). “Albedo enhancement by stratospheric sulfur injections: A contribution to resolve a policy dilemma?” *Climatic Change*, 77, 211–220. [doi:10.1007/s10584-006-9101-y](https://doi.org/10.1007/s10584-006-9101-y)
- Dykema, J. A., Keith, D. W., & Anderson, J. G. (2016). “Stratospheric solar geoengineering without ozone loss.” *Proceedings of the National Academy of Sciences*, 113(52), 14910–14914. [doi:10.1073/pnas.1615572113](https://doi.org/10.1073/pnas.1615572113)
- Niemeier, U., & Timmreck, C. (2015). “What is the limit of climate engineering by stratospheric injection of SO₂?” *Atmospheric Chemistry and Physics*, 15, 9129–9141. [doi:10.5194/acp-15-9129-2015](https://doi.org/10.5194/acp-15-9129-2015)

Deployment steps are in [DEPLOY.md](DEPLOY.md); references are also listed in [CITATION.md](CITATION.md).
