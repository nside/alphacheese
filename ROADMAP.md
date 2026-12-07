# AlphaCheese (`curdl`) Roadmap

A practical, staged roadmap from pure-software screening to wet-lab pilot cheesemaking and closed-loop calibration.

---

## Phase 0 — Spike 0: Biology, Physics & Olfaction Proof (Complete)

- [x] Curate & live-verify 14 food-safe GEMs across 3 safety tiers (`registry/gras_allowlist.toml`)
- [x] Build offline SBML -> Parquet sparse IR compiler with dual-field `MNXM` extraction and documented minimal patches (`py/alphacheese_py/ingest/`)
- [x] Build 1D stretched-grid Crank-Nicolson + persistent warm-started `highspy` L1-pFBA engine (`py/alphacheese_py/sim/`)
- [x] Add Layer B secondary aroma kinetics + 2-phase water/fat $\log P$ partitioning + Sander v5.0.0 $K_{aw}(T)$ + pH-speciated headspace `NH3`
- [x] Integrate precomputed 256-D OpenPOM embeddings (`catalogue.npz`) + audited `registry/cheese_odorants.csv` + quantitative SIDA/OAV `registry/cheese_landmarks.json`
- [x] Pass all 4 verification gates (`22/22` pytest, `0` ruff errors):
  - **Gate 1:** 24h *L. lactis* acidification (`pH 6.65 -> 5.15`, `ΔLac/ΔLcts = 3.80 <= 4.0`, zero negative mass)
  - **Gate 2:** Two-stage rind succession (*L. lactis* -> *D. hansenii* deacidification -> `343x` *B. linens* bloom + negative control)
  - **Gate 3:** 5/5 cheese family landmark calibration in OAV-weighted OpenPOM space
  - **Gate 4:** Warm-start HiGHS benchmark (`3.58 s` per 60-day run, `32.2x` speedup, `1e-11` pH determinism, `~158` traj/min live on 16 cores)

---

## Milestone 1 — Declarative Rust `curdl` Compiler & CLI (Next)

- [ ] Scaffold Rust workspace (`crates/curdl`, `crates/curdl-schema`)
- [ ] Hand-written S-expression lexer & span-aware parser (`(...)`, `[...]`, `:keywords`, attached SI unit literals like `20mm`, `14C`, `94%`, `0.05g-dw/L`, `35ppm`)
- [ ] Dimensional unit checker & deterministic SI normalizer (with exact file/line/col/span diagnostics)
- [ ] Pure, total declarative evaluator (`def`, `recipe`, `geometry`, `substrate`, `consortium`, `schedule`, time curves `ramp`/`pulse`/`every`, `guards`, Cartesian `sweep` with dotted path axes)
- [ ] `registry/gras_allowlist.toml` SHA-256 verification + mandatory food-safety guard enforcement
- [ ] Ship `curdl check` and `curdl lock` emitting canonical SHA-256 `manifest.json` consumable directly by `alphacheese` Python runner
- [ ] Add reference recipes & sweeps in `examples/` + deterministic provenance tests

---

## Milestone 2 — Cross-Kingdom Discovery Sweep & Wet-Lab Shortlist

- [ ] Wire `alphacheese run-manifest <manifest.json>` and `alphacheese sweep <sweep_dir>` (16-core `ProcessPoolExecutor` using locked `curdl` manifests)
- [ ] Add purchasable starter culture mapping (`registry/commercial_cultures.toml` mapping allowlisted GEMs -> real vendor starter SKUs & inoculation notes)
- [ ] Build Pareto novelty & desirability ranker (`py/alphacheese_py/rank/`):
  - Goldilocks novelty distance (between known cheese families, not bizarre non-cheese space)
  - Desirable cheese-aroma OpenPOM axes vs. `NH3`/`H2S`/rancidity defect penalties
  - Ecological stability & cross-feeding diversity metrics
  - Output `ranked_candidates.parquet` + human-readable **wet-lab pilot batch cards**
- [ ] Run first cross-kingdom discovery sweep (e.g., alpine/bloomy, washed/propionic, yeast/adjunct hybrids) and generate a 10–20 recipe wet-lab shortlist

---

## Milestone 3 — Longitudinal Calibration & Wet-Lab Feedback Loop

- [ ] Fit/cross-validate Layer A + Layer B time-series against open longitudinal datasets (`mi_cheese` Tier 1 1-year Cheddar CSV & INRAE TANGO HPLC)
- [ ] Add a structured wet-lab batch log schema (`pH` at 24h / 7d / 30d, rind/core observations, sensory descriptors, optional GC-MS)
- [ ] Build parameter-calibration script to update `registry/strain_kinetics.toml` from real pilot batch measurements

---

## Optional / Deferred (V0.2+)

- [ ] **Rust `dfba-sim` port (`highs` v2.4.0):** Only needed if sweep sizes exceed Python `highspy`'s ~9,500 60-day trajectories/hour throughput on 16 cores.
- [ ] **Higher-order `curdl` combinators:** `fn`, `map`, `let`, `merge`, `linspace` with static recursion rejection.
- [ ] **Upgraded Olfaction & Roster:** Local Apple-Silicon PyTorch Geometric `pom-mix` mixture model; AGORA2 models (*L. helveticus*, *L. mesenteroides*); *Aspergillus oryzae* `iWV1314` MNX exchange mapping; 2D axisymmetric wheel geometry.
