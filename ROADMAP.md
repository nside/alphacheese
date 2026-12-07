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

## Milestone 1 — Declarative `curdl` Compiler, `stdlib/` & Reproducible Ingest (Complete, All-Python V0)

- [x] Harden ingest reproducibility (immutable commit SHAs, auto-fetch `data/raw/ref/` for `--rebuild-registries`, compile all 14/14 strains by default, optional `ALPHACHEESE_ASSET_MIRROR`)
- [x] Write `stdlib/` first-class `curdl` modules (`cultures.curdl`, `substrates.curdl`, `caves.curdl`, `classics.curdl`)
- [x] Hand-written S-expression lexer & span-aware parser (`(...)`, `[...]`, `:keywords`, attached SI unit literals like `20mm`, `14C`, `94%`, `0.05g-dw/L`, `35ppm`) in `py/alphacheese_py/curdl/`
- [x] Dimensional unit checker & deterministic SI normalizer (with exact file/line/col/span diagnostics, `%` and `mM` brine support, optional dry-salting `:nacl`)
- [x] Pure, total declarative evaluator (`use`, `def`, `culture`, `recipe`, `geometry`, `substrate`, `consortium`, `schedule`, time curves `ramp`/`pulse`/`every`, `guards`, Cartesian `sweep` with dotted path axes, static recursion/cycle rejection)
- [x] Trusted `stdlib/cultures.curdl` allowlist enforcement + mandatory food-safety guard validation
- [x] Ship `curdl check`, `curdl lock`, `curdl run`, and `curdl sweep` emitting canonical SHA-256 `manifest.json` directly executed by our 1D `highspy` simulator
- [x] Add `examples/` sweeps (including Quebec poutine curds) & verify all 5 classic cheeses from `stdlib/classics.curdl` end-to-end (`75/75` pytest, `0` ruff errors)

---

## Milestone 2 — Cross-Kingdom Discovery Sweep & Wet-Lab Shortlist (Complete)

- [x] Add purchasable starter culture mapping (`registry/commercial_cultures.toml` mapping all 14 allowlisted GEMs -> real vendor starter SKUs & 3 L inoculation notes)
- [x] Build Pareto novelty & desirability ranker (`py/alphacheese_py/rank/` + `curdl rank`):
  - Goldilocks novelty distance + inter-family bridging bonus (between known cheese families, not bizarre non-cheese space)
  - Desirable cheese-aroma OpenPOM descriptors vs. `NH3`/`H2S`/off-note defect penalties
  - Ecological stability & cross-feeding diversity metrics
  - Output `ranked_candidates.parquet` + hardware-agnostic **3 L wet-lab pilot batch cards**
- [x] Run first 24-recipe cross-kingdom discovery sweep (`examples/cross_kingdom_discovery.curdl` across 6 hybrid families & 4 shapes) and generate a Pareto-ranked wet-lab shortlist

---

## Milestone 3 — Longitudinal Calibration & Wet-Lab Feedback Loop (Next)

- [ ] Fit/cross-validate Layer A + Layer B time-series against open longitudinal datasets (`mi_cheese` Tier 1 1-year Cheddar CSV & INRAE TANGO HPLC)
- [ ] Add a structured wet-lab batch log schema (`pH` at 24h / 7d / 30d, rind/core observations, sensory descriptors, optional GC-MS)
- [ ] Build parameter-calibration script to update `registry/strain_kinetics.toml` from real pilot batch measurements

---

## Optional / Deferred (V0.2+)

- [ ] **Optional Rust port (`curdl` / `dfba-sim` with `highs` v2.4.0):** Keep the exact same `.curdl` grammar and `manifest.json` contract so porting either the compiler or simulator to Rust is straightforward if sweeps ever exceed Python `highspy`'s ~9,500 60-day trajectories/hour throughput on 16 cores.
- [ ] **Higher-order `curdl` combinators:** `fn`, `map`, `let`, `merge`, `linspace` with static recursion rejection.
- [ ] **Upgraded Olfaction & Roster:** Local Apple-Silicon PyTorch Geometric `pom-mix` mixture model; AGORA2 models (*L. helveticus*, *L. mesenteroides*); *Aspergillus oryzae* `iWV1314` MNX exchange mapping; 2D axisymmetric wheel geometry.
