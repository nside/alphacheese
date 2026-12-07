# AlphaCheese (`curdl`) Roadmap

A staged, simulation-to-reality roadmap from pure-software screening to bootstrapped calibration, multimodal cheese physics, and closed-loop wet-lab mastery.

---

## Milestone 0 — Spike 0: Biology, Physics & Olfaction Proof (Complete)

- [x] Curate & live-verify 14 food-safe GEMs across 3 safety tiers (`registry/gras_allowlist.toml`)
- [x] Build offline SBML -> Parquet sparse IR compiler with dual-field `MNXM` extraction and documented minimal patches (`py/alphacheese_py/ingest/`)
- [x] Build 1D stretched-grid Crank-Nicolson + persistent warm-started `highspy` L1-pFBA engine (`py/alphacheese_py/sim/`)
- [x] Add Layer B secondary aroma kinetics + 2-phase water/fat $\log P$ partitioning + Sander v5.0.0 $K_{aw}(T)$ + pH-speciated headspace `NH3`
- [x] Integrate precomputed 256-D OpenPOM embeddings (`catalogue.npz`) + audited `registry/cheese_odorants.csv` + quantitative SIDA/OAV `registry/cheese_landmarks.json`
- [x] Pass all 4 verification gates (24h acidification & carbon conservation, two-stage rind succession + negative control, 5/5 OpenPOM cheese family landmark calibration, and warm-start HiGHS 60-day throughput benchmark)

---

## Milestone 1 — Declarative `curdl` Compiler, `stdlib/` & Cheese Shapes (Complete)

- [x] Harden ingest reproducibility (40-char immutable commit SHAs, auto-fetch `data/raw/ref/` for `--rebuild-registries`, compile all 14/14 strains by default, optional `ALPHACHEESE_ASSET_MIRROR`)
- [x] Write `stdlib/` first-class `curdl` modules (`cultures.curdl`, `substrates.curdl`, `caves.curdl`, `classics.curdl`)
- [x] Hand-written S-expression lexer, span-aware parser, dimensional SI unit checker, and pure/total evaluator (`use`, `def`, `culture`, `recipe`, `geometry`, `substrate`, `consortium`, `schedule`, time curves `ramp`/`pulse`/`every`, `guards`, Cartesian `sweep`, static recursion/cycle rejection) in `py/alphacheese_py/curdl/`
- [x] Add exact 1D parallel-inset finite-volume cheese shapes (`wheel`, `log`, `sphere`, `brick`, `pyramid`, `plug-1d`) preserving exact $S/V$ ratio and wheel mass
- [x] Enforce trusted `stdlib/cultures.curdl` allowlist & mandatory food-safety guards, shipping `curdl check`, `curdl lock`, `curdl run`, and `curdl sweep` with deterministic SHA-256 `manifest.json` lockfiles

---

## Milestone 2 — Cross-Kingdom Discovery Sweep & Pilot Batch Cards (Complete)

- [x] Map all 14 allowlisted GEMs to purchasable commercial starter SKUs & 3 L dosing notes (`registry/commercial_cultures.toml`)
- [x] Build Pareto Goldilocks novelty & desirability ranker (`py/alphacheese_py/rank/` + `curdl rank`) emitting `ranked_candidates.parquet`, `shortlist_summary.json`, and hardware-agnostic **3 L wet-lab pilot batch cards**
- [x] Run 24-candidate cross-kingdom discovery sweep (`examples/cross_kingdom_discovery.curdl` across 6 hybrid families & 4 shapes)

---

## Milestone 3 — Anti-Wireheading Physics Hardening & `curdl.api` (Complete)

Hardened the simulator, safety guards, olfactory scaling, and ranker against adversarial optimization exploits before attaching any autonomous search loop:

- [x] **Predictive-microbiology pathogen hurdle:** Added interactive Mejlholm–Dalgaard + Jameson *L. monocytogenes* / *S. aureus* growth guard + aged `S/M >= 1.50%` hurdle, `simulation_completed` truncation guard, empty-consortium guard, and worst-shell (rind + core) `ph_at_24h <= 5.30` enforcement
- [x] **Conservation & thermodynamics:** Replaced moisture clipping with porosity-weighted conserved-mole Crank-Nicolson drying (`< 1e-12` NaCl conservation) and exact analytical `equilibrium_surface_moisture` ($a_w(w_{\text{eq}}, \text{NaCl}) = \text{RH}/100$); calibrated 3-site pressed-curd casein/CCP buffer (`~350 mM` aq lactate, `~4–5%` S/M Cheddar) against `mi_cheese_t1.csv` & INRAE TANGO
- [x] **Lipolysis, thermal ceilings & live `NH3`:** Coupled `ffa_pool` and straight-chain FFAs strictly to `fat_fraction`; added Bigelow $D/z$ thermal cell death + irreversible enzyme denaturation (`0` activity at `>= 60 °C`); raised `INIT_CASEIN_N_MM = 500 mM` and evaluated sensory `NH3` at `max(T, 20 °C)`
- [x] **Unified ODTs, GEM fixes & honest ranking:** Unified all 34 organic VOCs onto `derived_from_water_ODT_x_Kaw298 (unified_298K_pH5.5)`; added `voc_overload_penalty`; fixed *K. lactis* lactose uptake, *Penicillium* `CO2` exchange, bacterial `ATPM`, `EX_ch4s_e`/`EX_h2s_e`, Layer B `citrate` depletion, `veins` shell seeding, and 14/14 registry parity; upgraded ranker with `rind_core_contrast`, mechanistic `cross_feeding_index`, and persistence-gated `establishment`
- [x] **Programmatic API & Adversarial CI:** Shipped `py/alphacheese_py/curdl/api.py` (`compile_source`, `compile_manifest`, `run_recipe`, `run_sweep`, `diagnose_trajectory`, `score_in_memory`) and locked all 11 regression checks into `py/tests/test_adversarial_wireheading.py` (`107/107` pytest, `0` ruff errors)

---

## Milestone 4 — Bootstrapped Calibration & Closed-Loop Discovery (Next)

Bootstrap real-world physics priors, uncertainty bars, and human culinary preferences from **existing cheeses first** — before paying for or aging a single pilot batch — then close the active experimental design loop:

### M4a — Open-Dataset System ID (`$0`, Software-Only — Complete)
- [x] Define canonical `curdl observe` schema (`py/alphacheese_py/observe/`, `observations/*.json` + `observations_index.parquet`) with instrument provenance (`instrument_id`, `method`, `cal_verified_utc`, `replicates`, `instrument_sigma`) and forward-compatible slots for pH, $a_w$, moisture, S/M, SPME-GC-MS, 16S/ITS, texture/rheology, bitterness/taste, make-day vat logs, blind pairwise rankings (`A > B`), and structured causal critiques
- [x] Pin & ingest existing longitudinal datasets (`data/raw/ref/mi_cheese_t1.csv` 2wk–12mo Cheddar knockouts + pinned INRAE TANGO monoculture & 49-day Swiss community tables + `cheese_landmarks.json` SIDA anchors = 14 canonical records, 459 measurements) via `curdl observe bootstrap`
- [x] Build `curdl calibrate` (`py/alphacheese_py/calibrate/`: parallel ES-MDA Bayesian System ID + heteroscedastic Matérn-5/2 sim-to-real residual GP) producing versioned `posterior.json` + `calibration_report.md` (reducing standardized RMS z-score `3.012 -> 2.005` across 123 longitudinal targets) and wire `curdl run --posterior` for Bayesian credible intervals & posterior safety probability $P_\theta(\text{safe})$

### M4b — Commercial PDO Cheese-Shop Calibration Atlas (`~$200`, 1 Afternoon)
- [ ] Add `curdl atlas` starter workflow: curated 15–20 benchmark PDO cheese checklist (Alpine, washed-rind, bloomy, blue, aged hard, fresh), bench measurement worksheet (rind + core spear pH, oven dry-down moisture %, salt/S/M %, simple texture notes), and blind pairwise + structured critique tasting logger
- [ ] Fit the Bradley-Terry human preference model + rind/core physicochemical anchors in `curdl calibrate` directly against real store-bought PDO cheeses (and optional outsourced SPME-GC-MS on 6–8 anchor wedges)

### M4c — Posterior-Aware Active Experimental Design (`curdl propose`)
- [ ] Build `curdl propose` using `curdl.api` + calibrated `posterior.json` for multi-fidelity Bayesian Optimization balancing predicted culinary quality and parameter information gain
- [ ] Enforce posterior-aware safety ($P_\theta(\text{all safety guards pass}) \ge 0.9999$) across the calibrated uncertainty ensemble
- [ ] Emit multi-fidelity batch cards supporting split-curd **50 g mini-wheels** (14–21 d), **5-day curd slurries**, and **3 L pilot wheels** ready for kitchen trials, local artisan cheesemaker R&D, or university pilot plants (e.g., UC Davis / Cal Poly)

---

## Milestone 5 — Multimodal Cheese Physics & Event-Triggered `curdl` (Planned)

Extend AlphaCheese from odor + ecology to full multimodal culinary physics and adaptive control:

- [ ] **Layer D — Non-Volatile Taste & Retronasal Release:** Model saltiness (S/M %), sourness (titratable acids), umami/kokumi (free Glu / peptides), sweetness (proline, residual galactose), **hydrophobic bitter peptides ($\beta$-casein f193–209) vs. strain debittering (`PepN`/`PepX`)**, and dual-temperature partitioning (`20 °C` orthonasal + `37 °C` in-mouth retronasal with milkfat melting adjustment)
- [ ] **Layer C — Soft-Matter Rheology, Texture & Eyes:** Track $\alpha_{s1}$-casein / $\beta$-casein proteolysis, colloidal calcium phosphate (CCP) solubilization, and moisture loss -> firmness ($G'$), melt/stretch, squeakiness, creamy-rim softening vs. slip-skin collapse, tyrosine crystals, and $\text{CO}_2$ supersaturation -> Swiss eye vs. split formation
- [ ] **Phase 0 — Make-Day Vat & Syneresis Model (Hours 0–8):** Model milk composition (cow/goat/sheep casein, fat, C6–C10 fatty acid profile), rennet flocculation ($t_{\text{floc}}$), cut size, cook/scald/whey-wash syneresis, drain pH (setting CCP retention), and pressing so curd moisture, fat, residual lactose, and buffer capacity are *derived* rather than assumed
- [ ] **Event-Triggered POMDP `curdl` Policies:** Upgrade static stage timers to state-conditioned control policies (`:until`, `:wash-when`, `:wrap-when`) that adapt across seasonal milk drift

---

## Milestone 6 — Autonomous Affinage & Open-Ecosystem Mastery (Planned)

- [ ] **`curdl steer` (Live Cybernetic Affinage MPC):** Assimilate real-time smart-cave telemetry (ESP32 T/RH, $\text{CO}_2$ respirometry, VOC/$\text{NH}_3$, continuous load-cell weight loss, overhead RGB/UV bloom tracking) into the spatial PDE via EnKF to recommend dynamic `temp`, `rh`, `wash`, `wrap`, and `harvest` adjustments
- [ ] **`curdl strain onboard` (Genotype-to-Flavor Pipeline):** Automate onboarding new food-safe microbes from NCBI / `cFMD` / `MiFoDB` (*L. helveticus*, *L. mesenteroides*, *K. marxianus*, *A. oryzae* koji, commercial sub-strains) with automated `hdcA`/`tyrDC`/antiSMASH safety screening, protease/aroma gene annotation, and enzyme-constrained FBA (`ecFBA`)
- [ ] **Open-Cave Ecology:** Model wild NSLAB, bacteriocin/siderophore competition, *Mucor* invasion resistance, and phage rotation

---

## Deferred / Only If Needed (Backlog)

- [ ] **Optional Rust port (`curdl` / `dfba-sim` with `highs` v2.4.0):** Preserved via the language-neutral `manifest.json` contract, but low priority while Python `highspy` sustains `~14,600` 60-day trajectories/hour on 16 cores.
- [ ] **Higher-order `curdl` syntax sugar:** `fn`, `map`, `let`, `merge`, `linspace` with static recursion rejection.
- [ ] **Non-linear mixture olfaction & 2D geometry:** Local PyTorch Geometric `pom-mix` mixture interaction model and 2D axisymmetric wheel PDEs.
