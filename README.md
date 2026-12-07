# AlphaCheese (`curdl`)

> *Every great cheese is an accident that survived winter. AlphaCheese asks what waits in the dark between them.*

### Eight Thousand Years of Happy Accidents

Cheese was never invented on a whiteboard. It was stumbled upon in damp stone, salt air, and desperation — milk coaxed into outlasting the season by whatever wild life happened to drift off the cave walls:

- **Roquefort** was born in the breathing limestone fissures of Combalou, where spores of *Penicillium roqueforti* rode cold drafts off loaves of rye bread into fractured sheep's-milk curds.
- **Emmental and Gruyère** were born of altitude and winter — summer pasture pressed into eighty-kilogram drums so thick that *Propionibacterium freudenreichii* had nowhere to send its $CO_2$ but inward, carving slow pockets of nutty, sweet gas in the dark.
- **Munster and Époisses** were born in monastery cellars where monks bathed rinds in brine and marc de Bourgogne to ward off wild fuzz — unknowingly building the salty, alkaline shore where *Debaryomyces hansenii* eats away the lactic acid and wakes *Brevibacterium linens* into sunset-orange bloom.
- **Camembert and Brie** were born to Normandy fog, where cool, wet cellars favored *Geotrichum candidum* and the velvet frost of domesticated *Penicillium camemberti*.

Across eight millennia, human cheesemaking mapped only a handful of bright islands in a vast, dark ocean of possible fermentations. The ocean went uncharted for a simple reason: **every voyage takes months**, and blind crossings end badly — a stalled acid drop invites pathogens, mismatched microbes starve each other in silence, or a runaway rind tips from savory into blinding ammonia.

### Sailing the Empty Space Between Islands

**AlphaCheese** replaces blind centuries of drift with a compass, a fast simulator, and a small kitchen bench:

1. **Write a cheese like a score (`curdl`):** Describe living consortia, exact wheel geometries (`wheel`, `log`, `brick`, `pyramid`, `sphere`), curds, and cellar seasons in a declarative, unit-checked S-expression language with non-negotiable safety rails.
2. **Compress sixty days of cellar time into ~3.4 seconds:** A 1D rind-to-core spatial dynamic FBA engine (`HiGHS`) tracks cross-kingdom metabolism, conserved-mole pH/salt/$O_2$/moisture gradients, pathogen hurdles, and volatile chemistry at **`~14,600` aged cheeses per hour** on a 16-core laptop — culling dead ecosystems, pathogen hazards, and ammonia traps before a drop of milk is warmed.
3. **Chart the Goldilocks horizon of human smell (`OpenPOM`):** Rather than echoing Cheddar or wandering into inedible strangeness, a Pareto ranker searches the bright waters *between* known families — surfacing viable, food-safe hybrids like a *Washed-Alpine Wheel*, a *Cider-Washed NSLAB Brick*, or a *Blue-Smear Drum*.
4. **Return to real milk:** Every shortlisted cheese compiles into a **3 L pilot batch card** (or 50 g split-curd micro-puck trial) mapped to real purchasable cultures, complete with predicted pH checkpoints so real tastings and spear-probe logs tune the next voyage.

---

## Quickstart

Requires **Python 3.12** and [`uv`](https://docs.astral.sh/uv/) (verified native on macOS Apple Silicon).

```bash
cd py

# 1. Install dependencies
uv sync --extra dev

# 2. Download, SHA-256 verify, and compile all 14 allowlisted GEMs + OpenPOM embeddings
uv run alphacheese ingest

# 3. Validate a .curdl file (syntax, SI units, allowlist, and mandatory safety guards)
uv run curdl check ../stdlib/classics.curdl

# 4. Run a classic cheese or fresh Quebec poutine cheese curds
uv run curdl run ../stdlib/classics.curdl --recipe swiss-emmental
uv run curdl run ../examples/quebec_poutine_curds.curdl --recipe quebec-poutine-curds

# 5. Bootstrap open experimental observations (mi_cheese + INRAE TANGO + SIDA) & fit Bayesian posterior
uv run curdl observe bootstrap --out ../runs/observations_open
uv run curdl calibrate --observations ../runs/observations_open --workers 12 --out ../runs/calibration_m4a
uv run curdl run ../stdlib/classics.curdl --recipe gouda-cheddar --posterior ../runs/calibration_m4a/posterior.json --samples 8 --workers 8

# 6. Run the 24-recipe cross-kingdom discovery sweep in parallel and generate 3 L pilot batch cards
uv run curdl sweep ../examples/cross_kingdom_discovery.curdl --all-sweeps --allow-culled --workers 12 --out ../runs/discovery_v0
uv run curdl rank ../runs/discovery_v0 --top 10 --milk-liters 3.0 --out ../runs/discovery_v0_ranked

# 7. Run the full test suite, Spike 0 validation gates, and linter
uv run pytest
uv run alphacheese validate
uv run ruff check .
```

> **Offline / Mirror Support:** Set `ALPHACHEESE_ASSET_MIRROR` (local directory, `file://`, or HTTP/S mirror) to resolve all pinned raw SBMLs, OpenPOM embeddings, and reference tables without hitting upstream hosts.

---

## What `curdl` Looks Like

`curdl` is a pure, total declarative S-expression DSL with attached SI unit literals (`20mm`, `13C`, `94%`, `8.2%`, `34mM`, `0.05g-dw/L`, `35ppm`, `24h`, `58.5d`), first-class `(culture ...)` definitions in `stdlib/cultures.curdl`, real cheese shapes (`wheel`, `log`, `sphere`, `brick`, `pyramid`, and `plug-1d` with exact $S/V$ and mass estimates), time curves (`ramp`, `pulse`, `every`), mandatory safety guards, and Cartesian sweeps:

```scheme
(use "stdlib/cultures.curdl")
(use "stdlib/substrates.curdl")
(use "stdlib/caves.curdl")

(recipe washed-alpine-wheel
  :version "0.1"
  :seed 42
  :display-name "Washed-Alpine Hybrid Wheel"
  (geometry wheel :diameter 110mm :height 42mm)
  curd-semi-soft
  (consortium
    (strain lactococcus-lactis-inf517              :at :paste   :init 0.05g-dw/L)
    (strain propionibacterium-freudenreichii-tango :at :paste   :init 0.03g-dw/L)
    (strain debaryomyces-hansenii-lu2021           :at :surface :init 0.025g-dw/L)
    (strain brevibacterium-linens-smq1335          :at :surface :init 0.015g-dw/L))
  (schedule
    (stage acidification :for 24h :temp 32C :rh 90%)
    (stage brining       :for 8h  :temp 13C :rh 92% :brine 6.0%)
    (stage warm-room     :for 14d :temp (ramp 14C 22C :over 3d) :rh 88%)
    (stage smear-cellar  :for 26d :temp 13C :rh 94% :wash (every 4d (brine 4%))))
  guards-standard)

(sweep washed-alpine-grid
  :base washed-alpine-wheel
  :axes ((:schedule.smear-cellar.temp [12C 14C])
         (:schedule.smear-cellar.rh   [90% 94%])))
```

### CLI Commands

- **`curdl check <file.curdl>`** — Lexes, parses, checks physical dimensions, enforces trusted `stdlib/cultures.curdl` allowlist membership, validates mandatory safety guards, and reports exact `file:line:col` diagnostics.
- **`curdl lock <file.curdl> [--recipe NAME | --sweep NAME] --out <path>`** — Emits canonical, key-sorted SI JSON manifests (`manifest.json` / `sweep_manifest.json`) pinned with deterministic `run_sha256` digests.
- **`curdl run <file.curdl|manifest.json> [--recipe NAME] [--posterior posterior.json] [--out DIR]`** — Runs the 1D spatial simulator (optionally propagating a calibrated Bayesian posterior for credible intervals & $P_\theta(\text{safe})$) and writes `manifest.json`, `trajectory.npz`, `slices_final.parquet`, `voc_profile.parquet`, and `guards.json`.
- **`curdl sweep <file.curdl> [--sweep NAME | --all-sweeps] [--workers N] [--allow-culled] [--out DIR]`** — Expands and executes Cartesian sweeps in parallel across `N` workers, writing per-point outputs plus `sweep_summary.json` and `sweep_summary.parquet`.
- **`curdl rank <run_dirs...> [--top K] [--milk-liters 3.0] [--out DIR]`** — Scores and Pareto-ranks completed runs on ecological stability, Goldilocks novelty, desirable OpenPOM aroma, and low defect penalty, outputting `ranked_candidates.parquet`, `shortlist_summary.json`, and hardware-agnostic wet-lab pilot batch cards under `batch_cards/`.
- **`curdl observe <bootstrap|add|list>`** — Bootstraps open longitudinal datasets (`mi_cheese`, INRAE TANGO, SIDA landmarks) or registers instrument-traceable wet-lab / PDO Atlas JSON records into a canonical observation store + `observations_index.parquet`.
- **`curdl calibrate --observations DIR [--ensemble 24] [--steps 4] [--workers N] [--out DIR]`** — Runs parallel ES-MDA Bayesian System ID + heteroscedastic Matérn-5/2 sim-to-real residual GP, emitting `posterior.json` and `calibration_report.md`.

---

## How the Engine Works

AlphaCheese separates macro-fermentation ecology from secondary flavor chemistry:

1. **Offline GEM Compilation (`py/alphacheese_py/ingest/`):** Downloads 14 live-verified cross-kingdom dairy GEMs (LAB starters, *P. freudenreichii*, *B. linens*, *S. xylosus*, *D. hansenii*, *G. candidum*, *K. lactis*, *S. cerevisiae*, *P. roqueforti*, *P. camemberti*), verifies SHA-256 checksums, bridges bacteria and fungi via dual-field MetaNetX (`MNXM`) extraction, applies minimal documented patches, and compiles once via `cobra` (`glpk`) into sparse Parquet bundles.
2. **Layer A — 1D Spatial dFBA (`py/alphacheese_py/sim/`):**
   - Geometrically stretched 1D finite-volume grid (`0.25 mm` surface shell expanding toward the paste core) resolving thin aerobic rind biofilms.
   - Implicit Crank-Nicolson diffusion for 9 macro-solutes (`lactose`, `lactate`, `o2`, `co2`, `nh4`, `propionate`, `acetate`, `citrate`, `nacl`) with porosity-weighted conserved-mole drying (`< 1e-12` NaCl mass balance), coupled implicit `O2` reaction-diffusion, and exact thermodynamic moisture/$a_w$ equilibration with cave `:rh`.
   - Exact charge-balance + 3-site pressed-curd casein/CCP buffer pH solver (`brentq`, calibrated against `mi_cheese_t1.csv` & INRAE TANGO), Rosso cardinal $(T, \text{pH}, a_w)$ inhibition + Bigelow $D/z$ thermal death, fair-share multi-species uptake, interactive Mejlholm–Dalgaard pathogen hurdle tracking, and persistent warm-started `highspy` single-LP **L1-pFBA** with ATPM starvation slack.
3. **Layer B — Secondary Aroma Kinetics & Headspace Partitioning:**
   - Casein proteolysis and `fat_fraction`-coupled milkfat lipolysis pools (with thermal enzyme ceilings & irreversible denaturation) feeding species-catalyzed volatile conversions (citrate $\rightarrow$ diacetyl/acetoin, Strecker aldehydes/alcohols, methanethiol/DMDS/DMTS, methyl ketones, `1-octen-3-ol`, lactones, esters).
   - pH-speciated 2-phase water/milkfat $\log P$ partitioning and temperature-dependent Sander v5.0.0 Henry's law $K_{aw}(T)$ into headspace `ppm_v` and unified `298 K / pH 5.5` Odor Activity Values (`OAV`).
4. **Olfactory Scoring (`py/alphacheese_py/aroma/`):**
   - OAV-weighted pooling over precomputed 256-D **OpenPOM** embeddings (`catalogue.npz`, zero PyTorch/DGL install) anchored against quantitative SIDA/OAV cheese family landmarks in `registry/cheese_landmarks.json`, with explicit defect penalties for `NH3` (at `max(T, 20 °C)`), `H2S`, and VOC intensity overload.

---

## Repository Layout

```text
alphacheese/
├── README.md                    # This guide
├── ROADMAP.md                   # Phased V0 -> wet-lab roadmap
├── AGENTS.md                    # Engineering & safety guidelines
├── docs/
│   └── SPEC.md                  # Technical specification (Draft v0.2)
├── stdlib/
│   ├── cultures.curdl           # Trusted GRAS/traditional/curated culture catalog (14 strains)
│   ├── substrates.curdl         # Standard pressed-curd presets
│   ├── caves.curdl              # Standard cave environments & safety guard presets
│   └── classics.curdl           # 5 canonical cheeses (Gouda/Cheddar, Swiss, Blue, Camembert, Munster)
├── examples/
│   ├── cross_kingdom_discovery.curdl  # 24-candidate 6-family discovery sweep (3 L pilot shapes)
│   ├── washed_alpine_sweep.curdl
│   ├── dry_salted_cheddar_pulse.curdl
│   └── quebec_poutine_curds.curdl
├── registry/
│   ├── gras_allowlist.toml      # Pinned upstream URLs, commit SHAs, SHA-256 hashes, safety tiers
│   ├── commercial_cultures.toml # Purchasable retail starter SKUs & 3 L dosing for all 14 strains
│   ├── milk_base_media.toml     # 83-compound milk_plus base medium
│   ├── strain_kinetics.toml     # Cardinal physiology, uptake & Layer B aroma kinetics
│   ├── solutes.toml             # Macro-solute diffusivities, pKa, and surface boundary constants
│   ├── cheese_odorants.csv      # 36 audited cheese VOCs (ODTs, Sander Kaw, RDKit logP, SMILES)
│   └── cheese_landmarks.json    # Quantitative SIDA/OAV cheese family landmarks
└── py/
    ├── pyproject.toml           # uv-managed Python 3.12 environment
    ├── alphacheese_py/
    │   ├── curdl/               # Hand-written S-expression compiler, unit checker, manifest lock, CLI
    │   ├── ingest/              # SHA-256 downloader, registry builders, SBML -> Parquet compiler
    │   ├── sim/                 # 1D multi-shape dFBA, pH buffer, Layer B aroma, partitioning
    │   ├── aroma/               # OpenPOM catalogue lookup & landmark calibration scorer
    │   ├── rank/                # Pareto Goldilocks novelty ranker & 3 L pilot batch cards
    │   ├── observe/             # Instrument-traceable observation schema, store & open-data importers
    │   └── calibrate/           # ES-MDA Bayesian System ID, residual GP & uncertainty propagation
    └── tests/                   # 115 automated unit, shape, compiler, ranker, wireheading, M4a & e2e tests
```

`data/raw/`, `data/compiled/`, `runs/`, and `*.npz` are gitignored to keep the repo small and avoid redistributing large third-party SBML archives; `uv run alphacheese ingest` reproduces `data/` deterministically via SHA-256 verification.

---

## Verified Benchmarks & Validation Gates

Measured on a 16-core Apple Silicon Mac (`uv run pytest` — **115/115 passing**, `uv run ruff check .` — **0 errors**):

- **24h Acidification & Conservation:** *L. lactis* drops core pH from `6.66 → 5.13` (`<= 5.30` across all shells), exact homolactic carbon stoichiometry (`ΔLac/ΔLcts <= 4.00`), `< 1e-12` conserved-mole NaCl drying mass balance, zero negative concentrations, `0` infeasible LPs.
- **Two-Stage Rind Succession:** *L. lactis* acidifies paste (`347 mM` surface lactate) and suppresses *B. linens* through day 5, until surface *D. hansenii* depletes lactate (`-> 31 mM`) and raises surface pH to `7.29`, unlocking a `325×` *B. linens* bloom (verified with a yeast-free negative control).
- **OpenPOM Landmark Calibration (5/5 Classic Cheeses via `curdl run`):** `gouda-cheddar` (`0.957`), `swiss-emmental` (`0.997`, with genuine Layer A Wood–Werkman propionate), `blue-roquefort` (`0.962`), `bloomy-camembert` (`0.973`), and `washed-rind-munster` (`0.963`) all match their corresponding quantitative cheese family landmark.
- **Warm-Start HiGHS Throughput:** `3.35 s` per 60-day 3-species trajectory (`30.6×` wall / `35.4×` LP speedup over cold solves, `5.35e-8` pH warm-vs-cold agreement), projecting **`~243` 60-day trajectories/min (`~14,600`/hr)** across 16 cores (24-recipe discovery sweep completes in `~18 s`).
- **Adversarial Anti-Wireheading Suite:** 11 dedicated CI tests (`py/tests/test_adversarial_wireheading.py`) block unsalted/under-salted pathogen abuse, 0%-fat lipolysis, 80 °C oven speed-runs, chill-hacked `NH3`, rind-only acidification bypass, and schedule truncation.

---

## Safety Policy & Scientific Scope

- **Three-Tier Culture Allowlist & Pathogen Hurdles:** Only curated strains in `stdlib/cultures.curdl` (`QPS_RECOMMENDED`, `TRADITIONAL_DAIRY`, or domesticated mycotoxin-free `FILAMENTOUS_FUNGI_STRAIN_CURATED`) are accepted by default. Because standard bacterial GEMs do not encode `hdcA`/`tyrDC`, food safety is enforced via allowlist curation paired with worst-shell `ph_at_24h <= 5.30`, interactive Mejlholm–Dalgaard + Jameson *L. monocytogenes* / *S. aureus* growth + aged `S/M >= 1.50%` hurdles, and serving-temperature (`>= 20 °C`) headspace `NH3` guards.
- **Honest V0 Boundaries:** Layer A macro-fermentation, conserved-mole drying, pH/salt/$O_2$ gradients, and microbial succession are mechanistic; Layer B secondary VOC rates are semi-empirical (awaiting M4 Bayesian calibration against `mi_cheese` / TANGO / PDO Atlas), and make-day vat syneresis, texture/rheology/eyes, and non-volatile taste/bitterness are scheduled for M5. Treat V0 outputs as a high-signal shortlist for **manual wet-lab pilot batches**, not a replacement for food-safety testing and tasting.

See [docs/SPEC.md](docs/SPEC.md) for the mathematical specification and [ROADMAP.md](ROADMAP.md) for Milestone 4 (bootstrapped calibration from `mi_cheese` / TANGO & a `$200` PDO Cheese-Shop Atlas + `curdl observe`/`calibrate`/`propose`), Milestone 5 (taste/bitterness, texture/eyes, make-day vat, POMDP `curdl`), and Milestone 6 (live MPC affinage & genomic strain onboarding).
