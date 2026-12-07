# AlphaCheese (`curdl`) — Agent & Engineering Guidelines (V0.2)

## Scope & Architecture Boundaries

AlphaCheese is a mechanistic, food-safe cheese fermentation & aroma discovery engine combining:
1. **Offline GEM Ingestion (`py/alphacheese_py/ingest/`):** Downloads live-verified, pre-built SBML genome-scale metabolic models (GEMs) from `registry/gras_allowlist.toml`, verifies SHA-256 checksums, extracts cross-kingdom MetaNetX (`MNXM`) IDs from both `met.annotation` and `met.notes`, applies documented minimal patches, and compiles each model once via `cobra` (`glpk`) into a sparse numeric IR (`stoich.parquet`, `reactions.parquet`, `metabolites.parquet`, `meta.json`).
   - **Never** run `CarveMe` or `SMETANA` in V0.
   - **Never** use `cobra`'s `'scipy'` HiGHS optlang backend for SBML preprocessing (it rebuilds LPs from scratch and is ~40x slower than `'glpk'`).
2. **Two-Layer 1D Spatial Simulation (`py/alphacheese_py/sim/`):**
   - **Layer A (1D Spatial dFBA):** Stretched 1D finite-volume grid (0.25 mm surface resolution expanding toward the paste core), Crank-Nicolson diffusion, charge-balance + casein-buffer pH solver, moisture/$a_w$ coupling to cave `:rh` + NaCl, Rosso cardinal $(T, \text{pH}, a_w)$ species inhibition, fair-share multi-species uptake cap, exact mass-conservative solute updates with implicit coupled $\text{O}_2$ reaction-diffusion, adaptive `dt`, active-slice pruning, and persistent warm-started HiGHS L1-pFBA LP (`highspy`, `presolve="off"` after call 0, simplex, single-threaded, ATPM starvation slack).
   - **Layer B (Secondary Aroma Kinetics & Phase Partitioning):** Casein proteolysis + milkfat lipolysis + species-catalyzed secondary volatile kinetics (citrate $\rightarrow$ diacetyl/acetoin, amino acids $\rightarrow$ Strecker aldehydes/alcohols/methanethiol/DMDS/DMTS, FFA $\rightarrow$ methyl ketones/1-octen-3-ol/lactones/esters), followed by pH-speciated 2-phase water/fat $\log P$ partitioning and temperature-dependent Henry's law $K_{aw}(T)$.
   - Output artifacts are Parquet + NPZ + `guards.json` (no Zarr v2/v3).
3. **Olfactory Calibration (`py/alphacheese_py/aroma/`):**
   - Uses precomputed 256-D OpenPOM embeddings from `sachin-kukkar/ai-nose-openpom` `catalogue.npz` (4,983 molecules, zero PyTorch/DGL install on macOS arm64) matched via RDKit canonical SMILES.
   - Scores `NH3` and `H2S` explicitly as defect penalties (absent from `catalogue.npz`).
   - Calibrates against quantitative SIDA/OAV cheese family landmarks in `registry/cheese_landmarks.json` (never raw `FlavorDB2`, which suffers from centroid collapse).
4. **Build Order & Language Boundary (All-Python V0):**
   - **Spike 0 (done):** Python + `highspy` 1D spatial dFBA + Layer B aroma + OpenPOM calibration passed all 4 validation gates (~158 60-day trajectories/min on 16 cores).
   - **Milestone 1 (`curdl` in Python + `stdlib/`):** Hand-written declarative S-expression compiler (`py/alphacheese_py/curdl/`): lexer/parser with exact byte spans, dimensional SI unit checker, pure/total evaluator (`use`, `def`, `culture`, `geometry`, `substrate`, `consortium`, `schedule`, time curves `ramp`/`pulse`/`every`, `guards`, `recipe`, Cartesian `sweep`), trusted `stdlib/*.curdl` allowlist, canonical SHA-256 `manifest.json` lockfile, and unified CLI (`curdl check`, `curdl lock`, `curdl run`, `curdl sweep`). Higher-order `fn`/`map`/`let`/`merge` and any optional Rust port (`curdl` / `dfba-sim`) are deferred to V0.2+.

## Toolchain & Commands

- Python environment is managed strictly with `uv` inside `py/` (Python 3.12, macOS arm64 native):
  - `cd py && uv sync --extra dev`
  - `cd py && uv run pytest`
  - `cd py && uv run ruff check .`
  - `cd py && uv run alphacheese --help`
  - `cd py && uv run curdl --help`
- Do not install `dgl`, `openpom`, or `pyrfume` (broken on Python 3.12 arm64 / `numpy>=2`). Read raw CSVs directly where needed.

## Data Provenance, Safety & Licensing Rules

- **No GPL code copying:** Study mathematical methods from GPL-3.0+ repositories (e.g., INRAE `tango_models`, `COMETS`, `BacArena`) as scientific references only; write all AlphaCheese code cleanly from scratch under our license.
- **Keep raw downloads out of git:** `data/raw/`, `data/compiled/`, `runs/`, and `*.npz` are gitignored. All curated files in `registry/` must document exact upstream URLs, licenses, SHA-256 checksums (for models), and outlier audit notes.
- **Food-safety allowlist policy (`registry/gras_allowlist.toml`):** Every microbial culture must declare its 3-tier safety status (`QPS_RECOMMENDED`, `TRADITIONAL_DAIRY`, or `FILAMENTOUS_FUNGI_STRAIN_CURATED`) and biogenic-amine (`hdcA`/`tyrDC`) safety metadata. Raw FBA does **not** predict histamine/tyramine risk; safety is enforced via allowlist curation + `ph_at_24h <= 5.3` + pH-speciated headspace `nh3_ppm` guards.

## Verification Gates (Spike 0)

All 4 validations must remain green under `cd py && uv run pytest`:
1. **24h Acidification & Mass Sanity:** *L. lactis* drops core pH from ~6.65 to $\le 5.3$ (~5.0–5.2) within 24h; zero negative biomass or solute concentrations; all guards pass.
2. **Rind Ecological Succession:** *L. lactis* (paste) + *D. hansenii* (surface) + acid-sensitive *B. linens* (surface) reproduces two-stage succession (paste acidification suppresses *B. linens*, surface *D. hansenii* depletes lactate and raises surface pH $> 6.0$, unlocking *B. linens* secondary growth).
3. **Odor Landmark Calibration:** Canonical consortia (Swiss, Blue, Washed-Rind, Gouda/Cheddar, Bloomy-Rind) each map closer in OAV-weighted OpenPOM space to their matching real cheese family landmark than to unrelated families.
4. **Warm-Start HiGHS Benchmark:** Reports wall-clock time per 60-day trajectory, per warm-started LP, warm-vs-cold speedup, LP count, and projected 16-core sweep throughput.
