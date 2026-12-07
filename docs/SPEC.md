# AlphaCheese & `curdl` — Technical Specification (Draft v0.2)

## 1. Executive Summary

AlphaCheese is a computational cheesemaking discovery engine that simulates 1D rind-to-core microbial ecology, physicochemical ripening, secondary volatile organic compound (VOC) generation, and headspace olfactory perception.

Draft v0.2 incorporates all empirical findings from the live V0 feasibility audit (macOS arm64, 16-core Apple Silicon, Python 3.12.12, `cobra 0.32.1`, `highspy 1.16.1`, `rustc 1.99.1`):
- **Two-layer biological simulation:** Separating **Layer A** (1D spatial dFBA for macro-fermentation & microbial succession) from **Layer B** (secondary aroma kinetics for proteolysis, lipolysis, and non-growth-coupled cheese VOCs).
- **Pre-built, live-verified GEM roster:** 10+ cross-kingdom starter, adjunct, yeast, and surface-ripening models aligned via dual-field MetaNetX (`MNXM`) extraction + canonical ID normalization — no `CarveMe` or `SMETANA` in V0.
- **Zero-PyTorch Apple Silicon Olfaction:** Precomputed 256-D OpenPOM embeddings (`sachin-kukkar/ai-nose-openpom` `catalogue.npz`) covering 34/34 organic cheese VOCs, paired with audited ODT/Henry's-law/$\log P$ tables and quantitative SIDA/OAV cheese family landmarks (replacing raw `FlavorDB2`).
- **Staged All-Python V0 architecture:** Spike 0 and Milestone 3 proved Python + `highspy` (C++ HiGHS) delivers `~3.35 s` per 60-day trajectory (`~243` trajectories/min / `~14,600`/hr projected across 16 cores). For V0, both the hand-written `curdl` compiler (`py/alphacheese_py/curdl/`), programmatic `curdl.api`, and the spatial simulator stay in Python under one `uv` toolchain while preserving an immutable, language-neutral `manifest.json` contract (enabling an optional Rust port later if ever needed).

---

## 2. Architecture & Build Order

| Phase | Scope | Status |
|---|---|---|
| **Milestone 0 / Spike 0 (Python + `highspy`)** | Offline SBML $\rightarrow$ Parquet IR compiler; 1D stretched-grid Crank-Nicolson + warm-started `highspy` Layer A dFBA; Layer B aroma kinetics + 2-phase water/fat $\log P$ + Henry's law $K_{aw}(T)$; OpenPOM landmark scorer; 4 automated validation gates + 60-day benchmark. | **Complete** |
| **Milestone 1 (`curdl` in Python + `stdlib/` + Shapes)** | Hand-written declarative S-expression compiler (`use`, `def`, `culture`, `geometry`, `substrate`, `consortium`, `schedule`, time curves `ramp`/`pulse`/`every`, `guards`, `recipe`, Cartesian `sweep`), 6 exact 1D cheese shapes (`wheel`, `log`, `sphere`, `brick`, `pyramid`, `plug-1d`), `stdlib/` modules (`cultures`, `substrates`, `caves`, `classics`), SHA-256 allowlist & canonical `manifest.json` lockfile (`curdl check/lock/run/sweep`). | **Complete** |
| **Milestone 2 (Discovery Sweep & Ranker)** | Multi-axis cross-kingdom sweeps (`--all-sweeps --workers`), purchasable commercial starter mapping (`registry/commercial_cultures.toml`), Pareto Goldilocks novelty + desirability + defect ranker (`curdl rank` -> `ranked_candidates.parquet` + 3 L hardware-agnostic wet-lab pilot batch cards). | **Complete** |
| **Milestone 3 (Anti-Wireheading Physics Hardening & `curdl.api`)** | Porosity-weighted conserved-mole drying, exact thermodynamic `equilibrium_surface_moisture`, pressed-curd casein/CCP buffer calibrated to `mi_cheese_t1.csv` & TANGO (`~350 mM` aq lactate), Mejlholm–Dalgaard + Jameson `pathogen_hurdle` + aged `S/M >= 1.50%` + worst-shell `ph_at_24h` + `simulation_completed` guards, `fat_fraction`-coupled lipolysis, Bigelow $D/z$ thermal death & enzyme denaturation, live `NH3` (`INIT_CASEIN_N_MM = 500 mM`, `max(T, 20 °C)`), unified `298 K / pH 5.5` ODTs + `voc_overload_penalty`, `curdl.api`, and 11 adversarial CI tests. | **Complete** |
| **Milestone 4 (Bootstrapped Calibration & Active Discovery)** | **M4a:** `curdl observe` + `curdl calibrate` (Bayesian system ID / EnKF + residual GP) bootstrapped on `mi_cheese_t1.csv` + INRAE TANGO. **M4b:** `$200` commercial PDO Cheese-Shop Atlas (`curdl atlas` + Bradley-Terry preference model). **M4c:** posterior-aware multi-fidelity `curdl propose` ($P(\text{safe}) \ge 0.9999$, 50 g mini-wheels & 3 L pilots). | Next |
| **Milestone 5 (Multimodal Physics & POMDP `curdl`)** | Layer D non-volatile taste/bitterness ($\beta$-casein bitter peptides vs. `PepN`/`PepX`, 37 °C retronasal release), Layer C soft-matter rheology/texture/slip-skin/Swiss eyes, Phase 0 make-day vat & syneresis, and event-triggered `curdl` control policies (`:until`, `:wash-when`, `:wrap-when`). | Planned |
| **Milestone 6 (Autonomous Affinage & Open Ecosystem)** | Live MPC cave steering (`curdl steer`), automated genotype-to-ecFBA onboarding (`curdl strain onboard` for *L. helveticus*, *A. oryzae*, vendor strains), and wild NSLAB / cave invasion ecology. | Planned |
| **Deferred / Only If Needed** | Optional Rust `curdl` / `dfba-sim` (`highs` v2.4.0) port, higher-order `curdl` forms (`fn`, `map`, `let`, `merge`), `pom-mix` (PyTorch Geometric), 2D axisymmetric wheel geometry. | Backlog |

---

## 3. Food-Safety Allowlist & Microbial GEM Registry

### 3.1 Three-Tier Safety Policy (`registry/gras_allowlist.toml`)
Raw FBA cannot predict biogenic amine (histamine/tyramine) synthesis because standard bacterial GEMs omit `hdcA`/`tyrDC`. Safety is enforced deterministically via allowlist metadata and dynamic physical guards:
1. **`QPS_RECOMMENDED`** (EFSA QPS PS 24): *Lactococcus lactis*, *Streptococcus thermophilus*, *Propionibacterium freudenreichii*, *Lactiplantibacillus plantarum*, *Debaryomyces hansenii*, *Kluyveromyces lactis*, *Saccharomyces cerevisiae*.
2. **`TRADITIONAL_DAIRY`** (traditional dairy cultures backed by `cFMD`, `MiFoDB`, and FDA 21 CFR Part 133, not formally QPS-evaluated): *Brevibacterium linens*, *Staphylococcus xylosus*, *Geotrichum candidum*.
3. **`FILAMENTOUS_FUNGI_STRAIN_CURATED`** (EFSA QPS-excluded taxonomic group; requires mycotoxin-free domesticated cheesemaking strains): *Penicillium roqueforti*, *Penicillium camemberti*.

### 3.2 Cross-Kingdom Metabolite Alignment & Required Model Patches
- **Dual-field `MNXM` extraction:** Extract `MNXM\d+` from both `met.annotation['metanetx.chemical']` (`iNF517`, `Lu2021`, `Yeast9`) and `met.notes` (`embl_gems`, `TANGO`, `mi_cheese`), canonicalizing cross-version synonyms (`MNXM84 -> MNXM15` for ammonium, `MNXM89602 -> MNXM390` for D-galactose) with BiGG/MetaCyc fallbacks (`EX_ppa_e -> MNXM356`, `EX_ac_e -> MNXM26`).
- **Base medium (`registry/milk_base_media.toml`):** Derived from `mi_cheese` `milk.tsv` (78 compounds, MIT) plus `{arg__L, cys__L, met__L, ncam, nmn}` (`milk_plus`). Bulk inorganic ions (`Ca2+`, `K+`, `Pi`, `SO4`, `H2O`, `H+`) are non-limiting; redox-active trace transition metals (`Fe3+`, `Fe2+`, `Cu2+`, `Co2+`, `Mn2+`, `Mo`, `Ni2+`, `Zn2+`) are capped at realistic trace micronutrient levels (`-0.05 mmol/gDW/h`, preventing unphysical anaerobic ferric-iron respiration while exceeding biomass demand >10x); free sugars (`glc__D`, `gal`, `gal_bD`) and `peamn` are blocked; free amino acids and vitamins are capped at realistic milk/curd availability (`aa_cap`, `vit_cap`) while macro-solutes (`lactose`, `lactate`, `o2`, `co2`, `nh4`, `citrate`, `propionate`, `acetate`) are dynamically coupled to the 1D spatial grid.
- **Minimal documented GEM patches (applied during offline compilation):**
  - `iNF517` (*L. lactis*): Relax chemostat-specific forced-uptake (`ub < 0`) and forced-secretion (`lb > 0`) exchange bounds to open medium defaults, and block `PFL` (`0, 0`) to enforce homolactic fermentation (`~3.8 mol L-lactate / mol lactose`).
  - `CHCC4895` (*S. thermophilus*) & `CHCC10675` (*L. lactis*): Add `L_LACt2r` + `EX_lac__L_e` (`MNXM179`) downstream of native `LDH_L` + block `PFL` (`0, 0`) so commercial starters export L-lactate homolactically rather than dumping carbon into valine/butanediol.
  - `freudenreichii.sbml` (*P. freudenreichii*): Restore reversible fumarate reductase `FRD2rpp` (`lb = -1000.0`) so anaerobic Wood–Werkman propionic fermentation (`3 L-lactate -> 2 propionate + 1 acetate + 1 CO2`) is growth-coupled in Layer A dFBA.
  - `plantarum.sbml` (*L. plantarum*): Restore reversible UDP-glucose pyrophosphorylase `GALUi` (`lb = -1000.0`) to complete the Leloir galactose pathway for anaerobic lactose fermentation.
  - *B. linens* (`SMQ_1335` & `BS258`): Add passive transport `CH4St` (`ch4s_c <=> ch4s_e`) and exchange `EX_ch4s_e` (`MNXM652`) downstream of native `METGL`.
  - *P. roqueforti* & *P. camemberti*: Add 1-line cytosolic L-lactate exchange `EX_lac__L_e` (`MNXM179`) and MetaCyc $\rightarrow$ MNXM mapping for `O2`, `NH4`, `L-lactate`.

### 3.3 Compiled Numeric IR Format
Each model is compiled once via `cobra` (`glpk`) into `data/compiled/<strain_id>/`:
- `stoich.parquet`: sparse triplet matrix `(row: int32, col: int32, val: float64)`
- `reactions.parquet`: `(idx, id, name, lb, ub, obj, is_exchange, met_id, bigg_id, mnxm_id)`
- `metabolites.parquet`: `(idx, id, name, compartment, mnxm_id, formula, charge)`
- `meta.json`: provenance, SHA-256, biomass/ATPM indices, patches, live FBA growth verification.

---

## 4. Physics & Mathematical Model

### 4.1 1D Stretched-Grid Spatial Domain & Cheese Shapes
A cheese geometry is discretized into $N_z$ (default `10`) non-uniform depth-from-rind finite-volume shells from the exposed rind surface ($z=0$) to the core ($z=L$):
- Supported first-class `curdl` shapes (with exact parallel-inset shell surface areas $A(z)$ and shell volumes $V_i = V_{\text{rem}}(z_i) - V_{\text{rem}}(z_{i+1})$, preserving exact $S/V$ ratio and wheel mass with zero extra solver cost):
  - `plug-1d` (`:half-thickness`) — planar slab baseline ($S/V = 1/L$)
  - `wheel` (`:diameter`, `:height`) — finite cylinder disk or tall drum ($S/V = \frac{2}{H} + \frac{4}{D}$)
  - `log` (`:diameter`, `:length`) — horizontal goat-cheese cylinder/roll ($S/V = \frac{2}{L_{\text{len}}} + \frac{4}{D}$)
  - `sphere` (`:diameter`) — Edam ball or spherical curd nugget ($S/V = 6/D$)
  - `brick` (`:length`, `:width`, `:height`) — square/rectangular block ($S/V = \frac{2}{a} + \frac{2}{b} + \frac{2}{c}$)
  - `pyramid` (`:base`, optional `:top` default `0mm`, `:height`) — Valençay truncated or pointed square pyramid
- Surface shell thickness $\Delta z_0 \approx 0.25\text{ mm}$ resolves the thin aerobic rind biofilm without numerical dilution.
- Subsequent shells expand geometrically ($\Delta z_{i+1} = r\,\Delta z_i$) so $\sum_i \Delta z_i = L$.
- Diffusible macro-solutes ($m \in \{\text{lactose}, \text{lactate}, \text{O}_2, \text{CO}_2, \text{NH}_4, \text{propionate}, \text{acetate}, \text{citrate}, \text{NaCl}\}$) obey conservative 1D finite-volume diffusion integrated via $\theta$-switching Crank-Nicolson ($\theta = 0.5$ when interior Fourier number $\text{Fo} \le 2.0$, switching to L-stable Backward Euler $\theta = 1.0$ on stiff steps to prevent oscillation) with implicit Backward-Euler Robin surface boundary conditions:
  $$\left(\mathbf{I} - \theta\Delta t\,\mathbf{L}_m + \Delta t\,\mathbf{R}_{\text{surf}}\right)\mathbf{C}_m^{n+1} = \left(\mathbf{I} + (1-\theta)\Delta t\,\mathbf{L}_m\right)\mathbf{C}_m^{n} + \Delta t\,\mathbf{b}_m$$
  For $\text{O}_2$, biological uptake is coupled directly into the implicit M-matrix solve alongside Robin gas transfer and optional pierced-vein aeration, guaranteeing $0 \le [\text{O}_2] \le C_{\text{eq,air}}$ strictly.
- **Boundary conditions:** Zero-flux Neumann at the core ($z=L$); Robin mass-transfer gas exchange at the rind surface ($z=0$) for $\text{O}_2$ (toward Henry's-law equilibrium with cave air), $\text{CO}_2$, and volatile $\text{NH}_3$ (proportional to the pH-speciated neutral fraction $f_{\text{NH}_3}$); surface brine/salting flux for NaCl during salting steps; moisture desorption/equilibration coupled to cave relative humidity `:rh`.

### 4.2 Charge-Balance & Casein-Buffer pH Model
Local aqueous pH in every shell is solved via exact root-finding (`brentq`) of electroneutrality:
$$[H^+] - \frac{K_w}{[H^+]} + [\text{NH}_4^+](\text{pH}) + Q_{\text{casein}}(\text{pH}) + Q_{\text{fixed}} - \sum_{a \in \{\text{Lac}, \text{Ac}, \text{Prop}, \text{Cit}\}} z_a(\text{pH})\,[A_a]_{\text{tot}} = 0$$
where $Q_{\text{casein}}(\text{pH})$ represents the effective 3-site pressed-curd casein / colloidal calcium phosphate / inorganic phosphate buffer capacity ($\text{p}K_{b1} = 5.15$, $\text{p}K_{b2} = 6.55$, $\text{p}K_{b3} = 7.55$, ~2.75× milk protein/CCP density calibrated against `mi_cheese_t1.csv` and INRAE TANGO), so fresh milk/curd starts at $\text{pH} \approx 6.65$, `330–355 mM` aqueous L-lactate drops core pH to $\approx 5.10\text{–}5.18$, and rind lactate depletion + $\text{NH}_4^+$ accumulation raises surface pH above $6.0\text{–}7.3$.

### 4.3 Conserved-Mole Drying, NaCl, and Water Activity ($a_w$)
Local water activity combines NaCl osmotic depression and moisture/cave-RH equilibration:
$$a_w(z) = \text{clip}\!\left(a_{w,\text{matrix}}(w_z) - 0.00585 \cdot S_{\%\text{w/w,aq}}(z),\; 0.75,\; 0.998\right)$$
Surface moisture $w_0$ relaxes toward the exact analytical sorption equilibrium $w_{\text{eq}}(\text{RH}, \text{NaCl}_0)$ satisfying $a_w(w_{\text{eq}}, \text{NaCl}_0) = \text{RH}/100$ and diffuses slowly across shells. Interior solute transport tracks porosity-weighted conserved moles ($\phi_w C$) so water loss naturally concentrates aqueous NaCl, lactate, and TAN with `< 1e-12` NaCl mass conservation.

### 4.4 Species Cardinal Inhibition & Layer A Persistent Warm-Start dFBA
For each active shell-species pair $(z, s)$ with $X_{z,s} > \epsilon_{\text{active}}$:
1. Compute the multiplicative Rosso cardinal activity factor $\gamma_{z,s} = \gamma_T(T)\,\gamma_{\text{pH}}(\text{pH}_z)\,\gamma_{a_w}(a_{w,z}) \in [0, 1]$.
2. Compute Monod + fair-share multi-species uptake bounds for each dynamically tracked exchange metabolite $m$:
   $$v_{\text{cap}, z, s, m} = \min\!\left(\gamma_{z,s}\,v_{\max, s, m}\,\frac{C_{z,m}}{K_{s,s,m} + C_{z,m}},\;\; \frac{C_{z,m}}{\Delta t\,\sum_{j \in \text{active}} X_{z,j}}\right)$$
3. **Single-LP L1-regularized parsimonious FBA (`L1-pFBA`) on persistent warm-started `highspy.Highs`:** Reversible and exchange columns are split into non-negative directions ($v_j = v_j^+ - v_j^-$, zero extra rows) with secondary penalty $-\epsilon (v_j^+ + v_j^-)$ ($\epsilon = 10^{-5}$, plus deterministic index tie-breaking). This eliminates FBA simplex degeneracy so warm-started and cold-started solves produce numerically identical trajectories and prevents futile ATPM substrate burning. Call 0 solves with `presolve="on"` to postsolve an initial optimal simplex basis, then switches to `presolve="off"` (dual simplex, `threads=1`) for all warm-started calls.
4. **ATPM starvation slack & weak-acid maintenance:** Every model with non-zero maintenance lower bound $v_{\text{ATPM}} \ge v_{\min}$ includes a slack column $s_{\text{atpm}} \ge 0$ (`obj = -100`) so substrate starvation yields $\mu = 0$ cleanly without LP infeasibility or basis loss. Aerobic yeasts and molds dynamically adjust maintenance ATP demand in proportion to undissociated lactic acid $[\text{HLac}]$ (plasma-membrane $\text{H}^+$-ATPase weak-acid stress).
5. **Exact mass-conservative & non-negative state updates:**
   - Biomass: $X^{n+1} = X^n \exp((\mu - k_{\text{decay}} - k_{\text{death,thermal}}(T))\Delta t) \ge 0$ with Bigelow $D/z$ thermal inactivation above $T_{\max}$, per-species, and total biofilm carrying capacities.
   - Interior/bulk solutes ($m \ne \text{O}_2$): because demand-weighted fair-share guarantees $\Delta t\,U \le C$, exact conservative update $C^{n+1} = \max(0, C^n + \Delta t(P - U))$ guarantees strict non-negativity AND exact carbon/nitrogen stoichiometry (e.g., $\Delta\text{Lactate}/\Delta\text{Lactose} \le 4.0$).
   - Finite casein peptide-N reservoir (`INIT_CASEIN_N_MM = 500 mM`) diffuses slowly toward the rind and bounds both bacterial amino-acid uptake and fungal proteolytic $\text{NH}_4^+$ deamination.
6. **Adaptive time stepping:** $\Delta t$ starts small ($0.25\text{–}0.5\text{ h}$) during the rapid 24h acidification phase and expands smoothly up to $4\text{–}6\text{ h}$ during slow ripening (~300–500 steps over 60 days).

### 4.5 Layer B Secondary Aroma Kinetics
Because biomass-maximizing dFBA predicts zero flux for non-growth-coupled aroma pathways, Layer B integrates continuous pool and VOC kinetics alongside Layer A:
- **Precursor pools, autolysis & thermal ceilings:** Casein $\xrightarrow{\text{proteolysis}}$ free amino acid pools (`FAA`); milkfat $\xrightarrow{\text{lipolysis}}$ free fatty acid pools (`FFA`, scaled stoichiometrically by `recipe.fat_fraction` so `0%`-fat curds yield zero milkfat-derived lipolysis VOCs). Enzyme activity peaks near `38–40 °C`, drops to `0` at `>= 60 °C`, and decays irreversibly via thermal denaturation (`enz_integrity`). Catalytic biomass combines active growing cells ($X\,\gamma$) and autolyzed enzymes released exclusively from previously grown cells (dormant pH-suppressed inocula with $\gamma = 0$ that never grew produce zero VOCs).
- **Volatile pathways:** Citrate (with coupled Layer A depletion) $\rightarrow$ diacetyl/acetoin; `FAA` $\rightarrow$ methanethiol/DMDS/DMTS, methional, Strecker aldehydes/alcohols, branched-chain acids, phenylacetaldehyde/2-phenylethanol, indole/skatole, $\text{H}_2\text{S}$; `FFA` $\rightarrow$ butyric/hexanoic/octanoic acids, methyl ketones (`2-pentanone`, `2-heptanone`, `2-nonanone`, `2-undecanone`), secondary alcohols, `1-octen-3-ol`, $\delta$-decalactone/$\delta$-dodecalactone, ethyl esters, with first-order volatilization/oxidation losses and batched inward diffusion. Layer A propionate, acetate, $\text{NH}_4^+$, methanethiol, and $\text{H}_2\text{S}$ feed directly into headspace partitioning without synthetic Layer B overrides.

### 4.6 Two-Phase Water/Fat Partitioning, pH Speciation, and Headspace OAV
For each VOC $i$ with bulk cheese concentration $C_{\text{tot}, i}$ ($\text{mol/kg cheese}$), cheese aqueous volume fraction $\phi_w$, fat volume fraction $\phi_f$, and octanol-water partition coefficient $K_{ow,i} = 10^{\log P_i}$:
1. Compute the neutral volatile fraction $f_{\text{neut}, i}(\text{pH}, T)$:
   - Neutral VOCs: $f_{\text{neut}} = 1$.
   - Carboxylic acids ($pK_a$): $f_{\text{neut}} = (1 + 10^{\text{pH} - \text{p}K_a})^{-1}$.
   - Ammonia ($pK_a(T) = 0.09018 + 2729.92/T$): $f_{\text{neut}} = (1 + 10^{\text{p}K_a(T) - \text{pH}})^{-1}$.
2. Partition neutral species between aqueous and milkfat phases (with empirically damped effective milkfat-emulsion partitioning $\log K_{fw} = \alpha_{\text{fat}}\,\log P_i$, $\alpha_{\text{fat}} = 0.40$ calibrated against `PMC11100000` Table 4):
   $$C_{\text{aq,neut}, i} = \frac{f_{\text{neut}, i}\,C_{\text{tot}, i}}{\phi_w + \phi_f\,f_{\text{neut}, i}\,K_{fw, i}}$$
3. Compute temperature-adjusted Henry's law volatility constant from Sander v5.0.0 (`Hvcc.f90`):
   $$K_{aw, i}(T) = K_{aw, i}(298.15)\,\exp\!\left(B_i\left(\frac{1}{T} - \frac{1}{298.15}\right)\right)$$
4. Headspace mixing ratio ($\text{ppm}_v$) and Odor Activity Value ($\text{OAV}$):
   $$y_i\,[\text{ppm}_v] = K_{aw, i}(T)\,C_{\text{aq,neut}, i}\,V_m(T)\cdot 10^6, \qquad V_m(T) = \frac{R\,T}{P}$$
   $$\text{OAV}_i = \frac{y_i\,[\text{ppm}_v]}{\text{ODT}_{\text{air}, i}\,[\text{ppm}_v]}$$
   where all 34 organic air ODTs in `registry/cheese_odorants.csv` use one self-consistent standard (`derived_from_water_ODT_x_Kaw298` at `298.15 K`, `pH 5.5` for weak acids) to eliminate cross-class ODT skew, and sensory/guard headspace `NH3` is evaluated at `max(T_cave, 20.0 °C)` (serving-temperature floor).

---

## 5. Olfactory Representation & Cheese Landmarks

- **Embedding lookup (`py/alphacheese_py/aroma/openpom.py`):** Exact RDKit canonical SMILES match against `catalogue.npz` (4,983 molecules $\times$ 256-D float32). All 34/34 organic cheese VOCs in `registry/cheese_odorants.csv` match directly.
- **Psychophysical mixture pooling:** Given per-odorant $\text{OAV}_i$, weight each embedded odorant vector $\mathbf{e}_i$ by suprathreshold logarithmic intensity $w_i = \ln(1 + \max(0, \text{OAV}_i))$ (Fechner–Weber compression preventing a single high-OAV compound from collapsing the entire spectrum):
  $$\mathbf{E}_{\text{mix}} = \frac{\sum_i w_i\,\hat{\mathbf{e}}_i}{\left\|\sum_i w_i\,\hat{\mathbf{e}}_i\right\|_2}$$
- **Explicit inorganic defect penalty:** `NH3` and `H2S` are evaluated directly via headspace $\text{ppm}_v$ and $\text{OAV}$ (`max_headspace_nh3_ppm` guard and defect penalty score).
- **Quantitative cheese landmarks (`registry/cheese_landmarks.json`):** Anchored on SIDA / OAV published datasets (`PMC11100000` Gouda, `mi_cheese` Tier 1 + literature SIDA Cheddar, Swiss/Emmental, Blue/Roquefort, Washed-Rind Munster/Limburger, Bloomy-Rind Camembert), scored through the exact same partitioning + OAV + OpenPOM pooling pipeline.

---

## 6. Declarative `curdl` DSL & `stdlib/` (V0.1)

`curdl` is a pure, total, S-expression DSL with attached SI unit literals (`20mm`, `13C`, `94%`, `34mM`, `0.05g-dw/L`, `35ppm`, `24h`, `58.5d`), first-class `(culture ...)` definitions in `stdlib/cultures.curdl`, first-class time curves (`ramp`, `pulse`, `every`), inline safety predicates (`guards`), and Cartesian sweeps (`sweep` with dotted path selectors).

Standard library modules live under `stdlib/`:
- `stdlib/cultures.curdl` — Trusted GRAS/traditional/domesticated microbial catalog (unit-checked physiology, uptake kinetics, Layer B aroma rates, safety tier, pinned SBML SHA-256).
- `stdlib/substrates.curdl` — Pressed-curd and milk presets (`curd-soft`, `curd-semi-soft`, `curd-semi-hard`, `curd-alpine`, `curd-blue`).
- `stdlib/caves.curdl` — Standard cave environments and mandatory safety guard presets (`guards-standard`, `guards-strict`).
- `stdlib/classics.curdl` — The 5 canonical baseline cheeses (`gouda-cheddar`, `swiss-emmental`, `blue-roquefort`, `bloomy-camembert`, `washed-rind-munster`).

Reference example:
```scheme
(use "stdlib/cultures.curdl")
(use "stdlib/substrates.curdl")
(use "stdlib/caves.curdl")

(recipe washed-alpine-01
  :version "0.1"
  :seed 42
  (geometry plug-1d :half-thickness 20mm :shells 10 :surface-dz 0.25mm)
  curd-semi-soft
  (consortium
    (strain lactococcus-lactis-inf517              :at :paste   :init 0.05g-dw/L)
    (strain propionibacterium-freudenreichii-tango :at :paste   :init 0.02g-dw/L)
    (strain debaryomyces-hansenii-lu2021           :at :surface :init 0.03g-dw/L)
    (strain brevibacterium-linens-smq1335          :at :surface :init 0.015g-dw/L))
  (schedule
    (stage acidification :for 24h :temp 30C :rh 90%)
    (stage brining       :for 12h :temp 14C :rh 92% :brine 8.2%)
    (stage warm-room     :for 21d :temp (ramp 14C 22C :over 3d) :rh 88%)
    (stage rind-aging    :for 38d :temp 13C :rh 94% :wash (every 4d (brine 5%))))
  guards-standard)

(sweep washed-alpine-grid
  :base washed-alpine-01
  :axes ((:schedule.rind-aging.temp [11C 13C 15C])
         (:schedule.rind-aging.rh   [88% 92% 96%])))
```

`curdl lock` validates syntax, physical dimensions, trusted culture allowlist membership, and mandatory safety guards, then emits a deterministic key-sorted SI JSON manifest (`manifest.json`) with `run_sha256` computed over the canonical scientific payload (including resolved culture kinetics and `registry/` file hashes).

---

## 7. Output Artifacts & Safety Guards

Each simulation writes a deterministic directory containing:
- `trajectory.npz`: time vector `t_h`, stretched grid `z_mm`, `dz_mm`, 3D biomass `(T, Nz, Ns)`, 3D solutes `(T, Nz, Nm)`, 2D `pH`, `aw`, `moisture`, `nh3_headspace_ppmv`, and final spatial 2D VOC profile `voc_final_ug_kg` `(Nz, N_voc)`.
- `slices_final.parquet`: end-of-ripening radial depth profile across all shells.
- `voc_profile.parquet`: per-odorant bulk concentration, aqueous neutral fraction, headspace `ppm_v`, `OAV`, and OpenPOM weight.
- `guards.json`: pass/fail status and quantitative margins for all safety and physical invariants (`allowlist_verified`, `simulation_completed`, `no_negative_mass`, `ph_at_24h` across worst shell [rind + core], `max_headspace_nh3_ppm` at `max(T, 20 °C)`, `aw_bounds`, and `pathogen_hurdle` integrating Mejlholm–Dalgaard + Jameson *L. monocytogenes* / *S. aureus* growth plus aged `S/M >= 1.50%`).
