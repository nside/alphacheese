# AlphaCheese & `curdl` — Technical Specification (Draft v0.2)

## 1. Executive Summary

AlphaCheese is a computational cheesemaking discovery engine that simulates 1D rind-to-core microbial ecology, physicochemical ripening, secondary volatile organic compound (VOC) generation, and headspace olfactory perception.

Draft v0.2 incorporates all empirical findings from the live V0 feasibility audit (macOS arm64, 16-core Apple Silicon, Python 3.12.12, `cobra 0.32.1`, `highspy 1.16.1`, `rustc 1.99.1`):
- **Two-layer biological simulation:** Separating **Layer A** (1D spatial dFBA for macro-fermentation & microbial succession) from **Layer B** (secondary aroma kinetics for proteolysis, lipolysis, and non-growth-coupled cheese VOCs).
- **Pre-built, live-verified GEM roster:** 10+ cross-kingdom starter, adjunct, yeast, and surface-ripening models aligned via dual-field MetaNetX (`MNXM`) extraction + canonical ID normalization — no `CarveMe` or `SMETANA` in V0.
- **Zero-PyTorch Apple Silicon Olfaction:** Precomputed 256-D OpenPOM embeddings (`sachin-kukkar/ai-nose-openpom` `catalogue.npz`) covering 34/34 organic cheese VOCs, paired with audited ODT/Henry's-law/$\log P$ tables and quantitative SIDA/OAV cheese family landmarks (replacing raw `FlavorDB2`).
- **Staged implementation:** Prove physics, biology, landmark calibration, and HiGHS warm-start throughput in Python/`highspy` (**Spike 0**), then build the declarative Rust `curdl` CLI (`check`/`lock`), then port `dfba-sim` to Rust `highs` v2.4.0 once Spike 0 passes.

---

## 2. Architecture & Build Order

| Phase | Scope | Status |
|---|---|---|
| **Spike 0 (Python + `highspy`)** | Offline SBML $\rightarrow$ Parquet IR compiler; 1D stretched-grid Crank-Nicolson + warm-started `highspy` Layer A dFBA; Layer B aroma kinetics + 2-phase water/fat $\log P$ + Henry's law $K_{aw}(T)$; OpenPOM landmark scorer; 4 automated validation gates + 60-day benchmark. | **Active** |
| **Milestone 1 (Rust `curdl` CLI)** | Declarative S-expression parser (`def`, typed SI units, `recipe`, `guards`, Cartesian `sweep`), SHA-256 allowlist validator, canonical manifest lockfile (`curdl check`, `curdl lock`). | Next |
| **Milestone 2 (Rust `dfba-sim`)** | Port validated Spike 0 physics engine to Rust `highs` v2.4.0 (`change_column_bounds`, `From<SolvedModel> for Model`, `set_threads(1)`) with Rayon multi-core sweep execution if Python throughput is insufficient. | Planned |
| **V0.2 Extensions** | Higher-order `curdl` forms (`fn`, `map`, `let`, `merge`), `pom-mix` (PyTorch Geometric) mixture model, AGORA2 models (*L. helveticus*, *L. mesenteroides*), 2D axisymmetric wheel geometry. | Deferred |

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

### 4.1 1D Stretched-Grid Spatial Domain
A cheese half-thickness $L$ (typically $20\text{–}50\text{ mm}$) is discretized into $N_z$ (default `10`) non-uniform finite-volume shells from the rind surface ($z=0$) to the core symmetry plane ($z=L$):
- Surface shell thickness $\Delta z_0 \approx 0.25\text{ mm}$ resolves the thin aerobic rind biofilm without numerical dilution.
- Subsequent shells expand geometrically ($\Delta z_{i+1} = r\,\Delta z_i$) so $\sum_i \Delta z_i = L$.
- Diffusible macro-solutes ($m \in \{\text{lactose}, \text{lactate}, \text{O}_2, \text{CO}_2, \text{NH}_4, \text{propionate}, \text{acetate}, \text{citrate}, \text{NaCl}\}$) obey conservative 1D finite-volume diffusion integrated via $\theta$-switching Crank-Nicolson ($\theta = 0.5$ when interior Fourier number $\text{Fo} \le 2.0$, switching to L-stable Backward Euler $\theta = 1.0$ on stiff steps to prevent oscillation) with implicit Backward-Euler Robin surface boundary conditions:
  $$\left(\mathbf{I} - \theta\Delta t\,\mathbf{L}_m + \Delta t\,\mathbf{R}_{\text{surf}}\right)\mathbf{C}_m^{n+1} = \left(\mathbf{I} + (1-\theta)\Delta t\,\mathbf{L}_m\right)\mathbf{C}_m^{n} + \Delta t\,\mathbf{b}_m$$
  For $\text{O}_2$, biological uptake is coupled directly into the implicit M-matrix solve alongside Robin gas transfer and optional pierced-vein aeration, guaranteeing $0 \le [\text{O}_2] \le C_{\text{eq,air}}$ strictly.
- **Boundary conditions:** Zero-flux Neumann at the core ($z=L$); Robin mass-transfer gas exchange at the rind surface ($z=0$) for $\text{O}_2$ (toward Henry's-law equilibrium with cave air), $\text{CO}_2$, and volatile $\text{NH}_3$ (proportional to the pH-speciated neutral fraction $f_{\text{NH}_3}$); surface brine/salting flux for NaCl during salting steps; moisture desorption/equilibration coupled to cave relative humidity `:rh`.

### 4.2 Charge-Balance & Casein-Buffer pH Model
Local aqueous pH in every shell is solved via exact root-finding (`brentq`) of electroneutrality:
$$[H^+] - \frac{K_w}{[H^+]} + [\text{NH}_4^+](\text{pH}) + Q_{\text{casein}}(\text{pH}) + Q_{\text{fixed}} - \sum_{a \in \{\text{Lac}, \text{Ac}, \text{Prop}, \text{Cit}\}} z_a(\text{pH})\,[A_a]_{\text{tot}} = 0$$
where $Q_{\text{casein}}(\text{pH})$ represents the effective 3-site casein / colloidal calcium phosphate / inorganic phosphate buffer capacity of milk/curd ($\text{p}K_{b1} = 5.15$, $\text{p}K_{b2} = 6.55$, $\text{p}K_{b3} = 7.55$), calibrated so fresh milk starts at $\text{pH} \approx 6.65$, 120–135 mM L-lactate drops core pH to $\approx 5.05\text{–}5.20$, and rind lactate depletion + $\text{NH}_4^+$ accumulation raises surface pH above $6.0\text{–}7.2$.

### 4.3 Moisture, NaCl, and Water Activity ($a_w$)
Local water activity combines NaCl osmotic depression and moisture/cave-RH equilibration:
$$a_w(z) = \text{clip}\!\left(a_{w,\text{matrix}}(w_z) - 0.00585 \cdot S_{\%\text{w/w,aq}}(z),\; 0.75,\; 0.998\right)$$
where surface moisture $w_0$ relaxes toward the sorption isotherm equilibrium with cave `:rh` and diffuses slowly across shells.

### 4.4 Species Cardinal Inhibition & Layer A Persistent Warm-Start dFBA
For each active shell-species pair $(z, s)$ with $X_{z,s} > \epsilon_{\text{active}}$:
1. Compute the multiplicative Rosso cardinal activity factor $\gamma_{z,s} = \gamma_T(T)\,\gamma_{\text{pH}}(\text{pH}_z)\,\gamma_{a_w}(a_{w,z}) \in [0, 1]$.
2. Compute Monod + fair-share multi-species uptake bounds for each dynamically tracked exchange metabolite $m$:
   $$v_{\text{cap}, z, s, m} = \min\!\left(\gamma_{z,s}\,v_{\max, s, m}\,\frac{C_{z,m}}{K_{s,s,m} + C_{z,m}},\;\; \frac{C_{z,m}}{\Delta t\,\sum_{j \in \text{active}} X_{z,j}}\right)$$
3. **Single-LP L1-regularized parsimonious FBA (`L1-pFBA`) on persistent warm-started `highspy.Highs`:** Reversible and exchange columns are split into non-negative directions ($v_j = v_j^+ - v_j^-$, zero extra rows) with secondary penalty $-\epsilon (v_j^+ + v_j^-)$ ($\epsilon = 10^{-5}$, plus deterministic index tie-breaking). This eliminates FBA simplex degeneracy so warm-started and cold-started solves produce numerically identical trajectories and prevents futile ATPM substrate burning. Call 0 solves with `presolve="on"` to postsolve an initial optimal simplex basis, then switches to `presolve="off"` (dual simplex, `threads=1`) for all warm-started calls.
4. **ATPM starvation slack & weak-acid maintenance:** Every model with non-zero maintenance lower bound $v_{\text{ATPM}} \ge v_{\min}$ includes a slack column $s_{\text{atpm}} \ge 0$ (`obj = -100`) so substrate starvation yields $\mu = 0$ cleanly without LP infeasibility or basis loss. Aerobic yeasts and molds dynamically adjust maintenance ATP demand in proportion to undissociated lactic acid $[\text{HLac}]$ (plasma-membrane $\text{H}^+$-ATPase weak-acid stress).
5. **Exact mass-conservative & non-negative state updates:**
   - Biomass: $X^{n+1} = X^n \exp((\mu - k_{\text{decay}})\Delta t) \ge 0$ with per-species and total biofilm carrying capacities.
   - Interior/bulk solutes ($m \ne \text{O}_2$): because demand-weighted fair-share guarantees $\Delta t\,U \le C$, exact conservative update $C^{n+1} = \max(0, C^n + \Delta t(P - U))$ guarantees strict non-negativity AND exact carbon/nitrogen stoichiometry (e.g., $\Delta\text{Lactate}/\Delta\text{Lactose} \le 4.0$).
   - Finite casein peptide-N reservoir (`casein_n_mM`) diffuses slowly toward the rind and bounds both bacterial amino-acid uptake and fungal proteolytic $\text{NH}_4^+$ deamination.
6. **Adaptive time stepping:** $\Delta t$ starts small ($0.25\text{–}0.5\text{ h}$) during the rapid 24h acidification phase and expands smoothly up to $4\text{–}6\text{ h}$ during slow ripening (~300–500 steps over 60 days).

### 4.5 Layer B Secondary Aroma Kinetics
Because biomass-maximizing dFBA predicts zero flux for non-growth-coupled aroma pathways, Layer B integrates continuous pool and VOC kinetics alongside Layer A:
- **Precursor pools & autolysis:** Casein $\xrightarrow{\text{proteolysis}}$ free amino acid pools (`FAA`); milkfat $\xrightarrow{\text{lipolysis}}$ free fatty acid pools (`FFA`). Catalytic biomass combines active growing cells ($X\,\gamma$) and autolyzed enzymes released exclusively from previously grown cells (dormant pH-suppressed inocula with $\gamma = 0$ that never grew produce zero VOCs).
- **Volatile pathways:** Citrate $\rightarrow$ diacetyl/acetoin; `FAA` $\rightarrow$ methanethiol/DMDS/DMTS, methional, Strecker aldehydes/alcohols, branched-chain acids, phenylacetaldehyde/2-phenylethanol, indole/skatole; `FFA` $\rightarrow$ butyric/hexanoic/octanoic acids, methyl ketones (`2-pentanone`, `2-heptanone`, `2-nonanone`, `2-undecanone`), secondary alcohols, `1-octen-3-ol`, $\delta$-decalactone/$\delta$-dodecalactone, ethyl esters, with first-order volatilization/oxidation losses and batched inward diffusion. Layer A propionate, acetate, and $\text{NH}_4^+$ feed directly into headspace partitioning without synthetic Layer B overrides.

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
   where audited air ODTs derive directly from `abraham_2012` when available, or from audited aqueous ODTs (`Hvard24` / `PMC11100000` / `PMC13682184`) converted consistently via $K_{aw,i}(298.15)\,V_m(298.15)$.

---

## 5. Olfactory Representation & Cheese Landmarks

- **Embedding lookup (`py/alphacheese_py/aroma/openpom.py`):** Exact RDKit canonical SMILES match against `catalogue.npz` (4,983 molecules $\times$ 256-D float32). All 34/34 organic cheese VOCs in `registry/cheese_odorants.csv` match directly.
- **Psychophysical mixture pooling:** Given per-odorant $\text{OAV}_i$, weight each embedded odorant vector $\mathbf{e}_i$ by suprathreshold logarithmic intensity $w_i = \ln(1 + \max(0, \text{OAV}_i))$ (Fechner–Weber compression preventing a single high-OAV compound from collapsing the entire spectrum):
  $$\mathbf{E}_{\text{mix}} = \frac{\sum_i w_i\,\hat{\mathbf{e}}_i}{\left\|\sum_i w_i\,\hat{\mathbf{e}}_i\right\|_2}$$
- **Explicit inorganic defect penalty:** `NH3` and `H2S` are evaluated directly via headspace $\text{ppm}_v$ and $\text{OAV}$ (`max_headspace_nh3_ppm` guard and defect penalty score).
- **Quantitative cheese landmarks (`registry/cheese_landmarks.json`):** Anchored on SIDA / OAV published datasets (`PMC11100000` Gouda, `mi_cheese` Tier 1 + literature SIDA Cheddar, Swiss/Emmental, Blue/Roquefort, Washed-Rind Munster/Limburger, Bloomy-Rind Camembert), scored through the exact same partitioning + OAV + OpenPOM pooling pipeline.

---

## 6. Declarative `curdl` DSL (V0.1 Target Schema)

Once Spike 0 passes, the Rust `curdl` compiler will parse declarative S-expression recipes and compile them into canonical locked simulation manifests (`manifest.lock.json`):
```lisp
(def cave-washed {:temp 13 C :rh 94 %})

(recipe "munster-v0"
  :geometry {:half-thickness 20 mm :shells 10 :surface-dz 0.25 mm}
  :milk-base "registry/milk_base_media.toml"
  :cultures [{:strain "lactococcus_lactis_inf517" :zone :paste :inoculum 0.05 g-dw/L}
             {:strain "debaryomyces_hansenii_lu2021" :zone :surface :inoculum 0.02 g-dw/L}
             {:strain "brevibacterium_linens_smq1335" :zone :surface :inoculum 0.01 g-dw/L}]
  :schedule [{:stage "acidification" :duration 24 h :temp 30 C :rh 85 %}
             {:stage "ripening"      :duration 59 d :env cave-washed}]
  :guards {:ph-at-24h-max 5.3
           :max-headspace-nh3 25 ppm
           :allow-negative-mass false})

(sweep "washed-rh-grid"
  :base "munster-v0"
  :grid {:schedule.1.env.rh [88 % 92 % 96 %]
         :schedule.1.env.temp [11 C 13 C 15 C]})
```

---

## 7. Output Artifacts & Safety Guards

Each simulation writes a deterministic directory containing:
- `trajectory.npz`: time vector `t_h`, stretched grid `z_mm`, `dz_mm`, 3D biomass `(T, Nz, Ns)`, 3D solutes `(T, Nz, Nm)`, 2D `pH`, `aw`, `moisture`, `nh3_headspace_ppmv`, and final spatial 2D VOC profile `voc_final_ug_kg` `(Nz, N_voc)`.
- `slices_final.parquet`: end-of-ripening radial depth profile across all shells.
- `voc_profile.parquet`: per-odorant bulk concentration, aqueous neutral fraction, headspace `ppm_v`, `OAV`, and OpenPOM weight.
- `guards.json`: pass/fail status and quantitative margins for all safety and physical invariants (`ph_at_24h`, `no_negative_mass`, `max_headspace_nh3_ppm`, `aw_bounds`, `allowlist_verified`).
