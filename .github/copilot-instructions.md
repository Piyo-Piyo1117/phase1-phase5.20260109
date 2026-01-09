# Copilot Instructions: Cancer Drug Cost Optimization Analysis

## Project Overview

This codebase analyzes and optimizes pharmaceutical costs in cancer chemotherapy regimens across Japan. The research investigates how originator (先発) and generic (後発) drug vial combinations affect per-patient monthly treatment costs as a function of body surface area (BSA, m²).

**Core Objective**: Identify vial formulations (newly introduced or consolidated) that can reduce waste and cost without compromising patient coverage across the full BSA spectrum.

## Architecture: 4-Phase Analysis Pipeline

### Phase 1-2: Baseline Analysis & Outlier Detection
- **Input**: `drug_wide.csv`, `regimen_master.csv`, `drugs_prices.csv`
- **Key Scripts**: `phase2_outlier_analysis.py`, `phase2_outlier_visualization.py`
- **Outputs**: `phase2_drug_step_metrics.csv`, `regimen_rmc_stats.csv`
- **Purpose**: Detect cost "jumps" (段差) as BSA increases; identify drugs/regimens with largest price discontinuities using P95 percentile threshold
- **Key Metrics**:
  - `|最大ジャンプ幅|_先発/後発`: Maximum cost jump in originator/generic pricing
  - `段差数`: Number of cost steps per drug-regimen pair

### Phase 3: Y-Scan Optimization (Vial Strength Search)
- **Key Script**: [phase3_Y_scan_local.py](../phase3_Y_scan_local.py) (local execution) or [phase3_Y_scan_improved.py](../phase3_Y_scan_improved.py) (Google Colab)
- **Algorithm**: Dynamic Programming (DP) with fallback to greedy algorithm
  - P95 outlier detection → dose_unit filtering (mg/m² or mg/kg) → DP vial optimization
  - ABC analysis: cumulative reduction ranking (A群 70%, B群 90%, C群 100%)
  - For each Y candidate: compute optimal vial combo via `min_cost_with_vials()`
  - Calculates: cost, waste (over-dosing), vial count, monthly savings
- **Critical Functions**:
  - `min_cost_with_vials(dose, vials)`: DP solution for bin-packing drug vials with cost optimization
  - `dedupeByStrengthKeepCheapest()`: Duplicate vial strength resolution (keep lowest price)
  - `minCostGreedy()`: Fallback for large datasets (LIMIT > 6M)
- **Output**: Separate outputs for originator & generic:
  - `phase3_Y_scan_result_originator.csv` (529 rows, 10 drugs analyzed)
  - `phase3_ABC_analysis_originator.csv` (10 unique drugs, A/B/C classification)
  - `phase3_Y_vs_delta_cost_originator.png` (5 A-group drugs visualized with red title + optimal Y labels)

### Phase 4: Pareto Analysis & Representative Point Selection
- **Input**: Phase 3 results (phase3_Y_scan_result_originator.csv)
- **Key Script**: [phase4_regimen_level_classification.py](../phase4_regimen_level_classification.py)
- **Algorithm**:
  1. **Pareto Frontier Detection**: Identify non-dominated points in (coverage, reduction) 2D space
  2. **Representative 3-Point Selection**:
     - **max_delta**: Highest monthly cost reduction
     - **max_coverage**: Highest improvement rate (% of cases improved)
     - **balanced**: Highest normalized score: `norm(coverage) + norm(reduction)`
  3. **Cross-Regimen Statistics**: Calculate median, IQR for same Y values across regimens
- **Output**:
  - `phase4_pair_all_points_with_pareto.csv` (529 rows with Pareto flag)
  - `phase4_pair_rep3_points.csv` (23 representative points, 2-3 per drug)
  - `phase4_Y_statistics.csv` (149 unique Y values with statistics)
  - Visualizations: `phase4_all_points_global.png`, `phase4_topN_pairs_pareto_grid.png`

## Critical Data Structures

### Master Tables
- **`drug_wide.csv`**: Per-case drug administration (regimen_id, abbr, BSA, calculated_dose_1回, times, cycle_days)
- **`regimen_master.csv`**: Regimen definitions (regimen_id, regimen_name, dose_value, dose_unit, times, cycle_days)
- **`drugs_prices.csv`**: Vial catalog (abbr, strength, price_yen, brand_or_generic)

### Key Columns & Conventions
- **BSA calculations**: Always BSA-dependent doses scaled by `BSA (m²)`
- **dose_unit**: 
  - `"mg/m^2"` or `"mg/m²"` → multiply dose by BSA
  - `"mg"` → absolute dose
- **Encoding**: UTF-8-sig (BOM) for all CSVs
- **Japanese column names**: Consistently used (e.g., `月額_先発`, `最大ジャンプ幅_先発`)

## Vial Optimization Algorithm (Phase 3)
See [phase3_Y_scan_local.py](../phase3_Y_scan_local.py) (lines 111-180) for the core DP implementation.

### Why DP Over Greedy?
- **Goal**: Minimize cost to achieve dose ≥ target
- **Constraint**: Available vials have discrete strengths (e.g., 50, 100, 250mg)
- **Challenge**: Strength duplicates at different prices; scaling for decimal strengths

### DP Implementation Details ([phase3_Y_scan_improved.py](../phase3_Y_scan_improved.py), lines 111-160)
1. **Dedup**: Keep cheapest vial per strength
2. **Scaling**: Convert decimals to integers (up to 10⁴ scale) for DP array
3. **Recursion**: `dp[u]` = minimum cost to dose exactly `u` units
4. **Fallback**: If `LIMIT > 6,000,000`, use `minCostGreedy()` to avoid memory OOM

### Output Format
```python
{
  'cost': float,           # Total cost (yen)
  'combo': str,            # Human-readable combo "100mg×2 + 50mg×1"
  'waste': float,          # Over-dosed mg
  'vials': int             # Total vial count
}
```

## Unique Patterns & Conventions

### 1. ABC Analysis for Drug Prioritization
- **Location**: [phase3_Y_scan_local.py](../phase3_Y_scan_local.py) (lines 420-470)
- **Logic**: Rank drugs by cumulative cost reduction; classify into A/B/C groups
- **Thresholds**: `ABC_A_THRESHOLD = 0.70` (A群), `ABC_B_THRESHOLD = 0.90` (B群), rest = C群
- **Output**: Only A群 drugs plotted (top 5 for originator: ISATUX, PANITU, POLATU, T-DM1, RAMUCI)
- **Why**: Pareto principle—focus on high-impact drugs for visualization clarity

### 2. RMC (Relative Maximum Cost) Trapezoid Calculation
- **Function**: [check_etp.py](../check_etp.py) (line 27)
- **Purpose**: Integrate cost curve across BSA range (area under curve)
- **Use**: Compare originator vs generic cost burden per regimen

### 3. Cost Step Detection
- **Function**: `detect_cost_steps()` in [visualize_drugs_interactive.py](../visualize_drugs_interactive.py) (around line 41)
- **Threshold**: `abs(current_cost - prev_cost) > 0.01` (yen)
- **Visualization**: Vertical lines on BSA-cost plots mark step boundaries

### 4. String dtype for IDs
- **Convention**: regimen_id, abbr always read as `dtype="string"` (not `str`)
- **Reason**: Pandas nullable string type handles missing values correctly in groupby/filtering

## Workflow: Adding a New Vial Strength or Regimen

1. **Update `drugs_prices.csv`**: Add the new vial strength, then run [phase3_Y_scan_local.py](../phase3_Y_scan_local.py) (or [phase3_Y_scan_improved.py](../phase3_Y_scan_improved.py) for Google Colab)
   - Automatically detects new strength in drugs_prices.csv
   - DP recomputes optimal vial combinations
   - Generates separate originator/generic results
3. **Inspect Phase 3 outputs**: 
   - `phase3_Y_scan_result_originator.csv` / `generic.csv` → Check if Y_mg aligns with new strength
   - `phase3_ABC_analysis_originator.csv` → ABC classification (A/B/C群)
   - `figs2/phase3_Y_vs_delta_cost_originator.png` → Red title, optimal Y labels on dashed line
4. **Run Phase 4** (optional): [phase4_regimen_level_classification.py](../phase4_regimen_level_classification.py)
   - Aggregates across regimens
   - Generates Pareto analysis + representative 3-point selection
   - Outputs: `phase4_pair_rep3_points.csv`, `phase4_Y_statistics.csv`, Pareto visualizationh
   - `figs2/phase3_Y_vs_delta_cost_*.png` → Visual validation of savings

## Common Pitfalls & Debugging

| Issue | Root Cause | Fix |
|-------|-----------|-----|
| NaN in calculated_dose_1回 | coerce errors (non-numeric BSA or dose_value) | Check dtype in load; validate source CSV |
| DP timeout (>30s) | LIMIT > 6M (huge vial set) | DP auto-fallback to greedy; acceptable for Phase 3 |
| Step detection fails | Cost column not sorted by BSA | Pre-sort input by BSA before `detect_cost_steps()` |
| Missing drug in Phase 3 output | abbr not in phase2_drug_step_metrics.csv | Run Phase 2 first; verify abbr spelling |

## External Dependencies

```
pandas >= 2.0.0      # Data manipulation
numpy >= 1.24.0      # Numerical arrays
matplotlib >= 3.7.0  # Static plots
plotly >= 5.18.0     # Interactive visualizations
kaleido >= 0.2.1     # HTML export (Plotly)
```

## File Naming Conventions

- **phase[N]_*.py**: Analysis script for phase N
- **phase[N]_*.csv**: Output data written in the repo root; core vial optimization lives in [phase3_Y_scan_local.py](../phase3_Y_scan_local.py) (lines 111-180)
- **P95 Outlier & Filtering**: [phase3_Y_scan_local.py](../phase3_Y_scan_local.py) (lines 168-207) — P95 detection, dose_unit conditions
- **ABC Analysis**: [phase3_Y_scan_local.py](../phase3_Y_scan_local.py) (lines 420-470) — cumulative ranking, A/B/C classification
- **Visualization with Labels**: [phase3_Y_scan_local.py](../phase3_Y_scan_local.py) (lines 446-498) — figure title (red), optimal Y annotation
- **Pareto Detection**: [phase4_regimen_level_classification.py](../phase4_regimen_level_classification.py) (lines 44-58) — non-dominated point masking
- **Representative 3-Point Selection**: [phase4_regimen_level_classification.py](../phase4_regimen_level_classification.py) (lines 60-110) — max_delta/max_coverage/balanced logic
- **check_*.py**: Diagnostic/validation scripts (one-off analysis)
- **design_vial_master.csv**: Manual vial design decisions (reference only)

## Key References in Code

- **Dynamic Programming Logic**: [phase3_Y_scan_improved.py](../phase3_Y_scan_improved.py) (lines 111-180) — core vial optimization
- **ABC Filtering**: [phase3_Y_scan_improved.py](../phase3_Y_scan_improved.py) (lines 481-520) — drug selection for plotting
- **Outlier Cause Attribution**: [phase2_outlier_visualization.py](../phase2_outlier_visualization.py) (lines 80-135) — root cause analysis of cost jumps
- **ETP Calculation Flow**: [etp_calculation_flow.py](../etp_calculation_flow.py) — worked example of dose→cost pipeline

---

**Last Updated**: 2026-01-07  
**Language**: Python 3.8+  
**Encoding**: UTF-8-sig (all CSV inputs/outputs)
