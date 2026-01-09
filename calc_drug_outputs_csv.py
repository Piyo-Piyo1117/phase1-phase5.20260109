import os
import re
import math
import numpy as np
import pandas as pd

# =====================
# パス設定（ここ重要）
# =====================
# スクリプト配置ディレクトリを基準に絶対パス化
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

REGIMEN_CSV = os.path.join(BASE_DIR, "regimens_master.csv")
PRICES_CSV  = os.path.join(BASE_DIR, "drugs_prices.csv")

OUT_DIR = BASE_DIR
os.makedirs(OUT_DIR, exist_ok=True)

OUT_WIDE  = os.path.join(OUT_DIR, "drug_wide.csv")
OUT_STATS = os.path.join(OUT_DIR, "drug_stats.csv")
OUT_STATS_WITH_MISSING = os.path.join(OUT_DIR, "drug_stats_with_missing.csv")
OUT_REGIMEN_STATS = os.path.join(OUT_DIR, "regimen_rmc_stats.csv")
OUT_REGIMEN_STATS_WITH_MISSING = os.path.join(OUT_DIR, "regimen_rmc_stats_with_missing.csv")

# 実行確認ログ（重要：再現性とトラブル切り分け）
print("BASE_DIR:", BASE_DIR)
print("REGIMEN_CSV:", REGIMEN_CSV, "exists:", os.path.exists(REGIMEN_CSV))
print("PRICES_CSV :", PRICES_CSV,  "exists:", os.path.exists(PRICES_CSV))

if not os.path.exists(REGIMEN_CSV):
    raise FileNotFoundError(f"regimen CSVが見つかりません: {REGIMEN_CSV}")
if not os.path.exists(PRICES_CSV):
    raise FileNotFoundError(f"prices CSVが見つかりません: {PRICES_CSV}")

# =====================
# 標準患者（固定）
# =====================
HEIGHT_CM = 164.25
AGE = 65
SEX = "F"
SCR_MG_DL = 0.8

# BSAグリッド（(BSA_MAX - BSA_MIN) / BSA_STEP + 1 = 30点）
BSA_MIN, BSA_MAX, BSA_STEP = 1.516, 1.806, 0.01
BSA_GRID = np.round(np.arange(BSA_MIN, BSA_MAX + 1e-9, BSA_STEP), 3)

def calc_weight_from_bsa(bsa, height_cm):
    """DuBois式を用いて、指定BSAと身長から体重(kg)を逆算する"""
    # DuBois: BSA = 0.007184 * height(cm)^0.725 * weight(kg)^0.425
    # → weight = ((BSA / (0.007184 * height^0.725)) ** (1/0.425))
    h_pow = (height_cm ** 0.725)
    base = 0.007184 * h_pow
    if base <= 0:
        return np.nan
    return float((bsa / base) ** (1.0 / 0.425))

def calc_crcl(weight_kg, age, scr_mg_dl, sex):
    """Cockcroft-Gault式によるCrCl推定 (mL/min)"""
    if any(pd.isna(x) for x in [weight_kg, age, scr_mg_dl]):
        return np.nan
    crcl = ((140.0 - float(age)) * float(weight_kg)) / (72.0 * float(scr_mg_dl))
    if str(sex).upper().startswith("F"):
        crcl *= 0.85
    return float(crcl)

def calc_dose_one_admin(dose_value, dose_unit, bsa, weight_kg, crcl_ml_min):
    """1回投与量を算出（mg/m^2, mg/kg, mgに対応）"""
    du = str(dose_unit)
    if "mg/m^2" in du or "mg/m²" in du:
        return float(dose_value) * float(bsa)
    if "mg/kg" in du:
        return float(dose_value) * float(weight_kg)
    return float(dose_value)

def monthlyize(cost_one_admin, times, cycle_days):
    """1回投与費用を月額換算する"""
    if pd.isna(cost_one_admin) or pd.isna(times) or pd.isna(cycle_days) or float(cycle_days) == 0:
        return np.nan
    return float(cost_one_admin) * float(times) * (30.0 / float(cycle_days))

def rmc_trapezoid(bsa, y):
    """RMC: BSA範囲での費用曲線の台形積分 / 幅"""
    bsa = np.asarray(bsa, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(bsa) & np.isfinite(y)
    bsa, y = bsa[m], y[m]
    if bsa.size < 2:
        return np.nan
    idx = np.argsort(bsa)
    bsa, y = bsa[idx], y[idx]
    width = bsa[-1] - bsa[0]
    if width <= 0:
        return np.nan
    return float(np.trapz(y, bsa) / width)

def step_count(cost):
    """連続BSAで費用が変化した回数（単純）"""
    cost = np.asarray(cost, dtype=float)
    cnt = 0
    for i in range(1, len(cost)):
        if not (np.isnan(cost[i]) or np.isnan(cost[i-1])):
            if cost[i] != cost[i-1]:
                cnt += 1
    return int(cnt)

def step_count_with_reason(cost, combo):
    """費用変化をバイアル構成変化かグリッド跨ぎかに分類"""
    cost = np.asarray(cost, dtype=float)
    combo = np.asarray(combo, dtype=object)
    vial_steps = 0
    grid_steps = 0
    for i in range(1, len(cost)):
        ci, cp = cost[i], cost[i-1]
        if np.isnan(ci) or np.isnan(cp):
            continue
        if ci != cp:
            if combo[i] != combo[i-1]:
                vial_steps += 1
            else:
                grid_steps += 1
    return dict(vial=vial_steps, grid=grid_steps)

def pick_col(cols, candidates):
    """候補リストから最初に一致した列名を返す（なければNone）"""
    s = set(cols)
    for c in candidates:
        if c in s:
            return c
    return None

def to_num_series(s):
    """数値化（coerce）"""
    return pd.to_numeric(s, errors="coerce")


def strict_sum(s: pd.Series):
    """数値化後にNaNが含まれる場合はNaNを返す厳密な合計"""
    s = pd.to_numeric(s, errors="coerce")
    return np.nan if s.isna().any() else float(s.sum())

# =====================
# DP（HTMLと同じアルゴリズム：動的計画法）
# =====================
def dedupeByStrengthKeepCheapest(items):
    """strength重複は最安を残す"""
    best_price = {}
    for item in items:
        s = item[0]
        p = item[1]
        if s not in best_price or p < best_price[s]:
            best_price[s] = p
    return [(s, best_price[s]) for s in sorted(best_price.keys())]

def minCostGreedy(need, items):
    """貪欲法（大規模データ用フォールバック）"""
    if not items or need <= 0:
        return dict(cost=0.0, combo="-", waste=0.0, vials=0)
    
    pruned = dedupeByStrengthKeepCheapest(items)
    sorted_items = sorted(pruned, key=lambda x: x[0], reverse=True)
    
    remaining = need
    used = {}
    total_cost = 0
    
    for strength, price in sorted_items:
        count = int(remaining // strength)
        if count > 0:
            used[strength] = count
            total_cost += count * price
            remaining -= count * strength
    
    if remaining > 0:
        smallest = sorted_items[-1]
        used[smallest[0]] = used.get(smallest[0], 0) + 1
        total_cost += smallest[1]
        remaining -= smallest[0]
    
    combo_parts = [f"{s}mg×{n}" for s, n in sorted(used.items(), key=lambda x: -x[0])]
    combo = " + ".join(combo_parts)
    actual_total = sum(s * n for s, n in used.items())
    waste = actual_total - need
    total_vials = sum(used.values())
    
    return dict(cost=total_cost, combo=combo, waste=waste, vials=total_vials)

def min_cost_with_vials(dose, vials):
    """DP最適化（min(strength)基準の動的スケール）"""
    if not vials or not math.isfinite(dose) or dose <= 0:
        return dict(cost=0.0, combo="-", waste=0.0, vials=0)

    pruned = dedupeByStrengthKeepCheapest(vials)
    pruned = [(s, p) for s, p in pruned if s > 0]
    if not pruned:
        return dict(cost=0.0, combo="-", waste=0.0, vials=0)

    min_strength = min(s for s, _ in pruned)
    s_norm_list = [s / min_strength for s, _ in pruned]

    max_decimals = 0
    for s_norm in s_norm_list:
        s_str = f"{s_norm:.10f}".rstrip("0").rstrip(".")
        if "." in s_str:
            decimals = len(s_str.split(".")[1])
            max_decimals = max(max_decimals, decimals)

    scale = min(10 ** max_decimals, 10000) if max_decimals > 0 else 1

    arr = []
    for s_norm, (_, price) in zip(s_norm_list, pruned):
        s_u = int(round(s_norm * scale))
        arr.append((s_u, int(round(price))))

    dose_norm = dose / min_strength
    need_u = int(math.ceil(dose_norm * scale))
    max_s = max(s for s, _ in arr)
    LIMIT = need_u + max_s

    MAX_CHUNK_SIZE = 6000000
    if not math.isfinite(LIMIT) or LIMIT < 0:
        return minCostGreedy(dose, vials)
    if LIMIT > MAX_CHUNK_SIZE:
        return minCostGreedy(dose, vials)

    INF = 1e15
    dp = [INF] * (LIMIT + 1)
    prev = [-1] * (LIMIT + 1)
    pick = [-1] * (LIMIT + 1)
    cnt = [0] * (LIMIT + 1)
    dp[0] = 0

    for u in range(LIMIT + 1):
        if dp[u] == INF:
            continue
        for i, (s_u, c) in enumerate(arr):
            v_u = u + s_u
            if v_u > LIMIT:
                continue
            nc = dp[u] + c
            nb = cnt[u] + 1
            if nc < dp[v_u] or (nc == dp[v_u] and nb < cnt[v_u]):
                dp[v_u] = nc
                prev[v_u] = u
                pick[v_u] = i
                cnt[v_u] = nb

    best_u = -1
    best_cost = INF
    best_waste_u = INF
    best_vials = INF

    for u in range(need_u, LIMIT + 1):
        if dp[u] == INF:
            continue
        cost = dp[u]
        waste_u = u - need_u
        vials_used = cnt[u]
        if (cost < best_cost or
            (cost == best_cost and waste_u < best_waste_u) or
            (cost == best_cost and waste_u == best_waste_u and vials_used < best_vials)):
            best_u = u
            best_cost = cost
            best_waste_u = waste_u
            best_vials = vials_used

    if best_u < 0:
        return dict(cost=float('inf'), combo="-", waste=0.0, vials=0)

    used_u = {}
    cur = best_u
    while cur > 0 and prev[cur] >= 0:
        idx = pick[cur]
        s_u = arr[idx][0]
        used_u[s_u] = used_u.get(s_u, 0) + 1
        cur = prev[cur]

    combo_parts = []
    total_waste_mg = best_waste_u / scale * min_strength
    for s_u, n in sorted(used_u.items(), key=lambda x: -x[0]):
        s_norm = s_u / scale
        s_mg = s_norm * min_strength
        combo_parts.append(f"{s_mg:g}mg×{n}")
    combo = " + ".join(combo_parts)

    return dict(cost=best_cost, combo=combo, waste=total_waste_mg, vials=best_vials)

# =====================
# 入力読み込み（ここが空対策の要）
# =====================
df_r = pd.read_csv(REGIMEN_CSV)
df_p = pd.read_csv(PRICES_CSV)

print("regimen rows:", len(df_r), "prices rows:", len(df_p))
print("regimen cols:", df_r.columns.tolist())
print("prices cols :", df_p.columns.tolist())

# 列の同定（緑の候補を最優先）
r_cols = df_r.columns.tolist()
c_regimen = pick_col(r_cols, ["regimen_id", "regimen", "rejimen_id"])
c_abbr    = pick_col(r_cols, ["abbr"])
c_dv      = pick_col(r_cols, ["dose_value", "dose_va", "dose_v"])
c_du      = pick_col(r_cols, ["dose_unit", "dose_u"])
c_times   = pick_col(r_cols, ["times"])
c_cycle   = pick_col(r_cols, ["cycle_days", "cycle_d", "cycle_day"])

c_cancer  = pick_col(r_cols, ["cancer", "がん種"])
c_sub     = pick_col(r_cols, ["sub", "サブタイプ"])
c_rname   = pick_col(r_cols, ["regimen_nabbr", "regimen_name", "regimen_r", "regimenname"])

need_cols = [c_regimen, c_abbr, c_dv, c_du, c_times, c_cycle]
if any(c is None for c in need_cols):
    raise ValueError(f"regimen CSVの必須列が見つかりません: {need_cols}")

# 正規化データフレーム
R = pd.DataFrame({
    "regimen_id": df_r[c_regimen].astype(str).str.strip(),
    "abbr": df_r[c_abbr].astype(str).str.strip(),
    "dose_value": to_num_series(df_r[c_dv]),
    "dose_unit": df_r[c_du].astype(str),
    "times": to_num_series(df_r[c_times]),
    "cycle_days": to_num_series(df_r[c_cycle]),
    "がん種": df_r[c_cancer].astype(str) if c_cancer else "",
    "サブタイプ": df_r[c_sub].astype(str) if c_sub else "",
    "regimen_name": df_r[c_rname].astype(str) if c_rname else "",
})

before = len(R)
R = R.dropna(subset=["dose_value", "times", "cycle_days"])
print("regimen rows after numeric/dropna:", len(R), "/", before)

# prices側（緑の候補を最優先）
p_cols = df_p.columns.tolist()
p_abbr  = pick_col(p_cols, ["abbr"])
p_regid = pick_col(p_cols, ["regimen_id"])
p_bog   = pick_col(p_cols, ["brand_or_generic", "brand_or"])
p_str   = pick_col(p_cols, ["strength"])
p_price = pick_col(p_cols, ["price_yen"])

if any(c is None for c in [p_abbr, p_regid, p_bog, p_str, p_price]):
    raise ValueError("prices CSVの必須列が見つかりません")

P = pd.DataFrame({
    "abbr": df_p[p_abbr].astype(str).str.strip(),
    "regimen_id": df_p[p_regid].astype(str).str.strip() if p_regid else "",
    "brand_or_generic": df_p[p_bog].astype(str).str.lower().str.strip(),
    "strength": to_num_series(df_p[p_str]),
    "price_yen": to_num_series(df_p[p_price]),
}).dropna(subset=["strength", "price_yen"])

print("unique abbr in regimen:", R["abbr"].nunique(), "unique abbr in prices:", P["abbr"].nunique())

# =====================
# drug_wide 生成（レジメンID毎に処理）
# =====================

# =====================
# drug_wide 生成
# =====================
rows = []
missing_originator = 0
missing_generic = 0

# ユニーク化：薬剤×レジメン単位（regimen_id, abbr）で1件のみカウント
R_unique = R.drop_duplicates(subset=["regimen_id", "abbr"]).copy()
print(f"Unique (regimen_id, abbr) combinations: {len(R_unique)} (from {len(R)} total rows)")

for _, r in R_unique.iterrows():
    abbr = r["abbr"]
    regimen_id = r["regimen_id"]
    
    # レジメンIDでフィルター→abbrで照合
    p_filtered = P[(P["regimen_id"] == regimen_id) & (P["abbr"] == abbr)]
    
    if len(p_filtered) == 0:
        # 両方欠損
        missing_originator += 1
        missing_generic += 1
        originator = None
        generic = None
    else:
        originator = list(zip(p_filtered[p_filtered["brand_or_generic"].eq("originator")]["strength"],
                              p_filtered[p_filtered["brand_or_generic"].eq("originator")]["price_yen"]))
        generic    = list(zip(p_filtered[p_filtered["brand_or_generic"].eq("generic")]["strength"],
                              p_filtered[p_filtered["brand_or_generic"].eq("generic")]["price_yen"]))
        
        # 欠損チェック（フォールバックせずNone化）
        if not originator:
            originator = None
            missing_originator += 1
        if not generic:
            generic = None
            missing_generic += 1
    
    v = dict(originator=originator, generic=generic)

    for bsa in BSA_GRID:
        # BSA毎に体重とCrClを計算
        weight_kg = calc_weight_from_bsa(bsa, HEIGHT_CM)
        crcl_ml_min = calc_crcl(weight_kg, AGE, SCR_MG_DL, SEX)
        
        dose = calc_dose_one_admin(r["dose_value"], r["dose_unit"], bsa, weight_kg, crcl_ml_min)

        # 先発品の計算（欠損時はNaN）
        if v["originator"] is not None:
            ro = min_cost_with_vials(dose, v["originator"])
            mo = monthlyize(ro["cost"], r["times"], r["cycle_days"])
        else:
            ro = dict(cost=np.nan, combo="", waste=np.nan, vials=0)
            mo = np.nan
        
        # 後発品の計算（欠損時はNaN）
        if v["generic"] is not None:
            rg = min_cost_with_vials(dose, v["generic"])
            mg = monthlyize(rg["cost"], r["times"], r["cycle_days"])
        else:
            rg = dict(cost=np.nan, combo="", waste=np.nan, vials=0)
            mg = np.nan

        rows.append({
            "regimen_id": r["regimen_id"],
            "がん種": r["がん種"],
            "サブタイプ": r["サブタイプ"],
            "regimen_name": r["regimen_name"],
            "abbr": abbr,
            "BSA": float(bsa),

            "dose_unit": r["dose_unit"],
            "calculated_dose_1回": float(dose),
            "times": float(r["times"]),
            "cycle_days": float(r["cycle_days"]),

            "月額金額_先発": mo,
            "月額金額_後発": mg,
            "月額金額_差額": mo - mg if (pd.notna(mo) and pd.notna(mg)) else np.nan,

            "1回_先発": ro["cost"],
            "1回_後発": rg["cost"],
            "combo_先発": ro["combo"],
            "combo_後発": rg["combo"],
            "waste_先発": ro["waste"],
            "waste_後発": rg["waste"],
            "vials_先発": int(ro["vials"]),
            "vials_後発": int(rg["vials"]),
        })

drug_wide = pd.DataFrame(rows)
drug_wide.to_csv(OUT_WIDE, index=False, encoding="utf-8-sig")
print("Saved:", OUT_WIDE, "rows=", len(drug_wide))
print("  missing_originator:", missing_originator, "missing_generic:", missing_generic)

# =====================
# drug_stats（RMC/段差/min/max）
# =====================
group_cols = ["regimen_id", "abbr"]
stats_rows = []

for keys, g in drug_wide.groupby(group_cols, dropna=False):
    g = g.sort_values("BSA")
    bsa = g["BSA"].to_numpy()
    yO = g["月額金額_先発"].to_numpy()
    yG = g["月額金額_後発"].to_numpy()
    yD = g["月額金額_差額"].to_numpy()
    comboO = g["combo_先発"].to_numpy()
    comboG = g["combo_後発"].to_numpy()
    
    # 欠損判定（1点でもNaNならFalse）
    has_originator = not np.any(np.isnan(yO))
    has_generic = not np.any(np.isnan(yG))
    
    # 段差分類
    step_O = step_count_with_reason(yO, comboO)
    step_G = step_count_with_reason(yG, comboG)

    stats_rows.append({
        "regimen_id": keys[0],
        "abbr": keys[1],
        "has_originator": has_originator,
        "has_generic": has_generic,
        "BSA_min": float(np.nanmin(bsa)),
        "BSA_max": float(np.nanmax(bsa)),
        "RMC_先発": rmc_trapezoid(bsa, yO),
        "RMC_後発": rmc_trapezoid(bsa, yG),
        "RMC_差額": rmc_trapezoid(bsa, yD),
        "段差数_月額金額_先発": step_count(yO),
        "段差数_月額金額_後発": step_count(yG),
        "段差数_月額金額_差額": step_count(yD),
        "vial_steps_先発": step_O["vial"],
        "grid_steps_先発": step_O["grid"],
        "vial_steps_後発": step_G["vial"],
        "grid_steps_後発": step_G["grid"],
        "min_月額金額_差額": float(np.nanmin(yD)),
        "max_月額金額_差額": float(np.nanmax(yD)),
    })

drug_stats_all = pd.DataFrame(stats_rows).sort_values(["regimen_id", "abbr"])

# 完全データのみ（両方存在）
drug_stats = drug_stats_all[(drug_stats_all["has_originator"]) & (drug_stats_all["has_generic"])].copy()
drug_stats = drug_stats.drop(columns=["has_originator", "has_generic"])
drug_stats.to_csv(OUT_STATS, index=False, encoding="utf-8-sig")
print("Saved:", OUT_STATS, "rows=", len(drug_stats), "(complete data only)")

# 欠損含む全データ
drug_stats_all.to_csv(OUT_STATS_WITH_MISSING, index=False, encoding="utf-8-sig")
print("Saved:", OUT_STATS_WITH_MISSING, "rows=", len(drug_stats_all), "(with missing data)")

# =====================
# regimen_rmc_stats（レジメン毎のRMC統計）
# =====================
# regimen_id + BSA毎に全薬剤の月額金額を合計（regimen_nameで分けない）
# NaN対応：nansum（NaNを0として扱う）ではなく、sum（NaN伝播）を使用
regimen_totals = drug_wide.groupby(["regimen_id", "がん種", "サブタイプ", "BSA"], dropna=False).agg({
    "月額金額_先発": strict_sum,
    "月額金額_後発": strict_sum,
    "月額金額_差額": strict_sum,
    "combo_先発": lambda x: " | ".join(x.astype(str)),  # 全薬剤のcomboを連結
    "combo_後発": lambda x: " | ".join(x.astype(str)),  # 全薬剤のcomboを連結
    "regimen_name": lambda x: " / ".join(sorted(x.unique()))  # 全てのregimen_nameを連結
}).reset_index()

regimen_stats_rows = []

for keys, g in regimen_totals.groupby(["regimen_id", "がん種", "サブタイプ"], dropna=False):
    g = g.sort_values("BSA")
    bsa = g["BSA"].to_numpy()
    yO = g["月額金額_先発"].to_numpy()
    yG = g["月額金額_後発"].to_numpy()
    yD = g["月額金額_差額"].to_numpy()
    comboO = g["combo_先発"].to_numpy()
    comboG = g["combo_後発"].to_numpy()
    
    # 欠損判定（1点でもNaNならFalse）
    has_originator = not np.any(np.isnan(yO))
    has_generic = not np.any(np.isnan(yG))
    
    # 段差分類
    step_O = step_count_with_reason(yO, comboO)
    step_G = step_count_with_reason(yG, comboG)

    regimen_stats_rows.append({
        "regimen_id": keys[0],
        "がん種": keys[1],
        "サブタイプ": keys[2],
        "regimen_name": g["regimen_name"].iloc[0],
        "has_originator": has_originator,
        "has_generic": has_generic,
        "BSA_min": float(np.nanmin(bsa)),
        "BSA_max": float(np.nanmax(bsa)),
        "RMC_先発": rmc_trapezoid(bsa, yO),
        "RMC_後発": rmc_trapezoid(bsa, yG),
        "RMC_差額": rmc_trapezoid(bsa, yD),
        "段差数_月額金額_先発": step_count(yO),
        "段差数_月額金額_後発": step_count(yG),
        "段差数_月額金額_差額": step_count(yD),
        "vial_steps_先発": step_O["vial"],
        "grid_steps_先発": step_O["grid"],
        "vial_steps_後発": step_G["vial"],
        "grid_steps_後発": step_G["grid"],
        "min_月額金額_先発": float(np.nanmin(yO)),
        "max_月額金額_先発": float(np.nanmax(yO)),
        "min_月額金額_後発": float(np.nanmin(yG)),
        "max_月額金額_後発": float(np.nanmax(yG)),
        "min_月額金額_差額": float(np.nanmin(yD)),
        "max_月額金額_差額": float(np.nanmax(yD)),
    })

regimen_stats_all = pd.DataFrame(regimen_stats_rows).sort_values("regimen_id")

# 完全データのみ（両方存在）
regimen_stats = regimen_stats_all[(regimen_stats_all["has_originator"]) & (regimen_stats_all["has_generic"])].copy()
regimen_stats = regimen_stats.drop(columns=["has_originator", "has_generic"])
regimen_stats.to_csv(OUT_REGIMEN_STATS, index=False, encoding="utf-8-sig")
print("Saved:", OUT_REGIMEN_STATS, "rows=", len(regimen_stats), "(complete data only)")

# 欠損含む全データ
regimen_stats_all.to_csv(OUT_REGIMEN_STATS_WITH_MISSING, index=False, encoding="utf-8-sig")
print("Saved:", OUT_REGIMEN_STATS_WITH_MISSING, "rows=", len(regimen_stats_all), "(with missing data)")
