import os
import sys
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Google Colab環境の判定
try:
    from google.colab import files  # type: ignore
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# 日本語フォント設定（Google Colab対応）
if IN_COLAB:
    # Google Colabの場合
    import subprocess
    subprocess.run(['apt-get', 'install', 'fonts-noto-cjk', '-y', '-qq'], check=False)
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
else:
    # ローカル環境の場合
    plt.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Meiryo', 'DejaVu Sans']

plt.rcParams['axes.unicode_minus'] = False

# =====================
# Paths
# =====================
# Google Colab環境ではファイルを/contentに配置
if IN_COLAB:
    BASE_DIR = "/content"
    # ファイルのアップロード
    print("="*80)
    print("【Google Colab】データファイルをアップロードしてください")
    print("="*80)
    print("\n以下のファイルが必要です:")
    print("  1. drug_wide.csv")
    print("  2. drugs_prices.csv")
    print("  3. phase2_drug_step_metrics.csv")
    print("\nファイルを選択してください:\n")
    uploaded = files.upload()
    print(f"\n✓ {len(uploaded)}個のファイルをアップロードしました\n")
else:
    # ローカル環境ではスクリプト実行ディレクトリを使用
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))

IN_WIDE   = os.path.join(BASE_DIR, "drug_wide.csv")
IN_PRICES = os.path.join(BASE_DIR, "drugs_prices.csv")
IN_PHASE2 = os.path.join(BASE_DIR, "phase2_drug_step_metrics.csv")

OUT_DIR = os.path.join(BASE_DIR, "outlier_annotated_csvs")
FIG_DIR = os.path.join(BASE_DIR, "figs2")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

OUT_CSV = os.path.join(OUT_DIR, "phase3_Y_scan_result.csv")
OUT_PNG = os.path.join(FIG_DIR, "phase3_Y_vs_delta_cost.png")

print(f"入力ファイル: {IN_WIDE}")
print(f"出力ディレクトリ: {OUT_DIR}")
print(f"図表ディレクトリ: {FIG_DIR}")
print("="*80)

# スキャン刻み設定: 固定10mgにしたいときは True にする
USE_FIXED_10MG_STEP = True

# =====================
# ABC分析設定（理論的根拠に基づく）
# =====================
# ABC分析による薬剤分類
#   A群：累積削減額の上位70%を占める薬剤（重要度：最高）
#   B群：累積削減額の70%～90%を占める薬剤（重要度：中）
#   C群：累積削減額の90%～100%を占める薬剤（重要度：低）
# 
# プロット対象：A群のみ（効率的な可視化と意思決定のため）
ABC_A_THRESHOLD = 0.70  # A群の累積削減額閾値
ABC_B_THRESHOLD = 0.90  # B群の累積削減額閾値（参考用）

# 可視化設定
MAX_PLOT_DRUGS = 20     # グラフが見やすい最大薬剤数の物理的上限

# =====================
# Load
# =====================
print("Loading data...")
df_wide = pd.read_csv(IN_WIDE, encoding="utf-8-sig", dtype={"regimen_id": "string"})
df_prices = pd.read_csv(IN_PRICES, encoding="utf-8-sig", dtype={"regimen_id": "string"})
df_phase2 = pd.read_csv(IN_PHASE2, encoding="utf-8-sig", dtype={"regimen_id": "string"})

# 数値変換
df_wide["calculated_dose_1回"] = pd.to_numeric(df_wide["calculated_dose_1回"], errors="coerce")
df_wide["times"] = pd.to_numeric(df_wide["times"], errors="coerce")
df_wide["cycle_days"] = pd.to_numeric(df_wide["cycle_days"], errors="coerce")

df_prices["strength"] = pd.to_numeric(df_prices["strength"], errors="coerce")
df_prices["price_yen"] = pd.to_numeric(df_prices["price_yen"], errors="coerce")

# =====================
# ユーティリティ関数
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
    """DP最適化（min(strength)基準で動的スケール）"""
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
    if not math.isfinite(LIMIT) or LIMIT < 0 or LIMIT > MAX_CHUNK_SIZE:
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

def monthlyize_cost(cost_one_admin, times, cycle_days):
    """1回投与費用を月額換算する"""
    if pd.isna(cost_one_admin) or pd.isna(times) or pd.isna(cycle_days) or cycle_days == 0:
        return np.nan
    return float(cost_one_admin) * float(times) * (30.0 / float(cycle_days))

# =====================
# P95外れ値の特定（Phase2基準に合わせる）
# =====================
def p95_outliers(df, col):
    """95パーセンタイル以上を外れ値とする"""
    x = df[col].dropna()
    if len(x) == 0:
        return np.nan, df.iloc[0:0].copy()
    thr = x.quantile(0.95)
    out = df[df[col] >= thr].copy().sort_values(col, ascending=False)
    return float(thr), out

# 先発の最大ジャンプ幅でP95外れ値を特定
col_jump = "|最大ジャンプ幅|_先発"
thr, outliers = p95_outliers(df_phase2, col_jump)

print(f"\n先発P95閾値: {thr:,.0f}円")
print(f"外れ値薬剤数: {len(outliers)}")

# 条件フィルタリング
# 条件A: dose_unit に "mg/m^2" または "mg/kg" を含む
# 条件B: drugs_prices に 2規格以上ある（後で各薬剤でチェック）
# 条件C: Phase2でP95外れ値に登場（outliers）

# dose_unit情報をマージ（drug_wideから取得）
outliers_with_unit = outliers.merge(
    df_wide[["regimen_id", "abbr", "dose_unit"]].drop_duplicates(),
    on=["regimen_id", "abbr"],
    how="left"
)

# 条件A: mg/m^2 または mg/kg に絞る
outliers_filtered = outliers_with_unit[
    outliers_with_unit["dose_unit"].str.contains("mg/m\^2|mg/kg", na=False, regex=True)
].copy()

print(f"条件A適用後（mg/m^2 または mg/kg）: {len(outliers_filtered)}薬剤")

# 外れ値のregimen_id + abbr を取得
outlier_keys = set(zip(outliers_filtered["regimen_id"].astype(str), outliers_filtered["abbr"].astype(str)))

# drug_wide で外れ値行のみをフィルター
df_95 = df_wide[df_wide.apply(lambda r: (str(r["regimen_id"]), str(r["abbr"])) in outlier_keys, axis=1)].copy()
print(f"外れ値データ行数: {len(df_95)}")

# =====================
# 薬剤別Yスキャン（条件を満たす全薬剤）
# =====================
top_drugs = outliers_filtered  # 条件A, B, Cを満たす全薬剤
print(f"\n解析対象: {len(top_drugs)}薬剤")

# 先発・後発それぞれでスキャン
for brand_key, brand_label in [("originator", "先発"), ("generic", "後発")]:
    print("\n" + "="*80)
    print(f"{brand_label}（brand_or_generic={brand_key}）でスキャン")
    print("="*80)

    OUT_CSV = os.path.join(OUT_DIR, f"phase3_Y_scan_result_{brand_key}.csv")
    OUT_CSV_DETAIL = os.path.join(OUT_DIR, f"phase3_Y_scan_detail_{brand_key}.csv")
    OUT_CSV_ABC = os.path.join(OUT_DIR, f"phase3_ABC_analysis_{brand_key}.csv")
    OUT_PNG = os.path.join(FIG_DIR, f"phase3_Y_vs_delta_cost_{brand_key}.png")

    all_results = []
    all_details = []  # 症例ごとの詳細結果

    for idx, (_, drug_row) in enumerate(top_drugs.iterrows(), 1):
        rid = str(drug_row["regimen_id"])
        abbr = str(drug_row["abbr"])
        dose_unit = str(drug_row.get("dose_unit", ""))
        
        print(f"\n[{idx}/{len(top_drugs)}] {abbr} (regimen_id: {rid}, unit: {dose_unit})")
        
        # 該当薬剤の症例データを取得
        cases = df_95[(df_95["regimen_id"] == rid) & (df_95["abbr"] == abbr)].copy()
        if cases.empty:
            print(f"  [SKIP] データなし")
            continue
        
        # バイアル情報を取得（ブランド切替）
        vials_df = df_prices[
            (df_prices["regimen_id"] == rid) & 
            (df_prices["abbr"] == abbr) &
            (df_prices["brand_or_generic"].str.lower() == brand_key)
        ].copy()
        
        if vials_df.empty:
            print(f"  [SKIP] バイアル情報なし ({brand_label})")
            continue
        
        vials_df = vials_df.dropna(subset=["strength", "price_yen"])
        base_vials = list(zip(vials_df["strength"], vials_df["price_yen"]))
        base_vials = dedupeByStrengthKeepCheapest(base_vials)
        
        if len(base_vials) < 2:
            print(f"  [SKIP] バイアル規格が不足（{len(base_vials)}種類）")
            continue
        
        # 既存規格を昇順にソート
        base_vials_sorted = sorted(base_vials, key=lambda x: x[0])
        strengths = [s for s, p in base_vials_sorted]
        
        print(f"  既存規格: {', '.join([f'{s}mg' for s in strengths])}")
        print(f"  症例数: {len(cases)}")
        
        drug_results = []
        
        # 隣接規格ペアごとにYスキャン
        for pair_idx in range(len(base_vials_sorted) - 1):
            X1, price_X1 = base_vials_sorted[pair_idx]
            X2, price_X2 = base_vials_sorted[pair_idx + 1]
            
            print(f"  └ ペア[{pair_idx+1}]: {X1}mg (円{price_X1:,.0f}) ～ {X2}mg (円{price_X2:,.0f})")
            
            def estimate_price_Y(y_mg):
                """規格量に応じた薬価推定（規格間調整方式）"""
                if y_mg <= X1:
                    return price_X1
                elif y_mg >= X2:
                    return price_X2
                else:
                    ratio_log = math.log(price_X2 / price_X1) / math.log(X2 / X1)
                    return price_X1 * ((y_mg / X1) ** ratio_log)
            
            # Yスキャン（10mg刻み、最低でも5点以上）
            gap = X2 - X1
            if gap < 2:
                print(f"    [SKIP] ペア{pair_idx+1}は規格差が小さすぎます ({gap:.1f}mg)")
                continue
            
            if USE_FIXED_10MG_STEP:
                step = 10
            else:
                step = max(1, min(10, int(gap / 5)))  # 1mg～10mg、最低5点
            Y_list = list(range(int(X1) + step, int(X2), step))
            if not Y_list:  # 空の場合は中点を使用
                Y_list = [int((X1 + X2) / 2)]
            Y_range = Y_list
            
            for Y in Y_range:
                Y_vials = base_vials + [(float(Y), estimate_price_Y(Y))]
                
                total_delta = 0.0
                improved_cases = 0
                zero_cases = 0
                worse_cases = 0
                valid_cases = 0
                
                for case_idx, (_, case) in enumerate(cases.iterrows()):
                    dose = case["calculated_dose_1回"]
                    bsa = case.get("BSA", np.nan)
                    
                    if pd.isna(dose) or dose <= 0:
                        continue
                    
                    # 1回あたりのコスト
                    result_base = min_cost_with_vials(dose, base_vials)
                    result_Y = min_cost_with_vials(dose, Y_vials)
                    
                    cost_base_1 = result_base["cost"]
                    cost_Y_1 = result_Y["cost"]
                    
                    # 月額換算
                    cost_base_m = monthlyize_cost(cost_base_1, case["times"], case["cycle_days"])
                    cost_Y_m = monthlyize_cost(cost_Y_1, case["times"], case["cycle_days"])
                    
                    if pd.isna(cost_base_m) or pd.isna(cost_Y_m):
                        continue
                    
                    valid_cases += 1
                    delta = cost_base_m - cost_Y_m
                    delta_pos = max(delta, 0.0)
                    total_delta += delta_pos
                    
                    if delta > 1e-3:
                        improved_cases += 1
                    elif abs(delta) < 1e-6:
                        zero_cases += 1
                    elif delta < -1e-6:
                        worse_cases += 1
                    
                    # 症例ごとの詳細を記録
                    all_details.append({
                        "brand": brand_label,
                        "regimen_id": str(rid),
                        "abbr": str(abbr),
                        "dose_unit": dose_unit,
                        "case_idx": case_idx,
                        "BSA": bsa,
                        "calculated_dose_1回_mg": dose,
                        "times": case["times"],
                        "cycle_days": case["cycle_days"],
                        "pair_idx": pair_idx + 1,
                        "Y_mg": float(Y),
                        "既存バイアル組合せ": result_base["combo"],
                        "既存_廃棄量_mg": result_base["waste"],
                        "既存_バイアル数": result_base["vials"],
                        "既存_1回コスト": cost_base_1,
                        "既存_月額コスト": cost_base_m,
                        "新規Y含む組合せ": result_Y["combo"],
                        "新規Y_廃棄量_mg": result_Y["waste"],
                        "新規Y_バイアル数": result_Y["vials"],
                        "新規Y_1回コスト": cost_Y_1,
                        "新規Y_月額コスト": cost_Y_m,
                        "月額削減額": delta
                    })
                
                drug_results.append({
                    "brand": brand_label,
                    "regimen_id": str(rid),
                    "abbr": str(abbr),
                    "dose_unit": dose_unit,
                    "pair_idx": pair_idx + 1,
                    "X1_mg": float(X1),
                    "X2_mg": float(X2),
                    "Y_mg": float(Y),
                    "Y_price_estimated": estimate_price_Y(Y),
                    "delta_cost_monthly_total": total_delta,
                    "delta_cost_monthly_mean": total_delta / valid_cases if valid_cases > 0 else 0.0,
                    "improved_cases": improved_cases,
                    "zero_effect_cases": zero_cases,
                    "worse_cases": worse_cases,
                    "valid_cases": valid_cases,
                    "total_cases": len(cases),
                    "improvement_rate": improved_cases / len(cases) if len(cases) > 0 else 0
                })
        
        if drug_results:
            df_drug = pd.DataFrame(drug_results)
            best_idx = df_drug["delta_cost_monthly_total"].idxmax()
            best = df_drug.loc[best_idx]
            
            print(f"  [BEST] Y={best['Y_mg']:.0f}mg (ペア{best['pair_idx']}: {best['X1_mg']:.0f}~{best['X2_mg']:.0f}mg)")
            print(f"         月額削減: {best['delta_cost_monthly_total']:,.0f}円 | 改善: {best['improved_cases']:.0f}件")
            
            all_results.extend(drug_results)

    # =====================
    # 結果保存
    # =====================
    if all_results:
        result_df = pd.DataFrame(all_results)
        result_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        print(f"\n[SAVE] {OUT_CSV} ({len(result_df)}行)")
        
        # 詳細結果も保存
        if all_details:
            detail_df = pd.DataFrame(all_details)
            detail_df.to_csv(OUT_CSV_DETAIL, index=False, encoding="utf-8-sig")
            print(f"[SAVE] {OUT_CSV_DETAIL} ({len(detail_df)}行) - 症例ごとの詳細")
        
        # =====================
        # 可視化：ABC分析で描画対象を選択
        # =====================
        summary_for_plot = result_df.loc[result_df.groupby("abbr")["delta_cost_monthly_total"].idxmax()]
        summary_for_plot = summary_for_plot.sort_values("delta_cost_monthly_total", ascending=False)

        # ABC分析の実施
        total_reduction = summary_for_plot["delta_cost_monthly_total"].sum()
        summary_for_plot["累積削減額"] = summary_for_plot["delta_cost_monthly_total"].cumsum()
        summary_for_plot["累積比率"] = summary_for_plot["累積削減額"] / total_reduction if total_reduction > 0 else 0
        summary_for_plot["ABC分類"] = "C群"
        summary_for_plot.loc[summary_for_plot["累積比率"] <= ABC_A_THRESHOLD, "ABC分類"] = "A群"
        summary_for_plot.loc[(summary_for_plot["累積比率"] > ABC_A_THRESHOLD) & 
                            (summary_for_plot["累積比率"] <= ABC_B_THRESHOLD), "ABC分類"] = "B群"
        
        # A群のみをプロット対象とする
        plot_abbrs = summary_for_plot[summary_for_plot["ABC分類"] == "A群"]["abbr"].tolist()
        
        # 物理的上限を適用
        if len(plot_abbrs) > MAX_PLOT_DRUGS:
            plot_abbrs = plot_abbrs[:MAX_PLOT_DRUGS]
        
        # ABC分析結果を表示
        print("\n" + "="*80)
        print(f"【ABC分析結果】{brand_label}")
        print("="*80)
        a_count = (summary_for_plot["ABC分類"] == "A群").sum()
        b_count = (summary_for_plot["ABC分類"] == "B群").sum()
        c_count = (summary_for_plot["ABC分類"] == "C群").sum()
        a_sum = summary_for_plot[summary_for_plot["ABC分類"] == "A群"]["delta_cost_monthly_total"].sum()
        b_sum = summary_for_plot[summary_for_plot["ABC分類"] == "B群"]["delta_cost_monthly_total"].sum()
        c_sum = summary_for_plot[summary_for_plot["ABC分類"] == "C群"]["delta_cost_monthly_total"].sum()
        
        print(f"A群（累積～{ABC_A_THRESHOLD*100:.0f}%）: {a_count}薬剤 | 削減額: {a_sum:,.0f}円 ({a_sum/total_reduction*100:.1f}%)")
        print(f"B群（累積～{ABC_B_THRESHOLD*100:.0f}%）: {b_count}薬剤 | 削減額: {b_sum:,.0f}円 ({b_sum/total_reduction*100:.1f}%)")
        print(f"C群（累積～100%）: {c_count}薬剤 | 削減額: {c_sum:,.0f}円 ({c_sum/total_reduction*100:.1f}%)")
        print(f"\n→ プロット対象: A群 {len(plot_abbrs)}薬剤（最大{MAX_PLOT_DRUGS}薬剤まで表示）")
        print("="*80)
        
        # ABC分析結果をCSV保存
        abc_result = summary_for_plot[[
            "abbr", "regimen_id", "dose_unit", "ABC分類", 
            "delta_cost_monthly_total", "累積削減額", "累積比率",
            "Y_mg", "X1_mg", "X2_mg", "improved_cases", "valid_cases", "improvement_rate"
        ]].copy()
        abc_result = abc_result.rename(columns={
            "delta_cost_monthly_total": "月額削減額_円",
            "improved_cases": "改善症例数",
            "valid_cases": "有効症例数",
            "improvement_rate": "改善率"
        })
        abc_result.to_csv(OUT_CSV_ABC, index=False, encoding="utf-8-sig")
        print(f"[SAVE] ABC分析結果: {OUT_CSV_ABC}")
        print("="*80)

        n_drugs = len(plot_abbrs)
        if n_drugs <= 6:
            fig, axes = plt.subplots(2, 3, figsize=(14, 8))
            axes = axes.flatten()
        else:
            rows = math.ceil(n_drugs / 4)
            fig, axes = plt.subplots(rows, 4, figsize=(16, 3.4 * rows))
            axes = axes.flatten()

        for i, abbr in enumerate(plot_abbrs):
            if i >= len(axes):
                break

            sub = result_df[result_df["abbr"] == abbr].copy()
            dose_unit = sub["dose_unit"].iloc[0]
            ax = axes[i]

            colors = plt.cm.tab10(range(10))
            for pair_id, pair_data in sub.groupby("pair_idx"):
                pair_data = pair_data.sort_values("Y_mg")
                color = colors[int(pair_id - 1) % 10]
                ax.plot(pair_data["Y_mg"], pair_data["delta_cost_monthly_total"],
                        lw=2, marker='o', markersize=4, color=color,
                        label=f"Pair{pair_id}: {pair_data['X1_mg'].iloc[0]:.0f}-{pair_data['X2_mg'].iloc[0]:.0f}mg")

            best_idx = sub["delta_cost_monthly_total"].idxmax()
            best_Y = sub.loc[best_idx, "Y_mg"]
            ax.axvline(best_Y, color="red", linestyle="--", alpha=0.7, linewidth=1.5)
            ax.text(best_Y, ax.get_ylim()[1] * 0.95, f'Y={best_Y:.0f}mg',
                    color='red', fontsize=8, ha='center', va='top',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='red', alpha=0.8))

            title_text = f"{abbr}\n[{dose_unit}] ({brand_label})"
            ax.set_title(title_text, fontsize=10, weight='bold', color='black')
            ax.set_xlabel("New vial Y (mg)", fontsize=8)
            ax.set_ylabel("Monthly cost reduction (yen)", fontsize=8)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=6, loc='best')
            ax.tick_params(labelsize=7)

            x_min = min(sub["X1_mg"].min(), sub["X2_mg"].min(), sub["Y_mg"].min())
            ax.set_xlim(left=x_min)

        for j in range(i + 1, len(axes)):
            axes[j].axis('off')

        plt.tight_layout()
        plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
        plt.show()

        # Google Colab環境ではグラフをインライン表示
        if IN_COLAB:
            from IPython.display import clear_output, Image, display  # type: ignore
            clear_output(wait=True)
            display(Image(OUT_PNG))

        print(f"[SAVE] {OUT_PNG}")
        
        # =====================
        # サマリー統計
        # =====================
        print("\n" + "="*80)
        print(f"【薬剤別 最適Y規格サマリー】{brand_label}")
        print("="*80)
        
        summary = result_df.loc[result_df.groupby("abbr")["delta_cost_monthly_total"].idxmax()]
        summary = summary.sort_values("delta_cost_monthly_total", ascending=False)
        
        for idx, row in summary.iterrows():
            print(f"{row['abbr']:20s} | Y={row['Y_mg']:6.0f}mg (Pair{row['pair_idx']:.0f}: {row['X1_mg']:.0f}-{row['X2_mg']:.0f}mg) | "
                  f"削減: {row['delta_cost_monthly_total']:10,.0f}円 | "
                  f"改善率: {row['improvement_rate']*100:5.1f}%")
    else:
        print("\n[WARNING] 解析結果なし")

print("\n" + "="*80)
print("完了")
print("="*80)

# Google Colab環境での結果ダウンロード案内
if IN_COLAB:
    print("\n【Google Colab】分析結果をダウンロードしてください")
    print("="*80)
    import shutil
    from pathlib import Path
    
    # 結果ファイル一覧
    csv_files = list(Path(OUT_DIR).glob("*.csv"))
    png_files = list(Path(FIG_DIR).glob("*.png"))
    
    print(f"\n✓ CSV ファイル: {len(csv_files)} 個")
    for f in csv_files:
        print(f"  - {f.name}")
    
    print(f"\n✓ 図表ファイル: {len(png_files)} 個")
    for f in png_files:
        print(f"  - {f.name}")
    
    # 圧縮ファイル作成
    print("\n圧縮ファイルを作成中...")
    shutil.make_archive("/content/phase3_results", "zip", OUT_DIR)
    shutil.make_archive("/content/phase3_figures", "zip", FIG_DIR)
    print("✓ phase3_results.zip - CSVファイル群")
    print("✓ phase3_figures.zip - 図表ファイル群")
    print("\nダウンロード画面から上記ファイルをダウンロードしてください")
    print("="*80)
