import pandas as pd
import os
from datetime import datetime

OUT_DIR = r"C:\Users\chibi\卒論＆学会発表\output"
P2_DRUG = os.path.join(OUT_DIR, "phase2_drug_step_metrics.csv")
P2_REGIMEN = os.path.join(OUT_DIR, "phase2_regimen_step_metrics.csv")
IN_WIDE = os.path.join(OUT_DIR, "drug_wide.csv")

# CSV保存用のディレクトリ
CSV_DIR = os.path.join(OUT_DIR, "outlier_csvs")
os.makedirs(CSV_DIR, exist_ok=True)

print(f"分析開始: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"結果保存先: {CSV_DIR}\n")

# データ読み込み
drug = pd.read_csv(P2_DRUG, encoding="utf-8-sig")
reg = pd.read_csv(P2_REGIMEN, encoding="utf-8-sig")
det = pd.read_csv(IN_WIDE, encoding="utf-8-sig")

# 型安定化
det["BSA"] = det["BSA"].astype(float)

# ==========================================
# ユーティリティ関数
# ==========================================
def parse_total_dose(combo_str):
    """comboから総用量を抽出（例: "100mg+50mg" → 150.0）"""
    if pd.isna(combo_str) or combo_str == "":
        return None
    import re
    # 数値+単位のパターンを抽出
    matches = re.findall(r'([\d.]+)\s*(mg|g|mL|L)', str(combo_str), re.IGNORECASE)
    if not matches:
        return None
    
    total = 0.0
    for val, unit in matches:
        v = float(val)
        # 単位を統一（mgベース）
        if unit.lower() in ['g']:
            v *= 1000
        elif unit.lower() in ['l']:
            v *= 1000  # 液量の場合、mg換算は難しいが便宜的に
        total += v
    return total if total > 0 else None

def explain_change(row0, row1, is_generic=False):
    """combo/vials/wasteの変化を説明文にする（廃棄率付き）"""
    suf = "後発" if is_generic else "先発"
    combo0, combo1 = row0.get(f"combo_{suf}", ""), row1.get(f"combo_{suf}", "")
    v0, v1 = row0.get(f"vials_{suf}", ""), row1.get(f"vials_{suf}", "")
    w0, w1 = row0.get(f"waste_{suf}", ""), row1.get(f"waste_{suf}", "")

    notes = []
    if combo0 != combo1:
        notes.append(f"combo切替: {combo0} → {combo1}")
    if v0 != v1:
        notes.append(f"本数変化: {v0} → {v1}")
    
    # 廃棄変化（廃棄率を含む）
    if (pd.notna(w0) and pd.notna(w1)) and (w0 != w1):
        dose0 = parse_total_dose(combo0)
        dose1 = parse_total_dose(combo1)
        
        if dose0 and dose0 > 0:
            ratio0 = (float(w0) / dose0) * 100
            w0_str = f"{w0}mg({ratio0:.0f}%)"
        else:
            w0_str = f"{w0}mg"
        
        if dose1 and dose1 > 0:
            ratio1 = (float(w1) / dose1) * 100
            w1_str = f"{w1}mg({ratio1:.0f}%)"
        else:
            w1_str = f"{w1}mg"
        
        notes.append(f"廃棄変化: {w0_str} → {w1_str}")

    return " / ".join(notes) if notes else "構成変化なし"

def get_outliers(df, col, method="iqr"):
    """外れ値を抽出（IQRまたは95パーセンタイル）"""
    if method == "iqr":
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        thr = q3 + 1.5 * iqr
    else:  # method == "95p"
        thr = df[col].quantile(0.95)
    
    suspects = df[df[col] >= thr].sort_values(col, ascending=False)
    return thr, suspects

# ==========================================
# 詳細な原因分析関数
# ==========================================
def find_cause_drug(regimen_id, abbr, is_generic=False):
    """特定の薬剤のジャンプ原因（構成変化）を特定"""
    price_col = "月額金額_後発" if is_generic else "月額金額_先発"
    bsa_col   = "最大ジャンプ_BSA_後発" if is_generic else "最大ジャンプ_BSA_先発"

    # drugテーブルから該当薬剤の「最大ジャンプが起きたBSA」を取得
    rinfo = drug[(drug["regimen_id"]==regimen_id) & (drug["abbr"]==abbr)]
    if rinfo.empty:
        return None
    
    bsa_star = rinfo.iloc[0][bsa_col]
    if pd.isna(bsa_star):
        return None

    # 詳細データ(det)から該当レジメン・薬剤を抽出
    sub = det[(det["regimen_id"]==regimen_id) & (det["abbr"]==abbr)].copy()
    sub = sub[sub[price_col].notna()].sort_values("BSA")
    
    if len(sub) < 2:
        return None

    bsas = sub["BSA"].to_list()

    # bsa_star に最も近い点を探索
    i = min(range(len(bsas)), key=lambda k: abs(bsas[k] - bsa_star))

    # ジャンプは「ある点(i)とその次(i+1)」の間で起きるため、そのペアを特定
    if i >= len(bsas) - 1:
        i0, i1 = len(bsas) - 2, len(bsas) - 1
    else:
        i0, i1 = i, i + 1

    row0 = sub.iloc[i0]
    row1 = sub.iloc[i1]

    price_delta = row1[price_col] - row0[price_col]
    explain = explain_change(row0, row1, is_generic)

    return {
        "regimen_id": regimen_id,
        "abbr": abbr,
        "bsa_before": row0["BSA"],
        "bsa_after":  row1["BSA"],
        "price_before": row0[price_col],
        "price_after":  row1[price_col],
        "price_delta":  price_delta,
        "explain": explain,
    }

def find_cause_drug_for_regimen(regimen_id, is_generic=False, topk=5):
    """レジメン全体のジャンプに対し、寄与度の高い薬剤TOP kを特定"""
    price_col = "月額金額_後発" if is_generic else "月額金額_先発"
    bsa_col   = "最大ジャンプ_BSA_後発" if is_generic else "最大ジャンプ_BSA_先発"
    
    # レジメンテーブルから「最大ジャンプが起きたBSA」を取得
    rinfo = reg[reg["regimen_id"]==regimen_id]
    if rinfo.empty:
        return None
    
    bsa_star = rinfo.iloc[0][bsa_col]
    if pd.isna(bsa_star):
        return None

    # 詳細データから該当レジメン全体を抽出
    sub_all = det[det["regimen_id"]==regimen_id].copy()
    
    # BSAのユニーク値を取得してターゲット区間を特定
    unique_bsas = sorted(sub_all["BSA"].unique())
    if len(unique_bsas) < 2:
        return None
        
    i = min(range(len(unique_bsas)), key=lambda k: abs(unique_bsas[k] - bsa_star))
    if i >= len(unique_bsas) - 1:
        b0, b1 = unique_bsas[-2], unique_bsas[-1]
    else:
        b0, b1 = unique_bsas[i], unique_bsas[i+1]

    # b0とb1時点での各薬剤の価格合計を計算し、差分を取る
    s0 = sub_all[sub_all["BSA"]==b0].groupby("abbr")[price_col].sum()
    s1 = sub_all[sub_all["BSA"]==b1].groupby("abbr")[price_col].sum()
    
    # 差分が大きい順にソート（NaNは0埋め）
    delta = (s1.fillna(0) - s0.fillna(0)).sort_values(ascending=False)

    out_details = []
    for abbr, dlt in delta.head(topk).items():
        # 該当薬剤の行を取得（存在しない場合はスキップまたは考慮が必要）
        row0_df = sub_all[(sub_all["BSA"]==b0) & (sub_all["abbr"]==abbr)]
        row1_df = sub_all[(sub_all["BSA"]==b1) & (sub_all["abbr"]==abbr)]
        
        if row0_df.empty or row1_df.empty:
            explanation = "薬剤の追加/削除"
            p_before = 0 if row0_df.empty else row0_df.iloc[0][price_col]
            p_after  = 0 if row1_df.empty else row1_df.iloc[0][price_col]
        else:
            explanation = explain_change(row0_df.iloc[0], row1_df.iloc[0], is_generic=is_generic)
            p_before = row0_df.iloc[0][price_col]
            p_after  = row1_df.iloc[0][price_col]

        out_details.append({
            "abbr": abbr,
            "delta_yen": float(dlt),
            "before_yen": float(p_before),
            "after_yen": float(p_after),
            "explain": explanation,
        })
    
    return {
        "regimen_id": regimen_id,
        "bsa_before": b0,
        "bsa_after":  b1,
        "table": pd.DataFrame(out_details)
    }

# ==========================================
# 薬剤別の外れ値分析
# ==========================================
print("=" * 80)
print("薬剤別（Drug）の外れ値分析")
print("=" * 80)

for is_gen, label in [(False, "先発"), (True, "後発")]:
    col = f"|最大ジャンプ幅|_{label}"
    bsa_col = f"最大ジャンプ_BSA_{label}"
    step_col = f"段差数_{label}"
    
    print(f"\n{'='*80}")
    print(f"【{label}】薬剤別の外れ値")
    print('='*80)
    
    # IQR法
    thr_iqr, suspects_iqr = get_outliers(drug, col, method="iqr")
    print(f"\n■ IQR法: Q3 + 1.5×IQR = {thr_iqr:,.0f}円 → {len(suspects_iqr)}件検出")
    print(f"   上位10件:")
    for idx, (_, row) in enumerate(suspects_iqr.head(10).iterrows(), 1):
        print(f"   {idx:2d}. {row['abbr']:20s} (ID:{row['regimen_id']}) "
              f"ジャンプ:{row[col]:>10,.0f}円 BSA:{row[bsa_col]:.3f} 段差:{row[step_col]:2.0f}")
    
    # 95パーセンタイル
    thr_95, suspects_95 = get_outliers(drug, col, method="95p")
    print(f"\n■ 95パーセンタイル: {thr_95:,.0f}円 → {len(suspects_95)}件検出")
    print(f"   上位10件:")
    for idx, (_, row) in enumerate(suspects_95.head(10).iterrows(), 1):
        print(f"   {idx:2d}. {row['abbr']:20s} (ID:{row['regimen_id']}) "
              f"ジャンプ:{row[col]:>10,.0f}円 BSA:{row[bsa_col]:.3f} 段差:{row[step_col]:2.0f}")

# ==========================================
# レジメン別の外れ値分析
# ==========================================
print(f"\n\n{'='*80}")
print("レジメン別（Regimen）の外れ値分析")
print('='*80)

for is_gen, label in [(False, "先発"), (True, "後発")]:
    col = f"|最大ジャンプ幅|_{label}"
    bsa_col = f"最大ジャンプ_BSA_{label}"
    step_col = f"段差数_{label}"
    
    print(f"\n{'='*80}")
    print(f"【{label}】レジメン別の外れ値")
    print('='*80)
    
    # IQR法
    thr_iqr, suspects_iqr = get_outliers(reg, col, method="iqr")
    print(f"\n■ IQR法: Q3 + 1.5×IQR = {thr_iqr:,.0f}円 → {len(suspects_iqr)}件検出")
    print(f"   上位10件:")
    for idx, (_, row) in enumerate(suspects_iqr.head(10).iterrows(), 1):
        print(f"   {idx:2d}. Regimen ID:{row['regimen_id']} "
              f"ジャンプ:{row[col]:>10,.0f}円 BSA:{row[bsa_col]:.3f} 段差:{row[step_col]:2.0f}")
    
    # 95パーセンタイル
    thr_95, suspects_95 = get_outliers(reg, col, method="95p")
    print(f"\n■ 95パーセンタイル: {thr_95:,.0f}円 → {len(suspects_95)}件検出")
    print(f"   上位10件:")
    for idx, (_, row) in enumerate(suspects_95.head(10).iterrows(), 1):
        print(f"   {idx:2d}. Regimen ID:{row['regimen_id']} "
              f"ジャンプ:{row[col]:>10,.0f}円 BSA:{row[bsa_col]:.3f} 段差:{row[step_col]:2.0f}")

# ==========================================
# 薬剤別・詳細原因分析（IQR法の上位5件）
# ==========================================
print(f"\n\n{'='*80}")
print("薬剤別の詳細原因分析（IQR法の上位5件）")
print('='*80)

for is_gen, label in [(False, "先発"), (True, "後発")]:
    col = f"|最大ジャンプ幅|_{label}"
    thr_iqr, suspects_iqr = get_outliers(drug, col, method="iqr")
    
    print(f"\n{'='*80}")
    print(f"【{label}】薬剤別の原因分析")
    print('='*80)
    
    for idx, (_, r) in enumerate(suspects_iqr.head(5).iterrows(), 1):
        res = find_cause_drug(r["regimen_id"], r["abbr"], is_generic=is_gen)
        if res:
            print(f"\n{idx}. {res['abbr']} (Regimen ID: {res['regimen_id']})")
            print(f"   BSA: {res['bsa_before']:.3f} → {res['bsa_after']:.3f}")
            print(f"   価格: {res['price_before']:,.0f}円 → {res['price_after']:,.0f}円")
            print(f"   ジャンプ幅: {res['price_delta']:,.0f}円")
            print(f"   原因: {res['explain']}")

# ==========================================
# レジメン別・詳細原因分析（IQR法の上位3件）
# ==========================================
print(f"\n\n{'='*80}")
print("レジメン別の詳細原因分析（IQR法の上位3件）")
print('='*80)

for is_gen, label in [(False, "先発"), (True, "後発")]:
    col = f"|最大ジャンプ幅|_{label}"
    thr_iqr, suspects_iqr = get_outliers(reg, col, method="iqr")
    
    print(f"\n{'='*80}")
    print(f"【{label}】レジメン別の原因分析")
    print('='*80)
    
    for idx, (_, r) in enumerate(suspects_iqr.head(3).iterrows(), 1):
        res = find_cause_drug_for_regimen(r["regimen_id"], is_generic=is_gen, topk=5)
        if res:
            print(f"\n{idx}. Regimen ID: {res['regimen_id']}")
            print(f"   BSA: {res['bsa_before']:.3f} → {res['bsa_after']:.3f}")
            print(f"\n   各薬剤の寄与（上位5件）:")
            for _, row in res['table'].iterrows():
                print(f"     {row['abbr']:20s} Δ{row['delta_yen']:>10,.0f}円 "
                      f"({row['before_yen']:>10,.0f}→{row['after_yen']:>10,.0f}) "
                      f"{row['explain']}")

# ==========================================
# 全結果をCSVに保存
# ==========================================
print(f"\n\n{'='*80}")
print("結果をCSVファイルに保存中...")
print('='*80)

# 1. 薬剤別外れ値（IQR法・95パーセンタイル）
for is_gen, label in [(False, "先発"), (True, "後発")]:
    col = f"|最大ジャンプ幅|_{label}"
    
    # IQR法
    thr_iqr, suspects_iqr = get_outliers(drug, col, method="iqr")
    csv_path = os.path.join(CSV_DIR, f"drug_{label}_IQR.csv")
    suspects_iqr.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {csv_path.split(os.sep)[-1]}: {len(suspects_iqr)}行")
    
    # 95パーセンタイル
    thr_95, suspects_95 = get_outliers(drug, col, method="95p")
    csv_path = os.path.join(CSV_DIR, f"drug_{label}_95percentile.csv")
    suspects_95.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {csv_path.split(os.sep)[-1]}: {len(suspects_95)}行")

# 2. レジメン別外れ値（IQR法・95パーセンタイル）
for is_gen, label in [(False, "先発"), (True, "後発")]:
    col = f"|最大ジャンプ幅|_{label}"
    
    # IQR法
    thr_iqr, suspects_iqr = get_outliers(reg, col, method="iqr")
    csv_path = os.path.join(CSV_DIR, f"regimen_{label}_IQR.csv")
    suspects_iqr.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {csv_path.split(os.sep)[-1]}: {len(suspects_iqr)}行")
    
    # 95パーセンタイル
    thr_95, suspects_95 = get_outliers(reg, col, method="95p")
    csv_path = os.path.join(CSV_DIR, f"regimen_{label}_95percentile.csv")
    suspects_95.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {csv_path.split(os.sep)[-1]}: {len(suspects_95)}行")

# 3. 薬剤別詳細原因分析
detail_drug = []
for is_gen, label in [(False, "先発"), (True, "後発")]:
    col = f"|最大ジャンプ幅|_{label}"
    thr_iqr, suspects_iqr = get_outliers(drug, col, method="iqr")
    
    for idx, (_, r) in enumerate(suspects_iqr.head(10).iterrows(), 1):
        res = find_cause_drug(r["regimen_id"], r["abbr"], is_generic=is_gen)
        if res:
            detail_drug.append({
                "種別": label,
                "順位": idx,
                "薬剤名": res['abbr'],
                "regimen_id": res['regimen_id'],
                "BSA_前": res['bsa_before'],
                "BSA_後": res['bsa_after'],
                "価格_前": res['price_before'],
                "価格_後": res['price_after'],
                "ジャンプ幅": res['price_delta'],
                "原因": res['explain']
            })

if detail_drug:
    df_detail_drug = pd.DataFrame(detail_drug)
    csv_path = os.path.join(CSV_DIR, "drug_detail_cause.csv")
    df_detail_drug.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {csv_path.split(os.sep)[-1]}: {len(df_detail_drug)}行")

# 4. レジメン別詳細原因分析
detail_regimen = []
for is_gen, label in [(False, "先発"), (True, "後発")]:
    col = f"|最大ジャンプ幅|_{label}"
    thr_iqr, suspects_iqr = get_outliers(reg, col, method="iqr")
    
    for idx, (_, r) in enumerate(suspects_iqr.head(5).iterrows(), 1):
        res = find_cause_drug_for_regimen(r["regimen_id"], is_generic=is_gen, topk=10)
        if res:
            for _, row in res['table'].iterrows():
                detail_regimen.append({
                    "種別": label,
                    "レジメン順位": idx,
                    "regimen_id": res['regimen_id'],
                    "BSA_前": res['bsa_before'],
                    "BSA_後": res['bsa_after'],
                    "薬剤名": row['abbr'],
                    "寄与額": row['delta_yen'],
                    "価格_前": row['before_yen'],
                    "価格_後": row['after_yen'],
                    "原因": row['explain']
                })

if detail_regimen:
    df_detail_regimen = pd.DataFrame(detail_regimen)
    csv_path = os.path.join(CSV_DIR, "regimen_detail_cause.csv")
    df_detail_regimen.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {csv_path.split(os.sep)[-1]}: {len(df_detail_regimen)}行")

print(f"\n{'='*80}")
print(f"完了！全てのCSVファイルを保存しました: {CSV_DIR}")
print(f"終了時刻: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print('='*80)
