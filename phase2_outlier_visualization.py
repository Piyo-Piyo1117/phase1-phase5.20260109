import pandas as pd
import os

OUT_DIR = r"C:\Users\chibi\卒論＆学会発表\output"
P2_DRUG = os.path.join(OUT_DIR, "phase2_drug_step_metrics.csv")
P2_REGIMEN = os.path.join(OUT_DIR, "phase2_regimen_step_metrics.csv")
IN_WIDE = os.path.join(OUT_DIR, "drug_wide.csv")
CSV_DIR = os.path.join(OUT_DIR, "outlier_annotated_csvs")
os.makedirs(CSV_DIR, exist_ok=True)

# データ読み込み
drug = pd.read_csv(P2_DRUG, encoding="utf-8-sig")
reg = pd.read_csv(P2_REGIMEN, encoding="utf-8-sig")
det = pd.read_csv(IN_WIDE, encoding="utf-8-sig")
det["BSA"] = det["BSA"].astype(float)

# ==========================================
# ユーティリティ関数（phase2_outlier_analysis.pyと同じ）
# ==========================================
def parse_total_dose(combo_str):
    """comboから総用量を抽出（例: "100mg+50mg" → 150.0）"""
    if pd.isna(combo_str) or combo_str == "":
        return None
    import re
    matches = re.findall(r'([\d.]+)\s*(mg|g|mL|L)', str(combo_str), re.IGNORECASE)
    if not matches:
        return None
    
    total = 0.0
    for val, unit in matches:
        v = float(val)
        if unit.lower() in ['g']:
            v *= 1000
        elif unit.lower() in ['l']:
            v *= 1000
        total += v
    return total if total > 0 else None

def explain_change(row0, row1, is_generic=False):
    """combo/vials/wasteの変化を説明文にする（廃棄はmgのみ）"""
    suf = "後発" if is_generic else "先発"
    combo0, combo1 = row0.get(f"combo_{suf}", ""), row1.get(f"combo_{suf}", "")
    v0, v1 = row0.get(f"vials_{suf}", ""), row1.get(f"vials_{suf}", "")
    w0, w1 = row0.get(f"waste_{suf}", ""), row1.get(f"waste_{suf}", "")

    notes = []
    if combo0 != combo1:
        notes.append(f"combo切替: {combo0} → {combo1}")
    if v0 != v1:
        notes.append(f"本数変化: {v0} → {v1}")
    if (pd.notna(w0) and pd.notna(w1)) and (w0 != w1):
        notes.append(f"廃棄変化: {w0}mg → {w1}mg")

    return " / ".join(notes) if notes else "構成変化なし"

def get_outliers(df, col, method="iqr"):
    """外れ値を抽出（IQRまたは95パーセンタイル）"""
    method = method.lower()
    if method in ["iqr"]:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        thr = q3 + 1.5 * iqr
        rule = "IQR(Q3+1.5*IQR)"
    elif method in ["p95", "95p", "95", "percentile95"]:
        thr = df[col].quantile(0.95)
        rule = "P95"
    else:
        raise ValueError(f"Unknown method: {method}")

    suspects = df[df[col] >= thr].sort_values(col, ascending=False)
    return thr, suspects, rule

def find_cause_drug(regimen_id, abbr, is_generic=False):
    """特定の薬剤のジャンプ原因を特定"""
    price_col = "月額金額_後発" if is_generic else "月額金額_先発"
    bsa_col = "最大ジャンプ_BSA_後発" if is_generic else "最大ジャンプ_BSA_先発"

    drug_info = drug[(drug["regimen_id"]==regimen_id) & (drug["abbr"]==abbr)]
    if drug_info.empty:
        return None
    
    bsa_star = drug_info.iloc[0][bsa_col]
    if pd.isna(bsa_star):
        return None

    sub = det[(det["regimen_id"]==regimen_id) & (det["abbr"]==abbr)].copy()
    sub = sub[sub[price_col].notna()]
    if len(sub) < 2:
        return None

    sub = sub.sort_values("BSA")
    bsas = sub["BSA"].to_list()
    
    # 最大ジャンプ_BSAと完全一致または最も近い点を探す
    i = min(range(len(bsas)), key=lambda k: abs(bsas[k]-bsa_star))
    
    # bsa_starがジャンプ前として記録されているため、iをb0、i+1をb1とする
    # ただし末尾の場合は1つ前から取得
    if i >= len(bsas) - 1:
        # 末尾なので1つ前→末尾とする
        row0 = sub.iloc[-2]
        row1 = sub.iloc[-1]
    else:
        # 通常：bsa_star付近→その次
        row0 = sub.iloc[i]
        row1 = sub.iloc[i + 1]
    price_delta = row1[price_col] - row0[price_col]
    explain = explain_change(row0, row1, is_generic)
    
    return {
        "regimen_id": regimen_id,
        "abbr": abbr,
        "bsa_before": row0["BSA"],
        "bsa_after": row1["BSA"],
        "price_before": row0[price_col],
        "price_after": row1[price_col],
        "price_delta": price_delta,
        "explain": explain,
    }

# ==========================================
# CSV出力1: 薬剤別外れ値 with 原因説明（先発・後発統合）
# ==========================================
print("=" * 80)
print("薬剤別外れ値をCSVに出力（原因説明付き・先発後発統合）")
print("=" * 80)

output_data_drug = []

for is_gen, label in [(False, "先発"), (True, "後発")]:
    col_jump = f"|最大ジャンプ幅|_{label}"
    col_bsa = f"最大ジャンプ_BSA_{label}"
    col_step = f"段差数_{label}"
    
    # 95パーセンタイル法で外れ値を取得
    thr, suspects, rule = get_outliers(drug, col_jump, method="95p")
    
    print(f"\n【{label}】薬剤別外れ値 - {rule}閾値: {thr:,.0f}円, 検出数: {len(suspects)}件")
    
    # 各外れ値の原因を取得
    for idx, (_, row) in enumerate(suspects.iterrows(), 1):
        res = find_cause_drug(row["regimen_id"], row["abbr"], is_generic=is_gen)
        if res:
            output_data_drug.append({
                "種別": label,
                "順位": idx,
                "薬剤名": row["abbr"],
                "regimen_id": row["regimen_id"],
                "最大ジャンプ幅": row[col_jump],
                "最大ジャンプ_BSA": row[col_bsa],
                "段差数": row[col_step],
                "BSA_前": res['bsa_before'],
                "BSA_後": res['bsa_after'],
                "価格_前": res['price_before'],
                "価格_後": res['price_after'],
                "ジャンプ原因": res['explain']
            })
            if idx <= 10:
                print(f"  {idx:2d}. {row['abbr']:20s} (ID:{row['regimen_id']}) - {res['explain']}")

# CSV保存（統合版）
if output_data_drug:
    df_out = pd.DataFrame(output_data_drug)
    fname = "drug_outliers_with_cause.csv"
    fpath = os.path.join(CSV_DIR, fname)
    df_out.to_csv(fpath, index=False, encoding="utf-8-sig")
    print(f"\n  ✓ 保存: {fname} ({len(df_out)}行)")

# ==========================================
# CSV出力2: レジメン別外れ値 with 寄与薬剤詳細（先発・後発統合）
# ==========================================
print(f"\n{'='*80}")
print("レジメン別外れ値をCSVに出力（寄与薬剤詳細付き・先発後発統合）")
print('='*80)

output_data_regimen = []

for is_gen, label in [(False, "先発"), (True, "後発")]:
    col_jump = f"|最大ジャンプ幅|_{label}"
    col_bsa = f"最大ジャンプ_BSA_{label}"
    col_step = f"段差数_{label}"
    
    # 95パーセンタイル法で外れ値を取得
    thr, suspects, rule = get_outliers(reg, col_jump, method="95p")
    
    print(f"\n【{label}】レジメン別外れ値 - {rule}閾値: {thr:,.0f}円, 検出数: {len(suspects)}件")
    
    # 各外れ値レジメンの寄与薬剤を詳細分析
    for idx, (_, row) in enumerate(suspects.iterrows(), 1):
        price_col = "月額金額_後発" if is_gen else "月額金額_先発"
        bsa_star = row[col_bsa]
        
        if pd.isna(bsa_star):
            continue
        
        sub_all = det[det["regimen_id"]==row["regimen_id"]].copy()
        sub_all = sub_all[sub_all[price_col].notna()].sort_values("BSA")
        
        if sub_all["BSA"].nunique() < 2:
            continue
        
        unique_bsas = sorted(sub_all["BSA"].unique())
        
        # 最大ジャンプ_BSAと完全一致または最も近い点を探す
        i = min(range(len(unique_bsas)), key=lambda k: abs(unique_bsas[k] - bsa_star))
        
        # bsa_starがジャンプ前として記録されているため、iをb0、i+1をb1とする
        if i >= len(unique_bsas) - 1:
            # 末尾なので1つ前→末尾とする
            b0, b1 = unique_bsas[-2], unique_bsas[-1]
        else:
            # 通常：bsa_star付近→その次
            b0, b1 = unique_bsas[i], unique_bsas[i + 1]
        
        # 薬剤別寄与を計算
        s0 = sub_all[sub_all["BSA"]==b0].groupby("abbr")[price_col].sum()
        s1 = sub_all[sub_all["BSA"]==b1].groupby("abbr")[price_col].sum()
        delta = (s1.fillna(0) - s0.fillna(0)).sort_values(ascending=False)
        
        # レジメン全体のサマリー情報を計算
        top_drug_name = delta.head(1).index[0] if len(delta) > 0 else "不明"
        top_contrib_value = delta.head(1).values[0] if len(delta) > 0 else 0
        
        # 変化原因の統計を取得
        change_types = {"combo切替": 0, "本数変化": 0, "廃棄変化": 0, "追加/削除": 0}
        changed_drugs_count = 0
        top_drug_explanation = ""
        
        for abbr_check in delta.head(5).index:
            row0_check = sub_all[(sub_all["BSA"]==b0) & (sub_all["abbr"]==abbr_check)]
            row1_check = sub_all[(sub_all["BSA"]==b1) & (sub_all["abbr"]==abbr_check)]
            
            if row0_check.empty or row1_check.empty:
                change_types["追加/削除"] += 1
                changed_drugs_count += 1
                if abbr_check == top_drug_name:
                    top_drug_explanation = "薬剤の追加/削除"
            else:
                expl = explain_change(row0_check.iloc[0], row1_check.iloc[0], is_generic=is_gen)
                if abbr_check == top_drug_name:
                    top_drug_explanation = expl
                if expl != "構成変化なし":
                    changed_drugs_count += 1
                    if "combo切替" in expl:
                        change_types["combo切替"] += 1
                    if "本数変化" in expl:
                        change_types["本数変化"] += 1
                    if "廃棄変化" in expl:
                        change_types["廃棄変化"] += 1
        
        # 最も多い変化タイプを特定
        main_change_type = max(change_types.items(), key=lambda x: x[1])[0] if max(change_types.values()) > 0 else "変化なし"
        
        # 主要原因の要約
        main_cause_summary = f"{top_drug_name}: {top_drug_explanation}" if top_drug_explanation else f"{top_drug_name}"
        
        # 上位5薬剤を記録
        for drug_rank, (abbr, contrib) in enumerate(delta.head(5).items(), 1):
            # 原因説明を取得
            row0_df = sub_all[(sub_all["BSA"]==b0) & (sub_all["abbr"]==abbr)]
            row1_df = sub_all[(sub_all["BSA"]==b1) & (sub_all["abbr"]==abbr)]
            
            if row0_df.empty or row1_df.empty:
                explanation = "薬剤の追加/削除"
                p_before = 0 if row0_df.empty else row0_df.iloc[0][price_col]
                p_after = 0 if row1_df.empty else row1_df.iloc[0][price_col]
            else:
                explanation = explain_change(row0_df.iloc[0], row1_df.iloc[0], is_generic=is_gen)
                p_before = row0_df.iloc[0][price_col]
                p_after = row1_df.iloc[0][price_col]
            
            output_data_regimen.append({
                "種別": label,
                "レジメン順位": idx,
                "regimen_id": row["regimen_id"],
                "レジメンジャンプ幅": row[col_jump],
                "最大ジャンプ_BSA": row[col_bsa],
                "段差数": row[col_step],
                "BSA_前": b0,
                "BSA_後": b1,
                "主要原因": main_cause_summary,
                "変化薬剤数": changed_drugs_count,
                "主因タイプ": main_change_type,
                "薬剤順位": drug_rank,
                "薬剤名": abbr,
                "寄与額": contrib,
                "薬剤価格_前": p_before,
                "薬剤価格_後": p_after,
                "変化原因": explanation
            })
        
        if idx <= 10:
            top_drug = delta.head(1).index[0] if len(delta) > 0 else "不明"
            top_contrib = delta.head(1).values[0] if len(delta) > 0 else 0
            print(f"  {idx:2d}. Regimen {row['regimen_id']} - 主因: {top_drug} (寄与: {top_contrib:,.0f}円)")

# CSV保存（統合版）
if output_data_regimen:
    df_out = pd.DataFrame(output_data_regimen)
    fname = "regimen_outliers_with_cause.csv"
    fpath = os.path.join(CSV_DIR, fname)
    df_out.to_csv(fpath, index=False, encoding="utf-8-sig")
    print(f"\n  ✓ 保存: {fname} ({len(df_out)}行)")

print(f"\n{'='*80}")
print(f"完了！2種類のCSVファイルを保存しました: {CSV_DIR}")
print('='*80)
