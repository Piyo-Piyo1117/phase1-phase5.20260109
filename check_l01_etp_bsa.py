import pandas as pd

dw = pd.read_csv('drug_wide.csv')
l01_etp = dw[(dw['regimen_id'] == 'L01') & (dw['abbr'] == 'ETP')]

print(f'L01 ETPの行数: {len(l01_etp)}')
print(f'BSA値: {sorted(l01_etp["BSA"].unique().tolist())}')

# 1.6に最も近いBSA
closest_row = l01_etp.iloc[(l01_etp['BSA'] - 1.6).abs().argsort()[:1]]
print(f'\n=== 1.6に最も近いBSA={closest_row["BSA"].iloc[0]} ===')
row = closest_row.iloc[0]
print(f'1回あたり費用_先発: {row["1回あたり費用_先発"]:.2f}円')
print(f'1回あたり費用_後発: {row["1回あたり費用_後発"]:.2f}円')
print(f'バイアル構成_先発: {row["バイアル構成_先発"]}')
print(f'バイアル構成_後発: {row["バイアル構成_後発"]}')
print(f'月額金額_先発: {row["月額金額_先発"]:.2f}円')
print(f'月額金額_後発: {row["月額金額_後発"]:.2f}円')
print(f'times={row["times"]}, cycle_days={row["cycle_days"]}')

# 全BSAポイントの月額金額を表示
print(f'\n=== 全BSAポイントの月額金額（先発） ===')
for _, r in l01_etp.iterrows():
    print(f'BSA={r["BSA"]:.3f}: {r["月額金額_先発"]:.2f}円')
