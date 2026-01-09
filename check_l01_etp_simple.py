import pandas as pd

dw = pd.read_csv('drug_wide.csv')
l01_etp = dw[(dw['regimen_id'] == 'L01') & (dw['abbr'] == 'ETP') & (dw['BSA'] == 1.6)]

print('=== L01 ETP BSA=1.6 ===')
if len(l01_etp) > 0:
    row = l01_etp.iloc[0]
    print(f'1回あたり費用_先発: {row["1回あたり費用_先発"]:.2f}円')
    print(f'1回あたり費用_後発: {row["1回あたり費用_後発"]:.2f}円')
    print(f'バイアル構成_先発: {row["バイアル構成_先発"]}')
    print(f'バイアル構成_後発: {row["バイアル構成_後発"]}')
    print(f'月額金額_先発: {row["月額金額_先発"]:.2f}円')
    print(f'月額金額_後発: {row["月額金額_後発"]:.2f}円')
    print(f'\ntimes={row["times"]}, cycle_days={row["cycle_days"]}')
    
    cost_per_cycle = row["1回あたり費用_先発"] * row["times"]
    monthly = cost_per_cycle * (30 / row["cycle_days"])
    print(f'計算: {row["1回あたり費用_先発"]:.2f} * {row["times"]} * (30/{row["cycle_days"]}) = {monthly:.2f}円')
