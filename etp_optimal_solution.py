print('=' * 80)
print('ETP先発 159.6mg の最適解を検証')
print('=' * 80)

# 利用可能なバイアル（最安値のみ）
vials = [
    (25, 468),   # 25mg = 468円
    (50, 903),   # 50mg = 903円
    (100, 2901), # 100mg = 2901円（チェプラファーム：最安）
]

need = 159.6

print(f'\n必要量: {need}mg')
print(f'\n利用可能なバイアル（最安値）:')
for strength, price in vials:
    print(f'  {strength}mg: {price}円 (単価: {price/strength:.2f}円/mg)')

print(f'\n【パターン1】100mg中心')
# 100mg×2 = 200mg
cost1 = 2901 * 2
total1 = 100 * 2
waste1 = total1 - need
print(f'  100mg×2 = {total1}mg, 費用={cost1}円, 余剰={waste1:.1f}mg')

print(f'\n【パターン2】100mg×1 + 50mg×2')
# 100 + 50 + 50 = 200mg
cost2 = 2901 + 903 * 2
total2 = 100 + 50 + 50
waste2 = total2 - need
print(f'  100mg×1 + 50mg×2 = {total2}mg, 費用={cost2}円, 余剰={waste2:.1f}mg')

print(f'\n【パターン3】50mg×3 + 25mg×1')
# 50 + 50 + 50 + 25 = 175mg
cost3 = 903 * 3 + 468
total3 = 50 + 50 + 50 + 25
waste3 = total3 - need
print(f'  50mg×3 + 25mg×1 = {total3}mg, 費用={cost3}円, 余剰={waste3:.1f}mg')

print(f'\n【パターン4】100mg×1 + 50mg×1 + 25mg×1')
# 100 + 50 + 25 = 175mg
cost4 = 2901 + 903 + 468
total4 = 100 + 50 + 25
waste4 = total4 - need
print(f'  100mg×1 + 50mg×1 + 25mg×1 = {total4}mg, 費用={cost4}円, 余剰={waste4:.1f}mg')

print(f'\n' + '=' * 80)
print('最適解の比較')
print('=' * 80)
patterns = [
    ('100mg×2', cost1, waste1, 2),
    ('100mg×1 + 50mg×2', cost2, waste2, 3),
    ('50mg×3 + 25mg×1', cost3, waste3, 4),
    ('100mg×1 + 50mg×1 + 25mg×1', cost4, waste4, 3),
]

for combo, cost, waste, vials in sorted(patterns, key=lambda x: (x[1], x[2], x[3])):
    print(f'  {combo:30s}: {cost:>5}円, 余剰{waste:>5.1f}mg, バイアル{vials}個')

print(f'\n✓ 最安: 50mg×3 + 25mg×1 = 3,177円')
print(f'  これがCSVで使われている組み合わせです')

print(f'\n【動的計画法が選ぶ理由】')
print(f'  優先順位: ①費用最小 ②余剰最小 ③バイアル数最小')
print(f'  50mg×3 + 25mg×1 が最も安く、条件を満たします')

print(f'\n【月額計算】')
cost_per_admin = 3177
times = 3
cycle_days = 21
cost_per_cycle = cost_per_admin * times
monthly = cost_per_cycle * (30 / cycle_days)
print(f'  1回費用: {cost_per_admin}円')
print(f'  1サイクル: {cost_per_admin}円 × {times}回 = {cost_per_cycle}円')
print(f'  月額: {cost_per_cycle}円 × (30/{cycle_days}) = {monthly:.2f}円')
