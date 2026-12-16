
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle_gate_fixed as og

# 策略 A：帧0 TP=2, 帧1 TP=1, 帧2 TP=0
# 策略 B：帧0 TP=0, 帧1 TP=3, 帧2 TP=2   -> oracle 应逐帧选 [A,B,B]
stats = {
 "A": {0.5: {"tp":[1,1, 1,0, 0],   "fp":[0,0, 0,1, 1]}},
 "B": {0.5: {"tp":[0,0, 1,1,1, 1,1], "fp":[0,0, 0,0,0, 0,0]}},
}
# A 的 seg：帧0 (0,2) 帧1 (2,4) 帧2 (4,5)
# B 的 seg：帧0 (0,2) 帧1 (2,5) 帧2 (5,7)
info = {
 "A": [{"seg":{0.5:(0,2)},"gt":10},{"seg":{0.5:(2,4)},"gt":10},{"seg":{0.5:(4,5)},"gt":10}],
 "B": [{"seg":{0.5:(0,2)},"gt":10},{"seg":{0.5:(2,5)},"gt":10},{"seg":{0.5:(5,7)},"gt":10}],
}
sel = og.choose_oracle(stats, info, ["A","B"], 1.2)
print("选择:", sel)
assert [k for k,_ in sel] == ["A","B","B"], "逐帧应选 [A,B,B]"
tp, fp, gt = og.build_oracle_series(stats, info, sel, 0.5)
print("拼接后 tp len=%d sum=%d, fp len=%d sum=%d, gt=%d" % (len(tp), sum(tp), len(fp), sum(fp), gt))
assert sum(tp) == 2+3+2 and gt == 30, "TP 合计应为 7、GT 应为 30"
print("OK: 逐帧选择 + 按帧拼接 + gt 逐帧累加 全部正确")
