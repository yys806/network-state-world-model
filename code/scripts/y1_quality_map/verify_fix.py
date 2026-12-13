"""修复后回归：确认三个函数现在取 s[2]/s[3]，且与"原始正确"版本逐位一致。"""
import sys, numpy as np
sys.path.insert(0,'.')
from y1_setnet import load, blocks as b_setnet
from y1_y111_four import blocks_v1, blocks_v2

rows = load()[:50]
# 独立实现的"正确版"（生成器语义：s[2]=空间行, s[3]=空间列）
def ref_v1(row):
    out=[]
    for s in row["slots"]:
        oh=[0.,0.,0.]; oh[{"V":0,"R":1,"D":2}[str(s[0])]]=1.
        out.append(oh+[float(s[4]),float(s[5]),float(s[2]),float(s[3])])
    return np.array(out, np.float32)

bad=0
for r in rows:
    a=ref_v1(r); b=blocks_v1(r).astype(np.float32); c=b_setnet(r).astype(np.float32)
    if not (np.array_equal(a,b) and np.array_equal(a,c)):
        bad+=1
        print('MISMATCH frame',r['frame'],'maxdiff',np.abs(a-b).max(),np.abs(a-c).max())
print(f'逐位对拍 50 条：不一致 {bad} 条')

# 断言防护：故意造一个越界 slot，应报错
r=dict(rows[0]); r['slots']=[[ 'D', 3, 9, 0, 0.5, 100 ]]   # 空间行=9 越界
try:
    blocks_v1(r); print('❌ 断言未生效')
except ValueError as e:
    print('✅ 断言生效：', e)

# 检查 v2 的同格跨源计数现在用空间坐标
r2=rows[0]
v2=blocks_v2(r2)
print('v2 形状', v2.shape, '第 8 维(同格跨源数)取值', sorted(set(v2[:,7].tolist())))
