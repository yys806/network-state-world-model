"""PI-JWM 2026-10-14 组会图件 — 最终版（fig1–fig6 正式图件）.

最终PPT正式图件: fig1–fig6。fig7–fig9 保留为历史文件，不纳入本次PPT正式集合；
默认不重新生成（需要时 GEN_FIG79=1）。
仅读取真实 artifacts;不训练、不改模型、不重跑 GPU、不访问 locked_test、不改 PPT.
"""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'meeting/fig'; OUT.mkdir(parents=True, exist_ok=True)
TRAIN = ROOT / 'code/artifacts/formal_training/pi_jwm_formal_train_v1_seed5601_20260924T112424Z'
G = ROOT / 'code/artifacts/protocols/pi_jwm_step6_4g_repaired_search_v1_20261004/A'
H = ROOT / 'code/artifacts/protocols/pi_jwm_step6_4h_s_cem_budget_v1_20261008_r2'
R39 = ROOT / 'code/artifacts/backups/step6_4j_r39/pilot_results'
N = ROOT / 'code/artifacts/audit/pi_jwm_step6_4n_20261012_v10'
WM = ROOT / 'code/artifacts/audit/pi_jwm_step6_4n_20261012_wm_v5'

def jd(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def jl(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def sha(p, n=16):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()[:n]
def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white'})
BLUE, ORANGE, GREEN, RED, GREY = '#245A8D', '#E07A2D', '#3A8D6D', '#B83A3A', '#B9C0CB'

# ---------------------------------------------------------------- fig1
tr = jl(TRAIN / 'train_metrics.jsonl'); va = jl(TRAIN / 'validation_metrics.jsonl')
steps = [r['completed_steps'] for r in va]
x = np.array([r['completed_steps'] for r in tr])
lp = np.array([.5 * r['L_Mot'] + .5 * r['L_CSI'] for r in tr])
ma = np.convolve(lp, np.ones(100) / 100, 'valid')
fig, ax = plt.subplots(2, 1, figsize=(12, 7.6), layout='constrained', height_ratios=[1.6, 1])
ax[0].plot(x, lp, color='#9AA6B2', lw=.5, label='Raw per-step $L_{Pred}$')
ax[0].plot(x[99:], ma, color=BLUE, lw=2.2, label='100-step moving average')
stage_bounds = [(552, 'Stage 1→2'), (1104, 'H2 curriculum'), (2208, 'H4 curriculum')]
for i, (s, lab) in enumerate(stage_bounds):
    ax[0].axvline(s, color='#777', ls=':', lw=1.2)
    ax[0].annotate(lab, xy=(s, 1.02), xycoords=('data', 'axes fraction'),
                   ha='center', va='bottom', fontsize=10, color='#444',
                   xytext=(0, 4), textcoords='offset points')
ax[0].set_ylim(0, 1.02)
ax[0].set_title('World Model Prediction Loss — 5,520 real training steps', pad=26)
ax[0].set_ylabel('$L_{Pred} = 0.5\\,L_{Mot} + 0.5\\,L_{CSI}$')
ax[0].legend(frameon=False, loc='upper right'); ax[0].grid(alpha=.2)
ax[1].plot(steps, [r['L_Val'] for r in va], '-o', color=ORANGE, lw=2.5, ms=7)
ax[1].set_title('Prior-only validation $L_{Val}$ (5 real passes)')
ax[1].set_xlabel('Completed optimizer steps'); ax[1].set_ylabel('$L_{Val}$')
ax[1].set_xticks(steps); ax[1].grid(alpha=.2)
for s, r in zip(steps, va):
    ax[1].annotate(f"{r['L_Val']:.4f}", (s, r['L_Val']), xytext=(0, 9),
                   textcoords='offset points', ha='center', fontsize=9)
ax[1].set_ylim(min(r['L_Val'] for r in va) * .92, max(r['L_Val'] for r in va) * 1.06)
save(fig, 'fig1')

# ---------------------------------------------------------------- fig2/fig3 (retained data, regenerated for reproducibility)
def heat_fig(family, title, name):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), layout='constrained')
    for ax, (metric, label) in zip(axs, [('raw_mae', 'MAE'), ('raw_rmse', 'RMSE')]):
        rows = [r['raw_metrics'][family] for r in va]
        mat = np.array([[next(v[metric] for v in row if v['horizon'] == h) for h in range(1, 5)] for row in rows])
        im = ax.imshow(mat, aspect='auto', cmap='YlGnBu')
        ax.set_title(f'{label} ({family})'); ax.set_xticks(range(4), ['H1','H2','H3','H4'])
        ax.set_yticks(range(5), [str(s) for s in steps]); ax.set_ylabel('Validation step'); ax.set_xlabel('Horizon')
        for i in range(5):
            for j in range(4):
                ax.text(j, i, f'{mat[i,j]:.3f}', ha='center', va='center', fontsize=9,
                        color='white' if mat[i,j] > mat.mean() else '#17324D')
        fig.colorbar(im, ax=ax, shrink=.82)
    fig.suptitle(title)
    save(fig, name)
heat_fig('motion', 'Motion error by validation step × horizon (raw units; mixed variables)', 'fig2')
heat_fig('csi', 'CSI error by validation step × horizon (dB)', 'fig3')

# ---------------------------------------------------------------- fig5
paired = jd(G / 'paired.json')
summ = jd(G / 'summary.json')
unsc = set(summ['S-CEM']['all_seed_unscoreable_anchors'])
assert unsc == set(summ['HRS']['all_seed_unscoreable_anchors']) == set(summ['MH-CEM']['all_seed_unscoreable_anchors'])
cats = ['Win', 'Scoreable\ntie', 'Loss', 'Both\nunscoreable']
pairs = [('S-CEM vs HRS', 'S-CEM_vs_HRS'), ('MH-CEM vs HRS', 'MH-CEM_vs_HRS'), ('MH-CEM vs S-CEM', 'MH-CEM_vs_S-CEM')]
counts = {}
for label, key in pairs:
    d = paired[key]['per_anchor_seed_outcomes']
    w = sum(o == 1 for l in d.values() for o in l)
    l_ = sum(o == -1 for l in d.values() for o in l)
    t = sum(o == 0 for l in d.values() for o in l)
    bu = sum(1 for a in unsc for _ in range(5))
    counts[label] = [w, t - bu, l_, bu]
    assert sum(counts[label]) == 320
expected = {'S-CEM vs HRS': [110, 38, 12, 160], 'MH-CEM vs HRS': [108, 39, 13, 160], 'MH-CEM vs S-CEM': [33, 89, 38, 160]}
assert counts == expected, counts
fig, ax = plt.subplots(figsize=(11.5, 6.3))
fig.subplots_adjust(left=0.075, right=0.985, top=0.885, bottom=0.215)
xx = np.arange(4); w = .26
cols = [GREEN, BLUE, RED, GREY]
for i, (label, _) in enumerate(pairs):
    b = ax.bar(xx + (i - 1) * w, counts[label], w, label=label, color=[cols[0], cols[1], cols[2], cols[3]], alpha=.55 + .2 * i, edgecolor='white')
    for r in b:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 3, str(int(r.get_height())), ha='center', fontsize=10)
ax.set_xticks(xx, cats); ax.set_ylabel('Cases (64 anchors × 5 seeds = 320)')
ax.set_ylim(0, 185)
ax.legend(frameon=False, loc='upper left')
fig.suptitle('Paired search-method comparison (H4, B1024, same 160 scoreable case set)', fontsize=13, y=0.965)
fig.text(0.5, 0.092, 'S-CEM beats HRS (110W/12L; mean advantage 0.306, CI95 [0.216, 0.403]);   '
                     'MH-CEM vs S-CEM: mean advantage -0.016, CI95 [-0.066, 0.031] (no preset advantage)',
         ha='center', fontsize=10.5)
fig.text(0.5, 0.040, 'Decision: S-CEM selected. Scope: paired comparison on this 320-case set — not “CEM beats all planners”.',
         ha='center', fontsize=10.5, color='#17324D', fontweight='bold')
save(fig, 'fig5')

# ---------------------------------------------------------------- fig6
s6 = jd(H / 'summary.json')
rt = jd(H / 'runtime_tradeoff.json')
obj = jd(H / 'objective_components.json')
p6 = jd(H / 'paired.json')
w512 = sum(o['outcome'] == 1 for l in p6['per_anchor_seed_outcomes'].values() for o in l)
l512 = sum(o['outcome'] == -1 for l in p6['per_anchor_seed_outcomes'].values() for o in l)
t6 = sum(o['outcome'] == 0 for l in p6['per_anchor_seed_outcomes'].values() for o in l)
bu6 = 160
assert (w512, t6 - bu6, l512, bu6) == (11, 73, 76, 160), (w512, t6, l512)
assert obj['all_equal'] == 73 and obj['BURDEN_EFFORT_ONLY_DEGRADATION_COUNT'] == 76
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.8))
fig.subplots_adjust(left=0.065, right=0.99, top=0.775, bottom=0.10, wspace=0.22)
b_ = ['512', '1024']
med = [s6[b]['runtime_seconds']['median'] for b in b_]
mean = [s6[b]['runtime_seconds']['mean'] for b in b_]
xx = np.arange(2); w = .34
r1 = ax[0].bar(xx - w / 2, med, w, color=BLUE, label='Median')
r2 = ax[0].bar(xx + w / 2, mean, w, color=ORANGE, label='Mean')
for r in list(r1) + list(r2):
    ax[0].text(r.get_x() + r.get_width() / 2, r.get_height() + 4, f'{r.get_height():.1f}', ha='center', fontsize=10)
ax[0].set_xticks(xx, ['B512', 'B1024']); ax[0].set_ylabel('In-solve search time (s)')
ax[0].set_title('Runtime (setup excluded)\nmean reduction 57.46%')
ax[0].legend(frameon=False); ax[0].set_ylim(0, 200)
q = [11, 73, 76, 160]
labs = ['B512\nbetter', 'Both scoreable\n& equal', 'B1024\nbetter', 'Both\nunscoreable']
cols6 = [GREEN, BLUE, RED, GREY]
b = ax[1].bar(range(4), q, .55, color=cols6)
for r in b:
    ax[1].text(r.get_x() + r.get_width() / 2, r.get_height() + 3, str(int(r.get_height())), ha='center', fontsize=11)
ax[1].set_xticks(range(4), labs); ax[1].set_ylabel('Paired cases (320)')
ax[1].set_title('Paired quality: B512 vs B1024\n(76 losses differ only in $J_{Effort}$)')
ax[1].set_ylim(0, 185)
fig.suptitle('B512 vs B1024 search budget (S-CEM, H4)', fontsize=13, y=0.965)
fig.text(0.5, 0.905, 'B512 saves 57.46% mean search time but loses some $J_{Effort}$ optimization (not quality-equivalent)',
         ha='center', fontsize=11.5, color='#17324D')
save(fig, 'fig6')

# fig7–fig9: historical figures, excluded from the final PPT set; not regenerated by default.
if os.environ.get('GEN_FIG79', '0') != '1':
    print('fig1-fig6 generated; fig7-9 skipped (historical, excluded from final PPT set)')
    raise SystemExit

# ---------------------------------------------------------------- fig7
eps = {'Ep18 (sim-2026092318)': 'formal-v1-sim-2026092318-policy-2026092418',
       'Ep26 (sim-2026092326)': 'formal-v1-sim-2026092326-policy-2026092426'}
grid = {}; comp = {}; acts = {}
tot_comp = tot_uniq = 0
for lab, ep in eps.items():
    rows = []
    for f in sorted((R39 / ep).glob('decision_*.json')):
        d = jd(f)
        assert d['dispatch'] == 'FALLBACK_A' and d['fallback_reason'] == 'NO_SCOREABLE_H4'
        assert d['h4_scoreable_count'] == 0 and d['environment_step_attempted']
        br = d['budget_receipt']
        rows.append(br['N_complete_sequences'])
        tot_comp += br['N_complete_sequences']; tot_uniq += br['N_unique_transition_evals']
        a = [k for k in ['mobility', 'comp', 'comm', 'route'] if not d['action'][k]['empty']]
        acts.setdefault(lab, []).append('+'.join(a) if a else 'none')
    comp[lab] = rows
assert tot_comp == 3744 and tot_uniq == 8192
fig = plt.figure(figsize=(12, 7.2), layout='constrained')
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
axm = fig.add_subplot(gs[0, :])
axm.set_xlim(0, 8); axm.set_ylim(0, 2)
for yi, (lab, ep) in enumerate(eps.items()):
    for xi in range(8):
        axm.add_patch(Rectangle((xi + .06, (1 - yi) + .08), .88, .84, fc='#EAF1F7', ec=BLUE, lw=1.4))
        axm.text(xi + .5, (1 - yi) + .62, 'Fallback A', ha='center', fontsize=9.5, weight='bold', color=BLUE)
        axm.text(xi + .5, (1 - yi) + .28, f"H4 scoreable 0\ncompl {comp[lab][xi]}", ha='center', fontsize=8)
axm.set_xticks([i + .5 for i in range(8)], [f'D{i+1}' for i in range(8)])
axm.set_yticks([1.5, .5], list(eps.keys()))
axm.set_title('16 real Planner decisions — all executed in the real environment, all FALLBACK_A (NO_SCOREABLE_H4)')
for sp in ['left', 'right', 'top', 'bottom']:
    axm.spines[sp].set_visible(False)
axm.tick_params(length=0)
axs = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
labels7 = [('Env steps executed', '16/16'), ('Scoreable H4 found', '0/16'),
           ('Fallback A dispatch', '16/16'), ('Complete-H4 events', '3744')]
for i, (k, v) in enumerate(labels7):
    a = axs[i // 2]
    pass
axs[0].axis('off')
axs[0].text(.02, .92, 'Core results', fontsize=14, weight='bold')
for i, (k, v) in enumerate(labels7):
    axs[0].text(.04, .72 - i * .2, f'{v}', fontsize=17, weight='bold', color=[GREEN, RED, BLUE, ORANGE][i])
    axs[0].text(.30, .72 - i * .2, k, fontsize=12, va='center')
axs[1].axis('off')
axs[1].text(.02, .92, 'Boundaries', fontsize=14, weight='bold')
axs[1].text(.04, .68, '8192 WM unique transitions (16 × 512)', fontsize=11)
axs[1].text(.04, .50, '3744 = complete-H4 event count, may contain\nduplicate plans — NOT distinct candidates', fontsize=11)
axs[1].text(.04, .26, 'Unscoreability is NOT all attributable to Return Flow', fontsize=11)
axs[1].text(.04, .06, 'Execution chain works; search optimization\neffectiveness NOT established', fontsize=11.5, color=RED, weight='bold')
save(fig, 'fig7')

# ---------------------------------------------------------------- fig8
branches = ['LEGACY_ROUTE', 'V2_NOOP', 'V2_ROUTE_NO_RB', 'V2_ROUTE_RB']
blabels = ['Legacy Route', 'V2 NOOP', 'V2 Route NO RB', 'V2 Route RB']
STATE = {'wait': 0, 'route_set': 1, 'tx_done': 2, 'tti_fail': -1}
grid8 = []
for b in branches:
    row = [STATE['wait']]  # H0: waiting to return (computed, waiting_to_return bucket)
    for h in range(1, 5):
        d = jd(N / b / f'raw_h{h}.json')['after']
        if b == 'LEGACY_ROUTE':
            assert d['failure_reason_code'] == 1
            row.append(STATE['tti_fail'])
        elif b == 'V2_NOOP':
            assert d['route_remaining'] == [] and d['last_return_time'] == -1
            row.append(STATE['wait'])
        elif b == 'V2_ROUTE_NO_RB':
            assert d['route_remaining'] == ['UAV_1'] and d['failure_reason_code'] == -1
            row.append(STATE['route_set'])
        else:
            assert d['lifecycle_flags']['finished'] and d['current_node_id'] == 'UAV_1'
            row.append(STATE['tx_done'])
    grid8.append(row)
grid8 = np.array(grid8)
from matplotlib.colors import ListedColormap, BoundaryNorm
cmap = ListedColormap([RED, '#F2E3B8', '#9CC3E5', GREEN])
norm = BoundaryNorm([-1.5, -.5, .5, 1.5, 2.5], cmap.N)
fig, ax = plt.subplots(figsize=(11.5, 5.2), layout='constrained')
ax.imshow(grid8, aspect='auto', cmap=cmap, norm=norm)
labels_state = {(-1): 'TTI fail', 0: 'Waiting\n(no route)', 1: 'Route set\n(no RB / no tx)', 2: 'Return done\n(finished)'}
for i in range(4):
    for j in range(5):
        ax.text(j, i, labels_state[grid8[i, j]], ha='center', va='center', fontsize=9,
                color='white' if grid8[i, j] in (-1, 2) else '#333')
ax.set_xticks(range(5), ['H0\n(root)', 'H1', 'H2', 'H3', 'H4'])
ax.set_yticks(range(4), blabels)
ax.set_title('Task_5 real execution timeline — Single Real Root / Isolated V2 (CPU, 16 branch steps)')
ax.text(.01, -.16, 'Legacy Route fails on TTI at H1 (code=1). V2 NOOP never sets the return route. V2 Route NO RB sets the route but transmits nothing.\nOnly V2 Route RB completes Task_5 return at H1 (@UAV_1). Setting a route is NOT the same as completing a transfer.',
        transform=ax.transAxes, fontsize=10, va='top')
ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
save(fig, 'fig8')

# ---------------------------------------------------------------- fig9
pe = jd(WM / 'prediction_error.json')
sc = jd(WM / 'scorer_result.json')
objB = next(s['objective'] for s in sc['scores'] if s['candidate_id'] == 'B_ROUTE_RB')
objA = next(s['objective'] for s in sc['scores'] if s['candidate_id'] == 'A_NOOP')
assert objA == [0, 0.0, 1.0, 1.0, 0.0]
assert objB == [0, 0.0, 2/3, 2/3, 1/600]
fig = plt.figure(figsize=(13, 5.6), layout='constrained')
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, .8])
axA = fig.add_subplot(gs[0])
hh = np.arange(1, 5)
rows9 = [('B_ROUTE_RB real', [1]*4, GREEN, '-', 3), ('B_ROUTE_RB pred', [1]*4, GREEN, '--', 2),
         ('A_NOOP real', [0]*4, BLUE, '-', 1), ('A_NOOP pred', [0]*4, BLUE, '--', 0)]
for lab, vals, c, ls, yb in rows9:
    axA.plot(hh, np.array(vals) * .12 + yb, ls, color=c, lw=2, marker='o', ms=5)
axA.set_yticks([0, 1, 2, 3], ['A pred', 'A real', 'B pred', 'B real'])
axA.set_ylim(-.4, 3.6); axA.set_xticks(hh)
axA.set_xlabel('Horizon'); axA.set_title('A. Task_5 completion: pred vs real\n(0=not completed, 0.12=completed)')
axA.text(.02, -.18, 'A: never completes · B: completes at H1 — prediction matches\nreal execution on all 8 candidate-horizons', transform=axA.transAxes, fontsize=9.5, va='top')
axB = fig.add_subplot(gs[1])
comp_names = ['$N_{DDL}$', '$A_{DDL}$', '$J_{Delay}$', '$J_{Burden}$', '$J_{Effort}$']
mat = np.array([[float(v) for v in objA], [float(v) for v in objB]])
im = axB.imshow(mat, aspect='auto', cmap='Blues', vmin=0, vmax=1)
fmt = [['0', '0', '1', '1', '0'], ['0', '0', '2/3', '2/3', '1/600']]
for i in range(2):
    for j in range(5):
        axB.text(j, i, fmt[i][j], ha='center', va='center', fontsize=12,
                 color='white' if mat[i, j] > .6 else '#17324D', weight='bold')
axB.set_xticks(range(5), comp_names, fontsize=10)
axB.set_yticks(range(2), ['A_NOOP', 'B_ROUTE_RB'])
axB.set_title('B. Five-tuple objective (lexicographic)')
axB.text(.02, -.20, 'B better on $J_{Delay}$ (2/3<1), lower $J_{Burden}$, slightly higher\n$J_{Effort}$ → lexicographically better. Predefined candidates,\nNOT S-CEM search winners.', transform=axB.transAxes, fontsize=9.5, va='top')
axC = fig.add_subplot(gs[2])
r = pe['cases']['B_ROUTE_RB'][0]['rate']
att = pe['cases']['B_ROUTE_RB']
axC.plot(hh, [a['predicted_attenuation_db'] for a in att], '--o', color=GREEN, label='pred')
axC.plot(hh, [a['real_attenuation_db'] for a in att], '-x', color=GREY, label='real')
axC.set_xticks(hh); axC.set_xlabel('Horizon'); axC.set_ylabel('dB')
axC.set_title('C. B attenuation\npred vs real')
axC.legend(frameon=False, fontsize=9)
axC.text(.02, -.18, f"rate: pred 15.3977 vs real 22.0818\n(rel err 30.27%) — one root\nPREDICTION_ALIGNMENT\nNOT_ESTABLISHED", transform=axC.transAxes, fontsize=9.5, color=RED, va='top')
save(fig, 'fig9')

print('v2 generated:', sorted(p.name for p in OUT.glob('fig*.png')))
