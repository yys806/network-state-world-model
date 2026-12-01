import os, glob
procs = {}
for d in glob.glob('/proc/[0-9]*'):
    try:
        cmd = open(d+'/cmdline','rb').read().decode('utf8','ignore').replace('\0',' ').strip()
        if 'opencood.tools.train' not in cmd: continue
        stat = open(d+'/stat').read().split()
        ppid = int(stat[3]); start = int(stat[21])
        procs[int(os.path.basename(d))] = (ppid, start, cmd)
    except Exception: pass
# 顶层：ppid 不在本集合里
tops = {p:(pp,st,c) for p,(pp,st,c) in procs.items() if pp not in procs}
print("train 进程总数", len(procs), "顶层", len(tops))
for p,(pp,st,c) in sorted(tops.items(), key=lambda x:x[1][1]):
    y = [w for w in c.split() if 'single/' in w]
    print(p, "ppid", pp, "startclk", st, y[0].split('single/')[-1] if y else '?')
