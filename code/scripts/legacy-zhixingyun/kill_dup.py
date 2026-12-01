import os, signal, glob
KEEP = {88414, 91058}
procs = {}
for d in glob.glob('/proc/[0-9]*'):
    try:
        cmd = open(d+'/cmdline','rb').read().decode('utf8','ignore').replace('\0',' ')
        if 'opencood.tools.train' not in cmd: continue
        stat = open(d+'/stat').read().split()
        procs[int(os.path.basename(d))] = int(stat[3])
    except Exception: pass
tops = [p for p, pp in procs.items() if pp not in procs]
kill = [p for p in tops if p not in KEEP]
print("keep", sorted(KEEP), "kill", sorted(kill))
for p in kill:
    try:
        pgid = os.getpgid(p)
        os.killpg(pgid, signal.SIGTERM); print("TERM pgid", pgid)
    except Exception as e: print("fail", p, e)
