import re
p = "/root/orchestrator_stage2_v2.py"
s = open(p).read()
old = '''            got = sorted(glob.glob(os.path.join(d, "net_epoch*.pth"))) if d else []
            cur[n] = got[-1].split("net_epoch")[-1].replace(".pth", "") if got else "无"'''
new = '''            got = glob.glob(os.path.join(d, "net_epoch*.pth")) if d else []
            _eps = sorted(int(re.findall(r"net_epoch(\d+)\.pth", g)[0]) for g in got) if got else []
            cur[n] = str(_eps[-1]) if _eps else "无"'''
assert old in s, "anchor not found"
if "import re" not in s:
    s = s.replace("import os", "import os\nimport re", 1)
s = s.replace(old, new)
open(p, "w").write(s)
import ast; ast.parse(s)
print("PATCHED_OK")
