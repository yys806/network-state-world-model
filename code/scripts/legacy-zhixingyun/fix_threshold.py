import re, ast
# 1) 闸门：55MB -> 15MB
p = "/root/epoch15_gate.py"
s = open(p).read()
assert "55 * 1024 * 1024" in s
s = s.replace("55 * 1024 * 1024", "15 * 1024 * 1024")
s = s.replace("if s1 > 15 * 1024 * 1024:", "if s1 > 15 * 1024 * 1024:")
open(p, "w").write(s)
ast.parse(s)
print("gate patched -> 15MB")

# 2) finisher：20MB -> 15MB
p2 = "/root/finisher.py"
s2 = open(p2).read()
assert "20 * 1024 * 1024" in s2
s2 = s2.replace("20 * 1024 * 1024", "15 * 1024 * 1024")
open(p2, "w").write(s2)
ast.parse(s2)
print("finisher patched -> 15MB")
