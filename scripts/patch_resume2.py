import re
p = 'scripts/train.py'
s = open(p).read()
old = "        elapsed_offset = ck.get('elapsed_sec', 0.0)"
new = """        elapsed_offset = ck.get('elapsed_sec', 0.0)
        if not elapsed_offset:
            m = re.search(r'_t(\d+)s\\.pt', str(args.resume))
            if m:
                elapsed_offset = float(m.group(1))"""
assert old in s
s = s.replace(old, new)
# ensure import re at top
s = s.replace("import argparse, csv, json, os, random, time", "import argparse, csv, json, os, random, re, time")
open(p, 'w').write(s)
print('patched2')
