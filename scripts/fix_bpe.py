p='tokenizer/bpe.py'
s=open(p).read()
lines=s.split(chr(10))
out=[]
i=0
while i < len(lines):
    line=lines[i]
    if line.rstrip().endswith(chr(39)+chr(39)) is False and ('f.write(' in line or 'rstrip(' in line) and not line.rstrip().endswith(')') and i+1 < len(lines):
        # broken string spanning lines; join with next line
        out.append(line + lines[i+1].strip())
        i += 2
        continue
    out.append(line)
    i += 1
open(p,'w').write(chr(10).join(out))
print('fixed')
