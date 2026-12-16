p = 'scripts/train.py'
s = open(p).read()
old = "        torch.set_rng_state(ck['rng']['torch']); np.random.set_state(ck['rng']['numpy'])"
new = """        rng_cpu = torch.load(args.resume, map_location='cpu', weights_only=False)['rng']
        torch.set_rng_state(rng_cpu['torch'].cpu() if hasattr(rng_cpu['torch'], 'cpu') else rng_cpu['torch']); np.random.set_state(rng_cpu['numpy'])"""
assert old in s
s = s.replace(old, new)
open(p, 'w').write(s)
print('patched rng')
