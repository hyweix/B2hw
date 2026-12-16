p = 'scripts/train.py'
s = open(p).read()
old = """        clip_gradient(list(model.parameters()), cfg.get('grad_clip', 1.0))
        opt.step()"""
new = """        clip_gradient(list(model.parameters()), cfg.get('grad_clip', 1.0))
        gn = torch.sqrt(sum((p.grad.detach().float()**2).sum() for p in model.parameters() if p.grad is not None))
        opt.step()"""
assert old in s
s = s.replace(old, new)
s = s.replace("grad_norm=round(float(gn) if torch.is_tensor(gn) else float(gn),4),", "grad_norm=round(float(gn),4),")
open(p, 'w').write(s)
print('patched')
