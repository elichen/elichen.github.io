"""Paired, writer-disjoint training for the Second Hand browser model."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from model import StylePen


class Bank:
    def __init__(self, path, device, adapt=False):
        self.adapt = adapt
        raw = np.load(path)
        self.vocab = raw['vocab'].item()
        n = raw['lengths']
        w = raw['writer']
        self.held = raw['held']
        self.train = np.flatnonzero(~self.held)
        self.test = np.flatnonzero(self.held)
        a = np.zeros((len(n), 640, 4), np.float32)
        order = np.zeros((len(n), 672, 2), np.int32)
        total = np.zeros_like(n)
        for i, seq in enumerate(np.split(raw['ink'], n.cumsum()[:-1])):
            a[i, :len(seq)] = seq
            ends = np.nonzero(np.r_[np.diff(seq[:, -1]) != 0, True])[0]
            s = len(seq) + len(ends)
            order[i, :s, 1][ends + 1 + np.arange(len(ends))] = 1
            order[i, :s, 0] = np.arange(s) - order[i, :s, 1].cumsum()
            total[i] = s
        a[:, :, :2] *= .01
        ids = sorted(set(w[self.train]))
        lookup = {k: i for i, k in enumerate(ids)}
        self.writer = np.array([lookup.get(k, -1) for k in w])
        self.ink = torch.tensor(a, device=device)
        self.chars = torch.tensor(raw['chars'], dtype=torch.long, device=device)
        self.actions = torch.tensor(order, device=device)
        self.size = torch.tensor(n, device=device)
        self.total = torch.tensor(total, device=device)
        self.codes = torch.tensor(self.writer, device=device)
        self.device = device
        self.n = n
        self.s = total
        self.w = w
        self.byw = {k: np.where(w == k)[0] for k in set(w)}
        self.prompt = {w[i]: i for i in np.where(raw['is_prompt'])[0]}
        self.ptr = np.array([self.byw[k][0] for k in w])
        self.num = np.array([len(self.byw[k]) for k in w])
        assert all(np.all(np.diff(rows) == 1) for rows in self.byw.values())
        self.prompt_idx = np.array([self.prompt.get(k, -1) for k in w])
        self.targets = self.test[~raw['is_prompt'][self.test]]
        self.T = torch.arange(672, device=device)
        print(len(self.train), 'train', len(self.test), 'held', len(ids), 'training writers',flush=True)

    def pair(self, r, b, test=False, self_p=.30):
        a = r.choice(self.targets if test else self.train, size=b)
        prob = r.random(b)
        other = self.ptr[a] + (r.random(b) * self.num[a]).astype(int)
        ref = np.where(((prob < .35) | test) & (self.prompt_idx[a] >= 0), self.prompt_idx[a], other)
        if not test:
            ref = np.where(prob > 1. - self_p, a, ref)
        return a, ref

    def batch(self, r, b, test=False, self_p=.3):
        a, ref = self.pair(r, b, test, self_p)
        # Bucket lengths to keep cuDNN's allocation pattern predictable.
        L = min(640, (int(self.n[ref].max()) + 63) // 64 * 64)
        T = min(672, (int(self.s[a].max()) + 63) // 64 * 64)
        i, j = torch.tensor(np.stack((a, ref)), device=self.device).unbind()
        ink = self.ink[:, :min(T, 640)].index_select(0, i)
        sample = self.ink[:, :L].index_select(0, j)
        if not test:
            # Match both reference and target to the same synthetic hand.
            z = torch.randn((7, b, 1), device=self.device)
            sx, sy, shear = (z[0] * .095).exp(), (z[1] * .065).exp(), z[2] * .095
            if self.adapt:
                # More variation between hands, shared by the reference and target.
                # Warp ascenders/descenders separately from the body of the letters.
                u = torch.randn((5, b, 1), device=self.device).clamp(-2., 2.)
                sx = sx * (.14 * u[0]).exp()
                shear = shear + .16 * u[1]
                for x in (sample, ink):
                    y = x[..., 1]
                    y += (y + 1).clamp_max(0) * (.16 * u[2]) + y.clamp_min(0) * (.16 * u[3])
                    boundary = self.chars[j if x is sample else i, :, 1].cumsum(1)
                    x[..., 0] += boundary.gather(1, x[..., 3].long()) * (.23 * u[4])
            for x in (sample, ink):
                x[..., 0] = x[..., 0] * sx - x[..., 1] * shear
                x[..., 1] *= sy
            sample[..., :2] *= (z[3] * .055).exp()[:, :, None]
            sample[..., 1] += z[4] * .06 + (sample[..., 0] - 12) * .005 * z[5]
            sample[..., :2] += torch.randn_like(sample[..., :2]) * .012 * z[6, :, :, None]
        refmask = self.T[None, :L] < self.size[j, None]
        valid = self.T[None, :T] < self.total[i, None]
        return sample, self.chars[j], refmask, ink, self.chars[i], self.actions[:, :T].index_select(0, i).long(), valid, self.codes[i]


def run(args):
    torch.manual_seed(args.seed)
    r = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = True
    data = Bank(args.data, args.device, args.adapt)
    model = StylePen(data.vocab, hidden=args.hidden, enc=args.enc, mix=args.mix, nlayers=args.layers).to(args.device)
    print(model.params, sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=args.device == 'cuda')
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps,
                                                    pct_start=.07, div_factor=12, final_div_factor=8)
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=args.device, weights_only=True)
        model.load_state_dict(ck['model'])
        if not args.restart:
            opt.load_state_dict(ck['opt'])
            schedule.load_state_dict(ck['sched'])
            start = ck['step']
    weights = torch.tensor([1., 2.75 if args.adapt else 1.5, args.read, args.writer, 0., 0.], device=args.device)
    def go(b, test=False):
        batch = data.batch(b, args.batch, test, args.self_p)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp and args.device == 'cuda'):
            return model(*batch, adapt=args.adapt and not test)
    starttime = t = time.time()
    stat = 0
    n = 0
    print('loss columns  xy, action, reading, writer, point accuracy, writer accuracy', flush=True)
    for step in range(start + 1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        logs = go(r)
        loss = (weights * logs).sum()
        loss.backward()
        gn = clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        schedule.step()
        stat = stat + logs.detach()
        n += 1
        if step in [1, 10, 50] or step % args.log == 0:
            line = (stat / n).tolist()
            print('step', step, *(f'{x:.4f}' for x in line), f'norm {gn.item():.3f} lr {schedule.get_last_lr()[0]:.6f} {(time.time()-t)/n*1000:.1f}ms {time.time()-starttime:.0f}s',flush=True)
            if not np.isfinite(line).all():
                raise RuntimeError('nonfinite training loss')
            stat = n = 0
            t = time.time()
        if step in [100, 500] or step % args.eval == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vr = np.random.default_rng(12345)
                est = torch.stack([go(vr, True) for _ in range(5)]).mean(0)
                print('validation', step, *(f'{x:.5f}' for x in est.tolist()[:3]), f'read_acc {est[4].item():.4f}', flush=True)
            ck = dict(model=model.state_dict(), params=model.params, step=step)
            torch.save(ck, out / 'sample.tmp')
            (out / 'sample.tmp').replace(out / 'sample.pt')
            if step % (1000 if args.adapt else 5000) == 0 or step == args.steps:
                torch.save(ck, out / f'step{step}.pt')
            torch.save(dict(ck, opt=opt.state_dict(), sched=schedule.state_dict()), out / 'last.tmp')
            (out / 'last.tmp').replace(out / 'last.pt')
            t = time.time()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='style.npz')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', default='s1')
    p.add_argument('--seed', type=int, default=321)
    p.add_argument('--steps', type=int, default=24000)
    p.add_argument('--batch', type=int, default=96)
    p.add_argument('--hidden', type=int, default=320)
    p.add_argument('--layers', type=int, default=3)
    p.add_argument('--mix', type=int, default=16)
    p.add_argument('--enc', type=int, default=96)
    p.add_argument('--lr', type=float, default=.002)
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--log', type=int, default=100)
    p.add_argument('--eval', type=int, default=1000)
    p.add_argument('--self-p', type=float, default=.3)
    p.add_argument('--read', type=float, default=.3)
    p.add_argument('--writer', type=float, default=.08)
    p.add_argument('--resume', default='')
    p.add_argument('--adapt', action='store_true', help='augment letter proportions and perturb the pen history')
    p.add_argument('--restart', action='store_true')
    run(p.parse_args())
