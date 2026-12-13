"""A text-aligned pen decoder, conditioned on a line of the same writer.

The reference and target share a writer, but need not share any words. All
lengths except in-stroke offsets are in x-heights (positive y down).
"""
import torch
from torch import nn
from torch.nn import functional as F


def take(x, i):
    return x.gather(1, i[..., None].expand(-1, -1, x.size(-1)))


def previous(x):
    return F.pad(x[:, :-1], (0, 0, 1, 0))


def following(x):
    return F.pad(x[:, 1:], (0, 0, 0, 1))


def reference_features(ink, valid):
    xy, pen = ink[..., :2], ink[..., 2:3]
    move = (xy - previous(xy)) * (5. - 4. * pen)
    move[:, 0] = 0
    move = move.clamp(-5, 5)
    z = torch.cat([move, pen], -1) * valid[..., None]
    return torch.cat([z, following(z), xy[..., 1:2], valid[..., None]], -1) * valid[..., None]


def scatter_mean(x, labels, mask, count=24):
    # B x text x time; no Python loop over points
    a = torch.arange(count, device=x.device)[None, :, None] == labels[:, None, :]
    a = (a & mask[:, None, :]).to(x.dtype)
    n = a.sum(2, keepdim=True)
    return torch.bmm(a, x).float() / n.float().clamp(min=1), n.float()


def targets(ink, order, valid):
    """Insert a third action between characters. A lift predicts a landing
    relative to the rightmost ink and the baseline. A stroke predicts a delta.
    The decoder sees only the previous move and the requested text."""
    xy, pen = ink[..., :2], ink[..., 2:3]
    diff = xy - previous(xy)
    diff[:, 0] = 0
    edge = xy[..., 0:1].cummax(1).values
    rel = xy[..., 0:1] - edge
    x = torch.cat([diff * (5. - 4. * pen), pen, rel, xy[..., 1:2]], dim=-1)
    x = F.pad(x.clamp(-5, 5), (0, 0, 1, 0))
    idx, stop = order[..., 0], order[..., 1].bool()
    token = take(ink[..., 3:4], idx).squeeze(-1).long()
    prev = take(x, idx + stop.long())
    start_idx = torch.arange(token.size(1), device=ink.device)[None, :].expand_as(token)
    is_first = F.pad(stop[:, :-1], (1, 0), value=True)
    length = start_idx - (start_idx * is_first).cummax(1).values
    first = take(F.pad(edge, (0, 0, 1, 0)), (idx - length + stop.long()).clamp(min=0))
    advance = (take(F.pad(edge, (0, 0, 1, 0)), idx + stop.long()) - first).clamp(0, 6)
    prev = torch.cat([prev, is_first.unsqueeze(2), length.unsqueeze(2) / 20., advance], 2)
    # The first x coordinate is arbitrary. The sampler also starts a new line at x=0.
    landing = torch.cat([xy[..., :1] - previous(edge), xy[..., 1:2]], 2)
    landing[:, 0, 0] = 0
    y = take(torch.where(pen.bool(), landing, 5. * diff), idx)
    action = torch.where(stop, 2, take(pen, idx).squeeze(-1).long())
    return prev, token, action, y, valid


class StylePen(nn.Module):
    def __init__(self, vocab, writers=158, hidden=320, enc=96, mix=16, nlayers=3):
        super().__init__()
        self.params = dict(vocab=vocab, writers=writers, hidden=hidden, enc=enc, mix=mix, nlayers=nlayers)
        self.mix = mix
        self.embedding = nn.Embedding(len(vocab) + 1, 48, padding_idx=0)
        self.reader = nn.LSTM(8, enc, 2, bidirectional=True, batch_first=True)
        self.recognize = nn.Linear(2 * enc, len(vocab) + 2)
        self.letter = nn.Linear(2 * enc + 48 + 1, 80)
        self.style = nn.Linear(2 * enc + 80 + 5, 80)
        self.identify = nn.Linear(80, writers)
        self.context = nn.Linear(3 * 48 + 2, 96)
        self.pen = nn.LSTM(8 + 96 + 80 + 80 + 8, hidden, nlayers, batch_first=True)
        self.out = nn.Linear(hidden, 3 + 2 * mix * 6)
        with torch.no_grad():
            # Both mixture heads have their own means, covariance and weights.
            bias = self.out.bias[3:].view(2, 6, mix)
            bias[:, 3:5] = -1.
            bias[0, 3:5] = -1.5

    def encode(self, ref, chars, valid):
        x = reference_features(ref, valid)
        h, _ = self.reader(x)
        logits = self.recognize(h).float()
        labels = ref[..., 3].long()
        pooled, n = scatter_mean(h, labels, valid)
        m = (n > 0).float()
        letter = torch.tanh(self.letter(torch.cat([pooled, self.embedding(chars[..., 0]), n / 20], 2))).float()
        count = m.sum(1).clamp_min(1.)
        length = valid.sum(1, keepdim=True).clamp_min(1.)
        mask = valid[..., None]
        xy = ref[..., :2]
        width = (xy[..., 0] * valid).amax(1, keepdim=True)
        stats = torch.cat([length / 20, (ref[..., 2:3] * mask).sum(1), width,
                           (xy[..., 1:2] * mask).sum(1) * .05,
                           (xy[..., 1:2].square() * mask).sum(1) * .05], 1) / count
        summary = torch.cat([(h.float() * mask).sum(1) / length,
                             (letter * m).sum(1) / count, stats], -1)
        style = torch.tanh(self.style(summary)).float()
        return style, letter, logits

    def condition(self, src, dest, style, letter):
        # Retrieve the individual character code when that shape was observed.
        match = (dest[:, :, 0, None] == src[:, None, :, 0]) & (src[:, None, :, 0] > 0)
        prob = match.float()
        prob = prob / prob.sum(-1, keepdim=True).clamp(min=1.)
        local = torch.bmm(prob, letter).float()
        has = match.any(-1, keepdim=True)
        if self.training:
            has = has & (torch.rand_like(has.float()) > .10)
            style = style + torch.randn_like(style) * .035
            local = local + torch.randn_like(local) * .035
        emb = self.embedding(dest[..., 0])
        flags = dest[..., 1:2].float()
        text = torch.cat([previous(emb), emb, following(emb), flags, following(flags)], 2)
        context = torch.tanh(self.context(text)).float()
        return torch.cat([context, style[:, None].expand_as(local), local * has,
                          has.float().expand(-1, -1, 8)], -1)

    def forward(self, ref, src, refmask, seq, dest, order, valid, writer, adapt=False):
        style, letter, scores = self.encode(ref, src, refmask)
        cond = self.condition(src, dest, style, letter)
        x, token, action, target, mask = targets(seq, order, valid)
        if adapt:
            # A sampled step is not an exact resample of the ground-truth curve.
            # Corrupt the history, keeping the next action and coordinates intact.
            scale = torch.rand((x.size(0), 1, 1), device=x.device).square()
            noise = torch.randn_like(x) * scale
            x[..., :2] += noise[..., :2] * .065
            x[..., 3:5] += noise[..., 3:5] * .085
            x[..., 7:] += noise[..., 7:] * .075
        y, _ = self.pen(torch.cat([x, take(cond, token)], -1))
        pred = self.out(y).float()
        action_loss = F.cross_entropy(pred[..., :3].transpose(1, 2), action, reduction='none')
        z = pred[..., 3:].reshape(*action.shape, 2, 6, self.mix)
        z = torch.where((action == 1)[..., None, None], z[:, :, 1], z[:, :, 0])
        pi, x0, y0, sx, sy, rho = z.unbind(-2)
        sx = sx.clamp(-5.5, 4.)
        sy = sy.clamp(-5.5, 4.)
        rho = .995 * rho.tanh()
        dx = (target[..., 0:1] - x0) * (-sx).exp()
        dy = (target[..., 1:2] - y0) * (-sy).exp()
        v = 1. - rho.square()
        g = -.5 * ((dx.square() + dy.square() - 2 * rho * dx * dy) / v + v.log()) - sx - sy - 1.837877066
        xy_loss = -torch.logsumexp(F.log_softmax(pi, -1) + g, -1)
        xy_loss = (xy_loss * (action != 2) * mask).sum() / mask.sum()
        act_loss = (action_loss * mask).sum() / mask.sum()
        idx = ref[..., 3].long()
        cid = src[..., 0].gather(1, idx)
        label_loss = F.cross_entropy(scores[..., :-1].transpose(1, 2), cid, reduction='none')
        end = F.pad(idx[:, 1:] != idx[:, :-1], (0, 1), value=True)
        edge_loss = F.binary_cross_entropy_with_logits(scores[..., -1], end.float(), reduction='none')
        read_loss = ((label_loss + edge_loss) * refmask).sum() / refmask.sum()
        wlogits = self.identify(style).float()
        wloss = F.cross_entropy(wlogits, writer.clamp_min(0))
        acc = ((scores[..., :-1].argmax(2) == cid) * refmask).sum() / refmask.sum()
        wacc = (wlogits.argmax(1) == writer).float().mean()
        return torch.stack([xy_loss, act_loss, read_loss, wloss, acc, wacc])
