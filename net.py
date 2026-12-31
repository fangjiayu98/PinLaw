"""Shared ordinal state and clock for the continuous and atomic parts of one law."""

import math

import torch
from torch import nn
from torch.nn import functional as F

import refresh
from stats import calendar, grid, shared_weight
from score import mixed_crps, interval
from copy import copy


def boundary(n, k, past):
    w = max(1, k // 4)
    if n == 1:
        return torch.zeros(k, w)
    v = torch.zeros(n * k, w, dtype=torch.double)
    v[(-w if past else 0) : (None if past else w)] = torch.eye(w, dtype=torch.double)
    v = v.reshape(n, k, w)
    v = v - v.mean(0, True)
    v = v - v.mean(1, True)
    u, r = torch.linalg.qr(v.flatten(0, 1), mode="reduced")
    return (u * r.diag().sign()).float()


def incidence(n):
    left, right = torch.triu_indices(n, n, 1)
    return (torch.eye(n)[left] - torch.eye(n)[right]).T.contiguous()


class PinLaw(nn.Module):
    def __init__(self, meta):
        super().__init__()
        cfg = meta["cfg"]
        self.l, self.h = cfg["L"], cfg["H"]
        k, a, b, _ = grid(cfg)
        self.p, self.a, self.b = k, a, b
        self.calendar = calendar(cfg)
        self.register_buffer("log_unit", meta["std"].float().log()[:, None])
        self.confidence = math.sqrt((self.l + self.h) / meta["training_rows"])
        self.identities = meta["identities"]
        self.register_buffer("equation_sign", torch.tensor([1.0, 1.0, -1.0]).view(1, 3, 1))
        for m, e in enumerate(self.identities):
            self.register_buffer("equation_" + str(m), torch.tensor([e["a"], e["b"], e["total"]]))
        self.take = meta["observation"]
        self.register_buffer("parents", meta["parents"])
        self.register_buffer("operator", meta["operator"])
        self.register_buffer("offset_obs", meta["offset_obs"])
        self.register_buffer("drift", meta["drift"])
        self.register_buffer("linear", meta["linear"])
        self.register_buffer("return_scale", meta["return_scale"])
        self.register_buffer("positive_chart", meta["positive_chart"])
        self.register_buffer("past_kernel", meta["past_kernel"])
        self.register_buffer("whiten", meta["whiten"])
        self.register_buffer("logdet", meta["logdet"])
        self.register_buffer("shrink", meta["shrink"])
        self.register_buffer("noise", meta["noise"])
        self.register_buffer("lead", torch.arange(1, self.h + 1).float())
        self.register_buffer("root_mask", meta["root_mask"])
        self.register_buffer("private", meta["private"])
        self.persistence = nn.Parameter(torch.zeros_like(meta["drift"]))
        self.slope = nn.Parameter(torch.zeros_like(meta["drift"]))
        self.smooth = nn.Parameter(torch.zeros_like(meta["drift"]))
        g = torch.tensor(meta.get("trust", [0.0] * cfg["C"]), dtype=torch.float64)

        self.register_buffer("g", g.float(), persistent=False)
        self.all_ord = bool((g == 0).all())
        self.register_buffer("tau", meta["tau"][:, None])
        self.register_buffer("profile", meta["profile"])
        self.register_buffer("past", boundary(a, k, True))
        self.register_buffer("future", boundary(b, k, False))
        self.register_buffer("slots", torch.arange(k))
        self.register_buffer("diag", torch.eye(cfg["C"]))
        self.register_buffer("base", torch.tensor([1.2, 1.0, 0.8]))
        self.register_buffer("fixed", meta["graph"])
        self.temp = nn.Parameter(torch.zeros(5, 3))
        self.nr = max(3, k // 2)
        self.w = max(1, k // 4)
        width = 128
        n_in = 2 * (a + k + self.w + 2)
        self.content = nn.Linear(n_in + self.nr + k + 4, width)
        self.gate = nn.Linear(n_in + k + 4, width)
        self.phase = nn.Parameter(torch.zeros(self.calendar, 2 * width))
        self.dropout = nn.Dropout(0.25)
        self.latent = nn.Linear(width, 2 * (b + k + self.w + 2))
        nn.init.normal_(self.latent.weight, std=0.012)
        nn.init.zeros_(self.latent.bias)
        # Distinguish the two factors even for an isolated variable.
        self.condition = nn.Parameter(torch.empty(2 * width))
        nn.init.normal_(self.condition, std=width**-0.5)
        # All fully observed calendar cycles before the origin. For a future
        # slot s, use each available occurrence of s modulo calendar.
        self.j = self.l // self.calendar
        lag = torch.arange(1, self.j + 1) * self.calendar
        step = torch.arange(b * k).view(b, 1, k) % self.calendar
        pointer = (self.l - lag[None, :, None]) + step
        assert pointer.min() >= 0 and pointer.max() < self.l
        self.register_buffer("pointer", pointer)
        # Ordered information enters the hidden affine transform.
        # Same predictor for every variable, graph role, and every series.
        self.route = nn.Parameter(torch.zeros(b * self.j, width + 1))
        self.clock = nn.Parameter(torch.zeros(b, width))
        self.ordered = nn.Parameter(torch.zeros(width, self.l))
        self.register_buffer("physical", meta["offset"][:, None])
        self.register_buffer("phase_log", meta["lp"])
        self.register_buffer("transport", meta["transport"])
        self.register_buffer("prior", meta["prior"])
        self.register_buffer("constant_weight", meta["constant_weight"])
        # Nonoverlapping size estimates using blocks right aligned at the origin.
        bins = (torch.arange(self.l) + (self.a * self.p - self.l)) // self.p
        block = F.one_hot(bins, num_classes=self.a).float()
        self.register_buffer("reduce", block / block.sum(0))
        self.register_buffer("expand_block", block.T.contiguous())
        self.register_buffer("timegrid", torch.arange(self.l))
        self.register_buffer("level_edges", incidence(b + 1))
        self.register_buffer("curve_edges", incidence(k))
        # Prequential phase support and measured motion, both by channel and lead.
        self.register_buffer("skill", meta["skill"])
        self.register_buffer("movement", meta["movement"])
        self.register_buffer("fixed_mix", torch.zeros_like(self.skill))
        self.register_buffer("gate0", meta["gate0"])
        self.max_phase = float(meta["max_phase"])
        self.dev = nn.Parameter(torch.zeros_like(self.skill))
        # Joint location and conditional log dispersion of the delivered law
        self.dispersion = nn.Parameter(torch.zeros(width, self.h))
        self.base_scale = nn.Parameter(torch.zeros_like(self.skill))
        self.register_buffer("neighbors", meta["neighbors"])
        self.register_buffer("phase_corr", meta["phase_corr"])
        self.register_buffer("state_corr", meta["state_corr"])
        refresh.attach(self, meta)
        self.init_events(meta)

    def pair_nll(self, err, p, q):
        # Forecast uncertainty as a precision budget. If independent
        # estimates have precisions q and 1-q, their contributions to
        # the variance of the consensus are also exactly q and 1-q.
        # Realize this identity in the normal scores of Laplace margins.
        e = err / p
        z = (-torch.special.ndtri(0.5 * (-e.abs().clamp_max(40.0)).exp())) * e.sign()
        a = z.flatten(1)[:, None]
        b = z.flatten(1)[:, self.neighbors]
        v = q.flatten(1)[:, None].clamp(1.0e-7, 1.0 - 1.0e-7)
        u = q.flatten(1)[:, self.neighbors].clamp(1.0e-7, 1.0 - 1.0e-7)
        r = (v * u).sqrt() * self.phase_corr + ((1.0 - v) * (1.0 - u)).sqrt() * self.state_corr
        var = 1.0 - r.square()
        # Undirected, per endpoint negative log copula density.
        relation = (
            0.25 * (var.log() + (r.square() * (a.square() + b.square()) - 2.0 * r * a * b) / var).mean()
        )

        # A single new observation shifts a conditional median by the
        # inverse normal-to-Laplace map of its propagated normal score.
        # Both directions are evaluated. No observations enter prediction.
        def after(displacement, scale, score):
            shift = -score.sign() * torch.log(
                torch.erfc(score.abs() * (1.0 / math.sqrt(2.0))).clamp_min(1.0e-32)
            )
            return (displacement - scale * shift).abs().mean()

        d = err.flatten(1)
        s = p.flatten(1)
        revision = 0.5 * (
            after(d[:, None], s[:, None], r * b)
            + after(d[:, self.neighbors], s[:, self.neighbors], r * a)
        )
        return relation + revision

    def pad(self, z, past):
        pad = (self.a if past else self.b) * self.p - z.size(-1)
        if not pad:
            return z
        count = self.p - pad
        partial = z[..., :count] if past else z[..., -count:]
        fill = partial.mean(-1, True).expand(*z.shape[:-1], pad)
        return torch.cat((fill, z) if past else (z, fill), -1)

    def scale_weight(self, observation):
        return shared_weight(observation, self.calendar, self.prior)

    def persistent_history(self, x):
        # Only completed excursions can be downweighted. Endpoints and all
        # monotone segments, including one-way jumps, pass through unchanged.
        left, mid, right = x[..., :-2], x[..., 1:-1], x[..., 2:]
        interval = torch.maximum(
            torch.minimum(left, right), torch.minimum(mid, torch.maximum(left, right))
        )
        impulse = (mid - interval).square()
        steps = x.diff(dim=-1).square()
        surrounding = (steps.sum(-1, True) - steps[..., :-1] - steps[..., 1:]).clamp_min(0.0)
        p = impulse / (impulse + surrounding).clamp_min(1.0e-12)
        return torch.cat((x[..., :1], (1.0 - p) * mid + p * interval, x[..., -1:]), dim=-1)

    def chart(self, x, t):
        x = self.persistent_history(x)
        idx = (t[:, None] + self.timegrid) % self.calendar
        base = self.phase_log.T[idx].transpose(1, 2)
        actual = x + self.physical
        observation = 0.5 * torch.log(actual.square() + (0.2 * self.tau).square())
        relative = (observation - base) @ self.reduce
        log_size = self.transport @ relative
        weight = self.scale_weight(observation)
        size = (weight * log_size).exp()
        # The latest observable size remains the reference throughout the horizon.
        return actual / (size @ self.expand_block) - self.physical, size[..., -1:]

    def context(self, x):
        mu = x.mean(-1, True)
        sd = ((x - mu).square().mean(-1, True) + (0.2 * self.tau).square()).sqrt()
        z = (x - mu) / sd
        diff = z.diff(dim=-1)
        w = self.fixed.expand(len(x), -1, -1)
        avg = (w + self.diag) / (1.0 + w.sum(-1, True))
        days = self.pad(z, True).unflatten(-1, (self.a, self.p))
        energy = days.mean(-2).square().mean(-1, True)
        flat = energy == 0
        smooth = energy.masked_fill(flat, 1.0).sqrt().masked_fill(flat, 0.0)
        rough = diff.abs().mean(-1, True)
        stat = torch.cat((torch.ones_like(sd), smooth, rough, avg @ smooth, avg @ rough), -1)
        return mu, sd, z, stat, w

    def temperature(self, stat, fixed=False):
        if fixed:
            return self.base.expand(*stat.shape[:-1], 3)
        return self.base * torch.exp(math.log(2.0) * torch.tanh(stat @ self.temp))

    @staticmethod
    def root(logit):
        return F.log_softmax(logit, -1) * 0.5

    def stretch(self, n):
        # At a flat window, this makes the two signed Hellinger pullbacks
        # equally sensitive to a unit common displacement or any unit contrast.
        return math.sqrt(n + 1.0)

    def cycle_root(self, logits):
        """Half log mass, first choosing group vs anchor, then a conditional cycle."""
        branch = logits[..., :-1]
        r = branch.mean(-1, True) - logits[..., -1:] + math.log(branch.shape[-1])
        return torch.cat((self.root(branch) + 0.5 * F.logsigmoid(r), 0.5 * F.logsigmoid(-r)), -1)

    def lift_level(self, means):
        # A signed group-vs-anchor logit is log(n) +/- stretch * mean / T.
        moved = means + (self.stretch(means.shape[-1]) - 1.0) * means.mean(-1, True)
        return torch.cat((moved, torch.zeros_like(means[..., :1])), -1)

    def level_readout(self, logq, t):
        # Half log odds of the branch vs anchor carry the common displacement.
        # Centering the conditional log odds recovers the between-cycle contrasts.
        b = logq[..., :-1]
        group = 0.5 * torch.logsumexp(2.0 * b, -1)
        r = group - logq[..., -1]
        offset = (r[..., 0:1] - r[..., 1:2]) / self.stretch(b.size(-1))
        diff = b[..., 0, :] - b[..., 1, :]
        return t * (offset + diff - diff.mean(-1, True))

    def encode(self, z, scale, past):
        n = self.a if past else self.b
        z = self.pad(z, past)
        grid = z.unflatten(-1, (n, self.p))
        zero = torch.zeros_like(z[..., :1])
        t = self.lift_level(grid.mean(-1))
        curve = grid - grid.mean(-1, True)
        nearby = torch.cat((z @ (self.past if past else self.future), zero), -1)
        encoded = []
        for j, q in enumerate((t, curve, nearby)):
            norm = scale[..., j : j + 1]
            if j == 1:
                norm = norm.unsqueeze(-2)
            v = q / norm
            pair = torch.stack((v, -v), -2)
            y = (self.cycle_root(pair) if j == 0 else self.root(pair)).exp()
            if j == 1 and past:
                y = F.normalize(y.mean(-3), dim=-1)
            encoded.append(y.flatten(-2))
        return tuple(encoded)

    def interaction(self, z, scale, w, hidden):
        # N C D J K. No forecast values are used. The slot-specific historical
        # graph is computed on entire phase-aligned paths before averaging.
        v = z[..., self.pointer]
        v = (v - v.mean(-1, True)) / scale[..., 1:2, None, None]
        local = self.root(torch.stack((v, -v), -2)).exp().flatten(-2)
        roots = self.joint_roots((local.permute(0, 2, 3, 1, 4),), w[:, None, None])[0]
        basis = roots.permute(0, 3, 4, 1, 2, 5) * math.sqrt(2 * self.p) - 1.0
        routing = F.linear(hidden, self.route[:, :-1], self.route[:, -1]).unflatten(
            -1, (self.b, self.j)
        )
        # Shared phase basis from the original latent map. Each block can
        # also rotate emphasis among its hidden coordinates, including when
        # there is little or no historical recurrence.
        j = 2 * (self.b + 1)
        shared = self.latent.weight[j : j + 2 * self.p]
        score = F.linear(hidden.unsqueeze(-2) * self.clock, shared)
        score = score + (routing.unsqueeze(-1) * basis).sum(-2) / math.sqrt(self.j)
        return score.unflatten(-1, (2, self.p)).transpose(-3, -2)

    def paths(self, scores, scale, inter):
        # Each relation generates its own whole path. The signed shared template
        # is modulated at each future block by ordered time and graph evidence.
        a, c, e = scores.split([2 * (self.b + 1), 2 * self.p, 2 * (self.w + 1)], -1)
        level = self.level_readout(
            self.cycle_root(a.unflatten(-1, (2, self.b + 1))), scale[:, :, None, 0:1]
        )
        raw = c.unflatten(-1, (2, self.p)).unsqueeze(-2) + inter
        wave = 0.5 * (raw[..., 0, :, :] - raw[..., 1, :, :]) * scale[..., None, 1:2, None]
        wave = (wave - wave.mean(-1, True)).flatten(-2)
        # Disjoint coordinate subspaces. The boundary has exactly one owner.
        if self.b > 1:
            edge = e.unflatten(-1, (2, self.w + 1))
            z = 0.5 * (edge[..., 0, :] - edge[..., 1, :]) * scale[:, :, None, 2:3]
            edge_values = (z[..., :-1] - z[..., -1:]) @ self.future.T
            wave = wave - (wave @ self.future) @ self.future.T + edge_values
        return (level.unsqueeze(-1) + wave.unflatten(-1, (self.b, self.p))).flatten(-2)[..., : self.h]

    def contrasts(self, z, scale):
        # z has shape [N,C,role,H]; the truth has just one role.
        grid = self.pad(z, False).unflatten(-1, (self.b, self.p))
        center = grid.mean(-1)
        a = F.pad(center, (0, 1)) @ self.level_edges
        b = grid @ self.curve_edges
        return a / scale[:, :, None, 0:1], b / scale[:, :, None, 1:2, None]

    def embed(self, z, scale):
        return tuple(torch.tanh(0.5 * v.squeeze(2)) for v in self.contrasts(z.unsqueeze(2), scale))

    @staticmethod
    def mix(logits):
        # Stable exact logit of the arithmetic mean of the two Bernoulli laws.
        u, v = logits.unbind(2)
        mean = 0.5 * (u + v)
        dev = 0.5 * (u - v)
        offset = torch.logaddexp(dev, -dev) - math.log(2.0)
        return torch.logaddexp(mean, offset) - torch.logaddexp(-mean, offset)

    def read(self, logodds, scale):
        # Least-squares potential of a complete oriented comparison graph.
        a, b = logodds
        m = (a @ self.level_edges.T) / (self.b + 1)
        m = (m[..., :-1] - m[..., -1:]) * scale[..., 0:1]
        c = (b @ self.curve_edges.T) * (scale[..., 1:2, None] / self.p)
        return (m.unsqueeze(-1) + c).flatten(-2)[..., : self.h]

    @staticmethod
    def allocation(unit, graph):
        # A neutral source contributes one pseudocount on either side.
        dims = [p.shape[-1] // 2 for p in unit]
        mass = torch.cat([p.unflatten(-1, (2, d)).square() * d for p, d in zip(unit, dims)], -1)
        left, right = (graph @ mass.flatten(-2)).chunk(2, -1)
        pair = torch.stack((1.0 + left, 1.0 + right), -2)
        return torch.sqrt(pair / pair.sum(-2, True))

    def joint_roots(self, unit, graph):
        # [B,C,relation=2,positive/negative x position]. The first slice
        # uses agreeing signs, the second opposite signs for a neighbor.
        q = self.allocation(unit, graph)
        s, t = q.unbind(-2)
        dims = [p.size(-1) // 2 for p in unit]
        return tuple(
            p.unsqueeze(-2) * torch.stack((torch.cat((a, b), -1), torch.cat((b, a), -1)), -2)
            for p, a, b in zip(unit, s.split(dims, -1), t.split(dims, -1))
        )

    def state_law(self, x, t, mask=None):
        k = self.p
        aligned, size = self.chart(x, t)
        mu, sd, z, features, w = self.context(aligned)
        scale = self.temperature(features)
        unit = self.encode(z, scale, True)
        roots = self.joint_roots(unit, w)
        code = torch.cat([e * math.sqrt(e.size(-1)) - 1.0 for e in roots], -1)
        slot = (t + self.l) % self.calendar
        prof = self.profile.T[(slot[:, None] + self.slots) % self.calendar].transpose(1, 2)
        pos = self.phase[slot].unsqueeze(1).unsqueeze(2)
        strength = w.sum(-1, True)
        identity = ((1.0 + strength) / (2.0 + strength)).unsqueeze(-1) * self.condition
        pos, logit = (pos + torch.cat((identity, -identity), 2)).chunk(2, -1)
        tail = z[..., -self.nr :]
        stats = torch.cat(
            (
                torch.log(sd / self.tau),
                z.diff(dim=-1).abs().mean(-1, True),
                (z[..., -k:] * prof).mean(-1, True),
                prof.square().mean(-1, True),
            ),
            dim=-1,
        )
        common = torch.cat((code, torch.cat((prof, stats), -1).unsqueeze(2).expand(-1, -1, 2, -1)), -1)
        local = torch.cat((common, tail.unsqueeze(2).expand(-1, -1, 2, -1)), -1)
        h = self.content(local) + pos
        time = F.linear(z / math.sqrt(self.a), self.ordered).unsqueeze(2)
        gates = self.gate(common) + logit
        if mask is None:
            mask = self.dropout(torch.ones_like(h[:, :, 0].contiguous())).unsqueeze(2)
        gain = (2.0 * torch.sigmoid(gates)) * mask
        # Full chronology always enters the conditional trajectory. The level
        # and offset priors use compact history in proportion to joint trust.
        scores = self.latent((h + (1.0 - self.g[None, :, None, None]) * time) * gain)
        score = self.interaction(z, scale, w, (h + time) * gain)
        paths = self.paths(scores, scale, score)
        logodds = tuple(map(self.mix, self.contrasts(paths, scale)))
        value = self.read(logodds, scale)
        center = (mu + self.physical) * size - self.physical
        width = sd * size
        # Conditional phase path in the coordinates of the physical signal.
        cycles = center + width * value
        # Current latent level after causal removal of short, completed
        # excursions. Trainable damping in increment space. The long-run
        # anchor is supported in proportion to independent root covariation.
        inp = self.persistent_history(x)
        step = inp[..., -1:] - inp[..., -2:-1]
        impulse = step.square() / inp.diff(dim=-1).square().sum(-1, True).clamp_min(1.0e-10)
        # State uncertainty limits the precision of a learned adjustment.
        temp = self.confidence
        gain = (self.smooth * temp).exp()
        memory = self.shrink * (self.persistence * temp).exp()
        # Compound one-step conditional arithmetic growth in physical units.
        # Smoothly scaled returns allow finite coefficients at physical zero.
        # Project future innovations onto observed, centered increments.
        # Remove the one-step observation correction in proportion to the
        # correlated component to avoid counting that reversal twice.
        origin = inp[..., -1:] - step * (
            impulse + (1.0 - impulse) * self.noise * gain * (1.0 - self.private)
        )
        speed = (self.slope * temp).exp() * self.drift
        phys = inp + self.physical
        level = phys[..., :-1]
        ret = phys.diff(dim=-1) * level / (level.square() + self.return_scale)
        # A relative return is not a valid coordinate through zero.
        # Apply the same memory law to additive increments in that case.
        ret = torch.where(self.positive_chart, ret, inp.diff(dim=-1))
        law = torch.einsum("bci,chi->bch", ret - self.drift, self.past_kernel)
        # Profile out the unknown scalar variance of increments in each
        # window. Compare the fractional and white laws using exactly the
        # history available at prediction. Both share the same drift.
        observed = ret - self.drift
        white_var = observed.square().mean(-1, True)
        whitened = torch.einsum("bci,cji->bcj", observed, self.whiten)
        frac_var = whitened.square().mean(-1, True)
        llr = -0.5 * (
            self.logdet + (self.l - 1) * ((frac_var + 1.0e-12).log() - (white_var + 1.0e-12).log())
        )
        prob = llr.sigmoid()
        law = prob * law
        forward = (speed * self.lead + law).clamp(-3, 3).expm1()
        motion = torch.where(
            self.positive_chart, (origin + self.physical) * forward, speed * self.lead + law
        )
        # Limit the movement to the scale seen at this lead. In particular
        # a one-step relative change is not a sustained exponential trend.
        motion = self.movement * torch.tanh(motion / self.movement)
        # Centering and shape are estimated on the same observed support.
        # An observed cycle can update the local reference in proportion
        # to its support. The complement keeps the long-run reference of
        # the training process, which is zero in the training chart.
        reference = inp.mean(-1, True)
        reference = reference * self.max_phase
        loc = origin + memory * (reference - origin) + self.private * motion

        # Adaptive forecast distribution per lead, not a dataset scalar.
        token = (h + time).mean(2) / math.sqrt(h.shape[-1])
        # Laplace scale uses motion at each lead as the unit; the context
        # adjusts the uncertainty, independently of the projected location.
        raw_spread = token @ self.dispersion + self.base_scale
        conditional_scale = self.movement * (raw_spread.clamp(-5.0, 5.0)).exp()
        # Only one uncertainty field: its log scale both defines the
        # predictive law and tempers the prior odds. Use the historical
        # width relative to a typical window as the competing risk scale.
        log_local = (width / self.tau).clamp_min(1.0e-6).log()
        gate = self.gate0 + self.dev + 2.0 * (log_local - raw_spread.clamp(-5.0, 5.0))
        # Distinguish the amount of repeatable evidence from the utility
        # of following it on this specific channel, origin, and lead.
        # With strong evidence this leaves learned probabilities unchanged.
        # Fixed and law share the same budget; fixed_mix is measured after it.
        q = gate.sigmoid()
        q = q * self.max_phase
        source = q * cycles + (1.0 - q) * loc
        refresh.forecast(self, source, x, token, conditional_scale, inp)
        return loc, logodds, center, width, features, conditional_scale, q, token

    def init_events(self, meta):
        self.k = 32
        self.c = meta["cfg"]["C"]
        self.register_buffer("typical", meta["typical"].T.contiguous())
        self.register_buffer("spread", meta["spread"].T.contiguous())
        self.register_buffer("grid_time", torch.arange(self.l + self.h))
        self.event_id = nn.Parameter(0.12 * torch.randn(self.c, 16))
        self.event_code = nn.Sequential(
            nn.Linear(2 * self.l + 16 + 22 + 4, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU()
        )
        self.votes = nn.Sequential(nn.Linear(128 + self.l, 128), nn.SiLU(), nn.Linear(128, self.k + 1))
        self.register_buffer("prevalence", torch.full((self.k,), 1.0 / self.k))
        self.event_path = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, self.h * self.k))
        self.event_axis = nn.Linear(128, self.h)
        self.event_trust = nn.Linear(128, self.h)
        self.from_state = nn.Linear(128, 128, bias=False)
        # A single latent event for the complete multivariate horizon.

        self.replication = meta["period_power"] * meta["training_rows"] / self.l

    def panel(self, ci):
        """Share parameters and gather a stochastic induced subgraph for a training batch."""
        if ci is None:
            return self
        assert not self.take and not self.identities
        v = copy(self)
        for key in (
            "g",
            "drift",
            "return_scale",
            "positive_chart",
            "past_kernel",
            "whiten",
            "logdet",
            "shrink",
            "noise",
            "private",
            "persistence",
            "slope",
            "smooth",
            "tau",
            "profile",
            "physical",
            "phase_log",
            "movement",
            "gate0",
            "dev",
            "base_scale",
            "clock_scale",
            "clock_prior",
            "clock_ref",
        ):
            v.__dict__[key] = getattr(self, key).index_select(0, ci)
        for key in ("diag", "fixed", "transport"):
            v.__dict__[key] = getattr(self, key).index_select(0, ci).index_select(1, ci)
        for key in ("clock_limits", "clock_enabled"):
            v.__dict__[key] = getattr(self, key).index_select(1, ci)
        # Keep the three temporal copula edges if their spatial partners are absent.
        for key in ("phase_corr", "state_corr"):
            v.__dict__[key] = (
                getattr(self, key)[:3].reshape(3, self.c, self.h).index_select(1, ci).flatten(1)
            )
        v.__dict__["neighbors"] = self.neighbors[:3, : len(ci) * self.h]
        return v

    def event_context(self, x, t, phase, ci):
        # Every sensor contributes evidence before output channel sampling.
        # The timestamp at the historical origin is known. Advance the
        # contextual clock, preserving the protocol clock in the state law.
        time = (t[:, None] + self.grid_time) % self.typical.shape[1]
        mu = self.typical.T[time].transpose(1, 2)
        sigma = self.spread.T[time].transpose(1, 2)
        past = mu[..., : self.l]
        raw = self.persistent_history(x)
        local = (raw - past) / sigma[..., : self.l]
        center = local.mean(-1, True)
        width = ((local - center).square().mean(-1, True) + 0.25).sqrt()
        m = raw.mean(-1, True)
        s = ((raw - m).square().mean(-1, True) + (0.2 * self.tau).square()).sqrt()
        u = torch.cat(
            [
                (local - center) / width,
                (raw - m) / s,
                self.event_id[None].expand(len(x), -1, -1),
                phase[:, None].expand(-1, self.c, -1),
                center.asinh(),
                width.log(),
                m.asinh(),
                (s / self.tau).log(),
            ],
            -1,
        )
        feat = self.event_code(u)
        logits, r = self.votes(torch.cat([feat, x], -1)).split([self.k, 1], -1)
        # A latent event is supported by an unknown pair of *different*
        # sensors. Marginalize the pair instead of multiplying correlated
        # votes. pi is the learned prevalence under independent causes.
        # Estimate the marginal from all assignments, not an independent
        # free parameter. This also calibrates the denominator if several
        # sensors always put most of their mass on the same hypothesis.
        p = logits.softmax(-1)
        if self.training:
            pi = p.mean((0, 1))
            with torch.no_grad():
                self.prevalence.lerp_(pi.detach(), 0.1)
        else:
            pi = self.prevalence
        pi = (pi + 1.0 / (self.k * 128.0)) / (1.0 + 1.0 / 128.0)
        participation = r.sigmoid()
        u = torch.lerp(pi, p, participation)
        # For pair i != j, weight of cause k versus independence is
        # u[i,k]*u[j,k]/pi[k]. Average once over ordered pairs in O(CK).
        others = (u.sum(1, True) - u) / (self.c - 1)
        pair = (u * others).mean(1, True) / pi.clamp_min(1.0e-12)
        evidence = pair.sum(-1, True).clamp_min(1.0e-10)
        common = pair / evidence
        proof = evidence.log()
        posterior = torch.lerp(p, common, participation)

        def query(a):
            return a if ci is None else a.index_select(1, ci)

        return (
            query(feat),
            query(posterior),
            proof,
            query(center),
            query(width),
            query(past.mean(-1, True)),
            query(mu[..., self.l :]),
            query(sigma[..., self.l :]),
        )

    def actions(self, ctx, token, loc, x, law):
        feat, posterior, proof, center, width, ref, mc, sc = ctx
        # Both parts share the estimated physical state, ordered time encoder
        # and pinning intervals. One output is the expectation under this law.
        h = feat + self.from_state(token)
        # Finite empirical prior odds (one pseudo-observation per side).
        # Log evidence has unrestricted real support. A KL cost discourages
        # confident reallocations from overlapping near-duplicate windows.
        base = 2.0 * math.log1p(self.replication) - math.log(self.l)
        delta = proof
        odds = base + delta
        mix = odds.sigmoid().expand_as(loc)
        self.information = (mix * delta - F.softplus(odds) + math.log1p(math.exp(base))).mean()
        activation = self.max_phase * (self.gate0 + self.event_trust(h)).sigmoid()
        axis = ref + (1.0 + self.event_axis(h).tanh()) * (mc - ref) + sc * center
        size = (sc * width).unsqueeze(-1)
        radius = math.sqrt(2.0 * math.log(self.k))
        z = self.event_path(h).unflatten(-1, (self.h, self.k))
        path = axis.unsqueeze(-1) + size * radius * torch.tanh(z / radius)
        path = torch.lerp(loc.unsqueeze(-1), path, activation.unsqueeze(-1))
        # Same monotone observation map as for the non-atomic distribution.
        b = law["b"]
        a, w = law["a"], law["w"]
        total = law["total"].unsqueeze(-1)
        shifts = torch.cat((-total, 2.0 * (w @ self.prefix_matrix + w) - total), -1)
        left = a.unsqueeze(-2) + b.unsqueeze(-1) * shifts[..., :-1]
        ix = torch.searchsorted(left.contiguous(), path.contiguous(), right=True)
        floors = torch.cat((torch.full_like(a[..., :1], -torch.inf), a), -1)
        event = torch.maximum(
            path - b.unsqueeze(-1) * interval(shifts, ix),
            floors.unsqueeze(-2).expand(-1, -1, self.h, -1).gather(-1, ix),
        )
        lo, hi = self.clock_limits.unbind(0)
        d, u = self.clock_enabled.unbind(0)
        lo = torch.where((x.amin(-1, True) >= lo) & (d > 0), lo, -torch.inf)
        hi = torch.where((x.amax(-1, True) <= hi) & (u > 0), hi, torch.inf)
        bd = event.clamp(min=lo.unsqueeze(-1), max=hi.unsqueeze(-1))
        obs = event - torch.expm1(-total) * (bd - event)
        prob = posterior.unsqueeze(-2)
        bulk = refresh.observed_mean(self, law, x)
        atomic = (obs * prob).sum(-1)
        return torch.lerp(bulk, atomic, mix), event, prob, mix, bulk, atomic, odds

    def forward(self, x, t, phase, truth=None, ci=None):
        ctx = self.event_context(x, t, phase, ci)
        v = self.panel(ci)
        if ci is not None:
            x = x.index_select(1, ci)
        loc, relations, m, s, f, sigma, q, token = v.state_law(x, t)
        law = v.dist
        raw, atoms, prob, mix, bulk, atomic, odds = v.actions(ctx, token, loc, x, law)
        out = observe(v, x, raw, s)
        if truth is None:
            return out, mix, observe(v, x, bulk, s), observe(v, x, atomic, s)
        # Score the mapped law before the deterministic measurement equations.
        score = mixed_crps(law, atoms, prob, mix, truth)
        crps = (score / v.movement.clamp_min(1.0e-5)).mean()
        err = out - truth
        mse, mae = err.square().mean(), err.abs().mean()
        # Total squared risk = loss of the conditional mean plus
        # between-regime variance. Measure disagreement in latent units
        # before any nonlinear observation equations. Final MSE/MAE still
        # supervise the delivered, post-observation forecast.
        uncertainty = (mix * (1.0 - mix) * (bulk - atomic).square()).mean()
        numeric = 0.5 * (mse + mae + uncertainty)
        actual = v.contrasts(((truth - m) / s).unsqueeze(2), v.temperature(f))
        pair = 0.5 * sum(F.softplus(-a * b.squeeze(2).sign()).mean() for a, b in zip(relations, actual))
        dev = law["m"] - truth
        nll = (dev.abs() / sigma + sigma.log()).mean() + v.pair_nll(dev, sigma, q)
        target = (-abs(truth - x[..., -1:]) / v.clock_scale).exp()
        loss = (
            numeric + crps + 0.5 * (nll + v.information) + pair + (v.survival - target).square().mean()
        )
        return loss, torch.stack((loss, mse, mae, crps, mix.mean())).detach()


def observe(model, x, raw, width):
    if not model.identities and not model.take:
        return raw
    path = torch.cat((x, raw), -1).index_select(1, model.parents)
    out = torch.einsum("bci,chi->bch", path, model.operator) + model.offset_obs
    if not model.identities:
        return out
    cols = list(out.unbind(1))
    for j, rel in enumerate(model.identities):
        eq = getattr(model, "equation_" + str(j))
        floor = 0.2 * model.tau[eq]
        u = F.softplus((out[:, eq] + model.physical[eq]) / floor) * floor + 1.0e-6
        lv = u.log() + model.log_unit[eq]
        gap = (model.equation_sign * lv).sum(1, True) - rel["log_factor"]
        var = (width[:, eq] / (u + floor)).square()
        adj = lv - gap * model.equation_sign * var / var.sum(1, True).clamp_min(1e-12)
        xeq = (adj - model.log_unit[eq]).exp() - model.physical[eq]
        for k, key in enumerate(("a", "b", "total")):
            cols[rel[key]] = xeq[:, k]
    return torch.stack(cols, 1)
