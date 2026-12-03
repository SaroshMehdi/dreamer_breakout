import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * torch.expm1(torch.abs(x))


class RmsNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-8)
        return x / rms * self.scale


def block(inDim, outDim):
    return nn.Sequential(nn.Linear(inDim, outDim), RmsNorm(outDim), nn.SiLU())


class Mlp(nn.Module):
    def __init__(self, inDim, hidden, outDim, layers=2, zeroOut=False):
        super().__init__()
        dims = [inDim] + [hidden] * layers
        self.body = nn.Sequential(*[block(dims[i], dims[i + 1]) for i in range(layers)])
        self.out = nn.Linear(hidden, outDim)
        if zeroOut:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.body(x))


def unimixProbs(logits, unimix):
    probs = F.softmax(logits, -1)
    return (1 - unimix) * probs + unimix / probs.shape[-1]


def sampleOneHot(probs):
    # pick a class by comparing one random number with the running total of the probabilities
    u = torch.rand(*probs.shape[:-1], 1, device=probs.device)
    idx = (probs.cumsum(-1) < u).sum(-1).clamp(max=probs.shape[-1] - 1)
    oneHot = F.one_hot(idx, probs.shape[-1]).float()
    # straight through gradient
    return oneHot + probs - probs.detach()


def klDiv(p, q):
    return (p * (torch.log(p) - torch.log(q))).sum(-1).sum(-1)


class TwoHot:
    def __init__(self, numBins, device):
        half = symexp(torch.linspace(0, 20, (numBins + 1) // 2, device=device))
        self.bins = torch.cat([-half.flip(0)[:-1], half])
        self.mid = (numBins - 1) // 2

    def encode(self, y):
        y = y.clamp(self.bins[0], self.bins[-1])
        hi = torch.bucketize(y, self.bins).clamp(1, len(self.bins) - 1)
        lo = hi - 1
        wHi = (y - self.bins[lo]) / (self.bins[hi] - self.bins[lo])
        target = torch.zeros(*y.shape, len(self.bins), device=y.device)
        target.scatter_(-1, lo.unsqueeze(-1), (1 - wHi).unsqueeze(-1))
        target.scatter_add_(-1, hi.unsqueeze(-1), wHi.unsqueeze(-1))
        return target

    def decode(self, logits):
        probs = F.softmax(logits, -1)
        # add matching negative and positive bins first so huge bins cancel exactly
        neg = (probs[..., :self.mid] * self.bins[:self.mid]).flip(-1)
        pos = probs[..., self.mid + 1:] * self.bins[self.mid + 1:]
        return (neg + pos).sum(-1)

    def loss(self, logits, y):
        return -(self.encode(y) * F.log_softmax(logits, -1)).sum(-1)


class Rssm(nn.Module):
    def __init__(self, cfg, embedDim, numActions):
        super().__init__()
        self.cfg = cfg
        self.stochDim = cfg.numLatents * cfg.numClasses
        self.inLayer = block(self.stochDim + numActions, cfg.hiddenSize)
        self.gru = nn.GRUCell(cfg.hiddenSize, cfg.deterSize)
        self.priorNet = Mlp(cfg.deterSize, cfg.hiddenSize, self.stochDim, layers=1)
        self.postNet = Mlp(cfg.deterSize + embedDim, cfg.hiddenSize, self.stochDim, layers=1)

    def initState(self, batch, device):
        return torch.zeros(batch, self.cfg.deterSize, device=device), torch.zeros(batch, self.stochDim, device=device)

    def step(self, h, z, action):
        return self.gru(self.inLayer(torch.cat([z, action], -1)), h)

    def toProbs(self, logits):
        logits = logits.reshape(*logits.shape[:-1], self.cfg.numLatents, self.cfg.numClasses)
        return unimixProbs(logits, self.cfg.unimix)

    def prior(self, h):
        return self.toProbs(self.priorNet(h))

    def posterior(self, h, embed):
        return self.toProbs(self.postNet(torch.cat([h, embed], -1)))

    def sample(self, probs):
        return sampleOneHot(probs).flatten(-2)


class WorldModel(nn.Module):
    def __init__(self, cfg, obsDim, numActions):
        super().__init__()
        self.encoder = Mlp(obsDim, cfg.hiddenSize, cfg.hiddenSize, layers=2)
        self.rssm = Rssm(cfg, cfg.hiddenSize, numActions)
        featDim = cfg.deterSize + self.rssm.stochDim
        self.decoder = Mlp(featDim, cfg.hiddenSize, obsDim, layers=2)
        self.rewardHead = Mlp(featDim, cfg.hiddenSize, cfg.numBins, layers=2, zeroOut=True)
        self.contHead = Mlp(featDim, cfg.hiddenSize, 1, layers=2)
        self.featDim = featDim
