import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from nets import Mlp, WorldModel, TwoHot, klDiv, unimixProbs, sampleOneHot


class LaProp(torch.optim.Optimizer):
    def __init__(self, params, lr=4e-5, beta1=0.9, beta2=0.999, eps=1e-20, agcClip=0.3, agcMin=1e-3):
        super().__init__(params, dict(lr=lr, beta1=beta1, beta2=beta2, eps=eps, agcClip=agcClip, agcMin=agcMin))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                # adaptive gradient clipping: gradient norm at most agcClip times weight norm
                maxNorm = group["agcClip"] * p.norm().clamp(min=group["agcMin"])
                gradNorm = grad.norm()
                if gradNorm > maxNorm:
                    grad = grad * (maxNorm / gradNorm)
                state = self.state[p]
                if not state:
                    state["t"] = 0
                    state["rms"] = torch.zeros_like(p)
                    state["mom"] = torch.zeros_like(p)
                state["t"] += 1
                t, beta1, beta2 = state["t"], group["beta1"], group["beta2"]
                # rmsprop scaling first, then momentum
                state["rms"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                scaled = grad / ((state["rms"] / (1 - beta2 ** t)).sqrt() + group["eps"])
                state["mom"].mul_(beta1).add_(scaled, alpha=1 - beta1)
                p.add_(state["mom"] / (1 - beta1 ** t), alpha=-group["lr"])


class Agent:
    def __init__(self, cfg, obsDim, numActions, device):
        self.cfg = cfg
        self.device = device
        self.numActions = numActions
        self.wm = WorldModel(cfg, obsDim, numActions).to(device)
        self.actor = Mlp(self.wm.featDim, cfg.hiddenSize, numActions, layers=2).to(device)
        self.critic = Mlp(self.wm.featDim, cfg.hiddenSize, cfg.numBins, layers=2, zeroOut=True).to(device)
        self.slowCritic = copy.deepcopy(self.critic)
        self.twoHot = TwoHot(cfg.numBins, device)
        self.params = list(self.wm.parameters()) + list(self.actor.parameters()) + list(self.critic.parameters())
        self.opt = LaProp(self.params, lr=cfg.learningRate, agcClip=cfg.agcClip)
        self.retScale = None
        # extra prior heads that only read h, used for disagreement (they never shape the world model)
        self.ens = nn.ModuleList([Mlp(cfg.deterSize, cfg.hiddenSize, self.wm.rssm.stochDim, layers=1) for _ in range(cfg.ensemble)]).to(device)
        self.ensOpt = LaProp(list(self.ens.parameters()), lr=cfg.learningRate, agcClip=cfg.agcClip) if cfg.ensemble else None
        self.ensTrained = False

    def observe(self, obs, prevAction, isFirst):
        rssm = self.wm.rssm
        embed = self.wm.encoder(obs)
        h, z = rssm.initState(obs.shape[0], self.device)
        hs, zs, priors, posts = [], [], [], []
        for t in range(obs.shape[1]):
            keep = 1 - isFirst[:, t].unsqueeze(-1)
            h = rssm.step(h * keep, z * keep, prevAction[:, t] * keep)
            priorProbs = rssm.prior(h)
            postProbs = rssm.posterior(h, embed[:, t])
            z = rssm.sample(postProbs)
            hs.append(h)
            zs.append(z)
            priors.append(priorProbs)
            posts.append(postProbs)
        return torch.stack(hs, 1), torch.stack(zs, 1), torch.stack(priors, 1), torch.stack(posts, 1)

    def worldModelLoss(self, batch):
        cfg = self.cfg
        hs, zs, priors, posts = self.observe(batch["obs"], batch["prevAction"], batch["isFirst"])
        feat = torch.cat([hs, zs], -1)
        obsLoss = 0.5 * (self.wm.decoder(feat) - batch["obs"]).pow(2).sum(-1)
        rewardLoss = self.twoHot.loss(self.wm.rewardHead(feat), batch["reward"])
        contLoss = F.binary_cross_entropy_with_logits(self.wm.contHead(feat).squeeze(-1), batch["cont"], reduction="none")
        dynKl = klDiv(posts.detach(), priors)
        repKl = klDiv(posts, priors.detach())
        dynLoss = dynKl.clamp(min=cfg.freeNats)
        repLoss = repKl.clamp(min=cfg.freeNats)
        loss = (cfg.predScale * (obsLoss + rewardLoss + contLoss) + cfg.dynScale * dynLoss + cfg.repScale * repLoss).mean()
        metrics = {"wmLoss": loss.item(), "obsLoss": obsLoss.mean().item(), "rewardLoss": rewardLoss.mean().item(), "contLoss": contLoss.mean().item(), "dynKl": dynKl.mean().item()}
        return loss, hs.detach(), zs.detach(), posts.detach(), metrics

    def ensProbs(self, h):
        return torch.stack([self.wm.rssm.toProbs(head(h)) for head in self.ens])

    def ensembleLoss(self, hs, posts):
        # each head learns the same prior target from its own random start
        return torch.stack([klDiv(posts, p).mean() for p in self.ensProbs(hs)]).mean()

    def trainEnsemble(self, hs, posts):
        loss = self.ensembleLoss(hs, posts)
        self.ensOpt.zero_grad(set_to_none=True)
        loss.backward()
        self.ensOpt.step()
        self.ensTrained = True
        return loss.item()

    @torch.no_grad()
    def disagreement(self, h):
        # spread of the heads around their mean: high when they have not learned this situation yet
        probs = self.ensProbs(h)
        mean = probs.mean(0, keepdim=True)
        return klDiv(probs, mean.expand_as(probs)).mean(0)

    @torch.no_grad()
    def probe(self, batch, warm, horizon):
        """Two checks on real sequences, with no training and no side effects.
        Follow the real frames for `warm` steps, then
        curve: predict blind with the real actions and record the error at each depth 1..len-warm,
        imagRate: imagine `horizon` steps with the actor and return the imagined reward per step."""
        rssm = self.wm.rssm
        hs, zs, _, _ = self.observe(batch["obs"][:, :warm], batch["prevAction"][:, :warm], batch["isFirst"][:, :warm])
        h, z = hs[:, -1], zs[:, -1]
        valid = torch.ones(h.shape[0], device=self.device)
        errs = []
        for idx in range(warm, batch["obs"].shape[1]):
            # a new game inside the window cannot be predicted from the old one
            valid = valid * (1 - batch["isFirst"][:, idx])
            h = rssm.step(h, z, batch["prevAction"][:, idx])
            z = rssm.sample(rssm.prior(h))
            feat = torch.cat([h, z], -1)
            rewardErr = (self.twoHot.decode(self.wm.rewardHead(feat)) - batch["reward"][:, idx]).abs()
            obsErr = 0.5 * (self.wm.decoder(feat) - batch["obs"][:, idx]).pow(2).sum(-1)
            # depths with no valid sequence give nan and are skipped by the running average
            errs.append(((rewardErr + obsErr) * valid).sum() / valid.sum() if valid.sum() > 0 else torch.tensor(float("nan"), device=self.device))
        # skip the first step of each window: its memory starts empty
        startH, startZ = hs[:, 1:].flatten(0, 1), zs[:, 1:].flatten(0, 1)
        feats, _ = self.imagine(startH, startZ, horizon)
        rewards = self.twoHot.decode(self.wm.rewardHead(feats[1:]))
        conts = torch.sigmoid(self.wm.contHead(feats[1:]).squeeze(-1))
        startCont = batch["cont"][:, 1:warm].flatten()
        weights = torch.cumprod(torch.cat([startCont.unsqueeze(0), conts[:-1]]), 0)
        imagRate = ((weights * rewards).sum() / weights.sum().clamp(min=1e-6)).item()
        return torch.stack(errs).cpu().numpy(), imagRate

    def actorProbs(self, feat):
        return unimixProbs(self.actor(feat), self.cfg.unimix)

    @torch.no_grad()
    def imagine(self, h, z, horizon):
        rssm = self.wm.rssm
        feats, actions = [torch.cat([h, z], -1)], []
        for _ in range(horizon):
            action = sampleOneHot(self.actorProbs(feats[-1]))
            h = rssm.step(h, z, action)
            z = rssm.sample(rssm.prior(h))
            feats.append(torch.cat([h, z], -1))
            actions.append(action)
        return torch.stack(feats), torch.stack(actions)

    def behaviorLoss(self, startH, startZ, startCont, horizon, entropyScale):
        cfg = self.cfg
        feats, actions = self.imagine(startH, startZ, horizon)
        with torch.no_grad():
            rewards = self.twoHot.decode(self.wm.rewardHead(feats[1:]))
            conts = torch.sigmoid(self.wm.contHead(feats[1:]).squeeze(-1))
            values = self.twoHot.decode(self.critic(feats))
            slowValues = self.twoHot.decode(self.slowCritic(feats[:-1]))
            # lambda returns, computed backwards from the last imagined state
            returns = [values[-1]]
            for t in reversed(range(horizon)):
                returns.append(rewards[t] + cfg.gamma * conts[t] * ((1 - cfg.lam) * values[t + 1] + cfg.lam * returns[-1]))
            returns = torch.stack(returns[:0:-1])
            # imagined steps after a predicted game over count less
            weights = torch.cumprod(torch.cat([startCont.unsqueeze(0), conts[:-1]]), 0)
            spread = (torch.quantile(returns, 0.95) - torch.quantile(returns, 0.05)).item()
            self.retScale = spread if self.retScale is None else cfg.retNormDecay * self.retScale + (1 - cfg.retNormDecay) * spread
            advantage = (returns - values[:-1]) / max(1.0, self.retScale)
            # imagined reward per step, ignoring steps after a predicted game over
            imagRate = ((weights * rewards).sum() / weights.sum().clamp(min=1e-6)).item()
        probs = self.actorProbs(feats[:-1])
        logProb = (torch.log(probs) * actions).sum(-1)
        entropy = -(probs * torch.log(probs)).sum(-1)
        actorLoss = -(weights * (advantage * logProb + entropyScale * entropy)).mean()
        criticLogits = self.critic(feats[:-1])
        criticLoss = (weights * (self.twoHot.loss(criticLogits, returns) + self.twoHot.loss(criticLogits, slowValues))).mean()
        metrics = {"actorLoss": actorLoss.item(), "criticLoss": criticLoss.item(), "entropy": entropy.mean().item(), "retScale": self.retScale, "value": values.mean().item(), "imagReward": rewards.mean().item(), "imagRate": imagRate}
        return actorLoss + criticLoss, metrics

    def update(self, batch, horizon, entropyScale=None):
        # entropyScale can change per update (error-driven exploration); by default it is the fixed setting
        entropyScale = self.cfg.entropyScale if entropyScale is None else entropyScale
        wmLoss, hs, zs, posts, metrics = self.worldModelLoss(batch)
        behLoss, behMetrics = self.behaviorLoss(hs.flatten(0, 1), zs.flatten(0, 1), batch["cont"].flatten(), horizon, entropyScale)
        self.opt.zero_grad(set_to_none=True)
        (wmLoss + behLoss).backward()
        self.opt.step()
        if self.cfg.ensemble:
            metrics["ensLoss"] = self.trainEnsemble(hs, posts)
        with torch.no_grad():
            for slow, fast in zip(self.slowCritic.parameters(), self.critic.parameters()):
                slow.mul_(self.cfg.criticEmaDecay).add_(fast, alpha=1 - self.cfg.criticEmaDecay)
        metrics.update(behMetrics)
        return metrics

    @torch.no_grad()
    def act(self, obs, state, randomAction=False):
        rssm = self.wm.rssm
        obs = torch.as_tensor(obs, device=self.device).unsqueeze(0)
        if state is None:
            h, z = rssm.initState(1, self.device)
            prevAction = torch.zeros(1, self.numActions, device=self.device)
        else:
            h, z, prevAction = state
        h = rssm.step(h, z, prevAction)
        embed = self.wm.encoder(obs)
        priorProbs = rssm.prior(h)
        postProbs = rssm.posterior(h, embed)
        # prediction error: how far the guess made before seeing the frame is from the one made after
        surprise = klDiv(postProbs, priorProbs).item()
        # novelty bound: same comparison with the memory wiped; the wiped memory is the state every game starts
        # from, rssm.step of all zeros, since a plain zero h is never seen in training
        hWiped = rssm.step(*rssm.initState(1, self.device), torch.zeros(1, self.numActions, device=self.device))
        bound = (klDiv(postProbs, rssm.prior(hWiped)) - klDiv(postProbs, rssm.posterior(hWiped, embed))).item()
        disagree = self.disagreement(h).item() if self.cfg.ensemble else 0.0
        predObs = self.wm.decoder(torch.cat([h, rssm.sample(priorProbs)], -1)).clamp(0, 1)
        obsError = (predObs - obs).abs().sum().item()
        z = rssm.sample(postProbs)
        if randomAction:
            action = torch.randint(self.numActions, (1,), device=self.device)
        else:
            action = torch.multinomial(self.actorProbs(torch.cat([h, z], -1)), 1).squeeze(-1)
        actionOneHot = F.one_hot(action, self.numActions).float()
        info = {"surprise": surprise, "bound": bound, "disagree": disagree, "obsError": obsError, "predObs": predObs.squeeze(0).cpu().numpy()}
        return action.item(), (h, z, actionOneHot), info

    def stateDict(self):
        data = {"wm": self.wm.state_dict(), "actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "slowCritic": self.slowCritic.state_dict(), "opt": self.opt.state_dict(), "retScale": self.retScale}
        if self.cfg.ensemble:
            data.update({"ens": self.ens.state_dict(), "ensOpt": self.ensOpt.state_dict()})
        return data

    def loadStateDict(self, data):
        self.wm.load_state_dict(data["wm"])
        self.actor.load_state_dict(data["actor"])
        self.critic.load_state_dict(data["critic"])
        self.slowCritic.load_state_dict(data["slowCritic"])
        self.opt.load_state_dict(data["opt"])
        self.retScale = data["retScale"]
        # older checkpoints have no ensemble; train.py then fits the heads on replay before the change
        if self.cfg.ensemble and "ens" in data and len(data["ens"]) == len(self.ens.state_dict()):
            self.ens.load_state_dict(data["ens"])
            self.ensOpt.load_state_dict(data["ensOpt"])
            self.ensTrained = True
