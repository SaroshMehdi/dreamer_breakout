import csv
import os
import time
from dataclasses import asdict
import numpy as np
import torch
from config import parseConfig
from envs import BreakoutEnv
from replay import Replay
from agent import Agent

horizonModes = ("fixed", "random", "adaptive", "disagree", "gap", "openloop")
horizonChoices = [5, 10, 15]


def pickDevice(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CsvLog:
    def __init__(self, path, columns):
        self.columns = columns
        isNew = not os.path.exists(path)
        self.file = open(path, "a", newline="")
        self.writer = csv.writer(self.file)
        if isNew:
            self.writer.writerow(columns)

    def write(self, row):
        self.writer.writerow([row[c] for c in self.columns])
        self.file.flush()


def ema(old, new, alpha):
    return new if old is None else (1 - alpha) * old + alpha * new


class Signals:
    """Running prediction-error signals and their normal-rules levels (the baseline).

    kl:   latent KL between the guess before and after seeing the frame (the original signal)
    dis:  disagreement of the ensemble prior heads (high only while the model is still learning)
    gap:  imagined reward per step divided by real reward per step (high when imagination over-promises)
    open: blind multi-step prediction error at each depth 1..maxHorizon on recent real sequences
    Every ratio is the running value divided by its normal-rules level, so 1 means "as accurate as usual"."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.base = None
        self.kl = self.dis = self.real = self.imag = self.open = None

    def observeStep(self, info, gameStep, reward):
        cfg = self.cfg
        if gameStep >= cfg.warmSteps:
            self.kl = ema(self.kl, info["surprise"], cfg.errorAlpha)
            self.dis = ema(self.dis, info["disagree"], cfg.errorAlpha)
        self.real = ema(self.real, reward, cfg.gapAlpha)

    def observeProbe(self, curve, imagRate):
        self.imag = ema(self.imag, imagRate, 4 * self.cfg.errorAlpha)
        if self.open is None:
            self.open = curve
        else:
            # depths with no valid sequence this time keep their old value
            self.open = np.where(np.isnan(curve), self.open, ema(self.open, curve, 4 * self.cfg.errorAlpha))

    def setBaseline(self, base):
        self.base = base
        self.kl, self.dis, self.real, self.imag, self.open = base["kl"], base["dis"], base["real"], base["imag"], np.array(base["open"])

    def ratios(self):
        if self.base is None:
            return {}
        b = self.base
        gap = (self.imag / max(self.real, 1e-3)) / (b["imag"] / max(b["real"], 1e-3))
        return {"klRatio": self.kl / b["kl"], "disRatio": self.dis / b["dis"] if b["dis"] > 0 else float("nan"),
                "gapRatio": gap, "openRatio": self.open / np.array(b["open"])}


def calibrate(cfg, agent, replay, numActions, device):
    """Measure every signal's normal-rules level with the trained agent, before the rules change and before replay is trimmed.
    Nothing here trains the agent or adds to replay."""
    if cfg.ensemble and not agent.ensTrained:
        # older checkpoints have no ensemble heads: fit them on the newest normal-rules replay
        for _ in range(cfg.ensembleFitSteps):
            batch = replay.sample(cfg.batchSize, cfg.batchLength, numActions, device, recent=cfg.calibSteps)
            with torch.no_grad():
                hs, _, _, posts = agent.observe(batch["obs"], batch["prevAction"], batch["isFirst"])
            agent.trainEnsemble(hs, posts)
    # play under normal rules on a separate game, without training or storing anything
    env = BreakoutEnv(cfg.seed + 5000, "normal", cfg.noiseProb)
    kls, dis, rewardSum = [], [], 0.0
    obs, state, gameStep = env.reset(), None, 0
    for _ in range(cfg.calibSteps):
        action, state, info = agent.act(obs, state)
        if gameStep >= cfg.warmSteps:
            kls.append(info["surprise"])
            dis.append(info["disagree"])
        obs, reward, terminal = env.step(action)
        rewardSum += reward
        gameStep += 1
        if terminal or gameStep >= cfg.maxEpisodeSteps:
            obs, state, gameStep = env.reset(), None, 0
    curves, rates = [], []
    for _ in range(100):
        batch = replay.sample(cfg.batchSize, cfg.probeWarm + cfg.maxHorizon, numActions, device, recent=cfg.calibSteps)
        curve, rate = agent.probe(batch, cfg.probeWarm, cfg.maxHorizon)
        curves.append(curve)
        rates.append(rate)
    base = {"kl": float(np.mean(kls)), "dis": float(np.mean(dis)), "real": rewardSum / cfg.calibSteps,
            "imag": float(np.mean(rates)), "open": np.nanmean(curves, 0).tolist()}
    if cfg.baselineError > 0:
        base["kl"] = cfg.baselineError
    return base


def mapRatio(cfg, ratio):
    if cfg.horizonMap == "discrete":
        return 5 if ratio > cfg.highRatio else 10 if ratio > cfg.lowRatio else 15
    # continuous: maxHorizon at or below lowRatio, minHorizon at or above highRatio, a straight line between
    frac = float(np.clip((ratio - cfg.lowRatio) / (cfg.highRatio - cfg.lowRatio), 0, 1))
    return int(round(cfg.maxHorizon - frac * (cfg.maxHorizon - cfg.minHorizon)))


def openHorizon(cfg, openRatio):
    # trust the model up to the first depth whose error is more than openTau times its normal level
    ok = ~(openRatio > cfg.openTau)
    trusted = len(ok) if ok.all() else int(np.argmin(ok))
    h = int(np.clip(trusted, cfg.minHorizon, cfg.maxHorizon))
    if cfg.horizonMap == "discrete":
        h = max([c for c in horizonChoices if c <= h] or [horizonChoices[0]])
    return h


def pickHorizon(cfg, signals, rng):
    if cfg.horizonMode == "fixed":
        return cfg.horizon
    if cfg.horizonMode == "random":
        lengths = horizonChoices if cfg.horizonMap == "discrete" else list(range(cfg.minHorizon, cfg.maxHorizon + 1))
        probs = None
        if cfg.horizonProbs:
            # the shares are rounded when written, so scale them to sum to exactly 1
            probs = np.array([float(p) for p in cfg.horizonProbs.split(",")])
            probs = probs / probs.sum()
            # 3 shares are for 5, 10, 15; more shares are for lengths 1, 2, 3, ...
            if len(probs) != 3:
                lengths = list(range(1, len(probs) + 1))
        return int(rng.choice(lengths, p=probs))
    ratios = signals.ratios()
    if not ratios:
        return cfg.maxHorizon
    if cfg.horizonMode == "openloop":
        return openHorizon(cfg, ratios["openRatio"])
    key = {"adaptive": "klRatio", "disagree": "disRatio", "gap": "gapRatio"}[cfg.horizonMode]
    return mapRatio(cfg, ratios[key])


def pickEntropy(cfg, signals):
    # error-driven exploration (in the spirit of AES, Tracking Drift, ICML 2026): explore more while the signal is above normal
    if cfg.entMode == "fixed":
        return cfg.entropyScale, 1.0
    ratios = signals.ratios()
    if not ratios:
        return cfg.entropyScale, 1.0
    ratio = ratios[{"kl": "klRatio", "disagree": "disRatio", "gap": "gapRatio"}[cfg.entSignal]]
    mult = float(np.clip(1 + cfg.entBoost * (ratio - 1), 1, cfg.entMaxMult)) if np.isfinite(ratio) else 1.0
    return cfg.entropyScale * mult, mult


def saveCheckpoint(path, cfg, agent, replay, counters, rule, baselines):
    torch.save({"cfg": asdict(cfg), "agent": agent.stateDict(), "counters": counters, "rule": rule, "baselines": baselines}, path)
    replay.save(path.replace(".pt", "_replay.npz"))


def main():
    cfg = parseConfig()
    assert cfg.horizonMode in horizonModes, cfg.horizonMode
    assert cfg.horizonMode != "disagree" or cfg.ensemble > 0, "disagree needs --ensemble 3 or more"
    assert cfg.entMode in ("fixed", "adaptive"), cfg.entMode
    assert cfg.entMode == "fixed" or cfg.entSignal in ("kl", "disagree", "gap"), cfg.entSignal
    assert not (cfg.entMode == "adaptive" and cfg.entSignal == "disagree" and cfg.ensemble == 0), "entSignal disagree needs --ensemble 3 or more"
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    horizonRng = np.random.RandomState(cfg.seed + 1000)
    device = pickDevice(cfg.device)
    os.makedirs(cfg.logDir, exist_ok=True)
    env = BreakoutEnv(cfg.seed, cfg.rule, cfg.noiseProb)
    counters = {"step": 0, "updates": 0, "episodes": 0, "imagSteps": 0}
    if cfg.resume:
        data = torch.load(cfg.resume, map_location=device, weights_only=False)
        # network sizes must match the saved agent
        for key in ["hiddenSize", "deterSize", "numLatents", "numClasses", "numBins"]:
            setattr(cfg, key, data["cfg"][key])
        counters.update(data["counters"])
    agent = Agent(cfg, env.obsDim, env.numActions, device)
    replay = Replay(cfg.replayCapacity, env.obsDim)
    signals = Signals(cfg)
    baselines = None
    if cfg.resume:
        agent.loadStateDict(data["agent"])
        replay.load(cfg.resume.replace(".pt", "_replay.npz"))
        if cfg.rule != "normal":
            # resuming under a new rule is the rule change: measure normal-rules levels first, then trim replay
            baselines = calibrate(cfg, agent, replay, env.numActions, device)
            signals.setBaseline(baselines)
        replay.trim(cfg.replayKeep)
    episodeLog = CsvLog(os.path.join(cfg.logDir, "episodes.csv"), ["step", "episode", "score", "length", "surprise", "disagree", "bound", "novelFrac", "obsError", "errorEma", "klRatio", "disRatio", "gapRatio", "openH", "horizon", "rule", "seconds"])
    trainLog = CsvLog(os.path.join(cfg.logDir, "train.csv"), ["entMult", "entMultMean", "step", "updates", "wmLoss", "obsLoss", "rewardLoss", "contLoss", "dynKl", "actorLoss", "criticLoss", "entropy", "retScale", "value", "imagReward", "imagRate", "realRate", "errorEma", "klRatio", "disRatio", "gapRatio", "openH", "horizon", "count5", "count10", "count15", "lengthSum", "lengthCounts", "imagSteps", "seconds"])
    print(f"device {device} | rule {env.rule} | horizon {cfg.horizonMode} {cfg.horizon if cfg.horizonMode == 'fixed' else cfg.horizonMap} | entropy {cfg.entropyScale} {cfg.entMode} {cfg.entSignal if cfg.entMode == 'adaptive' else ''} | ensemble {cfg.ensemble} | start step {counters['step']}")
    if baselines:
        print("normal-rules levels: " + ", ".join(f"{k} {v:.3f}" for k, v in baselines.items() if k != "open") + " | open " + " ".join(f"{v:.2f}" for v in baselines["open"]))
    startTime = time.time()
    startStep = counters["step"]
    lengthCounts = np.zeros(cfg.maxHorizon + 1, dtype=np.int64)
    # running sum of the entropy multiplier, so a yoked run can use the same average amount of exploration
    entMultSum, entUpdates = 0.0, 0
    horizon = pickHorizon(cfg, signals, horizonRng)

    def logRatios():
        r = signals.ratios()
        if not r:
            return {"klRatio": float("nan"), "disRatio": float("nan"), "gapRatio": float("nan"), "openH": float("nan")}
        return {"klRatio": r["klRatio"], "disRatio": r["disRatio"], "gapRatio": r["gapRatio"], "openH": openHorizon(cfg, r["openRatio"])}

    obs, state, prevAction, reward, isFirst = env.reset(), None, -1, 0.0, True
    score, length, infos = 0.0, 0, []
    recentScores = []
    while counters["step"] < cfg.totalSteps:
        step = counters["step"]
        if step == cfg.changeAt:
            baselines = calibrate(cfg, agent, replay, env.numActions, device)
            signals.setBaseline(baselines)
            saveCheckpoint(os.path.join(cfg.logDir, "beforeChange.pt"), cfg, agent, replay, counters, env.rule, baselines)
            env.setRule(cfg.changeTo)
            print(f"step {step}: rule changed to {cfg.changeTo} | kl level {baselines['kl']:.3f}")
        # a resumed agent is already trained, so it never goes back to random prefill (even with a small replayKeep)
        prefilling = not cfg.resume and replay.size < cfg.prefillSteps
        action, state, info = agent.act(obs, state, randomAction=prefilling)
        if length >= cfg.warmSteps:
            infos.append(info)
        replay.add(obs, prevAction, reward, isFirst, 1.0)
        obs, reward, terminal = env.step(action)
        signals.observeStep(info, length, reward)
        prevAction, isFirst = action, False
        counters["step"] += 1
        step = counters["step"]
        score += reward
        length += 1
        if terminal or length >= cfg.maxEpisodeSteps:
            replay.add(obs, prevAction, reward, False, 0.0 if terminal else 1.0)
            counters["episodes"] += 1
            used = infos or [info]
            row = {"step": step, "episode": counters["episodes"], "score": score, "length": length, "surprise": np.mean([i["surprise"] for i in used]), "disagree": np.mean([i["disagree"] for i in used]), "bound": np.mean([i["bound"] for i in used]), "novelFrac": np.mean([i["surprise"] > i["bound"] for i in used]), "obsError": np.mean([i["obsError"] for i in used]), "errorEma": signals.kl, "horizon": horizon, "rule": env.rule, "seconds": time.time() - startTime}
            row.update(logRatios())
            episodeLog.write(row)
            recentScores = (recentScores + [score])[-50:]
            obs, state, prevAction, reward, isFirst = env.reset(), None, -1, 0.0, True
            score, length, infos = 0.0, 0, []
        if not prefilling and replay.size > cfg.probeWarm + cfg.maxHorizon and step % cfg.trainEvery == 0:
            if signals.base is not None and counters["updates"] % cfg.probeEvery == 0:
                probeBatch = replay.sample(cfg.batchSize, cfg.probeWarm + cfg.maxHorizon, env.numActions, device, recent=cfg.probeWindow)
                signals.observeProbe(*agent.probe(probeBatch, cfg.probeWarm, cfg.maxHorizon))
            horizon = pickHorizon(cfg, signals, horizonRng)
            batch = replay.sample(cfg.batchSize, cfg.batchLength, env.numActions, device)
            entropyScale, entMult = pickEntropy(cfg, signals)
            entMultSum, entUpdates = entMultSum + entMult, entUpdates + 1
            metrics = agent.update(batch, horizon, entropyScale)
            counters["updates"] += 1
            counters["imagSteps"] += horizon * cfg.batchSize * cfg.batchLength
            lengthCounts[horizon] += 1
            if counters["updates"] % cfg.logEvery == 0 or step >= cfg.totalSteps:
                metrics.update({"entMult": entMult, "entMultMean": entMultSum / entUpdates, "step": step, "updates": counters["updates"], "realRate": signals.real, "errorEma": signals.kl, "horizon": horizon,
                                "count5": lengthCounts[5], "count10": lengthCounts[10], "count15": lengthCounts[15],
                                "lengthSum": int((lengthCounts * np.arange(len(lengthCounts))).sum()), "lengthCounts": " ".join(str(c) for c in lengthCounts[1:]),
                                "imagSteps": counters["imagSteps"], "seconds": time.time() - startTime})
                metrics.update(logRatios())
                if signals.base is not None:
                    metrics["imagRate"] = signals.imag
                trainLog.write(metrics)
                speed = (step - startStep) / (time.time() - startTime)
                meanScore = np.mean(recentScores) if recentScores else 0.0
                r = logRatios()
                print(f"step {step} | score(last 50) {meanScore:.2f} | kl {r['klRatio']:.2f}x dis {r['disRatio']:.2f}x gap {r['gapRatio']:.2f}x openH {r['openH']} | horizon {horizon} | entropy {metrics['entropy']:.3f} x{entMult:.1f} | {speed:.0f} steps/s", flush=True)
        if step % cfg.saveEvery == 0:
            saveCheckpoint(os.path.join(cfg.logDir, "latest.pt"), cfg, agent, replay, counters, env.rule, baselines)
    saveCheckpoint(os.path.join(cfg.logDir, "latest.pt"), cfg, agent, replay, counters, env.rule, baselines)
    with open(os.path.join(cfg.logDir, "done.txt"), "w") as f:
        f.write(f"{counters['step']} steps, {time.time() - startTime:.0f} seconds\n")
    print("done")


if __name__ == "__main__":
    main()
