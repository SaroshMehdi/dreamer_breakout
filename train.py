import csv
import os
import time
from collections import deque
from dataclasses import asdict
import numpy as np
import torch
from config import parseConfig
from envs import BreakoutEnv
from replay import Replay
from agent import Agent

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


def pickHorizon(cfg, errorEma, baseline, rng):
    if cfg.horizonMode == "fixed":
        return cfg.horizon
    if cfg.horizonMode == "random":
        probs = None
        if cfg.horizonProbs:
            # the shares are rounded when written, so scale them to sum to exactly 1
            probs = np.array([float(p) for p in cfg.horizonProbs.split(",")])
            probs = probs / probs.sum()
        return int(rng.choice(horizonChoices, p=probs))
    # adaptive: compare smoothed prediction error with its normal-rules level
    if baseline is None:
        return 15
    ratio = errorEma / baseline
    if ratio > cfg.highRatio:
        return 5
    if ratio > cfg.lowRatio:
        return 10
    return 15


def saveCheckpoint(path, cfg, agent, replay, counters, rule, recentErrors):
    baseline = float(np.mean(recentErrors)) if len(recentErrors) else None
    torch.save({"cfg": asdict(cfg), "agent": agent.stateDict(), "counters": counters, "rule": rule, "baselineError": baseline}, path)
    replay.save(path.replace(".pt", "_replay.npz"))
    return baseline


def main():
    cfg = parseConfig()
    assert cfg.horizonMode in ("fixed", "adaptive", "random"), cfg.horizonMode
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    horizonRng = np.random.RandomState(cfg.seed + 1000)
    device = pickDevice(cfg.device)
    os.makedirs(cfg.logDir, exist_ok=True)
    env = BreakoutEnv(cfg.seed, cfg.rule, cfg.noiseProb)
    counters = {"step": 0, "updates": 0, "episodes": 0, "imagSteps": 0}
    baseline = None
    if cfg.resume:
        data = torch.load(cfg.resume, map_location=device, weights_only=False)
        # network sizes must match the saved agent
        for key in ["hiddenSize", "deterSize", "numLatents", "numClasses", "numBins"]:
            setattr(cfg, key, data["cfg"][key])
        counters.update(data["counters"])
        baseline = data["baselineError"]
    if cfg.baselineError > 0:
        baseline = cfg.baselineError
    agent = Agent(cfg, env.obsDim, env.numActions, device)
    replay = Replay(cfg.replayCapacity, env.obsDim)
    if cfg.resume:
        agent.loadStateDict(data["agent"])
        replay.load(cfg.resume.replace(".pt", "_replay.npz"), cfg.replayKeep)
    episodeLog = CsvLog(os.path.join(cfg.logDir, "episodes.csv"), ["step", "episode", "score", "length", "surprise", "bound", "novelFrac", "obsError", "errorEma", "horizon", "rule", "seconds"])
    trainLog = CsvLog(os.path.join(cfg.logDir, "train.csv"), ["step", "updates", "wmLoss", "obsLoss", "rewardLoss", "contLoss", "dynKl", "actorLoss", "criticLoss", "entropy", "retScale", "value", "imagReward", "errorEma", "horizon", "count5", "count10", "count15", "imagSteps", "seconds"])
    print(f"device {device} | rule {env.rule} | horizon {cfg.horizonMode} {cfg.horizon if cfg.horizonMode == 'fixed' else ''} | baseline error {baseline} | start step {counters['step']}")
    startTime = time.time()
    startStep = counters["step"]
    # errorEma is the smoothed prediction error, recentErrors keeps the raw values used for the baseline
    errorEma = baseline
    recentErrors = deque(maxlen=cfg.calibSteps)
    horizonCounts = {h: 0 for h in horizonChoices}
    horizon = pickHorizon(cfg, errorEma, baseline, horizonRng)
    obs, state, prevAction, reward, isFirst = env.reset(), None, -1, 0.0, True
    score, length, infos = 0.0, 0, []
    recentScores = []
    while counters["step"] < cfg.totalSteps:
        step = counters["step"]
        if step == cfg.changeAt:
            # the baseline is frozen here so it only ever uses normal-rules gameplay
            baseline = saveCheckpoint(os.path.join(cfg.logDir, "beforeChange.pt"), cfg, agent, replay, counters, env.rule, recentErrors)
            env.setRule(cfg.changeTo)
            print(f"step {step}: rule changed to {cfg.changeTo} | baseline error {baseline:.3f}")
        action, state, info = agent.act(obs, state, randomAction=replay.size < cfg.prefillSteps)
        infos.append(info)
        recentErrors.append(info["surprise"])
        errorEma = info["surprise"] if errorEma is None else (1 - cfg.errorAlpha) * errorEma + cfg.errorAlpha * info["surprise"]
        replay.add(obs, prevAction, reward, isFirst, 1.0)
        obs, reward, terminal = env.step(action)
        prevAction, isFirst = action, False
        counters["step"] += 1
        step = counters["step"]
        score += reward
        length += 1
        if terminal or length >= cfg.maxEpisodeSteps:
            replay.add(obs, prevAction, reward, False, 0.0 if terminal else 1.0)
            counters["episodes"] += 1
            episodeLog.write({"step": step, "episode": counters["episodes"], "score": score, "length": length, "surprise": np.mean([i["surprise"] for i in infos]), "bound": np.mean([i["bound"] for i in infos]), "novelFrac": np.mean([i["surprise"] > i["bound"] for i in infos]), "obsError": np.mean([i["obsError"] for i in infos]), "errorEma": errorEma, "horizon": horizon, "rule": env.rule, "seconds": time.time() - startTime})
            recentScores = (recentScores + [score])[-50:]
            obs, state, prevAction, reward, isFirst = env.reset(), None, -1, 0.0, True
            score, length, infos = 0.0, 0, []
        if replay.size >= cfg.prefillSteps and step % cfg.trainEvery == 0:
            horizon = pickHorizon(cfg, errorEma, baseline, horizonRng)
            batch = replay.sample(cfg.batchSize, cfg.batchLength, env.numActions, device)
            metrics = agent.update(batch, horizon)
            counters["updates"] += 1
            counters["imagSteps"] += horizon * cfg.batchSize * cfg.batchLength
            horizonCounts[horizon] += 1
            if counters["updates"] % cfg.logEvery == 0 or step >= cfg.totalSteps:
                metrics.update({"step": step, "updates": counters["updates"], "errorEma": errorEma, "horizon": horizon, "count5": horizonCounts[5], "count10": horizonCounts[10], "count15": horizonCounts[15], "imagSteps": counters["imagSteps"], "seconds": time.time() - startTime})
                trainLog.write(metrics)
                speed = (step - startStep) / (time.time() - startTime)
                meanScore = np.mean(recentScores) if recentScores else 0.0
                print(f"step {step} | score(last 50) {meanScore:.2f} | error {errorEma:.2f} | horizon {horizon} | wmLoss {metrics['wmLoss']:.2f} | value {metrics['value']:.2f} | {speed:.0f} steps/s", flush=True)
        if step % cfg.saveEvery == 0:
            saveCheckpoint(os.path.join(cfg.logDir, "latest.pt"), cfg, agent, replay, counters, env.rule, recentErrors)
    saveCheckpoint(os.path.join(cfg.logDir, "latest.pt"), cfg, agent, replay, counters, env.rule, recentErrors)
    with open(os.path.join(cfg.logDir, "done.txt"), "w") as f:
        f.write(f"{counters['step']} steps, {time.time() - startTime:.0f} seconds\n")
    print("done")


if __name__ == "__main__":
    main()
