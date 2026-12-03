import argparse
from dataclasses import dataclass, fields


@dataclass
class Config:
    seed: int = 0
    device: str = "auto"
    threads: int = 1
    logDir: str = "runs/base"
    resume: str = ""
    replayKeep: int = -1
    totalSteps: int = 50000
    prefillSteps: int = 1000
    trainEvery: int = 2
    maxEpisodeSteps: int = 1000
    saveEvery: int = 25000
    logEvery: int = 250
    rule: str = "normal"
    changeAt: int = -1
    changeTo: str = "reversed"
    noiseProb: float = 0.25
    replayCapacity: int = 200000
    batchSize: int = 8
    batchLength: int = 16
    hiddenSize: int = 128
    deterSize: int = 128
    numLatents: int = 16
    numClasses: int = 16
    numBins: int = 255
    learningRate: float = 1e-3
    agcClip: float = 0.3
    predScale: float = 1.0
    dynScale: float = 1.0
    repScale: float = 0.1
    freeNats: float = 1.0
    unimix: float = 0.01
    horizonMode: str = "fixed"
    horizon: int = 15
    horizonProbs: str = ""
    errorAlpha: float = 0.01
    lowRatio: float = 1.25
    highRatio: float = 1.5
    calibSteps: int = 5000
    baselineError: float = -1.0
    gamma: float = 0.997
    lam: float = 0.95
    entropyScale: float = 3e-4
    criticEmaDecay: float = 0.98
    retNormDecay: float = 0.99


def parseConfig():
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        parser.add_argument("--" + f.name, type=f.type, default=f.default)
    return Config(**vars(parser.parse_args()))
