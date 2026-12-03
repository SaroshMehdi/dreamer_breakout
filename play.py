import argparse
import numpy as np
import torch
import matplotlib
from config import Config
from envs import BreakoutEnv
from agent import Agent

surface, ink, mutedInk, gridColor = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# paddle, ball, trail, brick
channelColors = np.array([[0.22, 0.53, 0.90], [0.94, 0.94, 0.92], [0.45, 0.45, 0.43], [0.92, 0.41, 0.20]])
background = np.array([0.10, 0.10, 0.10])


def toImage(obs):
    grid = np.asarray(obs).reshape(10, 10, 4)
    strength = np.clip(grid.sum(-1, keepdims=True), 0, 1)
    color = (grid[..., None] * channelColors).sum(2) / np.maximum(grid.sum(-1, keepdims=True), 1e-6)
    return background * (1 - strength) + color * strength


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--rule", default="normal")
    parser.add_argument("--switchAt", type=int, default=-1)
    parser.add_argument("--switchTo", default="reversed")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--out", default="demo.gif")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config(**data["cfg"])
    env = BreakoutEnv(args.seed, args.rule, cfg.noiseProb)
    agent = Agent(cfg, env.obsDim, env.numActions, torch.device("cpu"))
    agent.loadStateDict(data["agent"])
    torch.manual_seed(args.seed)
    frames, score, episodeScores = [], 0.0, []
    obs, state = env.reset(), None
    for t in range(args.steps):
        if t == args.switchAt:
            env.setRule(args.switchTo)
        action, state, info = agent.act(obs, state)
        frames.append({"obs": obs, "pred": info["predObs"], "surprise": info["surprise"], "score": score, "rule": env.rule})
        obs, reward, terminal = env.step(action)
        score += reward
        if terminal:
            episodeScores.append(score)
            obs, state, score = env.reset(), None, 0.0
    print(f"episodes finished {len(episodeScores)} | mean score {np.mean(episodeScores) if episodeScores else score:.2f}")
    surprise = np.array([f["surprise"] for f in frames])
    fig = plt.figure(figsize=(10, 4.2), dpi=100, facecolor=surface)
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 2.1])
    axGame, axPred, axErr = [fig.add_subplot(g) for g in grid]
    imGame = axGame.imshow(toImage(frames[0]["obs"]), interpolation="nearest")
    imPred = axPred.imshow(toImage(frames[0]["pred"]), interpolation="nearest")
    for ax, title in [(axGame, "Real game"), (axPred, "What the model expected")]:
        ax.set_title(title, fontsize=10, color=ink, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    axErr.set_facecolor(surface)
    axErr.set_title("Prediction error per step (KL, nats)", fontsize=10, color=ink, loc="left")
    axErr.set_xlim(0, len(frames))
    axErr.set_ylim(0, surprise.max() * 1.1)
    axErr.grid(axis="y", color=gridColor, linewidth=1)
    axErr.tick_params(colors=mutedInk, labelsize=8, length=0)
    for side in ["top", "right", "left"]:
        axErr.spines[side].set_visible(False)
    axErr.spines["bottom"].set_color(gridColor)
    axErr.set_xlabel("Step", color=mutedInk, fontsize=9)
    lineErr, = axErr.plot([], [], color="#2a78d6", linewidth=2)
    if args.switchAt >= 0:
        axErr.axvline(args.switchAt, color=mutedInk, linewidth=1, linestyle=(0, (4, 3)))
        axErr.annotate(f"rule change: {args.switchTo}", (args.switchAt, 1), xycoords=("data", "axes fraction"), xytext=(6, -12), textcoords="offset points", color=mutedInk, fontsize=8)
    status = fig.text(0.02, 0.03, "", fontsize=10, color=ink)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.2, wspace=0.12)

    def draw(i):
        f = frames[i]
        imGame.set_data(toImage(f["obs"]))
        imPred.set_data(toImage(f["pred"]))
        lineErr.set_data(np.arange(i + 1), surprise[:i + 1])
        status.set_text(f"step {i}   score {f['score']:.0f}   rule: {f['rule']}   imagination length: {cfg.horizon}")
        return imGame, imPred, lineErr, status

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=100)
    if args.show:
        plt.show()
    else:
        anim.save(args.out, writer=PillowWriter(fps=10))
        print("saved", args.out)


if __name__ == "__main__":
    main()
