import numpy as np
from minatar import Environment

rules = ["normal", "reversed", "noisy", "shifted"]


class BreakoutEnv:
    def __init__(self, seed=0, rule="normal", noiseProb=0.25):
        self.game = Environment("breakout", sticky_action_prob=0.0)
        self.game.random = np.random.RandomState(seed)
        self.game.env.random = np.random.RandomState(seed)
        self.actionSet = self.game.minimal_action_set()
        self.numActions = len(self.actionSet)
        self.obsDim = int(np.prod(self.game.state_shape()))
        self.rng = np.random.RandomState(seed)
        self.noiseProb = noiseProb
        self.setRule(rule)

    def setRule(self, rule):
        assert rule in rules, rule
        self.rule = rule

    def applyRule(self, action):
        # 0 stay, 1 left, 2 right
        if self.rule == "reversed" and action in (1, 2):
            return 3 - action
        if self.rule == "noisy" and self.rng.rand() < self.noiseProb:
            return self.rng.randint(self.numActions)
        if self.rule == "shifted":
            return (action + 1) % self.numActions
        return action

    def obs(self):
        return self.game.state().astype(np.float32).reshape(-1)

    def reset(self):
        self.game.reset()
        return self.obs()

    def step(self, action):
        reward, terminal = self.game.act(self.actionSet[self.applyRule(action)])
        return self.obs(), float(reward), bool(terminal)
