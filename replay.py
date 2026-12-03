import numpy as np
import torch


class Replay:
    def __init__(self, capacity, obsDim):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obsDim), dtype=np.uint8)
        self.prevAction = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.isFirst = np.zeros(capacity, dtype=bool)
        self.cont = np.ones(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs, prevAction, reward, isFirst, cont):
        i = self.ptr
        self.obs[i] = obs
        self.prevAction[i] = prevAction
        self.reward[i] = reward
        self.isFirst[i] = isFirst
        self.cont[i] = cont
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batchSize, length, numActions, device, recent=None):
        # windows are counted from the oldest step so they never cross the write position
        oldest = self.ptr if self.size == self.capacity else 0
        # recent: only start inside the newest `recent` steps
        low = max(0, self.size - recent) if recent else 0
        starts = np.random.randint(low, self.size - length + 1, size=batchSize)
        idx = (oldest + starts[:, None] + np.arange(length)[None]) % self.capacity
        isFirst = self.isFirst[idx].copy()
        isFirst[:, 0] = True
        prevAction = torch.as_tensor(self.prevAction[idx], device=device)
        actionOneHot = torch.nn.functional.one_hot(prevAction.clamp(min=0), numActions).float()
        actionOneHot = actionOneHot * (prevAction >= 0).unsqueeze(-1)
        return {
            "obs": torch.as_tensor(self.obs[idx], device=device).float(),
            "prevAction": actionOneHot,
            "reward": torch.as_tensor(self.reward[idx], device=device),
            "isFirst": torch.as_tensor(isFirst, device=device).float(),
            "cont": torch.as_tensor(self.cont[idx], device=device),
        }

    def save(self, path):
        n = self.size
        np.savez_compressed(path, obs=self.obs[:n], prevAction=self.prevAction[:n], reward=self.reward[:n], isFirst=self.isFirst[:n], cont=self.cont[:n], ptr=self.ptr)

    def trim(self, keep):
        # keep only the newest `keep` steps, in time order
        if keep < 0 or keep >= self.size:
            return
        oldest = self.ptr if self.size == self.capacity else 0
        order = (oldest + np.arange(self.size - keep, self.size)) % self.capacity
        for name in ["obs", "prevAction", "reward", "isFirst", "cont"]:
            array = getattr(self, name)
            array[:keep] = array[order]
        self.size = keep
        self.ptr = keep % self.capacity

    def load(self, path, keep=-1):
        data = np.load(path)
        n = len(data["reward"])
        # put the saved steps in time order, then optionally keep only the newest ones
        order = (int(data["ptr"]) + np.arange(n)) % n if n == self.capacity else np.arange(n)
        if keep >= 0:
            order = order[n - min(keep, n):]
        n = len(order)
        self.obs[:n] = data["obs"][order]
        self.prevAction[:n] = data["prevAction"][order]
        self.reward[:n] = data["reward"][order]
        self.isFirst[:n] = data["isFirst"][order]
        self.cont[:n] = data["cont"][order]
        self.size = n
        self.ptr = n % self.capacity
