import math


class UCBBandit:
    """UCB1 over augmentation names.

    Each encoder has its own bandit. The reward is the mean training return of
    the update that used the chosen arm, the same signal as UCB-DrAC. Because
    the actor and the critic keep separate counts, they can settle on different
    augmentations.
    """

    def __init__(self, arms, coef=0.5):
        self.arms = list(arms)
        if not self.arms:
            raise ValueError("UCB bandit needs at least one arm")
        self.coef = coef
        self.counts = {a: 0 for a in self.arms}
        self.values = {a: 0.0 for a in self.arms}
        self.t = 0

    def select(self):
        for arm in self.arms:
            if self.counts[arm] == 0:
                return arm
        logt = math.log(self.t)
        return max(
            self.arms,
            key=lambda arm: self.values[arm] + self.coef * math.sqrt(logt / self.counts[arm]),
        )

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (float(reward) - self.values[arm]) / n
        self.t += 1
