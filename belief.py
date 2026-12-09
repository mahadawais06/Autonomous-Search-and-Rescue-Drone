"""
The drone's belief about where the missing person is: a probability map it keeps up to date.

    p(tile) = prior(tile) x operator weight(tile) x miss(tile), renormalized to sum to 1,
              and 0 on excluded tiles.

prior     where the person is likely to be before the search (probability.py)
weight    operator guidance: boosting an area multiplies it, setting an exact value solves for it
miss      chance the person would still have been missed there: every look at the tile
          multiplies it by (1 - POD), where POD is the probability of detection of that look
          (Bayes' rule for a search that found nothing)

Excluded tiles stay at 0 whatever else happens (boosts, observations, renormalizing), until
the operator includes them again. No pygame here.
"""

import numpy as np

BOOST_FACTOR = 3.0        # one boost click makes the area this many times likelier
MIN_MISS = 0.05           # a tile searched this well (95% sure the person isn't there) counts as cleared
MAX_POD = 0.98            # no single look is ever certain


class BeliefMap:
    def __init__(self, prior, allowed=None):
        """
        prior: rows [y][x] (or an array) of non-negative weights; need not sum to 1.
        allowed: optional bool [y][x], False where the person can't be (e.g. cut off from the
            drone): those tiles start at 0 (they can still get weight from the operator).
        """
        self.prior = np.array(prior, dtype=float)
        if self.prior.ndim != 2:
            raise ValueError("prior must be a 2D grid")
        self.prior = np.clip(np.nan_to_num(self.prior), 0, None)
        if allowed is not None:
            self.prior = np.where(np.asarray(allowed, dtype=bool), self.prior, 0.0)
        self.height, self.width = self.prior.shape
        self.weight = np.ones_like(self.prior)
        self.miss = np.ones_like(self.prior)
        self.excluded = np.zeros(self.prior.shape, dtype=bool)
        self.looks = np.zeros(self.prior.shape, dtype=int)   # how many times each tile was observed
        self.version = 0                                      # goes up on every change (for drawing)
        self.probability_of_success = 0.0                     # chance the search so far would have found them
        self._p = None

    # --- Reading ---

    @property
    def raw(self) -> np.ndarray:
        """Unnormalized belief: prior x weight x miss, 0 where excluded."""
        return np.where(self.excluded, 0.0, self.prior * self.weight * self.miss)

    @property
    def p(self) -> np.ndarray:
        """Normalized probability map [y][x] (sums to 1 unless everything is excluded)."""
        if self._p is None:
            raw = self.raw
            total = raw.sum()
            self._p = raw / total if total > 0 else raw
        return self._p

    def __getitem__(self, y):
        return self.p[y]

    def __len__(self):
        return self.height

    def at(self, tile: tuple) -> float:
        x, y = tile
        return float(self.p[y, x])

    def area_mass(self, tiles) -> float:
        """Share of the probability inside these tiles."""
        tiles = self._valid(tiles)
        if not tiles:
            return 0.0
        xs, ys = zip(*tiles)
        return float(self.p[list(ys), list(xs)].sum())

    def cleared(self, tile: tuple) -> bool:
        """True once a tile has been searched well enough to stop going back (or is excluded)."""
        x, y = tile
        return bool(self.excluded[y, x] or self.miss[y, x] <= MIN_MISS)

    def as_rows(self) -> list:
        return self.p.tolist()

    # --- Changing ---

    def _changed(self):
        self._p = None
        self.version += 1

    def _valid(self, tiles) -> list:
        return [(x, y) for x, y in tiles if 0 <= x < self.width and 0 <= y < self.height]

    def _index(self, tiles):
        tiles = self._valid(tiles)
        if not tiles:
            return None
        xs, ys = zip(*tiles)
        return list(ys), list(xs)

    def observe(self, pods: dict) -> float:
        """
        The drone looked at some tiles and did not find the person.
        pods: {tile: probability of detection of this look (0-1)}.
        Bayes: each tile's belief is multiplied by (1 - POD) before renormalizing.
        Returns the share of the probability that was cleared by this look (0-1).
        """
        before = self.p
        cleared = 0.0
        for (x, y), pod in pods.items():
            if not (0 <= x < self.width and 0 <= y < self.height):
                continue
            pod = min(MAX_POD, max(0.0, float(pod)))
            if pod <= 0:
                continue
            cleared += before[y, x] * pod
            self.miss[y, x] *= 1.0 - pod
            self.looks[y, x] += 1
        if cleared > 0:
            # Chance of success compounds: what was left could have been found by this look.
            self.probability_of_success = 1 - (1 - self.probability_of_success) * (1 - cleared)
            self._changed()
        return cleared

    def boost(self, tiles, factor: float = BOOST_FACTOR) -> float:
        """Make these tiles factor times likelier (below 1: less likely). Returns their new share."""
        index = self._index(tiles)
        if index is None or factor <= 0:
            return 0.0
        ys, xs = index
        self.weight[ys, xs] *= factor
        # A tile the person couldn't be on (prior 0) can't be boosted from nothing: give it a
        # small base so operator knowledge ("I know they went there") still counts.
        empty = self.prior[ys, xs] <= 0
        if empty.any():
            positive = self.prior[self.prior > 0]
            base = float(positive.mean()) if positive.size else 1.0
            self.prior[np.array(ys)[empty], np.array(xs)[empty]] = base * 0.25
        self.excluded[ys, xs] = False
        self._changed()
        return self.area_mass(tiles)

    def set_probability(self, tiles, value: float) -> float:
        """
        Give each of these tiles exactly `value` of the total probability (e.g. 0.05 = 5%);
        everything else is scaled to share the rest. If the area is too big for that
        (n x value > 1), the area gets all of it, split evenly. Returns the value each tile got.
        """
        tiles = list(dict.fromkeys(self._valid(tiles)))
        if not tiles:
            return 0.0
        n = len(tiles)
        value = max(0.0, min(float(value), 1.0 / n))
        ys = [y for _, y in tiles]
        xs = [x for x, _ in tiles]
        self.excluded[ys, xs] = False
        raw = self.raw
        inside = np.zeros(raw.shape, dtype=bool)
        inside[ys, xs] = True
        outside = float(raw[~inside].sum())
        if value <= 0:
            self.weight[ys, xs] = 0.0
            self._changed()
            return 0.0
        if n * value >= 1.0 - 1e-12:
            self.weight[~inside] = 0.0       # the area holds all of it: nothing is left elsewhere
            target = 1.0
        elif outside <= 0:
            target = 1.0                     # nothing else has any weight: the area holds everything anyway
        else:
            target = value * outside / (1.0 - n * value)
        for x, y in tiles:
            base = self.prior[y, x] * self.miss[y, x]
            if base <= 0:
                self.prior[y, x] = 1.0
                self.miss[y, x] = 1.0
                base = 1.0
            self.weight[y, x] = target / base
        self._changed()
        return value

    def exclude(self, tiles):
        """Rule these tiles out: probability 0, never searched, until included again."""
        index = self._index(tiles)
        if index is None:
            return
        self.excluded[index] = True
        self._changed()

    def include(self, tiles):
        """Undo an exclusion: the tiles get back the belief they had."""
        index = self._index(tiles)
        if index is None:
            return
        self.excluded[index] = False
        self._changed()

    def restrict(self, allowed):
        """Zero the prior where the person can no longer be (e.g. the area is now cut off)."""
        allowed = np.asarray(allowed, dtype=bool)
        self.prior = np.where(allowed, self.prior, 0.0)
        self._changed()

    def copy(self) -> "BeliefMap":
        new = BeliefMap.__new__(BeliefMap)
        new.__dict__.update({k: (v.copy() if isinstance(v, np.ndarray) else v)
                             for k, v in self.__dict__.items()})
        new._p = None
        return new


def detection_probability(visibility: float, cover: float = 1.0) -> float:
    """
    Probability of detection (POD) of one look at a tile: how likely the drone is to spot a
    person who is there. visibility is 0-100 (target_identifier.get_visibility: trees between
    the drone and the tile, and the weather); cover is how hidden someone is by what grows on
    the tile itself (target_identifier.cover_factor, 1 in the open).

    A smooth S-curve: nearly nothing below 10% visibility, nearly certain (MAX_POD) at 75%,
    the level at which the camera can identify what it sees.
    """
    v = max(0.0, min(100.0, visibility * cover))
    t = max(0.0, min(1.0, (v - 10.0) / 65.0))
    return MAX_POD * t * t * (3 - 2 * t)
