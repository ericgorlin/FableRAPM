"""Take shooting luck out of the training target.

Whether an open three drops is mostly noise from the point of view of the
defenders. Replacing part of each make or miss with the shooter's own
(shrunken) percentage keeps "who took what shot" and discards some of "did it
happen to go in". The strength is a dial: 0 = actual points, 1 = expected.

Tested on hidden games: half strength on threes helps defensive ratings
(``DEFENCE``) and does nothing for offensive ones, where a star's passing and
gravity really do raise his team-mates' percentages. Free throws and twos are
not worth adjusting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import Season


@dataclass(frozen=True)
class Luck:
    three: float = 0.0
    ft: float = 0.0
    two: float = 0.0


DEFENCE = Luck(three=0.5)


def shrunk_pct(shooter: np.ndarray, made: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Beta-binomial shrinkage of each shooter's percentage, per shot.

    ``seen`` marks the shots allowed to inform the percentages.
    """
    ids, inv = np.unique(shooter, return_inverse=True)
    n = np.bincount(inv, weights=seen.astype(float), minlength=len(ids))
    k = np.bincount(inv, weights=(made & seen).astype(float), minlength=len(ids))
    m = k.sum() / max(n.sum(), 1.0)
    ok = n > 0
    var = np.average((k[ok] / n[ok] - m) ** 2 - m * (1 - m) / n[ok], weights=n[ok]) if ok.any() else 0
    var = max(var, 1e-5)
    prior = max(m * (1 - m) / var - 1, 1.0)
    return ((k + prior * m) / (n + prior))[inv]


def response(s: Season, luck: Luck, hold: int | None = None) -> np.ndarray:
    """Points per possession with the chosen share of shooting luck removed.

    Percentages never use shots from the held-out fold.
    """
    y = s.y.copy()
    sh = s.shots
    value = sh["value"].to_numpy()
    fold = s.fold[sh["row"].to_numpy()]
    for v, a in ((3, luck.three), (1, luck.ft), (2, luck.two)):
        if not a:
            continue
        # twos: shooting percentages differ wildly at the rim and away from it
        groups = [(value == 2) & sh["rim"].to_numpy(), (value == 2) & ~sh["rim"].to_numpy()] \
            if v == 2 else [value == v]
        for g in groups:
            made = sh["made"].to_numpy()[g]
            pct = shrunk_pct(sh["shooter"].to_numpy()[g], made, fold[g] != hold)
            y -= a * np.bincount(sh["row"].to_numpy()[g], weights=v * (made - pct), minlength=s.n)
    return y
