"""Experimental conditions and the parameter space used in the study."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np

#: Carrying capacity, cells per mL.
K_PER_ML = 1e9
#: Standing drug-tolerant (phage-sensitive) cells per full-scale well.
DRUG_ADAPTED_FOUNDERS = 3
#: MIC fold of the drug-tolerant cells relative to wild type.
MIC_FOLD_AR = 8.0
#: Free-phage decay rate, per hour.
PHAGE_DECAY = 0.1
#: Initial immune effector level (the immune term is switched off: gamma = 0).
I0 = 1e5


@dataclass(frozen=True)
class Condition:
    """One well-mixed culture (a "well") receiving phage at t = 0 and antibiotic at a chosen delay.

    Attributes
    ----------
    kmax : float
        Maximal antibiotic kill rate of wild-type cells, per hour.
    t_half : float
        Antibiotic half-life, hours.
    dose_xMIC : float
        Initial antibiotic concentration, in multiples of the wild-type MIC.
    sigma : float
        Kill-rate multiplier for phage-resistant cells (sigma > 1: collateral sensitivity).
    g : float
        Relative growth rate (fitness) of phage-resistant cells, 0 < g <= 1.
    hill : float
        Hill coefficient of the concentration-kill curve.
    founders : int
        Standing phage-resistant cells per well at t = 0.
    vol_mL : float
        Culture volume, mL.
    B0_per_mL : float
        Initial host density, cells per mL.
    moi : float
        Multiplicity of infection (phage per host cell) at t = 0.
    mu : float
        Resistance mutation rate per cell per hour (both resistance types).
    """

    kmax: float
    t_half: float
    dose_xMIC: float
    sigma: float
    g: float
    hill: float
    founders: int
    vol_mL: float
    B0_per_mL: float
    moi: float
    mu: float

    def __post_init__(self):
        positive = ("t_half", "dose_xMIC", "hill", "vol_mL", "B0_per_mL", "moi")
        nonneg = ("kmax", "sigma", "mu")
        for k in positive:
            v = getattr(self, k)
            if not (np.isfinite(v) and v > 0):
                raise ValueError(f"{k} must be a positive finite number, got {v!r}")
        for k in nonneg:
            v = getattr(self, k)
            if not (np.isfinite(v) and v >= 0):
                raise ValueError(f"{k} must be a non-negative finite number, got {v!r}")
        if not (0 < self.g <= 1):
            raise ValueError(f"g (relative growth of phage-resistant cells) must be in (0, 1], got {self.g!r}")
        if int(self.founders) != self.founders or self.founders < 0:
            raise ValueError(f"founders must be a non-negative integer, got {self.founders!r}")
        if self.B0_per_mL >= K_PER_ML:
            raise ValueError(f"B0_per_mL must be below the carrying capacity {K_PER_ML:g} per mL")

    # derived quantities -------------------------------------------------
    @property
    def n0(self) -> float:
        """Initial number of host cells in the well."""
        return self.B0_per_mL * self.vol_mL

    @property
    def capacity(self) -> float:
        """Carrying capacity of the well (cells)."""
        return K_PER_ML * self.vol_mL

    @property
    def v0_mean(self) -> float:
        """Mean initial phage count (at least 1)."""
        return max(1.0, self.moi * self.n0)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_mapping(cls, m) -> "Condition":
        """Build from any mapping (dict, pandas row) holding the field names; extra keys are ignored."""
        kw = {f.name: m[f.name] for f in fields(cls)}
        kw["founders"] = int(round(float(kw["founders"])))
        return cls(**{k: (v if k == "founders" else float(v)) for k, v in kw.items()})


# Parameter space (Latin hypercube in the transformed coordinates below).
# Order: kmax, ln t_half, ln dose, sigma, g, hill, ln founders, ln vol, ln B0, ln moi, ln mu.
_L = np.log
LHS_LOWER = np.array([1.2, _L(1.5), _L(1.3), 1.2, 0.70, 1.0, _L(3), _L(1), _L(1e5), _L(1e-5), _L(1e-9)])
LHS_UPPER = np.array([4.0, _L(8), _L(7), 3.2, 1.00, 3.0, _L(30), _L(100), _L(1e7), _L(1e-3), _L(1e-7)])

#: Human-readable ranges of the parameter space.
PARAMETER_RANGES = {
    "kmax": (1.2, 4.0), "t_half": (1.5, 8.0), "dose_xMIC": (1.3, 7.0), "sigma": (1.2, 3.2),
    "g": (0.70, 1.00), "hill": (1.0, 3.0), "founders": (3, 30), "vol_mL": (1.0, 100.0),
    "B0_per_mL": (1e5, 1e7), "moi": (1e-5, 1e-3), "mu": (1e-9, 1e-7),
}


def decode(y) -> Condition:
    """Map a point of the transformed hypercube to a Condition."""
    return Condition(kmax=float(y[0]), t_half=float(np.exp(y[1])), dose_xMIC=float(np.exp(y[2])),
                     sigma=float(y[3]), g=float(y[4]), hill=float(y[5]), founders=int(round(np.exp(y[6]))),
                     vol_mL=float(np.exp(y[7])), B0_per_mL=float(np.exp(y[8])), moi=float(np.exp(y[9])),
                     mu=float(np.exp(y[10])))


def sample_conditions(n: int, seed: int) -> list[Condition]:
    """Draw ``n`` conditions by Latin hypercube sampling (scipy.stats.qmc) over the study's parameter space."""
    from scipy.stats import qmc

    Y = LHS_LOWER + qmc.LatinHypercube(d=11, seed=seed).random(n) * (LHS_UPPER - LHS_LOWER)
    return [decode(y) for y in Y]


#: A worked example in the middle of the parameter space.
EXAMPLE = Condition(kmax=2.5, t_half=3.0, dose_xMIC=3.0, sigma=2.0, g=0.9, hill=2.0, founders=10,
                    vol_mL=10.0, B0_per_mL=1e6, moi=1e-4, mu=1e-8)
