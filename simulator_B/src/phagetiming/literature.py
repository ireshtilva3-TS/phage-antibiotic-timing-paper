"""Growth-dependent phage life-history parameters.

The phage is parameterised with measurements of bacteriophage T4 on
*Escherichia coli* K-12 MG1655 grown in chemostats at eight dilution
(= growth) rates, Table 1 of

    Nabergoj D, Modic P, Podgornik A (2018). Effect of bacterial growth rate
    on bacteriophage population growth rate. MicrobiologyOpen 7(2):e00558.
    doi:10.1002/mbo3.558

Users who work with another phage-host pair should replace these four
arrays (see ``docs/MODEL.md``).
"""
from __future__ import annotations

import numpy as np

#: Host growth rate (chemostat dilution rate), per hour.
LIT_D = np.array([0.06, 0.13, 0.26, 0.50, 0.60, 0.73, 0.82, 0.98])
#: Adsorption constant, x 1e-9 mL per minute.
LIT_ADS = np.array([2.6, 2.0, 1.1, 0.81, 0.53, 0.42, 0.50, 0.52])
#: Latent period, minutes.
LIT_LAT = np.array([80.0, 60.0, 41.0, 36.0, 31.0, 29.0, 27.0, 27.0])
#: Burst size, plaque-forming units per infected cell.
LIT_BST = np.array([8.0, 13.0, 20.0, 33.0, 59.0, 66.0, 75.0, 89.0])

#: Adsorption rate at the fastest measured growth, mL per hour (3.12e-8).
PHI_FAST = LIT_ADS[-1] * 1e-9 * 60


def f_ads(gf):
    """Adsorption relative to fast growth at growth fraction ``gf`` (>= 1 when growth slows)."""
    return np.interp(gf, LIT_D, LIT_ADS) / LIT_ADS[-1]


def f_down(gf):
    """Stylised alternative in which adsorption *falls* as growth slows (sensitivity arm)."""
    return 1.0 - 0.5 * (1.0 - gf)


def f_bst(gf):
    """Burst size at growth fraction ``gf``."""
    return np.interp(gf, LIT_D, LIT_BST)


def f_lat(gf):
    """Latent period in hours at growth fraction ``gf``."""
    return np.interp(gf, LIT_D, LIT_LAT) / 60.0
