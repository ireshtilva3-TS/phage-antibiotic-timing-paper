# Model description

Time is in hours. Phage are added at t = 0 and the antibiotic at t = d (the *delay*).
A well is **cleared** when no host cell of any type remains at the end time T (72 h by default).

## Host types

| Symbol | Type | Growth | Antibiotic kill | Phage infection |
|---|---|---|---|---|
| B | wild type | 1 | k_B(t) | yes |
| BA | drug-tolerant (MIC x8) | 1 | k_AR(t) | yes |
| BV | phage-resistant | g | sigma k_B(t) | no |
| BAV | both | g | sigma k_B(t) | no |

Growth is logistic: each type divides at rate v c (v = 1 per hour, c its relative growth) and dies from
crowding at rate v c N / K, where N is the total number of uninfected cells and K = 1e9 cells per mL x volume.
Mutation (rate mu per cell per hour) turns B into BA or BV, and BA or BV into BAV.
Initial state: N0 = B0 x volume wild-type cells, 3 drug-tolerant cells, `founders` phage-resistant cells,
and a Poisson(max(moi x N0, 1)) number of free phage.

## Antibiotic

A(t) = A0 exp(-ln 2 (t - d) / t_half) for t >= d, zero before. Kill rates follow a Hill curve,
k_B = kmax A^h / (A^h + 1) for wild type (MIC = 1) and k_AR = kmax A^h / (A^h + 8^h) for drug-tolerant cells.

## Phage

Free phage V adsorb to phage-sensitive cells (B, BA) at rate phi(t) V per cell. The adsorption rate,
burst size and latent period depend on the host growth fraction gf = 1 - N/K through the T4 / *E. coli*
K-12 measurements of Nabergoj et al. (2018) (`phagetiming.literature`), with
phi = 3.12e-8 mL/h / volume at fast growth. Infected cells pass through 4 latent stages
(an Erlang-distributed latent period) and then release their burst. Free phage decay at 0.1 per hour.
The model also contains an innate-immune term, which is switched off (gamma = 0) throughout.

## Stochastic simulation

`tau_leap` advances all wells together with a fixed step tau = 0.005 h. In each step the numbers of
births, deaths, infections, mutations and latent-stage transitions are Poisson draws; losses that would
exceed a population are scaled down so that counts stay non-negative. During development the simulator was
compared with an exact (Gillespie) simulation at reduced scale, and its clearing probabilities were checked for
step sizes down to 0.000625 h.

## Mean-field model and clearance law

`trajectory` integrates the deterministic counterpart of the same rates (LSODA, rtol 1e-8, atol 1e-10).
`clearance_law` uses this trajectory as the environment of every lineage and computes, from the backward
Kendall equation of a linear birth-death process,

    d ell / d s = (b - delta(s)) - b exp(ell),   ell(T) = 0,

the log-survival ell(t) of a single cell present at time t. The clearing probability is the probability that
every initial cell, every standing resistant cell and every new mutant lineage dies out (formula in the
`phagetiming.law` docstring).

## Dosing window

* **Phage take-off** (`phage_times`): first time the per-phage adsorption rate phi(t) V(t) of the drug-free
  mean-field well reaches 1 per hour. The **control time** is the first time it equals 1 - B/K.
* **Lower edge**: lo = max(take-off - 1.1 h, 0).
* **Upper edge** (`refined_edge`): latest delay at which the standing phage-resistant founders (growing as a
  Yule process at rate g until d, then a birth-death process under the decaying antibiotic) are all lost with
  probability >= 0.5.
* **Rule** (`window_rule`), with w = upper edge - lo: if 0.05 <= w < 0.6 h, add the antibiotic at
  max(lo - 0.5 h, 0); otherwise at lo + min(1.1 h, 0.1 w). Windows narrower than 0.05 h were not tested.

## Parameter space

`sample_conditions` draws Latin hypercube samples over the ranges in `PARAMETER_RANGES`
(log scale for t_half, dose, founders, volume, density, moi and mu).

## Known limitations

* All results are statements about the model. Nothing in this package has been fitted to or tested against
  laboratory time-kill data.
* The phage parameters are those of T4 on *E. coli* K-12; other phage-host pairs need their own tables.
* The clearance law replaces each well's phage trajectory by the single mean-field trajectory. In narrow
  bands of antibiotic delay ("dead zones") the stochastic simulator clears far fewer wells than the law
  predicts, because the outcome is set by well-to-well variation in the phage path that the mean-field
  environment does not carry. In the mean-field environment the phage-resistant population can also regrow
  deterministically from fractions of a cell. Use the stochastic simulator to check the law where it matters.
* The constant 1.1 h of the lower edge and the factor 0.1 of the rule were calibrated on simulated data and
  then tested on fresh simulated conditions drawn from the same parameter space.
