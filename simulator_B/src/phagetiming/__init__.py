"""phagetiming: stochastic and semi-analytic models of phage-antibiotic dosing order and timing."""
from .law import LawResult, clearance_law, kendall_survival
from .literature import PHI_FAST
from .meanfield import PhageTimes, Trajectory, phage_times, trajectory
from .parameters import EXAMPLE, PARAMETER_RANGES, Condition, decode, sample_conditions
from .stats import auc, wilson_interval
from .stochastic import ClearanceResult, simulate_wells, tau_leap
from .window import WindowRecommendation, refined_edge, window_rule

__version__ = "1.0.0"

__all__ = [
    "Condition", "EXAMPLE", "PARAMETER_RANGES", "decode", "sample_conditions",
    "tau_leap", "simulate_wells", "ClearanceResult",
    "trajectory", "Trajectory", "phage_times", "PhageTimes",
    "clearance_law", "LawResult", "kendall_survival",
    "refined_edge", "window_rule", "WindowRecommendation",
    "wilson_interval", "auc", "PHI_FAST", "__version__",
]
