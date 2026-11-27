import numpy as np
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.simulation.planner.pdm_planner.scoring.epdms_scorer import (
    EPDMSScorer,
)
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
    PDMSimulator,
)


class _EPDMSProposalScorerAdapter:

    def __init__(self, proposal_sampling: TrajectorySampling) -> None:
        self._scorer = EPDMSScorer(proposal_sampling=proposal_sampling)

    def score_proposals(self, *args, **kwargs) -> np.ndarray:
        rows = self._scorer.score_proposals(*args, **kwargs)
        return np.asarray(
            [float(row["pdm_score"].iloc[0]) for row in rows],
            dtype=np.float64,
        )


class EPDMSMetricCacheProcessor(MetricCacheProcessor):

    def __init__(
        self,
        cache_path: str,
        force_feature_computation: bool,
        proposal_sampling: TrajectorySampling,
    ) -> None:
        super().__init__(
            cache_path=cache_path,
            force_feature_computation=force_feature_computation,
            proposal_sampling=proposal_sampling,
            observation_mode="epdms",
        )
        self._pdm_closed._scorer = _EPDMSProposalScorerAdapter(
            proposal_sampling
        )
        self._pdm_closed._simulator = PDMSimulator(
            proposal_sampling=proposal_sampling,
            use_numpy_pinv=True,
        )
