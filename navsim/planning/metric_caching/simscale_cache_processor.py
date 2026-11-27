from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor


class SimScalePDMMetricCacheProcessor(MetricCacheProcessor):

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
