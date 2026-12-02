"""MosaicSurv with event-weighted Cox supervision over comparable subsets."""

from models.ablation_models.model_mosaic_surv import MosaicSurv


class MosaicSurvEventCox(MosaicSurv):
    """Use event-weighted Cox supervision over comparable observed subsets."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._event_weighted_active = True
