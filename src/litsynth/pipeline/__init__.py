"""End-to-end text-mining pipeline and its post-processing stages.

``run_pipeline`` runs everything for one dataset; the stage functions can also be
called on their own for an existing run (``litsynth temporal|diachronic|index``).
"""

from litsynth.pipeline.runner import PipelineOptions, run_pipeline

__all__ = ["PipelineOptions", "run_pipeline"]
