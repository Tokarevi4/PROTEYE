from __future__ import annotations

from pathlib import Path

from proteye.utils.config import Config


class PathManager:
    """
    Centralized project path manager.
    """

    def __init__(self, config: Config) -> None:

        self.project_root = Path(__file__).resolve().parents[2]

        self.configs = self.project_root / "configs"
        self.data = self.project_root / "data"
        self.outputs = self.project_root / "outputs"
        self.docs = self.project_root / "docs"
        self.tests = self.project_root / "tests"
        self.notebooks = self.project_root / "notebooks"
        self.experiments = self.project_root / "experiments"

        self.raw_data = self.data / "raw"
        self.interim_data = self.data / "interim"
        self.processed_data = self.data / "processed"
        self.datasets = self.data / "datasets"
        self.cache = self.data / "cache"

        self.checkpoints = self.outputs / "checkpoints"
        self.logs = self.outputs / "logs"
        self.tensorboard = self.outputs / "tensorboard"
        self.wandb = self.outputs / "wandb"
        self.predictions = self.outputs / "predictions"
        self.reports = self.outputs / "reports"
        self.figures = self.outputs / "figures"

        self._create_directories()

    def _create_directories(self) -> None:
        """
        Ensure that all output directories exist.
        """

        directories = (
            self.outputs,
            self.checkpoints,
            self.logs,
            self.tensorboard,
            self.wandb,
            self.predictions,
            self.reports,
            self.figures,
            self.cache,
        )

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)