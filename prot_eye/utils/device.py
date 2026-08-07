from __future__ import annotations

import torch


class DeviceManager:
    """
    Manage compute device selection.
    """

    def __init__(self, preferred: str = "auto") -> None:

        self.device = self._select_device(preferred)

    @staticmethod
    def _select_device(preferred: str) -> torch.device:

        preferred = preferred.lower()

        if preferred == "cpu":
            return torch.device("cpu")

        if preferred == "cuda":

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available.")

            return torch.device("cuda")

        if preferred == "mps":

            if not torch.backends.mps.is_available():
                raise RuntimeError("Apple MPS is not available.")

            return torch.device("mps")

        # Automatic selection

        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    def __str__(self) -> str:

        return str(self.device)