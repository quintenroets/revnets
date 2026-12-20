from datetime import UTC, datetime
from functools import cached_property
from typing import cast

import torch
from package_utils.context import Context as Context_

from revnets.models import Path

from .config import Config
from .options import Options


class Context(Context_[Options, Config, None]):
    @cached_property
    def is_running_in_notebook(self) -> bool:
        try:
            get_ipython()  # type: ignore[name-defined]
            is_in_notebook = True  # pragma: nocover
        except NameError:
            is_in_notebook = False
        return is_in_notebook

    @property
    def output_path(self) -> Path:
        return self.config.experiment.path

    @property
    def results_path(self) -> Path:
        relative_path = self.output_path.relative_to(Path.config)
        timestamp = datetime.now(tz=UTC).strftime("%Y-%m-%d %H-%M-%S")
        path = Path.results / relative_path / f"{timestamp}.yaml"
        return cast("Path", path)

    @property
    def log_path(self) -> Path:
        return self.output_path / "logs"

    @property
    def log_path_str(self) -> str:
        return str(self.log_path)

    @cached_property
    def device(self) -> torch.device:
        name = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        return torch.device(name)

    @property
    def precision(self) -> int:
        return 32 if self.device.type == "mps" else self.config.precision

    @property
    def dtype(self) -> torch.dtype:
        match self.precision:  # pragma: nocover
            case 32:
                return torch.float32
            case 64:
                return torch.float64
            case _:
                message = f"Unsupported precision {self.precision}"
                raise ValueError(message)


context = Context(Options, Config, None)
