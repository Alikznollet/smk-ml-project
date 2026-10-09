import json
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path

class ObservationType(Enum):
  IMAGE = "IMAGE"
  RAM = "RAM"
  BOTH = "BOTH"

@dataclass
class ExperimentConfig:
  wrappers: list[str]
  total_timesteps_trained: int = 0

  def save(self, filepath: Path | str) -> None:
    with open(filepath, "w") as f:
      json.dump(asdict(self), f, indent=4)

  @classmethod
  def load(cls, filepath: Path | str) -> "ExperimentConfig":
    with open(filepath, "r") as f:
      data = json.load(f)

    if "observation_type" in data:
      data["observation_type"] = ObservationType(data["observation_type"])

    return cls(**data)

