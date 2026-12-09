import dearpygui.dearpygui as dpg
import numpy as np
from abc import ABC, abstractmethod
from enum import Enum
import cv2
import src.config.config as cfg
import datetime

class Dock(Enum):
	GAME = "col_game"
	TELEMETRY = "col_telemetry"

class DPGWidget(ABC):
	@abstractmethod
	def build(self, parent_tag: str):
		pass

	def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
		pass
