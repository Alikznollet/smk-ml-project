import dearpygui.dearpygui as dpg
import numpy as np
from src.rendering.dpg_widget import DPGWidget

TERRAIN_MAP = {
    20: ("Unused Power-Up Square", (255, 235, 50)),   # Bright Yellow
    34: ("Deep Water", (20, 50, 180)),                # Dark Blue
    64: ("Main Road / Rainbow Road", (120, 120, 120)),# Asphalt Gray
    68: ("Bowser Castle", (110, 90, 100)),            # Dark Stone Red
    70: ("Doughnut Plains Track", (190, 150, 100)),   # Clay Brown
    74: ("Koopa Beach Sand", (240, 220, 150)),        # Sandy Yellow
    76: ("Choco Island Track", (140, 70, 20)),        # Chocolate Brown
    78: ("Rough Bit / Ice", (170, 190, 210)),         # Pale Icy Blue
    80: ("Choco Island Bridges", (160, 100, 50)),     # Wood Brown
    82: ("Choco Rough Track", (110, 50, 10)),         # Dark Chocolate
    84: ("Mario Circuit Off-Road", (150, 120, 70)),   # Dirt Brown
    86: ("Choco Island Off-Road", (80, 30, 0)),       # Deep Mud Brown
    88: ("Snow", (240, 240, 255)),                    # Bright White
    90: ("Grass / Bushes", (50, 200, 50)),            # Vibrant Green
    92: ("Shallow Water", (100, 180, 250)),           # Cyan / Light Blue
    94: ("Mud Puddle", (60, 40, 20))                  # Sludge Brown
}

class RamStateWidget(DPGWidget):
    """Reads raw SNES memory directly from the stable-retro info dict."""
    def __init__(self):
        self.tag_lap = f"ram_lap_{id(self)}"
        self.tag_coins = f"ram_coins_{id(self)}"
        self.tag_terrain = f"ram_terrain_{id(self)}"

    def build(self, parent_tag: str):
        with dpg.group(parent=parent_tag):
            dpg.add_text("SNES RAM STATE", color=(250, 200, 50))
            dpg.add_separator()
            with dpg.group(horizontal=True):
                dpg.add_text("Lap:", color=(150, 150, 150))
                dpg.add_text("--", tag=self.tag_lap)
                
                dpg.add_spacer(width=20)
                dpg.add_text("Coins:", color=(150, 150, 150))
                dpg.add_text("--", tag=self.tag_coins)

            with dpg.group(horizontal=True):
                dpg.add_text("Terrain State:", color=(150, 150, 150))
                dpg.add_text("UNKNOWN", tag=self.tag_terrain)
            dpg.add_spacer(height=10)

    def update(self, obs: np.ndarray, action: np.ndarray, info: dict, reward: float):
        dpg.set_value(self.tag_lap, str(info.get("lap", 128) - 127))
        dpg.set_value(self.tag_coins, str(info.get("coins", 0)))
        
        # SNES Mario Kart usually flags off-road vs on-track in the emulator data
        # If your retro data.json doesn't expose this yet, it will just default safely.
        terrain_val = info.get("surface", 0)
        terrain_str, color = TERRAIN_MAP.get(terrain_val, ("UNKNOWN", (255, 0, 0)))
        dpg.set_value(self.tag_terrain, terrain_str)
        dpg.configure_item(self.tag_terrain, color=color)
