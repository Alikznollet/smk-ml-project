from pathlib import Path
import numpy as np
import stable_retro

from src.config import config as cfg
from src.utils.rom_tables import _AI_DATA, COURSE_NAMES, load_ai_targets
from src.utils.bev_minimap import ROAD_PHYSICS_BYTES

data_dir = Path("data").resolve()
stable_retro.data.Integrations.add_custom_path(str(data_dir))
targets = load_ai_targets(data_dir / "SuperMarioKart-Snes/rom.sfc")

states = cfg.list_states()
fixed_map: dict[int, int] = {}

print(f"{'State':<18} {'RAM':>3} {'CPs':>3} | {'Curr key':>8} {'OnRoad':>7} | {'Best key':>8} {'Len':>3} {'OnRoad':>7}")
print("-" * 72)

for state in states:
    env = stable_retro.make(
        game="SuperMarioKart-Snes",
        inttype=stable_retro.data.Integrations.CUSTOM,
        state=state,
        scenario=None,
    )
    env.reset()
    info = env.unwrapped.data.lookup_all()
    ram = env.unwrapped.get_ram()
    env.close()

    course = int(info["course"])
    total_cp = int(info.get("totalCheckpoints", -1))

    tile_map = ram[0x12800 : 0x12800 + 128 * 128].reshape(128, 128)
    phys_map = ram[0xB00 : 0xB00 + 256][tile_map]
    road_mask = np.isin(phys_map, list(ROAD_PHYSICS_BYTES))

    def score(k: int) -> tuple[bool, float]:
        recs = targets[k]
        on_road = sum(1 for r in recs if 0 <= r.x < 128 and 0 <= r.y < 128 and road_mask[r.y, r.x])
        return (len(recs) == total_cp, on_road / max(len(recs), 1))

    curr_on = score(course)[1] if course in targets else 0.0
    best_k = max(range(20), key=score)
    best_cp_ok, best_on = score(best_k)
    fixed_map[course] = best_k

    flag = "OK" if best_cp_ok else "LEN?"
    print(f"{state:<18} {course:>3} {total_cp:>3} | {course:>8} {curr_on*100:6.1f}% | {best_k:>8} {len(targets[best_k]):>3} {best_on*100:6.1f}% {flag}")

print("\n# Corrected _AI_DATA entries (RAM course -> (zones, targets, length)):")
for c in sorted(fixed_map):
    k = fixed_map[c]
    z, t, l = _AI_DATA[k]
    print(f"    {c}: (0x{z:X}, 0x{t:X}, {l}),  # {COURSE_NAMES.get(c, '?')} (was key {k})")
