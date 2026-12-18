from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

cfg = load_cfg_from_registry("Isaac-Velocity-Rough-Sagittarius-NP3O-v0", "env_cfg_entry_point")
for name in dir(cfg.rewards):
    t = getattr(cfg.rewards, name)
    if hasattr(t, "weight") and hasattr(t, "func"):
        print(f"RESULT {name:<22s} weight={t.weight:<10} func={getattr(t.func, '__name__', t.func)}  {t.params}")
print("RESULT done")
app.close()
