"""Check that the pinned simulator renders each task and confirms explicit layout IDs."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

for task in ("widowx_spoon_on_towel", "widowx_put_eggplant_in_basket"):
    env = simpler_env.make(task, max_episode_steps=60, control_freq=5)
    try:
        for layout in (0, 7):
            obs, info = env.reset(seed=9000 + layout, options={"obj_init_options": {"episode_id": layout}})
            assert info.get("episode_id") == layout, info.get("episode_id")
            image = get_image_from_maniskill2_obs_dict(env, obs)
            assert image.ndim == 3 and image.shape[-1] == 3, image.shape
            action = np.zeros(7, dtype=float)
            action[-1] = 1.0
            _, _, _, _, info = env.step(action)
            assert "success" in info
            print(task, layout, image.shape, image.dtype, bool(info["success"]), flush=True)
    finally:
        env.close()

