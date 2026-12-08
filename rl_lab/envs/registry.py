"""Task name -> env, imported lazily so each task pulls in only its own simulator."""

TASKS = ("cube", "drill")


def make_env(task, num_envs, ignore_terminations=False, render_res=None, reach="surface"):
    """reach: the drill's reach reward, to the nearest superquadric surface or to the nearest feasible grasp."""
    if task == "cube":
        from rl_lab.envs.genesis_pick_cube import FrankaPickCubeEnv

        return FrankaPickCubeEnv(num_envs, ignore_terminations=ignore_terminations, render_res=render_res)
    if task == "drill":
        from rl_lab.envs.genesis_place_drill import FrankaPlaceDrillEnv

        return FrankaPlaceDrillEnv(num_envs, ignore_terminations=ignore_terminations, render_res=render_res, reach=reach)
    raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")
