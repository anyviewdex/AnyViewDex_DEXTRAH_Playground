# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RL-Games."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import types
import pathlib

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent from RL-Games and collect Multi-View data.")
# parser.add_argument("--cpu", action="store_true", default=False, help="Use CPU pipeline.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument(
    "--use_last_checkpoint",
    action="store_true",
    help="When no checkpoint provided, use the last saved model. Otherwise use the best saved model.",
)

parser.add_argument("--record_mv_dir", type=str, default=None, help="Directory to save Multi-View CaPE data.")
parser.add_argument("--num_views", type=int, default=4, help="Total number of camera views per record step (1 Static + N Random).")
parser.add_argument("--record_interval", type=int, default=10, help="Record data every N steps.")
parser.add_argument("--yaw_left", type=float, default=-90.0, help="Maximum left yaw rotation in degrees.")
parser.add_argument("--yaw_right", type=float, default=30.0, help="Maximum right yaw rotation in degrees.")
parser.add_argument("--num_steps", type=int, default=50000, help="Total number of physics steps to run before terminating.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

if args_cli.record_mv_dir is not None:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""


import gymnasium as gym
import math
import torch
import numpy as np
import h5py

from rl_games.common import env_configurations, vecenv
from rl_games.common.player import BasePlayer
from rl_games.torch_runner import Runner

from isaaclab.utils.assets import retrieve_file_path

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry, parse_env_cfg
from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix
from pxr import UsdGeom

import dextrah_lab.tasks.dextrah_kuka_allegro.gym_setup
from dextrah_lab.distillation.rgb_augs import RgbAug

def main():
    """Play with RL-Games agent and gather Multi-View data."""
    # parse env configuration
    env_cfg = parse_env_cfg(
        args_cli.task,  device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    
    if args_cli.record_mv_dir is not None:
        env_cfg.distillation = True 
        env_cfg.disable_dome_light_randomization = False
        env_cfg.disable_arm_randomization = False
        env_cfg.disable_out_of_reach_done = True # Keep collecting even if it drops

    agent_cfg = load_cfg_from_registry(args_cli.task, "rl_games_cfg_entry_point")

    # wrap around environment for rl-games
    rl_device = agent_cfg["params"]["config"]["device"]
    clip_obs = agent_cfg["params"]["env"].get("clip_observations", math.inf)
    clip_actions = agent_cfg["params"]["env"].get("clip_actions", math.inf)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg)
    
    if args_cli.record_mv_dir is not None:
        num_teacher_obs = env.unwrapped.num_teacher_observations
        teacher_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(num_teacher_obs,))
        env.observation_space = teacher_space
        env.unwrapped.observation_space = teacher_space
        env.unwrapped.cfg.num_observations = num_teacher_obs      
        
        if hasattr(env.unwrapped, "single_observation_space"):
            if "policy" in env.unwrapped.single_observation_space.spaces:
                env.unwrapped.single_observation_space.spaces["policy"] = teacher_space
                
        original_get_obs = env.unwrapped._get_observations
        def patched_get_obs(self_ref):
            obs_dict = original_get_obs()
            if "expert_policy" in obs_dict:
                obs_dict["policy"] = obs_dict["expert_policy"]
            if "aux_info" in obs_dict:
                del obs_dict["aux_info"]
            return obs_dict
        
        env.unwrapped._get_observations = types.MethodType(patched_get_obs, env.unwrapped)

    # wrap around environment for rl-games
    env = RlGamesVecEnvWrapper(env, rl_device, clip_obs, clip_actions)

    # register the environment to rl-games registry
    # note: in agents configuration: environment name must be "rlgpu"
    vecenv.register(
        "IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs)
    )
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rl_games", agent_cfg["params"]["config"]["name"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    # find checkpoint
    if args_cli.checkpoint is None:
        # specify directory for logging runs
        run_dir = agent_cfg["params"]["config"].get("full_experiment_name", ".*")
        # specify name of checkpoint
        if args_cli.use_last_checkpoint:
            checkpoint_file = ".*"
        else:
            # this loads the best checkpoint
            checkpoint_file = f"{agent_cfg['params']['config']['name']}.pth"
        # get path to previous checkpoint
        resume_path = get_checkpoint_path(log_root_path, run_dir, checkpoint_file, other_dirs=["nn"])
    else:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    # load previously trained model
    agent_cfg["params"]["load_checkpoint"] = True
    agent_cfg["params"]["load_path"] = resume_path
    print(f"[INFO]: Loading model checkpoint from: {agent_cfg['params']['load_path']}")

    # set number of actors into agent config
    agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs
    # create runner from rl-games
    runner = Runner()
    runner.load(agent_cfg)
    # obtain the agent from the runner
    agent: BasePlayer = runner.create_player()
    agent.restore(resume_path)
    agent.reset()

    # reset environment
    obs = env.reset()
    if isinstance(obs, dict):
        obs = obs["obs"]
    # required: enables the flag for batched observations
    _ = agent.get_batch_size(obs, 1)
    # initialize RNN states if used
    if agent.is_rnn:
        agent.init_rnn()
    rgb_aug = None
    if args_cli.record_mv_dir is not None:
        os.makedirs(args_cli.record_mv_dir, exist_ok=True)
        assets_dir = os.path.join(str(pathlib.Path(__file__).parent.parent.resolve()), "assets", "background_imgs", "voc_resized")
        rgb_aug = RgbAug(
            device=args_cli.device,
            all_env_inds=torch.arange(env.unwrapped.num_envs, device=args_cli.device),
            use_stereo=False,
            background_cfg={
                "dir": assets_dir, "height": env.unwrapped.cfg.img_height, "width": env.unwrapped.cfg.img_width, "aug_prob": 0.5
            },
            color_cfg={
                "aug_prob": 1.0, "saturation_range": [0.5, 1.5], "contrast_range": [0.5, 1.5], "brightness_range": [0.5, 1.5], "hue_range": [-0.15, 0.15]
            },
            motion_blur_cfg={
                "aug_prob": 0.1, "kernel_sizes": [9, 11, 13, 15, 17], "angle_range": [0, 2*np.pi], "direction_range": [-1, 1]
            }
        )
    # simulate environment
    # note: We simplified the logic in rl-games player.py (:func:`BasePlayer.run()`) function in an
    #   attempt to have complete control over environment stepping. However, this removes other
    #   operations such as masking that is used for multi-agent learning by RL-Games.
    count = 0
    num_evals = args_cli.num_steps
    sr = torch.zeros(num_evals+1, device=args_cli.device, dtype=torch.float32)

    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # convert obs to agent format
            obs_tensor = agent.obs_to_torch(obs)
            # agent stepping
            actions = agent.get_action(obs_tensor, is_deterministic=False)
            # env stepping
            obs, _, dones, _ = env.step(actions)
            print("count", count, "sr: ", env.unwrapped.in_success_region.float().mean())
            sr[count] = env.unwrapped.in_success_region.float().mean()
            print(f"Step: {count:05d} | Success Rate: {sr[count]:.4f}")
            if args_cli.record_mv_dir is not None and count % args_cli.record_interval == 0:
                camera = env.unwrapped.scene.sensors.get("tiled_camera", None)
                if camera is not None:
                    rgb_views = []
                    pos_local_views = []
                    quat_views = []
                    yaw_offsets_deg = []
                    
                    env_origins = env.unwrapped.scene.env_origins.detach().cpu().numpy()
                    num_envs = env.unwrapped.num_envs
                    
                    # 1. Define the pivot (Object Spawn Center) in local space
                    pivot_local = np.array([env.unwrapped.cfg.x_center, env.unwrapped.cfg.y_center, 0.20])
                    pivot_world = pivot_local[None, :] + env_origins
                    pivot_world_tensor = torch.tensor(pivot_world, device=args_cli.device, dtype=torch.float32)
                    
                    # 2. Extract Static Camera Position and 2D Vector
                    static_cam_local = np.array(env.unwrapped.cfg.camera_pos)
                    vec_x = static_cam_local[0] - pivot_local[0]
                    vec_y = static_cam_local[1] - pivot_local[1]
                    static_cam_z = static_cam_local[2]
                    
                    up_axis = UsdGeom.GetStageUpAxis(camera.stage)
                    
                    # 3. Sweep across the views
                    for v in range(args_cli.num_views):
                        if v == 0:
                            # View 0 is ALWAYS the Static Camera
                            theta_deg = np.zeros(num_envs)
                        else:
                            # Views 1..N are Asymmetric Random Cameras
                            theta_deg = np.random.uniform(args_cli.yaw_left, args_cli.yaw_right, size=num_envs)
                        
                        theta_rad = theta_deg * (np.pi / 180.0)
                        
                        # Apply 2D Rotation to the Vector
                        new_vec_x = np.cos(theta_rad) * vec_x - np.sin(theta_rad) * vec_y
                        new_vec_y = np.sin(theta_rad) * vec_x + np.cos(theta_rad) * vec_y
                        
                        # Reconstruct new local coordinates
                        cam_x = pivot_local[0] + new_vec_x
                        cam_y = pivot_local[1] + new_vec_y
                        cam_z = np.full_like(cam_x, static_cam_z) # Z stays perfectly level
                        
                        cam_pos_local = np.stack([cam_x, cam_y, cam_z], axis=-1)
                        cam_pos_world = cam_pos_local + env_origins
                        
                        cam_pos_world_tensor = torch.tensor(cam_pos_world, device=args_cli.device, dtype=torch.float32)
                        
                        # Compute Look-At Quaternion (OpenGL) from camera to pivot
                        cam_quat_opengl_tensor = quat_from_matrix(
                            create_rotation_matrix_from_view(cam_pos_world_tensor, pivot_world_tensor, up_axis, device=args_cli.device)
                        )
                        
                        # Teleport USD Camera
                        camera._view.set_world_poses(
                            positions=cam_pos_world_tensor, 
                            orientations=cam_quat_opengl_tensor,
                            indices=env.unwrapped.robot._ALL_INDICES
                        )
                        env.unwrapped.sim.render()
                        camera.update(0.0, force_recompute=True)
                        
                        # Extract Image and Apply Augmentation
                        rgb = camera.data.output["rgb"].clone() / 255.0
                        depth = camera.data.output["depth"].clone()
                        
                        rgb_nchw = rgb.permute(0, 3, 1, 2)
                        bg_mask = depth > env.unwrapped.cfg.d_max * 10
                        bg_mask_nchw = bg_mask.permute(0, 3, 1, 2)
                        
                        rgb_aug.reset()
                        aug_rgb_nchw = rgb_aug.apply(rgb_nchw, bg_mask_nchw)
                        aug_rgb = (aug_rgb_nchw.permute(0, 2, 3, 1) * 255.0).to(torch.uint8)
                        
                        # Save Data to Lists
                        rgb_views.append(aug_rgb.cpu().numpy())
                        pos_local_views.append(cam_pos_local)
                        quat_views.append(cam_quat_opengl_tensor.cpu().numpy())
                        yaw_offsets_deg.append(theta_deg)
                    
                    # 4. Save to HDF5
                    # Extract physics state for ground truth
                    obj_pos_local = (env.unwrapped.object.data.root_pos_w - env.unwrapped.scene.env_origins).detach().cpu().numpy()
                    obj_quat = env.unwrapped.object.data.root_quat_w.detach().cpu().numpy()
                    robot_joints = env.unwrapped.robot.data.joint_pos[:, env.unwrapped.actuated_dof_indices].detach().cpu().numpy()
                    teacher_actions = actions.detach().cpu().numpy()

                    h5_path = os.path.join(args_cli.record_mv_dir, f"mv_data_step_{count:06d}.h5")
                    with h5py.File(h5_path, "w") as f:
                        # Imagery
                        f.create_dataset("rgb", data=np.array(rgb_views), compression="gzip", compression_opts=4)
                        # Camera Meta
                        f.create_dataset("cam_pos_local", data=np.array(pos_local_views))
                        f.create_dataset("cam_quat", data=np.array(quat_views))
                        f.create_dataset("yaw_offset_deg", data=np.array(yaw_offsets_deg))
                        # Physics Meta
                        f.create_dataset("object_pos_local", data=obj_pos_local)
                        f.create_dataset("object_quat", data=obj_quat)
                        f.create_dataset("robot_joint_pos", data=robot_joints)
                        f.create_dataset("teacher_action", data=teacher_actions)

                    print(f"   -> Saved Multi-View batch to {h5_path}")

            # perform operations for terminated episodes
            if len(dones) > 0:
                # reset rnn state for terminated episodes
                if agent.is_rnn and agent.states is not None:
                    for s in agent.states:
                        s[:, dones, :] = 0.0

            count += 1
            if count >= num_evals:
                print(f"[INFO] Completed {num_evals} steps. Terminating data collection.")
                break

    # close the simulator
    env.close()

    print("final sr: ", sr[num_evals-100:].mean())


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()

