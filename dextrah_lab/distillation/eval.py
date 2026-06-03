"""Script to evaluate a student policy checkpoint.

This script provides functionality to evaluate a trained student policy in the Dextrah environment.
It supports both mono and stereo vision models, with options for data recording and video creation.
Please check the README for example usage.

Data Recording:
    When --record_data is enabled, the script will:
    - Create a timestamped directory for each run
    - Save data in HDF5 format with associated YAML metadata
    - Optionally create MP4 videos from recorded frames
    - Disable environment randomization for consistent recording
    - Record observations, actions, and object positions

Output Structure:
    save_dir/
    └── recorded_data_YYYYMMDD_HHMMSS/
        ├── data/
        │   ├── data_0.h5
        │   ├── data_0.yaml
        │   └── ...
        └── videos/
            ├── env_0_file_0.mp4
            └── ...
"""

import argparse
import sys
import torch
import numpy as np
from scipy.spatial.transform import Rotation as R
import wandb
import matplotlib.pyplot as plt

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Evaluate a student policy checkpoint.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during evaluation.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to the student policy checkpoint")
parser.add_argument("--num_episodes", type=int, default=10, help="Number of episodes to evaluate")
parser.add_argument("--save_dir", type=str, default="eval_results", help="Directory to save evaluation results")
parser.add_argument("--record_data", action="store_true", default=False, help="Record data during evaluation")
parser.add_argument("--max_records_per_file", type=int, default=100, help="Maximum number of steps to record in a single file")
parser.add_argument("--create_video", action="store_true", default=False, help="Create videos for the recorded data")
parser.add_argument("--angle_step", type=int, default=30, help="Step size in degrees for the camera rotation sweep.")
parser.add_argument("--plot_success", action="store_true", default=False, help="Plot 3D visualization of the success region.")
parser.add_argument("--use_wandb", action="store_true", default=False, help="Log results to wandb")
parser.add_argument("--blackcam", action="store_true", default=False, help="Ablation: Send black images instead of camera images to the policy.")
parser.add_argument("--noisecam", action="store_true", default=False, help="Ablation: Send noise instead of camera images to the policy.")
parser.add_argument("--cam_height_offset", type=float, default=0.0, help="Offset to increment/decrement camera height (Z-coordinate).")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)

# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True


# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import pathlib
import torch
import numpy as np
from datetime import datetime
import yaml
import gymnasium as gym
import glob
from torchvision import transforms
from PIL import Image

from rl_games.algos_torch import model_builder
from rl_games.algos_torch.model_builder import ModelBuilder

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import the task setup
import dextrah_lab.tasks.dextrah_kuka_allegro.gym_setup  # noqa: F401

from dextrah_lab.distillation.a2c_with_aux_depth import A2CBuilder as A2CWithAuxDepthBuilder
from dextrah_lab.distillation.a2c_with_aux_cnn import A2CBuilder as A2CWithAuxCNNBuilder
from dextrah_lab.distillation.a2c_with_aux_cnn_stereo import A2CBuilder as A2CWithAuxCNNStereoBuilder
from dextrah_lab.distillation.a2c_with_aux_cnn_stereo_recon import A2CBuilder as A2CWithAuxCNNStereoReconBuilder
from dextrah_lab.distillation.a2c_with_pretrain import A2CBuilder as A2CWithPretrainBuilder
from dextrah_lab.distillation.a2c_stereo_transformer import A2CBuilder as A2CStereoTransformerBuilder
from dextrah_lab.distillation.a2c_mono_resnet import A2CBuilder as A2CMonoResnetBuilder
from dextrah_lab.distillation.a2c_mono_transformer import A2CBuilder as A2CMonoTransformerBuilder

from rgb_augs import RgbAug

from dextrah_lab.distillation.data_recorder import DataRecorder

def adjust_state_dict_keys(checkpoint_state_dict, model_state_dict):
    """Adjust state dict keys to match model architecture."""
    adjusted_state_dict = {}
    for key, value in checkpoint_state_dict.items():
        if key in model_state_dict:
            adjusted_state_dict[key] = value
        else:
            parts = key.split(".")
            new_key_with_orig_mod = None
            parts.insert(2, "_orig_mod")

            new_key_with_orig_mod = ".".join(parts)
            if new_key_with_orig_mod in model_state_dict:
                adjusted_state_dict[new_key_with_orig_mod] = value
            else:
                key_no_orig_mod = key.replace("_orig_mod.", "")
                if key_no_orig_mod in model_state_dict:
                    adjusted_state_dict[key_no_orig_mod] = value
                else:
                    print(f"Could not match key: {key} -> {new_key_with_orig_mod}")
                    adjusted_state_dict[key] = value
    return adjusted_state_dict

def update_camera_pose(ov_env, env_cfg, angle_deg, cam_height_offset=0.0, dist_scale=1.0, lookat_noise=np.zeros(3)):
    """Updates the environment's camera pose by rotating, scaling distance, and adding noise."""   
    import torch
    from isaaclab.utils.math import quat_mul
    from scipy.spatial.transform import Rotation as R
    
    ov_env.cfg.view_invariant_training = False
    
    # Disable camera randomization to prevent gimbal lock instability during angle sweeps
    ov_env.cfg.camera_rand_rot_range = 0.0
    ov_env.cfg.camera_rand_pos_range = 0.0

    # 1. Define base pivot (where object normally is)
    base_pivot = np.array([env_cfg.x_center, env_cfg.y_center, 0.20])
    
    # Calculate vector from base pivot to static camera
    static_cam_local = np.array(env_cfg.camera_pos)
    vec_x = static_cam_local[0] - base_pivot[0]
    vec_y = static_cam_local[1] - base_pivot[1]
    vec_z = static_cam_local[2] - base_pivot[2]
    
    # Scale distance
    vec_x *= dist_scale
    vec_y *= dist_scale
    vec_z *= dist_scale
    
    # 2. Sweep the camera position
    theta_rad = np.deg2rad(angle_deg)
    new_vec_x = np.cos(theta_rad) * vec_x - np.sin(theta_rad) * vec_y
    new_vec_y = np.sin(theta_rad) * vec_x + np.cos(theta_rad) * vec_y
    
    # Calculate new XYZ position
    static_cam_z = base_pivot[2] + vec_z + cam_height_offset
    new_pos = np.array([base_pivot[0] + new_vec_x, base_pivot[1] + new_vec_y, static_cam_z])

    # To simulate lookat_noise without altering rotation convention, shift camera in opposite direction
    new_pos -= lookat_noise

    # 3. Exact rotation sweep from training using quat_mul around Z
    orig_rot = torch.tensor(env_cfg.camera_rot, device=ov_env.device, dtype=torch.float32).unsqueeze(0)
    half_theta = torch.tensor([theta_rad / 2.0], device=ov_env.device, dtype=torch.float32)
    sweep_quat = torch.zeros((1, 4), device=ov_env.device, dtype=torch.float32)
    sweep_quat[:, 0] = torch.cos(half_theta)  # w
    sweep_quat[:, 3] = torch.sin(half_theta)  # z

    cam_quat_ros = quat_mul(sweep_quat, orig_rot)

    d_xy = np.sqrt(vec_x**2 + vec_y**2)
    orig_pitch = np.arctan2(static_cam_local[2] - base_pivot[2], d_xy)
    new_pitch = np.arctan2(static_cam_z - base_pivot[2], d_xy)
    
    total_pitch_rad = orig_pitch - new_pitch

    half_pitch = torch.tensor([total_pitch_rad / 2.0], device=ov_env.device, dtype=torch.float32)
    pitch_quat = torch.zeros((1, 4), device=ov_env.device, dtype=torch.float32)
    pitch_quat[:, 0] = torch.cos(half_pitch)
    pitch_quat[:, 1] = torch.sin(half_pitch)  
    
    cam_quat_ros = quat_mul(cam_quat_ros, pitch_quat)[0]

    # Convert ROS quaternion (w, x, y, z) to scipy (x, y, z, w) and then to Euler XYZ
    cam_quat_ros_scipy = cam_quat_ros[[1, 2, 3, 0]].cpu().numpy()
    new_rot_eul = R.from_quat(cam_quat_ros_scipy).as_euler('xyz', degrees=True)[None, :]

    # Apply to Isaac/Omniverse environment variables
    ov_env.camera_pos_orig = torch.tensor(new_pos, dtype=torch.float32, device=ov_env.device).unsqueeze(0)
    ov_env.camera_rot_eul_orig = new_rot_eul
    
    new_tf = np.eye(4)
    new_tf[:3, :3] = R.from_quat(cam_quat_ros_scipy).as_matrix()
    new_tf[:3, 3] = new_pos
    ov_env.camera_pose = np.tile(new_tf, (ov_env.num_envs, 1, 1))

class PolicyEvaluator:
    def __init__(self, env, config, checkpoint_path, save_dir=None, record_data=False, max_records_per_file=10, create_video=True, blackcam=False, noisecam=False):
        self.env = env
        self.ov_env = env.env
        self.num_envs = self.ov_env.num_envs
        self.num_actions = self.ov_env.num_actions
        self.device = torch.device("cuda:0")
        self.config = config
        self.checkpoint_path = checkpoint_path
        self.record_data = record_data
        self.blackcam = blackcam
        self.noisecam = noisecam

        
        # Initialize video recorder if needed
        if self.record_data and save_dir is not None:
            self.data_recorder = DataRecorder(
                save_dir=save_dir,
                num_envs=self.num_envs,
                img_height=self.ov_env.cfg.img_height,
                img_width=self.ov_env.cfg.img_width,
                stereo=self.ov_env.simulate_stereo,
                max_records_per_file=max_records_per_file,
                create_video=create_video
            )
        else:
            self.data_recorder = None
        
        # Load network parameters
        self.network_params = self.load_param_dict(self.config["student"]["cfg"])["params"]
        self.network = self.load_networks(self.network_params)
        
        # Model configuration
        self.value_size = 1
        self.horizon_length = self.network_params["config"]["horizon_length"]
        self.normalize_value = self.network_params["config"]["normalize_value"]
        self.normalize_input = self.network_params["config"]["normalize_input"]
        
        # Initialize model
        self.model_config = {
            "actions_num": self.num_actions,
            "input_shape": (self.ov_env.num_observations,),
            "batch_size": self.num_envs,
            "num_seqs": self.num_envs,
            "value_size": self.value_size,
            'normalize_value': self.normalize_value,
            'normalize_input': self.normalize_input,
        }
        
        self.model = self.network.build(self.model_config).to(self.device)
        self.load_checkpoint(checkpoint_path)
        
        # Check for auxiliary tasks
        if hasattr(self.model.a2c_network, "is_aux") and self.model.a2c_network.is_aux:
            self.is_aux = True
            print("USING AUX")
        else:
            self.is_aux = False
        
        # Initialize tensors
        self.prev_actions = torch.zeros((self.num_envs, self.num_actions), dtype=torch.float32).to(self.device)
        self.is_rnn = self.model.is_rnn()
        if self.is_rnn:
            # Set sequence length to 1 for evaluation, matching distillation.py
            self.seq_length = 1
            # Initialize RNN states as a tuple of tensors
            self.hidden_states = tuple(s.to(self.device) for s in self.model.get_default_rnn_state())
        
        # Initialize metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rates = []
        self.per_env_rewards_log   = []   
        self.per_env_lengths_log   = []   
        self.per_env_success_log   = [] 
        
        # Initialize observation buffers
        if self.ov_env.simulate_stereo:
            self.rgb_buffers_left = torch.zeros(
                (self.num_envs, 3, self.ov_env.cfg.img_height, self.ov_env.cfg.img_width)
            ).to(self.device)
            self.rgb_buffers_right = torch.zeros(
                (self.num_envs, 3, self.ov_env.cfg.img_height, self.ov_env.cfg.img_width)
            ).to(self.device)
        else:
            self.rgb_buffers = torch.zeros(
                (self.num_envs, 3, self.ov_env.cfg.img_height, self.ov_env.cfg.img_width)
            ).to(self.device)
            
        # Initialize RGB augmentation if needed
        if self.ov_env.cfg.img_aug_type == "rgb":
            self._setup_rgb_augmentation()
            
    def _setup_rgb_augmentation(self):
        """Initialize RGB augmentation with zero probabilities for evaluation."""
        # Set all augmentation probabilities to 0 for evaluation
        rgb_aug_prob = 0.0
        color_aug_prob = 0.0
        motion_blur_prob = 0.0
        
        self.rgb_aug = RgbAug(
            device=self.device,
            all_env_inds=self.ov_env.robot._ALL_INDICES,
            use_stereo=self.ov_env.simulate_stereo,
            background_cfg={
                "dir": os.path.join(
                    str(pathlib.Path(__file__).parent.parent.resolve()),
                    "assets", "background_imgs", "voc_resized"
                ),
                "height": self.ov_env.cfg.img_height,
                "width": self.ov_env.cfg.img_width,
                "aug_prob": rgb_aug_prob
            },
            color_cfg={
                "aug_prob": color_aug_prob,
                "saturation_range": [0.5, 1.5],
                "contrast_range": [0.5, 1.5],
                "brightness_range": [0.5, 1.5],
                "hue_range": [-0.15, 0.15]
            },
            motion_blur_cfg={
                "aug_prob": motion_blur_prob,
                "kernel_sizes": [9, 11, 13, 15, 17],
                "angle_range": [0, 2*np.pi],
                "direction_range": [-1, 1]
            }
        )
        
        # Load background images (needed for augmentation structure)
        voc_imgs_dir = os.path.join(
            str(pathlib.Path(__file__).parent.parent.resolve()),
            "assets", "background_imgs", "voc_resized"
        )
        voc_imgs = glob.glob(os.path.join(voc_imgs_dir, "*.jpg"))[:10]
        self.background_imgs = [
            Image.open(img_name).convert("RGB")
            for img_name in voc_imgs
        ]
        self.background_img_transform = transforms.Compose([
            transforms.ToTensor()
        ])

    def load_checkpoint(self, checkpoint_path):
        """Load model weights from checkpoint."""
        weights = torch.load(checkpoint_path, map_location=self.device)
        if "model" in weights:
            weights["model"] = adjust_state_dict_keys(
                weights["model"],
                self.model.state_dict()
            )
            self.model.load_state_dict(weights["model"])
        else:
            self.model.load_state_dict(weights)
            
        if self.normalize_input and 'running_mean_std' in weights:
            self.model.running_mean_std.load_state_dict(weights["running_mean_std"])
            
    def get_actions(self, obs):
        # 1. We trained with prev_actions ALWAYS zero (due to a bug in distillation.py)
        # So we must pass zeros here to stay in-distribution!
        dummy_prev_actions = torch.zeros((self.num_envs, self.num_actions), dtype=torch.float32, device=self.device)

        batch_dict = {
            "is_train": False,
            "obs": obs[self.config["student"]["obs_type"]],
            "prev_actions": dummy_prev_actions,  # Passed zeros!
            "finetune_backbone": False
        }

        if self.is_rnn:
            batch_dict["rnn_states"] = self.hidden_states
            batch_dict["seq_length"] = 1
            batch_dict["rnn_masks"] = None

        def apply_cam_ablation(cam_tensor):
            if self.blackcam:
                return torch.zeros_like(cam_tensor)
            if self.noisecam:
                return torch.randn_like(cam_tensor)
            return cam_tensor

        # 2. Map standard RGB observation if view_invariant_training is False
        if "img_random" in obs:
            batch_dict["img"] = apply_cam_ablation(obs["img_random"])
            batch_dict["rgb"] = apply_cam_ablation(obs["img_random"])
        elif "rgb" in obs:
            batch_dict["img"] = apply_cam_ablation(obs["rgb"])
            batch_dict["rgb"] = apply_cam_ablation(obs["rgb"])
            
        if "img_left" in obs:
            batch_dict["img_left"] = apply_cam_ablation(obs["img_left"])
            batch_dict["img_right"] = apply_cam_ablation(obs["img_right"])

        # MATCH DISTILLATION: Use bfloat16 autocast to match training precision
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            res_dict = self.model(batch_dict)
        
        if self.is_rnn:
            if self.is_aux:
                self.hidden_states = tuple(s.detach() for s in res_dict["rnn_states"][0])
            else:
                self.hidden_states = tuple(s.detach() for s in res_dict["rnn_states"])
        
        # 3. Deterministic actions without jitter
        mus = res_dict["mus"]
        selected_action = mus.squeeze()
        selected_action = torch.clamp(selected_action, -1., 1.)
        
        return selected_action.detach()
    def evaluate(self, num_episodes):
        """Evaluate the policy for specified number of episodes."""
        self.model.eval()
        for episode in range(num_episodes):
            obs = self.env.reset()[0]
            per_env_reward  = torch.zeros(self.num_envs, device=self.device)
            per_env_length  = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)
            max_steps = self.ov_env.max_episode_length  # Isaac Lab exposes this
            step = 0
            per_env_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            terminated      = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.env_counter = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)
            if self.is_rnn:
                self.hidden_states = tuple(
                    s.to(self.device) for s in self.model.get_default_rnn_state()
                )

            while not terminated.all() and step < max_steps:
                step += 1
                if step % 50 == 0:
                    print(f"  [Episode {episode+1}] step={step}  "
                        f"terminated={terminated.sum().item()}/{self.num_envs}  "
                        f"newly_done this step={newly_done.sum().item() if step > 1 else 0}")
                with torch.no_grad():
                    action = self.get_actions(obs)
                obs, reward, out_of_reach, timed_out, info = self.env.step(action)
                newly_done = (out_of_reach | timed_out) & ~terminated
                per_env_success |= self.ov_env.in_success_region & ~terminated
                active = ~terminated
                per_env_reward[active] += reward[active]
                per_env_length[active] += 1
                terminated |= newly_done
                self.env_counter[active] += 1
                if self.record_data and self.data_recorder is not None:
                    self.data_recorder.record_step(obs, action, reward, newly_done, self.prev_actions)

                if newly_done.any():
                    done_indices = newly_done.nonzero(as_tuple=False).squeeze(-1)
                    if self.is_rnn:
                        hidden_states_list = list(self.hidden_states)
                        for s in hidden_states_list:
                            s[:, done_indices] *= 0.0
                        self.hidden_states = tuple(hidden_states_list)
                    if self.ov_env.simulate_stereo:
                        self.rgb_buffers_left[newly_done]  = 0.0
                        self.rgb_buffers_right[newly_done] = 0.0
                    elif hasattr(self, "rgb_buffers"):
                        self.rgb_buffers[newly_done] = 0.0

                    if self.ov_env.cfg.img_aug_type == "rgb":
                        self.rgb_aug.reset(done_indices)
                    self.env_counter[newly_done] = 0
            if (self.record_data and self.data_recorder is not None
                    and self.data_recorder.recording_step_counter > 0):
                self.data_recorder.save_and_create_videos()

            if not terminated.all():
                still_active = ~terminated
                print(f"  [Warning] {still_active.sum().item()} envs hit max_steps "
                    f"without a done flag — counting their current state.")
                per_env_success |= self.ov_env.in_success_region & still_active
            episode_reward  = per_env_reward.mean().item()
            episode_length  = per_env_length.float().mean().item()
            success_rate    = per_env_success.float().mean().item()
            self.per_env_rewards_log.append(per_env_reward.cpu())
            self.per_env_lengths_log.append(per_env_length.cpu())
            self.per_env_success_log.append(per_env_success.cpu())
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            self.success_rates.append(success_rate)
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"  Reward  (mean over envs): {episode_reward:.2f}")
            print(f"  Length  (mean over envs): {episode_length:.1f}  "
                f"[min={per_env_length.min().item()}  max={per_env_length.max().item()}]")
            print(f"  Success (fraction of envs that ever reached region): {success_rate:.2f}")
            print("-" * 50)
        all_rewards  = torch.stack(self.per_env_rewards_log)   # (E, N)
        all_lengths  = torch.stack(self.per_env_lengths_log)   # (E, N)
        all_success  = torch.stack(self.per_env_success_log)   # (E, N) bool
        print("\n══ Evaluation Results ══")
        print(f"  Mean reward  : {all_rewards.mean():.2f} ± {all_rewards.std():.2f}")
        print(f"  Mean length  : {all_lengths.float().mean():.1f} ± {all_lengths.float().std():.1f}")
        print(f"  Success rate : {all_success.float().mean():.3f}  "
            f"(per-episode mean ± std: "
            f"{np.mean(self.success_rates):.3f} ± {np.std(self.success_rates):.3f})")
        never_succeeded = (~all_success.any(dim=0)).nonzero(as_tuple=False).squeeze(-1)
        if len(never_succeeded):
            print(f"  Envs that never succeeded across all episodes: {never_succeeded.tolist()}")
        
    def load_networks(self, params):
        """Load network builder."""
        builder = ModelBuilder()
        return builder.load(params)
        
    def load_param_dict(self, cfg_path):
        """Load network parameters from config file."""
        with open(cfg_path, 'r') as f:
            config = yaml.safe_load(f)
        return config

@hydra_task_config(args_cli.task, "rl_games_cfg_entry_point")
def main(env_cfg, agent_cfg: dict):
    """Main evaluation function."""
    # Set up environment
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.view_invariant_training = False
        
    # Disable reset and randomization for data recording
    if args_cli.record_data:
      env_cfg.disable_out_of_reach_done = True
      env_cfg.disable_arm_randomization = True
      env_cfg.disable_dome_light_randomization = True

    # Create environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    
    # Set up student configuration
    parent_path = str(pathlib.Path(__file__).parent.parent.parent.resolve())
    agent_cfg_folder = "dextrah_lab/tasks/dextrah_kuka_allegro/agents"
    
    if env.env.simulate_stereo:
        student_cfg = os.path.join(
            parent_path,
            agent_cfg_folder,
            "rl_games_ppo_stereo_transformer.yaml"
        )
    else:
        student_cfg = os.path.join(
            parent_path,
            agent_cfg_folder,
            # "rl_games_ppo_mono_transformer.yaml"
            "rl_games_mono_dinov3.yaml" 
        )
    
    # Register network builders
    model_builder.register_network("a2c_aux_depth_enc", A2CWithAuxDepthBuilder)
    model_builder.register_network("a2c_aux_cnn_net", A2CWithAuxCNNBuilder)
    model_builder.register_network("a2c_aux_cnn_net_stereo", A2CWithAuxCNNStereoBuilder)
    model_builder.register_network("a2c_aux_cnn_net_stereo_recon", A2CWithAuxCNNStereoReconBuilder)
    model_builder.register_network("a2c_aux_pretrain", A2CWithPretrainBuilder)
    model_builder.register_network("a2c_stereo_transformer", A2CStereoTransformerBuilder)
    model_builder.register_network("a2c_mono_resnet", A2CMonoResnetBuilder)
    model_builder.register_network("a2c_mono_transformer", A2CMonoTransformerBuilder)
    model_builder.register_network("a2c_dinov3_backbone", A2CMonoResnetBuilder)
    # Create evaluator
    config = {
        "student": {
            "cfg": student_cfg,
            "obs_type": "policy",
        }
    }
    
    evaluator = PolicyEvaluator(
        env=env,
        config=config,
        checkpoint_path=args_cli.checkpoint,
        save_dir=args_cli.save_dir,
        record_data=args_cli.record_data,
        max_records_per_file=args_cli.max_records_per_file,
        create_video=args_cli.create_video,  # Use the video flag to control video creation
        blackcam=args_cli.blackcam,
        noisecam=args_cli.noisecam
    )
    
    # Create save directory
    os.makedirs(args_cli.save_dir, exist_ok=True)
    
    # Run evaluation
    angles = list(range(0, 360, args_cli.angle_step))
    overall_results = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_name = os.path.basename(args_cli.checkpoint)
    
    if args_cli.use_wandb:
        wandb.init(
            project="dextrah-eval", 
            entity="rocon-rrc-iiit-hyderabad", 
            name=f"eval_{checkpoint_name}_{timestamp}",
            config={
                "checkpoint": args_cli.checkpoint,
                "num_episodes": args_cli.num_episodes,
                "angle_step": args_cli.angle_step,
                "num_envs": env.env.num_envs,
            }
        )
    for angle in angles:
        print(f"\n========== EVALUATING CAMERA ANGLE: {angle}° ==========")
        update_camera_pose(env.env, env_cfg, angle, args_cli.cam_height_offset)
        
        evaluator.episode_rewards = []
        evaluator.episode_lengths = []
        evaluator.success_rates = []
        evaluator.per_env_rewards_log = []
        evaluator.per_env_lengths_log = []
        evaluator.per_env_success_log = []
        
        evaluator.evaluate(args_cli.num_episodes)
        
        overall_results[angle] = {
            "episode_rewards" : evaluator.episode_rewards.copy(),
            "episode_lengths" : evaluator.episode_lengths.copy(),
            "success_rates"   : evaluator.success_rates.copy(),
            "mean_reward"     : np.mean(evaluator.episode_rewards),
            "std_reward"      : np.std(evaluator.episode_rewards),
            "mean_length"     : np.mean(evaluator.episode_lengths),
            "std_length"      : np.std(evaluator.episode_lengths),
            "mean_success"    : np.mean(evaluator.success_rates),
            "std_success"     : np.std(evaluator.success_rates),
            "per_env_rewards" : torch.stack(evaluator.per_env_rewards_log).numpy(),
            "per_env_lengths" : torch.stack(evaluator.per_env_lengths_log).numpy(),
            "per_env_success" : torch.stack(evaluator.per_env_success_log).numpy(),
        }

    results = overall_results
    print("\n--- Generating Success vs Angle Plot ---")
    angles_deg = np.array(sorted(overall_results.keys()))
    success = np.array([overall_results[a]['mean_success'] for a in angles_deg])
    
    # Close the loop for the polar plot
    angles_rad = np.deg2rad(angles_deg)
    angles_rad = np.append(angles_rad, angles_rad[0])
    success = np.append(success, success[0])
    
    plt.figure()
    ax = plt.subplot(111, polar=True)
    ax.plot(angles_rad, success, marker='o', linewidth=2)
    ax.fill(angles_rad, success, alpha=0.2)
    ax.set_title("Success Distribution Across Angles", pad=20)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    
    plot_path = os.path.join(args_cli.save_dir, f"success_vs_angle_360_{checkpoint_name}_{timestamp}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    results_file = os.path.join(args_cli.save_dir, f"eval_results_360_{checkpoint_name}_{timestamp}.npy")
    np.save(results_file, overall_results)
    
    if args_cli.use_wandb:
        table = wandb.Table(columns=["angle", "mean_success", "std_success"])
        for a in sorted(overall_results.keys()):
            table.add_data(a, overall_results[a]["mean_success"], overall_results[a]["std_success"])
            wandb.log({"angle_deg": a, "success_at_angle": overall_results[a]["mean_success"]})
            
        wandb.log({
            "success_vs_angle_table": table,
            "mean_success_all_angles": np.mean([overall_results[a]["mean_success"] for a in overall_results]),
            "polar_plot": wandb.Image(plot_path, caption=checkpoint_name),
        })
        wandb.finish()
        
    print(f"\n360 Evaluation Complete!", flush=True)
    print(f"Results saved to: {results_file}", flush=True)
    print(f"Plot saved to: {plot_path}", flush=True)
    
    # Save results to file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(args_cli.save_dir, f"eval_results_{timestamp}.npy")
    np.save(results_file, results)
    print(f"\nResults saved to {results_file}")

if __name__ == "__main__":
    import os
    # run the main function
    main()
    print("\nForce quitting to avoid Isaac Sim deadlock...", flush=True)
    os._exit(0)
