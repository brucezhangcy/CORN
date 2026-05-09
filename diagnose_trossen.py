#!/usr/bin/env python3
"""Diagnose whether the Trossen arm is actually tracking commanded Cartesian targets."""
import sys
sys.path.insert(0, '/home/user/corn/pkm/src')

import isaacgym  # must come before torch
import numpy as np
import torch as th
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from pkm.env.arm_env import ArmEnv, ArmEnvConfig
from pkm.env.task.push_with_arm_task import PushWithArmTask
from pkm.env.robot.trossen import Trossen
from pkm.env.scene.tabletop_with_object_scene import TableTopWithObjectScene
from pkm.env.robot.trossen_kin import wxai_fk, HOME_Q

with initialize_config_dir(config_dir='/home/user/corn/pkm/src/pkm/data/cfg'):
    cfg = compose(config_name='train/ppo_arm', overrides=['+env=arm_trossen_state', 'env.num_env=4'])

print('Building env...')
env_cfg = ArmEnvConfig(**OmegaConf.to_container(cfg.env))
env_cfg.num_env = 4
env_cfg.env_create_pbar = False

task = PushWithArmTask(env_cfg.task)
robot = Trossen(env_cfg.trossen)
scene = TableTopWithObjectScene(env_cfg.single_object_scene)
env = ArmEnv(env_cfg, robot=robot, task=task, scene=scene)
env.setup()

print(f'Arm base world: {env.tensors["root"][robot.indices.long(), :3]}')
print(f'Initial EE world: {robot.ee_state[:, :3]}')
print(f'Home FK (base): {wxai_fk(HOME_Q.unsqueeze(0))[0, :3, 3]}')
print()

# Issue commands in world frame: move +x by 0.05 each step
action = th.zeros(4, 6, device='cuda:0')
action[:, 0] = 0.05  # +x 5cm per step

print('Commanding +x motion (5cm per step) for 20 steps...')
for step in range(20):
    robot.apply_actions(env.gym, env.sim, env, action)
    for _ in range(env_cfg.action_period):
        robot.step_controller(env.gym, env.sim, env)
        env.step_physics()
    ee = robot.ee_state[0, :3].detach().cpu().numpy()
    q = env.tensors['dof'][0, :6, 0].detach().cpu().numpy()
    qd = env.tensors['dof'][0, :6, 1].detach().cpu().numpy()
    tgt = robot._ee_target[0, :3].detach().cpu().numpy()
    q_ik = robot._q_target[0].detach().cpu().numpy()
    print(f'step {step:2d}: ee=[{ee[0]:+.3f},{ee[1]:+.3f},{ee[2]:+.3f}]  tgt=[{tgt[0]:+.3f},{tgt[1]:+.3f},{tgt[2]:+.3f}]  q_cur={np.round(q,2)}  qdmax={np.abs(qd).max():.2f}  q_ik={np.round(q_ik,2)}')

print('\nFinal EE world:', robot.ee_state[0, :3].detach().cpu().numpy())
