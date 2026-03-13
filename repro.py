#!/usr/bin/env python3
"""Minimal standalone mjlab G1 root COM velocity repro."""

from __future__ import annotations

import argparse
import os
import traceback
from pathlib import Path

DEFAULT_WARP_CACHE = Path(__file__).resolve().parent / ".warp_cache"
DEFAULT_WARP_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("WARP_CACHE_PATH", str(DEFAULT_WARP_CACHE))
os.environ.setdefault("PYTHONBREAKPOINT", "0")

import torch

from mjlab.asset_zoo.robots.unitree_g1 import g1_constants
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

# Global config.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_ENVS = 1
ENV_SPACING = 2.5
DT = 0.005
STEPS_AFTER_WRITE = 0
ROOT_COM_VELOCITY = (0.5, 0.0, 0.0, 0.0, 0.0, 1.0)
NCONMAX = 200
NJMAX = 500
CONTACT_SENSOR_MAXMATCH = 80
ITERATIONS = 10
LS_ITERATIONS = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("api", "manual"), required=True)
    return parser.parse_args()


def quat_rotate(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    xyz = quat[..., 1:]
    t = xyz.cross(vec, dim=-1) * 2
    return vec + quat[..., 0:1] * t + xyz.cross(t, dim=-1)


def build_sim():
    scene = Scene(
        SceneCfg(
            num_envs=NUM_ENVS,
            env_spacing=ENV_SPACING,
            entities={"robot": g1_constants.get_g1_robot_cfg()},
            sensors=(),
            terrain=TerrainEntityCfg(terrain_type="plane"),
        ),
        device=DEVICE,
    )
    sim = Simulation(
        num_envs=scene.num_envs,
        cfg=SimulationCfg(
            nconmax=NCONMAX,
            njmax=NJMAX,
            contact_sensor_maxmatch=CONTACT_SENSOR_MAXMATCH,
            mujoco=MujocoCfg(
                timestep=DT,
                iterations=ITERATIONS,
                ls_iterations=LS_ITERATIONS,
            ),
        ),
        model=scene.compile(),
        device=DEVICE,
    )
    scene.initialize(sim.mj_model, sim.model, sim.data)
    sim.create_graph()
    return scene, sim, scene.entities["robot"]


def reset_robot(scene, sim, robot, env_ids: torch.Tensor) -> None:
    sim.reset()
    scene.reset(env_ids)
    robot.write_root_state_to_sim(robot.data.default_root_state.clone(), env_ids=env_ids)
    robot.write_joint_state_to_sim(
        robot.data.default_joint_pos.clone(),
        robot.data.default_joint_vel.clone(),
        env_ids=env_ids,
    )
    sim.forward()
    scene.update(DT)


def manual_write_root_com_velocity(robot, root_com_velocity, env_ids):
    asset_data = robot.data
    quat_w = asset_data.data.qpos[
        env_ids[:, None], asset_data.indexing.free_joint_q_adr[3:7]
    ]
    com_offset_b = asset_data.model.body_ipos[
        env_ids, asset_data.indexing.root_body_id
    ]
    com_offset_w = quat_rotate(quat_w, com_offset_b)
    ang_vel_w = root_com_velocity[:, 3:]
    lin_vel_link = root_com_velocity[:, :3] - torch.cross(
        ang_vel_w, com_offset_w, dim=-1
    )
    link_velocity = torch.cat([lin_vel_link, ang_vel_w], dim=-1)
    robot.write_root_link_velocity_to_sim(link_velocity, env_ids=env_ids)
    return com_offset_b, com_offset_w, link_velocity


def print_state(robot, prefix: str) -> None:
    print(f"{prefix} root_link_vel_w[0] = {robot.data.root_link_vel_w[0].tolist()}")
    print(f"{prefix} root_com_vel_w[0]  = {robot.data.root_com_vel_w[0].tolist()}")


def main() -> None:
    args = parse_args()
    scene, sim, robot = build_sim()
    env_ids = torch.arange(NUM_ENVS, device=DEVICE, dtype=torch.long)
    root_com_velocity = torch.tensor(
        [ROOT_COM_VELOCITY], dtype=torch.float32, device=DEVICE
    ).repeat(NUM_ENVS, 1)

    reset_robot(scene, sim, robot, env_ids)
    print(f"method = {args.method}")
    print(f"device = {DEVICE}")
    print(f"target root_com_velocity[0] = {root_com_velocity[0].tolist()}")
    print_state(robot, "[before]")

    try:
        if args.method == "api":
            robot.write_root_com_velocity_to_sim(root_com_velocity, env_ids=env_ids)
        else:
            com_offset_b, com_offset_w, link_velocity = manual_write_root_com_velocity(
                robot, root_com_velocity, env_ids
            )
            print(f"[manual] com_offset_b[0]  = {com_offset_b[0].tolist()}")
            print(f"[manual] com_offset_w[0]  = {com_offset_w[0].tolist()}")
            print(f"[manual] link_velocity[0] = {link_velocity[0].tolist()}")

        sim.forward()
        for _ in range(STEPS_AFTER_WRITE):
            sim.step()
            scene.update(DT)
        scene.update(DT)
        print_state(robot, "[after]")
    except Exception:
        print("[error] failed to set root COM velocity")
        print(traceback.format_exc())
        raise SystemExit(1)


if __name__ == "__main__":
    main()
