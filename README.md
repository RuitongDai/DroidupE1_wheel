# DroidUp E1 Wheel

独立的 Isaac Lab 扩展，用于 DroidUp E1 轮足机器人的速度跟踪训练和回放。包含 Flat、Rough 两个任务，支持 RSL-RL 和 CusRL。

| 地形 | 任务 ID |
| --- | --- |
| 平地 | `RobotLab-Isaac-Velocity-Flat-E1-Wheel-v0` |
| 粗糙地形 | `RobotLab-Isaac-Velocity-Rough-E1-Wheel-v0` |

务别名 `Isaac-Velocity-Flat-e1-wheeled` 和 `Isaac-Velocity-Rough-e1-wheeled` 。

## 安装

使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。将本项目和 IsaacLab `v3.0.0` 放在同一级目录。

```text
workspace/
├── IsaacLab/
└── DroidUpE1_wheel/
```

从上述父目录执行。已有 `IsaacLab` 目录时可以跳过克隆，继续使用现有的 `v3.0.0` 工作副本。

```bash
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git
cd DroidUpE1_wheel
uv sync --locked --extra importers
uv run --locked --extra importers isaaclab list_envs --keyword E1-Wheel
```

`uv` 会在本项目创建 `.venv`，并以可编辑方式安装本项目和同级的 `IsaacLab`。E1 任务所用的环境配置和机器人资产均在本项目内。`importers` 提供 Newton 运行时使用的独立 URDF 导入器。

仿真场景还使用 Isaac Lab 提供的默认地面和材质等资源。运行时需要能访问 Isaac Lab 的资源源地址，也可以用 `ISAACSIM_ASSET_ROOT` 指向已有的本地资源目录。

## RSL-RL

以下以平地为例。训练粗糙地形时换成对应的任务 ID，并在回放时加载同一地形训练出的 checkpoint。

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task Isaac-Velocity-Flat-E1-Wheel-v0 \
  --num_envs 256 --viz none \
  physics=newton_mjwarp

uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task Isaac-Velocity-Flat-E1-Wheel-v0 \
  --checkpoint latest --num_envs 4 --viz newton_gl \
  physics=newton_mjwarp
```

`--checkpoint latest` 从本项目的 `logs/rsl_rl/e1_wheel_flat` 或 `logs/rsl_rl/e1_wheel_rough` 查找。回放原项目的模型时，将 `latest` 换成相应 `model_*.pt` 的绝对路径。

也可以给平地回放传入固定的速度命令。以下示例将前进速度设为 `1.0 m/s`。

```bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Wheel-v0 \
  --checkpoint latest --num_envs 1 --viz newton_gl \
  physics=newton_mjwarp \
  env.commands.base_velocity.heading_command=False \
  env.commands.base_velocity.rel_standing_envs=0.0 \
  'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
  'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
  'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]'
```

### 回放导出的文件名

官方 IsaacLab `v3.0.0` 默认在 checkpoint 所在运行目录的 `exported/` 中生成 `policy.pt`、`policy.onnx` 和 ONNX 权重文件 `policy.onnx.data`。回放同一运行目录里的不同 checkpoint 会使用同一组文件名。复制 ONNX 模型时，请把 `.onnx` 和配套的 `.onnx.data` 一起复制。

## CusRL

```bash
uv run --locked --extra importers --extra cusrl \
  python scripts/reinforcement_learning/cusrl/train.py \
  --task RobotLab-Isaac-Velocity-Flat-E1-Wheel-v0 \
  --num_envs 256 --viz none physics=newton_mjwarp

uv run --locked --extra importers --extra cusrl \
  python scripts/reinforcement_learning/cusrl/play.py \
  --task RobotLab-Isaac-Velocity-Flat-E1-Wheel-v0 \
  --checkpoint /path/to/cusrl/checkpoint --num_envs 4 \
  --viz newton_gl physics=newton_mjwarp
```

## 检查配置

```bash
uv run --locked --extra importers --extra cusrl pytest
```
