# 进度交接

> 每个窗口完成后更新此文件，方便下一个 agent 接上。目标：打通 Inspect Robots 在 Isaac Sim 上的仿真。

## 已解决的历史问题

1. **5.1 容器 RTX 渲染段错误（根因）**
   - 本机驱动 `595.58.03` + RTX 5090，无法降级驱动。
   - `AppLauncher(headless=True, enable_cameras=True)` 在 Isaac Sim 5.1（`ghrc_2026:v2`）里
     于 `librtx.scenedb.plugin.so` 的 `createHydraEngine("rtx")` 处段错误。
   - 结论：5.1 在驱动 595 上无法做相机渲染，放弃 5.1 路线。

2. **转 6.0.1 + IsaacLab 3.0（用户选定方案）**
   - `/media/li/1/isaac6_env` = Python 3.12.3 + isaacsim 6.0.1（无 pip，用 `uv` 安装）。
   - editable 安装 IsaacLab 3.0 核心与子包（规避了官方 `_ensure_cuda_torch()` 对 torch 的降级）：
     `isaaclab`、`isaaclab_assets`、`isaaclab_physx`、`isaaclab_experimental`、`isaaclab_tasks`、
     `isaaclab_teleop`、`isaaclab_visualizers`、`hydra-core`；torch 保持 2.11.0+cu130。

3. **连续排掉的阻塞**
   - `No module named 'hydra'` → 安装 `hydra-core`。
   - `No module named 'isaaclab_teleop'` → 安装 `isaaclab_teleop` + `isaaclab_visualizers`。
   - Franka 资产 `panda_instanceable.usd` 顶层文件 404 → 改指向 `Legacy/panda_instanceable.usd`。

## 目前做到哪里（本窗口成果）

- **相机链路已打通**：visuomotor 任务 reset 产出真实 RGB（`base_rgb` `(200,200,3) uint8`，均值 141.78）。
- **完整 eval 闭环已打通**：`Isaac-Stack-Cube-Franka-v0` + 最小 hold policy，`eval()` 产出 EvalLog
  （`STATUS success`，`episode_length=3.0`，`success_at_end=0.0`）。
- **success 信号已修复**：插件 `_read_success` 现支持从 `info["log"]` 子字典查找。

## 本窗口改动的文件

| 文件 | 改动 |
|---|---|
| `plugins/inspect-robots-isaacsim/src/inspect_robots_isaacsim/embodiment.py` | ① `_ensure_app` 传 `enable_cameras`；② 新增 `_info_value` helper，`_read_success` 支持读 `info["log"]` 子字典 |
| `plugins/inspect-robots-isaacsim/tests/test_isaacsim_embodiment.py` | 新增 `test_read_success_from_nested_log` |
| `/home/li/IsaacLab/source/isaaclab_assets/isaaclab_assets/robots/franka.py` | `FRANKA_PANDA_CFG` 的 usd_path 改到 `Legacy/panda_instanceable.usd`（第三方源码补丁） |

质量门：`ruff check` ✓、`ruff format --check` ✓、`pytest` 21 passed ✓、`mypy` strict ✓。

## 下一步需要做什么（遗留）

### ✅ 已解决：LLM 驱动机械臂（本窗口修复了 isaacsim 插件两个缺口）

`agent` 政策 bind 时曾抛
`ToolError: absolute-target control needs exactly one state field with shape (8,); found none`。
根因是 isaacsim 插件与 agent 工具层（核心 `tools.py`）两处不匹配，已修复：

1. **缺 8 维 state 字段** → `_default_state_fields` 的 `joint_pos` 改为 `(num_arm_joints + 1,)`，
   并在 `_to_observation` 里用新增的 `_joint_state()` 把 Isaac 的 9 维 `joint_pos`(7 臂 + 2 指) +
   2 维 `gripper_pos` 合并映射成 8 维 `[7 臂关节, 1 夹爪归一化]`（新增 `_gripper_fraction()`）。
2. **action_space 缺 low/high** → 新增 `_FRANKA_JOINT_LIMITS`（7 个 Franka 关节限位）+ 夹爪 `[0,1]`，
   `Box` 补上 `low`/`high` 与 `dim_labels`（`j0..j6, gripper`）。

**验证通过**：`policy.bind(emb.info)` → `BIND_OK`；完整 `eval()` 里 DeepSeek 看到
`state[joint_pos]: j0..j6 + gripper=1.0`，正确调用 `move_joints({"targets": {"j1": 0.15, "j4": 0.16}})`，
agent 插值成 11 步动作并执行，`RESULT_STATUS success`。

### ✅ 已解决：相机注入 + LLM 视觉驱动

`Isaac-Stack-Cube-Franka-v0` 本身无相机，视觉策略会看不见。插件新增 `_inject_camera()`：
当 adapter 声明了 cameras 但任务无图像观测时，往 `env_cfg.scene` 注入一个 table 视角
`CameraCfg`（`cam.name` 命名，224×224 rgb），并往 policy 观测组加 `ObsTerm(func=image)`，
再设 `num_rerenders_on_reset=3`。相机名与 `image_keys` 默认 identity 映射对齐。

**关键事实**：DeepSeek 的视觉能力在 `deepseek-flash`（`input_modalities` 含 `image`），
**不在** `deepseek-v4-pro`（只 `text`）。视觉驱动要用 `deepseek/deepseek-flash`。

**验证通过**：`eval()` 里 `step 0/8: 1 camera(s)`，DeepSeek-flash 正确描述图像
「gray table + blue/green/red 三个方块 + 机械臂」，再调用 `move_joints` 移动机械臂。
质量门：ruff ✓、mypy ✓、pytest 25 passed ✓（新增 3 个 `_inject_camera` 测试）。

### 非阻塞遗留

1. **插件默认 task_id 失效**：`IsaacSimEmbodiment.__init__` 默认 `task_id="Isaac-Lift-Cube-Franka-v0"`，
   但 IsaacLab 3.0 里该任务**未注册**（`lift/config/franka/` 缺 `__init__.py`，无 `gym.register`）。
   已注册且动作语义匹配插件（8 维 joint_pos）的是 `Isaac-Stack-Cube-Franka-v0`。需更新默认值或文档。
2. **默认 success_info_key 不符**：插件默认 `"success"`，但 Isaac Lab 3.0 用 `"Episode_Termination/success"`。
   已支持嵌套查找，但仍需显式传 key（或更新默认值）。
3. **动作语义对齐（若跑真正 VLA / IK 任务）**：带相机的 `Isaac-Stack-Cube-Franka-IK-Rel-Visuomotor-v0` 是
   7 维 IK 动作（6 arm + 1 gripper），与插件默认 8 维 joint_pos 不匹配。真正视觉 VLA 评测需选
   joint_pos 相机任务或扩展插件动作语义。当前方案是「给 joint_pos 任务注入相机」，已绕过此问题。
4. **相机视角固定**：`_inject_camera` 只注入一个固定 table 视角（pos=(1.0,0.0,0.4)），
   腕部/多相机需扩展。

### 环境配置（本窗口已就绪）

- `agent` / `isaacsim` 插件已装入 `/media/li/1/isaac6_env`（editable，源码改动即时生效）。
- DeepSeek 云 key 已配在 `.env`（`DEEPSEEK_API_KEY`），`deepseek-flash` 支持视觉 + 工具调用，
  `deepseek-v4-pro` 仅文本。
- LLM 视觉驱动机械臂的完整跑法（已跑通）：
  `LLMAgentPolicy(model="deepseek/deepseek-flash")` + `IsaacSimEmbodiment(task_id="Isaac-Stack-Cube-Franka-v0", cameras=(("base_rgb",224,224,3),), ...)`，
  在容器内 `source .env` 后跑 `eval()`。

## 本窗口（场景可视化）：本地资产 + 可见 GUI

### 已落地

- 5 个 USD 资产已从 Nucleus S3 镜像到 `/home/li/isaac_assets/Assets/Isaac/6.0`；
  `franka.py`、`stack_env_cfg.py`、`stack_joint_pos_env_cfg.py` 的 `usd_path` 全部改成本地绝对路径。
- `plugins/inspect-robots-isaacsim/scripts/view_assets.py` 现在是**可见 GUI 场景查看器**：
  地面(z=-1.05) + 桌子 + 三个方块 + 机械臂，相机 `/World/ViewCam` 固定俯视，窗口可交互。

### 两个坑（已修）

1. **桌子被立起来**：IsaacLab `AssetBaseCfg.InitialStateCfg.rot` 是 **(x, y, z, w)**，
   不是 (w,x,y,z)。`spawn_from_usd(orientation=...)` 同样是 xyzw。桌子正确值
   `(0, 0, 0.7071068, 0.7071068)`（绕 Z 转 90°）；传成 `(0, .707, .707, 0)` 会把桌子翻倒。
2. **机械臂看着横放**：`spawn_from_usd` 只加载 USD 默认零位。改用
   `SimulationContext` + `Articulation(FRANKA_PANDA_CFG.replace(init_state=...))`，
   套用 stack 任务的初始关节角后，机械臂竖直立在桌面上。

### 其它注意事项

- `create_new_stage()` 只建内存 stage，必须 `attach_stage_with_callback` 才会渲染；
  改用 `SimulationContext` 后它内部已处理，无需手工挂载。
- GUI 必须靠 `while app.is_running(): sim.step(render=True)` 泵事件循环；
  用 `input()` 阻塞会触发 "Kit appears to be hanging"。
- pkill 掉 Isaac 后立刻重启会报 `cudaGetDeviceCount Error 304` / `NVML 999`，
  等 20-30s 再启动即可（驱动本身健康）。
- 抓图：窗口被遮挡时 `xwd` 只能拿到遮挡内容，需用 XComposite
  `NameWindowPixmap` + `XGetImage`（python ctypes + PIL `BGRX`）读重定向窗口。
- 遗留：桌子法线贴图 `DemoTable_TableParts_Normal.png` 仍是截断文件（1564672 / 13632148 字节），
  只影响桌面法线细节。

## 本窗口（录像）：跑 LLM 时自动存 mp4

### 已落地

- 新增 `plugins/inspect-robots-isaacsim/scripts/record_isaac_window.py`：按 WM_CLASS 找到 Isaac 窗口，
  用 XComposite 离屏 pixmap 逐帧抓 JPEG，收到 SIGINT/SIGTERM 或窗口关闭后调 ffmpeg 编码成 H.264 mp4。
- `run_visual_llm.py` 默认开录像：`--video-out logs/llm_run.mp4`、`--video-fps 10`、`--no-record` 关闭；
  录像进程在 `finally` 里 terminate，episode 结束即出片。
- 实测：8 fps 录 8s → 1440x900、64 帧、239 KB，抽帧检查非黑屏。

### 坑

- ctypes 的 `_XClassHint` 字段若用 `c_char_p`，读取时会得到 bytes 副本，`XFree` 副本 →
  `munmap_chunk(): invalid pointer` 崩溃；改成 `c_void_p` + `string_at` 正常。
- ffmpeg 用 `libx264 -pix_fmt yuv420p`，宽高必须是偶数（1440x900 没问题）。

## 本窗口（录像方案A）：视口直接抓帧，无窗口边框

### 背景

旧方案 `record_isaac_window.py` 用 XComposite 抓整个 Isaac OS 窗口，视频里包含菜单栏、
侧边栏、状态栏，3D 场景占比太小。用户选择**方案A：从 Isaac 内部直接抓视口像素**。

### 已落地

- `IsaacSimEmbodiment` 新增三个构造参数：`record_video: bool = False`、
  `video_out: str = "logs/isaac_run.mp4"`、`video_fps: int = 15`。
- `_ensure_env()` 里初始化录制状态：`_capture_interval = round(control_hz / video_fps)`，
  创建临时目录存 PNG 帧。
- `step()` 里在 `env.step()` 之后调 `_capture_frame()`：每隔 `_capture_interval` 步
  调 `omni.kit.viewport.utility.capture_viewport_to_file(viewport, frame_path)` 存一帧 PNG。
- `close()` 里先调 `_finalize_video()`：泵 10 次 `app.update()` 让异步 capture 落盘，
  再用 ffmpeg 把 PNG 序列编码成 H.264 mp4，最后删除临时帧目录。
- `_ensure_viewport()` 懒加载获取 active viewport（Kit UI 在 env 创建后才初始化完）。
- `run_visual_llm.py`：移除外部 recorder 子进程，改为把 `record_video/video_out/video_fps`
  传给 `IsaacSimEmbodiment`。

### 关键 API（Isaac Sim 6.0.1）

- `omni.kit.viewport.utility.get_active_viewport()` → `ViewportAPI`
- `omni.kit.viewport.utility.capture_viewport_to_file(viewport, file_path)` → 内部用
  `MultiAOVFileCapture` + `schedule_capture`，异步写文件（下一帧渲染时）。
- 包路径：`isaac-sim-standalone-6.0.1-linux-x86_64/extscache/omni.kit.viewport.utility-2.0.1+f9bf0dda/`

### 线程安全（重要）

- Kit/Isaac 渲染 API **非线程安全**，所有 capture 调用必须与 `env.step()` 在同一线程
  （即 eval 主线程）。不能在后台线程里抓帧。（来自 experience 1789683）

### 验证状态

- `ruff check` ✓、`ruff format --check` ✓、`mypy` strict ✓、`pytest` 25 passed ✓。
- 插件 pyproject.toml 的 mypy overrides 新增 `"omni.*"` 忽略（omni 无 stub，懒加载）。
- **尚未实跑验证**（用户手动跑）：需要确认视口帧能正常落盘、ffmpeg 编码出片、
  视频内容是纯 3D 场景无 chrome。

### 本窗口改动的文件

| 文件 | 改动 |
|---|---|
| `plugins/inspect-robots-isaacsim/src/inspect_robots_isaacsim/embodiment.py` | 新增 `record_video/video_out/video_fps` 参数；新增 `_ensure_viewport`/`_capture_frame`/`_finalize_video` 方法；`step()` 里调抓帧；`close()` 里先编码视频再关 app |
| `plugins/inspect-robots-isaacsim/scripts/run_visual_llm.py` | 移除 `record_isaac_window.py` 子进程；把录制参数传给 `IsaacSimEmbodiment` |
| `plugins/inspect-robots-isaacsim/pyproject.toml` | mypy overrides 加 `"omni.*"` |

### 下一步（用户手动验证）

1. 跑 `run_visual_llm.py`，episode 结束按 Enter 关闭窗口后，检查 `logs/llm_run.mp4` 是否生成。
2. 播放视频确认：只有 3D 场景，无窗口边框/菜单。
3. 若抓帧失败（warning "no active viewport"）：确认 `headless=False` 且 Isaac 窗口已弹出。
4. 若 ffmpeg 失败：检查系统是否安装了 ffmpeg。

## 夹爪根因（重要，已修）

- 现象：LLM 反复下发 `gripper: 0.0`，但 `joint_pos[7]` 一直读回 1.0、fingers 恒为 ±0.04，方块抓不住。
- 根因：IsaacLab `BinaryJointPositionAction.process_actions` 用 **符号**判断（`actions < 0` 才闭合），
  而插件把第 8 维暴露成 [0, 1] 的开口比例，LLM 永远只能发非负数 → 夹爪永远张开。
- 修法：`IsaacSimEmbodiment.step()` 里把开口比例映射成 `<=0.5 → -1（闭合）/ >0.5 → +1（张开）`，
  见 `plugins/inspect-robots-isaacsim/src/inspect_robots_isaacsim/embodiment.py`（常量 `_GRIPPER_CLOSE_THRESHOLD`）。
- 验证：修后读回 `gripper=0.0028`、fingers `0.0001/-0.0001`，确实闭合了。

## 抓取仍失败的剩余原因

- 240 步预算不够：夹爪一次开合约 75 步（约 0.013 开口/步），两次尝试就用完了。
- 机械臂有重力下垂，命令的目标关节角保持不住，末端离方块总差一点（两次夹空）。
- 下一步：把 `max_steps` 提到 600+、`max_llm_calls` 提到 12；或在任务里加 armature/刚度。


## 关键命令（容器内跑）

```bash
docker run --rm -i --gpus all --network host --ipc host \
  -v /media/li/1/isaac6_env:/isaac6_env \
  -v /home/li/IsaacLab:/home/li/IsaacLab \
  -v /media/li/1/inspect_robots:/media/li/1/inspect_robots \
  --entrypoint bash ghrc_2026:v2 -c \
  'env -u DISPLAY -u EXP_PATH -u CARB_APP_PATH -u ISAAC_PATH -u PYTHONPATH \
   OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y /isaac6_env/bin/python -' <<'PY'
# 最小 eval 探针：Isaac-Stack-Cube-Franka-v0 + 8 维 joint_pos hold policy
import numpy as np
from inspect_robots import eval
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.scene import Scene
from inspect_robots.scorer import episode_length, success_at_end
from inspect_robots.spaces import ActionSemantics, Box
from inspect_robots.task import Epochs, Task
from inspect_robots.types import Action, ActionChunk, Observation
from inspect_robots_isaacsim import IsaacSimEmbodiment

class HoldJointPosPolicy:
    def __init__(self):
        self.info = PolicyInfo(name="hold-joint-pos", action_space=Box(
            shape=(8,), semantics=ActionSemantics(
                control_mode="joint_pos", rotation_repr="none", gripper="binary", frame="base")))
        self.config = PolicyConfig(action_horizon=1)
    def reset(self, scene): pass
    def act(self, observation):
        a = np.zeros(8, dtype=np.float64); a[-1] = 1.0
        return ActionChunk(actions=[Action(data=a)])

task = Task(name="isaac-stack-smoke",
    scenes=[Scene(id="s1", instruction="stack the cubes", init_seed=0)],
    scorer=[success_at_end(), episode_length()], max_steps=3, epochs=Epochs(count=1))

emb = IsaacSimEmbodiment(task_id="Isaac-Stack-Cube-Franka-v0", num_arm_joints=7,
    cameras=(), headless=True, state_keys={"gripper": "gripper_pos"},
    success_info_key="Episode_Termination/success")

try:
    (log,) = eval(task, HoldJointPosPolicy(), emb, log_dir="/tmp/isaac_eval_logs", seed=0)
    print("STATUS", log.status)
    for name, value in sorted(log.results.metrics.items()):
        print("METRIC", name, round(float(value), 4))
finally:
    emb.close()
PY
```

## 本窗口（20261112）：切 IK-Abs 任务根治"一上一下"振荡（方案A）

### 结论先行

- **关节**：Franka 共 9 个物理关节 = 7 臂关节（j0..j6）+ 2 镜像指关节；命令维 = 8
  （7 臂 + 1 夹爪归一化）。**夹爪只占 1 个命令维**（二值 open/close，同时驱动 2 根镜像手指）。
- **上轮 3 个根因**：① move_joints 部分关节命令被拉向陈旧目标（j3 钳位伸直）→ 已修；
  ② move 步数成本不透明 → 已缓解；③ **无 IK 工具 → 本窗口根治**。
- 核心框架**原生支持 `eef_abs_pose`**（自动生成 `move_to` 笛卡尔工具，tools.py:216-219），
  且 IsaacLab 已注册 `Isaac-Stack-Cube-Franka-IK-Abs-v0`（DLS 阻尼最小二乘 IK +
  `FRANKA_PANDA_HIGH_PD_CFG` 高刚度 PD）。只差插件接起来。

### 落地改动

| 文件 | 改动 |
|---|---|
| `plugins/inspect-robots-isaacsim/src/inspect_robots_isaacsim/embodiment.py` | 新增 `action_mode="joint_pos"|"eef_abs"`。eef_abs 模式：动作空间 `[x,y,z,gripper]`（dim=4），`control_mode="eef_abs_pose"`+`rotation_repr="none"`+`max_step=(0.04,0.04,0.04,0.02)`；观测新增 `eef`(4,) 单一参考字段（无 eef_quat，避免 move_to 参考歧义）；`step()` 把 4 维命令展开成 Isaac 8 维动作（冻结重置朝向、补偿 `ee_frame` 手系偏移 [0,0,0.1034]）；夹爪仍映射 ≤0.5→-1/else→+1 |
| `plugins/inspect-robots-isaacsim/scripts/run_visual_llm.py` | task_id 切 `Isaac-Stack-Cube-Franka-IK-Abs-v0` + `action_mode="eef_abs"`；`max_speed_frac` 0.4→0.8；eval_notes 重写为笛卡尔语义（无偏移、无雅可比探针、move 步数成本、相机几何、6 步抓取序列） |
| `plugins/inspect-robots-isaacsim/tests/test_isaacsim_embodiment.py` | 新增 6 个 eef_abs 测试（info 描述、非法 mode 拒绝、兼容性、动作展开+夹爪映射、朝向补偿、朝向 fallback） |

### 关键实现细节

- **坐标帧对齐**：IK 命令 `panda_hand` 体，观测 `ee_frame` 点 = hand + 手系 [0,0,0.1034]
  偏移（stack_env_cfg.py:156-166）。`_expand_eef_action` 用冻结四元数旋转该偏移并减去，
  使 `state[eef]` 读回收敛到命令 x/y/z，命令与读回同帧。
- **朝向冻结**：`_capture_fixed_orientation` 在 reset 后抓 eef_quat 归一化（缺失/退化→单位四元数），
  IK 每步都命令同一朝向（竖直向下），顺带消除 joint_pos 时代 j1 移动带来的 30-45° 工具倾斜。
- **步数预算**：声明 `max_step` 使工具层每维步数与 `max_speed_frac` 解耦
  （tools.py:956 `declared * max_speed_frac/default`）；15cm 位移≈4 步、满夹爪扫≈50 步。

### 质量门

- `uv run --no-sync pytest plugins/inspect-robots-isaacsim/tests` → **31 passed**
- `uv run --no-sync ruff check` + `ruff format --check` → **通过**
- 插件目录 `uv run --no-sync mypy src tests` → **Success（无问题）**

### 下一步（待用户实跑验证）

```bash
cd /media/li/1/inspect_robots/inspect-robots
source .env
/media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/run_visual_llm.py --headless
```

1. 确认不再"一上一下"（无部分关节命令、无雅可比探针）。
2. 确认 `success_at_end` 能否到 1.0（抓取成功）。
3. 若 IK-Abs 任务观测键名与插件默认映射不符（`eef_pos`/`gripper_pos`），按需传
   `state_keys`/`image_keys` 调整——当前 `_inject_camera` 已为无相机任务注入 `base_rgb`。

## 第一次 IK 实跑（transcripts/20261112_053227_8804de3c）：弹跳消失，但新问题——IK 收敛慢

### 结果

- 弹跳**已根治**（无部分关节命令、无雅可比探针，LLM 全程用 `move_to` 笛卡尔目标）。
- 但仍 `success_at_end=0.0`：30 次 LLM 调用耗尽，give_up（step 415/600）。

### 新根因：move_to 插值步数太少，差分 IK 来不及收敛

- 首次设 `_EEF_MAX_STEP = (0.04, 0.04, 0.04, 0.02)`（4cm/步），导致 move_to 的
  插值步数 = max(|Δ|/0.04)，位置 move 只有 **1-5 步**。
- 但 `DifferentialInverseKinematicsAction` 收敛慢（实测 ~4cm/s，10cm 要 ~33 步≈1.6s）。
- 结果读回严重滞后：命令 z=0.35 读回 z=0.05；命令 x=0.54 读回 x=0.616（超调）。
- LLM 误判"move 没执行"，反复重发 → 机械臂持续下钻贴地（z=0.007）→ 前伸 x=0.616
  → 接近奇异/关节限位 → 之后 z 再也抬不起来。
- 日志铁证：LLM 自己在 step 269 发现 `sleep` hold setpoint 后 z 从 0.11 爬到 0.202，
  但为时已晚，预算耗尽。

### 修复（本轮）

| 文件 | 改动 |
|---|---|
| `embodiment.py` | `_EEF_MAX_STEP` 0.04→0.003（位置）、0.02→0.0125（gripper）：让 move 产生 ~33 步/10cm，给 IK 足够收敛时间 |
| `run_visual_llm.py` | eval_notes 新增「CONTROLLER LAG」段：move 后用 `sleep(1.5)` 让 IK 收敛、勿重发同目标；新增「z 勿低于 0.05」（贴地奇异）与「抬升先收 x 到 0.45-0.50」（前伸时肘部限位） |
| `test_isaacsim_embodiment.py` | `_EEF_SEM.max_step` 同步为 0.003/0.0125 |

### 关键经验（供后续）

- **eef_abs 的 max_step 不是"越快越好"**：它直接决定 move 的插值步数，必须 ≤
  IK 收敛速度 × 单步时长，否则读回滞后把 LLM 逼进"重发-再滞后"死循环。
- LLM 有从读回里学出控制器行为的能力（它自己发现了 sleep 收敛），但前提是
  步数成本/收敛速度的提示词要准确——之前写"4 步/15cm"误导了它。
- env step-size=0.05s（20Hz），但插件 `control_hz` 默认 30Hz，存在 1.5 倍时间失真
  （sleep 显示 1.5s 实耗 2.25s）。本轮未动，属低优先级待办。

### 待验证（重跑）

```bash
cd /media/li/1/inspect_robots/inspect-robots && source .env
/media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/run_visual_llm.py --headless
```

观察点：① 读回是否在 move 后收敛到位（不再几 cm 滞后）；② LLM 是否用 sleep 而非重发；
③ z 是否保持在 0.05 以上；④ 最终 `success_at_end` 能否到 1.0。

## 第二次 IK 实跑（transcripts/20261112_055357）：修 max_step 后暴露真正的根因——四元数顺序错

### 现象

- max_step 修复生效（move 步数 21-91 步，不再是 1-5 步）。
- 但第一次 move 命令 z=0.2，读回 z=0.05（**过冲 0.15m**）；之后贴地 z≈0.007 再也抬不起来；
  600 步耗尽，`success_at_end=0.0`。

### 真正根因：IsaacLab 四元数是 (x,y,z,w)，我当成了 (w,x,y,z)

- IsaacLab `FrameTransformerData.target_quat_w` 的 docstring 明确写 **"(x, y, z, w) format"**——
  名字里的 `_w` 是 *world frame*，不是 *w-first*。
- 初始 eef_quat = [0.9994, -0.0218, 0.0157, -0.0221]，按 xyzw 是 x≈1（绕 x 转 ~180°，手朝下，
  物理正确）；按 wxyz 则 w≈1（无旋转，手朝上）。
- 我的 `_quat_rotate_wxyz` 按 (w,x,y,z) 解包，把 x≈1 读成 w≈1（无旋转），导致 hand-offset
  补偿方向反了：正确是 `hand = eef_target + 0.1034`（hand 在 ee 上方），算成了
  `hand = eef_target - 0.1034`，差 **2×0.1034 ≈ 0.21m**。命令 eef z=0.2 时 IK 被命令 hand 到
  0.0966（正确应为 0.3034），把手臂硬压到贴地。

### 为什么两次现象不同

- 第一次（max_step=0.04）：move 只有 1-5 步，IK 没来得及执行错误补偿 → 表现为"滞后"。
- 第二次（max_step=0.003）：move 58 步，IK 有时间执行错误补偿 → 错误完全暴露为"过冲贴地"。
- 即：max_step 修复让 quat bug 得以充分暴露（不是 max_step 修错了）。

### 修复（本轮）

| 文件 | 改动 |
|---|---|
| `embodiment.py` | `_quat_rotate_wxyz` → `_quat_rotate_xyzw`，解包顺序改为 (x,y,z,w)；默认单位四元数 `[1,0,0,0]` → `[0,0,0,1]`（两处：_capture_fixed_orientation 的 identity、_expand_eef_action 的 fallback） |
| `test_isaacsim_embodiment.py` | 三处 quat 断言同步为 xyzw；绕 x 180° 测试改为 `[1,0,0,0]` |

### 关键经验（供后续）

- **IsaacLab 四元数一律 (x,y,z,w)**：`target_quat_w`、IK 动作 quat（teleop pipeline 注释
  `quat_x,quat_y,quat_z,quat_w`）都是 xyzw。`_w` 后缀 = world frame，与分量顺序无关。
- 修一个 bug 时可能"看起来更糟"——因为上一个 bug 掩盖了这个 bug。这次 max_step 修好后，
  quat bug 从"滞后"变成"过冲贴地"，方向性更强、更好定位。

### 待验证（重跑）

```bash
cd /media/li/1/inspect_robots/inspect-robots && source .env
/media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/run_visual_llm.py --headless
```

观察点：① 命令 z 与读回 z 是否对齐（首次 move 不再过冲 0.15m）；② 是否还会掉到贴地陷阱；
③ 最终 `success_at_end` 能否到 1.0。

## 第三次 IK 实跑（transcripts/20261112_061335）：四元数修复生效，卡在"最后 3cm 定位精度"

### 现象

- 四元数修复**生效**：首次 move 命令 z=0.18 → 读回 0.1905，不再砸贴地。
- 但最终仍 `success_at_end=0.0`：夹爪中心 y=0.079 vs 方块实际 y≈0.045，**偏 3.4cm**。

### 直接失败原因：假阳性夹取（不对称闭合）

- 闭合后手指 `[0.0, -0.0357]`（一根手指 0、另一根 3.6cm）= 一根手指顶到方块侧面、
  另一根空夹。LLM 误判成"夹住了"（它把"不对称"当"夹住"），抬起后 `[0,0]` 夹空。
- 次要：IK 低姿态（z 接近桌面）收敛慢、z 过冲 4-5cm、x/z 耦合，放大了 LLM 目测误差
  （读回滞后 → 追赶 → 越追越偏）。

### 修复（本轮，用户选定"暴露坐标 + 优化判据"）

| 文件 | 改动 |
|---|---|
| `embodiment.py` | eef_abs 观测新增 `cube_positions` (9,) 字段：`[blue_xyz, red_xyz, green_xyz]`（红色=索引 3-5，cube_2）。world 坐标、与 eef 同帧。走 `_to_observation` 默认分支，无需改组装逻辑 |
| `run_visual_llm.py` | eval_notes 新增「PRIVILEGED CUBE POSITIONS」段；抓取序列改为：先用 cube_positions[3:6] 定位红块（相机作次要确认），闭合前强制 state[eef][0:2] 与 cube_positions[3:5] 差 <1cm；闭合判据三分：对称 ±0.02-0.03=夹住 / 一手指 0 另一 >0.02=顶侧面 / 双 0=空夹 |
| `test_isaacsim_embodiment.py` | fields 断言加 cube_positions；fake env 加 cube_positions 观测；test_step 断言加 cube_positions shape |

### 关键事实

- 方块颜色 → 索引：cube_1=蓝、cube_2=红、cube_3=绿（stack_joint_pos_env_cfg.py:121-150）。
- `cube_positions` 观测 = `mdp.cube_positions_in_world_frame`，返回 `[cube1, cube2, cube3]` 各 3 维，
  world 坐标，与 `eef_pos`（`target_pos_w - env_origins`，num_envs=1 时 env_origins=0）同帧。
- 这是"特权观测"：削弱纯视觉评测意义，但用户当前目标是先跑通抓取，已确认接受。

### 待验证（重跑）

```bash
cd /media/li/1/inspect_robots/inspect-robots && source .env
/media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/run_visual_llm.py --headless
```

观察点：① state 里是否出现 cube_positions；② LLM 是否用 cube_positions 定位红块；
③ 闭合前 x/y 是否对齐到 <1cm；④ 是否还有不对称闭合误判；⑤ 最终 success 能否到 1.0。

## 第四次实跑后：夹到又掉落（cam_run.mp4）——探针矩阵证明根因是接触几何，非摩擦力

### 现象

- 闭合手指 ±0.0211/-0.0229（对称，真夹住了方块），试提成功 z=0.0577。
- 但 44 步 pull（x 0.5401→0.4851）后手指变 [0.0001,-0.0001]，方块掉落并旋转落地、
  滑向夹缝方向（+y ~6mm）。视频里方块掉落后"马上变了方向"。

### 物理验证（4 个探针，全部在正确的红方块 cube_2 上）

- **物理无缺失**：red_block.usd 带 UsdPhysics.MaterialAPI（static 0.8 / dynamic 1.0 /
  restitution 0，frictionCombineMode=max）；机器人 USD 无 physics material（手指垫默认 μ 0.5 →
  有效 μ=0.8）；方块 0.02kg，重力 0.196N，仅需 0.12N 法向力；全闭 ~44N → 摩擦容量 67N
  （340x 重力），轻夹 0.4（~10N）→ 16N（80x）。"摩擦力不够"在数值上被排除。
- 探针矩阵：力（全闭/0.4 轻夹）× yaw 误差（0/10/29°）× 高度（0.03/0.0338）× y 偏移 5mm →
  **全部 HELD**；0.0 全闭与 0.4 轻夹在同样几何下无差别（支持用户判断：夹持力不是变量）。
- 方块 **spawn 随机化**（pose_range x 0.4-0.6, y ±0.10, yaw ±1.0）：seed=0 的 spawn 与真实
  run 不同（探针#3 绝对坐标回放全部 DROPPED 是因为夹了空气，close=[0.0002,-0.0002]）。
- 探针#4：用 `write_root_pose_to_sim_index(root_pose=torch.as_tensor([[x,y,z,0,0,sin(yaw/2),
  cos(yaw/2)]], device=env.device))` 把方块传送到真实位置 (0.543,0.0525,yaw0.966) 后忠实回放：
  replay_real（偏移 −3/−2mm、模型命令 yaw0.79）**HELD**；aligned_ctl（同偏移、真 yaw）反而
  **DROPPED**（不对称闭合 [0.0181,−0.027] → 抬升滑脱）；xcentered/ycentered HELD。
- **结论：掉落 = 毫米级接触几何（x/y 居中偏移 × yaw 误差 × 闭合高度），不是物理缺失、
  不是摩擦力、不是夹持力大小。** 手指被压到 0 + 方块旋转落地 + 滑出方向为夹缝 = 几何签名。

### 修复（本轮，用户选定"夹爪回归二值"）

连续夹爪（JointPositionActionCfg 双指 9 维）回退为 Isaac 原版二值 8 维：

| 文件 | 改动 |
|---|---|
| `embodiment.py` | eef_abs 语义 `gripper="continuous"` → `"binary"`；`_tune_eef_ik` 删掉 JointPositionActionCfg swap（保留 IK lambda 正则化）；`step()` 统一 `data[-1:] = np.where(data[-1:] <= _GRIPPER_CLOSE_THRESHOLD, -1.0, 1.0)`；`_expand_eef_action` 尾部回单 grip 维（8-D） |
| `test_isaacsim_embodiment.py` | `_EEF_SEM.gripper` 回 "binary"；`sent.shape==(8,)`、`sent[7]==-1.0`；expand 断言回 8 维 |
| `run_visual_llm.py` | GRIPPER 段改写二值语义（0.0 闭合/1.0 张开，无部分保持；全闭 ~44N 不是掉落原因）；CLOSE GATE 收紧：(b) 居中 ≤3mm；(a) 闭合高度读回 z≤0.025（真实 run 在 0.0338 闭合违规）；闭合后手指对称 ±0.019..0.024 为权威判据，空夹读回 ~±0.0 |

### 关键经验（供后续）

- **探针要传送到真实位置再回放**：env 的方块 spawn 随机化会让"绝对坐标回放"夹空气，
  先读特权坐标再 teleport 是唯一可信的对照方式。
- **isaaclab_physx RigidObject teleport 新 API**：`write_root_pose_to_sim_index(root_pose=...)`
  期望 (N,7) [x,y,z,qx,qy,qz,qw] tensor 或 wp.transformf 数组，旧 tuple 接口报 warp 类型错。
- **对称闭合才是真夹住**：[0.0181,−0.027] 这种不对称在抬升时滑脱，哪怕 yaw 完全对齐；
  LLM 必须在闭合后读手指、不对称就张开重试，而不是看"手指没到 0"就以为夹住了。
- Kit 无声退出坑复发两次：探针结果必须在 with 块内 try/except 写文件，否则 exit=0 无输出。
- **eval_notes 多段字符串拼接坑**：提示词用隐式相邻字符串拼接，段尾多了逗号会静默变成元组
  （`ConfigError: eval_notes must be a string, got (...)`）；改完提示词用 ast 验 `kw.value` 是
  Constant 而非 Tuple（注意它是 LLMAgentPolicy 的**关键字参数**，不是赋值语句）。

### 待验证（重跑）

```bash
cd /media/li/1/inspect_robots/inspect-robots && source .env
/media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/run_visual_llm.py --headless
```

观察点：① LLM 是否在 z≤0.025 才闭合；② 闭合后手指是否对称 ±0.019..0.024；③ 不对称是否
触发"张开重试"而非直接抬升；④ pull 前是否先抬到 z≥0.12；⑤ 最终 success 能否到 1.0。

质量门：pytest 31 passed ✓、ruff check ✓、ruff format ✓（探针已删）。

## 本窗口（cam_run.mp4 抽帧 + 探针4/5）：掉落根因闭环 = 边际接触几何 + 开爪推块 + 预算浪费

### 视频逐秒（24 帧 @1fps，env step≈30×t）与 transcript 对齐

- f_06-11：第一次下降 x=0.61（真块 0.51，偏 10cm）→ step311 空夹 [0.0001,-0.0001]，浪费 311 步（39% 预算）。
- f_15-20：第二次下降 xy 正确，但**在抓握高度 z=0.02 旋转开爪** yaw 0→-0.2→-0.79。
- f_21-22：step626 闭合 [0.0211,-0.0221]（1mm 不对称，边际）。
- f_23：step670 试提 z=0.05 held。
- f_24：step714 满提 z=0.107 → [0.0001,-0.0001] 空夹、块回桌面 = DROPPED；give_up 余 86 步。
- 注意：根目录 log.md 是旧 run 残留（旧提示词），不可用于新 run 分析；以 transcripts/20261112_100847_bd60dbe6 为准。

### 探针4/5 新证据（teleport 红块 cube_2 后回放，env=emb._env.unwrapped）

- 纯法向偏移 1cm：闭合 44N>>摩擦 0.16N，手指把块**推回中心**→对称 HELD（自居中）。
- 切向 ≤1cm：HELD；切向 1.5cm：下降期开指把块推走→空夹 DROPPED。
- yaw 居中 12/15/18°：HELD（对角接触、读回偏宽 0.0225-0.0242 但对称）；≥20°（探针3）不对称→DROPPED。
- yaw15°+3mm：下降期开指推块→空夹 DROPPED；yaw12°+5mm：HELD 但块滑到 cube_z=0.082（边际滑移）。
- 结论：单一变量在容差内都 HELD；**组合误差落在边际滑移带**。真实 run 的 1mm 不对称即边际夹持，试提 held、满提 slip。

### 剩余根因（按影响排序）

1. 视觉定位误差浪费预算：第一次 10cm x 误差空夹耗 311 步。
2. 边际接触几何：yaw+毫米偏移组合→1mm 不对称夹持→满提滑脱。
3. 程序隐患：在抓握高度旋转开爪会推走/推转方块（探针4/5 空夹签名）。
4. 预算：掉落后余 86 步 < 重抓所需 ~80+ → give_up。
- 已排除：摩擦（80-340x）、夹持力、抬升速度（快提 HELD）、闭合高度 z=0.02、IK/quat。

### 建议修复（提示词/gate 级，vision-only，20261113 修订）

- 铁证：掉落时夹爪**从未张开**。命令侧 step626-714 每步 gripper=0.0；读回侧掉落后手指
  [0.0001,-0.0001]=闭空（张开应读 ±0.04，关节限位 0.040）；f_24 指尖贴合。
  签名=块从全闭夹爪滑脱后手指合拢到限位，非爪张开。
- “再次收紧”在二值夹爪下是 no-op（命令已是最大闭合 ~44N/刚度2000）；闭合时刻超差只能
  open→重对齐→重抓。用户直觉有效的场景=抬升中途滑移：勿张开，保持闭合降回桌面 re-seat。
1. yaw 对齐在 hover 高度（z≥0.10）完成，严禁抓握高度旋转开爪；yaw 定好再下降。
2. 下降后闭合前图像复核：jaw 线平行面 ≤10°、双向居中；不确定仅一次小修正。
3. 闭合 gate 加不对称 ≤1mm（|f1|-|f2|）；超差=接触几何错（非力度），open→重对齐→重抓（收紧无效）。
4. 分段抬升 0.05→0.08→0.107 每段读指；指收缩但未到 0=滑移中：勿张开，保持闭合降回 z=0.02
   re-seat 再读；指已 0=完全滑脱：降回、重定位、重抓。
5. 第一次定位先 hover 放大复核再下降，避免 300 步浪费。

质量门：探针4/5 已删；cam_frames 保留供用户查看。

## 本窗口（20261113）：修订版 5 条已落进 run_visual_llm.py 提示词

- YAW ALIGNMENT 段新增：所有 yaw 变更在 hover（z≥0.10）开爪时发出；严禁抓握高度旋转开爪
  （探针4/5 空夹签名）；顺序 hover→对齐→下降（yaw/x,y 冻结）→闭合。
- phase 1/3：第一次定位必须 hover 图像复核再下降（偏 >2cm 在 hover 修正）；曾 10cm 误差空夹烧 311 步。
- phase 4：下降后抓握高度图像复核（平行 ≤10°、双向居中、仅一次小修正）。
- phase 5 close gate：满面判据加不对称 ≤1mm；新增 MARGINAL 分支（不对称 >1mm，如 [0.0211,-0.0221]）：
  勿抬升、勿“收紧”（二值已最大闭合=no-op），reopen→重对齐→重抓。
- phase 7 重写：分段 0.05→0.08→0.107 每段读指；指收缩未到 0=滑移中：勿张开，保持闭合降回 z=0.02
  re-seat 再读；指已 0=完全滑脱：降回、重定位、重抓；验证后 pull x 再抬 0.18。
- 质量门：AST 验 eval_notes Constant 9356（单字符串）✓、ruff check/format ✓、pytest 31 passed ✓。
- 坑：shell 若残留 ROS 环境，`uv run pytest` 报 ModuleNotFoundError: lark（/opt/ros/jazzy 注入）；
  需 `env -u PYTHONPATH -u ROS_DISTRO -u AMENT_PREFIX_PATH -u CMAKE_PREFIX_PATH uv run --no-sync pytest ...`。

## 本窗口（20261113 续）：eval_notes 超 8KiB 上限 → 拆到 prior_learnings

- 现象：`ConfigError: eval_notes has 9356 characters; the limit is 8192`（落地修订5条后超限）。
- 框架上限：policy.py `_EVAL_NOTES_TEXT_LIMIT=8*1024`、`_PRIOR_LEARNINGS_TEXT_LIMIT=32*1024`；
  `prior_learnings` 是**文件路径**，构造时读入并追加到每轮 system prompt（policy.py:984-989）。
- 拆法：新增 `scripts/grasp_prior_learnings.md`（3216 字符）：yaw 判别规则（ upright square vs
  diamond/符号/复查）、WHERE yaw moves happen、探针证据（摩擦/阈值/marginal 1mm/滑移签名/预算教训）。
  eval_notes 精简到 7849 字符：保留操作指令（EEF/GRIPPER/LAG/闭环/步成本/相机/7 phase gate），
  yaw 段改为指向 PRIOR LEARNINGS 的指针。
- run_visual_llm.py：新增模块常量 `_PRIOR_LEARNINGS = Path(__file__).with_name("grasp_prior_learnings.md")`；
  LLMAgentPolicy 调用加 `prior_learnings=str(_PRIOR_LEARNINGS)`。
- 质量门：AST 验 eval_notes Constant 7849 ≤8192 ✓、learnings 3216 ≤32768 ✓、ruff check/format ✓、
  pytest 31 passed ✓。

## 本窗口（20261113 再修订）：eval_notes + prior_learnings 全量重写（去冗余、统一 600 步）

- 背景：规则叠了多窗口后冗余（lag/闭环两段重复、yaw 规则三处、滑移处置两处、800/600 步数不一致）；
  用户改 max_steps 800→600。
- 重写原则=单一权威出处：
  - eval_notes（4209 字符）只留操作指令：EEF/GRIPPER 读回表、MOTION&LAG（lag+闭环合并一段）、
    CAMERA、YAW 两条硬规则+指针、BUDGET（600=仅一次经验证的尝试，≥300 步余额才允许开始闭合）、
    5 phase 程序（HOVER&VERIFY→DESCEND→CLOSE GATE 五分支读回→TEST LIFT→STAGED RAISE 滑移处置）。
  - prior_learnings（2977 字符）只留参考知识：yaw 完整判别规则 + 探针证据（摩擦/阈值/marginal 1mm/
    滑移签名/开爪推块/预算教训），不重复操作语句。
- 删除：CONTROLLER LAG 与 CLOSED LOOP 重复段、yaw 规则重复表述、sleep(1.5) 旧表述（统一 sleep(1.0)~30步）、
  所有“800 步”表述（统一 600）。
- 保留用户改动：max_steps=600。
- 质量门：eval_notes 4209 ≤8192 ✓、learnings 2977 ≤32768 ✓、两份均不再提 800、ruff ✓、pytest 31 passed ✓。

## 本窗口（20261113 GitHub 接入）：代码已推到自己的仓库

- 远程改造：原 `origin`（`https://github.com/robocurve/inspect-robots.git`）已重命名为 **`upstream`**；
  新增 **`origin` = `git@github.com:LeanderLi1014/inspect-robots.git`**（SSH key `~/.ssh/id_ed25519`
  已认证为 `LeanderLi1014`）。日常 `git push` / `git pull` 走自己的仓库，同步上游用
  `git fetch upstream && git merge upstream/main`。
- 分支：从 `main`（= `7720195`，与上游同点，故推送为快进）新建 **`grasp_red`**，已
  `git push -u origin grasp_red`，跟踪关系已建立。`main` 保持与上游一致、未改动。
- 提交 `f3744f3`：9 个改动文件（isaacsim `embodiment.py` +866 行、core 的
  `embodiment/eval/policy/rollout/task/types`）+ 14 个新文件（`assets/grid` 离线 ground plane
  资产 2MB、`download_assets.py`、`run_visual_llm.py`、`run_visual_llm_fixed.py`、
  `record_isaac_window.py`、`view_assets.py`、两份 prior_learnings、`agent.md`/`handoff.md`/`note.md`）。
- 未入库（`.gitignore` 已覆盖，勿手动 `git add -f`）：`logs/`（154MB 运行日志与视频）、`.venv/`（167MB）、
  `.env`（含 `DEEPSEEK_API_KEY`）、`.mypy_cache/`、`.pytest_cache/`、`.ruff_cache/`。
- 注意：本地 `.git/hooks` 未安装 pre-commit（`uv run pre-commit install` 才会启用），所以本次提交
  没有跑 ruff/mypy/pytest 门禁；提交前只做了密钥扫描（无命中）。推 PR 前建议手动跑
  `uv run pre-commit run --all-files`。
- 遗留：git 提交身份是 `leander <8690950+li-yue00@user.noreply.gitee.com>`（gitee 邮箱），
  GitHub 上不会把提交归属到 `LeanderLi1014` 账号；如需归属，用户可自行改
  `git config user.email` 为 GitHub noreply 邮箱后重做提交（未擅自改配置）。
- 下一步：若要开 PR，访问 https://github.com/LeanderLi1014/inspect-robots/pull/new/grasp_red 。

## 本窗口（20261113 抓取状态机）：把抓取约束从提示词搬进 Python（LLM + FSM）

用户的三个诉求全部落地：①「夹住后不许随意松开」→ 硬闩锁；②「环境自带 success 与只抬升的目标不一致」
→ 独立打分器；③「别让 LLM 独自负责所有动作约束」→ `pre_check` 状态机否决整条 move。

### 新增 `plugins/inspect-robots-isaacsim/scripts/grasp_fsm.py`（511 行）

- `GraspState`：x/y/z/yaw/fingers + `holding`/`slipping`/`grip_dz`/`grip_dxy`/`blocked_opens`。
- `GraspGovernor.sync(obs)`：只吃本体感受（`state["eef"]`、`state["gripper"]`）+ 特权 cube 位姿；
  首次拿到 cube 读值时用「静止时中心高 = 半宽」自标定方块宽度（≈40.6 mm）。
- **层1 `pre_check(waypoints) -> str|None`**（挂在 `LLMAgentPolicy(pre_check=...)`，见 `tools.py:752-759`）：
  在整条 `move_to` 播放前否决，**0 env 步代价**，理由字符串以
  `ToolResult(error="pre-check rejected this motion: ...")` 回给 LLM。六条规则：
  yaw 越界 ±0.79（给出等价值）／held 时 yaw 冻结／yaw 只许在 hover(z≥0.10) 且全程开爪时改／
  未 held 时只许在 z≤0.030 闭合／held 且路径 max z>0.045 时拒绝 OPEN（GRIPPER LATCH）／
  SLIPPING 时拒绝抬升／held 时单次抬升 >0.045 m 拒绝（**正是用户举例的 0.05→0.107**，
  消息直接给出允许的最大 z）。
- **层2 `enforce(action)`**（在 `step()` 里，物理边界）：held 且 z>0.035 时把 gripper 维改写回 0.0，
  计数 `blocked_opens` 并把拒绝理由注入观测；z≤0.035 视为有意放下，放行并解除闩锁。
- `status_lines()` → 写进 `Observation.extra["motion_report"]["lines"]`（`policy_adapter.observation_lines()`
  会渲染它，是 embodiment 向 LLM 说话的**唯一有效通道**；`extra["approvals"]` agent 插件不渲染）。
  只给触觉式结论、不给坐标：`grasp sensor: HELD (finger gap 43.9 mm for a 40.6 mm cube - 3.3 mm wider
  than the cube, so the pads are on edges/corners)` / `SLIPPING` / `NOTHING HELD`。
- `telemetry` → 并入 `StepResult.info`（仅日志与打分，不进提示词）：cube_x/y/z/yaw、grasp_held、
  grasp_slipping、finger_gap_mm、blocked_opens。
- `GovernedEmbodiment(IsaacSimEmbodiment)`：`read_target_cube()` 读 `env.unwrapped.scene["cube_2"]`
  的 `root_pos_w`/`root_quat_w`（异常时降级为「只看手指」并只打印一次）；`reset()` 额外打印
  `[governor] seed=... cube_2 spawn x/y/z/yaw`，用于跨 run 验证种子确实生效。
- `red_cube_lifted(min_z=0.10, hold_steps=10)`：peak 与 final 的 cube_z 都 ≥min_z（final 容 1 cm，
  因为最后一段抬升是斜坡）+ 尾部 10 步 `grasp_held` 全 True。

### `run_visual_llm.py` 改动

- `emb = GovernedEmbodiment(..., target_cube="cube_2")` 先构造，再
  `LLMAgentPolicy(..., pre_check=emb.governor.pre_check)`，`with emb:` 进入。
- scorer 改为 `[red_cube_lifted(...), success_at_end(), episode_length()]`；`max_steps=600`（用户手改，保留）。
- eval_notes 全量重写（4690 字符 ≤8192）：新增 `NAME ONLY THE DIMS YOU CHANGE`、`GRASP SENSOR`、
  `GOVERNOR (enforced in code, not advice)`；5 phase 改为按 grasp sensor 判读。
- `grasp_prior_learnings.md` +48 行：新增「GAP vs CUBE WIDTH 才是有效判据」（asymmetry 是弱信号，
  [+0.0216,-0.0223] 看似对称 0.7 mm，实际 gap 43.9 mm = 棱角夹持）与 20261113 run 的 5 条教训。

### 三个结论（写给下一个窗口）

1. **`success_at_end` 结构性恒为 0**：Isaac Lab `stack_env_cfg.py` 的
   `success = DoneTerm(func=mdp.cubes_stacked)` 要 cube_2 叠 cube_1 **且** cube_3 叠 cube_2，
   只抬升红块永远拿不到 → 必须用 `red_cube_lifted`。另：`cube_2` 才是红块（`cube_1` 蓝、`cube_3` 绿）。
2. **「Seed not set」是构造期警告，良性**：`ManagerBasedEnv.__init__` 在 `cfg.seed is None` 时打印，
   而 `reset(seed=...)` 内部会 `self.seed(seed)`；`eval()` 传的是
   `derive_seed(seed, scene.init_seed, epoch)`，所以确定性成立。`reset()` 现在打印 spawn 位姿，可跨 run 直接比对。
3. **步数成本 = 被命名维度的最大 ratio**（`tools.py:725-736`，`_RELATIVE_HEADROOM=1e-6` 可忽略，
   `max_speed_frac=0.8` 对已声明 `max_step` 的维度 scale=1.0）。夹爪读回跟随**手指**（夹住后 ≈0.55），
   所以每步重命名 `gripper:0.0` 白烧 `0.55/0.0125≈44` 步——日志里 44/44/56/80/112 全部吻合
   （80=1.0/0.0125 全行程闭合，112=(0.3735-0.15)/0.002 到 hover）。

### 澄清：日志证明夹爪不是「被命令松开」的

step 351 CLOSE（读回 `[0.0216,-0.0223]`，z=0.012）→ step 395 试提 z=0.05 仍 held（`[0.0214,-0.0222]`）
→ step 439 满提 z=0.107，读回 `z=0.1021` 且手指 `[0.0001,-0.0001]`＝**闭合空夹**（张开应读 ±0.04）
→ 方块已在抬升中滑脱，命令侧全程 `gripper=0.0`；step 446 才第一次命令 0.7 开爪。
即「夹住后又松开」是物理滑脱在前、开爪在后。闩锁仍按要求实现了（杜绝此类无谓开爪与瞎重试）。

### 质量门

- **离线烟测（不启 Isaac，用假 Observation + 假 cube 探针）**：用 `.venv/bin/python` 直接跑
  `GraspGovernor`，14+ 个场景全部符合预期，包括用户举例的 `z 0.047 -> 0.107`：
  `staged raise: with the cube held one move may raise at most 4.5 cm, and z 0.047 -> 0.107 is 6.0 cm.
  Raise to z <= 0.092, read the grasp sensor, then continue`；硬闩锁把 `grip 0.7 -> 0.0`；
  桌面释放（z≤0.035）放行并解除；无 cube 探针时仅凭手指仍能上闩。
- 烟测暴露并已修的两处真问题 + 一处可读性改进：
  1. 闭合规则原本只看路径**终点**高度，“一边下降一边闭合”会溜过去 → 改为路径级
     （`z_path[grip_path <= 0.5].max() > CLOSE_MAX_Z` 即拒），消息要求“开爪下降、到位后单独闭合”。
  2. `red_cube_lifted` 原本只查尾部 10 步连续，“中途脱落又夹住”会误判 1.0 → 改为
     “从首次达到高度的那一步到末尾全部 held” **且** 尾部 10 步全 held（后者保证斜坡顶就结束的
     真成功不被误杀）。已用 6 个合成 record 验证（ramp+hold=1.0、顶就停=1.0、抬后掉=0.0、
     中途脱手重夹=0.0、没抬高=0.0、无遥测=None）。
  3. `status_lines()` 新增“jaws shut on nothing”分支（gap ≤12mm），区分「空夹」与「开爪」。
- `ruff check .` 全仓 ✓（顺手修了旧草稿 `run_visual_llm_fixed.py:169` 的一个行尾空格，否则整仓 lint 不过）、
  `ruff format --check` ✓、eval_notes 4747 ≤8192 ✓、learnings 6029 ≤32768 ✓、`pytest` 2641 passed / 6 skipped ✓
  （mypy 只管 `src/inspect_robots` + `tests`，插件 scripts 不在范围内）。
- **尚未实跑**（需 GPU + 用户同意）：
  `cd inspect-robots && source .env && /media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/run_visual_llm.py --headless`

### 遗留

- `run_visual_llm_fixed.py` 与 `grasp_prior_learnings_revised.md` 是已入库的旧草稿（`f3744f3`），
  内容已并入正牌文件，现在是重复项；`_fixed.py` 还指向 `_revised.md`。未擅自删除，建议用户确认后清理。

## 本窗口（20261113 RGB-D + 近景相机）：给 LLM 补深度通道与度量位姿，Stage C 抓取成功

### 结论先行（计划三阶段全过）

- **Stage C 实跑成功**：`run_visual_llm.py --headless`（seed=0）→ `STATUS success`、
  **`red_cube_lifted=1.0`**（基线 0.0）、**`episode_length=435`**（基线 589/600，省 26% 步数）、
  `success_at_end=0.0`（结构性恒 0，只抬升不叠块，预期）。transcripts/20261113_082806_1d0ddf14。
- **Stage B 标定校验 4/4 PASS**：RGB-D 推导位姿 vs 真值，x/y 误差 ~1.2 mm、yaw ≤0.008 rad
  （门槛 1 cm / 0.1 rad）。真值仅离线校验，绝不进 policy 观测。logs/probe_stageB.log。
- **Stage A 渲染探针**：near 机位定稿 `(0.86, 0.0, 0.225)`（4 seed 全框住三块、~1.6x 远景像素跨度）。
- 质量门：pytest **70 passed**、ruff check/format ✓、插件目录 `mypy src` Success。

### 核心设计（保持 VLA 范式，core 零改动）

- 三路相机：`base_rgb` 512² 远景（原 pose 不变）、`base_depth` 512²×1（**同一物理传感器**的深度输出，
  一个 CameraCfg 挂 rgb+distance_to_image_plane 两个 ObsTerm）、`near_rgb` 512² 固定近景。
- 深度读数走 core 已有的 `extra["motion_report"]` 渲染通路（policy_adapter.observation_lines），
  **不改 src/inspect_robots 任何文件**。`_annotate` 改为合并上游 lines 而非覆盖（否则吞掉深度行）。
- 度量位姿全部来自传感器图像 + 自标定外参（从传感器 `pos_w`/`quat_w_ros`/`intrinsic_matrices` 读回），
  **不是仿真真值**。每观测一行 `depth: red cube x=.. y=.. z=.. yaw=.. (RGB-D derived)`。

### 顶面估计器（本窗口关键创新，rgbd_perception.py）

- 旧 silhouette 路径（质心 + 中位深度）有 ~1 cm 偏置：中位深度落在**近表面**而非方块竖直轴。
- 改为：深度图法线（np.gradient + cross，朝相机翻转）→ 选 up-facing(n_z>0.7) 最大连通域 →
  高度门控（top_z=95 百分位，保留 z>top_z-0.008，去除 glossy 桌面红色反光）→ 顶面 3D 质心 = 竖直轴
  （x/y ~1.2 mm）；顶面水平 footprint 的 (x,y) 最小面积矩形 = 无透视 skew 的 yaw；
  底高 = 侧面(n_z<0.3) z 的 2 百分位；z=(top+bottom)/2；`height_m=top-bottom`。
- 顶面被手遮挡时回退 silhouette，lines 追加 `[silhouette fallback: ~1 cm bias]` 标记。
- 纯 numpy + 标准库，无新依赖；单次 ~10 ms（padded crop 只算几千像素）。

### governor 宽度修复（t12，Stage C 阻断缺陷）

- 旧 `sync()` 用 `2000*z(root)=40.6 mm` 自标定宽度，但物理 root 比方块几何中心低 ~2 mm，
  实测边长 **44.6 mm** → 满 face 夹持（gap≈44.6）被 `excess>1.5` 误报为 edges/corners → LLM 开爪循环。
- 修法：`CubeEstimate.height_m`（顶面到底 rim 跨度）→ `RgbdPerception.last_estimate` →
  `embodiment.last_cube_estimate` property → `GovernedEmbodiment._sync_measured_width()`
  （reset/step 的 governor.sync 后调用）→ `GraspGovernor.set_cube_width_mm()`（15-100 mm 合理性门）。
  只有 top_face fix 带跨度（height_m>0），silhouette 回退保留旧宽度。2*z 降级为粗略回退。
- 实跑验证：闭合时读「42.7 mm gap on the **44.8 mm** cube - face-to-face contact」，3 次 face-to-face、
  0 次 edges/corners 误报。

### 关键事实 / 坑（写给下一个窗口）

1. **IsaacLab 3.0 四元数一律 (x,y,z,w)**：grasp_fsm.read_target_cube 原按 wxyz 解包是既有 bug
   （governor yaw 偏 ~π），已修。`_w` 后缀 = world frame，与分量顺序无关。
2. **reset 渲染早于物理落定**：reset 观测的图像/深度读数反映**未落定**的方块（seed0 reset 读 x=0.551，
   落定后真值 0.5167）。探针用 `--settle N`（hold Action step N 次）后渲染才与真值吻合。
   实跑里 LLM 按 eval_notes 在 hover 复核自我纠正（hindsight 明确写「trust the hover metric reading」）。
3. **方块颜色 → 索引**：cube_1=蓝、cube_2=红、cube_3=绿（stack_joint_pos_env_cfg.py）。target_cube="cube_2"。
   上一轮「红块=cube_1」是 reset 未落定造成的误判，已用 settle 后像素 + 资产贴图均值 RGB 推翻。
4. **mod-90 yaw 距离必须 wrap_yaw**：`fmod(x+π/4,π/2)-π/4` 保号，会把几乎相同的 yaw 报成 ~π/2。
5. **相机几何**：共享 rot (-0.61237,-0.61237,0.35355,0.35355)；right=+y、down=(+0.5,0,-0.866)、
   forward=(-0.866,0,-0.5)；光轴交桌面于 x = pos_x - 1.732*(pos_z-0.02)，故 near 机位必须瞄准方块簇
   (x≈0.51)，沿远景光轴滑动无效。fx=fy≈586.4、cx=cy=256（512²）。
6. **mypy 必须在插件目录跑** `mypy src`（repo 根跑会报 import-not-found 噪音）；pytest/ruff 用
   `env -u PYTHONPATH -u ROS_DISTRO -u AMENT_PREFIX_PATH -u CMAKE_PREFIX_PATH uv run --no-sync`（避 ROS 污染）。

### 已知局限（非阻断，后续可选）

- **抬升中 width 会过读**：方块在空中倾斜时 `_top_face_fix` 的侧面底高百分位可能把跨度读到 ~74.8 mm
  （合理性门 15-100 mm 接受了它）。LLM 正确改用 finger gap 作夹持信号，未影响成功。若要修：抬升阶段
  冻结宽度为桌面期的实测值，或收紧合理性门上界。
- 每轮 3 张图 token 成本上升；若超预算可把 base_depth 降到 256²（本期未做）。
- `run_visual_llm_fixed.py` 本期未动（旧草稿）。

### 本窗口改动的文件

| 文件 | 改动 |
|---|---|
| `src/inspect_robots_isaacsim/embodiment.py` | `_CAMERA_RIG` 多相机 + near pose；`_DEPTH_STREAMS`；`_inject_camera` 多传感器多 ObsTerm；`_to_depth_image`/`_metric_depth`；`_to_observation` 留存原始深度 + `_rgbd_lines`；`_camera_calibration` 读回传感器内外参；`camera_record_name`；`last_cube_estimate` property |
| `src/inspect_robots_isaacsim/rgbd_perception.py`（新增） | 红块分割、顶面估计器、反投影、CameraCalibration、CubeEstimate(source/height_m)、last_estimate、lines |
| `scripts/grasp_fsm.py` | read_target_cube 四元数 xyzw；`_annotate` 合并 motion_report；`set_cube_width_mm`；`_sync_measured_width`；2*z 降级回退 |
| `scripts/run_visual_llm.py` | 三路相机声明；eval_notes 重写 CAMERAS/DEPTH READOUT/YAW（6147≤8192）；camera_record_name="near_rgb" |
| `scripts/probe_rgbd.py`（新增） | Stage A/B 离线探针：--settle/--sweep/--dump-npz，真值对比门禁 |
| `tests/test_rgbd_perception.py`（新增） | 70 测试：深度归一化/分割/反投影/光线投射立方体顶面/反光/遮挡回退/last_estimate/width 接线/_annotate 合并 |

### 复跑命令

```bash
cd /media/li/1/inspect_robots/inspect-robots && source .env
/media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/run_visual_llm.py --headless
# 离线标定校验（不跑 LLM）：
/media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/probe_rgbd.py --settle 12 --seeds 0 1 2 3
```

## 本窗口（换色抓取）：TARGET_CUBE 单开关 + eval_notes 精简

> 需求：不想抓红色时，换抓取目标要尽量简便；同时精简 eval_notes。

### 做了什么

- **唯一开关**：`scripts/run_visual_llm.py` 顶部 `TARGET_CUBE = "cube_2"`（cube_1=蓝 x~0.40 / cube_2=红 x~0.55 / cube_3=绿 x~0.60）。改这一行即可换目标：instruction、eval_notes 措辞、RGB-D 颜色分割、夹爪锁存、抬升打分全部自动跟随。
- **颜色映射单一来源**：`grasp_fsm.py` 新增 `CUBE_COLORS = {"cube_1": "blue", "cube_2": "red", "cube_3": "green"}`；`GovernedEmbodiment` 据此设置 `cube_color`。
- **感知泛化**：`rgbd_perception.py` 的 `red_cube_mask` 泛化为 `cube_mask(rgb, color)`（红/绿/蓝通道主导判据，阈值不变）；`red_cube_mask` 保留为兼容别名；`RgbdPerception(calibration, color=...)`，`depth:` 读数行按目标颜色命名。`embodiment.py` 新增 `cube_color` 属性（默认 red）并在懒构建感知时传入。
- **打分器改名**：`red_cube_lifted` → `cube_lifted`（metric 名同步改），旧名保留为别名，`run_visual_llm_fixed.py` 等旧引用不受影响。
- **eval_notes 精简**：4747 → ~4385 字符（三种目标均 ≤8192），全部操作规则保留（五阶段流程、governor 四规则、步数预算、校正公式），只压缩冗余措辞；颜色全部模板化（`{target_color}` / `{ignore_colors}`）。
- **prior_learnings 颜色无关化**：`grasp_prior_learnings.md` 去掉 red/cube_2 硬编码，改为 "target cube"，并注明三块尺寸/物理相同、规则通用。

### 验证

- 插件测试 74 passed（含新增蓝/绿掩码、未知颜色报错、读数行颜色命名 4 个测试）；ruff 全过。
- 三种 TARGET_CUBE 下 instruction/eval_notes 渲染校验通过。

### 注意事项 / 下一步

- **cube_3（绿）在 x~0.60**，超出 eval_notes 所述 "x > 0.58 抬升失速" 边界，换绿块前先验证可达性；蓝块（x~0.40）最稳妥。
- 若要抓场景外的新颜色（如黄）：需自制 USD 或改材质，建议在 embodiment 里仿 ground plane 覆盖方式覆写 `scene.cube_2.spawn`，不改 IsaacLab 全局源码；并在 `CUBE_COLORS`/`_COLOR_CHANNEL` 增加对应颜色。
- `run_visual_llm_fixed.py` 仍是旧草稿，未同步本次改动。
- 换色后首跑建议观察 `depth:` 行是否正常检出（分割阈值沿用红块标定，蓝/绿块饱和度相近，理论可用，未经真机渲染验证）。

## 本窗口（通用抓取起步）：视觉伺服引擎 + 通用物体感知 + LLM 可调用伺服技能

> 方向转向：用户要做**通用抓取**（如杯子），明确「既然用 LLM 代替 VLA，就不要用强约束算法把目标锁死在方块」。
> 架构定调：**LLM 当大脑（慢规划/语义/何时调技能）+ 技能插件当肌肉（快执行）**。本窗口落地第一块技能：视觉伺服。

### 结论先行

- 新增三个**物体无关**的纯 numpy 模块（伺服引擎 / 通用感知 / 伺服技能）+ 24 个单测，全部离线可测、质量门绿。
- **方块 run 零改动**：伺服技能经 embodiment 的 opt-in `contribute_tools` 钩子暴露，`servo_skill=False` 默认关闭，
  原有 74 个方块测试 + 新增 24 = **98 passed**，ruff/format/mypy 全过。
- **尚未实跑**（需杯子资产 + Isaac）：本窗口只验证了模块数学与闭环逻辑（合成点云/深度图/被控对象），
  真抓杯子还需通用感知接场景 + 资产到位 + 实跑迭代。

### 诚实的定位（写给下一个窗口，避免误区）

- **视觉伺服通用的是「对准」，不是「抓取规划」**。抓无规则物品四步：① 分割找物体 ② **决定抓哪里**（对映面/力闭合，难点）
  ③ 把爪对准选定位姿（伺服只做这步，物体无关）④ 闭合抬升验证。伺服是通用**执行器**，不是通用**规划器**。
  「抓哪里」仍要靠 VLM affordance 推理或抓取网络（AnyGrasp 等），伺服补不上这块。
- 完整通用版 = 通用感知 + 通用抓取位姿源（VLM/抓取网）+ 视觉伺服对准。本窗口做了感知 + 伺服两块。
- 静态物体 + 好感知时，伺服比 move_to 增益有限；伺服真正价值在**闭环纠正不确定/移动目标**、对准阶段不花 LLM 调用。

### 新增文件

| 文件 | 作用 |
|---|---|
| `src/inspect_robots_isaacsim/visual_servo.py` | 物体无关笛卡尔视觉伺服（PBVS）。`CartesianServo.step` 比例修正 + yaw 最短角 wrap + 逐步钳位（匹配 `_EEF_MAX_STEP`）；`servo_align` 三回调闭环（read_target/read_eef/send_target），可被 Isaac 驱动也可用模拟被控对象单测 |
| `src/inspect_robots_isaacsim/object_perception.py` | 通用 RGB-D 感知。**深度前景分割**（高于支撑面的点，非颜色）+ 可选 ROI/颜色 hint 排除机械臂；`object_metrics` 纯函数算质心/包围盒尺寸/高度/footprint yaw/`fill_ratio` 圆度诊断（`roundish` 时 yaw 无意义）。复用 rgbd_perception 的 CameraCalibration/几何工具，不碰方块特化逻辑 |
| `src/inspect_robots_isaacsim/grasp_skill.py` | LLM 可调用伺服技能。`grasp_target`（物体估计→顶抓位姿，圆形保持 yaw）+ `servo_burst`（理想跟踪模型生成绝对路点）+ `ServoGraspSkill.align_burst`（感知→伺服块→ToolResult）+ `servo_grasp_tool`（OpenAI schema 工具工厂） |
| `tests/test_visual_servo.py`（9） | wrap/钳位/比例/yaw 短角/收敛/静态收敛/移动目标跟踪/丢目标/预算 |
| `tests/test_object_perception.py`（8） | 方块/圆柱点云度量、方vs圆 fill、深度前景分割、空场景 None、ROI 排除、颜色 hint、读数行 |
| `tests/test_grasp_skill.py`（7） | grasp_target 质心/yaw、圆形保持 yaw、伺服块收敛/已对齐保持、align_burst 出块/无物体报错、工具 schema + ToolLibrary.execute |

### embodiment.py 改动（additive，gated）

- 构造参数 `servo_skill: bool = False`；属性 `_servo_perception`/`_servo_skill_obj`（懒构建）。
- 新增 `contribute_tools(action_space)`（鸭子类型钩子，core `eval._bind_contributed_tools` 消费）：
  仅当 `servo_skill=True` 且 `action_mode=="eef_abs"` 才返回含 `servo_grasp` 的 ToolLibrary，否则空库 → 方块 run 无新工具。
- **关键事实**：观测 `images["base_depth"]` 是**显示归一化 uint8**，metric 深度单独存 `_last_depth`。
  所以工具 `run` 必须是 embodiment 闭包（捕获 self 读 `_last_depth` + `_camera_calibration`），技能本体则接收 metric 深度数组以便单测。

### 闭环模型（框架兼容）

- 工具模型：`Tool.run(args, observation) -> ToolResult`，`ToolResult.chunk` 携带动作块由框架播放。
- 伺服作为工具 = 每次调用读当前 metric 深度→感知→算一段伺服修正块→返回；LLM 反复调用形成**外层闭环**（块内是短开环）。
- 伺服块用理想跟踪模型生成（每步钳位到 IK 可收敛的步限，故假设成立）；`ActionChunk` 至少 1 个动作（已对齐则返回保持）。

### 质量门

- 插件 `pytest tests/` → **98 passed**（原 74 + 新 24，方块测试零破坏）。
- `ruff check` + `ruff format --check` ✓；插件目录 `mypy src` → Success（6 source files）。
- 命令：`cd plugins/inspect-robots-isaacsim && env -u PYTHONPATH -u ROS_DISTRO -u AMENT_PREFIX_PATH -u CMAKE_PREFIX_PATH uv run --no-sync pytest tests/ -q`（mypy 同理在插件目录跑 `mypy src`）。

### 下一步（待用户拍板 + 资产）

1. **杯子资产**（用户自己找）：直径 50-70 mm（<80 mm 爪 span）、高 80-120 mm、有碰撞体、质量 0.1-0.3 kg。本地无杯/瓶 USD（Isaac Props 仅 Blocks/Mounts）；程序化 `CylinderCfg` 可离线代理。
2. **通用抓取脚本**（新建，保留方块 run）：启用 `servo_skill=True` + 通用感知接场景 + LLM 提示词改为「推理抓哪里→调 servo_grasp→闭合→抬升」。
3. **实跑迭代**（需 GPU + Isaac）：本窗口模块已离线验证，但感知接真实场景（机械臂排除、桌面高度标定、抓取高度选择）需实跑调参。
4. 可选演进：VLA 动作专家插件（接 xpolicylab 客户端 / pi05 serve，需权重 + 5090 兼容，离线门槛高）。

---

## 本窗口（杯子资产到位）

**用户请求**：找开源可直接下载的杯子资产，放到本地方块一起。

### 资产来源（无需联网）

- 本地 Isaac Sim 自带 **MuJoCo 马克杯**（Apache-2.0 开源）：
  `/media/li/1/isaac-sim-standalone-6.0.1-linux-x86_64/exts/isaacsim.pip.newton/pip_prebundle/mujoco_warp/test_data/mug/`
  含 `mug.obj`（2.2 MB 真实网格，Meshlab 生成，12272 顶点/24544 面）+ `mug.png`（贴图）+ `mug.xml`（物理定义）。
- obj 单位是**厘米**（xml `scale=.01`）；原始杯身直径 ~89 mm、高 ~72 mm、带把手。
- 原杯 89 mm > Franka 80 mm 爪 span → **缩放 0.7** 使杯身可抓。

### 产出

| 文件 | 作用 |
|---|---|
| `scripts/make_mug_asset.py`（插件内，可复现） | obj→USD 转换：y-up→z-up（绕 x +90°）+ 厘米→米 + 缩放 0.7；建刚体/圆柱碰撞/贴图材质/物理材质 |
| `/home/li/isaac_assets/Assets/Isaac/6.0/Isaac/Props/Cups/mug.usd`（407 KB） | 杯子资产，与方块 `Props/Blocks/` 同级 |
| `.../Props/Cups/mug.png`（37 KB） | 贴图（相对路径引用） |

### USD 结构（照 red_block.usd 的物理 setup）

- `/mug`（Xform，defaultPrim，upAxis Z，metersPerUnit 1）：`RigidBodyAPI` + `MassAPI`（mass 0.12 kg）。
- `/mug/collision`（Cylinder，r=31.3 mm/h=50.3 mm，purpose=guide 不可见）：`CollisionAPI` + `material:binding:physics`→`/mug/PhysicsMaterial`。
  **为什么用圆柱代理**：mug 网格是凹的（杯腔+把手），PhysX 动态刚体需凸碰撞；圆柱匹配杯身→夹爪抓干净稳定的圆柱（把手仅视觉）。
- `/mug/visual`（Mesh，刚体子节点故随动）：完整 mug 网格 + faceVarying `primvars:st` + `material:binding`→贴图材质（UsdPreviewSurface + UsdUVTexture）。
- `/mug/PhysicsMaterial`：`PhysicsMaterialAPI` static 0.8 / dynamic 1.0 / restitution 0（与方块一致）。
- 最终尺寸：杯身直径 **62.6 mm**、高 **50.3 mm**；visual bbox z∈[0, 0.0503]（直立），把手朝 +x 伸到 0.055。

### 验证

- pxr（USD 0.25.11，isaac6_env 可独立导入）开 stage 检查：defaultPrim/upAxis/mpu、刚体+质量、圆柱碰撞+purpose、visual 材质绑定、物理材质绑定+摩擦、world extent 全通过。
- `ruff check` + `ruff format --check` 脚本全过；重跑脚本可复现生成。
- **未跑 Isaac 实spawn**（资产结构有效且镜像方块物理 setup，但 IsaacLab RigidObjectCfg 实spawn 需运行时验证）。

### 关键事实 / 踩坑

- pxr 独立导入可用（`KindRegistry` 新模块没有，核心 Usd/UsdGeom/UsdPhysics/UsdShade/Sdf/Gf/Vt 齐全）。
- `UsdGeom.Mesh` 无 `CreatePrimvar`→用 `UsdGeom.PrimvarsAPI(prim).CreatePrimvar`；primvar indices 须显式 `prim.CreateAttribute("primvars:st:indices", Sdf.ValueTypeNames.IntArray)`（否则 Empty typeName 报错）。
- 写 `/home/li/isaac_assets`（workspace 外）本环境未被沙箱拦。
- 资产路径可经 `{ISAAC_NUCLEUS_DIR}/Props/Cups/mug.usd` 解析（镜像根 `/home/li/isaac_assets/Assets/Isaac/6.0/Isaac`，与 red_block 同机制，本地命中不联网）。

### 下一步（资产已就绪，剩脚本 + 实跑）

1. **通用抓取脚本**（新建，保留方块 run）：用 `Props/Cups/mug.usd` 替/增物体，启用 `servo_skill=True` + 通用感知接场景 + LLM 提示词改「推理抓哪里→调 servo_grasp→闭合→抬升」。抓取高度建议杯身中部（~0.025 m）。
2. **Isaac 实跑迭代**：验证 RigidObjectCfg 实spawn 圆柱碰撞代理、机械臂排除、桌面高度标定、抓取高度调参。
3. 可选：若要更真碰撞（含把手）可改凸分解；若要原尺寸杯可改抓把手（GRASP_SCALE=1.0）。

---

## 本窗口（通用抓取脚本建立）

**用户请求**：「建立」（接上窗口末问「要我现在就建通用抓取脚本吗」）。

### embodiment.py 改动（4 个 additive 参数，默认保方块零改动）

- `scene_hook: Callable[[Any],None] | None = None`：在 `_ensure_env` 里 `parse_env_cfg` + `_localize_ground_plane` 后调用，改 `env_cfg.scene`（换物体/改位姿/禁事件）。
- `perception_mode: str = "cube"`（"cube"|"object"）：`_rgbd_lines` 据此选 RgbdPerception（颜色）或 ObjectPerception（深度前景）。注意两者 `.lines()` 参数顺序不同：Rgbd `(rgb, depth)` vs Object `(depth, rgb)`。
- `servo_roi: tuple|None` / `servo_table_z: float=0.0`：传给 ObjectPerception（`_rgbd_lines` 与 `contribute_tools` 两处），ROI 排除机械臂/distractor。
- 验证：98 passed、mypy src Success、ruff src/tests 全过（方块零回归）。

### 新增 `scripts/run_grasp_mug.py`（254 行）

- `MugGraspEmbodiment(GovernedEmbodiment)`：强制 `target_cube="cube_2"`/`perception_mode="object"`/`servo_skill=True`/`servo_roi`/`scene_hook`。复用 governor（hover/close/latch/staged-raise）+ `cube_lifted` scorer（读 mug 实体遥测，name="mug_lifted"）。重写 `_sync_measured_width`：喂杯身直径 `min(size_x,size_y)`（而非方块用的高度）。
- `_mug_scene_hook(env_cfg)`：lazy import isaaclab；`cube_2.spawn=UsdFileCfg(mug.usd)` + init pos `[0.5,0,0.002]`（mug root=杯底）；cube_1/cube_3 停到 y=±0.30（ROI 外，保留实体因 stock obs term 引用）；`env_cfg.events.randomize_cube_positions=None`（EventManager 跳过 None term，固定位姿）。
- 常量：`MUG_USD`、`SERVO_ROI=(0.42,0.66,-0.12,0.12)`（排除_rest 机械臂 x<0.42）、`GRASP_HEIGHT=0.025`（杯身中部，<governor close 门 0.03）。
- LLMAgentPolicy：deepseek-flash、`pre_check=emb.governor.pre_check`、`depth="off"`（servo 工具闭包自读 metric 深度，与发给 LLM 的图无关）、`max_speed_frac=0.8`。提示词核心：**先在机械臂 rest 时调 servo_grasp 对准**（手移过 mug 后深度前景可能看到机械臂）→验证→闭合→试抬→分段抬升。round mug 保持 yaw~0。

### 关键事实 / 设计决策

- stock stack 场景实体是 `RigidObjectCfg + UsdFileCfg`（active cfg 已用本地绝对路径），换 mug 只需改 `cube_2.spawn.usd_path`；保留实体名 cube_2 使 governor probe/scorer 零改动跟踪 mug。
- active IsaacLab 在 `/home/li/IsaacLab`（python import 解析于此）；EventManager `_prepare_terms` 遇 `term_cfg is None` continue→可安全禁事件。
- **机械臂排除是难点**：ObjectPerception 深度前景含机械臂；v1 用 ROI + 「rest 时先调 servo」缓解，完全鲁棒需语义分割（超出范围）。需实跑调 ROI。
- governor pre_check 主要针对 move_to；servo_grasp chunk 只对准（开爪）故安全；step 级 latch 仍保护每个 action。

### 质量门

- 插件 98 passed、mypy src Success（6 files）、ruff src/tests 全过；两脚本（make_mug_asset/run_grasp_mug）ruff check+format 全过。
- 脚本离线可导入（isaac6_env python，顶层 import 不触发 Isaac；isaaclab import 在 hook 内 lazy）。
- **未跑 Isaac 实spawn**：mug 实spawn、ROI/机械臂排除、抓取高度需运行时迭代。

### 下一步（当前待办：Isaac 实跑）

1. 实跑：`cd plugins/inspect-robots-isaacsim && source ../../.env && /media/li/1/isaac6_env/bin/python scripts/run_grasp_mug.py`（可 `--headless`）。
2. 验证：mug 是否正立spawn在桌面、servo_grasp 是否锁 mug（非机械臂/cube）、object 读数是否准、抓取高度是否夹住杯身。
3. 调参：SERVO_ROI（机械臂排除）、GRASP_HEIGHT（夹住杯身中部）、必要时 mug init z。看 logs/mug_cam.mp4 复盘。
4. 可选：若 servo 在机械臂进入 ROI 后锁错目标，考虑给 servo_grasp 传 color hint 或语义分割；若需原尺寸杯改抓把手。

---

## 本窗口（杯身实跑成功 → 升级抓杯把）

### 杯身实跑结果（用户跑 GUI 版）

- **物理成功**：servo_grasp 趁臂 rest 锁杯身质心 (0.508,-0.001)→174 伺服步对准→LLM move_to 压 z 0.024（进 close 门 0.03）→闭合（HELD、gap 58mm）→分段抬 0.05→0.085→0.105（0.09 被 4.5cm 帽拒）→done。eef z≈0.097、杯子离桌 HELD。episode_length 311。
- **架构证实**：不是纯伺服——LLM（deepseek-flash）全程主导 ~8 次工具调用决策，servo_grasp 只是其中一个「对准」工具。每行 `[agent] <<` 是 LLM 推理，`usage` 是 token 用量。
- **`mug_lifted=0.0` 诊断**：判分标定问题。scorer `min_z=0.10` 按方块中心标定，读 mug 根节点（杯底）z；杯底相对 eef 低 ~0.023m，eef 0.097→杯底峰值 ~0.074<0.10→判 0。抓取本身成功。
- **遗留小 bug（已修）**：viewport 录像 ffmpeg 报 `Unrecognized option 'crf'`——根因：`_finalize_video` 用 `shutil.which("ffmpeg")`（Isaac 改过的 PATH 下解析到缺 libx264/crf 的构建），而相机用的 `_encode_frames` 走绝对路径 `/usr/bin/ffmpeg`+清 LD 环境+glob。已把 `_finalize_video` 改用同一 `_encode_frames` helper（embodiment.py）。离线合成帧实测编码 ok=True、mp4 生成。相机视频 `mug_cam.mp4` 一直正常。

### 升级抓杯把（用户要求：min_z 更高 + 抓把 + 调大 + 物理属性）

- **资产** `scripts/make_mug_asset.py`：`GRASP_SCALE=1.0`（原尺寸杯身 89.4mm/高 71.9mm，>80mm 爪 span 故必须抓把）、`MASS_KG=0.35`（真实陶瓷杯）。新增**杯把外侧竖杆碰撞盒** `/mug/handle_collision`（UsdGeom.Cube size=1 + translate/scale 到 bar bbox；中心 (0.0707,0,0.0393)、size (0.0156,0.0145,0.0436)，y=14.5mm 为捏厚）；与杯身圆柱同为 /mug 刚体子节点、同绑 PhysicsMaterial。重力由 scene_hook `RigidBodyPropertiesCfg(disable_gravity=False)` 启用。pxr 验证：RigidBodyAPI+MassAPI(0.35)+两碰撞体（guide）全过。
- **servo 技能** `grasp_skill.py`：`grasp_target(..., offset=(0,0))` x/y=质心+offset；`align_burst(..., grasp_offset=(0,0))`；`servo_grasp_tool` schema 加 `grasp_offset_x/y`。`embodiment.py` 闭包传 `grasp_offset=(args.get('grasp_offset_x') or 0, ...)`。
- **governor** `scripts/grasp_fsm.py`（注意：在 scripts/ 不在 src/）：`GraspGovernor.__init__` 加 `jaw_window=JAW_WINDOW`/`finger_empty=FINGER_EMPTY`（存实例 attr，用于 `_cube_in_jaw`/`_pads_on_something`/`status_lines`）；`set_cube_width_mm` 下限 15→5mm（杯把细）；`GovernedEmbodiment.__init__` 加同名参数转发。默认值保方块零改动。
- **脚本** `run_grasp_mug.py`：`GRASP_HEIGHT=0.028`（杯把下部 z≤0.03 close 门）、`GRASP_OFFSET_X=0.065`、`HANDLE_WIDTH_MM=14.5`、`MIN_LIFT_Z=0.15`、`MUG_JAW_WINDOW=0.09`、`MUG_FINGER_EMPTY=0.003`。`MugGraspEmbodiment` setdefault jaw_window/finger_empty；`_sync_measured_width` 改喂 HANDLE_WIDTH_MM。instruction/eval_notes 重写为抓杯把（+x offset、细杆 14.5mm、抬到 eef z~0.185 使杯底过 0.15）。

### 关键事实 / 设计决策

- **杯把几何**（scale1.0）：杯把外侧竖杆 x≈0.0785、y 厚 14.6mm、z 0.018–0.061；夹爪沿 y（yaw0）捏竖杆。指缝 ~7.3mm>原空夹阈 6mm 但边际，故 mug 降 finger_empty=0.003。
- **偏移夹持难点**：杯中心（根节点）偏离抓取点 ~0.07m>原 JAW_WINDOW 0.03→`_cube_in_jaw` False→latch 不 arm。故 mug 宽窗 0.09。grip_dxy≈(-0.07,0)、grip_dz≈-0.028 随抬升保持不变→continuity OK。
- **scorer 读杯底 z**：min_z=0.15 需 eef z≥0.178（杯底=eef-0.028）；提示词抬到 0.185→杯底 ~0.157。
- governor 代码在 `scripts/grasp_fsm.py`（run_grasp_mug `from grasp_fsm import ...`），**不在 src/**。

### 质量门

- **2641 passed, 6 skipped**（全仓 suite，方块零回归）、mypy src Success（6 files）、ruff src/scripts All checks passed。
- governor 离线验证：杯把（宽窗 0.09+finger_empty0.003）latch=True；方块默认 governor 对杯把偏移=False（正确拒）；方块 face-to-face 默认=True。
- run_grasp_mug.py 离线导入 OK（isaac6_env），常量/类/offset 接线全对。
- **未跑杯把 Isaac 实spawn**：杯把碰撞可捏性、offset 锁定、宽窗 latch、抬升高度需运行时迭代。

### 下一步（当前待办：杯把 Isaac 实跑）

1. 实跑：`cd /media/li/1/inspect_robots/inspect-robots/plugins/inspect-robots-isaacsim && source /media/li/1/inspect_robots/inspect-robots/.env && /media/li/1/isaac6_env/bin/python scripts/run_grasp_mug.py`（可 `--headless`）。注意工作区根多一层 `inspect-robots`。
2. 验证：mug 正立 spawn（重力）、servo_grasp+offset 是否锁杯把杆（非杯身/臂）、闭合 HELD gap~14.5mm、宽窗 latch arm、抬到 eef z~0.185 使 `mug_lifted=1.0`。
3. 调参：`GRASP_OFFSET_X`（杯把杆 x）、`GRASP_HEIGHT`（杆下部）、`SERVO_ROI`（臂排除）、必要时 `MUG_JAW_WINDOW`。看 logs/mug_cam.mp4 复盘。
4. 可选：若杯把太细夹不稳，加厚碰撞盒或改抓杯把上横杆。（viewport ffmpeg crf bug 已修。）

---

## 本窗口（杯把首跑：夹取成功但抬升失败 → 修摆动误判 + 视频确认）

### 杯把首跑结果（用户跑 GUI）

- **夹取成功**：servo_grasp(grasp_height=0.028, grasp_offset_x=0.065) 锁杯把杆（质心 0.512+0.065→eef x0.577）→172 伺服步→sleep  settle z0.0297→闭合 HELD 指缝 13.6mm（细捏）→宽窗 latch ARMED。杯把碰撞盒+offset+governor 宽窗全生效。
- **抬升失败**（mug_lifted=0.0，episode_length 570/600）：只抬到 eef z≈0.0835（杯底 ~5-6cm），未到 0.15。链条：首次抬升 z0.0745 报 SLIPPING（杯摆动漂移>12mm）→LLM 下降 re-seat→SLIPPING sticky 拒抬→反复开合爪（每次 ~80 步）烧预算→z0.082 latch RELEASED（漂出 JAW_WINDOW）→NOTHING HELD 且爪闭（grip0.17）→pre-check close 门拒所有抬升→预算耗尽。
- **关键诊断**：指缝全程稳定 13.6mm（杯把真被夹住），是 governor 的**位姿判据对悬挂摆动太敏感**（杯被把吊起自由摆/倾，根节点相对夹爪漂移）。立方体调的 SLIP_DRIFT=0.012/JAW_WINDOW 不适配。

### 修复

- **governor** `scripts/grasp_fsm.py`：`GraspGovernor.__init__`+`GovernedEmbodiment.__init__` 再加 `grip_window=GRIP_WINDOW`/`slip_sag=SLIP_SAG`/`slip_drift=SLIP_DRIFT` 可配置（存实例 attr，用于 `_cube_in_jaw` vertical / `_slipping`）；默认保方块。
- **脚本** `run_grasp_mug.py`：`MUG_JAW_WINDOW=0.12`（原0.09）、`MUG_GRIP_WINDOW=0.10`、`MUG_SLIP_SAG=0.035`、`MUG_SLIP_DRIFT=0.04`（原0.012）；`MAX_STEPS=900`（原600）。子类 setdefault 这三个新参。提示词：BUDGET 900+规划（servo一次~170/闭合一次~80/留400+抬升）、抬升帽问 4.2cm（避 4.5 边界拒）、GRASP SENSOR 加「摆动不是掉落，指缝稳定就不要开合爪」。
- **视频 UX** `embodiment.py`：`_finalize_video` 加 `print("[video] finalize viewport: ok=... count=... out=...")`（原成功走 logger.info 被 WARNING 级过滤，用户看不到）。

### 视频现状（两种都成功）

- `logs/mug_cam.mp4` 484KB（近景 near_rgb，190帧）+ `logs/mug_run.mp4` 2.1MB（视口，crf 修复生效）。用户「没看到视频」是因为视口成功消息被日志级别过滤（文件其实生成了），已加 print。

### 质量门

- **2641 passed, 6 skipped**（零回归）、mypy src Success、ruff src/scripts 全过。
- 离线摆动模拟（eef z0.028→0.0835、杯中心摆 +2.5cm x/+1cm y）：旧阈（slip_drift0.012）slipping=True（bug）→新阈（0.04）holding=True/slipping=False。
- **未重跑 Isaac 验证抬升修复**。

### 下一步（当前待办：重跑验证抬升）

1. 重跑：`cd /media/li/1/inspect_robots/inspect-robots/plugins/inspect-robots-isaacsim && source /media/li/1/inspect_robots/inspect-robots/.env && /media/li/1/isaac6_env/bin/python scripts/run_grasp_mug.py`。
2. 验证：抬升过程不再误报 SLIPPING/RELEASED、HELD 保持到 eef z~0.185、`mug_lifted=1.0`（杯底过0.15）、900 步够用。看 `[video] finalize viewport: ok=True` 确认视口录像。
3. 若仍摆动过大超 0.12 窗：再宽 `MUG_JAW_WINDOW`/`MUG_SLIP_DRIFT`，或考虑用指缝 （而非位姿）作夹持主判据。若杯把夹不稳滑脱：加厚碰撞盒或改抓上横杆。
4. 看 logs/mug_cam.mp4（近景）复盘夹爪与杯把。

---

## 本窗口（在线 Affordance 感知改造：删除物体侧离线先验，计划已批准并实施完成）

### 背景（用户方向性批评）

杯把抓取原靠离线量 USD 资产的三常量（`GRASP_OFFSET_X=0.065`/`GRASP_HEIGHT=0.028`/`HANDLE_WIDTH_MM=14.5`）：真实场景没有 USD 可量，**只能靠 LLM+视觉伺服**。用户定调：LLM 决策、伺服执行，后续 VLA 等动作专家插件都挂在同一 LLM 决策框架下。计划文件：`在线Affordance感知改造`（已批准，禁编辑）。

### 改动（均 in plugins/inspect-robots-isaacsim）

- **感知层** `src/.../object_perception.py`：
  - `HandleEstimate`（frozen dataclass）：`dir_x/dir_y`（杯身中心→杆中心单位向量）、`x/y`（杆中心，基座系）、`z_low/z_high`（5–95 百分位）、`pinch_m`（突出部较短水平主轴跨度=可捏厚度）、`area_px/n_points`；`direction_label` 属性（±x/±y）。
  - `_fit_body_circle(xy)`：**RANSAC 圆拟合**（rng(0) 固定种子、32 次三点外接圆、band `_SHELL_BAND=0.004` 内点计数、最多内点局部坐标 Kasa LSQ 精化）；失败回退均值+percentile60。
  - `handle_affordance(points)`：≥160 点→拟合杯身圆→候选 r>r_body+0.008→5mm bin 栅格 `_largest_component`→corner guard（簇均距−r_body<2×margin 拒，方块/纯圆都正确拒）→pinch=min(u_ptp,v_ptp)→outer u≥p60 均值为 bar 瞄准点→z 带。
  - `estimate()` 旁挂 `self.last_handle`；`lines()` 追加 `handle: dir +x, bar (x, y), z lo-hi m, pinch mm | aim offset = bar - object centroid (RGB-D derived)`，无则 `no protrusion detected`；NOT DETECTED 路径仍单行。
- **技能层** `grasp_skill.py`：`grasp_target(..., yaw_override=None)` 非 None 优先；`align_burst(..., grasp_yaw=None)` 传入并在 note 标 `(commanded override)`；schema 加 `grasp_yaw`（number：横捏感知杆，dir±x→0、dir±y→±1.57）。`embodiment.py`：闭包读 `args["grasp_yaw"]`；新增 `last_handle_estimate` 属性（`getattr(self._rgbd, "last_handle", None)`，颜色分割路径安全 None）。object 模式 handle 行经 `_rgbd.lines()` 自动进观测（零接线）。
- **标定在线化** `scripts/grasp_fsm.py`：`GraspGovernor.set_jaw_window(w)`（限幅 0.02–0.20，越界 `_say` 警告保持现值；默认构造不变→方块零回归）。`scripts/run_grasp_mug.py`：删三先验常量；`_sync_measured_width` 改读感知：`set_cube_width_mm(1000*pinch)`（5–100mm 门在 governor）+ 首次用 `reach=hypot(bar−centroid)`、`set_jaw_window(clamp(reach+0.04, 0.03, 0.15))`（`_jaw_window_synced` 标志）；instruction/eval_notes 重写为 7 步决策流（LOOK/DECIDE(size vs 0.08 span)/COMPUTE(offset=bar−centroid、height=z带下段≤0.03、yaw 按 dir)/ALIGN(趁 rest 先调)/VERIFY(±1cm 微调一次)/DEGRADE(看图估 offset)/CLOSE/LIFT），不含任何物体数值先验；MUG_* 保留为容差**初值**（感知到达后在线覆盖）。

### 关键教训（算法迭代链，后续真实点云同理）

均值质心/p92 跨度播种/percentile60/全局 Kasa 全部失败：相机把圆柱杯身看成**薄壳弧**，密集把簇拉偏任何对称估计（Kasa 不平移局部化还病态 center=(1.02,0)）；只有 **RANSAC 三点圆**对全环/近侧弧/噪声/把手共存都稳健。SearchReplace 教训：original_text 只圈要改的行，多带函数开头会误删代码。

### 质量门（全过）

- 插件 `uv run --no-sync pytest -q tests`：**105 passed**（新增：handle_affordance×4、yaw override×2、set_jaw_window、last_handle_estimate；width 边界测试改对 5mm 新下限）。
- 根仓：**2641 passed, 6 skipped**（方块零回归）；ruff format+check src/scripts/tests 全过；mypy src Success（6 files）。
- **USD 网格 sanity（ isaac6_env python + pxr）**：mug.usd 真实顶点(12272)+spawn 偏移→抽样 6000→`handle_affordance`→`+x, bar (0.5736, 0.0001), z 0.0261-0.0566, pinch 15.75mm`，与被删先验（bar 0.575/14.5mm/0.018-0.061）一致；LLM 算术 offset≈0.069 自洽原 0.065。

### 下一步（当前待办：在线 affordance 的 Isaac 实跑）

1. 实跑：`cd /media/li/1/inspect_robots/inspect-robots/plugins/inspect-robots-isaacsim && source /media/li/1/inspect_robots/inspect-robots/.env && /media/li/1/isaac6_env/bin/python scripts/run_grasp_mug.py`（GUI 或 `--headless`）。
2. 验收链：观测含 `handle:` 行→LLM 下发的 offset/grasp_height/grasp_yaw 来自传感行算术（非先验）→首次闭合 HELD（gap≈感知 pinch）→摆动不误判→分段抬升→eef z≈0.185→`mug_lifted=1.0`；复盘 logs/mug_cam.mp4 + logs/mug_run.mp4。
3. 风险点：真实相机只看到近侧弧+边缘噪声（RANSAC band±4mm 未验证）；臂遮把时 handle 行失效→DEGRADE 路径看图估；必要时调 SERVO_ROI/容差初值（物体侧已无可调常量，这是设计目标）。
4. VLA 挂载契约已立：动作专家=另一个 contribute_tools 插件（tool schema + 传感行），本次未实现。

---

## 本窗口（泛化性改造：感知列举不选择 + set_roi + SensingExtension 契约，代码就绪）

### 背景（泛化性讨论收敛出的三项架构决策，用户批准后实施）

用户追问「改 LLM 指令能否直接改抓取目标/形状颜色泛化」。讨论定位：`_largest_component` 是感知层**越权劫持语义选择**的缺陷（单前景假设）；搜索窗写死限制了「往哪看」；传感行词表应是**冻结的格式契约**而非提示词文本。原则：**感知列举不选择，选择是 LLM 的语义权**。本轮无计划文件，按 g1-g7 todo 实施。

### 改动（均 in plugins/inspect-robots-isaacsim）

- **泛1** `rgbd_perception.py`：新增 `_components(mask)`（run-length union-find 拆 8-连通域，按面积降序，O(rows)）；`_largest_component` 改为其 top-1 wrapper（方块/颜色路径行为字节级不变）。
- **泛2** `object_perception.py`：`SensingExtension` Protocol（`contribute_sensing(depth, rgb, context) -> list[str]`，行格式 `name: field=value | provenance`、纯描述性、公制基座系）；`BlobEstimate`（object+handle 成对）；`ObjectPerception.scene()`→每连通域（≥`_MIN_PIXELS`=40、≤`max_blobs`=3）独立 metrics+handle_affordance，blob0 镜像到 `last_estimate/last_handle` 保旧消费方；`roi` 改普通实例属性（可被 set_roi 热改）；`lines()` 单 blob 保持无编号历史行，多 blob 输出 `object[0..K]:`/`handle[i]:` 成对编号行；`estimate()` 兼容层不变（=scene()[0]）。
- **泛3** `grasp_skill.py`：`set_roi_tool(run, name="set_roi")` 工厂，schema `(x_min,x_max,y_min,y_max,note)` 全必填，CONTROL kind。
- **泛4** `embodiment.py`： ctor 新参 `servo_workspace`（硬可达界）；`set_search_roi(window)`（边倒置归一→workspace 钳位→坍则 None→推到 `_rgbd`/`_servo_perception.roi` + `_servo_roi`）；`add_sensing_extension()`/`_extension_lines()`（插件异常只丢自己通道，warning 一次）；`last_blobs` 属性；object 模式观测=`rgbd.lines + 扩展行`；`contribute_tools` 返回 `[servo_grasp_tool, set_roi_tool]`。
- **泛5** `scripts/run_grasp_mug.py`：`SERVO_WORKSPACE=(0.42,0.75,-0.35,0.35)` 常量 + setdefault 接线；eval_notes 加 **BINDING**（指令→blob 绑定：形状/颜色词绑图像、方位词绑 centroid（下=+x 右=+y）、拿不准问操作员、禁止默拿最大、算术只用同一 blob 的行）/ **SET_ROI TOOL** 段，OBJECT READOUT 改多 blob 描述，PROCEDURE 步1 加绑定。词表契约未变，纯提示词文本。
- **泛6 测试**（新增 10 个）：`test_object_perception`（scene 列举两 blob/排序/blob0 镜像、max_blobs 截断、多行编号成对、单 blob 历史标签、mug 光栅化焊接单 blob+handle 行）；`test_rgbd_perception`（`_components` 尺寸排序/守恒/top1=历史行为/空掩码/对角连通、`last_blobs`、`set_search_roi` 钳位/归一/坍位拒绝/旧值保持、sensing 扩展追加+异常隔离）；`test_grasp_skill`（set_roi_tool schema+execute）。

### 关键教训

- 测试里做相机前向投影：u 必须用 `(x - cam_translation_x)`（相机在 x=0.5，写成 x 本身则全出界）；深度投影对 z≈0 的点要 clip 分母；合成 mug 的 bar 与环壁在 2.6mm/px 分辨率下有 ~6px 采样间隙，需加密 bar 采样并内端焊接到 x=0.540 才能形成单一前景轮廓。
- `GovernedEmbodiment(action_mode="eef_abs")` 可在无 Isaac 环境下构造，用于 embodiment 方法单测（tests/test_rgbd_perception.py 惯例）。

### 质量门（全过）

插件 **115 passed**（+10）；根仓 **2641 passed, 6 skipped** 零回归；ruff format+check 全过（3 文件重排+1 修复）；mypy src Success（6 files）。**尚未 Isaac 实跑**（与上窗口第 12 条一同待验）。

### 下一步

1. Isaac 实跑验收链同上窗口，额外验证：若 distractor 立方体入窗出现 `object[i]:` 编号行时 LLM 能按 BINDING 选对 mug 并用 `set_roi` 收窄窗口。
2. 后续演进（未开工）：多 blob 时 `_sync_measured_width` 现读 blob0 的 handle，实跑若靠 distractor 入镜可改为按绑定结果选 blob；VLA 动作专家按 `SensingExtension` + tool schema 双契约即挂即用。

---

## 本窗口（倒水任务 + 通用 runner：6 维 pitch 契约增量，代码就绪待 GUI 实跑）

**用户请求链**：杯身 GUI 实跑复盘（mug_lifted=0.0，LLM 用在线传感行测得杯身 0.089m>0.08m 爪宽、按 DECIDE 兜底转杯把——泛化链路验证成功，卡点纯物理）→「找小杯子夹杯身倒伪水进碗」→「**生成一个通用的 run...py，后续任务都在这个文件里改，验证泛化性**」→「不需要评分，只要有视频，人工目测」。

**泛化公式（与用户达成的架构共识）**：「维内零改动、跨维扩契约」——动作空间自由度内的任务组合零改动；出新自由度才做一次性增量（bounds+labels+解码一行+governor 规则+提示词一句）。本次 pitch 第 6 维即首次实战检验；核实过限制是**指令接口维度**而非 Franka 7 自由度硬件。

### 改动（均 in plugins/inspect-robots-isaacsim）

| 文件 | 改动 |
|---|---|
| `src/.../embodiment.py` | 动作空间 5→6 维 `[x,y,z,yaw,pitch,gripper]`：`_EEF_WORKSPACE_LIMITS` 加 `(0.0,2.0)`、`_EEF_MAX_STEP` 加 0.05、`dim_labels` 加 pitch；`_expand_eef_action` 复合 quat `Ry(pitch)@Rz(yaw)@top-down`，**5 维旧指令向后兼容**（pitch=0）；新 helper `_pitch_quat_xyzw`/`_quat_pitch_yaw_xyzw`（先从 hand +z 轴取 pitch=atan2(-z[0],-z[2])，再 Ry(-p) 反倾斜取 yaw；p=0 与旧 `_quat_yaw_xyzw` 精确一致）；readback `StateField("eef",(6,))`；ctor 新参 `episode_length_s=40.0`（倒水 75s=1500 步，原硬编码 40s）；servo 闭包透传 `blob=int(args.get("blob") or 0)` |
| `scripts/grasp_fsm.py` | 列常量 `_X.._GRIP=0..5` + `_grip_col(width)` 兼容 5/6 维；`GraspState.pitch` + sync；**倾斜安全规则**：pitch 改变>容差 0.05 时——空手拒绝（"pitch may only change while an object is held"）、持物但路径 min(z)<TILT_MIN_Z=0.20 拒绝（"Lift higher first"）；enforce/pre_check 按宽度选 grip 列 |
| `scripts/general_assets.py`（**新建**） | pxr 离线程序化资产（无网络）：`make_cup` 外径 56mm<80mm 爪宽可夹杯身、`make_bowl` Ø120mm static、`make_ball` r5mm 水球；视觉=旋转面 mesh（profile 折线×n_theta 回转）、碰撞=环壁切向 box 分片+底板（**PhysX 动态刚体禁三角网格碰撞**，杯必须动态故如此设计）+RigidBodyAPI/MassAPI；`ensure_assets()` 幂等输出 `generated_assets/` |
| `scripts/grasp_skill.py` | `align_burst(blob=0)`：blob≠0 时从 `perception.last_blobs[blob].object` 取目标（越界返回可读错误），schema 加 `"blob"` integer——补上「servo 永远对齐 blob0、杯+碗场景碗面积大抢位」的设计缺口 |
| `scripts/run_general_task.py`（**新建 426 行，核心交付物**） | 通用 runner：顶部 **TASKS 注册表**（TaskSpec=实体槽位/水粒子几何/ROI/workspace/governor 容差/max_steps/episode_len_s/提示词附加段/视频前缀），**后续任务只改这里**；`_make_scene_hook` 把杯换进 cube_2(0.55)、碗 cube_3(0.44，-x 侧配合 +pitch 倾倒方向)、水球 setattr 为 `water_NN` 实体（IsaacLab 按 cfg 实例 `__dict__` 枚举实体，interactive_scene.py:244/874 源码确认）、禁 spawn 随机化；`_water_positions` 24 球 3 层交错网格（几何验证 max radial 0.0163≤上限）；`GeneralEmbodiment._sync_measured_width` 喂**离目标特权位姿最近的 blob** 的 size_y（修多 blob 宽度计读 blob0 的缺口）；`_base_notes` 组装 5821 字符提示词（6 维 readout/BINDING/SERVO(blob)/PITCH 语义/WATER 只靠图像/POUR GEOMETRY 嘴偏移~0.10m/8 步 PROCEDURE）；CLI `--task pour --instruction "..."`；视频 `logs/pour_run.mp4`/`pour_cam.mp4` |
| `tests/`（+4 测试） | pitch 展开向 -x 倾倒、pitch/yaw readback 往返（atol 1e-9）、governor 倾斜规则（空手拒/低高度拒/高空 HELD 放行）、align_burst blob 选择（blob0 vs blob1 落点差、越界报错） |

**根仓侧零改动**：`move_to` 的 schema/插值全由 `semantics.dim_labels`+bounds 生成（tools.py），加一维 LLM 自动获得 `targets: {"pitch": p}`——契约式增量获实证。

### 关键事实 / 坑

- **pitch>0 朝世界 -x（机械臂侧）倾倒**：hand 抓取轴是 +z（top-down 时指向世界 -z），旋转后 = `(-sin p, 0, -cos p)`。曾按 -z 写测试向量差点错改正确的实现。
- pxr：`UsdGeom.Mesh.Define(stage, path)` 要 (stage, prim_path) 不是 (parent, name)；`Gf.Vec3` 不存在，用 `Gf.Vec3d`。
- `water_NN` 走 setattr 即成为场景实体，属**未实跑验证**的机制（源码已确认枚举方式）。
- 伪水深度传感器看不到（单球<40px 被 `_MIN_PIXELS` 过滤）→ 倒水判读只靠图像，notes 已明示 LLM。
- SearchReplace 教训重申：original_text/new_text 换行结构必须严格对应，带尾随换行差一点会粘连两行代码。

### 质量门（全过）

插件 **119 passed**（+4）；根仓 **2641 passed, 6 skipped** 零回归；`ruff format`+`ruff check` src/scripts 全过；插件目录 `mypy src` Success。命令：`cd plugins/inspect-robots-isaacsim && env -u PYTHONPATH uv run --no-sync pytest -q tests`。

### 下一步（当前待办：K7 GUI 实跑，用户跑并目测视频）

1. 实跑（用户 GUI 习惯）：`cd /media/li/1/inspect_robots/inspect-robots/plugins/inspect-robots-isaacsim && source /media/li/1/inspect_robots/inspect-robots/.env && /media/li/1/isaac6_env/bin/python scripts/run_general_task.py --task pour`
2. 验收看 `logs/pour_run.mp4`/`pour_cam.mp4`：水球 spawn 在杯中不泄漏→LLM 按 BINDING 选 cup blob（非碗）→夹杯身 HELD→分阶段抬升 z≥0.20→垫越碗心→分阶段 pitch 倒水→回正→放下。
3. 已识别风险（实跑校准点）：①水球晃动触发 SLIPPING 误报（notes 教以 gap 为准，可能仍需宽 `slip_*`）；②碗成 blob0 抢位（blob 选择器已防御，看 LLM 是否用对）；③大 pitch 时 eef 达界 IK 失稳（下限 bounds 2.0 rad）；④`water_NN` setattr 实体机制首次实跑；⑤水球从环壁 box 缝隙泄漏；⑥`cup_lifted` 判分读 cube_2 z，倒水后放回属正常，不影响人工目测。
4. 泛化性检验方式：后续新任务只在 TASKS 注册表加条目/改指令文本，不动架构——若某任务需要新自由度，按本次 pitch 模式做一次性契约增量并留 diff 给用户审。

### 首跑实跑反馈（本子段）：启动即崩 → pxr 时序错（已修）

- **现象**（用户 GUI 实跑）：驱动/相机信息打印后约 2.9s 报 `free(): invalid pointer` + breakpad crash；开头 Isaac 自己就警告 `Modules: ['pxr', ...] were loaded before SimulationApp was started and might not be loaded correctly`。Kit 日志（`isaacsim/kit/logs/Kit/IsaacLab/3.0/kit_*.log`）最后一行是 `omni.usd.libs-1.0.3` startup 加载它自己的 `libusd_arch/libusd_python`，紧接着就是崩溃行——**同进程两套 libusd**（standalone pxr 0.25.11 vs Kit 自带）才是根因，不是驱动/显卡问题。
- **错在哪**：`run_general_task.py` 模块顶 `from general_assets import ensure_assets` → 该模块顶 `from pxr import ...`，在 `SimulationApp` 之前就执行。`run_grasp_mug.py` 系列从未中弹（它只用字符串路径）。
- **修法**：父进程彻底不碰 pxr——删掉该 import，新增 `_ASSET_DIR`/`_ASSET_FILES`（镜像文件名）+ `_ensure_assets_offline()`：缺文件时 `subprocess.run([sys.executable, scripts/general_assets.py])` 在子解释器里生成；`main()` 于建 embodiment 之前先解析并打印资产路径，`_make_scene_hook(spec, assets)` 改为接收路径。
- **验证**：`import run_general_task` 后 `'pxr' in sys.modules == False`；子进程生成产物与既有资产 **md5 完全一致**（生成确定性）；新增 2 个 AST 回归测试（模块级禁 pxr/general_assets 导入；两份 .usd 表不得漂移）。质量门：插件 **121 passed**（+2）、根仓 **2641 passed**、ruff/mypy 全过。

### 第二错（本子段）：water_NN 实体缺 prim_path → STATUS error 秒退（已修）

- **现象**：pxr 修复后重跑，Isaac 完整启动（`AppLauncher initialization complete` → `Parsing configuration from ... stack_ik_abs_env_cfg`）但立即 `STATUS error`，无视频（`[video] close: ... frames_dir=None`）。真正的报错在 `logs/llm-pour_*.json` 的 `error` 字段：`EmbodimentFault: Missing values detected ... for scene.water_00..23.prim_path was raised from the environment creator`。
- **根因**：`AssetBaseCfg.prim_path` 是 IsaacLab configclass 的**必填字段**（默认值是 `dataclasses._MISSING_TYPE` 哨兵）；我用 `setattr(scene, "water_NN", RigidObjectCfg(spawn=..., init_state=...))` 造实体时漏了它。坑在于：**场景实体靠 setattr 发现能走通（机制没错），但 cfg 自身字段校验会先把整个 run 拦下**。
- **修法**：抽出纯函数 `_water_entities(spec)` 返回 `(属性名, "{ENV_REGEX_NS}/属性名", 位置)`——路径词干必须等于属性名（env 命名空间靠它解析）；hook 里逐条 `RigidObjectCfg(prim_path=prim_path, spawn=..., init_state=...)`。
- **验证**：① 离线用 isaac6_env 直接 `RigidObjectCfg(...).validate("scene.water_00")` 先复现报错（返回 `['scene.water_00.prim_path']`）、修复后返回 `[]`；24 个实体全验。② 新增两条单测：AST 遍历卡“runner 里所有 `RigidObjectCfg(...)` 调用必须带 prim_path/spawn/init_state”（已做**变异测试**：删掉 prim_path 行则测红）；AST 切片只 exec 水位布局部分（测试环境没装 `inspect_robots_agent`，整体 import 不进来）验 24 个实体路径/半径/z 区间。③ 整棵 stock cfg 的离线预飞不可行：`isaaclab_newton` 只在 Kit 扩展里提供（顺带记下的事实）。
- **质量门**：插件 **123 passed**（+2）、根仓 **2641 passed**、ruff/mypy 全过。待第三次 GUI 重跑。

---

## run2–run19：夹杯身倒水——实跑史、当前卡点、下一步（最新窗口）

### 一句话现状

**夹持已经做成**（run19 实测 gap 46 mm、yaw≈0、抬升+横移 100 多步不掉），卡点变成**姿态本身**：垂直接近使手掌坐在杯口 rim 上，倾到 0.34→0.84 rad 之间手掌把杯子沿 +x 推出去。用户已判定并要求改成「平行于杯口」的侧抓。

### run19 证据链（`/tmp/pour_run19.log`，视频 `logs/pour_run.mp4` 315 帧）

> **录像已归档**（run19 落在默认无后缀路径上，会被下一次实跑覆盖，故已拷贝）：视口 `plugins/inspect-robots-isaacsim/logs/pour_run19.mp4`（1280×720 / 15 fps / 315 帧 / 21.0 s，md5 `2868296a…`）、近景相机 `logs/pour_cam19.mp4`、日志 `logs/pour_run19.log`。跑 run20 之前**必须先把新的 `pour_run.mp4`/`pour_cam.mp4` 改名存档**（`cp --update=none`）。

| step | 读数 | 结论 |
|---|---|---|
| 217 | `latch ARMED at z=0.102`（gap 59.1 mm，手指仍在行程中） | 合爪发生在 seat 上 |
| 225–324 | gap 稳定 **45.9–46.2 mm**，z 0.102→0.217、x 0.396→0.488 | **真夹住了**：Ø50 杯壁 2 mm 过盈，命中预测带 44–52 mm |
| 334 | pitch 0.339，gap 46.2 mm | 小倾角仍安全 |
| 340（视频帧） | 杯子已离手，在空中**几乎竖直、开口朝上**，位于夹爪 **+x 侧** | 是被**推**出去的，不是倒出去的 |
| 348 | pitch 0.835，`latch RELEASED at z=0.218`，gap 0.2 mm | 夹空 |
| 630 | 恢复尝试（躺杯 yaw −0.785）gap 0.2 mm | 躺杯侧夹也未成，`STATUS error` |

根因是**几何不是参数**：手掌碰撞块 63×20 mm，底面在 readback 上方 37.4 mm、长轴 31.6 mm 沿 hand x；垂直接近时它必然落在 rim（这就是 SEAT，也是唯一让下降停住的接触）。绕 world y 倾 p 时手掌底面 +x 侧下沉 31.6·sin p（p=0.34 即 17 mm）、−x 侧抬起，下沉侧压在 5 mm 薄壁 rim 上，其法向力带水平分量 → 整只 ~100 g 杯子被推走，爪垫只有摩擦、抵抗不了侧推。再叠加「夹持段在杯顶、杯底吊在 97.6 mm 杠杆末端」的倾转力矩，中倾角必丢。**run10–19 每次都在中倾角丢，与 yaw / gap / 摩擦系数无关，就是这个结构。**

### 本窗口修好并已被 run19 验证的三项

1. **爪线轴 = hand 自己的 y，不是 x**（pxr 读 `panda_instanceable.usd`：两个 prismatic joint 都声明 `axis=X`，但 `localRot0 = ±90° 绕 x`，复合后在 hand 系 = (0,+1,0)/(0,−1,0)；碰撞盒也从关节处 y=0 向外长到 ±26.4 mm、x 只有 ±10.5 mm）。base quat (1,0,0,0) 把 hand y 映到 world y = pitch 旋转轴 ⇒ **yaw=0 才是爪线落在倾斜轴上的安全姿态**。此前 17 轮提示词全线写反（yaw=±1.57 把爪线搬进倾斜平面，还继承了 x 向 16 mm 系统感知偏差：run18 blob x=0.396 vs spawn 0.380，y 只差 0.6 mm）。
2. **SEAT 定律**：`GRIP_SEAT_Z = CUP_RIM_Z − PALM_ABOVE_TIP = 0.0996`；seat 处真正被夹的是 rim 往下到指尖的 46 mm 杯身（= `PALM_ABOVE_TIP + PAD_BELOW_TIP`）；`HELD_ROOT_DROP = GRIP_SEAT_Z − CUP_FOOT_Z = 0.0976`（此前误写成 0.0374，使 grip_window 只有 0.067，**真抓住也不 latch**）。
3. **governor 两个死锁级 bug**（`grasp_fsm.py`）：① `closing` 从「命令状态」改成「跃变」`not opening and grip_start > GRIP_OPEN_FRACTION`——否则空中失锁后每一个纯移动都被当成空中合爪拒绝，整局冻死（run18 就是 `a close is only allowed at z <= 0.115` 三连拒）；② 新增 `_grip_offsets()`，把倾斜必然产生的摆臂位移 `drop·sin p` / `drop·cos p` 从 `_cube_in_jaw`/`_slipping` 里减掉，否则 p=0.9 时 98 mm 悬垂被读成 80 mm「离轴」，倒到一半自己释放 latch。

### 顺带交付：全局视口拉近（用户诉求，run19 已生效）

- `IsaacSimEmbodiment(viewport_view=(x,y,z), viewport_zoom=0.3)`：读回 Kit 视口相机当前 eye/target，沿**同一条视线**把距离缩到 `zoom` 倍、中心移到 `viewport_view`（`omni.kit.viewport.utility.camera_state.ViewportCameraState` 的 `set_position_world`/`set_target_world`，rotate=True）。方向不发明，所以用户手动调过的视角能保留。
- 只碰 GUI 相机，不碰 `_CAMERA_RIG`（策略传感器），有回归测试锁死这一点。
- runner：`TaskSpec.view` + `view_zoom`，pour = `(0.45, 0.0, 0.12)` / 0.3；CLI `--view-zoom`（1.0 = 交回 Isaac）。Isaac 开机视口原本在 ~10 m 外，桌面只占画面 1/10。

### 与用户讨论定下的泛化架构（本轮结论，尚未实施）

知识分三类，**只有第二类伤泛化**：

| 类别 | 例子 | 处理 |
|---|---|---|
| 本体事实（跨任务/跨物体不变） | 爪线轴、满开 80 mm、手掌底面 37.4 mm、pad 带 −8.8..+44.9 mm | **可以给 LLM**（等于人手手册）；不给就是让它用 19 轮试错重新发现 |
| 实例标定（绑死这只杯子） | rim 0.137、seat 0.0996、HELD_ROOT_DROP、倒水位 | **不写进提示词文本**，改为「读回 + 探针」派生后作为 sensing 行输出 |
| 定律/策略（无量化纲） | 「掌心压在口沿上，倾转时口沿会被推开」「夹持点靠近质心、倾转轴穿过夹持段」 | **用文字给**，这是泛化推理的骨架 |

现存的债：`CUP_R_OUT/CUP_HEIGHT/CUP_WALL` 是 `general_assets.make_cup` 的**手抄镜像**，靠 `assert ..., "mirror drifted"` 当保险丝——换一只杯子要改 3 个常量 + 重算 seat + 重写提示词句子，这不是泛化。

**关键澄清（用户追问「下载资产没有 props.json 怎么办」）**：props.json 只是「我们自己生成时」的捷径，不是前提。泛化版本是两个来源：

- **read-back**（任意 USD/GLB 都能读）：包围盒（`UsdGeom.BBoxCache(..., useExtentsHint=True)` + `TraverseInstanceProxies()`）、`metersPerUnit`/`GetUpAxis()`、collider approximation、`PhysicsMassAPI`；内腔/壁厚用 rim 高度切一层 mesh 顶点做半径直方图取双峰。
- **在线探针**（文件里根本没有的量）：seat 可以**测**（空手沿轴下降到 readback 停住 = run17 的 0.104，程序化即可）；`HELD_ROOT_DROP` **必须测**（下载资产的刚体原点位置任意，只能在合爪后用 `read_target_cube()` 读回 root 相对 readback 的偏移）。
- 开源资产新出现的自由度：手柄（夹持点要抱柄的对侧、外接圆被柄撑大）、非圆柱截面、mesh 碰撞壳（PhysX 网格接触比光滑圆柱更「抓」）、**只有 render mesh 没有碰撞壳**（→ 兜底：只补物理壳不改视觉，别写死几何常量）。

### 下一步（顺序已定，未开工）

1. **离线可达性探针**（不跑 LLM，boot ~3 min）：命令 eef 到候选侧抓位姿，读回跟踪误差 + 是否撞桌面/碗，定出侧抓的 hand(x,z) 与从 +x 还是 −x 侧抱。**只为定 governor 门限与伺服基准，不进提示词。**
2. `scripts/asset_probe.py`：任意 USD → `AssetGeometry`（foot/rim/height/r_out/r_in/wall/collider_kind/mass/up/metersPerUnit），子进程跑（pxr 禁入主进程），输出 JSON。
3. `EntitySpec` 加 `usd=` 入口（`kind=` 退化为内置生成器的特例），两条路都过同一个 probe。
4. 启动期 stall probe + grip probe：实测 seat / root offset 与文件读回交叉校验，差 > 5 mm 以实测为准，两者都打日志（不一致 = 资产有意外）。
5. **侧抓改造**：pitch 语义从「倾倒角」变「绝对腕角」——抓取 pitch≈π/2、倒完 ≈π/2+1.7≈3.27 ⇒ `_EEF_WORKSPACE_LIMITS` 的 pitch 上限（现 2.2）要抬；`TILT_MIN_Z`、SEAT 那套高度门限、`grasp_height`、提示词姿态句子全部改侧抓语义。附带好处：爪线仍是 hand y = 倾斜轴（run19 刚验证的优势保留），手掌远离 rim，力臂从 97.6 mm 降到 ≈0。
6. 提示词去数字化（只留定律句），数字走 sensing 派生行。
7. 再实跑。判据：侧抓合爪 gap、倾到 1.7 rad 不释放、`CENSUS: N in the bowl` 显著 > 0。

### 已交付：布局派生化（用户选定「推荐方案」，本窗口末）

背景：用户问「改杯子位置该改哪里」。调研发现真值只有 `EntitySpec.pos` 一个，但旁边挂着两个人抄常数（`roi`、`view`）与一个会红给你的测试；这类「改了不会报错、只会静默搜错窗」的常数正是泛化债。

做法（全部在 `scripts/run_general_task.py`）：

- `TaskSpec` **删掉** `roi` 与 `view` 字段（结构上不可能再手抄）；`view_zoom` 保留。
- 新增 `_footprint(kind, water)`：某资产在桌面内的外半宽（杯 = `max(CUP_R_OUT, fill_radius + radius)`，碗 = `BOWL_R_OUT`，其余 = 原厂方块 0.028）。
- 新增 `_layout(spec) -> (roi, view)`：roi = 所有 props footprint 的并集向外扩 `_ROI_MARGIN`；view = bbox 中心 + `(POUR_Z - 0.10)` 高。
- 新增 `_blob_clashes(spec)`：两两 footprint 重叠则报字符串（**只警告不拒绝**，因为深度上分得开的重叠是合法的）。
- 新增 `BOWL_R_OUT = 0.075`（镜像 `make_bowl` 的 `r_out`，有 `mirror drifted` 断言）与 `_ROI_MARGIN = 0.035`。
- 新增 CLI `--cup-pos X Y`：`dataclasses.replace` 改写 `target_slot` 那个实体的 `pos`，水球网格 / roi / view / 普查半径全部自动跟随；main 里打印 `search window ... viewport centre ...` 与冲突警告。
- **数值影响**（默认杯 x=0.38）：roi 由手写的 `(0.300, 0.660, -0.100, 0.100)` 变为派生的 `(0.320, 0.670, -0.110, 0.110)`；视口中心 0.45 → 0.495（仍在杯碗之间）。两者都在等价类内（两边都有 ≥25 mm 余量、两 blob 不粘连）。
- **新测试** `test_the_layout_is_derived_from_the_spawns`：不得切任一 prop（四周 ≥ 自身半径 + margin）、派生窗必须在 `workspace` 硬夹紧之内（否则打印的布局不是真正跑的布局）、中心跟随 props、近边界随杯动而远边界不随杯动（并集不是平移）、`_ROI_MARGIN` 不得低于手写窗在碗侧留的 25 mm、`BOWL_R_OUT` 与资产镜像。两个变异均已验证会红：margin 改成 0.004 → 红；view 中心写死 → 两个测试都红。
- **倒水几何账**（平移杯子的真正约束，`mouth ≈ hand_x + 0.060·sin p + 0.100·cos p`，p≈1.7）：杯 0.38 → 就位后杯口在 0.442，而碗心 0.56 ⇒ **仍需 ~12 cm 横 carry**（run19 实测正是 carry 到 hand x=0.488）；0.42→7.8 cm、0.44→5.8 cm；0.47 开始报 overlap（10 mm）、0.52 重叠 60 mm 且跳过了接收盘中心。**建议可行域杯 x ∈ [0.42, 0.46]**：再远 carry 变短但手腕会横到碗（近缘 0.485）上方。

### Git 现状（本窗口末）

- **新分支 `pour_cup`** 已推到 `origin`（`git@github.com:LeanderLi1014/inspect-robots.git`）： commit `45a16dd`，“feat(isaacsim): general LLM task runner and cup-pour demo with a 6th pitch dim”，从 `grasp_red`（`81b92ae`）分出，**24 files / +6195 / −291**。上一分支 `grasp_red` 未动。PR 入口：https://github.com/LeanderLi1014/inspect-robots/pull/new/pour_cup
- 首次入库：`run_general_task.py`、`general_assets.py`、`run_grasp_mug.py`、`make_mug_asset.py`、`object_perception.py`、`visual_servo.py`、`grasp_skill.py` 与三个对应测试；`generated_assets/*.usd`（共 13 KB）也入库了（可子进程重生成，存一份是为了可复现）。
- **未入库**（有意）：`logs/`（.gitignore 第 222 行）——包括归档的 `logs/pour_run19.mp4`；`.env`（第 151 行）。
- 按仓库约定补了 changelog 片段 `changelog.d/+isaacsim-pour-task.added.md`（`tests/test_changelog_fragments.py` 11 passed）。
- 提交前质量门：插件 142 passed、根仓 ruff + mypy（109 files）、changelog 测试均绿。
- 工具坑：`git checkout`/`git commit` 在本沙箱里报 `bwrap: setting up uid map: Permission denied`，需 `required_permissions=all`；提交信息用 `-F 文件`（多行 + 超 500 字符限制）。
- `.screenshots/.tmp/layout_demo.py` 是 **仓外草稿**，不在 git 里；丢了按上一节的说明重建即可（它只复用 `_exec_runner_geometry()`）。

### 质量门基线（本窗口末）

插件 **142 passed**（+5：爪线轴回归、seat 可达、倾斜保 latch、保持闭合≠合爪、视口 framing ×2）；根仓 ruff/mypy 全过；`eval_notes` = **8164/8192**（超限会在构造期即崩，改提示词后必须复测：`sys.path.insert(0,'tests'); import test_rgbd_perception as T; R=T._exec_runner_geometry(); len(R._base_notes(R.TASKS['pour']))`）。

### 命令

- 实跑：`cd /media/li/1/inspect_robots/inspect-robots/plugins/inspect-robots-isaacsim && source ../../.env && ((printf '\n'; sleep 7200) | /media/li/1/isaac6_env/bin/python scripts/run_general_task.py --task pour > /tmp/pour_runNN.log 2>&1 &)`（单 run ≈ 11 min）
- 质量门：`env -u PYTHONPATH -u ROS_DISTRO -u AMENT_PREFIX_PATH -u CMAKE_PREFIX_PATH <repo>/.venv/bin/python -m ruff format . && ... -m ruff check . && ... -m pytest -q`
- 抽帧：`env -u LD_LIBRARY_PATH -u LD_PRELOAD /usr/bin/ffmpeg -loglevel error -ss <step/30> -i logs/pour_run.mp4 -frames:v 1 -y out.png`
- 爪轴探针：`cd /media/li/1/inspect_robots/.screenshots/.tmp && /media/li/1/isaac6_env/bin/python jaw_axis.py`
- 布局派生探针（无需 GPU，秒级）：`env -u PYTHONPATH <repo>/.venv/bin/python .screenshots/.tmp/layout_demo.py`（复用 `test_rgbd_perception._exec_runner_geometry()` 的 AST 切片）
- 改杯子位置：`--cup-pos 0.44`（或改 `EntitySpec.pos`），**不需要**再动 roi / view / 任何门限

### 新增工具坑

- pxr：`UsdPhysics.Joint(prim)` 不收第二个 bool（用 `prim.IsA(UsdPhysics.PrismaticJoint)`）；`Gf.Rotation(Gf.Quatd(real, *imag)).TransformDir(v)`（无 `GetMatrix`）；`Gf.Matrix4d` 不收 `Quatf`；`BBoxCache.ComputeAlignedRange().GetMin()` 用下标不用 `GetX()`。
- `ViewportCameraState` 不在 `omni.kit.viewport.utility.__all__` 里，要走子模块 `omni.kit.viewport.utility.camera_state`。
- `test_rgbd_perception.py` 不 import pytest → 不能用 `pytest.approx`（F821），仓库风格禁 Yoda（SIM300），一律 `abs(a-b) < tol`。
- Kit 视口相机默认在 ~10 m 外（不是 3 m），估距离用「物体像素占比 ÷ vfov」反推。
- `_exec_runner_geometry()` 是 AST 切片：runner 里新增模块级函数/常数后，必须把名字加进它的 `wanted` 集合，否则测试报 AttributeError（不是 ImportError），看起来像「新函数没写」。它也不含 `argparse`，所以 CLI 行为无法在这套测试里直接跑。
- 写派生量测试时，**不要把「物理上限」当断言**：水球实际只到 18+5=23 mm，比杯身 25 mm 窄，我断言「水比杯宽」直接红——`max()` 写法仍然正确（防未来调网格），但测试只能断「两者都被计入」。同理，导出余量的下限要绑定**历史实测窗**（手写窗在碗侧只留 25 mm），不是我心愿的「≥ 半宽」（那会把派生窗撑得比任何一次实测都宽）。



