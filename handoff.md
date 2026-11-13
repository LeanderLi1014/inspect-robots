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

