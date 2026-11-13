# 我们现在在做什么

## 目标

用 LLM（DeepSeek-flash，支持视觉）驱动 Isaac Sim 里的 Franka 机械臂，让它**看着图像**完成任务。

## 当前状态：已打通 ✅（含视觉）

1. **相机链路**：Isaac Sim 6.0.1 + IsaacLab 3.0 下 headless 相机渲染可用。
2. **完整 eval 闭环**：`eval()` 走通 reset → step → 计分 → EvalLog。
3. **success 信号**：插件支持从 `info["log"]` 读 `Episode_Termination/success`。
4. **LLM 驱动机械臂**：修了 isaacsim 插件两个缺口（8 维 `joint_pos` state + action `low/high`），
   `move_joints` 工具能真正驱动 Franka。
5. **相机注入 + 视觉驱动**（本窗口打通）：插件新增 `_inject_camera()`，给无相机的
   `Isaac-Stack-Cube-Franka-v0` 注入一个 table 视角相机（224×224 rgb）。配合 `deepseek-flash`
   （DeepSeek-V4.1-Flash，`input_modalities` 含 `image`），LLM 现在能看到图像并基于视觉决策。
   实测：DeepSeek-flash 正确描述「gray table + blue/green/red 三个方块 + 机械臂」，然后调用
   `move_joints` 移动机械臂。
6. **RGB-D 深度通道 + 近景相机 + 度量位姿**（最新窗口，抓取成功）：三路相机
   （`base_rgb` 远景 / `base_depth` 同一传感器的深度 / `near_rgb` 固定近景）+ 纯 numpy 顶面估计器
   （`rgbd_perception.py`），每观测给 LLM 一行 RGB-D 推导的度量 x/y/z/yaw（走 core 已有 motion_report
   通路，**core 零改动**，不用仿真真值）。governor 宽度改用 RGB-D 实测跨度（修 40.6 mm 误报）。
   **实跑：`red_cube_lifted=1.0`、`episode_length=435`（基线 589/600 且 lifted=0.0）**。详见 handoff.md。

## 关键事实：DeepSeek 视觉能力在 flash 上，不在 v4-pro 上

- `deepseek-flash`（DeepSeek-V4.1-Flash）：`input_modalities: ["text", "image"]` → 支持图像。
- `deepseek-v4-pro`（DeepSeek-V4-Pro）：`input_modalities: ["text"]` → 只支持文本。

## 下一步（遗留，非阻塞）

- 插件默认 `task_id="Isaac-Lift-Cube-Franka-v0"` 在 IsaacLab 3.0 未注册，需更新默认值或文档。
- 插件默认 `success_info_key="success"` 与 Isaac Lab 3.0 的 `"Episode_Termination/success"` 不符，需显式传。
- RGB-D 抬升阶段宽度会过读（~74.8 mm，空中倾斜所致）；LLM 已改用 finger gap 作夹持信号，未影响成功。
  后续可抬升期冻结宽度为桌面期实测值。

## 场景可视化排查（`scripts/view_assets.py`）

- **桌面被立起来**：IsaacLab `InitialStateCfg.rot` 是 (x,y,z,w)，不是 (w,x,y,z)；
  桌子正确朝向为 `(0, 0, 0.7071068, 0.7071068)`（绕 Z 转 90°），传错会导致整张桌子翻倒。
- **机械臂看起来横放**：纯 `spawn_from_usd` 只加载 USD 默认零位（前臂水平摊开）。
  现改为 `SimulationContext` + `Articulation`，套用 stack 任务初始关节角，机械臂竖直立在桌面。
- 资产本地镜像根：`/home/li/isaac_assets/Assets/Isaac/6.0`（由 `retrieve_file_path` 按 URL 路径镜像）。
- 截图诊断：GUI 窗口被遮挡时 `xwd` 抓不到内容，用 XComposite `NameWindowPixmap` + `XGetImage` 读重定向窗口。

## 录像（`scripts/run_visual_llm.py --record`）

- 默认开启：跑 LLM 时自动把 Isaac 视口（viewport）录成 `logs/llm_run.mp4`
  （可用 `--video-out` / `--video-fps` 调整，`--no-record` 关闭）。
- **方案A（当前方案）**：在 `IsaacSimEmbodiment` 内部直接抓取 Kit 视口像素，
  不再用外部 X11 窗口录制。`step()` 里每隔 N 步调
  `omni.kit.viewport.utility.capture_viewport_to_file()` 把视口存成 PNG 序列，
  `close()` 时用 ffmpeg 编码成 H.264 mp4。**视频只有 3D 场景，没有窗口边框/菜单栏**。
- 关键 API：`omni.kit.viewport.utility.get_active_viewport()` +
  `capture_viewport_to_file(viewport, path)`（内部用 `ByteCapture`/`FileCapture`，
  异步调度到下一帧渲染）。
- 线程安全：所有 capture 调用都在 `step()` 主线程里执行（与 `env.step()` 同线程），
  因为 Kit 渲染 API 非线程安全。
- 旧方案 `scripts/record_isaac_window.py`（XComposite 抓整个 OS 窗口）仍保留但不再被
  `run_visual_llm.py` 调用，可作为 fallback 手动使用。
- 注意事项：录制需要可见视口（`headless=False, visualizer="kit"`）；headless 模式下
  `get_active_viewport()` 返回 None，会打 warning 并跳过录制。

