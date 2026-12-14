# 我们现在在做什么

## 目标

用 LLM（DeepSeek-flash，支持视觉）驱动 Isaac Sim 里的 Franka 机械臂，让它**看着图像**完成任务。

## 当前状态：仿真 / 真机共架构与中性倒水任务已落地；Cartesian `yaw_pitch` 阻塞已修复，GPU 与真机仍待验收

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
7. **通用抓取起步：LLM 大脑 + 视觉伺服技能插件**（最新窗口，离线验证）：方向转向通用抓取（杯子等），
   架构定调为 **LLM 当大脑（慢规划/语义）+ 技能插件当肌肉（快执行）**。新增三个物体无关纯 numpy 模块：
   `visual_servo.py`（PBVS 伺服引擎）、`object_perception.py`（深度前景分割 + 通用度量，非颜色/非方块）、
   `grasp_skill.py`（LLM 可调用 `servo_grasp` 工具）。经 embodiment opt-in `contribute_tools` 钩子暴露（`servo_skill=False`
   默认关，**方块 run 零改动**）。插件 98 passed、ruff/mypy 全过。**尚未实跑**（需杯子资产 + Isaac）。详见 handoff.md。
   诚实定位：伺服通用的是「对准」不是「抓取规划」；无规则物品「抓哪里」仍需 VLM/抓取网络。
8. **杯子资产到位**（最新窗口）：用 Isaac Sim 自带的 **MuJoCo 开源马克杯**（Apache-2.0，无需联网下载），
   经 `scripts/make_mug_asset.py` 转成带物理的 USD，放在方块旁 `/home/li/isaac_assets/Assets/Isaac/6.0/Isaac/Props/Cups/mug.usd`。
   杯身直径 **62.6 mm**（<80 mm 爪 span，原杯 89 mm 太宽故缩放 0.7）、高 50.3 mm、质量 0.12 kg；视觉用真实网格+贴图，
   碰撞用圆柱代理（杯身可抓、把手仅视觉）。pxr 验证刚体/碰撞/材质/朝向全通过。
9. **通用抓取脚本建立**（最新窗口，离线验证）：新增 `scripts/run_grasp_mug.py`（保留方块 run 不动）。
   embodiment 加 4 个 additive 参数：`scene_hook`（改 env_cfg 场景）、`perception_mode`（cube/object 读数切换）、
   `servo_roi`/`servo_table_z`（深度前景 ROI 排除机械臂），默认值保方块零改动。脚本用 `MugGraspEmbodiment(GovernedEmbodiment)`：
   scene_hook 把 cube_2 换成 mug.usd（固定位姿、distractor cubes 移出 ROI、禁用随机化），复用 governor+latch+lift scorer（指向 mug 实体），
   宽度计改喂杯身直径；servo_skill=True 暴露 servo_grasp，LLM 提示词改「看→调 servo_grasp 对准→闭合→抬升」。插件 98 passed、ruff/mypy 全过，脚本离线可导入。**尚未 Isaac 实跑**。
10. **杯身抓取实跑成功 + 升级抓杯把**（最新窗口）：
    - **杯身实跑跑通**（LLM 大脑+伺服肌肉）：servo_grasp 趁臂 rest 对准杯身质心→LLM 压 z 进 close 门→闭合→分段抬升，杯子物理夹起悬空（eef z≈0.097、HELD 稳定）。`mug_lifted=0.0` 是**判分标定问题**而非抓取失败：`min_z=0.10` 按方块中心标定，scorer 读的是 mug 根节点（杯底）高度，杯底相对 eef 低 ~0.023 m→峰值 ~0.074<0.10。
    - **升级抓杯把**（用户要求：min_z 更高+抓把+调大+物理）：`make_mug_asset.py` 改 `GRASP_SCALE=1.0`（杯身 89.4 mm>80 mm 爪 span，故必须抓把）、`MASS_KG=0.35`、加**杯把外侧竖杆碰撞盒**（中心 (0.0707,0,0.0393)、y 厚 14.5 mm，与杯身圆柱同为 /mug 刚体子节点）；重力由场景 `disable_gravity=False` 启用。`servo_grasp` 加 `grasp_offset_x/y`（对准杯把而非质心）；governor `jaw_window`/`finger_empty` 改可配置（默认保方块），mug 用宽窗 0.09+低空夹阈 0.003 适配「偏移+细杆」夹持；`min_z=0.15`、`GRASP_HEIGHT=0.028`（杯把下部、≤close 门）、`GRASP_OFFSET_X=0.065`。**2641 passed**/mypy Success/ruff 全过；governor 杯把 latch 离线验证 True、方块默认零回归。
11. **杯把首跑：夹取成功但抬升失败 → 修摆动误判**（最新窗口）：
    - **夹取跑通**：servo_grasp+offset0.065 锁杯把杆（质心 0.512+0.065=0.577）、闭合 HELD 指缝 13.6mm（细捏）、宽窗 latch arm。杯把碰撞+ offset + governor 宽窗都生效。
    - **抬升失败根因**：杯被杯把吊起后自由摆动/倾斜，杯中心（根节点）相对夹爪漂移→governor 立方体调的 `SLIP_DRIFT=0.012` 误报 SLIPPING、漂出 JAW_WINDOW→latch RELEASED→标 NOTHING HELD 且爪闭→pre-check 拒所有抬升；加上每次开合爪 ~80 步、反复 re-grasp 烧光 600 步（实跑 570）。指缝全程稳定 13.6mm（真夹住），是位姿判据对悬挂摆动太敏感。
    - **修复**：governor `grip_window`/`slip_sag`/`slip_drift` 改可配置（默认保方块）；mug 用 `MUG_JAW_WINDOW=0.12`/`MUG_GRIP_WINDOW=0.10`/`MUG_SLIP_SAG=0.035`/`MUG_SLIP_DRIFT=0.04` 容忍摆动；`MAX_STEPS=900`；提示词加预算规划+抬升帽用 4.2cm+摆动不误判。离线摆动模拟：旧阈 slipping=True→新阈 holding=True/slipping=False。**2641 passed**/mypy/ruff 全过。
    - **视频**：两种都录成功（`logs/mug_cam.mp4` 484KB 近景 + `logs/mug_run.mp4` 2.1MB 视口，crf 修复生效）；视口成功消息原走 logger.info 被过滤→已加 print 可见确认。**尚未重跑验证抬升修复**。
12. **在线 Affordance 感知改造（最新窗口，代码就绪）**：应用户批评「离线量 USD 的 GRASP_OFFSET_X/HEIGHT/HANDLE_WIDTH_MM 在真实场景不可复现，只能靠 LLM+视觉伺服」，物体侧知识全部在线视觉化：
    - **感知层** `object_perception.py`：新增 `HandleEstimate` + `handle_affordance()`（深度前景点云→**RANSAC 圆拟合**杯身（三点外接圆×32、band±4mm 最多内点、局部坐标 LSQ 精化）→protrusion 候选→最大连通域→方向/bar 中心/z 带/pinch 捏厚）；`lines()` 在 object 行后追加 `handle:` 行（无突出部报 no protrusion）。教训：相机把杯身看成薄壳弧，均值/百分位/朴素 Kasa 全被把簇污染，只有 RANSAC 稳健。
    - **技能层** `grasp_skill.py`+`embodiment.py`：`servo_grasp` 加 `grasp_yaw` 参数（覆盖 footprint yaw，横捏任意方向的杆）；embodiment 加 `last_handle_estimate` 属性。
    - **标定在线化** `grasp_fsm.py`+`run_grasp_mug.py`：governor 加 `set_jaw_window`（0.02–0.20 限幅）；`_sync_measured_width` 改读感知 pinch 喂宽度计、感知 reach（bar−centroid）+0.04 在线设 jaw_window（首次一次）。**删除三个离线先验常量**；提示词重写为 LOOK→DECIDE→COMPUTE→ALIGN→VERIFY→CLOSE→LIFT 决策流（offset/height/yaw 全由 LLM 从传感行算术得出）；机器人侧约束（close 门/抬升帽/latch/ROI/MUG_* 容差初值/min_z0.15/900 步）保留。
    - **质量门**：插件 105 passed、根仓 2641 passed 零回归、ruff/mypy 全过；**USD 网格 sanity**：mug.usd 真实顶点→handle_affordance→bar x0.5736/pinch 15.75mm/z 带 0.026–0.057/+x，与被删先验（0.575/14.5/0.018–0.061）一致。**尚未 Isaac 实跑**（验证真实深度噪声下 LLM 自主算术链路）。
13. **泛化性改造：感知列举不选择（最新窗口，代码就绪）**：把「抓哪个」从感知层劫持交还给 LLM，三项架构决策落地：
    - **多 blob 列举**：`rgbd_perception._components()`（run-length union-find，按面积降序，`_largest_component` 改为其 top-1 wrapper 保方块路径不变）；`object_perception.scene()` 每个 ≥`_MIN_PIXELS` 前景连通域（≤`max_blobs`=3）独立出 metrics+handle_affordance；`lines()` 单 blob 保持无编号 `object:`/`handle:`（历史零改动），多 blob 编号 `object[0..K]:`/`handle[i]:` 成对；`estimate()` 仍返回 blob0（旧调用方不变）。
    - **搜索窗交模型**：新工具 `set_roi(x_min,x_max,y_min,y_max,note)`（`grasp_skill.set_roi_tool`）；`embodiment.set_search_roi()` 把请求钳进 `servo_workspace` 硬可达界（run_grasp_mug 新增 `SERVO_WORKSPACE=(0.42,0.75,-0.35,0.35)`）并推到在线感知对象；静态 `SERVO_ROI` 退役为默认初值。模型决定往哪看，代码守住可达物理界。
    - **传感行契约冻结**：`SensingExtension` Protocol（`contribute_sensing(depth, rgb, context) -> list[str]`，行格式 `name: field=value | provenance`、纯描述性）+ `embodiment.add_sensing_extension()`/`_extension_lines()`（插件异常只丢自己通道）；object 模式 `lines` 自动追加扩展行。VLA/抓取网络即挂即用。
    - **提示词升级**（词表契约未变，纯文本）：eval_notes 加 **BINDING**（指令→blob 语义绑定规则：形状/颜色词绑图像、方位词绑 centroid，禁止默认拿最大）与 **SET_ROI TOOL** 段；OBJECT READOUT 改多 blob 描述；PROCEDURE 步 1 加绑定。
    - **质量门**：插件 **115 passed**（新增 10：多 blob scene/lines/max_blobs、`_components` 尺寸排序/8-连通、`set_search_roi` 钳位、sensing 扩展隔离、`last_blobs`、set_roi_tool、mug 光栅化单 blob 焊接回归）、根仓 **2641 passed** 零回归、ruff/mypy 全过。**尚未 Isaac 实跑**（与第 12 条一同待验）。
14. **倒水任务 + 通用 runner（最新窗口，代码就绪待 GUI 实跑）**：杯身 GUI 实跑结论——LLM 用**在线传感行**量出杯身 0.089 m > 0.08 m 爪宽，按 DECIDE 兜底自动转杯把（泛化链路验证成功，卡点纯物理）。用户改需求：小杯装伪水倒进碗，只交视频人工目测。落地：
    - **动作空间 6 维**：`[x, y, z, yaw, pitch, gripper]`（pitch 绕世界 +y，>0 向机械臂侧 -x 倾倒；bounds (0,2.0)，`_EEF_MAX_STEP` 0.05 rad/步）；`_expand_eef_action` 复合 quat `Ry(p)@Rz(y)@top-down`，新 `_pitch_quat_xyzw`/`_quat_pitch_yaw_xyzw`（先取 pitch 再反倾斜取 yaw，p=0 与旧函数一致）；readback `StateField("eef", (6,))`；**5 维旧指令向后兼容**（pitch=0）。`grasp_fsm` 列常量改 `_PITCH=4,_GRIP=5` + `_grip_col()` 按宽度选列；governor 新规则：**pitch 只许在 HELD 时改变且路径 z≥TILT_MIN_Z=0.20**；`episode_length_s` 成为构造参数（倒水 75 s）。
    - **servo_grasp 加 `blob` 选择器**：多 blob 场景 LLM 指定对齐 `object[i]`（越界报可读错误）；此前 servo 永远对齐 blob0，杯+碗场景会抓错（碗面积大）。宽度计改由 `GeneralEmbodiment._sync_measured_width` 喂**离目标特权位姿最近的 blob** 的尺寸。
    - **程序化资产** `scripts/general_assets.py`：pxr 离线生成（无网络）小杯（外径 56 mm 可夹）、碗（Ø120 mm）、水球（r5 mm）；视觉=旋转面 mesh，碰撞=环壁 box 分片+底板（动态刚体禁三角网格碰撞）；`ensure_assets()` 幂等。
    - **通用 runner** `scripts/run_general_task.py`：顶部 **TASKS 注册表**（TaskSpec：实体槽位/水粒子几何/ROI/governor 容差/预算/提示词附加段），场景钩子把杯换进 `cube_2`、碗 `cube_3`、水球 setattr 为 `water_NN` 实体（IsaacLab 按 cfg 实例 `__dict__` 发现实体，源码确认）；提示词=BASE 契约（6 维 readout/BINDING/SERVO blob/POUR 几何）+任务段；CLI `--task pour --instruction "..."`。**后续任务只改 TASKS/指令文本**。
    - **质量门**：插件 **119 passed**（+4：pitch 展开/读写往返/governor 倾斜规则/blob 选择）、根仓 **2641 passed** 零回归、ruff/mypy 全过。命令：`source .env && /media/li/1/isaac6_env/bin/python scripts/run_general_task.py --task pour`。
15. **倒水首崩修复：pxr 不得早于 SimulationApp 导入（最新窗口）**：用户 GUI 首跑在启动 ~2.9s 处 `free(): invalid pointer` 崩溃。根因：`run_general_task.py` 顶部 `from general_assets import ensure_assets` 把 **standalone pxr（另一套 libusd）** 在 Isaac 启动前拉进同进程，Isaac 已明确警告 `pxr ... were loaded before SimulationApp was started`，Kit 日志显示崩在 `omni.usd.libs` startup 之后。修法：runner **不再 import general_assets**，改为 `_ensure_assets_offline()` 在 **子进程**（`sys.executable scripts/general_assets.py`）里生成资产，父进程只查路径（main 里于 Isaac 启动前解析并打印）；文件名表在本文件镜像一份并加 2 个 AST 回归测试（模块级禁 pxr/general_assets 导入、两份 .usd 表不得漂移）。验证：子进程生成与既有资产 md5 完全一致；`import run_general_task` 后 pxr 不在 sys.modules。插件 **121 passed**、根仓 **2641 passed**、ruff/mypy 全过。
16. **倒水第二错：water_NN 实体缺 prim_path（已修）**：pxr 修复后重跑，Isaac 完整启动但在 env 构建处报 `EmbodimentFault: Missing values detected ... scene.water_00..23.prim_path` → `STATUS error` 秒退。根因：`AssetBaseCfg.prim_path` 是必填（`MISSING` 哨兵），我 setattr 造 `RigidObjectCfg` 时只给了 `spawn`/`init_state`。修法：抽出纯函数 `_water_entities(spec)` 返回 `(属性名, "{ENV_REGEX_NS}/名字", 位置)` 三元组（路径词干必须等于属性名），hook 逐条传 `prim_path=`；并加两条单测：AST 卡“所有 `RigidObjectCfg(...)` 构造必带 prim_path/spawn/init_state”（已做变异测试：删一行则红）、AST 切片执行水位布局验 24 个实体路径/半径/高度。离线用 isaac6_env 直接 `RigidObjectCfg.validate()` 复现并确认修复。质量门：插件 **123 passed**（+4）、根仓 **2641 passed**、ruff/mypy 全过。
17. **倒水实跑第 6/7/8 轮：三个真根因（最新窗口，代跑）**：用户授权由我执行 GUI 实跑。逐轮现象与结论：
    - **run6 启动即崩 `ConfigError: eval_notes has 9171 characters; the limit is 8192`**：agent 插件 `policy.py` 的 `_EVAL_NOTES_TEXT_LIMIT = 8 * 1024` 在 `LLMAgentPolicy(...)` 构造期（Isaac 尚未启动）拒绝超长提示词。修法：压缩 `POUR_NOTES`+`_base_notes` 冗余段至 **7962**（余量 230），并加回归测试 `test_combined_notes_fit_the_agent_character_limit`（对 TASKS 每个 spec 断言 `_base_notes(spec) <= 8192`）。
    - **修复 H：倾倒方向此前全线写反（决定性）**。base quat `(1,0,0,0)`=绕 x 转 180° ⇒ hand **+z 是下探轴**；`pitch>0` 使下探轴转向世界 **-x**，而杯口朝 hand **-z** = `(sin p, 0, cos p)` ⇒ p>π/2 时杯口指向 **+x**，水往**远离机械臂**方向倒。旧注释/docstring/提示词/场景布局（碗放小 x）全反 ⇒ run6 倒不出、把杯推走。修法：`embodiment.py` 两处注释与 `_pitch_quat_xyzw` docstring 改正；TASKS 里杯/碗位置对调（**cup x=0.44、bowl x=0.56**）、roi 改 `(0.36,0.66,-0.1,0.1)`；POUR_NOTES 的 PITCH/POUR GEOMETRY/TILT COSTS/LAYOUT 按 +x 重写。
    - **run7：首次真越过倒水阈值**（readback pitch 1.75→1.91、pads x≈0.50、z 0.24、gap 38.7mm HELD），但**一个 0.32 rad 倾斜阶段把实测 z 从 0.228 拖到 0.138**，回正下一阶段把杯子捅进桌面脱手。**修复 I**：`grasp_fsm.pre_check` 的 pitch 分支在 HELD 时加测 **实测 z ≥ TILT_MIN_Z(0.20)**（旧规则只看命令路径的 min z，被臂的实塌空子），提示「sagged…先抬回 ~0.25 并等稳」；notes 改「阶段 ≤0.2 rad、从 z~0.28 起、阶段之间重新命令 z 并等读回稳定」；测试 `test_governor_tilt_gate_uses_the_measured_height`（用 `linspace(1.91,1.75)` 造真倾斜路径）。
    - **修复 J：水球从来没有碰撞体（前四轮倒水全败的真正根因）**。run8 普查给出铁证：`CENSUS of 24 balls: 0 in the bowl, 0 still in the cup, 24 on the table` 且每颗 `z=-28875.04`、x/y 恰为出生网格 ⇒ 球自出生直线下坠穿杯底穿桌面；base_rgb 首帧杯子确实是空的。根因：`general_assets.make_ball` 把 `PhysicsCollisionAPI` 与 `PhysicsRigidBodyAPI` 施加在**同一个 prim**，USD Physics 禁止、PhysX 不报错、直接建成无碰撞质点（cup/bowl 正常是因为碰撞盒在**子 prim** 上）。修法：`make_ball` 改为 root `Xform /water_ball`（RigidBody+Mass，mass=0.004 关键字参数）+ 子 `Sphere /water_ball/geom`（CollisionAPI），删除旧 `water_ball.usd` 由子进程重生成，pxr 复核结构正确；加 AST 测试 `test_water_ball_authors_its_collider_off_the_rigid_body`（并对手写 buggy/sibling 两种源码做判别验证）。
    - **可观测性**：新增 `_pour_report(emb, spec)` 特权位姿普查（在碗/在杯/散落，含每颗 stray 坐标）；`camera_record_name` 由 near_rgb 改 **base_rgb**（大倾角时手掌完全挡住近景，交付视频看不到倒水）。
    - **质量门**：插件 **132 passed**（+3：notes 8192、实测高度门、球碰撞分 prim）、ruff/mypy 全过；改动全在插件内，根仓未重跑。第 9 轮实跑进行中（`/tmp/pour_run9.log`）。
18. **倒水 run10–19：夹持已做成，卡在姿态本身（最新窗口）**：详见 `handoff.md` 同名章节，要点：
    - **爪线轴 = hand 自己的 y，不是 x**（pxr 读关节 `axis=X` + `localRot0=±90°绕x` 复合得出）⇒ **yaw=0 才是爪线与倾斜轴重合的安全姿态**；此前 17 轮提示词全写反（yaw=±1.57 把爪线放进倾斜平面 + 继承 x 向 16 mm 感知偏差）。修正后 run19 合爪 gap **46 mm**（预测带 44–52 mm 命中），抬升+横移 100+ 步不掉。
    - **SEAT 定律**：手掌底面（63×20 mm，长轴 31.6 mm 超出杯内孔 20 mm）坐在杯口 rim 上，`GRIP_SEAT_Z = rim − 37.4 mm = 0.0996`；`HELD_ROOT_DROP = 0.0976`（曾误写 0.0374 → 真抓住也不 latch）。governor 另修两个死锁：`closing` 必须是跃变（否则空中失锁即整局冻死）、倾斜摆臂 `drop·sin p` 必须从 `_cube_in_jaw`/`_slipping` 里减掉。
    - **当前卡点（结构性，不是参数）**：run19 视频 step 340 拍到杯子在 pitch 0.34→0.84 之间被**推**到夹爪 +x 侧（几乎竖直、开口朝上下落）。垂直接近 ⇒ 手掌必坐 rim ⇒ 倾转时手掌底面一侧下沉压薄壁杯口，法向力的水平分量把杯子推走；叠加杯底吊在 97.6 mm 杠杆末端。用户判定：必须改成**平行于杯口的侧抓**。
    - **与用户讨论定下的泛化原则**：提示词只给「本体事实（跨物体不变）+ 无量化纲的定律」，**实例标定数字一律不进提示词文本**，改由 read-back（任意 USD 的包围盒/碰撞近似/单位）+ 在线探针（seat 靠空手下降到停住实测；root 偏移只能合爪后读回）派生，作为 sensing 行输出、供 governor 用。`props.json` 只是自建资产的捷径，不是前提；开源资产走 read-back 反而覆盖面更大（手柄、非圆柱截面、无碰撞壳需只补物理壳）。
    - **顺带交付**：Kit 视口默认在 ~10 m 外（桌面只占画面 1/10，每次要手动放大），现由 `IsaacSimEmbodiment(viewport_view=, viewport_zoom=)` 沿原视线拉近到 0.3 倍，CLI `--view-zoom`；只碰 GUI 相机，不碰策略相机（有回归测试）。
    - **布局已派生化**（用户选定推荐方案）：`TaskSpec` 不再有 `roi`/`view` 字段，两者由 `_layout(spec)` 从 `entities` 的 footprint 并集导出（`_footprint`：杯 = max(杯半径, 水球铺展)；碗 = `BOWL_R_OUT` 镜像资产；外扩 `_ROI_MARGIN=0.035`），`_blob_clashes` 在启动前把「两 blob 会粘连」当警告打印出来；新增 CLI **`--cup-pos X Y`** ⇒ 改杯子位置 = 改一个数字，水球网格/搜索窗/视口中心/普查半径全跟随。默认杯 x=0.38 时派生窗 (0.320, 0.670, ±0.110) vs 原手写 (0.300, 0.660, ±0.100)，等价类内。质量门：插件 **142 passed**、根仓 ruff/mypy 全过、notes **8164/8192**。
19. **近景相机侧移完成（run20，最新窗口）**：
    - `IsaacSimEmbodiment` 新增按 embodiment 的 `camera_rig_overrides`，只覆盖指定相机字段，不修改全局 `_CAMERA_RIG`；默认空映射保方块/马克杯零变化，`base_rgb`/`base_depth` 标定与 RGB-D 伺服不变。
    - pour 的 `near_rgb` 由 `_layout()` 中心派生为低 `+x/+y` 斜侧机位：默认眼点 `(0.715, 0.420, 0.280)`、目标 `(0.495, 0, 0.155)`，ROS `xyzw` 四元数 `(0.18925735, 0.76918557, -0.59267979, -0.14582828)`；不用纯侧面，避免两指沿视线重叠。
    - 无 LLM smoke 验证 seat/lift/carry/pitch 0.34/0.84/1.75 全程 HELD，最终近景均可见杯身与夹持结构。run20 LLM 也明确观察到 `barrel between both pads` 和倾转时杯口仍朝上，**相机遮挡已处理**。
    - run20 仍在 pitch≈0.65–0.8 rad、gap 46→30 mm 后脱手，最终 `STATUS success` 但 `cup_lifted=0.0`、`success_at_end=0.0`、碗内 0 球。**相机遮挡消除 ≠ 倒水物理解决**；垂直接近手掌坐 rim 的结构问题仍在，本轮没有实施侧抓。
    - 归档：`logs/pour_run20.mp4`（1280×720）、`logs/pour_cam20.mp4`（512×512，base_rgb）、`logs/pour_run20.log`、`logs/llm-pour_8dc6eded.json`，均 795 帧/79.5 s（视频），未覆盖 run19。GUI 结束等待阶段用 SIGINT 退出后用 `_encode_frames` 补编码；run20 无独立 near_rgb 视频，近景证据来自 smoke 帧与 LLM 观察。
    - 质量门：插件 **144 passed**、ruff/format/mypy/changelog 全过，`git diff --check` 通过，提示词 **8063/8192**。详见 handoff.md 的 run20 章节。
20. **+x 水平侧抓已完成真实工具链验收（最新窗口）**：
    - 用户选中的 `embodiment.py::_expand_eef_action()` 本身无需修改，它已支持六维 `[x,y,z,yaw,pitch,gripper]`。 `pitch=+π/2, yaw=0` 让手部接近轴沿世界 `-x`，从杯子 `+x` 侧水平抓取，夹爪沿世界 y 分开；`pitch=0` 仍是旧垂抓。
    - `servo_grasp` 新增显式 `grasp_pitch`，伺服扩展到 pitch 控制；侧抓路径固定为「悬停到 ≥0.25 m → 空爪旋转 → 保持水平姿态下降」，避免在杯口低位旋转。
    - 真实 Isaac 探针定标：杯心 x 方向偏移 `-0.020 m`、抓取高度 `0.077 m`。正式 `ToolAdapter → servo_grasp → close/move_to/sleep` smoke 通过：143 步六维动作，闭合间隙 **48.66 mm**、`HELD=True`，分段抬升后杯根 **0.161 m**、`HELD=True`、`SLIPPING=False`，杯子仅被推动 **1.57 mm**。
    - governor 改为按合爪时完整相对向量扣除手腕 pitch 旋转，消除侧抓假滑落；路径净空只检查姿态实际变化段，允许「高处旋转后低位下降」，同时仍拒绝低位旋转。
    - 倒水 runner 已配置侧抓高度/偏移/governor 门限，并修正杯口方向为 `(sin(pitch),0,cos(pitch))`。**本轮只验证侧抓、闭合和抬升，没有验证完整倾斜倒水、回正或放下。**
    - 质量门：插件 **151 passed**、ruff/format 通过；src-only mypy 在忽略既有 `pxr` 缺桩后通过。完整 mypy 仍只报 `embodiment.py:873` 的既有 `pxr` 类型桩缺失。详见 handoff.md 最新章节。
21. **严格反向侧抓已探明不可达，用户决定保持现有抓取（最新窗口）**：
    - 目标是从杯子 `-x` 侧接近、指尖沿 `+x` 远离基座，对应 `pitch=-π/2`（物理等价 `3π/2`）、`yaw=0`、`grasp_offset_x=+0.020 m`。
    - 真实 Isaac 探针证明当前杯位 `(0.38,0,0.004)` 下，该姿态低位只能到约 `0.160–0.174 m`，高于杯口 `0.137 m`，无法夹住杯身。增大偏移、提高目标高度、移远杯子、镜像旋转空域均无改善。
    - `yaw=±π/2` 虽能降到约 `0.10 m`，但两指沿接近方向前后排列，会把杯子推开约 `35 mm`；`pitch=5.0/5.5 rad` 下俯方案即使绕过 servo 最短角回绕，也无法同时对准位置和姿态。
    - **用户明确选择「保持现有抓取」**。生产代码和默认 `+x` 水平侧抓配置均未改动；失败实验只留在仓外临时探针和 handoff，不能把探针的 `ALIGN_ONLY_DONE` 或进程 exit 0 当作抓取/倒水成功。

22. **仿真 / 真机共架构与倒水解耦（本窗口，离线实现完成）**：
    - **Core 能力协商**：新增 `RGB / METRIC_DEPTH / CAMERA_CALIBRATION / EEF_POSE_FEEDBACK / CARTESIAN_CONTROL / GRASP_TOOLS` 和 `Task.required_capabilities`。缺能力在 `reset()` 前抛 `CompatibilityError`，现有任务默认空集保持兼容。
    - **共享抓取包**：新增 `plugins/inspect-robots-grasping/`，包含 `GraspProvider`、RGB-D 感知、视觉伺服、`ServoGraspSkill`、`servo_grasp` 和 `set_roi`。包不 import Isaac、`pxr` 或 ROS；Isaac 与 ROS 通过同一 provider 契约贡献工具。
    - **中性 pour 任务**：新增 `plugins/inspect-robots-tasks/`。Task 只描述指令、目标、rubric、预算、能力和工具要求，不包含 USD、坐标、相机 rig、水球或 reset。第一版仍用 operator grader，Isaac `CENSUS` 仅作诊断。
    - **Isaac 场景适配**：新增 `scripts/pour_scene.py`，承载资产、实体布局、相机、侧抓标定、governor、视频和遥测；`run_general_task.py` 只组合中性 Task、LLM policy 与 Isaac embodiment。生产侧抓仍为 `pitch=+π/2, yaw=0, offset_x=-0.020 m, z=0.077 m`。
    - **ROS 原型**：新增 aligned `32FC1` depth、CameraInfo、离线 camera-to-base 外参、6 维 `eef_abs_pose`、PoseStamped/gripper 发布、gripper feedback、共享抓取工具，以及 `health / prepare_trial / home / park`。非仿真 trial 必须配置 `reset_service` 或 `operator_reset_confirm`。
    - **质量门**：core **2642 passed、6 skipped、100% coverage**；ROS/tasks/Isaac/grasping 联合 **305 passed**；root mypy **109 files**、Isaac strict mypy **6 files**、ruff/format 全过；`uv.lock` 已纳入两个新包。
    - **边界**：未连接或驱动真实机器人；ROS stub 只验证协议。本窗口没有重跑 GPU 工具链或完整 LLM 倒水，不能把离线通过等同于物理验收。无 GPU import/composition smoke 已通过：runner 与 `pour_scene` 可导入，`pxr/isaacsim/omni` 未提前加载，Isaac 声明的能力覆盖中性 pour，侧抓参数保持 `+π/2`。全工作区 sdist/wheel 构建通过。下一步由用户授权决定是否重跑既有侧抓与完整倒水。
23. **Cartesian `euler_xyz` 接口阻塞修复（本窗口，离线完成）**：
    - **Core 语义与安全限制**：新增 `rotation_repr="yaw_pitch"`，只用于 `eef_abs_pose`，要求 `dim_labels` 恰好各有一个 `yaw` 和 `pitch`。工具和 `DeltaLimitGuard` 不再拒绝该接口；yaw 按最短角差计算步数、插值、残差、readback 和限幅，pitch 保持线性。跨 ±π 时选择动作边界内的等价角。
    - **Isaac / ROS 统一**：两端 Cartesian 都是 6 维 `[x, y, z, yaw, pitch, gripper]`，统一为 `Ry(pitch) @ Rz(yaw)`。ROS 同步四元数组合和反馈投影，非零 yaw/pitch 可正确往返；Isaac 过时的 4 维文档和注释已修正。
    - **Isaac 自动 IK**：借鉴旧版，在 `gym.make()` 前安装或对齐 `DifferentialInverseKinematicsActionCfg`。已有 IK 保留对象并修正 body/offset/scale/DLS 参数；普通 joint action 替换为 IK。关节名不明确时 fail fast，可用 `eef_joint_names` 显式指定，避免误控手指。
    - **验证**：core **2652 passed、6 skipped、100% coverage**；Isaac **157 passed**；ROS **146 passed**；旋转聚焦回归 **360 passed**；root strict mypy **109 files**、Isaac src **6 files**、ROS src+tests **9 files**、Ruff/format 全仓通过，`git diff --check` 通过。
    - **边界**：未启动 GPU、未连接真机。Isaac 全测试 strict mypy 仍有 **13 个既有无关错误**，位于 `test_rgbd_perception.py` 和已有 viewport 测试；本次修改的 Isaac 源码 strict mypy 已通过。详见 handoff.md。
24. **pour 启动命令离线预检（本窗口，未启动 GPU）**：用户给定命令当前不能原样直接运行，`isaac6_env` 缺少 `inspect_robots_tasks` 和 `inspect_robots_grasping`。临时加入两个本地插件 `src` 的 `PYTHONPATH` 后，脚本 `--help`、运行时包导入和同参数 LLM policy 构造均通过；DeepSeek key 对子进程可见，`eval_notes=6787`，GPU/显示可用。当前 pour 任务已注册且自带明确关节名的 IK action，本次自动 IK 会对齐现有配置。尚未安装插件或运行真实 pour。
25. **改成沿 +x 接近抓取（本窗口，离线全绿；真实可达性待复验）**：用户澄清后选定「手腕从靠基座一侧沿世界 `+x` 接近」，即 `grasp_pitch=-π/2`。
    - **动作界放开**：`_EEF_WORKSPACE_LIMITS` pitch 由 `(0.0, 2.2)` → `(-2.2, 2.2)`，否则负 pitch 被界硬挡；注释/docstring 改双向（下手轴 `(-sin p,0,-cos p)`，杯口 `(sin p,0,cos p)`）。
    - **servo 双向化**：`grasp_skill` 侧抓分阶段判据改 `abs(abs(p)-π/2)<=0.25`，否则 -π/2 会退回旧的「直立压在杯口」失败路径；`_pour_report` 同理加 `abs()`。
    - **布局重做**：pitch 反号 ⇒ 杯口朝 `-x` ⇒ 倒水朝基座侧 ⇒ 碗必须在杯前。cup `0.38→0.64`、bowl `0.56→0.46`（同时满足上一轮「各外移 8 cm」），`SIDE_GRIP_OFFSET_X -0.020→+0.020`，提示词 `POUR_NOTES`/`instruction`/`_base_notes` 按新几何重写。
    - **质量门**：先改测试再改源码（TDD），插件 **164 passed**、core **2652 passed / 6 skipped**、ruff/format 全过、两插件 src strict mypy Success；派生搜索窗/视口/近景相机经验证仍合法。`grasp_fsm` 的 TILT 门与符号无关，未改。
    - **未验收**：本仓倒数第二节 handoff 的真实 Isaac 探针已量过该姿态（杯 `x=0.38` 时低位只能到 `z≈0.16`，高于杯口 `0.137`）⇒ **离线绿不等于能抓**。新杯位 `0.64` 更远，必须先用真实 Isaac 探针复验低位可达性，再跑 LLM 倒水。详见 handoff.md 最新章节。
26. **+x 侧抓真实验收通过，根因是动作帧被重复补偿（本窗口，GPU 实测，零 token）**：探针 `side_grasp_probe.py` 直接驱动 embodiment+ToolAdapter，不调用任何 LLM。
    - **推翻「-π/2 不可达」**：四档 aim x 扫描 + `pitch=0` 对照组显示短差恒为 `0.110`，且方向随 pitch 旋转（`pitch=0` 时落在 z、`-π/2` 时落在 x）⇒ 不是运动学天花板。
    - **根因**：`_expand_eef_action` 减去 `_EE_FRAME_HAND_OFFSET`，而 `_install_ik_action` 已把同一个 `0.1034` 装进 IK 的 `body_offset`；IsaacLab `task_space_actions._compute_frame_pose` 把动作 xyz 当作 **ee_frame** 目标，`eef_pos=mdp.ee_frame_pos` 报的也是同一帧 ⇒ 补偿重复计算，所有 `eef_abs` 命令沿抓取轴偏 `103.4 mm`。
    - **A/B 实测**（同一探针只改补偿开关）：命令 `x=0.600` → 有补偿读回 `0.469`、无补偿 `0.597`；命令 `z=0.077` → `0.188` vs `0.084`。
    - **修复**：删掉命令侧补偿（`_EE_FRAME_HAND_OFFSET` 仅供 IK cfg 使用）；`SIDE_GRIP_OFFSET_X +0.020→-0.010`（指尖平面即命令点，故瞄准杯心，负号只抵消 RGB-D 质心偏置）；`POUR_NOTES` 合爪间隙 `48-50→43-47 mm`。
    - **真实 Isaac 验收（生产代码）**：间隙 `43.8 mm`、合爪与分段抬升均 HELD、无滑、杯抬到 `0.161 m`、推杯 `9.2 mm` ⇒ SMOKE_PASS；顶抓对照命令 `z=0.020` 读回 `0.027`（修复前 `0.130`），文档承诺的「命令点=接触点」首次成立。
    - **质量门**：插件 **164 passed**、core **2652 passed / 6 skipped**、ruff/format 全过、两插件 src strict mypy Success。注意本终端 `PYTHONPATH=/opt/ros/jazzy/lib/python3.12/site-packages` 会让 pytest 在加载 `pytest11` 入口点时崩（缺 `lark`），须 `env -u PYTHONPATH` 运行。
    - **顺带修掉第二个生产阻塞**：`servo_grasp` 恒拒 —— `contribute_tools` 传流名 `camera_name="base_depth"`，而 `_camera_calibration` 拿它去查 `scene[...]`；深度流与 `base_rgb` 共用同一个传感器、没有独立实体 ⇒ `KeyError` ⇒ 「camera calibration unavailable」。现按 `_DEPTH_STREAMS` 先把流名解析为源传感器（与 `_rgbd_lines` 的 `source` 用法一致），新增复现测试后插件 **165 passed**。
27. **`servo_grasp` 工具路径自己走不通侧抓：转向段在错误的列里（本窗口，GPU 实测，零 token）**：修完相机名后，真实 `servo_grasp` 仍合不了爪（`v4_prod_servo.log`：`gap 0.22 mm` 夹空、杯只抬 4 mm），而所有通过的格都走探针 `--direct-stages`。
    - **2×2 因子分离变量**（探针新增 `--hover-z`）：`(0.25, y=0)` 即生产几何 → pitch 卡 `-0.9997` 失败；`(0.45, y=0)` 只加高 → 卡 `-1.3083` 失败；`(0.25, y=-0.30)` 只侧让 → **PASS `gap 42.6` / 抬升 `0.1635` / 推杯 `5.7 mm`**；`(0.45, -0.30)` 即 v1 → PASS。结论：**高度无关，侧向净空是唯一变量**；且 `w1` 带满段间 settle 仍失败 ⇒ 先前「缺 settle」的猜测被否。
    - **修 `_side_servo_burst`**：台阶段改为「平移到 `target_y - 0.30` → 原地转 pitch → 平移回 `target_y` → 下降」，新增 `_SIDE_TURN_CLEAR_Y`。
    - **第二个坑：绕行侧别不能由质心定**：我先写成 `sign = -1 if current_y <= target_y else 1`，而 `est.y=-0.00038` 与 `current_y=0.0` 的 **0.4 mm 深度噪声**把 30 cm 绕行翻到 `+y`；`v5`（无驻留）与 `v6`（加 96 步驻留）读回**完全相同**的 `[0.6808, -0.0493, 0.1597, -0.3127, -1.5426]` ⇒ 手臂是收敛的、不是滞后。`v8_plus_y.log` 用探针自身路径复现 `+y` 同样失败（pitch `-1.1696`、yaw `-0.3791`）⇒ 该安装**左右不对称**，侧别遂固定为 `-y`。
    - **驻留被实测否决并删除**：`v7_servo_fixed`（414 步，带驻留）与 `v9_servo_nodwell`（318 步，无驻留）的 `03_close` 读回与 `gap 48.8 mm` 逐位相同 ⇒ 段末驻留无收益，只把 chunk 撑大 30%，故撤掉 `_SIDE_STAGE_HOLD_STEPS`，结论记在 `_side_servo_burst` docstring。
    - **生产 `servo_grasp` 首次端到端验收（`v9_servo_nodwell.log`）**：`02_aligned eef [0.6435, -0.0007, 0.0854, -0.0033, -1.5706]` 对命令 `[0.6436, -0.0004, 0.0785, 0, -1.5708]` —— x 差 0.03 mm、yaw 0.16°；合爪 `48.8 mm`、HELD 合爪与抬升、杯 `0.1642 m`、推杯 `6.9 mm` ⇒ SMOKE_PASS。
    - **文档跟随**：`POUR_NOTES` 合爪间隙 `43-47 → 43-49 mm`、阶段描述加「step aside」；`+grasp-side-turn-column.fixed.md` 新增。质量门：插件 **166 passed**、core **2652 passed / 6 skipped**、ruff check+format、两插件 src strict mypy Success。mypy 须在**插件目录内**跑（root `pyproject` 只 override 了 `rerun.*`，从仓库根跑会假报 15 个 `import-not-found`）。
28. **侧抓变长后 pour 的步数预算不再自洽（本窗口，离线，零 token）**：用户要按 `note.md` 29-36 启动完整倒水，核对命令时发现预算问题。
    - **`max_steps` 确实是硬终止**：旧实跑 `logs/llm-pour_5b0b68cf.json` 给出 `stats.total_steps 600` / `metrics.episode_length 600.0` / `cup_lifted 0.0` —— 600 步跑满时**杯子都没抬起来**。（日志里 `step 1589/1700` 是 agent 回合计数，不是 env 步数，勿混。）
    - **账单对不上**：第 27 条的 `v9` 实测一条侧抓 = `318` 对齐 + `81` 合爪 + `~130` 分段抬升 `≈ 660` 步 > 600。且 `_base_notes` 的 BUDGET 句把 `300+250+450+300 = 1300` 步的计划印在 600 步上限旁边，**没有任何测试交叉检查这两数**。
    - **改**：`pour_scene.py` 的 `max_steps 600 → 1000`；`pour_task()` 的后端中立默认值同步 `1000`（否则真机/其他后端拿到的默认仍装不下一次侧抓）；BUDGET 句改为实测配额 `align+close ~400, lift ~130, pour ~300, right+down ~150`（和 `980 ≤ 1000`），并把「keep the rest spare」换成「重复调用 `servo_grasp` 没有余量」。
    - **新增回归测试** `test_pour_budget_phases_fit_the_step_cap`：从 `_base_notes` 里正则取出 BUDGET 的四段配额，断言第一段 `>= 400`（覆盖实测 `318+81`）且四段之和 `<= spec.max_steps`。旧文案套这两条断言**全红**（`300 >= 400` False、`1300 <= 600` False），新文案全绿 —— 今后改配额或改上限都会被这一条逼着同步。
    - **剩余风险（用户已知并选择先跑）**：1000 只比实测账单多 `340` 步给倾转/回正/放下，而 `run20` 证明 LLM 的真实消耗远高于脚本化探针（它用 600 步反复 `move_to` 试探后 `give_up`），故本格仍可能截在倒水段；这一步的价值正是换来真实分阶段消耗。`episode_len_s=90` 在 30 Hz 下允许 2700 步，抬到 1500 仍有物理余量。
    - **顺带发现，未处理需授权**：`git status` 显示 `plugins/inspect-robots-grasping/`、`plugins/inspect-robots-tasks/` **整个目录**以及 `plugins/inspect-robots-isaacsim/scripts/pour_scene.py`、`plugins/inspect-robots-ros/tests/test_rgbd_cartesian.py` 均为 **git 未跟踪**（无 `.gitignore` 命中、无嵌套仓库）⇒ 现在提交会静默漏掉本会话的核心修复；先前报的「`git diff --check` 干净」并不覆盖这些文件。
    - `pour.py` 原有一处 `ruff format` 不合规（`trial_scenes` 三元式），因仓库 pre-commit 对每个提交的 `.py` 都跑 `ruff format`，已按工具自身标准格式化，避免同一改动两次排版churn。质量门：**2823 passed / 6 skipped**（root + grasping + isaacsim + tasks）、ruff check+format、三插件 mypy Success。
29. **第一次完整 LLM 倒水实跑：打翻杯子失败，真凶是 `set_roi` 与 `servo_grasp` 的调用顺序（本窗口，GPU + token，已修）**
    - **实跑现场**（用户自己起，`logs/pour_yaw_pitch_*`，PID 2602093）：模型先 `set_roi` 把窗口收到 `x 0.54-0.74`，感知行随即报杯心 `0.654`；但 `servo_grasp` 却报 `object[0] centroid (0.561)` —— 那是**旧窗口** `(0.35-0.70)` 下杯+碗的合并 blob（与模型看到的「单个 object 行跨 0.28 m」对得上），瞄准点短了 9 cm，烧掉 **359 步**。之后模型手动补救（多次 `move_to`，pre-check 拒了两次：`z<0.2` 不许转 pitch、`z<0.1` 不许转 yaw），在 `step 654` 那次下压中把杯**撞翻**、水球洒桌面 ⇒ `give_up`（约 711 步，**未触及 1000 上限**，所以预算这一格仍无数据）。
    - **根因（代码证据）**：`provider.py` 的感知对象在 `servo_grasp` **首次调用时**才用绑定时捕获的 `roi` 懒建；而 `set_roi_run` 的 `state["perception"].roi = applied` 带 `if state["perception"] is not None` 保护 —— 先调 `set_roi` 时它是 `None`，**窗口被静默丢弃**。`embodiment.set_search_roi` 只把新窗口推给 `_rgbd` / `_servo_perception`（1476-1478）与 `_servo_roi`，而 `build_grasp_tools(..., roi=self._servo_roi)`（1509）**按值捕获**，永远看不到更新。
    - **离线确定性复现（零 token）**：`test_provider.py` 用两个 blob 的深度图 —— `roi_first` 得 `target x=-0.0606`（154 步，错物体），`grasp_first` 得 `+0.0668`（112 步，对物体），两者相差 0.127 m。新增 `test_shared_roi_before_the_first_grasp_still_narrows_it` 锁这个顺序（修前红：拿到 `-0.06055`）。
    - **修**：`state` 里存 `"roi"`（初始为绑定值），`set_roi_run` **无条件**写 `state["roi"] = applied`，懒建时读 `state["roi"]`。修后两种顺序都是 `+0.0668` / 112 步。**GPU 探针从未暴露它**，因为探针用 `--aim-x/--aim-y` 钉死瞄准点、不调 `set_roi`。`+grasp-roi-order.fixed.md` 新增。
    - **下一个要查的（未修）**：模型报告在 `pitch=-1.57` 附近 **yaw 读回是垃圾**（同一物理姿态下 0.19…0.61 摆动，gimbal lock），而 pre-check 拿「命令 yaw vs 上次读回 yaw」比较 ⇒ 模型被迫把 yaw 冻在一个噪声值上才能下降，这正是它最后撞翻杯的那一步。模型自己的 hindsight 第 2、4 条也分别指到这两处。
    - 质量门：**2824 passed / 6 skipped**、ruff check+format、grasping 插件 mypy Success。

30. **收尾去掉交互打分与「按 Enter」（本窗口，离线，零 token）**：用户判定 y/n 打分没有必要，要求跑完直接退出。
    - **为什么原来会问**：`session.prompt_verdict` 本来就有「不问人」的分支 —— `record.terminated` 且 `termination_reason ∈ {success, failure}` 时直接采纳 embodiment 结论（`session.py:732-741`、`adopts_embodiment_verdict`）。pour 这次的终止原因是 `give_up`（策略自停），不属于确定性结论，才落到兜底提示；而 Isaac 的 `Episode_Termination/success` 是 stack-cube 的指标，本来就判不了倒水。
    - **改法**：`run_general_task.py` 默认 `grader=None`，并删掉 `emb.spin_until_enter(...)`。视频不受影响 —— `close()` 里**先编码 mp4 再 `app.close()`**（camera 先、viewport 后），所以跑完自动落盘，不再需要任何键盘输入。
    - **代价（必须记住）**：`operator_scorer` 是纯读者，没有 judgement 就返回 `Score(False, "no operator judgement recorded")` ⇒ **默认路径下 `success_at_end` 恒为 0.0，那不是结果**；成败只能看视频 + `_pour_report` 的 CENSUS。
    - **逗口**：`--verdict y|n` 走 `Grader` 协议（`_CliVerdict.grade` 设 `record.operator_judgement` 并 append `operator_event(source="cli")`）。离线已验证 `y→True` / `n→False`、stdin 接 `/dev/null` 不阻塞、`isinstance(grader, Grader)` 为真（过 `eval.py:95` 的 ConfigError 门）。
    - **踩到的约束**：`eval()` 的 `grader` 与 `before_scoring` 写的是同一个缝，同时传会抛 `ConfigError`（`eval.py:89-90`），所以不能靠 `before_scoring` 预先塞 verdict。
    - 护栏：`test_the_runner_ends_without_waiting_on_the_terminal`（源码级：不得再出现 `grader="operator"` / `spin_until_enter`，且必须保留 `--verdict`）。`+isaacsim-runner-noninteractive.changed.md` 新增。质量门 **2825 passed / 6 skipped**、ruff check+format、isaacsim mypy Success。

31. **视频取证 + 撞翻杯护栏（本窗口，离线，零 token）**：用户要求修「上次视频跑出来的问题」。
    - **取证**：`logs/pour_yaw_pitch_*` 是 356 帧 @15 fps（帧 = 步/2、`t = 步/30`），撞翻在 step 654 ⇒ t≈21.8 s。抽帧 t=20.0/21.3/21.8/22.3/23.3 显示杯子**全程未被抓住**：一直立在桌上，手以横姿从正上方压下来把杯推倒、水球洒桌面。转录 `logs/transcripts/20261125_104321_8fc121f3/s1-e0.jsonl` 补全链条：`servo_grasp` 瞄到合并 blob（第 29 条已修）→ 模型手动补救 → 在 z=0.206、开口、pitch=-1.54 下做**垂直下降**到杯心正上方 → 开口爪压到口沿 → 翻杯 → give_up。
    - **否掉一条旧结论**：`pre_check` 早已是「判意图不判读回」（`grasp_fsm.py` 旋转规则上的注释就引用了 0.19 rad 那次，mtime 11-24 早于实跑），所以「pre-check 拿命令 yaw 比上次读回 yaw」不成立；模型第 33 轮说的「比较读回」其实是它自己的路径从记忆 setpoint 插值、产生了 yaw 变化。
    - **新发现（未修，需 GPU 探针）**：IK 在「横姿 + 悬停高度 z≈0.18-0.25」下不跟踪 —— 命令 yaw 恒 0.0 时读回 0.062→0.271，抽帧对比 step 448 vs 508 确认**腕部物理上真的转了**，位置也差 5-8 cm；而 v9 在 z≈0.085 的跟踪误差是 0.03 mm。读回公式对 Ry(p)Rz(y)Rx(π) 族是精确的（手算验证），坏的是控制器在该位形；而 pre-check 逼模型去 z≥0.2 转 pitch，恰好把它推进这个不跟踪区。
    - **护栏（已修）**：`pre_check` 新增规则 —— 空爪 + 全程开口 + |pitch|>1，且路径在感知足迹（实测跨度/2 + 20 mm）内有 dz<0 的分段 ⇒ 拒绝，拒绝语点名肇事航点并指向 `servo_grasp` / 水平切入。视频那条垂直压杯路径修前返回 None（红），修后拒绝；「旁边下降再水平切入」与「顶视下降」均放行；servo skill 的内部 chunk 不经 `pre_check`，不受影响。测试 `test_governor_refuses_an_open_descent_onto_the_vessel_footprint`。`+isaacsim-descent-guard.fixed.md` 新增。质量门 **2826 passed / 6 skipped**。
32. **第二次完整 LLM 倒水：抓住并提起成功，倒在脱手与碰碗（本窗口修复，离线）**：
    - 实跑（11-26 11:12，`kit_20261126_111259.log`）：`set_roi` 分离杯 blob `0.654`、`servo_grasp` 359 步、合爪 **HELD 47.7 mm**、分段抬升到 z≈0.21 —— 第一把真正抓住杯子的完整 LLM 实跑；水也倒出来了（CENSUS 6/14 进碗）。
    - 用户指认的两个缺陷：杯没回正放下而是脱手倒在桌上；臂碰碗（终局 census 碗 `x=0.531` vs 布局 `0.460` = 被推 7 cm，上一次没碰时报 0.460）。
    - 因果链：模型一把 57 步扫 2.85 rad（-1.0→+1.85）⇒ 带载腕部读回下沉 0.14 m 进碗体积 ⇒ 杯挂碗沿 ⇒ 解救中脱手 ⇒ 空手低位动作再碰碗/桌。用户否掉了改倒水方向/布局的提案：方向不算失败，修 Handling。
    - 修复：`pre_check` 三条 —— 持物单步 tilt ≤0.5 rad（`HELD_TILT_STEP`）；持物读回低于路径 setpoint >4 cm 时只准分段纯 z 抬升（`SAG_SETTLE_DZ`）；`protect_footprint` 把碗注册为固定障碍（runner 按 spec 的 bowl 实体 + `BOWL_R_OUT`+20 mm），腕部持物或空手在其足迹内不得低于 `PROTECTED_MIN_Z=0.15`。提示词口向公式改为实测的 `(cos p, 0, -sin p)`（embodiment 注释同步）：倒水 = 正扫小步到 +1.8~+2.2、腕放碗 -x 沿上方；SET DOWN 改为在碗**外**回正放下。
    - 测试：`test_a_held_tilt_is_capped_per_move`、`test_a_sagging_held_wrist_must_lift_before_travelling`、`test_the_bowl_footprint_stays_clear_of_the_wrist`（修前红）；旧测试里 1.5/1.2 rad 的单步持物倾转改为 0.4 rad 并新增 cap 断言（sag 恢复路径的终点要避开抬升门踩线：0.115 而非 0.117）。门 **2829 passed / 6 skipped**。
    - 顺带闭环 10:42 那次三路全白：kit 日志内嵌 nvidia-smi 进程表显示启动时另一个 python（PID 2734307）占 23236 MiB、GPU 仅剩 7.1 GB ⇒ RTX 渲染无显存可分配 ⇒ 全白帧；**非代码 bug**，启动前先 `nvidia-smi` 看 free。

33. **杯高 135→125 mm：把两个洒落窗口都塞进 census 盘（本窗口，离线，零 token）**：
    - 用户先提「杯子太高导致水倒不出来，做短些」，接着问「是不是该用完整资产而不是自制杯子」。核证结论：run 27 的失败与资产质量无关（杯被抓稳、提到位、水也倒出 6/14），而现成杯子撞三堵已测量的墙 —— 爪跨距 80 mm 减 10-15 mm 瞄准误差 ⇒ 杯身必须 ≤52 mm（本机唯一的 `Props/Cups/mug.usd` 杯身 89.4 mm，只能抓杯把）；PhysX 禁止动态刚体用三角网格碰撞体，而杯子必须动态（上次采用 MuJoCo 马克杯正是靠 `make_mug_asset.py` 手写两个凸代理）；真实厚唇比直壁更危险（run 19 实测脱手机制就是手掌压唇的水平分力）。伪水也不能换成粒子流体：判分靠数球（离碗心 ≤55 mm），换成体积阈值会让 agent 的成败反馈变模糊。⇒ 用户拍板走**路 A**：保留程序化杯，只调高度与落点口径。
    - 真正的界：口到手腕的偏距 `d = CUP_RIM_Z - SIDE_GRIP_Z`，穿越水平时洒在 `+d`、主倾倒角（p≈2.2，口朝下偏 -x）洒在 `-0.59d`；census 只认碗心 ±0.055 ⇒ 两个落点要从**同一个**腕 x 落进盘内，可行带宽 `2R - d(1+|cos 2.2|)`。h=0.135 ⇒ d=60 mm、带宽仅 **15 mm**（模型停在「碗近侧沿」必有一头出界，正是 6/14 的来源之一）；h=0.125 ⇒ d=50 mm、带宽 **31 mm**。下界卡在 h≥~0.120：指垫带上沿在 0.077+0.0449=0.1219，杯口低于它指垫就咬唇、倾转时被撬出（h=0.120 只剩 0.1 mm，不可取）。
    - 改动：`make_cup(h=0.125)` + 重写高度理由段（下界=手，上界=倒水）；`CUP_HEIGHT=0.125`，`HELD_ROOT_DROP` 自动派生为 0.0876；新增派生量 `MOUTH_REACH` 与具名常量 `CENSUS_BOWL_R=0.055`（原为 census 里的字面量）；POUR GEOMETRY 的落点口径由「碗近侧沿」（上一窗口写错的）改为「两窗之间、碗心略偏臂侧」，数字全部 f-string 派生；CONTACT 的 72/98 mm 同样改为派生。
    - 测试：新增 `test_both_pour_windows_fit_inside_the_census_disc`（修前红：`only 15 mm of wrist placement feeds both windows`）；`test_pour_census_reports_the_configured_grasp_root_drop` 的期望值改为按常量派生（不再手抄 0.15/0.12）。门 **2652 core + 168 plugin passed / 6 skipped**、ruff check+format、isaacsim mypy Success、changelog 11 passed。新增 `changelog.d/+isaacsim-cup-height.changed.md`。
    - **坑（不改就会白烧一次 GPU 实跑）**：`ensure_assets()` 只在文件缺失时生成，改几何默认值**不会**自动重生成 —— 第一次跑生成器是空转（USD max z 仍 0.135）。必须先删 `scripts/generated_assets/cup_small.usd` 再跑 `general_assets.py`；这三个 USD 是 **git 跟踪**的，重生成后 `cup_small.usd` 显示 modified（碗/球字节不变 ⇒ 生成器确定性）。已用 pxr 复核 visual 与 collider 的 z 上界都是 0.125。

34. **杯/碗布局镜像：碗挪到 +x 侧，倒水不再顶着倾转上限（本窗口，离线，零 token）**：
    - 用户：「把杯子和碗交换一个位置」+「夹住抓取杯子的方向还是得一致」⇒ 保持 `grasp_pitch=-1.57`（臂侧沿 +x 进、指垫沿 y 分开）不变，只镜像两者 x。**杯 0.64→ 0.44、碗 0.46→0.62**。
    - 为什么自洽且更好：立杯口向 `(cos p,0,-sin p)` 在 **0<p<+1.57** 就朝 +x 偏下，所以碗在 +x 侧只需扫到 **+0.2~+1.4**；旧布局非得扫过 +1.6、顶着 2.2 上限才朝 -x 倒，而穿越水平那批朝 +x 洒的球就落在旧杯位一带 —— **run 27 那 8 个 stray（x 0.56-0.65）就是这个窗口**。落点带 15 mm → **69 mm**（`2R - d(cos0.2-cos1.4)`），125 mm 杯高不再受 census 盘约束，只剩手部下界。
    - 为何不是字面 0.46/0.64：碗在 0.64 时派生 ROI 远边 = 0.64+0.075+0.035 = **0.750**，正压在 `workspace` x 上限，而 layout 测试要求严格小于（`set_roi` 会裁剪 ⇒ 打印的布局≠跑的布局）⇒ 整对往臂侧让 20 mm，配对间距 0.18、净空桌面 80 mm 不变。
    - 改了：`pour_scene` 两坐标、instruction（`arm-side (-x)`→`far-side (+x)`）、POUR GEOMETRY 整段（可用扫动区间 + 派生口偏距 8-49 mm + 腕停碗心略偏臂侧 + **不要扫过 +1.57**）、`MOUTH_REACH` 注释；`general_assets` 高度理由段（上界降为历史）与 `make_bowl` 让位数字。自动跟随：`_layout`（ROI `[0.38,0.73]`/中心 0.555）、`_blob_clashes`、`_near_camera_rig`、`_water_positions`、runner 的 `protect_footprint`（按 spec 的 bowl 实体）、census 侧抓判定（`abs()`）。**资产 USD 不用重生成**（位置是场景级，也不在 USD 里）。
    - 测试：方向/位置断言反向，窗口测试重写为 `test_the_pour_sweep_lands_on_the_bowl_side_of_the_wrist`（新法律 ≥ 25 mm，实测 69 mm），layout 测试 moved/tight 块镜像（0.36 / 0.575），prompt 断言 `far-side (+x)` 且 stale 加两条，`test_isaacsim_embodiment` 的「receiver 在更小 x」注释改正。修前红 3 条 ⇒ **2652 core + 168 plugin passed / 6 skipped**、ruff、isaacsim mypy Success、changelog 11 passed（用例数不随片段增加）；新增 `+isaacsim-pour-layout-mirrored.changed.md` 并改写 `+isaacsim-cup-height.changed.md`（原文的 31 mm 带宽/「两窗之间」已被镜像推翻）。
    - **未验证**：倒水位形移到 x≈0.58-0.60、z≥0.20（正是第 31/32 条的 IK 失跟区，但扫动量从 2.85 rad 降到 ≤1.4 rad）；+x 水流的抛物线漂移量无实测；抓取点 0.64→0.44 未在 servo 上复验。

35. **run4 打翻杯子：真正的凶手是「没到达的 setpoint 被下一手动作采纳」（本窗口，离线，零 token）**：
    - run4（`logs/pour_yaw_pitch_run4.mp4`）与 run3 同起点、pitch 已改 −1.40，`servo_grasp` 仍开环吐完 356 步，读回 `(0.433, +0.0695, 0.1422, yaw +0.2766, p −1.5432)` = 偏 7 cm / 7 cm / 0.28 rad。模型按新提示「等高撤出」，命令 `move_to(x 0.28, y 0.07, z 0.16)`（只命名 x/y/z）—— **未命名的 yaw/pitch 从第 1 个 waypoint 起就被设在 held setpoint（0, −1.40）上**，于是读回与第一条指令之间凭空插进 0.28 rad yaw + 0.14 rad pitch 的瞬跳，位置离杯仅 3 cm；DLS 在腕奇异附近用 20 cm 扫动回答，臂扎进桌面 13 cm，把杯子扫倒，整局继续空转 ~600 步。**没有任何护栏看得见这一跳**：`pre_check` 的转轴规则只看路径本身是否变化，路径是恒定的。
    - 改动（core 两处 + 提示词）：`src/inspect_robots/tools.py` 的 `_settle` 在「整段播完但读回差 >2 cm / >0.10 rad」时 **丢弃该 setpoint**（`_drop_unreached`），下发 `STALLED: ...` 行，并拒绝「原地不动」的移动（只跳过 gripper 维）；`POUR_NOTES` 的 CHECK THE RESULT 段改写为「出现 STALLED 说明伺服没到位，不许合爪/不许原地转抬，从这儿再调 servo_grasp 或等高撤出」。4 条新测试锁住：丢 setpoint、撤退不再回跳、原地合爪被拒、正常到达不误丢。
    - 测试：core **2656 passed / 6 skipped**、isaacsim **169 passed**（提示词仍在 8 KiB 内）。
    - **未做（等用户定）**：杯子被弄倒后是否该强制收尾（`give_up`），还是允许模型把躺着的杯子扶起来继续 —— 两种都有道理，没擅自加规则。

## 关键事实：DeepSeek 视觉能力在 flash 上，不在 v4-pro 上

- `deepseek-flash`（DeepSeek-V4.1-Flash）：`input_modalities: ["text", "image"]` → 支持图像。
- `deepseek-v4-pro`（DeepSeek-V4-Pro）：`input_modalities: ["text"]` → 只支持文本。

## 下一步（遗留，非阻塞）

- **共架构离线验收已通过**：root + 四个相关插件测试、覆盖率、ruff/format、root/插件 strict mypy、`uv lock --check`、`git diff --check` 和全工作区构建均通过；中性 pour 可绑定 Isaac 与 fake ROS，缺 `metric_depth` 在 reset 前被拒绝。真实 GPU 工具链、完整 LLM 倒水和真机运动仍需单独授权与验收。
- **倒水通用 runner（物理主线）**：沿 `+x` 接近的侧抓（`grasp_pitch=-π/2`、杯 `0.64` / 碗 `0.46`、`SIDE_GRIP_OFFSET_X=-0.010`）已由真实 Isaac 探针验收通过 —— 合爪 `43.8 mm`、HELD 抬升到 `0.161 m`、推杯 `9.2 mm`；「不可达」的旧判语是动作帧重复补偿造成的假象，已修。`servo_grasp` 的相机名解析缺陷（原本会让 LLM 每次调用被拒）也已修，`servo_grasp` 自身的侧抓转向段另修一次（见第 27 条）—— 现在走真实工具路径实测为合爪 `48.8 mm`、HELD、杯 `0.164 m`。**下一步：跑完整 LLM 倒水**，检查侧抓状态下倾转是否保持 HELD、水球是否进入碗（现在朝 `-x` 倒）、回正和放下是否完成。完整倒水这一步需要 DeepSeek（`run_general_task.py` 走 `LLMAgentPolicy`），而可达性/抓取探针全部零 token。启动命令：`source .env && /media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/run_general_task.py --task pour`（跑完自己退出并写盘，全程不需键盘输入；默认不打分，所以 `success_at_end` 恒为 0.0、不是结果，要留分数加 `--verdict y|n`，见第 30 条）。pour 的 `max_steps` 已由 600 抬到 1000（第 28 条），但 LLM 真实消耗高于探针实测，所以**仍可能截在倒水段**；截断不是失败而是这一步要取的数据 —— 跑完读 `logs/llm-pour_*.json` 的 `stats.total_steps` / `cup_lifted` 与日志里每次工具调用的步数。验收不能只看 `STATUS success`，要看 `CENSUS: N in the bowl`、最终杯根高度和视频。通用资产 read-back/probe（`asset_probe.py`、`EntitySpec.usd`、启动期校准）仍是后续泛化工作，本轮未实施。
- **杯身/在线 affordance 实跑结论**（第 12、13 条部分验收）：传感行、BINDING、多 blob、set_roi 已入 GUI 实跑链路；杯身因物理口径过大由 DECIDE 兜底回退杯把（正确行为）。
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
- **视口默认机位太远（~10 m）已可程控拉近**：`IsaacSimEmbodiment(viewport_view=(x,y,z),
  viewport_zoom=0.3)` 沿相机**原有视线**缩小距离并平移中心（不发明新角度，所以用户手动调过的
  视角能保留）。API：`omni.kit.viewport.utility.camera_state.ViewportCameraState` 的
  `set_position_world` / `set_target_world`（rotate=True）；该模块不在 `utility.__all__` 里，
  要走子模块导入。只影响 GUI/录像相机，不影响策略传感器。runner 侧：`TaskSpec.view` /
  `view_zoom`，CLI `--view-zoom`（1.0 = 交回 Isaac）。


## R1 真机路径：ROS `eef_abs` + MoveIt IK（2026-12-11）

- `RosEmbodiment` 新增 `action_mode="eef_abs"`，action/状态布局与 Isaac 相同：
  `[x, y, z, yaw, pitch, gripper]`、状态字段 `eef`，所以 `move_to` 在两端一致。
- 执行：`/compute_ik`（group `right_arm`、tip `r_gripper_base_link`、frame
  `robot_base_link`、seed `/joint_states_combined`）→ JTC 关节轨迹；
  观测用 `/compute_fk` 回读 `[x, y, z, yaw, pitch, gripper]`。
- `scripts/r1/r1_pick_place.py --action-mode eef_abs` 启用；`r1_bringup.sh`
  用 `INSPECT_ACTION_MODE` 透传。mock 实测位置/角度回读误差 0、夹爪实测跟踪。
- 修掉三处夹爪链路断点：rosbridge 发布类型（Float64）、bridge 订阅手指的
  BEST_EFFORT QoS、eval 结果打印 API。
- 待办：深度 / `pick_place` 任务兼容、真机工作空间标定。详见 handoff §80。

## R1 相机：共享内存 AITUIMG2（2026-12-11）

- R1 `camera_driver` 不发 `sensor_msgs/Image`：像素在
  `/dev/shm/aitu_camera_<camera_id>`，元数据在 `/camera_frames`。
  `RosEmbodiment(shm_cameras="name:id:WxH,...")` 直接 mmap 读，不走 rosbridge。
- `_shm_image.py` 实现 seqlock 读取（写者中途返回 None）、inode 变化重开、
  头部/分辨率/相机 id 校验；观测里 `images[name]=(H,W,3) uint8`，
  帧不更新超过 `staleness_s` 抛 `TimeoutError`。
- eef 模式下有相机即声明 `RGB`；joint_pos 行为未改（仍不声明）。
- runner：`--shm-cameras`；bringup：`INSPECT_SHM_CAMERAS`。mock 帧是合成图，
  只验证链路。R1 全栈无深度。详见 handoff §81。

## R1 真机命令通道：FollowJointTrajectory（2026-12-11）

- rosbridge 不能调 action：`arm_action_bridge.py` 订阅 `/inspect/arm_trajectory`
  并转发为 `/right_arm_controller/follow_joint_trajectory` goal（最新抢占）。
- runner `--arm-command {auto,topic,action}`：real→action、sim→topic；bringup
  用 `INSPECT_ARM_COMMAND` 透传，并在 action 模式下自动启动桥接。
- **桥接和手动 ROS 节点必须与栈同 RMW**（bringup 设 `rmw_cyclonedds_cpp`）；
  不同实现时 topic 偶尔能通、action goal 永远不被接受（RTPS history 报错）。
- mock 验证：action 通道 eef 第 1 步到位，误差 0.000。详见 handoff §82。

## R1 Isaac-ROS：LLM 夹取端到端成功（2026-12-11）

- **目标达成**：Isaac Sim 物理后端 + 真实 ROS 2 服务（move_group `/compute_ik`/`/compute_fk`、
  rosbridge 9090、JTC 话题、shm 相机、`/inspect/gripper`）上，LLM（deepseek-flash）以
  `eef_abs` 动作自主完成 20 mm 方块夹取并放到纸板：**`block_on_card: 1.000`，17 次调用、
  538/900 步**，终态 oracle `success/on_card/grasped=true`、爪张开、方块 (0.580,−0.050,0.88)。
- **MoveIt 模型对齐**：inspect-robots 侧新增 `scripts/r1/gen_isaac_urdf.py`（从 USD physics.usda
  生成精确运动学 URDF，FK 与遥测 0.00 mm）+ `scripts/r1/isaac_move_group.launch.py`；
  `r1_isaac_ros.sh` Step 3 改用生成 URDF；左指两个关节强制 prismatic（否则 MoveIt SIGABRT）；
  rosbridge `default_call_service_timeout:=30`。
- **可达走廊**：垂直工具在纸板中心 j9 极限不可达；命令保持在 x 0.54–0.61、y −0.18–−0.04，
  放置用 (0.600,−0.045)。**执行期 IK 拒绝会终止 trial**（EmbodimentFault），notes 明令禁止
  走廊外探测。
- **LLM 手册**（`R1_ROS_EVAL_NOTES`）：close 在下降停稳后；lift/carry 全程 gripper 指令=1
  （读回 ~0.48 不代表夹住，空夹满闭=1.0）；判据是方块随爪升起；稳态短 6–14 mm，
  先分步旋转再平移；信 state[eef] 不信腕图像素偏移。
- **运维要点**：无 reset 服务——每轮 LLM trial 前重启整套栈；kill 按 setsid 进程组
  （组号=脚本 PID，move_group 可能成孤儿需补杀）；`.env` 用 `bash -c 'set -a; . ./.env; …'`
  加载；DeepSeek 上传偶发 write timeout（网络侧）与 `NO_PROXY` 含 `[::1]` 会让 httpx 报错。
- **相机录像（默认开）**：`scripts/r1/shm_camera_recorder.py` 把两路 shm 相机按 10 fps
  管道给 ffmpeg，输出 `logs/r1_isaac_ros/video/<ts>/{right_rgb,breast_rgb}.mp4`；
  `--no-record` 关闭，`--record-fps/--record-dir` 调整。已录到成功回合（3239 帧/323.9 s，
  wire `20261211_103944_adcf36ef`，1.000、20 calls、513 steps）。
- 状态：栈已停、GPU 释放；重跑 `./scripts/r1/r1_isaac_ros.sh`（默认开录像）。详见 handoff §83。
