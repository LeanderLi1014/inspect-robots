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

## 关键事实：DeepSeek 视觉能力在 flash 上，不在 v4-pro 上

- `deepseek-flash`（DeepSeek-V4.1-Flash）：`input_modalities: ["text", "image"]` → 支持图像。
- `deepseek-v4-pro`（DeepSeek-V4-Pro）：`input_modalities: ["text"]` → 只支持文本。

## 下一步（遗留，非阻塞）

- **倒水通用 runner（当前主线）**：夹持已跑通（run19 gap 46 mm），**待做侧抓改造 + 泛化派生层**。顺序：①离线可达性探针（不跑 LLM，定侧抓 hand(x,z) 与从哪侧抱，只为定 governor 门限）→ ②`scripts/asset_probe.py`（任意 USD → AssetGeometry，子进程跑）→ ③`EntitySpec` 加 `usd=` 入口 → ④启动期 stall/grip probe 与文件读回交叉校验 → ⑤侧抓改造（pitch 语义改「绝对腕角」：抓取≈π/2、倒完≈3.27，pitch 上限 2.2 要抬；`TILT_MIN_Z`/高度门限/`grasp_height`/姿态提示词全改）→ ⑥提示词去数字 → ⑦实跑（判据：倾到 1.7 rad 不释放、`CENSUS: N in the bowl` > 0）。运行：`source .env && /media/li/1/isaac6_env/bin/python scripts/run_general_task.py --task pour`。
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

