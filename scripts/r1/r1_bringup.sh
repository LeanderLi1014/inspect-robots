#!/usr/bin/env bash
# =============================================================================
# r1_bringup.sh — R1 机器人夹方块启动脚本 (仿真 / 真机)
#
# 模仿 note.md 中在真机上验证成功的模式:
#   source ROS → export ROS_DOMAIN_ID → ros2 launch → 运行行为
#
# 仿真 (ROS_DOMAIN_ID=181):
#   ./scripts/r1/r1_bringup.sh --mode sim
#   ./scripts/r1/r1_bringup.sh --mode sim --rviz   # 同时打开 RViz 可视化
#
# 真机 (ROS_DOMAIN_ID=71):
#   ./scripts/r1/r1_bringup.sh --mode real
#
# r1_baseline 源码在 /media/li/1/inspect_robots/r1_baseline-feature-dingkou，
# 本脚本不修改它，只引用它的 install 产物和 launch 文件。
# =============================================================================

set -eo pipefail

# --- 默认配置 ---------------------------------------------------------------
MODE="sim"
RVIZ="${R1_RVIZ:-false}"
SIM_BACKEND="${R1_SIM_BACKEND:-rviz}"
ISAAC_GUI=false
ISAAC_PYTHON="${R1_ISAAC_PYTHON:-/media/li/1/isaac6_env/bin/python}"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
ROSBRIDGE_PORT="${ROSBRIDGE_PORT:-9090}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

# 未显式指定时，自动探测：真机默认路径 /home/aitu/r1_baseline，或本仓库旁边
# 的 r1_baseline* 源码目录（例如 r1_baseline-feature-dingkou）。
if [[ -z "${R1_BASELINE:-}" ]]; then
    for cand in /home/aitu/r1_baseline "$PROJECT_DIR"/../r1_baseline*; do
        if [[ -d "$cand/install" ]]; then
            R1_BASELINE="$cand"
            break
        fi
    done
fi

R1_BASELINE="${R1_BASELINE:-/home/aitu/r1_baseline}"

# 两个 Python 入口需要不同解释器：
#   - r1_pick_place.py 依赖 inspect_robots(+ros/tasks 插件) → 项目 venv
#   - gripper_bridge.py 依赖 rclpy + r1_interfaces          → 系统 python3
VENV_PYTHON="$PROJECT_DIR/.venv/bin/python"
[[ -x "$VENV_PYTHON" ]] || VENV_PYTHON="python3"

# --- 帮助 -------------------------------------------------------------------
usage() {
    cat <<'EOF'
用法: r1_bringup.sh [--mode sim|real] [选项]

  启动 R1 机器人栈 + rosbridge，然后运行 inspect-robots 夹方块 eval。

选项:
  --mode sim|real        仿真 (ROS_DOMAIN_ID=181) 或真机 (71)，默认 sim
  --sim-backend rviz|isaac|isaac-ros
                         仅 --mode sim 有效，默认 rviz:
                         rviz      = r1_baseline mock 后端 + rosbridge (+ RViz)
                         isaac     = Isaac Sim 物理仿真 (纯 Python, 不启动 ROS/rosbridge)
                         isaac-ros = Isaac Sim 物理 + 真实 ROS 2 服务 (move_group IK,
                                     /joint_states_combined, rosbridge, shm 相机) +
                                     LLM eval，由 isaac_sim_bridge.py 转发
  --isaac-gui            isaac / isaac-ros 后端显示 Isaac 窗口 (默认 headless)
  --r1-baseline PATH     r1_baseline 项目路径，默认 /home/aitu/r1_baseline
  --port N               rosbridge 端口，默认 9090
  --skip-eval            只启动机器人栈，不运行 eval (用于调试)
  --rviz                 启动 RViz 可视化 (默认关，需要图形界面)

环境变量:
  R1_BASELINE            r1_baseline 项目路径
  ROS_DISTRO             ROS 发行版，默认 jazzy
  ROSBRIDGE_PORT         rosbridge 端口，默认 9090
  R1_RVIZ                设为 true 等同 --rviz
  R1_SIM_BACKEND         等同 --sim-backend (rviz|isaac)
  R1_ISAAC_PYTHON        Isaac 用的 python，默认 /media/li/1/isaac6_env/bin/python
  INSPECT_POLICY         inspect-robots policy，默认 agent
  INSPECT_ACTION_MODE    joint_pos (默认) 或 eef_abs (Isaac 同款 move_to + MoveIt IK)
  INSPECT_ARM_COMMAND    机械臂命令通道: topic (直接发 JTC topic) 或 action
                         (FollowJointTrajectory, 由 arm_action_bridge.py 转发);
                         默认 real→action, sim→topic
  INSPECT_SHM_CAMERAS    R1 共享内存相机，如 left_rgb:left:640x480,right_rgb:right:640x480
  INSPECT_EXTRA          传给 eval 的额外参数

示例:
  # 仿真: r1_baseline mock + RViz (在 RViz 里看机器人动起来)
  ./scripts/r1/r1_bringup.sh --mode sim --rviz

  # 仿真: Isaac Sim (物理 + 方块/纸板场景)
  ./scripts/r1/r1_bringup.sh --mode sim --sim-backend isaac --isaac-gui

  # 仿真: Isaac 物理 + ROS 2 服务 + LLM 夹取 (eef_abs / MoveIt IK)
  ./scripts/r1/r1_bringup.sh --mode sim --sim-backend isaac-ros

  # 真机 (在真机电脑上运行，控制器由控制柜提供)
  ./scripts/r1/r1_bringup.sh --mode real

  # 只启动机器人栈，手动调试
  ./scripts/r1/r1_bringup.sh --mode real --skip-eval
EOF
    exit 0
}

# --- 解析参数 ---------------------------------------------------------------
SKIP_EVAL=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)          MODE="$2"; shift 2 ;;
        --sim-backend)   SIM_BACKEND="$2"; shift 2 ;;
        --isaac-gui)     ISAAC_GUI=true; shift ;;
        --r1-baseline)   R1_BASELINE="$2"; shift 2 ;;
        --port)          ROSBRIDGE_PORT="$2"; shift 2 ;;
        --skip-eval)     SKIP_EVAL=true; shift ;;
        --rviz)          RVIZ=true; shift ;;
        -h|--help)       usage ;;
        *) echo "未知参数: $1"; usage ;;
    esac
done

# --- 模式校验 ---------------------------------------------------------------
case "$MODE" in
    sim)  DOMAIN_ID=181 ;;
    real) DOMAIN_ID=71 ;;
    *)    echo "ERROR: --mode 必须是 sim 或 real, 不是 '$MODE'"; exit 2 ;;
esac

case "$SIM_BACKEND" in
    rviz|isaac|isaac-ros) ;;
    *) echo "ERROR: --sim-backend 必须是 rviz, isaac 或 isaac-ros, 不是 '$SIM_BACKEND'"; exit 2 ;;
esac
if [[ "$MODE" == "real" && "$SIM_BACKEND" != "rviz" ]]; then
    echo "ERROR: --sim-backend $SIM_BACKEND 只能和 --mode sim 一起用" >&2
    exit 2
fi

# =============================================================================
# 仿真后端 isaac-ros: Isaac 物理 + 真实 ROS 2 服务 (MoveIt IK / rosbridge /
# shm 相机), 然后跑 LLM eval。细节见 scripts/r1/r1_isaac_ros.sh。
# =============================================================================
if [[ "$MODE" == "sim" && "$SIM_BACKEND" == "isaac-ros" ]]; then
    ISAAC_ROS_ARGS=(--port "$ROSBRIDGE_PORT" --r1-baseline "$R1_BASELINE")
    $ISAAC_GUI && ISAAC_ROS_ARGS+=(--isaac-gui)
    $SKIP_EVAL && ISAAC_ROS_ARGS+=(--skip-eval)
    exec "$SCRIPT_DIR/r1_isaac_ros.sh" "${ISAAC_ROS_ARGS[@]}"
fi

# =============================================================================
# 仿真后端 isaac: 直接跑 Isaac Sim runner，不启动 ROS / r1_baseline。
# 需要装有 isaaclab + isaacsim 的 python；.env 里的 API key 会被加载。
# =============================================================================
if [[ "$MODE" == "sim" && "$SIM_BACKEND" == "isaac" ]]; then
    ISAAC_RUNNER="$PROJECT_DIR/plugins/inspect-robots-isaacsim/scripts/run_pick_place_r1.py"
    echo "=== [sim:isaac] Isaac Sim 后端 ==="
    echo "  python: $ISAAC_PYTHON"
    echo "  runner: $ISAAC_RUNNER"
    if [[ ! -x "$ISAAC_PYTHON" ]]; then
        echo "ERROR: Isaac python 不可执行: $ISAAC_PYTHON" >&2
        echo "  设置 R1_ISAAC_PYTHON=<装有 isaaclab 的 python>" >&2
        exit 1
    fi
    if [[ ! -f "$ISAAC_RUNNER" ]]; then
        echo "ERROR: 找不到 Isaac runner: $ISAAC_RUNNER" >&2
        exit 1
    fi
    if [[ -f "$PROJECT_DIR/.env" ]]; then
        set -a
        # shellcheck disable=SC1091
        . "$PROJECT_DIR/.env"
        set +a
        echo "  已加载 .env (API key)"
    fi
    ISAAC_FLAGS=()
    if ! $ISAAC_GUI; then
        ISAAC_FLAGS+=(--headless)
    fi
    exec "$ISAAC_PYTHON" "$ISAAC_RUNNER" "${ISAAC_FLAGS[@]}"
fi

if [[ "$RVIZ" == "true" && -z "${DISPLAY:-}" ]]; then
    echo "WARNING: --rviz 需要图形界面，但 DISPLAY 为空；RViz 可能无法启动" >&2
fi

# =============================================================================
# Step 1: Source ROS 2
# =============================================================================
echo "=== [1/8] Sourcing ROS $ROS_DISTRO ==="
ROS_SETUP="/opt/ros/$ROS_DISTRO/setup.bash"
if [[ ! -f "$ROS_SETUP" ]]; then
    echo "ERROR: ROS $ROS_DISTRO not found at $ROS_SETUP" >&2
    echo "  Install: https://docs.ros.org/en/$ROS_DISTRO/Installation.html" >&2
    exit 1
fi
source "$ROS_SETUP"

# 避免 anaconda 的 python 覆盖系统 python(rclpy 只装在系统 python 中)
CLEAN_PATH="$(echo "$PATH" | tr ':' '\n' | grep -vi anaconda | paste -sd:)"
if [[ "$CLEAN_PATH" != "$PATH" ]]; then
    export PATH="$CLEAN_PATH"
    echo "  (已从 PATH 移除 anaconda, 确保 python3 带 rclpy)"
fi

# =============================================================================
# Step 2: Source r1_baseline workspace
# =============================================================================
echo "=== [2/8] Sourcing r1_baseline workspace ==="
R1_SETUP="$R1_BASELINE/install/setup.bash"
if [[ ! -f "$R1_SETUP" ]]; then
    echo "ERROR: r1_baseline 未编译 — 缺少 $R1_SETUP" >&2
    echo "  先运行环境初始化脚本:" >&2
    echo "    ./scripts/r1/r1_setup.sh" >&2
    exit 1
fi
source "$R1_SETUP"

# 验证关键包
# 注意：先存变量再 grep，不能用 `ros2 pkg list | grep -q`。set -o pipefail 下
# grep -q 命中即关闭管道，ros2 收到 SIGPIPE 返回非零，会把“找到了”误判成失败。
PKG_LIST="$(ros2 pkg list 2>/dev/null || true)"
if ! grep -qx "r1_interfaces" <<<"$PKG_LIST"; then
    echo "ERROR: r1_interfaces 未在 ROS 环境中找到" >&2
    echo "  r1_baseline 编译可能不完整, 请重试:" >&2
    echo "    cd $R1_BASELINE && colcon build --symlink-install --continue-on-error" >&2
    exit 1
fi

LAUNCH_AVAILABLE=false
if grep -qx "r1_bringup" <<<"$PKG_LIST"; then
    LAUNCH_AVAILABLE=true
    echo "  r1_bringup launch files: available"
else
    echo "  WARNING: r1_bringup 未编译 (缺少依赖), 将使用最小启动模式"
    echo "  真机上请确保 r1_baseline 完整编译: colcon build --symlink-install"
fi

# =============================================================================
# Step 3: 设置 DOMAIN_ID (仿真 181 / 真机 71)
# =============================================================================
echo "=== [3/8] Setting ROS_DOMAIN_ID=$DOMAIN_ID ($MODE) ==="
export ROS_DOMAIN_ID="$DOMAIN_ID"

# DDS 配置 (与 note.md 一致)
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
# cyclonedds_robot.xml 把网卡固定为真机 Orin 的 end0；本机/其他电脑没有该网卡时
# CycloneDDS 会创建 domain 失败（所有节点 rmw_create_node: error Error）。
# 所以只在真机模式使用它；仿真走默认网卡自动发现。用户显式设置的 CYCLONEDDS_URI 优先。
CYCLONEDDS_XML="$R1_BASELINE/scripts/cyclonedds_robot.xml"
if [[ -n "${CYCLONEDDS_URI:-}" ]]; then
    echo "  CYCLONEDDS_URI=$CYCLONEDDS_URI (from environment)"
elif [[ "$MODE" == "real" && -f "$CYCLONEDDS_XML" ]]; then
    export CYCLONEDDS_URI="file://$CYCLONEDDS_XML"
    echo "  CYCLONEDDS_URI=$CYCLONEDDS_URI"
else
    echo "  CYCLONEDDS_URI 未设置 (仿真: 默认网卡自动发现)"
fi

# =============================================================================
# Step 4: ros2 launch — 启动机器人栈
# =============================================================================
echo "=== [4/8] Launching robot stack ==="

MARKER_PID=""

cleanup() {
    echo ""
    echo "=== 清理中... ==="
    kill $MARKER_PID 2>/dev/null || true
    kill $BRIDGE_PID 2>/dev/null || true
    kill $GRIPPER_BRIDGE_PID 2>/dev/null || true
    kill ${ARM_BRIDGE_PID:-} 2>/dev/null || true
    kill $LAUNCH_PID 2>/dev/null || true
    wait 2>/dev/null || true
    echo "=== 已停止 ==="
}
trap cleanup EXIT INT TERM

if [[ "$MODE" == "real" ]]; then
    if $LAUNCH_AVAILABLE; then
        # 真机: 控制柜提供控制器 (use_local_control:=false)
        ros2 launch r1_bringup r1_station_onekey_real.launch.py \
            rviz:=$RVIZ \
            debug_mode:=false &
    else
        # 最小模式: 只起 robot_state_publisher (关节状态来自控制柜)
        echo "  WARNING: 最小真机模式 — 只发布 /robot_description"
        URDF_XACRO="$R1_BASELINE/install/r1_robot_description_cuff/share/r1_robot_description_cuff/urdf/r1_robot_description.xacro"
        if command -v xacro &>/dev/null && [[ -f "$URDF_XACRO" ]]; then
            ROBOT_DESC="$(xacro "$URDF_XACRO")"
            ros2 run robot_state_publisher robot_state_publisher \
                --ros-args -p robot_description:="$ROBOT_DESC" \
                -r /joint_states:=/joint_states_combined &
        else
            echo "  ERROR: 无法生成 robot_description (需要 xacro 与 $URDF_XACRO)" >&2
            exit 1
        fi
    fi
else
    if $LAUNCH_AVAILABLE; then
        # 仿真: 本地 mock 控制器 (use_local_control:=true)
        ros2 launch r1_bringup r1_station_onekey_sim.launch.py \
            rviz:=$RVIZ &
    else
        echo "  ERROR: 仿真模式需要 r1_bringup 完整编译" >&2
        echo "  请在能完整编译 r1_baseline 的机器上运行仿真, 或只使用真机模式" >&2
        exit 1
    fi
fi
LAUNCH_PID=$!
echo "  Launch PID: $LAUNCH_PID (rviz=$RVIZ)"

# =============================================================================
# Step 5: 启动 rosbridge
# =============================================================================
echo "=== [5/8] Starting rosbridge on port $ROSBRIDGE_PORT ==="

if ! command -v ros2 &>/dev/null; then
    echo "ERROR: ros2 CLI not found" >&2
    exit 1
fi

# 检查 rosbridge_server 是否安装
if ! grep -qx "rosbridge_server" <<<"$PKG_LIST"; then
    echo "ERROR: rosbridge_server 未安装" >&2
    echo "  安装: sudo apt install ros-$ROS_DISTRO-rosbridge-server" >&2
    exit 1
fi

ros2 run rosbridge_server rosbridge_websocket \
    --ros-args -p "port:=$ROSBRIDGE_PORT" &
BRIDGE_PID=$!
echo "  Bridge PID: $BRIDGE_PID"

# =============================================================================
# Step 6: 启动夹爪桥接
# =============================================================================
echo "=== [6/8] Starting gripper bridge ==="
GRIPPER_BRIDGE="$SCRIPT_DIR/gripper_bridge.py"
if [[ -f "$GRIPPER_BRIDGE" ]]; then
    python3 "$GRIPPER_BRIDGE" &
    GRIPPER_BRIDGE_PID=$!
    echo "  Gripper bridge PID: $GRIPPER_BRIDGE_PID"
else
    echo "  WARNING: gripper_bridge.py not found at $GRIPPER_BRIDGE — gripper unavailable"
    GRIPPER_BRIDGE_PID=""
fi

# =============================================================================
# Step 6b: 启动机械臂 action 桥接
# =============================================================================
# 真机控制柜只提供 /right_arm_controller/follow_joint_trajectory action;
# rosbridge 不能调用 action, 所以由 arm_action_bridge.py 把
# /inspect/arm_trajectory 上的 JointTrajectory 转发为 action goal。
# sim 默认仍直接发 /right_arm_controller/joint_trajectory (本地 JTC 订阅)。
ARM_COMMAND="${INSPECT_ARM_COMMAND:-}"
if [[ -z "$ARM_COMMAND" ]]; then
    if [[ "$MODE" == "real" ]]; then ARM_COMMAND=action; else ARM_COMMAND=topic; fi
fi
ARM_BRIDGE_PID=""
if [[ "$ARM_COMMAND" == "action" ]]; then
    echo "=== [6b/8] Starting arm action bridge ==="
    ARM_BRIDGE="$SCRIPT_DIR/arm_action_bridge.py"
    if [[ -f "$ARM_BRIDGE" ]]; then
        python3 "$ARM_BRIDGE" &
        ARM_BRIDGE_PID=$!
        echo "  Arm action bridge PID: $ARM_BRIDGE_PID"
    else
        echo "  WARNING: arm_action_bridge.py not found at $ARM_BRIDGE — arm commands will be dropped"
    fi
else
    echo "=== [6b/8] Arm command: topic (直接发 /right_arm_controller/joint_trajectory) ==="
fi

# =============================================================================
# Step 6.5: RViz 场景标记 (桌子 / 纸板 / 方块)
# =============================================================================
# mock 后端没有物理，这几块只是可视化：让 RViz 里的机器人和目标场景对得上。
if [[ "$RVIZ" == "true" ]]; then
    SCENE_MARKERS="$SCRIPT_DIR/r1_scene_markers.py"
    if [[ -f "$SCENE_MARKERS" ]]; then
        python3 "$SCENE_MARKERS" &
        MARKER_PID=$!
        echo "  Scene markers PID: $MARKER_PID (topic /r1_scene_markers)"
    else
        echo "  WARNING: r1_scene_markers.py not found — RViz 里不会显示场景"
    fi
fi

# =============================================================================
# Step 7: 等待 rosbridge 就绪
# =============================================================================
echo "=== [7/8] Waiting for rosbridge on port $ROSBRIDGE_PORT ==="
for i in $(seq 1 30); do
    if nc -z localhost "$ROSBRIDGE_PORT" 2>/dev/null; then
        echo "  rosbridge ready (attempt $i)"
        break
    fi
    if [[ $i -eq 30 ]]; then
        echo "ERROR: rosbridge did not start within 30s" >&2
        exit 1
    fi
    sleep 1
done

# =============================================================================
# Step 7: 运行 inspect-robots eval
# =============================================================================
if $SKIP_EVAL; then
    echo "=== [8/8] --skip-eval: 机器人栈运行中, Ctrl+C 退出 ==="
    echo "  rosbridge: ws://localhost:$ROSBRIDGE_PORT"
    echo "  可手动运行: $VENV_PYTHON scripts/r1/r1_pick_place.py --mode $MODE --arm-command $ARM_COMMAND"
    wait $LAUNCH_PID
else
    echo "=== [8/8] Running inspect-robots pick_place eval ==="
    POLICY="${INSPECT_POLICY:-agent}"
    ACTION_MODE="${INSPECT_ACTION_MODE:-joint_pos}"
    SHM_CAMERAS_ARGS=()
    if [ -n "${INSPECT_SHM_CAMERAS:-}" ]; then
        SHM_CAMERAS_ARGS=(--shm-cameras "$INSPECT_SHM_CAMERAS")
    fi
    "$VENV_PYTHON" "$PROJECT_DIR/scripts/r1/r1_pick_place.py" \
        --mode "$MODE" \
        --policy "$POLICY" \
        --action-mode "$ACTION_MODE" \
        --arm-command "$ARM_COMMAND" \
        --port "$ROSBRIDGE_PORT" \
        "${SHM_CAMERAS_ARGS[@]}" \
        $INSPECT_EXTRA
    echo "=== eval 结束 ==="
fi