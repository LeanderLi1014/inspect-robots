#!/usr/bin/env bash
# =============================================================================
# r1_isaac_ros.sh — Isaac Sim 物理后端 + 真实 ROS 2 服务 + LLM 夹取 eval
#
# 与 --sim-backend isaac 的区别: isaac 模式是纯 Python 闭环 (不经过 ROS);
# 本模式让 Isaac 假装成 r1 控制器, 完整走 ROS 2 服务:
#
#   Isaac 进程  run_r1_ros_bridge.py   物理/相机; TCP :9550 JSON 命令+遥测;
#                                      AITUIMG2 -> /dev/shm/aitu_camera_isaac_*
#   ROS 节点    isaac_sim_bridge.py    TCP <-> /joint_states_combined,
#                                      /inspect/joint_states,
#                                      /right_arm_controller/joint_trajectory,
#                                      /inspect/gripper; 写 oracle 状态 JSON
#   ROS 节点    move_group (r1_motion 配置) /compute_ik /compute_fk (eef_abs 动作),
#               robot_description 用 USD 资产生成的精确运动学 URDF (gen_isaac_urdf.py)
#   ROS 节点    rosbridge_server       ws://localhost:9090 (RosEmbodiment 入口)
#   eval        r1_pick_place.py       --action-mode eef_abs --policy agent
#                                      --grader isaac-status
#
# 录像: 栈就绪后用 shm_camera_recorder.py 把 right_rgb/breast_rgb 两路 shm
#       相机帧录成 mp4 (logs/r1_isaac_ros/video/<时间戳>/), --no-record 关闭。
#
# 用法:
#   ./scripts/r1/r1_isaac_ros.sh                 # headless + LLM 夹取
#   ./scripts/r1/r1_isaac_ros.sh --isaac-gui     # 显示 Isaac 窗口
#   ./scripts/r1/r1_isaac_ros.sh --skip-eval     # 只起栈, 手动调试
#
# 也可由 r1_bringup.sh --mode sim --sim-backend isaac-ros 调用。
# =============================================================================

set -eo pipefail

# --- 默认配置 ---------------------------------------------------------------
ISAAC_GUI=false
SKIP_EVAL=false
RECORD=true
RECORD_FPS="${R1_ISAAC_RECORD_FPS:-10}"
RECORD_DIR="${R1_ISAAC_RECORD_DIR:-}"
ISAAC_PORT="${R1_ISAAC_PORT:-9550}"
ROSBRIDGE_PORT="${ROSBRIDGE_PORT:-9090}"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
ISAAC_PYTHON="${R1_ISAAC_PYTHON:-/media/li/1/isaac6_env/bin/python}"
ISAAC_DEVICE="${R1_ISAAC_DEVICE:-cuda:0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
VENV_PYTHON="$PROJECT_DIR/.venv/bin/python"
[[ -x "$VENV_PYTHON" ]] || VENV_PYTHON="python3"

if [[ -z "${R1_BASELINE:-}" ]]; then
    for cand in /home/aitu/r1_baseline "$PROJECT_DIR"/../r1_baseline*; do
        if [[ -d "$cand/install" ]]; then
            R1_BASELINE="$cand"
            break
        fi
    done
fi
R1_BASELINE="${R1_BASELINE:-/home/aitu/r1_baseline}"

RUNNER="$PROJECT_DIR/plugins/inspect-robots-isaacsim/scripts/run_r1_ros_bridge.py"
SIM_BRIDGE="$SCRIPT_DIR/isaac_sim_bridge.py"
GEN_URDF="$SCRIPT_DIR/gen_isaac_urdf.py"
RECORDER="$SCRIPT_DIR/shm_camera_recorder.py"
ISAAC_URDF="$PROJECT_DIR/logs/r1_isaac_ros/r1_isaac_kinematic.urdf"
STATUS_FILE="${R1_ISAAC_STATUS_FILE:-$PROJECT_DIR/logs/r1_isaac_ros/isaac_status.json}"
ISAAC_LOG="$PROJECT_DIR/logs/r1_isaac_ros/isaac.log"
RECORD_LOG="$PROJECT_DIR/logs/r1_isaac_ros/record.log"
SHM_IDS=(isaac_right isaac_breast)
SHM_CAMERAS_SPEC="right_rgb:isaac_right:640x480,breast_rgb:isaac_breast:640x480"

# --- 帮助 -------------------------------------------------------------------
usage() {
    cat <<'EOF'
用法: r1_isaac_ros.sh [选项]

  Isaac Sim 物理后端 + 真实 ROS 2 服务 (MoveIt IK / rosbridge) + LLM 夹取。

选项:
  --isaac-gui            显示 Isaac 窗口 (默认 headless)
  --skip-eval            只启动整套栈, 不运行 eval
  --port N               rosbridge 端口, 默认 9090
  --isaac-port N         Isaac TCP 端口, 默认 9550
  --r1-baseline PATH     r1_baseline 项目路径
  --no-record            关闭两路 shm 相机录像 (默认开启)
  --record-fps N         录像帧率, 默认 10
  --record-dir PATH      录像输出目录, 默认 logs/r1_isaac_ros/video/<时间戳>
  -h|--help              显示本帮助

环境变量:
  R1_ISAAC_PYTHON        装有 isaaclab 的 python, 默认 /media/li/1/isaac6_env/bin/python
  R1_ISAAC_DEVICE        Isaac 设备, 默认 cuda:0
  R1_ISAAC_STATUS_FILE   oracle 遥测 JSON, 默认 logs/r1_isaac_ros/isaac_status.json
  R1_ISAAC_RECORD_FPS    录像帧率 (同 --record-fps)
  R1_ISAAC_RECORD_DIR    录像目录 (同 --record-dir)
  INSPECT_POLICY         inspect-robots policy, 默认 agent
  INSPECT_MODEL          LLM 模型, 默认 deepseek/deepseek-flash
  INSPECT_EFFORT         LLM 推理强度, 默认 low
  INSPECT_MAX_LLM_CALLS  模型调用预算, 默认 50
  INSPECT_EXTRA          传给 eval 的额外参数
EOF
    exit 0
}

# --- 解析参数 ---------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --isaac-gui)    ISAAC_GUI=true; shift ;;
        --skip-eval)    SKIP_EVAL=true; shift ;;
        --port)         ROSBRIDGE_PORT="$2"; shift 2 ;;
        --isaac-port)   ISAAC_PORT="$2"; shift 2 ;;
        --r1-baseline)  R1_BASELINE="$2"; shift 2 ;;
        --no-record)    RECORD=false; shift ;;
        --record-fps)   RECORD_FPS="$2"; shift 2 ;;
        --record-dir)   RECORD_DIR="$2"; shift 2 ;;
        -h|--help)      usage ;;
        *) echo "未知参数: $1"; usage ;;
    esac
done

# --- 前置检查 ---------------------------------------------------------------
if [[ ! -x "$ISAAC_PYTHON" ]]; then
    echo "ERROR: Isaac python 不可执行: $ISAAC_PYTHON" >&2
    echo "  设置 R1_ISAAC_PYTHON=<装有 isaaclab 的 python>" >&2
    exit 1
fi
[[ -f "$RUNNER" ]] || { echo "ERROR: 找不到 $RUNNER" >&2; exit 1; }
[[ -f "$SIM_BRIDGE" ]] || { echo "ERROR: 找不到 $SIM_BRIDGE" >&2; exit 1; }

for port in "$ISAAC_PORT" "$ROSBRIDGE_PORT"; do
    if nc -z 127.0.0.1 "$port" 2>/dev/null; then
        echo "ERROR: 端口 $port 已被占用 (可能是上次残留进程)" >&2
        echo "  查看: ss -ltnp | grep :$port" >&2
        exit 1
    fi
done

# =============================================================================
# Step 1: 环境 — ROS / 域 / RMW / r1_baseline / .env
# =============================================================================
echo "=== [1/7] 环境准备 ==="
ROS_SETUP="/opt/ros/$ROS_DISTRO/setup.bash"
if [[ ! -f "$ROS_SETUP" ]]; then
    echo "ERROR: 未找到 $ROS_SETUP" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$ROS_SETUP"
# 防止 anaconda 的 python 覆盖系统 python (rclpy 在系统 python)
CLEAN_PATH="$(echo "$PATH" | tr ':' '\n' | grep -vi anaconda | paste -sd:)"
if [[ "$CLEAN_PATH" != "$PATH" ]]; then
    export PATH="$CLEAN_PATH"
    echo "  (已从 PATH 移除 anaconda)"
fi

# 录像用系统 ffmpeg (6.x 带 libx264); anaconda 自带的可能没有
if [[ -x /usr/bin/ffmpeg ]]; then
    FFMPEG_BIN=/usr/bin/ffmpeg
else
    FFMPEG_BIN="$(command -v ffmpeg 2>/dev/null || true)"
fi
if $RECORD; then
    if [[ ! -f "$RECORDER" ]]; then
        echo "  WARN: 找不到 $RECORDER, 关闭录像"
        RECORD=false
    elif [[ ! -x "$FFMPEG_BIN" ]]; then
        echo "  WARN: 未找到可用 ffmpeg, 关闭录像"
        RECORD=false
    else
        echo "  相机录像: $FFMPEG_BIN (fps=$RECORD_FPS)"
    fi
fi

R1_SETUP="$R1_BASELINE/install/setup.bash"
if [[ ! -f "$R1_SETUP" ]]; then
    echo "ERROR: r1_baseline 未编译 — 缺少 $R1_SETUP" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$R1_SETUP"
if ! ros2 pkg prefix r1_motion >/dev/null 2>&1; then
    echo "ERROR: ROS 环境中找不到 r1_motion (move_group 依赖)" >&2
    exit 1
fi

export ROS_DOMAIN_ID="${R1_ISAAC_ROS_DOMAIN:-181}"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
echo "  ROS_DOMAIN_ID=$ROS_DOMAIN_ID, RMW=$RMW_IMPLEMENTATION"
echo "  r1_baseline: $R1_BASELINE"

if [[ -f "$PROJECT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    . "$PROJECT_DIR/.env"
    set +a
    echo "  已加载 .env (LLM API key)"
fi

mkdir -p "$(dirname "$STATUS_FILE")" "$(dirname "$ISAAC_LOG")"
rm -f "$STATUS_FILE" "$STATUS_FILE.tmp"
# 上次残留的本模式相机文件 (writer 会截断, 这里先清掉避免读到旧帧)
rm -f /dev/shm/aitu_camera_isaac_right /dev/shm/aitu_camera_isaac_breast

# --- 清理 -------------------------------------------------------------------
cleanup() {
    trap - EXIT INT TERM
    echo ""
    echo "=== 清理中... ==="
    # 每个后台进程都用 setsid 独立成组: ros2 run/launch 被 kill 后子进程会残留,
    # 所以按进程组 (-PID) 终止。录像器最先停, 让 ffmpeg 写完 mp4 尾。
    for pid in ${RECORDER_PID:-} ${SIM_BRIDGE_PID:-} ${ROSBRIDGE_PID:-} \
        ${MOVE_GROUP_PID:-} ${RSP_PID:-} ${ISAAC_PID:-}; do
        [[ -n "$pid" ]] || continue
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    # Isaac 的 Kit 接管 SIGINT/SIGTERM, Python finally 不保证执行, 这里兜底清 shm
    rm -f /dev/shm/aitu_camera_isaac_right /dev/shm/aitu_camera_isaac_breast
    if [[ -n "${RECORDER_PID:-}" && -n "${RECORD_DIR:-}" ]]; then
        echo "  录像已保存:"
        ls -lh "${RECORD_DIR}"/*.mp4 2>/dev/null | awk '{print "    " $9 " (" $5 ")"}' \
            || echo "    (无 mp4 输出, 见 $RECORD_LOG)"
    fi
    echo "=== 已停止 ==="
}
trap cleanup EXIT INT TERM

# =============================================================================
# Step 2: 启动 Isaac 物理后端 (后台)
# =============================================================================
echo "=== [2/7] 启动 Isaac 后端 (port $ISAAC_PORT, device $ISAAC_DEVICE) ==="
ISAAC_FLAGS=()
if ! $ISAAC_GUI; then
    ISAAC_FLAGS+=(--headless)
fi
setsid "$ISAAC_PYTHON" "$RUNNER" "${ISAAC_FLAGS[@]}" \
    --device "$ISAAC_DEVICE" --port "$ISAAC_PORT" >"$ISAAC_LOG" 2>&1 &
ISAAC_PID=$!
echo "  Isaac PID: $ISAAC_PID (日志: $ISAAC_LOG)"

# =============================================================================
# Step 3: 启动 robot_state_publisher + move_group
# =============================================================================
# cuff URDF 与 Isaac USD 资产的关节平移不一致, MoveIt 必须用从资产导出的
# 运动学模型 (两级 FK 已在 Isaac 世界位姿上验证到 0.00 mm / 0.0008 deg)。
echo "=== [3/7] 启动 robot_state_publisher + move_group (Isaac 精确 URDF) ==="
[[ -f "$GEN_URDF" ]] || { echo "ERROR: 找不到 $GEN_URDF" >&2; exit 1; }
"$VENV_PYTHON" "$GEN_URDF" --out "$ISAAC_URDF"
ROBOT_DESC="$(cat "$ISAAC_URDF")"
setsid ros2 run robot_state_publisher robot_state_publisher \
    --ros-args -p robot_description:="$ROBOT_DESC" \
    -r joint_states:=/joint_states_combined \
    -r /joint_states:=/joint_states_combined &
RSP_PID=$!
echo "  robot_state_publisher PID: $RSP_PID"

# 与 r1_motion 的 move_group.launch.py 相同配置, 只是 robot_description 换成本地 URDF。
setsid ros2 launch "$SCRIPT_DIR/isaac_move_group.launch.py" &
MOVE_GROUP_PID=$!
echo "  move_group PID: $MOVE_GROUP_PID"

# =============================================================================
# Step 4: 启动 rosbridge
# =============================================================================
echo "=== [4/7] 启动 rosbridge (port $ROSBRIDGE_PORT) ==="
# 首次服务调用的类型内省在 CycloneDDS 下可能超过默认 5s。
setsid ros2 run rosbridge_server rosbridge_websocket \
    --ros-args -p "port:=$ROSBRIDGE_PORT" -p default_call_service_timeout:=30.0 &
ROSBRIDGE_PID=$!
echo "  rosbridge PID: $ROSBRIDGE_PID"

# =============================================================================
# Step 5: 启动 ROS<->Isaac 桥接节点
# =============================================================================
echo "=== [5/7] 启动 isaac_sim_bridge.py ==="
setsid python3 "$SIM_BRIDGE" \
    --isaac-port "$ISAAC_PORT" \
    --status-file "$STATUS_FILE" &
SIM_BRIDGE_PID=$!
echo "  sim bridge PID: $SIM_BRIDGE_PID (oracle: $STATUS_FILE)"

# =============================================================================
# Step 6: 等待全链路就绪
# =============================================================================
echo "=== [6/7] 等待 Isaac 启动 / shm 相机 / oracle 遥测 / MoveIt IK ==="

status_fresh() {
    python3 - "$STATUS_FILE" <<'PY'
import json, sys
try:
    status = json.load(open(sys.argv[1]))
    age = float(status["age_s"])
    block = status.get("block")
except (OSError, ValueError, KeyError, TypeError):
    sys.exit(1)
sys.exit(0 if age < 2.0 and block is not None else 1)
PY
}

isaac_ready=false
for i in $(seq 1 240); do
    if ! kill -0 "$ISAAC_PID" 2>/dev/null; then
        echo "ERROR: Isaac 进程已退出, 日志末尾:" >&2
        tail -n 30 "$ISAAC_LOG" >&2
        exit 1
    fi
    if nc -z 127.0.0.1 "$ISAAC_PORT" 2>/dev/null \
        && [[ -f /dev/shm/aitu_camera_${SHM_IDS[0]} && -f /dev/shm/aitu_camera_${SHM_IDS[1]} ]] \
        && status_fresh; then
        isaac_ready=true
        echo "  Isaac 就绪 (第 ${i}s): TCP+shm+遥测均正常"
        break
    fi
    sleep 1
done
if ! $isaac_ready; then
    echo "ERROR: Isaac 在 240s 内未就绪, 日志末尾:" >&2
    tail -n 30 "$ISAAC_LOG" >&2
    exit 1
fi

ik_ready=false
for i in $(seq 1 60); do
    SERVICE_LIST="$(ros2 service list 2>/dev/null || true)"
    if grep -qx "/compute_ik" <<<"$SERVICE_LIST"; then
        ik_ready=true
        echo "  MoveIt /compute_ik 就绪 (第 ${i}s)"
        break
    fi
    sleep 1
done
if ! $ik_ready; then
    echo "ERROR: move_group 未提供 /compute_ik — 检查 r1_motion 编译与日志" >&2
    exit 1
fi

for i in $(seq 1 30); do
    if nc -z 127.0.0.1 "$ROSBRIDGE_PORT" 2>/dev/null; then
        echo "  rosbridge 就绪 (第 ${i}s)"
        break
    fi
    if [[ $i -eq 30 ]]; then
        echo "ERROR: rosbridge 未在 30s 内启动" >&2
        exit 1
    fi
    sleep 1
done

# --- 相机录像 (两路 shm 帧 -> mp4, cleanup 时收尾) --------------------------
RECORDER_PID=""
if $RECORD; then
    if [[ -z "$RECORD_DIR" ]]; then
        RECORD_DIR="$PROJECT_DIR/logs/r1_isaac_ros/video/$(date +%Y%m%d_%H%M%S)"
    fi
    mkdir -p "$RECORD_DIR"
    setsid "$VENV_PYTHON" "$RECORDER" \
        --cameras "$SHM_CAMERAS_SPEC" \
        --out-dir "$RECORD_DIR" \
        --fps "$RECORD_FPS" \
        --ffmpeg "$FFMPEG_BIN" >"$RECORD_LOG" 2>&1 &
    RECORDER_PID=$!
    echo "  相机录像 -> $RECORD_DIR (PID $RECORDER_PID)"
fi

# =============================================================================
# Step 7: 运行 inspect-robots eval (eef_abs + LLM, isaac-status 评分)
# =============================================================================
if $SKIP_EVAL; then
    echo "=== [7/7] --skip-eval: 全套栈运行中, Ctrl+C 退出 ==="
    echo "  rosbridge: ws://localhost:$ROSBRIDGE_PORT"
    echo "  手动运行: $VENV_PYTHON scripts/r1/r1_pick_place.py --mode sim \\"
    echo "    --action-mode eef_abs --policy agent --grader isaac-status \\"
    echo "    --isaac-status-file $STATUS_FILE --shm-cameras $SHM_CAMERAS_SPEC"
    wait "$MOVE_GROUP_PID"
else
    POLICY="${INSPECT_POLICY:-agent}"
    echo "=== [7/7] 运行 LLM 夹取 eval (policy=$POLICY) ==="
    EVAL_ARGS=(
        --mode sim
        --action-mode eef_abs
        --arm-command topic
        --policy "$POLICY"
        --task pick_place_joint
        --grader isaac-status
        --isaac-status-file "$STATUS_FILE"
        --port "$ROSBRIDGE_PORT"
        --shm-cameras "$SHM_CAMERAS_SPEC"
        --model "${INSPECT_MODEL:-deepseek/deepseek-flash}"
        --effort "${INSPECT_EFFORT:-low}"
        --max-llm-calls "${INSPECT_MAX_LLM_CALLS:-50}"
    )
    # shellcheck disable=SC2086
    "$VENV_PYTHON" "$PROJECT_DIR/scripts/r1/r1_pick_place.py" \
        "${EVAL_ARGS[@]}" \
        $INSPECT_EXTRA
    echo ""
    echo "=== Isaac oracle 最终状态 ($STATUS_FILE) ==="
    if [[ -f "$STATUS_FILE" ]]; then
        python3 -m json.tool "$STATUS_FILE" || true
    else
        echo "  (无状态文件)"
    fi
fi
