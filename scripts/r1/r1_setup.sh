#!/usr/bin/env bash
# =============================================================================
# r1_setup.sh — R1 机器人环境初始化脚本
#
# 在目标机器（真机或开发机）上运行一次，安装依赖并编译 r1_baseline。
#
# 用法:
#   ./scripts/r1/r1_setup.sh             # 安装依赖 + 增量编译
#   ./scripts/r1/r1_setup.sh --clean     # 清空 build/install 后全新编译
#   ./scripts/r1/r1_setup.sh --no-deps   # 跳过 apt/rosdep，只编译
#
# 环境变量:
#   R1_BASELINE    r1_baseline 项目路径 (默认 /home/aitu/r1_baseline)
#   ROS_DISTRO     ROS 发行版 (默认 jazzy)
# =============================================================================

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 未显式指定时，自动探测：真机默认路径 /home/aitu/r1_baseline，或本仓库旁边
# 的 r1_baseline* 源码目录（例如 r1_baseline-feature-dingkou）。
if [[ -z "${R1_BASELINE:-}" ]]; then
    for cand in /home/aitu/r1_baseline "$SCRIPT_DIR"/../../../r1_baseline*; do
        if [[ -d "$cand/src" ]]; then
            R1_BASELINE="$cand"
            break
        fi
    done
fi

R1_BASELINE="${R1_BASELINE:-/home/aitu/r1_baseline}"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"

INSTALL_DEPS=1
CLEAN_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --no-deps) INSTALL_DEPS=0 ;;
        --clean)   CLEAN_BUILD=1 ;;
        *) echo "未知参数: $arg" >&2; exit 2 ;;
    esac
done

echo "============================================"
echo " R1 Inspect Robots 环境初始化"
echo "============================================"
echo " r1_baseline: $R1_BASELINE"
echo " ROS distro:  $ROS_DISTRO"
echo " 安装依赖:    $([[ $INSTALL_DEPS == 1 ]] && echo yes || echo no)"
echo " 全新编译:    $([[ $CLEAN_BUILD == 1 ]] && echo yes || echo no)"
echo ""

# ---- 0. 检查 ROS 2 ----
if [[ ! -f "/opt/ros/$ROS_DISTRO/setup.bash" ]]; then
    echo "ERROR: ROS $ROS_DISTRO 未安装在 /opt/ros/$ROS_DISTRO" >&2
    echo "  安装说明: https://docs.ros.org/en/$ROS_DISTRO/Installation.html" >&2
    exit 1
fi

if [[ ! -d "$R1_BASELINE/src" ]]; then
    echo "ERROR: 找不到 r1_baseline: $R1_BASELINE/src" >&2
    exit 1
fi

source "/opt/ros/$ROS_DISTRO/setup.bash"

# ---- 1. 安装系统依赖 ----
if [[ $INSTALL_DEPS == 1 ]]; then
    echo ">>> [1/5] 安装系统依赖 (需要 sudo 密码)..."
    # rosbridge_server: inspect-robots 的 websocket 通道
    # librealsense2 + behaviortree: r1_hardware / mqtt_client / r1_orchestration / r1_statusmachine
    # libcurl4-openssl-dev: r1_motion 链接依赖
    sudo apt-get update -qq
    sudo apt-get install -y \
        "ros-$ROS_DISTRO-rosbridge-server" \
        "ros-$ROS_DISTRO-librealsense2" \
        "ros-$ROS_DISTRO-behaviortree-cpp" \
        "ros-$ROS_DISTRO-behaviortree-cpp-v3" \
        libcurl4-openssl-dev \
        libmosquitto-dev \
        libserial-dev

    echo ""
    echo ">>> [2/5] 通过 rosdep 补齐其余依赖..."
    if command -v rosdep &>/dev/null; then
        ( cd "$R1_BASELINE" && rosdep install --from-paths src --ignore-src -r -y 2>&1 | grep -v "^$" ) || true
    else
        echo "  WARNING: rosdep 未安装，跳过。安装: sudo apt install python3-rosdep"
    fi
else
    echo ">>> [1-2/5] 已跳过依赖安装 (--no-deps)"
fi

# ---- 3. 编译 r1_baseline ----
echo ""
echo ">>> [3/5] 编译 r1_baseline..."

# 关键：在“无 anaconda”的干净环境里编译。
# anaconda 自带的 libcurl.so.4 导出的是无版本号符号，会让 r1_motion 报
# `undefined reference to curl_easy_init@CURL_OPENSSL_4`。
CLEAN_PATH="$(echo "$PATH" | tr ':' '\n' | grep -vi anaconda | paste -sd:)"
if [[ "$PATH" != "$CLEAN_PATH" ]]; then
    echo "  已从 PATH 中移除 anaconda 目录（避免 libcurl 符号冲突）"
fi

if [[ $CLEAN_BUILD == 1 ]]; then
    echo "  清空 build/ install/ ..."
    rm -rf "$R1_BASELINE/build" "$R1_BASELINE/install" "$R1_BASELINE/log"
fi

# 若之前在 anaconda 污染的环境里编译过，CMake 缓存会把 anaconda 的库路径烘焙进
# rpath，导致 libcurl / ncurses 等版本化符号链接失败。删除所有这类被污染的包缓存。
for cache in "$R1_BASELINE"/build/*/CMakeCache.txt; do
    [[ -f "$cache" ]] || continue
    if grep -qi anaconda "$cache"; then
        pkg="$(basename "$(dirname "$cache")")"
        echo "  清理被 anaconda 污染的缓存: $pkg"
        rm -rf "$R1_BASELINE/build/$pkg" "$R1_BASELINE/install/$pkg"
    fi
done

env -i \
    HOME="$HOME" \
    USER="${USER:-$(id -un)}" \
    ROS_DISTRO="$ROS_DISTRO" \
    PATH="$CLEAN_PATH" \
    LC_ALL="${LC_ALL:-C.UTF-8}" \
    bash -c 'source "/opt/ros/$ROS_DISTRO/setup.bash"; cd "$1"; colcon build --symlink-install --continue-on-error' _ "$R1_BASELINE"

# ---- 4. 验证关键包 ----
echo ""
echo ">>> [4/5] 验证编译结果..."
# 用彻底的干净环境（env -i）列包：仅 export PATH 不够，anaconda 还会通过
# PYTHONPATH 污染，导致 ros2 pkg list 只列出部分包（假 [MISSING]）。
PKG_LIST="$(env -i HOME="$HOME" USER="${USER:-$(id -un)}" ROS_DISTRO="$ROS_DISTRO" \
    PATH="$CLEAN_PATH" LC_ALL="${LC_ALL:-C.UTF-8}" \
    bash -c 'source "/opt/ros/$ROS_DISTRO/setup.bash"; source "$1/install/setup.bash"; ros2 pkg list' _ "$R1_BASELINE" 2>/dev/null)"

FAIL=0
check_pkg() {
    if grep -qx "$1" <<<"$PKG_LIST"; then
        echo "  [OK] $1"
    else
        echo "  [MISSING] $1"
        FAIL=1
    fi
}

# pick_place 流程必需的包
for p in r1_interfaces r1_motion r1_robot_description r1_robot_description_cuff; do
    check_pkg "$p"
done
# 夹爪驱动 + 完整站点（真机夹爪/相机/行为树会用到）
for p in r1_hardware r1_orchestration r1_statusmachine r1_bringup; do
    check_pkg "$p"
done

if [[ $FAIL == 1 ]]; then
    echo ""
    echo "  有包未编译成功。请检查 colcon 日志: $R1_BASELINE/log/latest_build/"
    echo "  常见原因：缺少系统依赖（见上方 apt 安装列表）或旧缓存污染（尝试 --clean）。"
fi

# ---- 5. 验证 inspect-robots ----
echo ""
echo ">>> [5/5] 验证 inspect-robots Python 依赖..."
cd "$SCRIPT_DIR/../.."

# inspect_robots 及其插件装在项目 venv（r1_pick_place.py 就用它跑），用它来校验。
VENV_PY="$PWD/.venv/bin/python"
[[ -x "$VENV_PY" ]] || VENV_PY="python3"

MISSING=""
for mod in inspect_robots inspect_robots_ros inspect_robots_tasks; do
    if "$VENV_PY" -c "import $mod" 2>/dev/null; then
        echo "  [OK] $mod"
    else
        echo "  [MISSING] $mod"
        MISSING="$MISSING $mod"
    fi
done
if "$VENV_PY" -c "import inspect_robots_agent" 2>/dev/null; then
    echo "  [OK] inspect_robots_agent"
else
    echo "  [OPTIONAL] inspect_robots_agent 未装（默认 policy=agent 需要，或用 --policy 指定别的）"
fi

if [[ -n "$MISSING" ]]; then
    echo ""
    echo "  安装缺失插件（editable 到项目 venv）:"
    echo "    uv pip install --python .venv/bin/python -e plugins/inspect-robots-ros -e plugins/inspect-robots-tasks"
fi

echo ""
echo "============================================"
echo " 初始化完成"
echo "============================================"
echo ""
echo " 启动仿真:"
echo "   R1_BASELINE=$R1_BASELINE ./scripts/r1/r1_bringup.sh --mode sim"
echo ""
echo " 启动真机:"
echo "   R1_BASELINE=$R1_BASELINE ./scripts/r1/r1_bringup.sh --mode real"
