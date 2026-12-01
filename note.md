cd /media/li/1/inspect_robots/inspect-robots
source .env        # 提供 DEEPSEEK_API_KEY
/media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/run_visual_llm.py --headless

----------------------------

cd /media/li/1/inspect_robots/inspect-robots
source .env        # 提供 DEEPSEEK_API_KEY
/media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/run_visual_llm_fixed.py --headless

----------------------------

cd /media/li/1/inspect_robots/inspect-robots
source .env        # 提供 DEEPSEEK_API_KEY
/media/li/1/isaac6_env/bin/python plugins/inspect-robots-isaacsim/scripts/view_assets.py


-----------------------------
cd /media/li/1/inspect_robots/inspect-robots/plugins/inspect-robots-isaacsim
source /media/li/1/inspect_robots/inspect-robots/.env
/media/li/1/isaac6_env/bin/python scripts/run_grasp_mug.py


----------------------------
cd /media/li/1/inspect_robots/inspect-robots/plugins/inspect-robots-isaacsim && source /media/li/1/inspect_robots/inspect-robots/.env && /media/li/1/isaac6_env/bin/python scripts/run_general_task.py --task pour

----------------------------

cd /media/li/1/inspect_robots/inspect-robots/plugins/inspect-robots-isaacsim

source /media/li/1/inspect_robots/inspect-robots/.env

/media/li/1/isaac6_env/bin/python scripts/run_general_task.py \
  --task pour \
  --video-out logs/pour_yaw_pitch_run11.mp4 \
  --camera-video-out logs/pour_yaw_pitch_cam11.mp4