cd /media/li/1/inspect\_robots/inspect-robots
source .env        # 提供 DEEPSEEK\_API\_KEY
/media/li/1/isaac6\_env/bin/python plugins/inspect-robots-isaacsim/scripts/run\_visual\_llm.py --headless

***

cd /media/li/1/inspect\_robots/inspect-robots
source .env        # 提供 DEEPSEEK\_API\_KEY
/media/li/1/isaac6\_env/bin/python plugins/inspect-robots-isaacsim/scripts/run\_visual\_llm\_fixed.py --headless

***

cd /media/li/1/inspect\_robots/inspect-robots
source .env        # 提供 DEEPSEEK\_API\_KEY
/media/li/1/isaac6\_env/bin/python plugins/inspect-robots-isaacsim/scripts/view\_assets.py

***

cd /media/li/1/inspect\_robots/inspect-robots/plugins/inspect-robots-isaacsim
source /media/li/1/inspect\_robots/inspect-robots/.env
/media/li/1/isaac6\_env/bin/python scripts/run\_grasp\_mug.py

***

cd /media/li/1/inspect\_robots/inspect-robots/plugins/inspect-robots-isaacsim && source /media/li/1/inspect\_robots/inspect-robots/.env && /media/li/1/isaac6\_env/bin/python scripts/run\_general\_task.py --task pour

***

cd /media/li/1/inspect\_robots/inspect-robots/plugins/inspect-robots-isaacsim

source /media/li/1/inspect\_robots/inspect-robots/.env

/media/li/1/isaac6\_env/bin/python scripts/run\_general\_task.py \
--task pour \
\--video-out logs/pour\_yaw\_pitch\_run21.mp4 \
\--camera-video-out logs/pour\_yaw\_pitch\_cam21.mp4
