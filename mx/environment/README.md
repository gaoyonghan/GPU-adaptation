# C500 Docker 镜像

本地标签见[镜像清单](images.csv)。在已装好沐曦驱动的主机上用 `sudo -n docker image ls` 核对标签。其他主机需要从镜像维护方获得对应镜像归档并用 `docker load -i 文件.tar` 导入。逐模型 Python 路径见对应负责人环境清单。

各镜像子目录中的 `e*.txt` 是在对应容器内采集的安装包快照。使用表中镜像 ID 核对标签指向。
