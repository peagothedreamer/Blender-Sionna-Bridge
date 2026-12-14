# Sionna Bridge 1.0.1

Blender 侧栏插件，把当前可见的 Mesh、站点和电磁属性导出为 Sionna RT 可读的 Mitsuba XML、二进制 PLY 和 JSON，调用独立进程求解，再把最强路径画回三维场景。插件使用 GPL-3.0-or-later，见 sionna_bridge/LICENSE.txt。验证环境为 Blender 5.2.2 LTS。公开版默认在本机运行。仅建模、检查和导出无需安装 Sionna RT。

## 两分钟试用

1. 下载 [插件 ZIP](dist/sionna_bridge-1.0.1.zip)。在 Blender 偏好设置 → 插件 → 从磁盘安装中选择这个 ZIP 并启用。
2. 在三维视图按 N，选 Sionna → 新建示例场景。仓库还附带 [双基站 MIMO 示例数据](dist/mimo)，用 tests/save_demo.py 可在 Blender 后台生成带 15 条预览路径的 RadioLab.blend。
3. 在物体模式点击“场景检查”。点“导出 XML”即可导出。仿真前请先配置下文的求解环境，选择“本机仿真”，或切换至 SSH 远端、填写主机别名和 GPU 编号后点“上传并仿真”。界面等待时可继续编辑，结果对应点击时的场景快照。导出和场景检查本身在主线程执行，大场景需要等待。
4. 完成后点“打开结果目录”或“显示最强路径”。每次显示会创建一个新曲线物体，移动站点后可先手动删除旧的 Sionna paths。预览对象已排除，不参与再导出。

## 建模

- 在 3D 游标处添加 TX、RX，也可把现有物体的用途改为站点或排除。站点取求值后的世界位置和旋转，前向为局部 +X。移动后请勿让 TX 与 RX 重合。至少需要一对站点和一块有效几何。
- 在物体的材质属性中切换材质槽。侧栏对当前材质设置 ITU 类型和厚度，设置作用于共享该材质的所有面，不改 Principled BSDF。自动识别 concrete、itu_glass 等英文名，未匹配的面使用默认材质和默认厚度，勾选严格检查可拒绝回退。采用 Sionna RT ITU 模型的适用频段。厚度以米计，开启折射时注意避免将厚墙的两个面误作两个实体层。
- 读取当前视图层的求值网格、修改器和实例，其他类型请先转换为网格。坐标保持 Blender 轴向，按场景单位比例换为米，负行列式变换翻转绕序。默认保持世界原点，远距离场景可选首个 TX 为原点。该操作无法恢复输入模型已有的浮点精度损失。
- 默认按 ITU 类型和厚度合批，剔除零面积三角形。近共面简化为可选项，示例开启。简化在网格局部空间执行，角度阈值 0.001 rad，保留材质边界。曲面、非均匀缩放、窄缝和弱路径研究请先关闭并做对照。不会自动修复非流形网格、重叠墙体或重复面。
- “场景检查”执行临时导出并删除临时结果。相对目录要求已保存 .blend，也可设置绝对目录。每次导出建立独立 rt_ 子目录。只有远端仿真会上传数据，包含求解脚本、场景 XML、PLY 和 job.json（含站点名称与坐标），不上传 .blend 和纹理。模型与结果保存在远端项目 jobs 下，路径见 solver.log。

## 求解环境

Blender 本身无需安装 Sionna。本机模式需指定装有 [依赖](requirements.txt) 的外部 Python。远端模式使用 OpenSSH 和非交互认证，可通过环境变量 SIONNA_SSH_HOST 预填主机别名。下文的 rt-server 是示例别名。以下命令在配置好 Python、uv 和对应驱动的 Linux 服务器执行。

```sh
mkdir -p ~/blender-sionna-bridge
cd ~/blender-sionna-bridge
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python sionna-rt==2.1.0 mitsuba==3.9.1 drjit==1.5.0
```

容器须能访问对应驱动的 libnvoptix 和 libnvidia-rtcore，可用项目 optix 目录提供。勾选 LLVM CPU 可在有 LLVM 的服务器上使用 CPU。测试环境中的 Windows 546.30 驱动无法编译该求解器的 OptiX 内核，另测的 LLVM 进程不稳定，遇到此问题建议使用 Linux SSH 后端。仅在兼容环境中使用“本机 Python”，指定安装 requirements.txt 依赖的解释器。请只对可信工程和已授权的服务器启动求解。

## 数据接口

- scene.xml 与 meshes/ 必须保持相对位置。用 Sionna RT 加载以注册 itu-radio-material。job.json 保存频点、阵列、TX/RX、坐标偏移、材料、网格计数、求解预算和种子。仅加载 XML 不会添加站点。
- cir.npz 包含复基带 a[RX, RX阵元, TX, TX阵元, 路径]、绝对时延 tau_s[RX, TX, 路径]、同形 valid 掩码及 rx、tx 名称。路径未按时延排序。当前为半波长间距、单行、垂直极化、各向同性、合成阵列和单个时间点。
- result.json 中 gain_db 取各阵元对的线性路径功率和再平均并转 dB。rx_dbm 加上配置的 TX 功率，表示非相干功率估计，不含波束赋形、接收合并、干扰和噪声。无路径时指标为 null。每链路仅预览最强五条，完整数据见 NPZ。提高采样或路径上限时注意显存。
- 单独重跑已导出的目录可用下列命令。为保留旧结果请先复制任务目录。示例中的 JOB 为含 job.json 的目录。

```sh
python sionna_bridge/solver.py JOB --ssh rt-server --gpu 0
python sionna_bridge/solver.py JOB --ssh rt-server --cpu
```

## 实测对接

准备同一场景、相同频点与发射功率定义下的 CSV，表头为 tx,rx,rx_dbm,split。站点名称需与结果完全匹配，每条链路一行，split 取 fit 或 test，使用互不重叠的链路。运行 python calibrate.py JOB/result.json measurements.csv。工具拟合一个公共功率偏移，在留出链路报告校准前后 MAE 和 RMSE。缺失链路会报错，不能将无覆盖样本直接当零功率。尚未提供实测，工具只经过合成输入检查。性能和复现步骤见 VALIDATION.md。
