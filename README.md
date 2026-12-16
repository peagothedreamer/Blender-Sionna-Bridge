# Sionna Bridge

Blender 无线信道仿真插件。将场景、收发站和材料参数导出为 Sionna RT 可以读取的 XML、PLY 和 JSON，在独立的本机或远端进程中求解。

**[下载 1.3.3 安装包](https://github.com/peagothedreamer/Blender-Sionna-Bridge/raw/refs/heads/main/dist/sionna_bridge-1.3.3.zip)**

## 安装

1. 下载 [插件 ZIP](dist/sionna_bridge-1.3.3.zip)，保持压缩格式。在 Blender 偏好设置中选择“从磁盘安装”，选中此 ZIP 并启用插件。最低版本为 Blender 4.3，已在 Blender 5.2.2 LTS 验证安装包。
2. 在三维视图中按 **N → Sionna**，添加 TX、RX，或为已有对象指定用途。配置电磁材料和厚度，检查场景单位并选择可写的输出目录。
3. 点击“场景检查”。仅检查或导出网格无需安装 Sionna RT。运行仿真需要下方的独立 Python 环境。

## 求解环境

在仓库根目录用外部 Python 安装[依赖](requirements.txt)。

```sh
python -m pip install -r requirements.txt
```

- **本机**　选择“本机 Python”，指定安装了上述依赖的解释器。CPU 模式还需可用的 LLVM 运行库。部分 Windows LLVM 配置可能在写出数据后异常退出，请检查进程状态，勿使用失败任务的结果。
- **远端**　配置非交互式 SSH 和 SCP，在 Linux 主机上将求解环境建在 `~/blender-sionna-bridge/.venv`，安装同一组依赖。填写 SSH 主机别名和 GPU 编号。点击远端求解按钮会上传网格、材料、站点坐标、任务配置和求解代码。请仅向可信主机提交有权使用的场景。
- **数据导出**　导出 MAT 需要 SciPy，导出 HDF5 需要 h5py。可以在本机导出面板中单独指定 Python。

## 使用

1. 设置载频、天线阵列、最大交互深度、每源采样量和路径上限。首次运行建议使用原生模式。将不参与传播的显示物体设为“排除”。如同一工程中还使用了其他射线追踪插件，应先排除其站点标记和路径网格。
2. 点击“本机仿真”或“上传并仿真”。在“多径与信道分析”中选择 TX 和 RX，查看传播路径，生成 CIR、PDP、CFR、角度功率谱和 MIMO 奇异值。重新打开工程后，选择任务根目录并点击“载入已有结果”。
3. 三维覆盖按离散接收点计算。接收功率按端口对平均、各径非相干功率求和，不含干扰和噪声。批量扫描支持载频、深度、采样量、随机种子与算法对照。
4. 使用网格简化时可按增益、时延和复信道误差筛选候选。稀疏候选、平面枚举依赖 Sionna RT 2.1.0，快速扫频还需要 CUDA。请查看结果中实际执行的算法、回退原因与候选容量。

每个任务独立保存。`job.json` 记录输入，`result.json` 记录链路指标，`cir.npz` 包含完整复系数、绝对时延和有效路径掩码。更改几何、材料、载频或阵列后需要重新求解。

## 从源码构建

```sh
blender --background --factory-startup --command extension build --source-dir sionna_bridge --output-dir dist
```

许可证为 [GPL-3.0-or-later](LICENSE)。
