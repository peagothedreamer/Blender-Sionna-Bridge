# 1.0.0 验收记录 · 2026-12-14

## 阶段 1–4

检查了本机 Mitsuba Blender 0.5.0 的 io/exporter 和 convert/export/mesh.py、Sionna RT 2.1.0 的 scene.py、path_solvers、radio_materials/itu.py 以及 Dr.Jit 1.5.0 的 Python 接口与同步语义。没有修改原插件或引擎。Mitsuba 导出器会构造 shapegroup，Sionna 的 Scene._load_scene_objects 要求 mi.Mesh。当前插件展开实例，逐物体处理，按材质将顶点和面分开暂存到磁盘，写出合批 PLY。该选择降低文件数，重复实例仍消耗顶点空间。Dr.Jit 的 C++ 内核未做完整源码审计。

测试使用 Sionna RT 自带的 San Francisco 三角网格，4735 个 PLY、268041 个三角形。只分发脚本和数值结果。Blender 5.2.2 在 Windows 导出，远端 Ubuntu 24.04、Python 3.12、RTX 3090、驱动 580.142、Mitsuba 3.9.1、Dr.Jit 1.5.0、Sionna RT 2.1.0。原始场景按 Sionna 默认合并，插件已合并的文件用 merge_shapes=False。三种情况最终都是 3 个对象。

| 模式 | 三角形 | 加载中位数 s | 进程峰值 RSS 中位数 MiB | 单次 Blender 导出 s |
| --- | ---: | ---: | ---: | ---: |
| 原始 XML | 268041 | 1.659 | 504.3 | 已有模型 |
| 默认合批 | 268041 | 0.161 | 449.0 | 6.76 |
| 合批并简化 | 78801 | 0.156 | 441.5 | 12.49 |

取 dist/load_default.json 与 load_repeat.json 两轮各 3 次的合并中位数，轮内轮换顺序，每次新启进程，导入后同步 Dr.Jit，计时覆盖 load_scene 和同步。第一轮命令的两个任务参数顺序互换，落盘后按实际输入更正了标签，第二轮顺序正确。未清空系统文件缓存。RSS 含解释器和依赖，非 GPU 峰值显存。

默认合批在此场景的加载阶段约快 10.3 倍。导出、网络传输、启动和射线求解另计。仅一次仿真时未证明端到端更快。简化使二进制网格从 5,613,373 降至 2,010,994 字节，导出更慢。若几何未变化，可复用导出的 XML 和 PLY，在新的任务副本中只换 job.json 的站点参数。

## 阶段 5–6

- 通过 Blender 自带构建与校验，安装 ZIP 后重新启动独立 Blender 后台进程，与 Mitsuba Blender 共同注册。已测试严格材质检查、修改器、负缩放、分材质、单位比例、导出、SSH GPU、回传、路径曲线和示例重开。未以人工鼠标逐项验收 GUI。
- 10 m、3.5 GHz、最大深度 0，直达时延 33.356407 ns，增益 −63.329146 dB，符合自由空间解析式。将 RX 移到地面另一侧并关闭折射，得到零路径与空 CIR。见 dist/los 和 dist/blocked。
- 示范场景 2 TX × 2 RX，各 TX 4 阵元、各 RX 2 阵元，深度 2，采样 50000，种子 42。GPU 回传维度 [2,2,2,4,4]，有效路径共 15 条。另测远端 LLVM CPU 成功。示例仅表示多站链路，不含联合预编码或吞吐量实验。
- 城市配置为 3.5 GHz、每源 100000 样本、路径上限 10000、深度 2、种子 42、同样的阵列配置，四条链路均为高架合成站点。原始、合批、简化的路径数依次为 [4,3,1,2]、[3,3,2,2]、[3,3,1,2]。四条首径时延一致，合批相对原始最大增益差约 0.0423 dB。不能由此推断逐径等价、相位一致、所有城市有效或已实测校准。差异原因仍需隔离。dist/native.json、batch/、simplified/ 可复核。保留近共面简化默认关闭，内置演示主动启用。

## 复现

在项目根目录从 PowerShell 调用，命令中的 blender 替换成可执行文件路径。安装版测试须事先安装本项目 ZIP。公开版 1.0.1 调整了本机与 SSH 的默认配置，沿用 1.0.0 的几何和求解逻辑。使用 --ssh 会提交到已配置的远端。

```powershell
$env:SIONNA_SSH_HOST = 'rt-server'  # 换为自己的主机别名
blender --background --factory-startup --command extension build --source-dir sionna_bridge --output-dir dist
blender --background --factory-startup --command extension validate dist/sionna_bridge-1.0.1.zip
blender --background --factory-startup --python-exit-code 1 --python tests/e2e.py
blender --background --python-exit-code 1 --python tests/e2e.py -- --installed --ssh
$sf = python -c "import sionna.rt as rt; print(rt.scene.san_francisco)"
blender --background --factory-startup --python-exit-code 1 --python tests/city.py -- $sf --ssh
```

城市脚本专用于该数据集的无变换二进制三角 PLY。按 runs/city.json 顺序查看两个 solver.log 首行，得到合批及简化远端任务目录。将 tests/bench_load.py、tests/native.py 和 sionna_bridge/solver.py 放在同一远端项目目录，激活虚拟环境并设置 OptiX 库路径。运行 python bench_load.py BATCH SIMPLE 和 python native.py BATCH，其中两个参数为上述任务路径。native.py 用原始 XML 配合恢复世界坐标的站点求解。

## 阶段 7 及后续

calibrate.py 已通过合成偏移计算检查，无现场测量输入。尚需更大样本的逐径一致性、显存测量与本机兼容性验证。
