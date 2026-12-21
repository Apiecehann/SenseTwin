# SenseTwin Benchmark

D、T、A、O 共用一份训练、冻结编码器、输入时序、策略部署和回读代码。四轨的原生仿真器、物理成功判据和打分协议仍分别运行在各自的环境里。训练和仿真隔离，避免 Python 包同名冲突。

## 入口

在 tx8 的 /home/tione/notebook/tx8/twin26-runtime 下运行。Git 中同一套源码位于 runtime/twin26。使用 Bash 可兼容 Windows 检出文件缺少执行位的情况。

```bash
cd /home/tione/notebook/tx8/twin26-runtime
bash code/twin26 tasks
bash code/twin26 check
bash code/twin26 data --sha
bash code/twin26 parity D01 T01 A05 O02
bash code/twin26 train A05 --variants rgb main --mode smoke --root "$PWD/work/A05-new-smoke"
bash code/twin26 verify work/A05-new-smoke --allow-smoke
bash code/twin26 probe work/A05-new-smoke main --steps 4
```

未指定卡时，GPU 命令选择无计算进程且空余显存超过 45 GiB 的卡。可设置 DT_DEVICE 指定一张，启动时仍检查占用。默认只跑 8 步。只有明确给出 --mode train 才启动 100000 步。每次使用新输出目录。工具不自动启动全套实验。

## 数据与训练

- D01–D08、T01–T08、A01、A03–A05、O01–O05 各 100 条训练示范，合计 2,500 条。A02 已接入，封存前单列。训练和探测不读保留测试布局，不设验证集。
- 路径、分片 SHA-256、任务、示范身份、顺序、公开目标和观测相位共同约束读取。Audio 先用 reset，再用前一步返回的观测。其他轨使用动作前观测。所有窗口在当前示范内截断或补齐。
- rgb 包含状态、相机和适用的公开目标。main 结合 D 的 XYZ、T 的 AnyTouch 2、A 的双流 TCN，O 使用全部三种。mae 和 atst 仅替换相应分支，foundation 同时启用适用的替代分支。--history 60 或 120 控制音频历史。
- 冻结 DINOv2-S/14 逐时刻处理全部相机，保留 256 个图像块与 CLS。冻结触觉使用相邻四帧，传感器背景按各轨规则初始化。每组只提取一次所需特征的并集。--placement auto 在可以额外保留 22 GiB 显存时使用 GPU，否则使用 mmap 与锁页预取。可用 --placement mmap 强制指定。
- 全部训练时刻等概率采样。同组配置使用同一顺序。DP 观察两帧，预测八步、执行前四步，训练时域 16，30 Hz。状态和动作统计覆盖整个任务。训练配置、统计量和特征清单摘要同时写入 policy.pt 和 training.json。
- 所有配置的 EMA 检查点通过独立重载、有限值和动作检查后，才会移除本组 features 目录。保留少量原始观测 probe.pt、清单、回执和策略，重新启动子进程核对推理。只有 complete.json 写出后才视为完成。用 verify --sha256 加上独立记录的 complete.json 摘要复核。--metadata-only 只核对回执与文件。
- 清理前失败时保留现场。完整提取后可用原参数加 --resume 从已有缓存和检查点恢复。正式模式在第 500 步及后续每 2500 步记录断点。特征提取中断且无完整清单时换新目录。旧版训练脚本签发的证据须用原代码和权重对应版本核对。

## 在线接口与验收边界

通过 source code/activate.sh encoder 加载训练环境，用 deployment.load_policy(目录, expected_sha=可信权重摘要) 恢复策略。默认拒绝短训练权重。每局 reset，随后每个时刻先 observe_tick 再 act_step。T 传入 blank 标定，D03/D04 提供公开目标。probe 只做短时联调，使用原生子进程，不能替代完整测评。D 模拟器只接受保留测试布局，因此开发期用 parity 检查 D。正式测评应走各轨原生评测器及其检查点和协议审核。不能把冒烟轨迹或未经审核的结果计入正式成绩。

原生入口仍可通过独立 shell 内的 source code/activate.sh D、T01 至 T08、A、O primary 或 O reserve 选择。不同进程之间传递原始传感器观测与动作。既有 O03 传感器求解故障未在这轮修改，出现故障时须保留日志并单独记录，禁止用作有效策略分数。

## A02 持瓶开局

A02 采用 c5be991 的 A02-RoundHeld-3Goals-v1。瓶中初始 6 颗，公开目标为 1、2 或 3 颗，最多 5 轮、784 帧。音频环境和独立数据读取器在 work 下从锁定资产和两个补丁构建，使用系统 patch 命令和 SHA256 校验。原始 assets 未改写。

- bash code/twin26 tasks 显示封存状态。bash code/twin26 a02-preview 只读迁移时固定的 14 条训练样本，校验散列、目标、重置帧、数据加载、动作、传感器和六组离线与在线对照。不执行优化，不能出正式成绩。
- A02 数据根目录默认是运行包同级 a02-three-1221，可用 TWIN26_A02 指定原始封存根目录。历史回执包含绝对路径。新机器须保持相同的挂载路径。封存前 train A02 自动拒绝。完成原生 seal.py 后，统一入口检查 sealed.json、协议锁、训练分片、目标 34/33/33 和测试元数据 17/17/16，满足条件才纳入正式训练清单。正式训练读取时还要校验所有分片字节。未封存期间不使用第 26 题做优化。
- 通过 source code/activate.sh A02 使用原生 LiveAudioAdapter。非测试回放须显式传入记录的 target_count，禁止从训练种子取模。正式测试沿用受保护的官方入口。HDF5 和实时观测的 goal_onehot 为四位，第四位恒为零，策略使用三类。旧四类权重不兼容。
- 历史回执可用 verify --metadata-only 核对文件摘要。旧版本的在线重放仍需与回执匹配的原始源码。

## 部署与恢复

源码、assets、data、work 分离。原有 25 题训练数据位于 data/任务/三位分片号.h5。tx8 部署采用同盘硬链接，共享封存内容，不能原地改写分片。迁移时完整复制 data，按 assets/catalog.json 重算摘要。外部数据目录可用 TWIN26_DATA 指定。新增结果使用 TWIN26_WORK 或显式 --root。

本运行包沿用原生资产锁，未修改模型、相机、声音、传感器或打分阈值。将源码放到独立目录，用 Python 3.12 执行其中的 restore.py MEDIA DEST ANYTOUCH --data DATA。MEDIA 为原有私有恢复介质 /home/tione/stable/SenseTwin/restore/twin26-runtime-1221-r1，DEST 须不存在，ANYTOUCH 是单独保存的授权文件 checkpoint-4frames.pth。恢复后运行 check、data --sha 和 parity。恢复时请使用本运行包的源码。
