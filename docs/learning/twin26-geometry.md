# Twin26 3D 系列试采

## 2026-12-17 更新

正式入口为 `python -B scripts/bench.py collect`。D01 和 D02 已更新任务版本，请使用新的输出目录。试采位于 tx8 的 `$S/twin26-sensors/geometry-dec17-r2/pilot`，没有改写先前归档。

- D01 固定从下到上为红、黄、蓝。50 个布局保留各自的初始位姿和种子。每个布局采一条示范。布局 0 和 4 各 375 帧，最终水平偏差分别为 1.32 和 1.52 mm。D03 上下层与 D04 左右侧仍按组采集。后续全套 D01–D08 每轮共 10 条轨迹。
- D02 保留原控制器、杯体质量和穿柄判据，只调整目标挂杆接触，采用六维接触和 5 mm 等效滚动摩擦长度。该数值为仿真调参结果，尚无实物测量。用原始杯体姿态计算的摆动范围保存在 `raw/D02*/score.json` 的 `results[0].swing`。下表使用开始松手 1 秒后至轨迹结束的峰峰值，取样频率为 30 Hz。

| 挂杆高度 | 布局 | 倾角范围 | X 方向位置范围 |
|---|---|---:|---:|
| 255 mm | 0 | 0.72° | 1.20 mm |
| 260 mm | 35 | 0.40° | 0.72 mm |
| 265 mm | 70 | 0.51° | 0.85 mm |

三个高度各通过一次完整试采。255 mm 原版同布局为 38.80° 和 60.98 mm。原版与新版布局 0 的两路 RGB 在第 546–644 帧内各自保持相同，深度仍有变化。渲染刷新问题未解决。以上五条新轨迹均已回读并逐点核对投影。

D03 独立比较了现有统一机位、仓库的 `lab_real2sim` 标定机位和团队原有的 D03 正面机位，三者均配腕部相机。统一机位在采集时通过 `harness_io.resolve_task_camera_with_up` 覆盖任务机位。标定机位上层插书时书心始终在画面之外。团队正面机位的相机位置为 (0.45, 0.84, 0.43) m，注视 (0.422, 0.055, 0.273) m，视场角 59°。这次仅比较，未修改 D03 默认采集配置。

### D05、D07、D08 完整视觉资产

当前采集入口已接入团队 review3d 的视觉网格、材质与贴图。D05 使用团队导出的手指局部变换、玫瑰顶点颜色和花瓶的颜色及法线贴图。D07 使用镜框、镜腿、盒盖和内衬。D08 使用带孔挂板、双钩、画芯、木纹与支架。D06 保持原生 USD 渲染。

每帧复算原有物理轨迹，按动作前位姿放置视觉模型。场景与腕部在 EGL 下使用同一套光照、单采样的 RGB 和深度缓冲。桌面使用原有实验室毛毡高度场，按深度测试合成。团队网页仅用于导出资产和检查外观，正式采集无需浏览器。光照与像素采样和网页有差异。腕部仍是虚拟机位。

tx8 的 `$S/twin26-sensors/geometry-dec17-visuals/pilot` 保存了布局 0、1 的完整试采。三项分别为每条 555、1,858、405 帧。6 条全部通过原任务判据与 HDF5 回读，物理回放最大关节偏差为 0。布局 0 相对首轮的动作、状态、时间、相机内外参逐数组相同。11,542,528 个点逐点复算了位置和颜色，坐标最大单轴误差低于 1.29 × 10⁻⁷ m。结果仅用于确认采集与回读。

视觉资产与物理输入分开锁定。源文件放在 `$REPORT/Twin26-visuals`，通过 `configs/twin26/visuals.lock.json` 校验。若从团队原始文件重建，使用包含 Python Playwright 和 Chromium 的本地环境，Chrome 路径可通过 `--chrome` 指定。浏览器、图像解码或压缩实现变化可能影响字节校验值。已备好的三份文件可直接用于准备任务目录。

```bash
# 仅在需要重建原始视觉包时执行
python scripts/twin26_native/geometry/export_visuals.py --report "$REPORT"
# 在能读取上述目录的机器上准备任务包，部署至 tx8 的 $S/tasks
python -B scripts/prepare_twin26.py --report "$REPORT" --root "$TASK_ROOT" --group geometry
```

tx8 已部署到 `$S/tasks/geometry/visuals`，三项均默认启用。资产缺失或哈希不匹配时采集失败，不回退到碰撞体。新归档中的 `render.fidelity` 为 `review3d_mesh_materials_v1`。回放凭据记录资产、着色器、代码和相机输入的哈希，HDF5 另存凭据哈希。原有碰撞体采集目录不能用于新版续采。仅重绘已验收的旧轨迹时，可用 `scripts/reproject_twin26.py` 指定原目录和独立的新目录。

```bash
source /home/tione/notebook/tx8/sim/activate.sh
base=$(mktemp -d "$S/twin26-sensors/visuals-XXXXXX")
for id in D05 D07 D08
do
    python -B scripts/bench.py collect "$id" --case 0 --out-dir "$base"
done
python -B scripts/verify_twin26_projection.py "$base" --scope all --output "$base-points.json"
SENSETWIN_VISUAL_INSPECT="$base" python -B -m pytest -q tests/twin26/test_geometry_visuals.py
```

### 当前八项的试采范围

按各任务当前版本复查 tx8 已有试采，D01、D02 使用 `geometry-dec17-r2/pilot`，D03、D04、D06 使用 `geometry-only`，D05、D07、D08 使用 `geometry-dec17-visuals/pilot`。8 个任务共 16 条轨迹，11,987 帧，均通过对应专家验收及回读。逐点复算 24,549,376 个点的坐标和颜色，最大单轴误差小于 2.35 × 10⁻⁷ m。投影检查只验证点与源像素、相机标定的对应关系。关键物体是否可见需要单独检查。这批数据仍为试采，未纳入正式训练。

| 任务 | 已核对的轨迹数 | 扩采前需要关注的现象 |
|---|---:|---|
| D01 | 2 | 固定红黄蓝，尚未遍历全部布局。 |
| D02 | 3 | 布局 0 和 70 的第 546–644 帧各路 RGB 连续相同，深度仍有变化，需定位刷新原因。 |
| D03 | 2 | 上下层物理动作通过。当前固定相机受书架遮挡，正面机位仍仅用于对照。 |
| D04 | 2 | 左右目标均通过。右侧放置最后 30 帧中有 9 帧的融合点云未命中绿块附近，固定机位看不清柜内。 |
| D05 | 2 | 新视觉模型下，第 260–372 帧的花茎末端约 50 mm 范围内，候选点中位数均为 4，两个布局分别有 2 帧和 1 帧为零。 |
| D06 | 1 | 只核对了 plan000，仍应排除关节余量过小的 edge05。 |
| D07 | 2 | 两条原始轨迹各有 430 个控制步使用子步插值。HDF5 未单列 ramp 标记，精确复现应同时保留并读取原始状态包。 |
| D08 | 2 | 两个布局各 405 帧，融合点云分别仅 2 帧和 13 帧命中任一挂钩附近。第 240–307 帧三路深度均未命中。优先检查挂接阶段的视角和遮挡。 |

D04、D05 按物体局部包围盒外扩 2 mm 估算覆盖。D08 按挂板局部坐标下挂钩碰撞胶囊表面外扩 2 mm 估算。计数是覆盖诊断，不能作为精确分割或任务成功率。

## 首轮试采记录

2026-12-17 · tx8 · D01–D08 · 样例 0

打开 `current.html` 查看视频，点击“逐项复查”旋转该轨迹中点的点云。视频上排是场景和腕部 RGB，下排是对应轴向深度，右侧是当帧融合点云。无音轨。便携包仅含预览和复查记录，HDF5 位于 tx8 的 `$S/twin26-sensors/geometry-only/shards`。

| 任务 | 指定目标 | 机位 | 帧数 |
|---|---|---:|---:|
| D01 叠三色木块 | 自下而上红黄蓝、红蓝黄 | 2 | 375 + 375 |
| D02 挂拉花杯 | 杯挂上指定挂钩 | 2 | 645 |
| D03 书架插书 | 下层、上层 | 2 | 623 + 703 |
| D04 开柜放块 | 左侧、右侧，原控制器 | 2 | 930 + 930 |
| D05 白玫瑰插瓶 | 单枝 | 2 | 555 |
| D06 双臂合笔盖 | 黑笔 | 3 | 480 |
| D07 折眼镜入盒 | 折叠、入盒 | 3 | 1,858 |
| D08 挂画 | 双钩 | 3 | 405 |

8 项、11 条轨迹通过指定样例的任务判据和归档回读。7,879 帧共 16,136,192 个点逐点复算，坐标轴最大绝对误差小于 2.35 × 10⁻⁷ m。仅供检查采集与加载，不能据此估算成功率。未开放正式训练和真实任务闭环评测。

## 采集内容

- 按动作前时刻同步采集，30 Hz。每机位 RGB 为 224 × 224 × 3，轴向深度为 224 × 224，单位毫米，0 表示无效。保留有效掩码、相机内外参、时间和源像素。每帧融合 2,048 × 6 的 XYZ + RGB 点云。
- 单臂状态 8 维，双臂状态 14 维。单帧目标动作维度与状态一致，加载器取 8 步动作窗。保留原生状态和命令。
- 新归档标记 `geometry_only`，不生成光学触觉、差分图、夹爪力观测、声音、Mel 或触声事件特征。任务内部碰撞响应、控制反馈和验收证据保留。D08 原始求解器仍在状态文件旁记录接触诊断，相机回放只用其中的关节姿态检查一致性。
- D01、D02、D03、D04、D06 使用 Newton 原生相机。D05、D07、D08 从物理轨迹用 MuJoCo 复算相机，保留各自的外观差异和虚拟腕部视点。D06 原有边界样例限制仍有效。
- 3D 专项及跨系列计划只为 D 项安排支持几何或视觉输入的方法。依赖声音或触觉的方法暂停参加 D 项。其他系列保持各自协议。原有多模态试采留在独立目录供复查。

## 复现

在 tx8 的 SenseTwin 仓库执行以下命令。新建输出目录并保留成组任务的所有目标。中断后将 `base` 设为已有的新格式目录，在对应采集命令后添加 `--resume`。

```bash
set -e
source /home/tione/notebook/tx8/sim/activate.sh
unset SENSETWIN_D04_GRIP_PILOT
p="$S/twin26-sensors"
base=$(mktemp -d "$p/geometry-XXXXXX")
review="$base-review"
mkdir -p "$review/diagnostics"
for id in D01 D02 D03 D04 D05 D06 D07 D08
do
    python -B scripts/bench.py collect "$id" --case 0 --out-dir "$base"
done
python -B scripts/verify_twin26_projection.py "$base" --scope all --output "$review/diagnostics/all-points.json"
python -B scripts/inspect_twin26.py "$base" --output "$review" --deep --workers 4
python -B scripts/index_twin26_pilot.py "$review" --root "$p" --geometry-only
```

可选的声音、触觉检查程序会将此类归档单独列为 `geometry_only`，不计入触觉或声音样本。
