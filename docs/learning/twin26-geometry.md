# Twin26 3D 系列试采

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
