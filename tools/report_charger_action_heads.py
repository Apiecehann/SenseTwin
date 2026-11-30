"""Write a portable closed-loop comparison of a candidate and baseline runs."""
import argparse
import html
import json
import os
from pathlib import Path
import shutil


def link_file(source, destination):
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(source)
    if destination.exists() and source.samefile(destination):
        return
    partial = destination.with_suffix(destination.suffix + '.part')
    try:
        os.link(source, partial)
    except OSError:
        shutil.copyfile(source, partial)
    partial.replace(destination)


def write_report(comparison, output):
    runs = json.loads(comparison.read_text())
    latest = Path(runs[-1]['evaluation']).parent
    output.mkdir(parents=True, exist_ok=True)
    link_file(comparison, output / 'physical-comparison.json')
    link_file(latest / 'training-loss.png', output / 'training-loss.png')
    link_file(Path(runs[-1]['evaluation']) / 'summary.json', output / 'online-summary.json')
    summary = []
    sections = []
    for run in runs:
        test = Path(run['evaluation'])
        online = json.loads((test / 'summary.json').read_text())
        label = test.parent.name if test.name == "test" else f"{test.parent.name}/{test.name}"
        name = html.escape(label)
        by_seed = {entry['seed']: entry for entry in online['results']}
        if set(by_seed) != {row['seed'] for row in run['results']}:
            raise ValueError(f"Physical scores and online layouts differ for {name}")
        n = len(run['results'])
        seats = sum(row['seating']['success'] for row in run['results'])
        legacy = sum(row['legacy']['success'] for row in run['results'])
        physical = str(sum(r['physical']['success'] for r in run['results'])) + f'/{n}' if 'physical' in run['results'][0] else '—'
        strict = f"{online['successes']}/{n}" if online.get('charger_success_by_seating') else '—'
        summary.append(f'<tr><td>{name}</td><td>{strict}</td><td>{physical}</td><td>{seats}/{n}</td><td>{legacy}/{n}</td></tr>')
        details = []
        for row in run['results']:
            seed = row['seed']
            asset = by_seed[seed]
            if 'charger_success_by_seating' in online:
                mode = 'seating' if online['charger_success_by_seating'] else 'legacy'
                if row[mode]['success'] != asset['success']:
                    raise ValueError(f"Online and replayed {mode} differ for {name} seed {seed}")
            links = []
            for view in ['scene', 'wrist']:
                stem = test.parent.name if test.name == 'test' else f'{test.parent.name}-{test.name}'
                dest = f'{stem}-{seed}-{view}.mp4'
                link_file(Path(asset['trajectory']) / f'model-{view}-overlay.mp4', output / dest)
                links.append(f'<a href="{html.escape(dest)}">{view}</a>')
            opening = row.get('first_open_near_socket')
            opening_height = f"{opening['height_above_goal_mm']:.2f}" if opening else '—'
            height = row.get('at_min_xy', {}).get('height_above_goal_mm')
            strict_case = str(int(asset['success'])) if online.get('charger_success_by_seating') else '—'
            settled = str(int(row['physical']['success'])) if 'physical' in row else '—'
            values = [str(seed), strict_case, settled, str(int(row['seating']['success'])), str(int(row['legacy']['success'])),
                      *(f"{row[k]:.3f}" for k in ('min_xy_mm','final_xy_mm','min_3d_mm','final_3d_mm')),
                      '—' if height is None else f'{height:.2f}', opening_height, ' / '.join(links)]
            details.append('<tr>' + ''.join(f'<td>{v}</td>' for v in values) + '</tr>')
        sections.append(f'<h2>{name}</h2><table><tr><th>Seed</th><th>在线入座</th><th>物理完成</th><th>回放 Seating</th><th>Legacy</th>'
                        '<th>最小 XY</th><th>最终 XY</th><th>最小 3D</th><th>最终 3D</th><th>最小 XY 同帧插头高度差</th><th>开爪时高度差</th><th>录像</th></tr>'
                        + ''.join(details) + '</table>')
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>充电器插入评测</title>'
            '<style>body{font:16px/1.6 system-ui;max-width:1000px;margin:32px auto;padding:0 20px}'
            'td,th{padding:5px 12px;border-bottom:1px solid #ddd;text-align:left}img{max-width:100%}</style>'
            '<h1>充电器插入闭环评测</h1><table><tr><th>实验</th><th>在线入座</th><th>物理完成</th><th>回放 Seating</th><th>Legacy</th></tr>'
            + ''.join(summary) + '</table><p>物理完成要求末帧插头高度低于 61 mm、夹爪开度大于 0.9、末端距插头超过 130 mm。误差单位为 mm。开爪时高度差取抓起后、距孔中心水平 20 mm 内首次发出正向开爪命令时相对就位高度的差值。录像中绿色为专家轨迹，红色为模型轨迹。</p>'
            + ''.join(reversed(sections)) + '<h2>本次训练损失</h2><img src="training-loss.png" alt="训练曲线">'
            '<p><a href="online-summary.json">在线结果</a> · <a href="physical-comparison.json">逐轨迹评分</a></p></html>')
    pending = output / 'index.partial'
    pending.write_text(page, encoding='utf-8')
    pending.replace(output / 'index.html')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True, help='Ordered score JSON, latest model last')
    parser.add_argument('--output', type=Path, required=True, help='Directory for HTML, metrics and videos')
    args = parser.parse_args(argv)
    write_report(args.comparison, args.output)


if __name__ == "__main__":
    main()
