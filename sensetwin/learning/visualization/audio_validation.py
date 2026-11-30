"""Offline inspection of recorded pouring particles and generated audio (docs/07-visualization §16)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def write_pouring_report(root):
    """Write a self-contained player; relative WAV paths work without a server."""
    root = Path(root)
    metrics = json.loads((root/'metrics.json').read_text())
    scenes = {}
    for name, result in metrics.items():
        with np.load(root/name/'trajectory.npz') as data:
            scenes[name] = dict(metrics=result,
                points=np.round(data['particle_position_m'], 5).tolist(),
                poses=data['cup_pose'].tolist(), times=data['frame_time_s'].tolist(),
                rows=data['step_rows'].tolist(), source_count=int(data['source_count']))
    payload = json.dumps(scenes).replace('<', '\\u003c')
    (root/'index.html').write_text(PAGE.replace('__SCENES__', payload), encoding='utf-8')


PAGE = '''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>平台在线倒水与声音验证</title><style>
body{font:16px system-ui;background:#111b29;color:#deebf7;max-width:1000px;margin:30px auto;padding:0 20px}
canvas{width:100%;background:#172438;border-radius:10px}button,select{font:inherit;padding:8px;margin:6px}
audio{width:100%}input{width:100%}.muted{color:#a7bad0}pre{white-space:pre-wrap}a{color:#8dc7ff}
</style><h1>在线倒水：动作 → 液体 → 声音</h1>
<p>蓝色为源杯液体，灰色为接水容器初始液体。画面为仿真粒子的 X–Z 投影，杯子轮廓随实际记录姿态变化。</p>
<p class="muted">Newton MPM 水样材料；气泡半径与激励采用子网格近似，音频未作声压校准。这里检查因果反馈，不代表真实音色、体积精度或策略学习收益已经验证。三段试听使用同一个增益。</p>
<select id="choice"></select><button id="play">播放 / 暂停</button><span id="clock"></span>
<canvas id="view" width="960" height="570"></canvas><input id="seek" type="range" min="0" step="0.004166667">
<audio id="sound" controls></audio><pre id="stats"></pre><p id="files"></p>
<script>const scenes=__SCENES__;const choice=document.querySelector('#choice'),audio=document.querySelector('#sound'),
seek=document.querySelector('#seek'),canvas=document.querySelector('#view'),ctx=canvas.getContext('2d');
let scene;for(const name of Object.keys(scenes)){const o=document.createElement('option');o.value=name;o.textContent={upright:'直立对照',pour:'持续倾倒',stop:'倾倒后回正'}[name]||name;choice.append(o)}
if(scenes.pour)choice.value='pour';
function screen(x,z){return [100+(x+.11)*1900,520-z*1750]}
function line(points,color,width=3){ctx.beginPath();for(let i=0;i<points.length;i++){let p=screen(...points[i]);i?ctx.lineTo(...p):ctx.moveTo(...p)}ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()}
function draw(t){let i=0;while(i+1<scene.times.length&&scene.times[i+1]<=t)i++;
ctx.clearRect(0,0,960,570);line([[-.06,.08],[-.06,0],[.20,0],[.20,.08]],'#9aacbe');
let pose=scene.poses[i],angle=2*Math.atan2(pose[4],pose[6]),c=Math.cos(angle),s=Math.sin(angle);
line([[-.03,.1],[-.03,0],[.03,0],[.03,.1]].map(([x,z])=>[pose[0]+c*x+s*z,pose[2]-s*x+c*z]),'#f3c576',4);
scene.points[i].forEach((p,j)=>{let xy=screen(p[0],p[2]);ctx.fillStyle=j<scene.source_count?'#58baff':'#728a9e';ctx.fillRect(xy[0]-1.5,xy[1]-1.5,3,3)});
ctx.font='18px system-ui';ctx.fillStyle='#deebf7';ctx.fillText('实际粒子状态 · X–Z 投影 · m',20,30);
let row=scene.rows[Math.min(scene.rows.length-1,Math.floor(t*scene.metrics.physics_hz))];
document.querySelector('#clock').textContent=t.toFixed(3)+' s / '+scene.metrics.simulated_s+' s';
ctx.fillText('杯角 '+(row[1]*180/Math.PI).toFixed(1)+'°    累计到达 '+row[2].toFixed(2)+' mL（由粒子质量换算）',20,555);seek.value=t}
function select(){audio.pause();scene=scenes[choice.value];audio.src=choice.value+'/preview.wav';seek.max=scene.metrics.simulated_s;
let m=scene.metrics;document.querySelector('#stats').textContent=JSON.stringify({checks:m.checks,首次到达秒:m.first_event_s,首次声音秒:m.first_audio_s,
最后激励秒:m.last_event_s,仿真秒:m.simulated_s,物理耗时秒:m.physics_wall_s,音频耗时秒:m.audio_wall_s,总循环耗时秒:m.loop_wall_s},null,2);
document.querySelector('#files').innerHTML='<a href="'+choice.value+'/metrics.json">指标</a> · <a href="'+choice.value+'/trajectory.npz">粒子与动作</a> · <a href="'+choice.value+'/audio_raw.npy">未归一化声音</a>';draw(0)}
choice.onchange=select;seek.oninput=()=>{audio.currentTime=+seek.value;draw(+seek.value)};
document.querySelector('#play').onclick=()=>audio.paused?audio.play():audio.pause();
function tick(){if(!audio.paused)draw(audio.currentTime);requestAnimationFrame(tick)}select();tick();</script></html>'''
