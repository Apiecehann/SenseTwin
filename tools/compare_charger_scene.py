"""Compare matched expert/model measured paths on recorded frames (visualization section 17)."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--expert',required=True,help='Successful expert run directory')
    parser.add_argument('--model',required=True,help='Model run directory')
    parser.add_argument('--output',required=True,help='Comparison output directory')
    parser.add_argument('--seed', type=int, required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root))
    from recording import read_recording
    from tools.track_from_recording_cameras import mounts_for,placed_camera,origin_of
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw,ImageFont
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    runs=[read_recording(Path(p)/'recording.rrd') for p in [args.expert,args.model]]
    summaries=[json.loads((Path(p)/'summary.json').read_text()) for p in [args.expert,args.model]]
    expert_success = bool(summaries[0]['successes'])
    assert runs[0].fps==runs[1].fps
    fps=runs[0].fps
    channel=lambda r,name: r.channels[name][:,0]
    for name in ['scene/specimen/pose','scene/support/pose','robot/state/joint_position']:
        difference=np.max(np.abs(channel(runs[0],name)[0]-channel(runs[1],name)[0]))
        assert difference<1e-4,(name,'Initial states differ',float(difference))
    poses=[channel(r,'robot/state/ee_pose')[:,:3] for r in runs]
    joints=[channel(r,'robot/state/joint_position') for r in runs]
    grippers=[channel(r,'robot/state/gripper_position').sum(-1)*1000 for r in runs]
    commands=[channel(r,'robot/action/gripper')[:,0] for r in runs]
    n=min(map(len,poses));error=np.linalg.norm(poses[0][:n]-poses[1][:n],axis=1)*1000
    colors=['#22c55e','#ef4444'];rgb=[(34,197,94),(239,68,68)]
    labels=['Expert','Model'];times=[np.arange(len(p))/fps for p in poses]
    summary={'expert_run':args.expert,'model_run':args.model,'alignment':'same simulation time; no time warping',
        'trajectory':'measured finger-midpoint tool position in world coordinates',
        'initial_states_match':True,'fps':fps,'expert_steps':len(poses[0]),'model_steps':len(poses[1]),
        'same_time_tool_mean_error_mm':float(error.mean()),'same_time_tool_max_error_mm':float(error.max()),
        'seed':args.seed,'expert_success':expert_success,'model_success':bool(summaries[1]['successes']),
        'plug_max_lift_mm':[float((channel(r,'scene/specimen/pose')[:,2]-channel(r,'scene/specimen/pose')[0,2]).max()*1000) for r in runs]}
    (out/'comparison.json').write_text(json.dumps(summary,indent=2))
    with (out/'same-time-errors.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['step','time_s','tool_distance_mm','joint_mean_abs_error_deg','gripper_width_abs_error_mm'])
        for i in range(n):w.writerow([i,i/fps,error[i],np.abs(joints[0][i]-joints[1][i]).mean()*180/np.pi,abs(grippers[0][i]-grippers[1][i])])
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for coordinate,ax in enumerate(axes.flat[:3]):
        for k in range(2):ax.plot(times[k],poses[k][:,coordinate],color=colors[k],label=labels[k])
        ax.set(ylabel=f'Tool {"XYZ"[coordinate]} (m)',xlabel='Simulation time (s)');ax.grid(alpha=.25)
    for k in range(2):axes.flat[3].plot(times[k],grippers[k],color=colors[k],label=labels[k])
    axes.flat[3].set(ylabel='Finger opening (mm)',xlabel='Simulation time (s)');axes.flat[0].legend()
    fig.savefig(out/'cartesian-gripper-traces.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(13,12),layout='constrained')
    for j,ax in enumerate(axes.flat):
        for k in range(2):ax.plot(times[k],joints[k][:,j]*180/np.pi if j<7 else commands[k],color=colors[k],label=labels[k],lw=1)
        ax.set(ylabel=f'Joint {j+1} (deg)' if j<7 else 'Gripper command',xlabel='Time (s)');ax.grid(alpha=.25)
    axes.flat[0].legend();fig.savefig(out/'joint-gripper-traces.png',dpi=160);plt.close(fig)
    fig=plt.figure(figsize=(9,7),layout='constrained');ax=fig.add_subplot(projection='3d')
    for k in range(2):ax.plot(*poses[k].T,color=colors[k],label=labels[k])
    ax.set(xlabel='World X (m)',ylabel='World Y (m)',zlabel='World Z (m)',title='Measured tool trajectories: same initial layout');ax.legend()
    fig.savefig(out/'paths-3d.png',dpi=160);plt.close(fig)
    camera=placed_camera(mounts_for(runs[1],['scene'])['scene'],placement='world',position=np.zeros(3),rotation=np.eye(3),scale=3,origin=origin_of(runs[1],0))
    projected=[camera.project(p) for p in poses]
    font=ImageFont.truetype(matplotlib.font_manager.findfont('DejaVu Sans'),18)
    def line(draw,k,stop,reference=False):
        pixels,depth,inside=projected[k]
        stop=min(stop,len(pixels));valid=inside[:stop] & (depth[:stop]>0)
        if reference:
            for j in range(0,stop-1,8):
                end=min(j+4,stop-1)
                if valid[j:end+1].all():draw.line([tuple(v) for v in pixels[j:end+1]],fill=(45,95,60),width=3)
        else:
            for indices in np.split(np.arange(stop),np.where(np.diff(valid.astype(int))!=0)[0]+1):
                if len(indices)>1 and valid[indices[0]]:
                    points=[tuple(v) for v in pixels[indices]]
                    draw.line(points,fill=(10,10,10),width=7);draw.line(points,fill=rgb[k],width=4)
            if stop and valid[-1]:
                x,y=pixels[stop-1];draw.ellipse((x-6,y-6,x+6,y+6),fill=rgb[k],outline='black',width=2)
    for background,r in enumerate(runs):
        destination=out/f'{labels[background].lower()}-scene-overlay.mp4'
        with imageio.get_writer(destination,fps=fps,codec='libx264',quality=8,macro_block_size=2,ffmpeg_params=['-threads','4']) as writer:
            for i in range(len(poses[background])):
                frame=Image.fromarray(r.frame('scene',i)).resize((camera.width,camera.height),Image.Resampling.BICUBIC)
                draw=ImageDraw.Draw(frame);line(draw,0,len(poses[0]),True)
                line(draw,0,min(i+1,len(poses[0])));line(draw,1,min(i+1,len(poses[1])))
                canvas=Image.new('RGB',(camera.width,camera.height+120),(17,24,39));canvas.paste(frame,(0,80));draw=ImageDraw.Draw(canvas)
                draw.text((16,8),f'{labels[background]} camera | measured execution paths | seed {args.seed}',font=font,fill='white')
                draw.text((16,36),'GREEN: Expert   RED: Model   Dim dashed: full expert path',font=font,fill='white')
                message=f'Time {i/fps:.2f}s | same-time tool gap {error[i]:.1f} mm' if i<n else f'Time {i/fps:.2f}s | expert finished; same-time error N/A'
                draw.text((16,camera.height+88),message + (' | expert failed' if not expert_success else ''),font=font,fill='white')
                writer.append_data(np.asarray(canvas))
                if i%300==0:print(json.dumps({'video':str(destination),'frames':i,'total':len(poses[background])}),flush=True)
                if i in [0,min(150,len(poses[background])-1),min(500,len(poses[background])-1)]:canvas.save(out/f'{labels[background].lower()}-frame-{i:04d}.png')
        print('SAVED',destination,flush=True)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()

