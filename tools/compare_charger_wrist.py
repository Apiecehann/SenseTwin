"""Project both measured world paths into each recording's moving wrist camera."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np


def hand_pose(tool_pose, offset):
    from export.rotations import quat_to_matrix
    rotation=quat_to_matrix(tool_pose[3:7])
    return tool_pose[:3]-rotation@np.array([0.,0.,offset]),rotation


def visible_projection(projected,width,height):
    pixels,depth,inside=projected
    return inside & (depth>0) & np.isfinite(pixels).all(-1) & (pixels[:,0]>=0) & (pixels[:,0]<width) & (pixels[:,1]>=0) & (pixels[:,1]<height)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--comparison',required=True,help='Existing matched comparison JSON')
    parser.add_argument('--scale',type=int,default=3,help='Integer image enlargement')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
    from recording import read_recording
    from tools.track_from_recording_cameras import mounts_for,placed_camera
    from hardware.robots.franka import FRANKA_FINGER_MIDPOINT_HAND_Z
    from PIL import Image,ImageDraw,ImageFont
    import imageio.v2 as imageio
    from matplotlib.font_manager import findfont
    info=json.loads(Path(args.comparison).read_text());assert info['initial_states_match']
    out=Path(args.comparison).parent
    runs=[read_recording(Path(info[key])/'recording.rrd') for key in ['expert_run','model_run']]
    poses=[r.channels['robot/state/ee_pose'][:,0] for r in runs]
    xyz=[p[:,:3] for p in poses]
    colors=[(34,197,94),(239,68,68)];labels=['Expert','Model'];fps=runs[0].fps
    font=ImageFont.truetype(findfont('DejaVu Sans'),18)
    all_xy=np.concatenate(xyz)[:,:2];center=(all_xy.max(0)+all_xy.min(0))/2
    span=max(float(np.ptp(all_xy,axis=0).max())*1.15,.05)
    mini=[(p[:,:2]-center)/span for p in xyz]
    n=min(map(len,xyz));error=np.linalg.norm(xyz[0][:n]-xyz[1][:n],axis=1)*1000
    audit=[]
    for background,r in enumerate(runs):
        assert r.identity['spec']['metadata']['robot']=='franka_panda'
        mount=mounts_for(r,['wrist'])['wrist'];assert mount.bind=='Robot/panda_hand'
        width,height=mount.width*args.scale,mount.height*args.scale
        target=out/f'{labels[background].lower()}-wrist-overlay.mp4'
        own_pixels=[]
        with imageio.get_writer(target,fps=fps,codec='libx264',quality=6,macro_block_size=2,
                ffmpeg_params=['-threads','4','-movflags','+faststart']) as writer:
            for i,pose in enumerate(poses[background]):
                position,rotation=hand_pose(pose,FRANKA_FINGER_MIDPOINT_HAND_Z)
                camera=placed_camera(mount,placement='ee',position=position,rotation=rotation,scale=args.scale)
                projected=[camera.project(p) for p in xyz]
                own_pixels.append(projected[background][0][i])
                frame=Image.fromarray(r.frame('wrist',i)).resize((width,height),Image.Resampling.BICUBIC)
                draw=ImageDraw.Draw(frame)
                def trail(k,stop,reference=False):
                    pixels,depth,inside=projected[k];stop=min(stop,len(pixels));valid=visible_projection(projected[k],width,height)[:stop]
                    if reference:
                        for j in range(0,stop-1,8):
                            end=min(j+4,stop-1)
                            if valid[j:end+1].all():draw.line([tuple(v) for v in pixels[j:end+1]],fill=(45,100,60),width=3)
                    else:
                        for indices in np.split(np.arange(stop),np.where(np.diff(valid.astype(int))!=0)[0]+1):
                            if len(indices)>1 and valid[indices[0]]:
                                points=[tuple(v) for v in pixels[indices]]
                                draw.line(points,fill=(10,10,10),width=7);draw.line(points,fill=colors[k],width=4)
                        if stop and valid[-1]:
                            x,y=pixels[stop-1];draw.ellipse((x-6,y-6,x+6,y+6),fill=colors[k],outline='black',width=2)
                trail(0,len(xyz[0]),True)
                for k in range(2):trail(k,i+1)
                # Fixed-scale world inset remains legible when a world path leaves the camera FOV.
                x0,y0=width-230,12
                draw.rectangle((x0,y0,width-10,y0+215),fill=(17,24,39),outline=(130,140,150),width=2)
                draw.text((x0+8,y0+7),'World XY (top-down)',font=font,fill='white')
                for k in range(2):
                    pixels=np.column_stack([x0+110+mini[k][:,0]*165,y0+120-mini[k][:,1]*165])
                    if k==0:draw.line([tuple(v) for v in pixels],fill=(45,100,60),width=2)
                    stop=min(i+1,len(pixels))
                    if stop>1:draw.line([tuple(v) for v in pixels[:stop]],fill=colors[k],width=3)
                    x,y=pixels[stop-1];draw.ellipse((x-4,y-4,x+4,y+4),fill=colors[k])
                canvas=Image.new('RGB',(width,height+150),(17,24,39));canvas.paste(frame,(0,80));draw=ImageDraw.Draw(canvas)
                draw.text((16,8),f'{labels[background]} wrist | measured tool paths | seed {info["seed"]}',font=font,fill='white')
                draw.text((16,36),'GREEN: Expert  RED: Model | moving camera; out-of-view path clipped',font=font,fill='white')
                message=f'Time {i/fps:.2f}s | same-time gap {error[i]:.1f} mm' if i<n else f'Time {i/fps:.2f}s | expert finished; same-time gap N/A'
                draw.text((16,height+88),message + (' | expert failed' if not info['expert_success'] else ''),font=font,fill='white')
                inside=visible_projection(projected[background],width,height)[i]
                draw.text((16,height+115),'Recorded tool point outside wrist view; see inset' if not inside else 'Recorded tool point is in current wrist view',font=font,fill=(190,200,210))
                writer.append_data(np.asarray(canvas))
                if i in [0,150,500]:canvas.save(out/f'{labels[background].lower()}-wrist-frame-{i:04d}.png')
                if i%300==0:print(json.dumps({'video':str(target),'frames':i,'total':len(poses[background])}),flush=True)
        pixel_jitter=float(np.max(np.ptp(np.array(own_pixels),axis=0)))
        assert pixel_jitter<.05,('Camera/tool rigid transform invariant failed',pixel_jitter)
        audit.append({'background':labels[background],'frames':len(poses[background]),'rigid_tool_projection_variation_px':pixel_jitter,'tool_reference_pixel_xy':np.mean(own_pixels,axis=0).tolist(),'video':str(target)})
        print('SAVED',target,flush=True)
    (out/'wrist-camera-audit.json').write_text(json.dumps({'hand_to_tool_z_m':FRANKA_FINGER_MIDPOINT_HAND_Z,
        'quaternion_order':'xyzw','projection_frame':'background recording current panda_hand',
        'inset':'fixed world XY','outputs':audit},indent=2))


if __name__=='__main__':main()

