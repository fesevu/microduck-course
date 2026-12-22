"""Два запуска при одинаковом шуме. Сохраняем изображение симулятора."""
import sys
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg as ff
from experiment import Duck, trial, NOISE
from pathlib import Path

def pair(k, seed=0):
    robot = Duck(motor_strength=k, obs_noise=NOISE)
    results = [trial(robot,k,mode,seed,True) for mode in (False,True)]
    for row,_,_ in results:
        print('k =', k, 'correction =', row[1], 'success =',row[3],
              'fall =',row[4], 'X =',round(row[5],3),'Y =',round(row[6],3))
    return robot,results

def render(k, seed=0):
    robot, results = pair(k, seed)
    m,d = robot.model,robot.data
    m.vis.headlight.ambient[:] = .56
    m.vis.headlight.diffuse[:] = .65
    cam = mj.MjvCamera()
    cam.distance,cam.azimuth,cam.elevation = .56,130,-15
    with mj.Renderer(m,320,512) as renderer:
        for i in range(4,500,5):
            panels=[]
            for row,trace,poses in results:
                d.qpos[:] = poses[i]
                mj.mj_forward(m,d)
                cam.lookat[:] = [*d.qpos[:2],.109]
                renderer.update_scene(d,cam)
                panels.append(Image.fromarray(renderer.render()))
            yield panels,results,i

def movie(k,seed):
    name = f'pair_{k:.2f}_{seed}.mp4'
    writer=ff.write_frames(name,(1024,400),fps=10,codec='libx264',quality=8)
    writer.send(None)
    font=ImageFont.truetype(str(Path(__import__('matplotlib').get_data_path())/'fonts/ttf/DejaVuSans.ttf'),19)
    for panels,results,i in render(k,seed):
        page=Image.new('RGB',(1024,400),'white')
        draw=ImageDraw.Draw(page)
        for j,title in enumerate(['Без поправки','С поправкой']):
            page.paste(panels[j],(512*j,40))
            row,trace,_=results[j]
            t,x,y,*_=trace[i]
            state='падение' if row[4] and t>=row[4] else 'на ногах'
            draw.text((512*j+12,7),f'{title}     k = {k:.2f}     t = {t:.1f} с',font=font,fill='black')
            draw.text((512*j+12,365),f'X = {x:.2f} м    Y = {y:.2f} м    {state}',font=font,fill='black')
        writer.send(page.tobytes())
    writer.close()
    print(name)

if __name__ == '__main__':
    k=float(sys.argv[1]) if len(sys.argv)>1 else .35
    seed=int(sys.argv[2]) if len(sys.argv)>2 else 0
    if '--video' in sys.argv:
        movie(k,seed)
    else:
        pair(k,seed)
