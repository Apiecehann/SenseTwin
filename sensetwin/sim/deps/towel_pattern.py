"""Reference-inspired vegetable jacquard, authored in material coordinates."""
from pathlib import Path
import os
import tempfile

import numpy as np
from PIL import Image, ImageDraw


CREAM = (239, 228, 205)
RED = (179, 32, 28)
BLUE = (34, 141, 171)
GREEN = (28, 113, 92)
LIME = (160, 179, 53)
ORANGE = (226, 76, 27)
YELLOW = (206, 178, 42)


def texture(out, size_m, reverse=False):
    """Create a texture matching the material aspect ratio, with metre-based borders."""
    w = 1536
    h = round(w * size_m[1] / size_m[0])
    path = Path(out)/('reverse.png' if reverse else 'front.png')
    if path.exists():
        with Image.open(path) as existing:
            if existing.size==(w,h):return path,np.asarray(existing.convert('RGB')).copy()
    im = Image.new('RGB', (w, h), CREAM)
    d = ImageDraw.Draw(im)
    rows = [('orange', ORANGE), ('leaf', BLUE), ('sprout', LIME),
            ('carrot', ORANGE), ('onion', YELLOW), ('pepper', GREEN),
            ('sprout', LIME), ('leaf', BLUE), ('pepper', GREEN),
            ('onion', YELLOW), ('carrot', ORANGE), ('sprout', LIME),
            ('leaf', BLUE), ('orange', ORANGE)]
    step = h / len(rows)
    for row, (kind, color) in enumerate(rows):
        y = (row + .5) * step
        if reverse:
            d.rectangle((0, row*step, w, (row+1)*step), fill=color)
            ink = CREAM
        else:
            ink = color
        count = 7 if kind == 'sprout' else 5
        for j in range(count):
            x = (j+.5)*w/count
            r = min(w/count*.28, step*.34)
            if kind == 'carrot':
                d.polygon([(x-r*.65,y-r*.8),(x+r*.65,y-r*.8),(x+r*.5,y),
                           (x,y+r*.9),(x-r*.5,y)], fill=ink)
                for dx in (-.65,0,.65):
                    d.line((x,y-r*.7,x+dx*r,y-r*1.25), fill=CREAM if reverse else GREEN, width=10)
            elif kind == 'onion':
                d.ellipse((x-r,y-r*.75,x+r,y+r*.9),fill=ink)
                d.polygon([(x-r*.3,y-r*.5),(x,y-r*1.2),(x+r*.3,y-r*.5)],fill=ink)
                line = color if reverse else (158,126,60)
                for f in (.36,.62):
                    d.arc((x-r*f,y-r*.5,x+r*f,y+r*.65),70,290,fill=line,width=4)
            elif kind == 'pepper':
                for dx in (-.5,0,.5):
                    d.ellipse((x+(dx-.6)*r,y-r*.65,x+(dx+.6)*r,y+r*.8), fill=ink)
                d.line((x,y-r*.65,x+r*.15,y-r*1.1,x+r*.4,y-r*1.15),fill=ink,width=13)
            elif kind == 'orange':
                d.pieslice((x-r,y-r,x+r,y+r),0,180,fill=ink)
            elif kind == 'sprout':
                d.ellipse((x-r*.7,y-r*.45,x,y+r*.2),fill=ink)
                d.ellipse((x,y-r*.45,x+r*.7,y+r*.2),fill=ink)
                d.line((x,y,x,y+r*.5),fill=ink,width=8)
            else:
                for dx,dy in [(-.6,0),(-.45,-.6),(0,-.8),(.5,-.5),(.6,.15),(0,.3)]:
                    d.ellipse((x+(dx-.45)*r,y+(dy-.45)*r,x+(dx+.45)*r,y+(dy+.45)*r),fill=ink)
                d.line((x,y,x+r*.2,y+r),fill=ink,width=12)
    hem = max(1,round(.004/size_m[0]*w))
    d.rectangle((0,0,w-1,h-1),outline=RED,width=hem)
    # The woven base remains subdued; real curves supply the visible terry pile.
    rng = np.random.default_rng(31)
    pixels = np.asarray(im).astype(np.float32)
    noise = rng.normal(0, 2.5, (h,w,1)).astype(np.float32)
    pixels = np.clip(pixels + noise,0,255).astype(np.uint8)
    # Concurrent previews/collectors must never observe a partially written PNG.
    fd,temporary=tempfile.mkstemp(prefix=path.stem+'-',suffix='.png',dir=path.parent)
    os.close(fd)
    try:
        Image.fromarray(pixels).save(temporary)
        os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)
    return path, pixels


def textile_normal(out,size_m):
    """Bounded, UV-attached yarn detail; renderer mip filtering removes subpixel detail."""
    width=1536;height=round(width*size_m[1]/size_m[0])
    path=Path(out)/'textile-normal.png'
    if path.exists():
        with Image.open(path) as existing:
            if existing.size==(width,height):return path
    x=np.arange(width,dtype=np.float32)[None,:]*size_m[0]/width
    y=np.arange(height,dtype=np.float32)[:,None]*size_m[1]/height
    # Each yarn ridge is about 1.6 mm wide; the low-amplitude normal does not
    # turn unresolved fibers into alternating opaque geometry or hard shadows.
    u=2*np.pi*x/.0016;v=2*np.pi*y/.0016
    nx=.15*np.sin(u)*(.7+.3*np.cos(v))
    ny=.15*np.sin(v)*(.7+.3*np.cos(u))
    nz=np.ones((height,width),np.float32)
    normal=np.stack((nx,ny,nz),axis=-1)
    normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    pixels=np.rint((normal*.5+.5)*255).astype(np.uint8)
    fd,temporary=tempfile.mkstemp(prefix='textile-',suffix='.png',dir=path.parent);os.close(fd)
    try:
        Image.fromarray(pixels).save(temporary);os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)
    return path
