"""Periodic Nero Marquina vein map for the MARKFROST turned base."""
import math
import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from .mesh_kit import ASSET_OUT_DIR

def marble_texture():
    size = 1024
    path = ASSET_OUT_DIR / "tac04_nero_marquina.png"
    ASSET_OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4031)
    y, x = np.indices((size, size), dtype=float)

    def field(scale):
        noise = gaussian_filter(rng.normal(size=x.shape), scale, mode="wrap")
        return noise / noise.std()

    warp = 11 * field(26) + 2.1 * field(6) + .65 * field(1.8)
    veins = np.zeros_like(x)
    for i, offset in enumerate((79, 372, 641, 858)):
        spine = offset + (.49 if i % 2 else -.64)*y + 22*np.sin(y/118+i)
        dist = (x-spine+warp+size/2) % size-size/2
        width = .9 + .9*(1+np.sin(y/87+i))
        veins = np.maximum(veins, np.exp(-.5*(dist/width)**2)*(.83+.10*np.sin(y/61)))
        for branch in range(4):
            dy = y-(85+branch*246+33*i)
            split = dist - (.28+.017*i)*dy - 6*np.sin(dy/54)
            taper = np.clip(1-dy/190,0,1)*(dy>=0)
            veins = np.maximum(veins, .73*taper*np.exp(-.5*(split/1.45)**2))
    ground = 24 + 3*field(34) + 2*field(7) + rng.normal(0,1.5,x.shape)
    rgb = ground[...,None]+veins[...,None]*np.array([207,205,199])
    tmp = path.with_suffix(f".{os.getpid()}.png")
    Image.fromarray(np.clip(rgb,0,255).astype(np.uint8)).save(tmp)
    os.replace(tmp,path)
    return path
