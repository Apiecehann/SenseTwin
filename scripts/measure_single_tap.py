"""Measure one captured strike using its canonical onset and first local peak."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def db(amplitude):
    return float(20*np.log10(amplitude)) if amplitude > 0 else None


def window_bands(segment, sr, *, taper=False):
    # A rectangular gate retains the genuine impulse at the start of the window.
    # Zero padding integrates finite-window energy across exact Hz boundaries.
    size = 1 << (len(segment)*8-1).bit_length()
    signal = segment*np.hanning(len(segment)) if taper else segment
    energy = abs(np.fft.rfft(signal,size))**2
    energy[1:-1] *= 2
    freq = np.fft.rfftfreq(size,1/sr)
    total = energy.sum()
    def band(low,high):
        return float(100*energy[(freq>=low)&(freq<high)].sum()/total) if total else None
    bounds = (0,250,500,900,1800,4000,6000,12000,sr/2+1)
    peak = freq[energy.argmax()]
    # Check every possible band center, including secondary peaks.
    cs = np.r_[0.,np.cumsum(energy)]
    span = np.searchsorted(freq,freq+240,side="right")
    dominance = float(100*np.max(cs[span]-cs[:-1])/total) if total else None
    return dict(rms_dbfs=db(np.sqrt(np.mean(segment**2))),
                bands_pct=[band(a,b) for a,b in zip(bounds,bounds[1:])],
                weight_pct=band(150,900),mid_pct=band(500,900),edge_pct=band(1800,6000),
                max_240hz_pct=dominance,spectral_peak_hz=float(peak))


def measure(y, sr, onset):
    y=np.asarray(y,dtype=float)
    start=int(onset*sr)
    peak=start+np.argmax(abs(y[start:start+round(.008*sr)]))
    width=round(.001*sr)
    def envelope(i):
        return np.max(abs(y[i:i+width]))
    env={t:db(envelope(peak+round(t*sr/1000))) for t in range(-10,81,10)}
    top=abs(y[peak])
    # Settling time: last crossing of -30 dB in the isolated 120 ms window.
    tail=abs(y[peak:peak+round(.12*sr)])
    t30=1000*(np.flatnonzero(tail>=top*10**(-1.5))[-1]+1)/sr
    windows={name:window_bands(y[start+round(a*sr/1000):start+round(b*sr/1000)],sr)
             for name,a,b in (("attack",0,8),("body",8,40),("tail",40,120))}
    peak_windows = {name:window_bands(y[peak+round(a*sr/1000):peak+round(b*sr/1000)],sr,taper=True)
                    for name,a,b in (("attack",0,8),("body",8,40),("tail",40,120))}
    return dict(onset_s=onset,peak_relative_hann=peak_windows,
                bands_hz=[0,250,500,900,1800,4000,6000,12000,sr/2],peak_delay_ms=float(1000*(peak-start)/sr),peak_dbfs=db(top),
                env_dbfs=env,drop20_db=env[0]-env[20] if env[20] is not None else None,
                t30_ms=t30,**windows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav",type=Path)
    args=parser.parse_args()
    sr,y=wavfile.read(args.wav)
    times=json.loads(args.wav.with_suffix(".json").read_bytes())["event_times_s"]
    print(json.dumps([measure(y,sr,t) for t in times],indent=2))
