"""Tile 7, signal and FFT: a noisy chirp, its spectrogram, and a Butterworth filter that cleans it up.

The signal is two seconds at 1,000 samples a second: a linear chirp sweeping from 20 to 200 Hz
(`scipy.signal.chirp`), under a steady 360 Hz whine two and a half times as loud and white noise
from NumPy's generator with a fixed seed. Those 2,000 doubles are what both libraries process:
the page sends them, bit for bit, to fsci-signal, and SciPy's answers for the tile's default
filter are recorded here for the page to compare against:

  - `scipy.signal.sosfiltfilt` of the signal through `scipy.signal.butter(4, 220, fs=1000,
    output="sos")`, a low-pass Butterworth filter of order 4 with its cutoff at 220 Hz;
  - `scipy.signal.spectrogram` of the signal, with a Hann window of 128 samples overlapping by 96.

The still, media/live/chirp.svg, is the tile's opening state drawn from SciPy's answers: the
spectrogram, coloured where the filter keeps it and grey where the filter takes it away, the
cutoff, and the noisy and filtered waveforms. Its layout and colours are the ones
overview-live-chirp.ts draws with, so the live drawing lands on it exactly.
"""

import base64
import math

import numpy as np
from scipy import signal

from record import b64, png_uri, still, write

FS = 1000.0
N = 2000
# The chirp's start and end frequencies (Hz), over the whole signal; the whine's frequency (Hz) and
# amplitude; the white noise's standard deviation and the seed of NumPy's default generator.
CHIRP = (20.0, 200.0)
WHINE = (360.0, 2.5)
SIGMA = 0.3
SEED = 7
# The filter the tile opens with, and the spectrogram's window, segment and overlap.
ORDER = 4
CUTOFF = 220.0
NPERSEG = 128
NOVERLAP = 96

# ---- The stage's layout, 400×300, as overview-live-chirp.ts has it ----
# The spectrogram's panel and the waveform's lane (x, y, w, h). Both show the same span of time,
# the one the spectrogram's columns cover, each column one step wide around its segment's centre;
# its rows cover 0 to 500 Hz and half a bin beyond each end.
SPEC = (14, 14, 372, 136)
WAVE = (14, 160, 372, 94)
# Waveform units per unit of amplitude.
AMP = 10.5
# The colour scale of the spectrogram, in dB of power spectral density (V²/Hz), and the attenuation
# at which a cell is drawn wholly as removed.
DB = (-44.0, -6.0)
GONE = 24.0
# Columns of the waveform's envelope: one per stage unit.
COLS = 372


def view() -> tuple[int, int]:
    """The samples both panels show, [a, b): half a step before the first segment's centre to half
    a step past the last one's (48 to 1,952 here)."""
    step = NPERSEG - NOVERLAP
    segments = (N - NPERSEG) // step + 1
    half = step // 2
    return NPERSEG // 2 - half, NPERSEG // 2 + (segments - 1) * step + half


def frequency_span() -> tuple[float, float]:
    """The frequencies the spectrogram's rows cover, half a bin past 0 and past Nyquist."""
    half = FS / NPERSEG / 2
    return -half, FS / 2 + half


# Viridis as the page's lib.ts samples it, eleven stops, and rounded as Math.round rounds.
VIRIDIS = [(68, 1, 84), (72, 36, 117), (65, 68, 135), (53, 95, 141), (42, 120, 142), (33, 145, 140),
           (34, 168, 132), (68, 191, 112), (122, 209, 81), (189, 223, 38), (253, 231, 37)]


def viridis(t: float) -> tuple[float, float, float]:
    x = min(1.0, max(0.0, t)) * 10
    i = min(9, int(x))
    f = x - i
    a, b = VIRIDIS[i], VIRIDIS[i + 1]
    return tuple(math.floor(a[k] + (b[k] - a[k]) * f + 0.5) for k in range(3))


def db(p: float) -> float:
    """A power spectral density in dB, floored far below anything drawn."""
    return 10 * math.log10(max(p, 1e-30))


def place(d: float) -> float:
    """A level in dB on the colour scale, 0 to 1."""
    return min(1.0, max(0.0, (d - DB[0]) / (DB[1] - DB[0])))


def cell(p_in: float, p_out: float) -> tuple[int, int, int]:
    """One cell of the spectrogram, as overview-live-chirp.ts `cell` colours it: the filtered
    signal's power in viridis where the filter keeps it, fading to a cool grey of the input's power
    as the filter takes it away (GONE dB or more is wholly grey)."""
    d_in, d_out = db(p_in), db(p_out)
    keep = min(1.0, max(0.0, 1 - (d_in - d_out) / GONE))
    v = viridis(place(d_out))
    g = 14 + 112 * place(d_in)
    grey = (g * 0.82, g * 0.9, g)
    return tuple(math.floor(keep * v[k] + (1 - keep) * grey[k] + 0.5) for k in range(3))


def raster(sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """The spectrogram's picture, highest frequency on top: sx and sy are time × frequency."""
    nt, nf = sx.shape
    out = np.zeros((nf, nt, 3), dtype=np.uint8)
    for j in range(nt):
        for k in range(nf):
            out[nf - 1 - k, j] = cell(sx[j, k], sy[j, k])
    return out


def envelope(v: np.ndarray) -> str:
    """The waveform's lane drawn as its envelope, one column per stage unit, as a closed path:
    the largest value in each column left to right, then the smallest right to left (the script's
    `envelope`). Values beyond the lane are held at its edge."""
    x, y, w, h = WAVE
    mid = y + h / 2
    a, b = view()
    top, bottom = [], []
    for c in range(COLS):
        lo = a + (c * (b - a)) // COLS
        hi = min(a + ((c + 1) * (b - a)) // COLS + 1, len(v))
        seg = v[lo:hi]
        up = min(y + h, max(y, mid - AMP * float(seg.max())))
        dn = min(y + h, max(y, mid - AMP * float(seg.min())))
        if dn - up < 0.8:
            m = (up + dn) / 2
            up, dn = m - 0.4, m + 0.4
        top.append(f"{x + c + 0.5:.1f} {up:.1f}")
        bottom.append(f"{x + c + 0.5:.1f} {dn:.1f}")
    return "M" + "L".join(top) + "L" + "L".join(reversed(bottom)) + "Z"


def cutoff_y(fc: float) -> float:
    x, y, w, h = SPEC
    lo, hi = frequency_span()
    return y + h - h * (fc - lo) / (hi - lo)


def record() -> None:
    t = np.arange(N) / FS
    clean = signal.chirp(t, f0=CHIRP[0], t1=N / FS, f1=CHIRP[1], method="linear")
    rng = np.random.default_rng(SEED)
    x = clean + WHINE[1] * np.sin(2 * np.pi * WHINE[0] * t) + SIGMA * rng.standard_normal(N)

    sos = signal.butter(ORDER, CUTOFF, btype="low", fs=FS, output="sos")
    y = signal.sosfiltfilt(sos, x)
    _, _, sx = signal.spectrogram(x, fs=FS, window="hann", nperseg=NPERSEG, noverlap=NOVERLAP)
    _, _, sy = signal.spectrogram(y, fs=FS, window="hann", nperseg=NPERSEG, noverlap=NOVERLAP)
    # Time slice after time slice, as fsci-signal's spectrogram lays them out.
    sx, sy = sx.T, sy.T

    sx_, sy_, sw, sh = SPEC
    wx, wy, ww, wh = WAVE
    cy = cutoff_y(CUTOFF)
    grid = "".join(f'<path d="M{sx_} {cutoff_y(f):.2f}H{sx_ + sw}" stroke="rgba(190,210,230,0.1)" stroke-width="0.6"/>' for f in (100, 200, 300, 400))
    still(
        "chirp",
        f'<defs><clipPath id="s"><rect x="{sx_}" y="{sy_}" width="{sw}" height="{sh}" rx="6"/></clipPath>'
        f'<clipPath id="w"><rect x="{wx}" y="{wy}" width="{ww}" height="{wh}" rx="6"/></clipPath></defs>'
        # The spectrogram, each cell a pixel of the picture, stretched over the panel.
        f'<image x="{sx_}" y="{sy_}" width="{sw}" height="{sh}" preserveAspectRatio="none" clip-path="url(#s)" href="{png_uri(raster(sx, sy))}"/>'
        + grid
        + f'<rect x="{sx_ + 0.5}" y="{sy_ + 0.5}" width="{sw - 1}" height="{sh - 1}" rx="5.5" fill="none" stroke="rgba(190,210,230,0.22)"/>'
        # The stopband above the cutoff, shaded, and the cutoff's line.
        + f'<rect x="{sx_}" y="{sy_}" width="{sw}" height="{cy - sy_:.2f}" fill="rgba(3,6,10,0.28)" clip-path="url(#s)"/>'
        + f'<path d="M{sx_} {cy:.2f}H{sx_ + sw}" stroke="#fff" stroke-width="1.3"/>'
        # The waveform's lane: its midline, the noisy signal faint, the filtered one bright.
        + f'<rect x="{wx}" y="{wy}" width="{ww}" height="{wh}" rx="6" fill="rgba(0,0,0,0.3)"/>'
        + f'<path d="M{wx} {wy + wh / 2}H{wx + ww}" stroke="rgba(190,210,230,0.16)" stroke-width="0.6"/>'
        + f'<path clip-path="url(#w)" fill="rgba(170,190,215,0.2)" stroke="rgba(170,190,215,0.2)" stroke-width="0.5" d="{envelope(x)}"/>'
        + f'<path clip-path="url(#w)" fill="#d6ef7a" stroke="#d6ef7a" stroke-width="0.5" d="{envelope(y)}"/>'
        + f'<rect x="{wx + 0.5}" y="{wy + 0.5}" width="{ww - 1}" height="{wh - 1}" rx="5.5" fill="none" stroke="rgba(190,210,230,0.22)"/>',
    )

    write(
        "live-chirp",
        {
            "source": (
                f"scipy.signal.chirp from {CHIRP[0]:g} to {CHIRP[1]:g} Hz over {N / FS:g} s at {FS:g} Hz, plus a {WHINE[0]:g} Hz sine of "
                f"amplitude {WHINE[1]:g} and white noise of standard deviation {SIGMA:g} from numpy.random.default_rng({SEED}).standard_normal"
            ),
            "fs": FS,
            "n": N,
            "order": ORDER,
            "cutoff": CUTOFF,
            "nperseg": NPERSEG,
            "noverlap": NOVERLAP,
            # The noisy signal, every bit: what the page sends fsci-signal.
            "x": b64(x),
            # The chirp alone, as float32: the page measures how much noise each filter removes against it.
            "clean": base64.b64encode(clean.astype("<f4").tobytes()).decode(),
            # scipy.signal.sosfiltfilt(scipy.signal.butter(ORDER, CUTOFF, fs=FS, output="sos"), x).
            "y": b64(y),
            # scipy.signal.spectrogram(x, FS, "hann", NPERSEG, NOVERLAP), time slice after time slice.
            "nt": int(sx.shape[0]),
            "nf": int(sx.shape[1]),
            "sx": b64(sx.ravel()),
        },
    )
