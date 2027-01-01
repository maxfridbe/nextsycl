"""Check lossless video streams against PNG outputs and a moving disc's known matte."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def decode(path, fmt):
    return subprocess.check_output(['ffmpeg','-v','error','-i',str(path),
                                    '-pix_fmt',fmt,'-f','rawvideo','-'])


root = Path(sys.argv[1])
for name, fmt in [('alpha','gray16le'), ('foreground','rgb48le')]:
    path = root/f'{name}.mkv'
    stream, = json.loads(subprocess.check_output([
        'ffprobe','-v','error','-of','json','-count_frames','-show_streams',str(path)
    ]))['streams']
    assert stream['nb_read_frames'] == '3'
    assert (stream['width'], stream['height'], stream['avg_frame_rate']) == (119,103,'24/1')
    video = decode(path, fmt)
    images = [decode(root/f'{name}-{i:04}.png', fmt) for i in range(3)]
    assert video == b''.join(images)
    print(name, '3 frames at 119x103, 24 fps, exact 16-bit round trip')

yy, xx = np.mgrid[:103,:119]
for i in range(3):
    alpha = np.asarray(Image.open(root/f'alpha-{i:04}.png'), dtype=float)/65535.
    disc = np.hypot(xx+4-128*(.35+.3*(i%2)), yy+12-64) <= 128*.27-.5
    pred = alpha >= .5
    iou = (disc & pred).sum()/(disc | pred).sum()
    print(i, 'IoU', round(iou,5), 'inside', alpha[disc].mean(), 'outside', alpha[~disc].mean())
    assert iou > .9
