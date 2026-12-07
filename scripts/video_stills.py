"""Extract a poster frame (PNG) from each animation for slide embedding."""
import sys
from pathlib import Path

import imageio.v2 as imageio

for mp4 in sorted(Path("reports/animations").glob("*.mp4")):
    r = imageio.get_reader(str(mp4))
    n = r.count_frames()
    k = int(n * (0.22 if mp4.name.startswith("outage") else 0.5))   # mid-gap: outage clips start 1.5 s before a 0.5 s gap, 8 s long
    imageio.imwrite(str(mp4.with_suffix(".png")), r.get_data(k))
    print(mp4.name, n, "frames -> poster frame", k)
