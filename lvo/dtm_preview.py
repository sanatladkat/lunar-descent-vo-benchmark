"""Locate the Lee-Lincoln scarp in the NAC Apollo 17 DTM and save a hillshade preview."""
import os
from lvo import paths as P
import math, sys
import numpy as np, rasterio
from rasterio.windows import Window
import cv2
R, LAT0, LON0, S = 1737400.0, 20.0, 180.0, 5.0
LOFF, SOFF = 129197.5, 855375.5
def ll2px(lat, lon):
    x = R * math.cos(math.radians(LAT0)) * math.radians(lon - LON0)
    y = R * math.radians(lat)
    return SOFF + x / S, LOFF - y / S   # sample, line (PDS 1-based offsets ~ 0.5 px; irrelevant here)
with rasterio.open(P.DTM) as ds:
    print("size", ds.width, ds.height, "nodata", ds.nodata, "dtype", ds.dtypes)
    full = ds.read(1, out_shape=(ds.height // 8, ds.width // 8))
    lm = (20.1908, 30.7717)  # Apollo 17 LM
    for name, (la, lo) in {"LM": lm}.items():
        s, l = ll2px(la, lo); print(name, "sample", round(s), "line", round(l))
    z = full.astype(np.float32); bad = (z < -1e4) | ~np.isfinite(z)
    z[bad] = np.nan
    print("elev range", np.nanmin(z), np.nanmax(z))
    gy, gx = np.gradient(np.nan_to_num(z, nan=np.nanmean(z)), 40.0)
    hs = np.clip(0.5 + 0.5 * (-gx * 0.7 - gy * 0.7) / np.sqrt(1 + gx**2 + gy**2), 0, 1)
    img = cv2.cvtColor((hs * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); img[bad] = (0, 0, 80)
    s, l = ll2px(*lm); cv2.circle(img, (int(s / 8), int(l / 8)), 12, (0, 0, 255), 2)
    for k in range(0, img.shape[1], 125): cv2.putText(img, str(k * 8), (k, 15), 0, 0.4, (0, 255, 0), 1)
    for k in range(0, img.shape[0], 125): cv2.putText(img, str(k * 8), (2, k), 0, 0.4, (0, 255, 0), 1)
    cv2.imwrite(os.path.join(P.RESULTS, "dtm_preview.jpg"), img)
