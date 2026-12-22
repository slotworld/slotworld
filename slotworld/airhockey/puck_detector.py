"""Image-based puck detector: the labels of the puck probe.

Input: a uint8 RGB camera frame, 128x128 (the table crop, rows 28-100, is taken here) or the 72x128 crop itself.
Output: the puck centre in crop pixels and a confidence score, or a status without a position. "not_detected" means
absent, occluded or missed, not a goal. The colour thresholds are specific to the table's camera.

The puck is dark cyan: dark, bluish pixels are segmented, distance-transform peaks propose centres, and a robust
circle fit around each peak scores fill, edge contrast and fit residual. Circles near the orange or blue mallet
markers are rejected. Two candidates within 0.08 of each other's score give "ambiguous" rather than a guess.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares


@dataclass
class Detection:
    status: str
    xy: tuple | None = None
    radius: float | None = None
    confidence: float = 0.0
    candidates: int = 0


class PuckDetector:
    def detect(self, image):
        im = np.asarray(image)
        if im.shape == (128, 128, 3):
            im = im[28:100]
        if im.shape != (72, 128, 3):
            raise ValueError('Expected uint8 RGB 128x128 or cropped 72x128')
        if im.dtype != np.uint8:
            raise ValueError('Explicitly convert/clamp decoded [0,1] images to uint8')
        f = im.astype(float)
        red, green, blue = f.transpose(2,0,1)
        markers = ((red > 100) & (red > 1.6*green) & (red > 1.5*blue))
        markers |= (blue > 90) & (blue > 1.55*green) & (blue > 1.6*red)
        marker_distance = ndi.distance_transform_edt(~markers) if markers.any() else np.full(im.shape[:2], 999.)
        # Dark cyan puck. Saturated blue/orange mallet centres break the mallet silhouettes into thin rings;
        # the arm rods are too narrow to fit a disk.
        mask = (f[..., 0] < 80) & (f[..., 1] < 115) & (f[..., 2] < 145)
        mask &= (f[..., 2] - f[..., 0] > 12)
        distance = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        peaks = (distance == ndi.maximum_filter(distance, size=7)) & (distance >= 2.2)
        boundary = mask & ~ndi.binary_erosion(mask)
        boundary[[0, -1], :] = False
        boundary[:, [0, -1]] = False
        yy, xx = np.indices(mask.shape)
        found = []
        for y, x in zip(*np.nonzero(peaks)):
            near = boundary & ((xx-x)**2 + (yy-y)**2 < 8**2)
            ey, ex = np.nonzero(near)
            if len(ex) < 9:
                continue
            fit = least_squares(lambda p: np.hypot(ex-p[0], ey-p[1])-p[2],
                                [float(x), float(y), 4.7],
                                bounds=([x-5, y-5, 3.2], [x+5, y+5, 6.5]),
                                loss='soft_l1', max_nfev=25)
            cx, cy, radius = fit.x
            ix,iy = int(np.clip(round(cx),0,127)),int(np.clip(round(cy),0,71))
            if marker_distance[iy,ix] < 5.5:
                continue
            residual = np.median(np.abs(fit.fun))
            rr = np.hypot(xx-cx, yy-cy)
            inner = rr < radius * .72
            if inner.sum() < 8:
                continue
            fill = mask[inner].mean()
            rim = (rr > radius+1) & (rr < radius+3)
            contrast = f[..., 1][rim].mean() - f[..., 1][inner].mean() if rim.any() else 0
            if fill < .85 or residual > 1.15 or contrast < 12:
                continue
            score = float(.55*fill + .25*np.clip(contrast/70, 0, 1)
                          + .2*np.clip(1-residual/1.15, 0, 1))
            if radius < 3.7 or score < .88:
                continue
            partial = cx-radius < 0 or cx+radius > 127 or cy-radius < 0 or cy+radius > 71
            if any(np.hypot(cx-v[1], cy-v[2]) < 5 for v in found):
                continue
            found.append((score, float(cx), float(cy), float(radius), partial))
        if not found:
            return Detection('not_detected')
        found.sort(reverse=True)
        # Two plausible candidates: report ambiguity rather than pick one.
        if len(found) > 1 and found[0][0]-found[1][0] < .08:
            return Detection('ambiguous', candidates=len(found))
        score, x, y, radius, partial = found[0]
        return Detection('partial' if partial else 'visible', (x,y), radius,
                         score, len(found))
