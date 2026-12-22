"""Scalar and multi-channel interpolation without Blender dependencies."""

from bisect import bisect_right
from ._validation import checked as _checked, require, number, vector


@_checked
def interpolate(keys, t, mode="LINEAR"):
    require(2 <= len(keys) <= 10000, "keys needs 2..10000 pairs")
    times, values = [], []
    for i, item in enumerate(keys):
        require(isinstance(item, (list, tuple)) and len(item) == 2, f"key {i} needs (time, value)")
        x, val = item
        require(number(x) and (not times or x > times[-1]), f"key {i} needs a strictly increasing time")
        if not i:
            scalar = number(val)
        if scalar:
            require(number(val), f"key {i} expected a finite scalar")
            val = (val,)
        else:
            require(hasattr(val, "__len__") and len(val) > 0 and
                    vector(val, len(values[0]) if values else len(val)), f"key {i} expected matching finite channels")
        times.append(x)
        values.append(tuple(map(float, val)))

    i = bisect_right(times, t) - 1
    if i < 0 or i == len(keys)-1 or mode == "STEP" or t == times[i]:
        result = values[max(i, 0)]
    else:
        dt = times[i+1] - times[i]
        s = (t - times[i]) / dt
        u = s if mode == "LINEAR" else s*s*(3-2*s)
        result = tuple(a + (b-a)*u for a,b in zip(values[i], values[i+1]))
        if mode == "CATMULL_ROM":
            left, right = max(0, i-1), min(i+2, len(keys)-1)
            h0 = dt*s*(1-s)**2 / (times[i+1]-times[left])
            h1 = -dt*s*s*(1-s) / (times[right]-times[i])
            result = tuple(v + h0*(b-w) + h1*(z-a)
                           for v,w,a,b,z in zip(result, values[left], values[i], values[i+1], values[right]))
    return result[0] if scalar else result
