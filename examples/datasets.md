# Example datasets

`dira_examples/raster.py` reads one GeoTIFF: a static multiband image, or a time-major stack of period composites
(T dates x B bands, plane `t * B + b + 1`) whose band descriptions read `"{time}_{band}"`
or whose JSON tags `time_labels` and `bands` list the axes. Each time is an ISO date
(`"2024-06-15"`) or an ISO interval of dates (`"2024-06-01/2024-06-30"`). Labelers name dates,
never step numbers.

## Source classes

`dira_examples/datasets/` declares what some sensors' bands mean. Build one of these classes in
`dira/pipeline.py` instead of the plain `RasterDataset`, and the agents see canonical band
names, physical units and the right true color. Images stretch each view to its own
2..98 percentiles, one range for all its dates.

| `dataset` | Class | Bands | Units | Color |
|---|---|---|---|---|
| `sentinel2` | `Sentinel2` | `b01`..`b12`, `b8a`, `scl` | reflectance 0..1 (DN / 10000) | b04, b03, b02 |
| `sentinel1` | `Sentinel1` | `vv`, `vh`, `hh`, `hv` | backscatter in dB | grayscale vv |
| `landsat8` | `Landsat8` | `coastal`, `blue`, `green`, `red`, `nir`, `swir1`, `swir2`, `thermal`, `qa_pixel` | reflectance 0..1, kelvin | red, green, blue |

The file's band descriptions may use the sensor's own names (`B04`, `SR_B4`, `VV`) or common
aliases (`red`, `nir`); a file with fewer bands than the sensor has is fine. Landsat gets
sensor-neutral names, so `(nir - red) / (nir + red)` works on every Landsat.

Landsat 9 has the same bands as Landsat 8, and Landsat 4, 5 and 7 (TM and ETM+) number theirs
differently. To add one, subclass `Landsat` with its `name`, `blurb` and, for TM and ETM+, an
`aliases` dict from its `sr_b*` names to the shared ones (`sr_b1` is `blue`, `st_b6` is
`thermal`).

Two assumptions to know about: `Sentinel2` expects the stack builder to have removed the
processing-baseline 04.00 offset, and `Sentinel1` expects linear gamma0. If your stack still
carries the offset, one line fixes it:

```python
class S2Offset(Sentinel2):
    offset = -0.1
```

## Add your own source

A source class declares what the bands mean and inherits everything else from `RasterDataset`:

```python
from dira_examples.raster import RasterDataset


class PlanetScope(RasterDataset):
    name = "planetscope"
    all_bands = {
        "blue": "blue 490 nm",
        "green": "green 565 nm",
        "red": "red 665 nm",
        "nir": "NIR 865 nm",
    }
    aliases = {"b1": "blue", "b2": "green", "b3": "red", "b4": "nir"}
    color = ("red", "green", "blue")
    scale = 1e-4  # planes() = raw * scale + offset; a float for all bands or a dict per band
    nodata = 0
    blurb = "PlanetScope surface reflectance (0 to 1), 3 m."
```

Put it in `dira/pipeline.py` and build it there. Override `planes(arr, positions=None)` only for a non-linear
encoding, such as a Sentinel-2 stack quantized to uint8 (reflectance `(q - 1) / 254`, 0 for no
data):

```python
import numpy as np


class S2Stack(Sentinel2):  # from dira_examples.datasets.sentinel
    def planes(self, arr, positions=None):
        out = (arr.astype(np.float32) - 1.0) / 254
        out[arr == 0] = np.nan
        return out
```

Sentinel-1 shows the false-color option: set `color = ("vv", "vh", "vv")`.

`positions` lists the band of each plane in `arr`, counting from 0, or is `None` when `arr`
holds every band of each date. Pass it on to `super().planes` to keep the class's scale, offset
and nodata.
