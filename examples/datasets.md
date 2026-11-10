# Example datasets

`dira_examples/raster.py` reads one GeoTIFF: a static multiband image, or a time-major stack of period composites
(T dates x B bands, plane `t * B + b + 1`) whose band descriptions read `"{time}_{band}"`
or whose JSON tags `time_labels` and `bands` list the axes. Each time is an ISO date
(`"2024-06-15"`) or an ISO interval of dates (`"2024-06-01/2024-06-30"`); sow's window keys
(biweekly `2024_bw10`, monthly `2024_m06`, daily `2024_d153`) read as their dates. Labelers name dates, never step
numbers. A JSON tag `qc` of the form
`{"2024-06-01/2024-06-30": {"valid_frac": 0.97, "n_scenes": 4}, ...}`, keyed by the file's own
time labels, ranks the dates and adds a `scenes` column to the labelers' table.

## Source classes

`dira_examples/datasets/` declares what some sensors' bands mean. Build one of these classes in
`dira/pipeline.py` instead of the plain `RasterDataset`, and the agents see canonical band
names, physical units, the right true color and a fixed stretch.

| `dataset` | Class | Bands | Units | True color | Stretch |
|---|---|---|---|---|---|
| `sentinel2` | `Sentinel2` | `b01`..`b12`, `b8a`, `scl` | reflectance 0..1 (DN / 10000) | b04, b03, b02 | 0 to 0.3 |
| `sentinel1` | `Sentinel1` | `vv`, `vh`, `hh`, `hv` | backscatter in dB | grayscale vv | -25 to 0 |
| `landsat8`, `landsat9` | `Landsat8`, `Landsat9` | `coastal`, `blue`, `green`, `red`, `nir`, `swir1`, `swir2`, `thermal`, `qa_pixel` | reflectance 0..1, kelvin | red, green, blue | 0 to 0.3 |
| `landsat7`, `landsat5`, `landsat4` | `Landsat7`, ... | same names, TM/ETM+ numbering | same | same | same |

The file's band descriptions may use the sensor's own names (`B04`, `SR_B4`, `VV`) or common
aliases (`red`, `nir`); a file with fewer bands than the sensor has is fine. Landsat gets
sensor-neutral names, so `(nir - red) / (nir + red)` works on every Landsat.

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
    all_bands = {"blue": "blue 490 nm", "green": "green 565 nm", "red": "red 665 nm", "nir": "NIR 865 nm"}
    aliases = {"b1": "blue", "b2": "green", "b3": "red", "b4": "nir"}
    true_color = ("red", "green", "blue")
    stretch = (0.0, 0.3)
    scale = 1e-4  # planes() = raw * scale + offset; a float for all bands or a dict per band
    nodata = 0
    blurb = "PlanetScope surface reflectance (0 to 1), 3 m."
```

Put it in `dira/pipeline.py` and build it there. Override `planes(arr)` only for a non-linear
encoding, such as a Sentinel-2 stack quantized to uint8 (reflectance `(q - 1) / 254`, 0 for no
data):

```python
class S2Stack(Sentinel2):  # from dira_examples.datasets.sentinel
    def planes(self, arr):
        out = (arr.astype(np.float32) - 1.0) / 254
        out[arr == 0] = np.nan
        return out
```

Sentinel-1 shows the false-colour option: set `true_color = ("vv", "vh", "vv")`.

For data that is not one GeoTIFF, subclass `dira.Dataset` directly: declare `description` and
`bands`, and implement `read(lon, lat, width_m, bands=None, time_indices=None, px=None)`. The
side of the labeled square is not a dataset's: the pipeline sets it (`Pipeline.unit_m`).
A secondary dataset (a basemap, another period or region) needs nothing more; the pipeline's own
imagery also declares `crs` and `bounds` (west, south, east, north), the region the labelers'
views split; DIRA lays no grid over it. The `dira://contracts` resource has a complete example.
