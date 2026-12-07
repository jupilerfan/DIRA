# Examples

These files show one way to write each part
of the loop. They are not defaults, and nothing installs them: paste what you need into your
own `dira/pipeline.py` and change it for your task. A run keeps a copy of that one file, so
keep your parts in it.

| Part | Example | What it does |
|---|---|---|
| Dataset | `dira_examples/raster.py` | One GeoTIFF, static or a time-major stack, read from a tiled COG copy. |
| Dataset | `dira_examples/datasets/` | Sentinel-2, Sentinel-1 and Landsat 8: band names, physical units, true color. See [datasets.md](datasets.md). |
| Encoder | `dira_examples/encoders/pixels.py` | Each band's mean and standard deviation in a map pixel, and the mean over its 3 x 3 neighbors. |
| Trainer | `dira_examples/trainers.py` | A scikit-learn random forest. |
| Samplers | `dira_examples/samplers/judge.py` | Every few iterations a VLM (`ctx.ask`) reviews views of the map and picks cells to label next. |
| Samplers | `dira_examples/samplers/disagreement.py` | Labeled places the map disagrees with, sent back once as plain label tasks. |
| Samplers | `dira_examples/samplers/uncertainty.py` | The mapped places the map is least sure of. |

`pipelines/` holds whole `pipeline.py` files that connect them: one GeoTIFF and a Sentinel-2
image. To run one as it is, see
[CONTRIBUTING.md](../CONTRIBUTING.md#try-your-change-on-a-real-run).

To label only, without a map, drop the encoder and trainer from `pipelines/geotiff.py` and give
a sampler that returns the places to label. Set `unit_m` too, the side of the labeled square,
since no encoder sets it.

The contracts they follow are in `dira://contracts`.
