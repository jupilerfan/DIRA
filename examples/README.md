# Examples

Parts that earlier versions of DIRA shipped as built-ins. They show one way to write each part
of the loop. They are not defaults, and nothing installs them: paste what you need into your
own `dira/pipeline.py` and change it for your task. A run keeps a copy of that one file, so
keep your parts in it.

| Part | Example | What it does |
|---|---|---|
| Dataset | `dira_examples/raster.py` | One GeoTIFF, static or a time-major stack, read from a tiled COG copy. |
| Dataset | `dira_examples/tiles.py` | A folder of GeoTIFF tiles on one pixel lattice, fetched as they arrive. |
| Dataset | `dira_examples/datasets/` | Sentinel-2, Sentinel-1 and Landsat 4 to 9: band names, physical units, true color. |
| Encoder | `dira_examples/encoders/pixels.py` | Each band's mean and standard deviation in a unit, and the mean over its 3 x 3 neighbours. |
| Encoder | `dira_examples/encoders/stack.py` | The features of several encoders side by side. |
| Encoder | `dira_examples/encoders/external.py` | Features that another process writes, for encoders that need PyTorch. |
| Trainer | `dira_examples/trainers.py` | A scikit-learn random forest. |
| Samplers | `dira_examples/samplers/judge.py` | Every few iterations a VLM (`ctx.ask`) reviews views of the map and posts regions to search, with hints. |
| Samplers | `dira_examples/samplers/mistake.py` | Labeled units the map disagrees with, sent back once as plain label tasks. |
| Samplers | `dira_examples/samplers/uncertainty.py` | The least certain units of each predicted class, spaced apart. |
| Samplers | `dira_examples/samplers/diversity.py` | The unit nearest each k-means cluster of the open units. |
| World | `dira_examples/demo.py` | A synthetic GeoTIFF of four land-cover regions and a project for it. |

`pipelines/` holds whole `pipeline.py` files that connect them: one GeoTIFF, a Sentinel-2
image, a folder of tiles, and one GeoTIFF labeled only at given sites, without a map. To run one as it is, clone this repository and register the
server with `examples/` on its `PYTHONPATH`, for example
`claude mcp add dira -e PYTHONPATH=/path/to/DIRA/examples -- dira serve`.

These files have no tests of their own. The contracts they follow are in `dira://contracts`.
