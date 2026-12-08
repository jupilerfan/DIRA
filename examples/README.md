# Examples

Each example runs one use case of the DIRA paper on real imagery, in light mode: a map example
labels with 12 labelers for 2 iterations, a labeling example sends one labeler to each site once.

```sh
uv run python -m examples.run
uv run python -m examples.run kansas
```

A run downloads its data once from `https://opendata.aiforgood.ai/dira/examples/v1/` into
`~/.cache/dira/examples/`, runs DIRA with GitHub Copilot CLI and GPT-6.2 Astra at high effort,
scores the map or the labels against truth that the labelers never see, and writes
`examples-out/<case>-<seed>/report/summary.md` with its score next to the paper's.
`--runner`, `--model` and `--effort` pick another CLI or model.

| Case | Task | Score | Paper |
|---|---|---|---|
| `iowa` | Map corn and soybean, Dallas County, Iowa | macro F1 | 0.956 |
| `kansas` | Map 4 crops, McPherson County, Kansas | macro F1 | 0.882 |
| `california` | Map almonds, grapes and alfalfa, Kern County, California | macro F1 | 0.885 |
| `flevoland` | Map 9 crops, Flevoland, Netherlands | macro F1 | 0.660 |
| `marchfeld` | Map 7 crops, Marchfeld, Austria | macro F1 | 0.380 |
| `tagus` | Map 8 crops, Tagus valley, Portugal | macro F1 | 0.437 |
| `lower_hutt` | Map buildings in 0.3 m aerial photos, Lower Hutt, New Zealand | building IoU | 0.519 |
| `lucas` | Label the crop at 72 LUCAS survey points in Germany, France and Spain | class-averaged accuracy | 0.75 |
| `dynamic_world` | Label land cover at 27 Dynamic World expert points | class-averaged accuracy | 0.87 |
| `linz_tiles` | Outline every building in 6 aerial tiles, Lower Hutt | F1 at IoU 0.5 | 0.814 |

With Copilot, each labeling job is one premium request: a map example uses 24 and takes 4 to 7
minutes, a labeling example uses one per site and takes 1 to 4 minutes.

The map scores of the paper come from 5 runs of 12 labelers x 9 iterations, read after 2
iterations. The labeling scores come from the paper's label studies. These examples use simpler
parts than the paper (a random forest instead of XGBoost, no held-out tiles), and light runs vary,
so expect scores near the paper's, not the same numbers.

## The parts

Copy what you need into your own `dira/pipeline.py`. A run keeps a copy of that one file, so
keep your parts in it. DIRA's `contracts` tool says what each part must provide.

| Part | File | What it does |
|---|---|---|
| Dataset | `parts/raster.py` | One GeoTIFF, static or a time-major stack, read from a tiled COG copy. |
| Dataset | `parts/sentinel.py` | Sentinel-2 band names, reflectance 0 to 1 and true color on top of `raster.py`. |
| Dataset | `parts/chips.py` | Many small GeoTIFFs in one CRS, each read where it lies. |
| Encoder | `parts/tessera.py` | Precomputed TESSERA embeddings, 128 for each 10 m pixel. |
| Encoder | `parts/pixels.py` | Each band's mean and standard deviation in a map pixel, and the mean over its 3 x 3 neighbors. |
| Trainer | `parts/trainers.py` | A scikit-learn random forest. |
| Sampler | `parts/uncertainty.py` | The mapped places the map is least sure of. |
| Sampler | `parts/sites.py` | A fixed list of sites, for labeling without a map. |

`pipelines/` connects them: `crops.py` for the six crop maps, `buildings.py` for the building
map and `sites.py` for the three labeling examples.

## Data

The data comes from public sources, cut and changed by Microsoft for these examples. Each zip
holds a `LICENSE.md` with its sources, licenses and notices; [LICENSES.md](LICENSES.md) lists
them all. The data is not covered by the MIT license of DIRA.
