# Notices

DIRA's source code is available under the [MIT license](LICENSE). The README's images include
third-party content, listed below with its license. Credit these sources when you reuse an image
outside this repository.

## `docs/assets/dira-cover.png`

- Aerial view of Kariobangi, the Nairobi River valley, and Dandora, Nairobi, Kenya: drone
  orthomosaic *Dandora Mar-Apr 2026* by the Humanitarian OpenStreetMap Team, licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via
  [OpenAerialMap](https://map.openaerialmap.org/#/36.888,-1.246,15/square/122210233011/69ed845c45781de300a01b24).
  Cropped and resampled. The class mosaic on the left is drawn from this view.
- Building footprints, roads, and river: © [OpenStreetMap](https://www.openstreetmap.org/copyright)
  contributors, available under the Open Database License.
- The DIRA wordmark is set in Cormorant Garamond Light, Copyright 2015 the Cormorant Project
  Authors, licensed under the [SIL Open Font License 1.1](https://openfontlicense.org). The font
  file is not distributed here.
- The Microsoft logo and the AI for Good Lab lockup are Microsoft trademarks. See the README's
  Trademarks section.

## `docs/assets/dira-labeling.gif`

- Imagery: USDA National Agriculture Imagery Program (NAIP), Talbot County, Maryland, 2013. Public
  domain.

## Data that the e2e cases read

The repository holds no imagery or labels for these cases. `e2e/fetch.py` reads them at run time.

- `chesapeake`: USDA NAIP imagery (public domain) and the 1 m land cover of the Chesapeake
  Conservancy Conservation Innovation Center, as published on
  [LILA](https://lila.science/datasets/chesapeakelandcover). Follow its terms there.
- `cdl`: Sentinel-2 composites, which contain modified Copernicus Sentinel data 2025, and the USDA
  NASS Cropland Data Layer (public domain).

## Services and dependencies

- Python dependencies are installed from PyPI under their own licenses and are not redistributed
  here. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists them with their licenses.
