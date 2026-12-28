# RAECO

**A novel physics-guided method for correcting Rayleigh-scattering-related land adjacency effects in satellite water-color retrievals**

This repository provides the code and pretrained model for estimating Rayleigh-scattering-related land adjacency effects. The predicted correction factors can be incorporated into existing atmospheric correction algorithms and used in radiative transfer studies to investigate adjacency effects under different environmental and observation conditions.

## 1. Requirements

Install the required Python packages:

```bash
pip install numpy pandas rasterio catboost scikit-learn
```

Extract `cat_model.zip` in the `RAECO_MODELS` directory before running the script. Organize the script and model files as follows:

```text
RAECO/
├── RAECO_predict.py
├── README.md
└── RAECO_MODELS/
    ├── cat_model.json
    ├── cat_input_scaler.pkl
    └── cat_output_scaler.pkl
```

## 2. Input data

All input variables should be provided as spatially aligned GeoTIFF files with identical dimensions, coordinate reference systems, and affine transforms.

| Variable | Description | Bands | Unit |
|---|---|---:|---|
| `albedo` | Mean surrounding-land reflectance | 9 | Dimensionless |
| `d1d2` | Distances to the two riverbanks ($d_1$ and $d_2$) | 2 | m |
| `width` | River width | 1 | m |
| `rca` | Relative river cross-section angle ($\beta$) | 1 | ° |
| `sza` | Solar zenith angle | 1 | ° |
| `vza` | Viewing zenith angle | 1 | ° |
| `phi` | Relative azimuth angle | 1 | ° |
| `pressure` | Surface atmospheric pressure | 1 | hPa |
| `tau` | Pressure-adjusted Rayleigh optical thickness | 9 | Dimensionless |

The spectral order of the nine-band rasters is:

```text
B1, B2, B3, B4, B5, B6, B7, B8, B8A
```

Land reflectance should be expressed as fractional values. The definitions, derivation, and applicable ranges of the input parameters are described in the associated paper.

## 3. Usage

Edit the configuration block at the end of `RAECO_predict.py` to specify the input files, model directory, satellite platform, and output path.

Rayleigh optical thickness can be specified in two ways:

- **Surface pressure:** Provide `pressure`, set `sensor` to `"A"` or `"B"` for Sentinel-2A or Sentinel-2B, respectively, and set `tau = None`.
- **Rayleigh optical thickness:** Provide the pressure-adjusted `tau` raster and set both `pressure` and `sensor` to `None`.

Run the script:

```bash
python RAECO_predict.py
```

The script uses CPU prediction by default and supports GPU acceleration.

## 4. Output

The script generates a nine-band GeoTIFF containing pixelwise correction factors in the spectral order specified above. Divide the output values by 100 to obtain the dimensionless correction factor ($C_{\mathrm{RAE}}$) defined in the paper.

Values of $C_{\mathrm{RAE}}$ greater than or less than 1 indicate an increase or decrease in Rayleigh-related radiance, respectively, relative to the corresponding water-only background.

The Rayleigh-related radiance under land–water background conditions can be estimated as:

$$
L_{\mathrm{r,AE}}=C_{\mathrm{RAE}}L_{\mathrm{r,0}},
$$

where $L_{\mathrm{r,0}}$ is the Rayleigh-related radiance under the corresponding water-only background condition.

## 5. Notes

- Predictions are performed for pixels with nonzero first-band surrounding-land reflectance, river widths greater than 30 m, distances to both riverbanks greater than 10 m, and distance-to-width ratios between 0.000953 and 0.999 (exclusive).
- Invalid or excluded pixels are assigned a NoData value of −9999.
- For large images, input rasters can be cropped to the region of interest to reduce memory consumption.

## 6. Citation and contact

*RAECO: A novel physics-guided method for correcting Rayleigh-scattering-related land adjacency effects in satellite water-color retrievals* (under review).

Full bibliographic information will be provided upon publication.

For questions or further information, please contact:

**Email:** dianazhao0105@gmail.com

## 7. License

The code and pretrained model are licensed under the
[CC BY-NC 4.0 License](LICENSE).

Commercial use requires prior written permission from
the copyright holder(s).
