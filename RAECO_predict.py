
"""
RAECO: Rayleigh-scattering-related land adjacency effect prediction.

Predict pixelwise correction factors for atmospheric correction
applications and radiative transfer studies.
"""

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import rasterio
from catboost import CatBoostRegressor


BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A")

FEATURES = (
    "sza", "vza", "phi", "ratio", "ratio_2",
    "left", "right", "width", "albedo", "angle", "tau"
)

# Rayleigh optical thickness at standard atmospheric pressure.
TAU_SEA_LEVEL = {
    "A": (0.235600, 0.155800, 0.090550, 0.044980, 0.035530,
          0.028970, 0.023160, 0.018530, 0.015490),
    "B": (0.236600, 0.156300, 0.091150, 0.044890, 0.035590,
          0.029200, 0.023530, 0.018510, 0.015540),
}

NODATA = -9999.0


def load_inputs(args):
    """Read input rasters."""

    inputs = {
        key: getattr(args, key)
        for key in ("albedo", "d1d2", "width", "rca", "sza", "vza", "phi")
    }
    if args.tau is not None:
        inputs["tau"] = args.tau
    else:
        inputs["pressure"] = args.pressure

    expected = {
        "albedo": 9, "d1d2": 2, "width": 1, "rca": 1,
        "sza": 1, "vza": 1, "phi": 1, "tau": 9, "pressure": 1
    }

    arrays, invalid = {}, {}
    reference = None

    for key, path in inputs.items():
        with rasterio.open(path) as src:
            if src.count != expected[key]:
                raise ValueError(f"{key}: expected {expected[key]} bands, found {src.count}")

            grid = (src.width, src.height, src.transform, src.crs)
            if reference is None:
                reference = grid
                profile = src.profile.copy()
            elif grid != reference:
                raise ValueError(f"{key}: raster grid differs from albedo")

            data = src.read().astype(np.float64)
            mask = src.read_masks() == 0

            if src.nodata is not None and np.isfinite(src.nodata):
                mask |= data == src.nodata

            arrays[key] = data
            invalid[key] = mask | ~np.isfinite(data)

    return arrays, invalid, profile


def valid_pixels(data, invalid):
    """Screen valid pixels and calculate geometric parameters."""

    valid = np.ones(data["width"].shape[1:], dtype=bool)
    for bad in invalid.values():
        valid &= ~np.any(bad, axis=0)

    valid &= data["albedo"][0] != 0

    # Convert metres to kilometres.
    width = data["width"][0] / 1000.0
    d1 = data["d1d2"][0] / 1000.0
    d2 = data["d1d2"][1] / 1000.0

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio1, ratio2 = d1 / width, d2 / width

    valid &= (
        (width > 0.03) & (d1 > 0.01) & (d2 > 0.01)
        & (ratio1 > 0.000953) & (ratio1 < 0.999)
        & (ratio2 > 0.000953) & (ratio2 < 0.999)
    )

    return valid, width, d1, d2, ratio1, ratio2


def predict(args):
    """Predict correction factors and export a nine-band GeoTIFF."""

    if args.chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if args.task_type not in ("CPU", "GPU"):
        raise ValueError("task_type must be 'CPU' or 'GPU'")
    if (args.tau is None) == (args.pressure is None):
        raise ValueError("Provide exactly one of tau and pressure")
    if args.tau is None and args.sensor not in TAU_SEA_LEVEL:
        raise ValueError("Set sensor to 'A' or 'B' when using pressure")
    if args.tau is not None and args.sensor is not None:
        raise ValueError("Set sensor to None when using tau")

    # Load the pretrained model and scalers.
    model = CatBoostRegressor()
    model.load_model(str(args.model_dir / "cat_model.json"), format="json")

    with (args.model_dir / "cat_input_scaler.pkl").open("rb") as f:
        input_scaler = pickle.load(f)
    with (args.model_dir / "cat_output_scaler.pkl").open("rb") as f:
        output_scaler = pickle.load(f)

    if tuple(input_scaler.feature_names_in_) != FEATURES:
        raise ValueError("Unexpected input scaler feature order")
    if output_scaler.n_features_in_ != 1:
        raise ValueError("Unexpected output scaler dimensions")

    data, invalid, profile = load_inputs(args)
    valid, width, d1, d2, ratio1, ratio2 = valid_pixels(data, invalid)
    rows, cols = np.nonzero(valid)

    print(f"Valid pixels: {rows.size:,}")
    print(f"Prediction device: {args.task_type}")

    profile.update(
        driver="GTiff", count=len(BANDS), dtype="float32",
        nodata=NODATA, compress="deflate", predictor=3
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Bandwise prediction.
    with rasterio.open(args.output, "w", **profile) as dst:
        for b, band in enumerate(BANDS):
            output = np.full(valid.shape, NODATA, dtype=np.float32)

            for start in range(0, rows.size, args.chunk_size):
                r = rows[start:start + args.chunk_size]
                c = cols[start:start + args.chunk_size]

                if args.tau is not None:
                    tau = data["tau"][b, r, c]
                else:
                    tau = TAU_SEA_LEVEL[args.sensor][b] * data["pressure"][0, r, c] / 1013.25

                # Model inputs in the training feature order.
                x = np.column_stack((
                    data["sza"][0, r, c], data["vza"][0, r, c],
                    data["phi"][0, r, c], ratio1[r, c], ratio2[r, c],
                    d1[r, c], d2[r, c], width[r, c],
                    data["albedo"][b, r, c], data["rca"][0, r, c], tau
                ))

                scaled = input_scaler.transform(pd.DataFrame(x, columns=FEATURES))
                raw = model.predict(scaled, task_type=args.task_type)
                factors = output_scaler.inverse_transform(
                    np.asarray(raw, dtype=np.float64).reshape(-1, 1)
                ).ravel()

                if not np.all(np.isfinite(factors)):
                    raise ValueError(f"Non-finite model prediction in {band}")

                output[r, c] = factors.astype(np.float32)

            dst.write(output, b + 1)
            dst.set_band_description(b + 1, band)
            print(f"{band}: {rows.size:,} values written")

    print(f"Saved: {args.output} (100 × C_RAE)")


# User configuration
if __name__ == "__main__":
    settings = SimpleNamespace(
        # Surrounding-land reflectance and river geometry
        albedo=Path(r"INPUT/land_reflectance.tif"),      # 9 bands
        d1d2=Path(r"INPUT/distances_to_banks.tif"),      # 2 bands, m
        width=Path(r"INPUT/river_width.tif"),            # m
        rca=Path(r"INPUT/cross_section_angle.tif"),      # degrees

        # Observation geometry (degrees)
        sza=Path(r"INPUT/solar_zenith.tif"),
        vza=Path(r"INPUT/view_zenith.tif"),
        phi=Path(r"INPUT/relative_azimuth.tif"),

        # Provide either tau (9 bands) or pressure (hPa)
        # When using tau, set pressure and sensor to None
        tau=None,
        pressure=Path(r"INPUT/MERRA2_PS_hPa_on_image_grid.tif"),
        sensor="A",                                    # Sentinel-2A or 2B: "A" or "B"

        # Model and output settings
        model_dir=Path(r"RAECO_MODELS"),
        output=Path(r"OUTPUT/C_RAE.tif"),
        chunk_size=100_000,
        task_type="CPU",                               # "CPU" or "GPU"
    )

    predict(settings)
