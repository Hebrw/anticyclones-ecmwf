import json
from pathlib import Path

import numpy as np
from PIL import Image
from eccodes import (
    codes_grib_new_from_file,
    codes_get,
    codes_get_array,
    codes_get_values,
    codes_release,
)

SOURCE = Path("data")
OUTPUT = Path("public")
OUTPUT.mkdir(parents=True, exist_ok=True)


def convert(filename, parameter, offset, scale):
    with open(SOURCE / filename, "rb") as f:
        gid = codes_grib_new_from_file(f)

        if gid is None:
            raise RuntimeError("Fichier GRIB2 vide")

        try:
            w = codes_get(gid, "Ni")
            h = codes_get(gid, "Nj")

            date = codes_get(gid, "dataDate")
            time = codes_get(gid, "dataTime")
            step = codes_get(gid, "endStep")

            values = np.asarray(
                codes_get_values(gid),
                dtype=np.float64
            )

            lat = np.asarray(
                codes_get_array(gid, "latitudes")
            )

            lon = np.asarray(
                codes_get_array(gid, "longitudes")
            )

            lon = (lon + 180) % 360 - 180

            order = np.lexsort((lon, -lat))

            values = values[order].reshape(h, w)

            if parameter == "T850":
                values = values - 273.15
                unit = "C"

            elif parameter == "MSLP":
                values = values / 100.0
                unit = "hPa"

            valid = np.isfinite(values)
            valid &= np.abs(values) < 1e10

            if not np.any(valid):
                raise RuntimeError("Aucune valeur valide")

            raw = np.zeros((h, w), dtype=np.uint16)

            raw[valid] = np.clip(
                np.rint(
                    (values[valid] + offset) * scale
                ),
                1,
                65535
            ).astype(np.uint16)

            pixels = np.zeros(
                (h, w, 3), dtype=np.uint8
            )

            pixels[:, :, 0] = raw >> 8
            pixels[:, :, 1] = raw & 255

            target = OUTPUT / f"{parameter}.webp"

            Image.fromarray(pixels).save(
                target,
                format="WEBP",
                lossless=True,
                quality=100,
                method=6
            )

            decoded = np.asarray(
                Image.open(target).convert("RGB")
            )

            if not np.array_equal(decoded, pixels):
                raise RuntimeError("Encodage non conforme")

            metadata = {
                "parameter": parameter,
                "file": target.name,
                "width": int(w),
                "height": int(h),
                "bounds": [
                    float(lat.min()),
                    float(lon.min()),
                    float(lat.max()),
                    float(lon.max())
                ],
                "offset": offset,
                "scale": scale,
                "unit": unit,
                "date": int(date),
                "time": int(time),
                "step": int(step),
                "minimum": float(values[valid].min()),
                "maximum": float(values[valid].max())
            }

            print(json.dumps(metadata, indent=2))

            return metadata

        finally:
            codes_release(gid)


catalogue = {
    "model": "ECMWF IFS",
    "source": "ECMWF Open Data",
    "licence": "CC BY 4.0",
    "resolution": 0.25,
    "grids": {
        "T850": convert(
            "t850.grib2", "T850", 100, 100
        ),
        "MSLP": convert(
            "mslp.grib2", "MSLP", 0, 50
        )
    }
}

with open(
    OUTPUT / "catalogue.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(catalogue, f, indent=2)

print("Conversion ECMWF terminee")
