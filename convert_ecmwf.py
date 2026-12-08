import json
import shutil
from pathlib import Path
from datetime import datetime, timedelta, timezone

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

PARAMETERS = {
    "T850": {
        "source": "t850.grib2",
        "offset": 100,
        "scale": 100,
        "unit": "C"
    },
    "T2M": {
        "source": "t2m.grib2",
        "offset": 100,
        "scale": 100,
        "unit": "C"
    },
    "MSLP": {
        "source": "mslp.grib2",
        "offset": 0,
        "scale": 50,
        "unit": "hPa"
    }
}


def convert(parameter, config):
    results = {}
    folder = OUTPUT / parameter
    folder.mkdir(parents=True, exist_ok=True)

    offset = config["offset"]
    scale = config["scale"]

    with open(SOURCE / config["source"], "rb") as f:

        while True:
            gid = codes_grib_new_from_file(f)

            if gid is None:
                break

            try:
                w = int(codes_get(gid, "Ni"))
                h = int(codes_get(gid, "Nj"))

                date = int(codes_get(gid, "dataDate"))
                time = int(codes_get(gid, "dataTime"))
                step = int(codes_get(gid, "endStep"))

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

                valid = np.isfinite(values)
                valid &= np.abs(values) < 1e10

                if parameter in ("T850", "T2M"):
                    values = values - 273.15
                else:
                    values = values / 100.0

                if not np.any(valid):
                    raise RuntimeError("Grille vide")

                encoded = np.rint(
                    (values[valid] + offset) * scale
                )

                if np.any(encoded < 1) or np.any(encoded > 65535):
                    raise RuntimeError(
                        "Valeur hors plage encodage"
                    )

                raw = np.zeros(
                    (h, w), dtype=np.uint16
                )

                raw[valid] = encoded.astype(np.uint16)

                pixels = np.zeros(
                    (h, w, 3), dtype=np.uint8
                )

                pixels[:, :, 0] = raw >> 8
                pixels[:, :, 1] = raw & 255

                filename = f"{step:03d}.webp"
                target = folder / filename

                Image.fromarray(pixels).save(
                    target,
                    format="WEBP",
                    lossless=True,
                    quality=100,
                    method=4
                )

                with Image.open(target) as image:
