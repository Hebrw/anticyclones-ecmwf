import json
import os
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
                    decoded = np.asarray(
                        image.convert("RGB")
                    )

                if not np.array_equal(decoded, pixels):
                    raise RuntimeError(
                        "Encodage WebP non conforme"
                    )

                run = datetime.strptime(
                    f"{date}{time:04d}",
                    "%Y%m%d%H%M"
                ).replace(tzinfo=timezone.utc)

                valid_time = run + timedelta(hours=step)

                if step in results:
                    raise RuntimeError(
                        "Echeance dupliquee"
                    )

                results[step] = {
                    "parameter": parameter,
                    "file": f"{parameter}/{filename}",
                    "width": w,
                    "height": h,
                    "bounds": [
                        float(lat.min()),
                        float(lon.min()),
                        float(lat.max()),
                        float(lon.max())
                    ],
                    "offset": offset,
                    "scale": scale,
                    "unit": config["unit"],
                    "date": date,
                    "time": time,
                    "step": step,
                    "run": run.isoformat(),
                    "validTime": valid_time.isoformat(),
                    "minimum": float(values[valid].min()),
                    "maximum": float(values[valid].max())
                }

                print(
                    f"{parameter} +{step}h : OK",
                    flush=True
                )

            finally:
                codes_release(gid)

    if not results:
        raise RuntimeError(
            f"Aucune grille pour {parameter}"
        )

    return results


t850 = convert("T850", PARAMETERS["T850"])
mslp = convert("MSLP", PARAMETERS["MSLP"])

t2m = convert("T2M", PARAMETERS["T2M"])

if not (set(t850) == set(mslp) == set(t2m)):
    raise RuntimeError(
        "Echeances T850, T2M et MSLP differentes"
    )

steps = sorted(t850)

runs = {
    grid["run"]
    for grids in (t850, mslp, t2m)
    for grid in grids.values()
}

if len(runs) != 1:
    raise RuntimeError("Runs ECMWF differents")

if 0 not in steps:
    raise RuntimeError("Echeance initiale absente")

# Compatibilite avec le prototype V2

grids = {}

for parameter, results in (
    ("T850", t850),
    ("MSLP", mslp),
    ("T2M", t2m)
):
    first = results[0].copy()

    shutil.copyfile(
        OUTPUT / first["file"],
        OUTPUT / f"{parameter}.webp"
    )

    first["file"] = f"{parameter}.webp"
    grids[parameter] = first


catalogue = {
    "model": "ECMWF AIFS" if os.environ.get("MODEL") == "aifs" else "ECMWF IFS",
    "source": "ECMWF Open Data",
    "licence": "CC BY 4.0",
    "resolution": 0.25,
    "run": t850[0]["run"],
    "steps": steps,
    "grids": grids,
    "forecast": [
        {
            "step": step,
            "validTime": t850[step]["validTime"],
            "T850": t850[step],
            "MSLP": mslp[step],
            "T2M": t2m[step]
        }
        for step in steps
    ]
}

with open(
    OUTPUT / "catalogue.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(catalogue, f, indent=2)

print(
    f"Conversion terminee : {len(steps)} echeances"
)
