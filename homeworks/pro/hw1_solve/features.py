import numpy as np
import pandas as pd


def clean_specs(frame):
    data = frame.copy()
    number = r"(\d+(?:\.\d+)?)"
    for column in ["mileage", "engine", "max_power"]:
        data[column] = data[column].astype("string").str.extract(number, expand=False).astype(float)

    text = data["torque"].astype("string").str.lower().str.replace(",", "", regex=False)
    torque = text.str.extract(r"^\s*" + number, expand=False).astype(float)
    kgm = text.str.contains("kgm", na=False) & ~text.str.match(r"^\s*\d+(?:\.\d+)?\s*nm", na=False)
    data["torque"] = torque.where(~kgm, torque * 9.80665)

    rpm = text.str.extract(r"(?:@|\bat\b|/)\s*" + number + r"(?:\s*(\+/-|[-~])\s*" + number + r")?")
    start, end = rpm[0].astype(float), rpm[2].astype(float)
    data["max_torque_rpm"] = end.fillna(start).mask(rpm[1].eq("+/-").fillna(False), start + end)
    return data


def brand(names):
    names = names.astype("string").str.strip()
    return names.str.extract(r"^(Land Rover|\S+)", expand=False).astype(object).where(names.notna(), np.nan)


def model_features(raw, extra=False, with_model=False):
    data = clean_specs(raw)
    for column in ["year", "km_driven", "seats"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if extra:
        age = 2020 - data["year"]
        data["age_squared"] = age ** 2
        data["age_power"] = age * data["max_power"]
        data["power_per_litre"] = 1000 * data["max_power"] / data["engine"].replace(0, np.nan)
        data["log_km"] = np.log1p(data["km_driven"])
    if with_model:
        name = data["name"].astype("string").str.strip()
        model = name.str.extract(r"^((?:Land Rover|\S+)\s+\S+)", expand=False)
        data["model"] = model.astype(object).where(model.notna(), np.nan)
    data["name"] = brand(data["name"])
    return data
