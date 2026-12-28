"""Shared, dependency-light experiment definitions for preprocessing and v1.6 augmentation."""

FACTORIAL_CONDITIONS = {
    "C0_none": {"geom": False, "photo": False, "noise": False},
    "C1_geom": {"geom": True, "photo": False, "noise": False},
    "C2_photo": {"geom": False, "photo": True, "noise": False},
    "C3_noise": {"geom": False, "photo": False, "noise": True},
    "C4_geom_photo": {"geom": True, "photo": True, "noise": False},
    "C5_geom_noise": {"geom": True, "photo": False, "noise": True},
    "C6_photo_noise": {"geom": False, "photo": True, "noise": True},
    "C7_all": {"geom": True, "photo": True, "noise": True},
}

PREPROCESS_PROFILES = {
    "p_base": {"crop_mode": "letterbox", "intensity_mode": "none"},
    "p_square": {"crop_mode": "square", "intensity_mode": "none"},
    "p_percentile": {"crop_mode": "letterbox", "intensity_mode": "percentile"},
    "p_robust_z": {"crop_mode": "letterbox", "intensity_mode": "robust_z"},
    "p_nyul": {"crop_mode": "letterbox", "intensity_mode": "nyul"},
    "p_hp_sigma3": {
        "crop_mode": "letterbox",
        "intensity_mode": "gaussian_highpass",
        "highpass_sigma": 3.0,
    },
    "p_hp_sigma5": {
        "crop_mode": "letterbox",
        "intensity_mode": "gaussian_highpass",
        "highpass_sigma": 5.0,
    },
    "p_hp_sigma7": {
        "crop_mode": "letterbox",
        "intensity_mode": "gaussian_highpass",
        "highpass_sigma": 7.0,
    },
    "p_hp_sigma15": {
        "crop_mode": "letterbox",
        "intensity_mode": "gaussian_highpass",
        "highpass_sigma": 15.0,
    },
    "p_hp_sigma20": {
        "crop_mode": "letterbox",
        "intensity_mode": "gaussian_highpass",
        "highpass_sigma": 20.0,
    },
}

