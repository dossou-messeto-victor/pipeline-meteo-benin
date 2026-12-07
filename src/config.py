"""Configuration : chemins, fuseau horaire et villes cibles."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
TZ = "Africa/Porto-Novo"
WET_THRESHOLD_MM = 1.0  # un jour est « pluvieux » à partir de 1 mm

# ville: (latitude, longitude, altitude approximative en m)
CITIES = {
    "Cotonou": (6.37, 2.43, 5),
    "Porto-Novo": (6.50, 2.60, 20),
    "Abomey": (7.18, 1.99, 180),
    "Parakou": (9.34, 2.63, 350),
    "Djougou": (9.71, 1.67, 440),
    "Natitingou": (10.30, 1.38, 460),
}
