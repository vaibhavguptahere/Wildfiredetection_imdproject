from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')

DATA = ROOT / 'data'
RAW = DATA / 'raw'
RASTERS = RAW / 'sentinel'
PATCHES = DATA / 'patches'
OUT = ROOT / 'outputs'
MODELS = ROOT / 'models'

for p in (RASTERS, PATCHES, OUT, MODELS):
    p.mkdir(parents=True, exist_ok=True)

GEE_PROJECT = os.getenv('GEE_PROJECT', '')
FIRMS_MAP_KEY = os.getenv('FIRMS_MAP_KEY', '')

PATCH_SIZE = 64
BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
INDICES = ['NDFI', 'NBR', 'NDVI']
CHANNELS = BANDS + INDICES
CLASSES = ['clear', 'smoke', 'cloud', 'fire']
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

SEED = 42
REGIONS = {
    'garhwal': [78.5, 29.5, 80.5, 31.0],
    'kumaon': [79.0, 28.5, 80.5, 30.5],
    'terai': [78.5, 28.5, 80.0, 29.5]
}
START_DATE = '2019-01-01'
END_DATE = '2024-01-01'
