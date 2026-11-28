"""Download recent FIRMS detections as reference points; not four-class labels."""
import requests
import pandas as pd
from .config import FIRMS_MAP_KEY, RAW, REGIONS


def main():
    if not FIRMS_MAP_KEY:
        raise SystemExit('Set FIRMS_MAP_KEY in .env first.')
    folder = RAW / 'firms'
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, (w, s, e, n) in REGIONS.items():
        url = f'https://firms.modaps.eosdis.nasa.gov/api/area/csv/{FIRMS_MAP_KEY}/VIIRS_SNPP_NRT/{w},{s},{e},{n}/10'
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        path = folder / f'{name}_latest.csv'
        path.write_bytes(r.content)
        try:
            df = pd.read_csv(path)
            df['region'] = name
            frames.append(df)
            print(name, len(df), 'detections')
        except pd.errors.EmptyDataError:
            print(name, 'no detections returned')
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(folder / 'all_regions_latest.csv', index=False)
    print('This endpoint returns recent detections only. Use the FIRMS archive/API for historical events.')


if __name__ == '__main__':
    main()
