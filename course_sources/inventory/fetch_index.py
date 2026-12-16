"""Re-fetch only the public source indexes listed in the metadata release."""
import csv, json, time, hashlib, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent
cache = root/'raw'
cache.mkdir(exist_ok=True)
with (root/'catalog/snapshots.csv').open(encoding='utf-8-sig') as f:
    sources = list(csv.DictReader(f))
failures = []
for row in sources:
    name, url = row['local'], row['url']
    if Path(name).name != name or not url.startswith('https://'):
        raise ValueError(name)
    path = cache/name
    if not path.exists():
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(url,timeout=35) as response:
                path.write_bytes(response.read())
        except OSError as exc:
            failures.append([name,str(exc)])
            continue
    if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
        failures.append([name,'content changed'])
if failures:
    print(json.dumps(failures,indent=2))
    raise SystemExit("Source drift or missing pages. Keep the frozen index for exact replication. Rebuild only in a new version.")
print('All source page hashes matched.')
