"""Inventory archived evidence without rerunning numerical experiments."""
import csv
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]

def main():
    rows=[]
    for path in sorted((ROOT/'data/published').rglob('*')):
        if not path.is_file():continue
        columns=[]
        if path.suffix=='.csv':
            with path.open(encoding='utf-8-sig',newline='') as file:
                columns=next(csv.reader(file),[])
        rows.append(dict(file=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,columns=columns))
    out=ROOT/'outputs/archive_index.json';out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(f'{len(rows)} archived numerical files. Index: {out}')

if __name__=='__main__':main()
