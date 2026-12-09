"""Check roster provenance and eligibility before extraction on Compute Engine."""
import hashlib, json
from collections import Counter
from features import root, out, clean
from method1 import rosters
original=json.loads((root/'results-2026-03-28/all_author_features.json').read_text())
records=json.loads((out/'roster.json').read_text())
assert len(original)==32 and sum(v['text_count'] for v in original.values())==101
counts=Counter(r['author'] for r in records)
assert all(counts[a]==v['text_count'] for a,v in original.items())
assert len(counts)==36 and len(records)==105
for x in records:
 p=root/x['author']/x['file']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256']
 assert 'dat' not in x['reason'].lower() or x['status']=='core'
letters=sorted(p.stem for p in (root/'Paul versus all authors/pauline_letters').glob('*.txt'))
arch=json.loads((root/'results-2026-03-28/paul_vs_authors_analysis.json').read_text())
assert set(letters)==set(arch['paul_letters']) and len(letters)==14
for group,r in rosters().items():
 for a in ['Adamantius','Polemon of Laodicea','Xenophon of Ephesus','Theodosius of Bithynia','Aelius Theon']:
  assert set(r[a])=={x['file'] for x in records if x['author']==a}
 print(group,len(r),'authors,',sum(map(len,r.values())),'works,',sum(len(v)>1 for v in r.values()),'multi-text authors')
print('Verified deposited corpus, restored date-only exclusions, checksums and all fourteen Pauline letters.')
