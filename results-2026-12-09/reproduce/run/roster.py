"""Define eligibility before extracting features. Input filenames follow the pinned deposit."""
from pathlib import Path
import json,hashlib
root=Path.home()/'repo'
out=Path.home()/'study'
out.mkdir(exist_ok=True)
# Chronological eligibility is fixed by the deposited Computing Antiquity selection.
# Only authorship and transmission distinguish these two sensitivity rosters.
excluded={
 'Brutus':'Correspondence with multiple speaking parties.',
 'Chion of Heraclea':'Fictional correspondence attributed to Chion.'}
conditional={
 'Scymnus':'The Periegesis is transmitted under disputed authorship.',
 'Cebes':'The Tablet is an anonymous work attributed to Cebes.',
 'Comarius':'The alchemical work is transmitted under uncertain authorship.',
 'Didymus Chalcenterus':'The identification of the Didymus named in the mensuration text is uncertain.',
 'Longinus':'On the Sublime survives under disputed historical attribution.',
 'Tryphon':'Authorship of the transmitted treatise on tropes is disputed.'}
remove={
 ('Bion of Phlossa','Wedding Song of Achilles and Deidamia'):'Anonymous epithalamium.',
 ('Chariton','On the sublime'):'Not attributed to this author in the screened rosters.',
 ('Dionysius of Halicarnassus','The Art of Rhetoric'):'Pseudo-Dionysian collection.',
 ('Musonius Rufus','Spurious Letters'):'Explicitly spurious correspondence in the source edition.'}
uncertain={
 ('Bion of Phlossa','Lament for Adonis'):'Authorship of the transmitted lament is disputed.',
 ('Pedianus Discorides','On Simples'):'Disputed attribution to Dioscorides.',
 ('Philo of Alexandria','On the Eternity of the World'):'Disputed attribution in the Philonic tradition.'}
heron={'The Pneumatics','Automata','Metrica','On the Dioptra','Belopoeica'}
def status(a,f):
 if a in excluded:return 'excluded',excluded[a]
 if (a,f) in remove:return 'excluded',remove[a,f]
 if a=='Clement of Rome' and f!='First Epistle of Clement':return 'excluded','Second Clement or a later pseudo-Clementine work.'
 if a=='Heron of Alexandria' and f not in heron:return 'expanded','Additional items transmitted in the Heronian collection, including extracts and works with uncertain transmission.'
 if (a,f) in uncertain:return 'expanded',uncertain[a,f]
 if a in conditional:return 'expanded',conditional[a]
 return 'core','Retained under the received attribution and the database date filter.'
def main():
 orig=json.loads((root/'results-2026-03-28/author_features_summary.json').read_text())['authors']
 rows=[]
 for a in sorted(orig+['Anubio','Crateuas','Dorotheus of Sidon','Mithridates IV of Pontus']):
  for f in sorted((root/a).glob('*.txt')):
   s,v=status(a,f.stem)
   rows.append(dict(author=a,file=f.name,status=s,reason=v,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
 (out/'roster.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
