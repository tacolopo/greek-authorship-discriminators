#!/usr/bin/env python3

import os
import re
import json
import unicodedata
from pathlib import Path
import sys

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from feature_utils import build_feature_spec, compute_discriminative_feature_values


print("Initializing CLTK for Greek lemmatization...")
os.environ['CLTK_INTERACTIVE'] = 'FALSE'
from cltk.nlp import NLP
CLTK_NLP = NLP("grc", suppress_banner=False)
try:
    import spacy
    for name, proc in CLTK_NLP.pipeline.processes.items():
        if hasattr(proc, 'nlp') and hasattr(proc.nlp, 'max_length'):
            proc.nlp.max_length = 10000000
except Exception as e:
    print(f"Warning: Could not set max_length: {e}")
print("CLTK initialized.\n")

class DiscriminatorRobustnessTest:
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.original_discriminators = []
        self.all_author_features = {}
        self.feature_spec = None
        self.perfect_combinations = []
        
    def load_saved_features(self):
        print("Loading saved features for 32 original authors...")
        features_file = self.base_path / 'all_author_features.json'
        
        if not features_file.exists():
            raise FileNotFoundError(f"Features file not found. Run extract_all_author_features.py first!")
        
        with open(features_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for author_name, author_data in data.items():
            self.all_author_features[author_name] = author_data['features']
        
        print(f"✓ Loaded features for {len(self.all_author_features)} authors")
        print(f"  Authors: {', '.join(sorted(self.all_author_features.keys()))}\n")
        
    def load_discriminators(self):
        print("Loading perfect discriminators...")
        with open(self.base_path / 'results' / 'best_discriminative_features.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.original_discriminators = data
        if not self.original_discriminators:
            print("No discriminators found. Skipping robustness test.")
            self.feature_spec = None
            self.has_discriminators = False
            return False
        self.feature_spec = build_feature_spec(self.original_discriminators)
        self.has_discriminators = True
        print(f"✓ Loaded {len(self.original_discriminators)} discriminators\n")
        self.load_perfect_combinations()
        return True
    
    def load_perfect_combinations(self):
        combos_path = self.base_path / 'results' / 'perfect_feature_combinations.json'
        if combos_path.exists():
            with open(combos_path, 'r', encoding='utf-8') as f:
                self.perfect_combinations = json.load(f)
            print(f"✓ Loaded {len(self.perfect_combinations)} perfect discriminator bundles\n")
        else:
            self.perfect_combinations = []
            print("No perfect discriminator bundles found.\n")
        
    def lemmatize_text(self, text, filename=""):
        word_count = len(text.split())
        char_count = len(text)
        
        if char_count > 900000:
            print(f"    Lemmatizing {word_count} words from {filename} (chunking large text: {char_count} chars)...")
            words = text.split()
            chunk_size = 100000
            lemmatized_words = []
            
            for i in range(0, len(words), chunk_size):
                chunk_words = words[i:i+chunk_size]
                chunk_text = ' '.join(chunk_words)
                try:
                    doc = CLTK_NLP.analyze(text=chunk_text)
                    chunk_lemmas = [word.lemma if word.lemma else word.string for word in doc.words]
                    lemmatized_words.extend(chunk_lemmas)
                except Exception as e:
                    lemmatized_words.extend(chunk_words)
            
            print(f"    Lemmatization complete for {filename}")
            return ' '.join(lemmatized_words)
        else:
            print(f"    Lemmatizing {word_count} words from {filename}...")
            try:
                doc = CLTK_NLP.analyze(text=text)
                lemmas = [word.lemma if word.lemma else word.string for word in doc.words]
                print(f"    Lemmatization complete for {filename}")
                return ' '.join(lemmas)
            except Exception as e:
                print(f"    Lemmatization failed for {filename}: {e}, using original text")
                return text
    
    def clean_text(self, text, filename=""):
        text = unicodedata.normalize('NFD', text)
        greek_pattern = r'[^\u0370-\u03FF\u1F00-\u1FFF\u0300-\u036F\s]'
        text = re.sub(greek_pattern, '', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        text = text.lower()
        text = unicodedata.normalize('NFC', text)
        text = self.lemmatize_text(text, filename)
        return text
    
    def extract_all_features(self, text, filename="", already_cleaned=False):
        if not already_cleaned:
            cleaned = self.clean_text(text, filename=filename)
        else:
            cleaned = text
        if not self.original_discriminators or not self.feature_spec:
            return {}
        return compute_discriminative_feature_values(
            cleaned,
            self.original_discriminators,
            self.feature_spec,
        )
    
    def load_and_process_plato(self):
        print("Loading and processing Plato's complete works...")
        plato_dir = self.base_path / 'Plato'
        
        if not plato_dir.exists():
            raise FileNotFoundError(f"Plato directory not found at {plato_dir}")
        
        plato_texts = []
        total_words = 0
        
        for text_file in sorted(plato_dir.glob("*.txt")):
            print(f"  Processing {text_file.name}...")
            try:
                with open(text_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    content = self.clean_text(content, f"Plato/{text_file.name}")
                    if content:
                        words = len(content.split())
                        total_words += words
                        plato_texts.append(content)
                        print(f"  ✓ {text_file.name}: {words} words\n")
            except Exception as e:
                print(f"  ✗ Error: {e}\n")
                continue
        
        plato_corpus = ' '.join(plato_texts)
        print(f"✓ Plato aggregate corpus: {total_words:,} words from {len(plato_texts)} works\n")
        
        print("Extracting all features for Plato...\n")
        plato_features = self.extract_all_features(plato_corpus, already_cleaned=True)
        print(f"✓ Extracted {len(plato_features)} features for Plato\n")
        
        self.all_author_features['Plato'] = plato_features
        
    def test_discriminators(self):
        print("="*80)
        print("TESTING DISCRIMINATORS WITH PLATO AS 33RD AUTHOR")
        print("="*80)
        print()
        
        surviving_discriminators = []
        broken_discriminators = []
        
        for disc in self.original_discriminators:
            feature_name = disc['feature']
            feature_type = disc['feature_type']
            
            values = [
                (author_name, features.get(feature_name, 0.0))
                for author_name, features in self.all_author_features.items()
            ]
            
            unique_values = set(val for _, val in values)
            expected_count = len(self.all_author_features)
            is_still_perfect = (len(unique_values) == expected_count)
            
            result = {
                'feature': feature_name,
                'feature_type': feature_type,
                'unique_values_count': len(unique_values),
                'still_perfect_discriminator': is_still_perfect,
                'plato_value': next(val for author, val in values if author == 'Plato')
            }
            
            if is_still_perfect:
                surviving_discriminators.append(result)
            else:
                duplicate_values = [val for val in unique_values 
                                   if sum(1 for _, v in values if v == val) > 1]
                result['duplicate_values'] = duplicate_values[:5]
                broken_discriminators.append(result)
        
        total_tested = len(surviving_discriminators) + len(broken_discriminators)
        survival_rate = (len(surviving_discriminators) / total_tested * 100) if total_tested > 0 else 0
        
        print(f"\n{'SURVIVING DISCRIMINATORS (all 33 authors have unique values)':^80}")
        print("="*80)
        print(f"{len(surviving_discriminators)} discriminators SURVIVE\n")
        
        for i, result in enumerate(surviving_discriminators[:10], 1):
            print(f"{i}. {result['feature']} ({result['feature_type']})")
            print(f"   All 33 values are unique ✓")
            print(f"   Plato's value: {result['plato_value']:.8f}\n")
        
        if len(surviving_discriminators) > 10:
            print(f"... and {len(surviving_discriminators) - 10} more surviving discriminators\n")
        
        print(f"\n{'BROKEN DISCRIMINATORS (some authors share values)':^80}")
        print("="*80)
        print(f"{len(broken_discriminators)} discriminators BREAK\n")
        
        for i, result in enumerate(broken_discriminators[:10], 1):
            print(f"{i}. {result['feature']} ({result['feature_type']})")
            print(f"   Unique values: {result['unique_values_count']}/33 (collision detected)")
            print(f"   Plato's value: {result['plato_value']:.8f}\n")
        
        if len(broken_discriminators) > 10:
            print(f"... and {len(broken_discriminators) - 10} more broken discriminators\n")
        
        print("\n" + "="*80)
        print(f"{'ROBUSTNESS TEST RESULTS':^80}")
        print("="*80)
        print(f"Original authors: 32")
        print(f"With Plato added: 33 authors")
        print(f"Original perfect discriminators: {len(self.original_discriminators)}")
        print(f"Discriminators tested: {total_tested}")
        print(f"Discriminators that SURVIVE: {len(surviving_discriminators)}")
        print(f"Discriminators that BREAK: {len(broken_discriminators)}")
        print(f"Survival rate: {survival_rate:.1f}%")
        print("\n" + "="*80)
        
        if survival_rate >= 90:
            print("CONCLUSION: The discriminators are HIGHLY ROBUST ✓✓✓")
        elif survival_rate >= 70:
            print("CONCLUSION: The discriminators are MODERATELY ROBUST ✓✓")
        elif survival_rate >= 50:
            print("CONCLUSION: The discriminators show SOME ROBUSTNESS ✓")
        else:
            print("CONCLUSION: The discriminators were OVERFIT to the original 32 authors ✗")
        print("="*80)
        
        results = {
            'original_authors_count': 32,
            'with_plato_count': 33,
            'original_discriminators': len(self.original_discriminators),
            'tested_discriminators': total_tested,
            'surviving_count': len(surviving_discriminators),
            'broken_count': len(broken_discriminators),
            'survival_rate_percent': survival_rate,
            'surviving_discriminators': surviving_discriminators,
            'broken_discriminators': broken_discriminators
        }
        
        bundle_summary = self.test_bundle_discriminators()
        if bundle_summary:
            results['bundle_summary'] = bundle_summary
        
        output_file = self.base_path / 'discriminators_robustness_test.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {output_file}")

    def test_bundle_discriminators(self):
        if not self.perfect_combinations:
            print("\nNo perfect discriminator bundles available for robustness testing.")
            return None
        
        print("\nTesting perfect discriminator bundles with Plato as 33rd author...")
        surviving = []
        broken = []
        tested = 0
        author_count = len(self.all_author_features)
        
        for combo in self.perfect_combinations:
            feature_names = combo.get('feature_names') or []
            if not feature_names:
                continue
            tested += 1
            seen_vectors = set()
            collision = False
            for author_name, features in self.all_author_features.items():
                vector = tuple(features.get(name, 0.0) for name in feature_names)
                if vector in seen_vectors:
                    collision = True
                    break
                seen_vectors.add(vector)
            if not collision and len(seen_vectors) == author_count:
                surviving.append(combo.get('feature'))
            else:
                broken.append(combo.get('feature'))
        
        print(f"Perfect bundles tested: {tested}")
        print(f"Bundles that still separate all 33 authors: {len(surviving)}")
        print(f"Bundles that broke: {len(broken)}")
        if surviving:
            print("Surviving bundles:")
            for name in surviving[:10]:
                print(f"  - {name}")
        else:
            print("No bundles survived the robustness test.")
        
        return {
            'tested_bundles': tested,
            'surviving_bundles': surviving,
            'broken_bundles': broken
        }

def main():
    import sys
    if len(sys.argv) > 1:
        base_path = Path(sys.argv[1])
    else:
        base_path = Path(__file__).parent
    
    print(f"Using base path: {base_path}\n")
    
    tester = DiscriminatorRobustnessTest(base_path)
    tester.load_saved_features()
    if not tester.load_discriminators():
        print("Robustness test aborted due to lack of qualifying discriminators.")
        return
    tester.load_and_process_plato()
    tester.test_discriminators()
    
    print("\n✓ Robustness test complete!")

if __name__ == "__main__":
    main()

