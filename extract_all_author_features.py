#!/usr/bin/env python3

import os
import re
import json
import unicodedata
from pathlib import Path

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

class AuthorFeatureExtractor:
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.author_features = {}
        self.word_count_threshold = 1000
        self.load_discriminative_features()
        
    def load_discriminative_features(self):
        with open(self.base_path / 'results' / 'best_discriminative_features.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.discriminative_features = data
        if not self.discriminative_features:
            print("No discriminative features found. Feature extraction cannot proceed.")
            self.feature_spec = None
            self.has_discriminators = False
        else:
            self.feature_spec = build_feature_spec(self.discriminative_features)
            self.has_discriminators = True
            print(f"Using {len(self.discriminative_features)} discriminative features")
        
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
    
    def extract_all_features(self, text):
        if not getattr(self, 'has_discriminators', False):
            return {}
        return compute_discriminative_feature_values(
            text,
            self.discriminative_features,
            self.feature_spec,
        )
    
    def load_all_authors(self):
        if not getattr(self, 'has_discriminators', False):
            print("No discriminative features available; skipping author feature extraction.")
            return
        print("="*80)
        print("EXTRACTING FEATURES FOR ALL AUTHORS")
        print("="*80)
        print()
        
        excluded_dirs = ['results', 'results documentation', '__pycache__', 
                        'Paul versus all authors', 'Paul versus single authors', 
                        'Paul no Hebrews vs single authors', 'test_corpora', 'Plato']
        
        for author_dir in sorted(self.base_path.iterdir()):
            if not author_dir.is_dir() or author_dir.name in excluded_dirs:
                continue
            
            author_name = author_dir.name
            print(f"\nProcessing author: {author_name}")
            print("-"*80)
            
            author_texts = []
            total_words = 0
            
            for text_file in sorted(author_dir.glob("*.txt")):
                print(f"  Reading {text_file.name}...")
                try:
                    with open(text_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                        content = self.clean_text(content, f"{author_name}/{text_file.name}")
                        if content:
                            words = len(content.split())
                            total_words += words
                            author_texts.append(content)
                            print(f"  ✓ {text_file.name}: {words} words\n")
                except Exception as e:
                    print(f"  ✗ Error reading {text_file}: {e}\n")
                    continue
            
            if total_words >= self.word_count_threshold:
                combined_text = ' '.join(author_texts)
                print(f"Extracting features for {author_name} ({total_words:,} words)...")
                features = self.extract_all_features(combined_text)
                self.author_features[author_name] = {
                    'word_count': total_words,
                    'text_count': len(author_texts),
                    'features': features
                }
                print(f"✓ {author_name}: {len(features)} features extracted\n")
            else:
                print(f"✗ {author_name}: Only {total_words} words (< {self.word_count_threshold})\n")
        
        print("\n" + "="*80)
        print(f"EXTRACTION COMPLETE: {len(self.author_features)} authors")
        print("="*80)
        
    def save_features(self):
        output_file = self.base_path / 'all_author_features.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.author_features, f, indent=2, ensure_ascii=False)
        print(f"\nFeatures saved to: {output_file}")
        
        summary = {
            'total_authors': len(self.author_features),
            'authors': list(self.author_features.keys()),
            'total_word_count': sum(data['word_count'] for data in self.author_features.values())
        }
        
        summary_file = self.base_path / 'author_features_summary.json'
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Summary saved to: {summary_file}")

def main():
    import sys
    if len(sys.argv) > 1:
        base_path = Path(sys.argv[1])
    else:
        base_path = Path(__file__).parent
    
    print(f"Using base path: {base_path}\n")
    
    extractor = AuthorFeatureExtractor(base_path)
    extractor.load_all_authors()
    extractor.save_features()
    
    print("\n✓ Feature extraction complete!")

if __name__ == "__main__":
    main()

