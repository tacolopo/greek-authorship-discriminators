#!/usr/bin/env python3
"""
CLT-Informed Authorship Analysis

This module applies Central Limit Theorem principles to stylometric analysis:
1. Sliding Window Analysis - Divide texts into windows to create sample distributions
2. Bootstrap Confidence Intervals - Resample to estimate uncertainty in feature values
3. Population Hypothesis Testing - Test if target author differs from contemporary population

The CLT tells us that the distribution of sample means approaches normality as sample
size increases, regardless of the underlying distribution. This allows us to:
- Quantify uncertainty in feature estimates via confidence intervals
- Compute z-scores and p-values for statistical significance
- Make rigorous comparisons between authors
"""

import os
import re
import json
import math
import random
import unicodedata
import statistics
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy import stats as scipy_stats
import matplotlib.pyplot as plt
import seaborn as sns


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


class CLTAuthorshipAnalyzer:
    DEFAULT_WINDOW_SIZE = 500
    DEFAULT_WINDOW_STEP = 250
    DEFAULT_BOOTSTRAP_ITERATIONS = 1000
    DEFAULT_CONFIDENCE_LEVEL = 0.95
    MIN_WINDOWS_FOR_ANALYSIS = 5
    
    PARTICLES = {
        'particle_δε_freq': ['δε', 'δέ', 'δὲ'],
        'particle_τε_freq': ['τε', 'τέ', 'τὲ'],
        'particle_μεν_freq': ['μεν', 'μέν', 'μὲν'],
        'particle_γαρ_freq': ['γαρ', 'γάρ', 'γὰρ'],
        'particle_ουν_freq': ['ουν', 'οῦν', 'οὖν'],
        'particle_αν_freq': ['αν', 'ἄν', 'ἂν'],
        'particle_ει_freq': ['ει', 'εἰ', 'εἲ'],
        'particle_αλλα_freq': ['αλλα', 'ἀλλά', 'ἀλλὰ', 'αλλά'],
        'particle_ετι_freq': ['ετι', 'ἔτι', 'ἐτι', 'ἒτι'],
        'particle_μη_freq': ['μη', 'μή', 'μὴ'],
        'particle_ουδε_freq': ['ουδε', 'οὐδέ', 'οὐδὲ'],
        'particle_ουτε_freq': ['ουτε', 'οὔτε', 'οὒτε'],
        'particle_μηδε_freq': ['μηδε', 'μηδέ', 'μηδὲ'],
        'particle_αρα_freq': ['αρα', 'ἄρα', 'ἆρα', 'ἀρα'],
        'particle_δη_freq': ['δη', 'δή', 'δὴ'],
        'particle_γε_freq': ['γε', 'γέ', 'γὲ'],
        'particle_περ_freq': ['περ', 'πέρ', 'πὲρ'],
        'particle_τοι_freq': ['τοι', 'τοί', 'τοὶ'],
        'particle_που_freq': ['που', 'πού', 'ποὺ'],
    }
    
    CASE_ENDINGS = {
        'genitive_sg_masc_freq': ['ου', 'οῦ'],
        'genitive_sg_fem_freq': ['ης', 'ῆς', 'ας', 'ᾶς'],
        'dative_sg_freq': ['ῳ', 'ῷ', 'ι', 'ί'],
        'accusative_sg_masc_freq': ['ον', 'όν'],
        'accusative_sg_fem_freq': ['ην', 'ήν'],
        'nominative_pl_freq': ['οι', 'αι'],
        'genitive_pl_freq': ['ων', 'ῶν'],
        'dative_pl_freq': ['οις', 'αις', 'οῖς', 'αῖς'],
        'accusative_pl_freq': ['ους', 'ας', 'οῦς', 'άς'],
    }
    
    VERB_ENDINGS = {
        'present_3sg_freq': ['ει', 'εῖ'],
        'aorist_3sg_freq': ['ε', 'έ', 'εν', 'έν'],
        'infinitive_freq': ['ειν', 'εῖν', 'αι', 'αῖ'],
        'participle_nom_sg_freq': ['ων', 'ών', 'ουσα', 'οῦσα'],
    }
    
    SIMPLE_VOWELS = ['α', 'ε', 'η', 'ι', 'ο', 'υ', 'ω']
    CONSONANT_CLUSTERS = ['στ', 'σκ', 'σπ', 'σφ', 'σχ', 'κτ', 'πτ', 'φθ', 'χθ', 'νθ', 'μπ', 'ντ']
    DIPHTHONGS = ['αι', 'ει', 'οι', 'υι', 'αυ', 'ευ', 'ου', 'ηυ']
    
    TOP_CHAR_NGRAMS = 50
    TOP_WORD_NGRAMS = 30
    
    def __init__(self, base_path: str, window_size: int = None, window_step: int = None):
        self.base_path = Path(base_path)
        self.window_size = window_size or self.DEFAULT_WINDOW_SIZE
        self.window_step = window_step or self.DEFAULT_WINDOW_STEP
        self.bootstrap_iterations = self.DEFAULT_BOOTSTRAP_ITERATIONS
        self.confidence_level = self.DEFAULT_CONFIDENCE_LEVEL
        
        self.target_author_name = ""
        self.target_windows = []
        self.target_window_features = []
        
        self.reference_authors = {}
        self.reference_window_features = {}
        
        self.population_stats = {}
        self.results = {}
        
        self.active_features = []
        
        self.top_char_2grams = []
        self.top_char_3grams = []
        self.top_char_4grams = []
        self.top_word_2grams = []
        self.top_word_3grams = []
        self.corpus_texts = []
        
    def lemmatize_text(self, text: str, filename: str = "") -> str:
        word_count = len(text.split())
        char_count = len(text)
        
        if char_count > 900000:
            print(f"    Lemmatizing {word_count} words from {filename} (chunking)...")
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
            
            return ' '.join(lemmatized_words)
        else:
            if word_count > 100:
                print(f"    Lemmatizing {word_count} words from {filename}...")
            try:
                doc = CLTK_NLP.analyze(text=text)
                lemmas = [word.lemma if word.lemma else word.string for word in doc.words]
                return ' '.join(lemmas)
            except Exception as e:
                return text
    
    def clean_text(self, text: str, filename: str = "") -> str:
        text = unicodedata.normalize('NFD', text)
        greek_pattern = r'[^\u0370-\u03FF\u1F00-\u1FFF\u0300-\u036F\s]'
        text = re.sub(greek_pattern, '', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip().lower()
        text = unicodedata.normalize('NFC', text)
        text = self.lemmatize_text(text, filename)
        return text
    
    def load_discriminative_features(self) -> bool:
        print("Setting up CLT analysis with ALL stylometric features...")
        print("(Matches all features from main authorship_analysis.py)")
        print("")
        
        self.active_features = []
        
        self.active_features.extend(self.PARTICLES.keys())
        self.active_features.extend(self.CASE_ENDINGS.keys())
        self.active_features.extend(self.VERB_ENDINGS.keys())
        
        self.active_features.append('vowel_ratio')
        for v in self.SIMPLE_VOWELS:
            self.active_features.append(f'vowel_{v}_freq')
        for c in self.CONSONANT_CLUSTERS:
            self.active_features.append(f'cluster_{c}_freq')
        for d in self.DIPHTHONGS:
            self.active_features.append(f'diphthong_{d}_freq')
        
        self.active_features.extend([
            'ttr_simple', 'mattr_50', 'mattr_100', 'mattr_200',
            'hapax_ratio', 'dis_ratio', 'avg_word_freq', 'top10_ratio'
        ])
        
        self.active_features.extend([
            'avg_length', 'median_length', 'std_length', 'max_length', 'min_length'
        ])
        for i in range(1, 21):
            self.active_features.append(f'length_{i}_freq')
        
        n_particles = len(self.PARTICLES)
        n_case = len(self.CASE_ENDINGS)
        n_verb = len(self.VERB_ENDINGS)
        n_phonetic = 1 + len(self.SIMPLE_VOWELS) + len(self.CONSONANT_CLUSTERS) + len(self.DIPHTHONGS)
        n_vocab = 8
        n_length = 5 + 20
        
        print(f"Using {len(self.active_features)} stylometric features for CLT analysis:")
        print(f"  - Particles: {n_particles}")
        print(f"  - Case endings: {n_case}")
        print(f"  - Verb endings: {n_verb}")
        print(f"  - Phonetic (vowel_ratio + vowels + clusters + diphthongs): {n_phonetic}")
        print(f"  - Vocabulary metrics: {n_vocab}")
        print(f"  - Word length (stats + distribution 1-20): {n_length}")
        print("")
        
        return True
    
    def discover_top_ngrams(self):
        print("Discovering top n-grams from corpus...")
        
        char_2gram_counts = Counter()
        char_3gram_counts = Counter()
        char_4gram_counts = Counter()
        word_2gram_counts = Counter()
        word_3gram_counts = Counter()
        
        for text in self.corpus_texts:
            text_no_spaces = text.replace(' ', '')
            words = text.split()
            
            for i in range(len(text_no_spaces) - 1):
                char_2gram_counts[text_no_spaces[i:i+2]] += 1
            for i in range(len(text_no_spaces) - 2):
                char_3gram_counts[text_no_spaces[i:i+3]] += 1
            for i in range(len(text_no_spaces) - 3):
                char_4gram_counts[text_no_spaces[i:i+4]] += 1
            
            for i in range(len(words) - 1):
                word_2gram_counts[' '.join(words[i:i+2])] += 1
            for i in range(len(words) - 2):
                word_3gram_counts[' '.join(words[i:i+3])] += 1
        
        self.top_char_2grams = [ng for ng, _ in char_2gram_counts.most_common(self.TOP_CHAR_NGRAMS)]
        self.top_char_3grams = [ng for ng, _ in char_3gram_counts.most_common(self.TOP_CHAR_NGRAMS)]
        self.top_char_4grams = [ng for ng, _ in char_4gram_counts.most_common(self.TOP_CHAR_NGRAMS)]
        self.top_word_2grams = [ng for ng, _ in word_2gram_counts.most_common(self.TOP_WORD_NGRAMS)]
        self.top_word_3grams = [ng for ng, _ in word_3gram_counts.most_common(self.TOP_WORD_NGRAMS)]
        
        print(f"  Top char 2-grams: {len(self.top_char_2grams)}")
        print(f"  Top char 3-grams: {len(self.top_char_3grams)}")
        print(f"  Top char 4-grams: {len(self.top_char_4grams)}")
        print(f"  Top word 2-grams: {len(self.top_word_2grams)}")
        print(f"  Top word 3-grams: {len(self.top_word_3grams)}")
        
        for ng in self.top_char_2grams:
            self.active_features.append(f'char2_{ng}')
        for ng in self.top_char_3grams:
            self.active_features.append(f'char3_{ng}')
        for ng in self.top_char_4grams:
            self.active_features.append(f'char4_{ng}')
        for ng in self.top_word_2grams:
            self.active_features.append(f'word2_{ng}')
        for ng in self.top_word_3grams:
            self.active_features.append(f'word3_{ng}')
        
        total_ngram_features = (len(self.top_char_2grams) + len(self.top_char_3grams) + 
                               len(self.top_char_4grams) + len(self.top_word_2grams) + 
                               len(self.top_word_3grams))
        print(f"  Total n-gram features: {total_ngram_features}")
        print("")
    
    def create_sliding_windows(self, text: str) -> List[str]:
        words = text.split()
        windows = []
        
        for start in range(0, len(words) - self.window_size + 1, self.window_step):
            window_words = words[start:start + self.window_size]
            windows.append(' '.join(window_words))
        
        if len(words) >= self.window_size // 2 and not windows:
            windows.append(text)
        
        return windows
    
    def extract_window_features(self, window_text: str) -> Dict[str, float]:
        words = window_text.split()
        total_words = len(words)
        total_chars = len(window_text.replace(' ', ''))
        
        if total_words == 0 or total_chars == 0:
            return {}
        
        features = {}
        
        for name, variants in self.PARTICLES.items():
            features[name] = sum(1 for word in words if word in variants) / total_words
        
        for case_name, endings in self.CASE_ENDINGS.items():
            count = sum(1 for word in words if any(word.endswith(e) for e in endings))
            features[case_name] = count / total_words
        
        for verb_name, endings in self.VERB_ENDINGS.items():
            count = sum(1 for word in words if any(word.endswith(e) for e in endings))
            features[verb_name] = count / total_words
        
        text_no_spaces = window_text.replace(' ', '')
        vowels_all = ['α', 'ε', 'η', 'ι', 'ο', 'υ', 'ω', 'ά', 'έ', 'ή', 'ί', 'ό', 'ύ', 'ώ']
        vowel_count = sum(text_no_spaces.count(v) for v in vowels_all)
        features['vowel_ratio'] = vowel_count / total_chars
        
        for vowel in self.SIMPLE_VOWELS:
            features[f'vowel_{vowel}_freq'] = text_no_spaces.count(vowel) / total_chars
        
        for cluster in self.CONSONANT_CLUSTERS:
            features[f'cluster_{cluster}_freq'] = text_no_spaces.count(cluster) / total_chars
        
        for diphthong in self.DIPHTHONGS:
            features[f'diphthong_{diphthong}_freq'] = text_no_spaces.count(diphthong) / total_chars
        
        word_counts = Counter(words)
        unique_words = len(word_counts)
        features['ttr_simple'] = unique_words / total_words
        features['mattr_50'] = self._calculate_mattr(words, 50)
        features['mattr_100'] = self._calculate_mattr(words, 100)
        features['mattr_200'] = self._calculate_mattr(words, 200)
        
        hapax = sum(1 for freq in word_counts.values() if freq == 1)
        dis = sum(1 for freq in word_counts.values() if freq == 2)
        features['hapax_ratio'] = hapax / total_words
        features['dis_ratio'] = dis / total_words
        features['avg_word_freq'] = statistics.mean(word_counts.values()) if word_counts else 0.0
        top10 = sum(count for count in sorted(word_counts.values(), reverse=True)[:10])
        features['top10_ratio'] = top10 / total_words
        
        lengths = [len(word) for word in words]
        features['avg_length'] = statistics.mean(lengths)
        features['median_length'] = statistics.median(lengths)
        features['std_length'] = statistics.stdev(lengths) if len(lengths) > 1 else 0.0
        features['max_length'] = max(lengths)
        features['min_length'] = min(lengths)
        
        length_freq = Counter(lengths)
        for length in range(1, 21):
            features[f'length_{length}_freq'] = length_freq.get(length, 0) / total_words
        
        if self.top_char_2grams:
            char_2grams = Counter()
            for i in range(len(text_no_spaces) - 1):
                char_2grams[text_no_spaces[i:i+2]] += 1
            total_2grams = max(len(text_no_spaces) - 1, 1)
            for ng in self.top_char_2grams:
                features[f'char2_{ng}'] = char_2grams.get(ng, 0) / total_2grams
        
        if self.top_char_3grams:
            char_3grams = Counter()
            for i in range(len(text_no_spaces) - 2):
                char_3grams[text_no_spaces[i:i+3]] += 1
            total_3grams = max(len(text_no_spaces) - 2, 1)
            for ng in self.top_char_3grams:
                features[f'char3_{ng}'] = char_3grams.get(ng, 0) / total_3grams
        
        if self.top_char_4grams:
            char_4grams = Counter()
            for i in range(len(text_no_spaces) - 3):
                char_4grams[text_no_spaces[i:i+4]] += 1
            total_4grams = max(len(text_no_spaces) - 3, 1)
            for ng in self.top_char_4grams:
                features[f'char4_{ng}'] = char_4grams.get(ng, 0) / total_4grams
        
        if self.top_word_2grams:
            word_2grams = Counter()
            for i in range(len(words) - 1):
                word_2grams[' '.join(words[i:i+2])] += 1
            total_w2grams = max(len(words) - 1, 1)
            for ng in self.top_word_2grams:
                features[f'word2_{ng}'] = word_2grams.get(ng, 0) / total_w2grams
        
        if self.top_word_3grams:
            word_3grams = Counter()
            for i in range(len(words) - 2):
                word_3grams[' '.join(words[i:i+3])] += 1
            total_w3grams = max(len(words) - 2, 1)
            for ng in self.top_word_3grams:
                features[f'word3_{ng}'] = word_3grams.get(ng, 0) / total_w3grams
        
        return features
    
    def _calculate_mattr(self, words: List[str], window_size: int) -> float:
        if not words:
            return 0.0
        if len(words) < 50:
            return len(set(words)) / len(words)
        window = min(window_size, max(10, len(words) // 2))
        if window <= 0 or len(words) < window:
            return len(set(words)) / len(words)
        values = []
        for i in range(len(words) - window + 1):
            window_slice = words[i:i + window]
            values.append(len(set(window_slice)) / window)
        return statistics.mean(values) if values else 0.0
    
    def load_target_author(self, target_dir: str, author_name: str = "Target"):
        print(f"Loading target author: {author_name}")
        target_path = Path(target_dir)
        
        if not target_path.exists():
            raise FileNotFoundError(f"Target directory not found: {target_dir}")
        
        self.target_author_name = author_name
        all_text = []
        text_count = 0
        
        for text_file in sorted(target_path.glob("*.txt")):
            print(f"  Processing {text_file.name}...")
            try:
                with open(text_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    cleaned = self.clean_text(content, f"{author_name}/{text_file.name}")
                    if cleaned:
                        all_text.append(cleaned)
                        text_count += 1
            except Exception as e:
                print(f"  Error reading {text_file}: {e}")
        
        if not all_text:
            raise ValueError(f"No valid texts found in {target_dir}")
        
        self.target_combined_text = ' '.join(all_text)
        total_words = len(self.target_combined_text.split())
        
        self.corpus_texts.append(self.target_combined_text)
        
        self.target_windows = self.create_sliding_windows(self.target_combined_text)
        print(f"  Created {len(self.target_windows)} sliding windows from {text_count} texts ({total_words:,} words)")
        
        if len(self.target_windows) < self.MIN_WINDOWS_FOR_ANALYSIS:
            print(f"  Warning: Only {len(self.target_windows)} windows. Consider smaller window size.")
        
        print(f"✓ {author_name}: {len(self.target_windows)} windows ready (features extracted after n-gram discovery)\n")
    
    def load_reference_authors(self, excluded_dirs: List[str] = None):
        print("Loading reference authors...")
        
        default_excluded = [
            'results', 'results documentation', '__pycache__', 
            'test_corpora', 'Plato', 'assets', 'GCP Results',
            'Paul versus all authors', 'Paul versus single authors',
            'Paul no Hebrews vs single authors',
        ]
        excluded = set(default_excluded + (excluded_dirs or []))
        
        self.reference_windows = {}
        
        for author_dir in sorted(self.base_path.iterdir()):
            if not author_dir.is_dir() or author_dir.name in excluded:
                continue
            if author_dir.name.startswith('.'):
                continue
            
            author_name = author_dir.name
            print(f"  Loading {author_name}...")
            
            all_text = []
            for text_file in author_dir.glob("*.txt"):
                try:
                    with open(text_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                        cleaned = self.clean_text(content, f"{author_name}/{text_file.name}")
                        if cleaned:
                            all_text.append(cleaned)
                except Exception as e:
                    continue
            
            if not all_text:
                continue
            
            combined_text = ' '.join(all_text)
            total_words = len(combined_text.split())
            
            if total_words < 1000:
                print(f"    Skipping {author_name}: only {total_words} words")
                continue
            
            windows = self.create_sliding_windows(combined_text)
            
            if len(windows) < self.MIN_WINDOWS_FOR_ANALYSIS:
                print(f"    Skipping {author_name}: only {len(windows)} windows")
                continue
            
            self.corpus_texts.append(combined_text)
            
            self.reference_authors[author_name] = {
                'total_words': total_words,
                'num_windows': len(windows),
            }
            self.reference_windows[author_name] = windows
            
            print(f"    ✓ {author_name}: {len(windows)} windows ({total_words:,} words)")
        
        print(f"\n✓ Loaded {len(self.reference_authors)} reference authors (features extracted after n-gram discovery)\n")
    
    def extract_all_features(self):
        print("Extracting features from all windows...")
        
        print(f"  Extracting target author features...")
        self.target_window_features = []
        for i, window in enumerate(self.target_windows):
            features = self.extract_window_features(window)
            self.target_window_features.append(features)
            if (i + 1) % 50 == 0:
                print(f"    Processed {i + 1}/{len(self.target_windows)} windows")
        print(f"  ✓ {self.target_author_name}: {len(self.target_window_features)} window samples")
        
        print(f"  Extracting reference author features...")
        for author_name, windows in self.reference_windows.items():
            window_features = []
            for window in windows:
                features = self.extract_window_features(window)
                window_features.append(features)
            self.reference_window_features[author_name] = window_features
        print(f"  ✓ {len(self.reference_window_features)} reference authors processed")
        print("")
    
    def compute_population_statistics(self):
        print("Computing population statistics...")
        
        all_population_features = []
        for author_name, features_list in self.reference_window_features.items():
            all_population_features.extend(features_list)
        
        print(f"  Population size: {len(all_population_features)} window samples")
        
        self.population_stats = {}
        
        for feature_name in self.active_features:
            values = [f.get(feature_name, 0.0) for f in all_population_features]
            values = [v for v in values if v is not None and not math.isnan(v)]
            
            if len(values) < 2:
                continue
            
            self.population_stats[feature_name] = {
                'mean': np.mean(values),
                'std': np.std(values, ddof=1),
                'n': len(values),
                'sem': np.std(values, ddof=1) / np.sqrt(len(values)),
                'min': np.min(values),
                'max': np.max(values),
                'median': np.median(values),
            }
        
        print(f"  Computed statistics for {len(self.population_stats)} features\n")
    
    def bootstrap_confidence_interval(self, values: List[float], 
                                       n_iterations: int = None,
                                       confidence: float = None) -> Dict:
        n_iterations = n_iterations or self.bootstrap_iterations
        confidence = confidence or self.confidence_level
        
        values = np.array([v for v in values if v is not None and not np.isnan(v)])
        
        if len(values) < 2:
            return {
                'mean': np.mean(values) if len(values) > 0 else 0.0,
                'ci_lower': np.nan,
                'ci_upper': np.nan,
                'std': 0.0,
                'n': len(values),
            }
        
        bootstrap_means = []
        for _ in range(n_iterations):
            sample = np.random.choice(values, size=len(values), replace=True)
            bootstrap_means.append(np.mean(sample))
        
        bootstrap_means = np.array(bootstrap_means)
        
        alpha = 1 - confidence
        ci_lower = np.percentile(bootstrap_means, 100 * alpha / 2)
        ci_upper = np.percentile(bootstrap_means, 100 * (1 - alpha / 2))
        
        return {
            'mean': np.mean(values),
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'std': np.std(values, ddof=1),
            'sem': np.std(bootstrap_means),
            'n': len(values),
        }
    
    def compute_target_statistics(self) -> Dict:
        print(f"Computing bootstrap confidence intervals for {self.target_author_name}...")
        
        target_stats = {}
        
        for feature_name in self.active_features:
            values = [f.get(feature_name, 0.0) for f in self.target_window_features]
            
            ci_result = self.bootstrap_confidence_interval(values)
            target_stats[feature_name] = ci_result
        
        print(f"  Computed CIs for {len(target_stats)} features\n")
        return target_stats
    
    def compute_author_statistics(self, author_name: str) -> Dict:
        if author_name not in self.reference_window_features:
            return {}
        
        author_stats = {}
        features_list = self.reference_window_features[author_name]
        
        for feature_name in self.active_features:
            values = [f.get(feature_name, 0.0) for f in features_list]
            ci_result = self.bootstrap_confidence_interval(values)
            author_stats[feature_name] = ci_result
        
        return author_stats
    
    def compute_z_scores_vs_population(self, target_stats: Dict) -> Dict:
        print("Computing z-scores against population...")
        
        z_scores = {}
        
        for feature_name in self.active_features:
            if feature_name not in self.population_stats:
                continue
            if feature_name not in target_stats:
                continue
            
            pop_mean = self.population_stats[feature_name]['mean']
            pop_std = self.population_stats[feature_name]['std']
            target_mean = target_stats[feature_name]['mean']
            target_n = target_stats[feature_name]['n']
            
            if pop_std == 0 or target_n == 0:
                continue
            
            se = pop_std / np.sqrt(target_n)
            z = (target_mean - pop_mean) / se
            
            p_value = 2 * (1 - scipy_stats.norm.cdf(abs(z)))
            
            z_scores[feature_name] = {
                'z_score': z,
                'p_value': p_value,
                'target_mean': target_mean,
                'population_mean': pop_mean,
                'population_std': pop_std,
                'effect_size': (target_mean - pop_mean) / pop_std if pop_std > 0 else 0,
                'significant_05': p_value < 0.05,
                'significant_01': p_value < 0.01,
                'significant_001': p_value < 0.001,
            }
        
        print(f"  Computed z-scores for {len(z_scores)} features\n")
        return z_scores
    
    def compare_internal_variance(self) -> Dict:
        print("Comparing internal variance (Paul vs. single authors)...")
        
        target_variances = {}
        for feature_name in self.active_features:
            values = [f.get(feature_name, 0.0) for f in self.target_window_features]
            values = [v for v in values if v is not None and not math.isnan(v)]
            if len(values) > 1:
                target_variances[feature_name] = np.var(values, ddof=1)
        
        author_variances = {}
        for author_name, features_list in self.reference_window_features.items():
            if len(features_list) < 10:
                continue
            author_variances[author_name] = {}
            for feature_name in self.active_features:
                values = [f.get(feature_name, 0.0) for f in features_list]
                values = [v for v in values if v is not None and not math.isnan(v)]
                if len(values) > 1:
                    author_variances[author_name][feature_name] = np.var(values, ddof=1)
        
        variance_results = {}
        for feature_name in self.active_features:
            if feature_name not in target_variances:
                continue
            
            target_var = target_variances[feature_name]
            
            other_variances = []
            for author_name, var_dict in author_variances.items():
                if feature_name in var_dict:
                    other_variances.append(var_dict[feature_name])
            
            if len(other_variances) < 3:
                continue
            
            mean_other_var = np.mean(other_variances)
            std_other_var = np.std(other_variances, ddof=1)
            median_other_var = np.median(other_variances)
            
            higher_count = sum(1 for v in other_variances if target_var > v)
            percentile = (higher_count / len(other_variances)) * 100
            
            if mean_other_var > 0:
                variance_ratio = target_var / mean_other_var
            else:
                variance_ratio = float('inf') if target_var > 0 else 1.0
            
            if std_other_var > 0:
                z_score = (target_var - mean_other_var) / std_other_var
            else:
                z_score = 0.0
            
            variance_results[feature_name] = {
                'target_variance': target_var,
                'mean_author_variance': mean_other_var,
                'median_author_variance': median_other_var,
                'std_author_variance': std_other_var,
                'variance_ratio': variance_ratio,
                'percentile': percentile,
                'z_score': z_score,
                'higher_than_n_authors': higher_count,
                'total_authors_compared': len(other_variances),
            }
        
        higher_variance_count = sum(1 for r in variance_results.values() if r['percentile'] > 50)
        total_features = len(variance_results)
        
        extreme_high = sum(1 for r in variance_results.values() if r['percentile'] > 90)
        extreme_low = sum(1 for r in variance_results.values() if r['percentile'] < 10)
        
        summary = {
            'features_analyzed': total_features,
            'features_with_higher_variance': higher_variance_count,
            'pct_higher_variance': (higher_variance_count / total_features * 100) if total_features > 0 else 0,
            'features_extreme_high_variance': extreme_high,
            'features_extreme_low_variance': extreme_low,
            'feature_details': variance_results,
        }
        
        print(f"  Compared variance on {total_features} features")
        print(f"  Paul has higher variance than median on {higher_variance_count}/{total_features} ({summary['pct_higher_variance']:.1f}%) features")
        print(f"  Extreme high variance (>90th percentile): {extreme_high} features")
        print(f"  Extreme low variance (<10th percentile): {extreme_low} features")
        print("")
        
        return summary
    
    def compare_confidence_intervals(self, target_stats: Dict) -> Dict:
        print("Comparing confidence intervals with reference authors...")
        
        comparisons = {}
        
        for author_name in self.reference_authors:
            author_stats = self.compute_author_statistics(author_name)
            
            overlap_count = 0
            separation_count = 0
            feature_comparisons = {}
            
            for feature_name in self.active_features:
                if feature_name not in target_stats or feature_name not in author_stats:
                    continue
                
                t_lower = target_stats[feature_name]['ci_lower']
                t_upper = target_stats[feature_name]['ci_upper']
                a_lower = author_stats[feature_name]['ci_lower']
                a_upper = author_stats[feature_name]['ci_upper']
                
                if np.isnan(t_lower) or np.isnan(a_lower):
                    continue
                
                overlaps = not (t_upper < a_lower or a_upper < t_lower)
                
                if overlaps:
                    overlap_count += 1
                else:
                    separation_count += 1
                
                feature_comparisons[feature_name] = {
                    'overlaps': overlaps,
                    'target_ci': (t_lower, t_upper),
                    'author_ci': (a_lower, a_upper),
                    'target_mean': target_stats[feature_name]['mean'],
                    'author_mean': author_stats[feature_name]['mean'],
                }
            
            total = overlap_count + separation_count
            comparisons[author_name] = {
                'overlap_count': overlap_count,
                'separation_count': separation_count,
                'total_features': total,
                'overlap_rate': overlap_count / total if total > 0 else 0,
                'separation_rate': separation_count / total if total > 0 else 0,
                'feature_comparisons': feature_comparisons,
            }
        
        print(f"  Compared CIs with {len(comparisons)} authors\n")
        return comparisons
    
    def run_full_analysis(self) -> Dict:
        print("=" * 70)
        print("CLT-INFORMED AUTHORSHIP ANALYSIS")
        print("=" * 70)
        print(f"Window size: {self.window_size} words")
        print(f"Window step: {self.window_step} words")
        print(f"Bootstrap iterations: {self.bootstrap_iterations}")
        print(f"Confidence level: {self.confidence_level:.0%}")
        print("=" * 70 + "\n")
        
        self.load_discriminative_features()
        
        self.discover_top_ngrams()
        
        self.extract_all_features()
        
        self.compute_population_statistics()
        
        target_stats = self.compute_target_statistics()
        
        z_scores = self.compute_z_scores_vs_population(target_stats)
        
        ci_comparisons = self.compare_confidence_intervals(target_stats)
        
        variance_comparison = self.compare_internal_variance()
        
        self.results = {
            'target_author': self.target_author_name,
            'analysis_params': {
                'window_size': self.window_size,
                'window_step': self.window_step,
                'bootstrap_iterations': self.bootstrap_iterations,
                'confidence_level': self.confidence_level,
            },
            'target_windows': len(self.target_window_features),
            'reference_authors': len(self.reference_authors),
            'population_samples': sum(len(f) for f in self.reference_window_features.values()),
            'target_statistics': target_stats,
            'population_statistics': self.population_stats,
            'z_scores_vs_population': z_scores,
            'ci_comparisons': ci_comparisons,
            'variance_comparison': variance_comparison,
        }
        
        self._generate_summary_report(z_scores, ci_comparisons, target_stats, variance_comparison)
        
        return self.results
    
    def _generate_summary_report(self, z_scores: Dict, ci_comparisons: Dict, target_stats: Dict, variance_comparison: Dict = None):
        print("\n" + "=" * 70)
        print(f"RESULTS: {self.target_author_name} vs. Contemporary Population")
        print("=" * 70)
        
        print(f"\n{'POPULATION COMPARISON (Z-SCORES)':^70}")
        print("-" * 70)
        
        significant_features = [
            (name, data) for name, data in z_scores.items() 
            if data['significant_05']
        ]
        significant_features.sort(key=lambda x: abs(x[1]['z_score']), reverse=True)
        
        print(f"\nSignificant departures from population mean (p < 0.05):")
        print(f"Found {len(significant_features)} / {len(z_scores)} features\n")
        
        for name, data in significant_features[:15]:
            direction = "HIGHER" if data['z_score'] > 0 else "LOWER"
            sig_level = "***" if data['significant_001'] else ("**" if data['significant_01'] else "*")
            print(f"  {name}:")
            print(f"    {self.target_author_name}: {data['target_mean']:.6f}")
            print(f"    Population: {data['population_mean']:.6f} (±{data['population_std']:.6f})")
            print(f"    z = {data['z_score']:+.2f}, p = {data['p_value']:.4f} {sig_level}")
            print(f"    Effect size (Cohen's d): {data['effect_size']:+.2f} → {direction}\n")
        
        if len(significant_features) > 15:
            print(f"  ... and {len(significant_features) - 15} more significant features\n")
        
        print(f"\n{'CONFIDENCE INTERVAL OVERLAPS WITH INDIVIDUAL AUTHORS':^70}")
        print("-" * 70)
        
        sorted_authors = sorted(
            ci_comparisons.items(),
            key=lambda x: x[1]['separation_rate'],
            reverse=True
        )
        
        print(f"\n{'Author':<35} {'Overlap':<12} {'Separation':<12} {'Sep. Rate':>10}")
        print("-" * 70)
        
        for author_name, data in sorted_authors:
            print(f"{author_name:<35} {data['overlap_count']:<12} {data['separation_count']:<12} {data['separation_rate']:>9.1%}")
        
        avg_separation = np.mean([d['separation_rate'] for d in ci_comparisons.values()])
        print("-" * 70)
        print(f"{'Average separation rate:':<35} {'':<12} {'':<12} {avg_separation:>9.1%}")
        
        print(f"\n{'STATISTICAL SUMMARY':^70}")
        print("-" * 70)
        
        n_sig_05 = len([z for z in z_scores.values() if z['significant_05']])
        n_sig_01 = len([z for z in z_scores.values() if z['significant_01']])
        n_sig_001 = len([z for z in z_scores.values() if z['significant_001']])
        
        print(f"\n  {self.target_author_name} Analysis Summary:")
        print(f"    Window samples: {len(self.target_window_features)}")
        print(f"    Features analyzed: {len(z_scores)}")
        if len(z_scores) > 0:
            print(f"    Significant at p<0.05: {n_sig_05} ({100*n_sig_05/len(z_scores):.1f}%)")
            print(f"    Significant at p<0.01: {n_sig_01} ({100*n_sig_01/len(z_scores):.1f}%)")
            print(f"    Significant at p<0.001: {n_sig_001} ({100*n_sig_001/len(z_scores):.1f}%)")
        else:
            print(f"    WARNING: No features could be analyzed!")
        print(f"    Average CI separation rate: {avg_separation:.1%}")
        
        if variance_comparison:
            print(f"\n{'INTERNAL VARIANCE COMPARISON (KEY CLT QUESTION)':^70}")
            print("-" * 70)
            print("\nDoes Paul vary MORE internally than typical single authors?")
            print("(If yes, suggests multiple authorship)\n")
            
            vc = variance_comparison
            print(f"  Features analyzed: {vc['features_analyzed']}")
            print(f"  Paul has HIGHER variance than median author on: {vc['features_with_higher_variance']}/{vc['features_analyzed']} ({vc['pct_higher_variance']:.1f}%)")
            print(f"  Features with EXTREME high variance (>90th %ile): {vc['features_extreme_high_variance']}")
            print(f"  Features with EXTREME low variance (<10th %ile): {vc['features_extreme_low_variance']}")
            
            print("\n  Top features where Paul has unusually HIGH variance:")
            sorted_by_percentile = sorted(
                vc['feature_details'].items(),
                key=lambda x: x[1]['percentile'],
                reverse=True
            )[:10]
            for fname, fdata in sorted_by_percentile:
                print(f"    {fname}: {fdata['percentile']:.1f}th percentile (ratio: {fdata['variance_ratio']:.2f}x)")
            
            print("\n  Top features where Paul has unusually LOW variance:")
            sorted_by_percentile_low = sorted(
                vc['feature_details'].items(),
                key=lambda x: x[1]['percentile']
            )[:10]
            for fname, fdata in sorted_by_percentile_low:
                print(f"    {fname}: {fdata['percentile']:.1f}th percentile (ratio: {fdata['variance_ratio']:.2f}x)")
            
            pct_high = vc['pct_higher_variance']
            extreme_high = vc['features_extreme_high_variance']
            extreme_low = vc['features_extreme_low_variance']
            
            print("\n" + "-" * 70)
            if pct_high > 70 or extreme_high > extreme_low * 2:
                print(f"  VARIANCE VERDICT: Paul shows ELEVATED internal variance")
                print(f"                    compared to typical single authors.")
                print(f"                    This is CONSISTENT with multiple authorship.")
            elif pct_high < 30 or extreme_low > extreme_high * 2:
                print(f"  VARIANCE VERDICT: Paul shows REDUCED internal variance")
                print(f"                    compared to typical single authors.")
                print(f"                    This is CONSISTENT with single authorship.")
            else:
                print(f"  VARIANCE VERDICT: Paul's internal variance is TYPICAL")
                print(f"                    for single authors in this corpus.")
                print(f"                    Variance alone does not distinguish authorship.")
        
        print("\n" + "=" * 70)
        if len(z_scores) == 0:
            print(f"CONCLUSION: INSUFFICIENT DATA - No features could be analyzed.")
            print("            Check that discriminative features were properly generated.")
        elif avg_separation >= 0.7 and n_sig_01 / len(z_scores) >= 0.5:
            print(f"CONCLUSION: {self.target_author_name} shows STRONG STATISTICAL SEPARATION")
            print("            from contemporary authors on most discriminative features.")
        elif avg_separation >= 0.4 or n_sig_05 / len(z_scores) >= 0.3:
            print(f"CONCLUSION: {self.target_author_name} shows MODERATE STATISTICAL SEPARATION")
            print("            from contemporary authors on several features.")
        else:
            print(f"CONCLUSION: {self.target_author_name} shows LIMITED STATISTICAL SEPARATION")
            print("            from contemporary authors - style is within normal variation.")
        print("=" * 70 + "\n")
    
    def save_results(self, output_file: str = None):
        if output_file is None:
            output_file = self.base_path / f'clt_analysis_{self.target_author_name.replace(" ", "_")}.json'
        
        def convert_for_json(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_for_json(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_for_json(i) for i in obj]
            return obj
        
        results_json = convert_for_json(self.results)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results_json, f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to: {output_file}")
    
    def generate_visualizations(self, output_dir: str = None):
        if output_dir is None:
            output_dir = self.base_path / 'clt_results'
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\nGenerating visualizations...")
        
        self._plot_z_score_distribution(output_path)
        self._plot_feature_comparison(output_path)
        self._plot_ci_overlap_heatmap(output_path)
        self._plot_effect_sizes(output_path)
        
        print(f"Visualizations saved to: {output_path}\n")
    
    def _plot_z_score_distribution(self, output_path: Path):
        z_scores = self.results.get('z_scores_vs_population', {})
        if not z_scores:
            return
        
        z_values = [data['z_score'] for data in z_scores.values()]
        
        plt.figure(figsize=(10, 6))
        plt.hist(z_values, bins=30, edgecolor='black', alpha=0.7)
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Population Mean')
        plt.axvline(x=-1.96, color='orange', linestyle=':', linewidth=1.5, label='p=0.05 threshold')
        plt.axvline(x=1.96, color='orange', linestyle=':', linewidth=1.5)
        plt.xlabel('Z-Score')
        plt.ylabel('Frequency')
        plt.title(f'{self.target_author_name}: Z-Score Distribution vs. Population')
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path / 'z_score_distribution.png', dpi=300)
        plt.close()
    
    def _plot_feature_comparison(self, output_path: Path):
        target_stats = self.results.get('target_statistics', {})
        pop_stats = self.results.get('population_statistics', {})
        
        if not target_stats or not pop_stats:
            return
        
        features = list(target_stats.keys())[:20]
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        y_pos = np.arange(len(features))
        
        target_means = [target_stats[f]['mean'] for f in features]
        target_errors = [
            [target_stats[f]['mean'] - target_stats[f].get('ci_lower', target_stats[f]['mean'])
             for f in features],
            [target_stats[f].get('ci_upper', target_stats[f]['mean']) - target_stats[f]['mean']
             for f in features]
        ]
        
        pop_means = [pop_stats.get(f, {}).get('mean', 0) for f in features]
        pop_stds = [pop_stats.get(f, {}).get('std', 0) for f in features]
        
        ax.errorbar(target_means, y_pos - 0.15, xerr=target_errors, fmt='o', 
                   color='blue', label=self.target_author_name, capsize=3)
        ax.errorbar(pop_means, y_pos + 0.15, xerr=pop_stds, fmt='s', 
                   color='gray', label='Population', capsize=3, alpha=0.7)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.set_xlabel('Feature Value')
        ax.set_title(f'{self.target_author_name} vs Population: Feature Comparison')
        ax.legend()
        plt.tight_layout()
        plt.savefig(output_path / 'feature_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_ci_overlap_heatmap(self, output_path: Path):
        ci_comparisons = self.results.get('ci_comparisons', {})
        if not ci_comparisons:
            return
        
        authors = list(ci_comparisons.keys())
        if not authors:
            return
        
        sample_author = authors[0]
        features = list(ci_comparisons[sample_author].get('feature_comparisons', {}).keys())[:25]
        
        if not features:
            return
        
        matrix = []
        for author in authors:
            row = []
            fc = ci_comparisons[author].get('feature_comparisons', {})
            for feature in features:
                if feature in fc:
                    row.append(0 if fc[feature]['overlaps'] else 1)
                else:
                    row.append(0.5)
            matrix.append(row)
        
        plt.figure(figsize=(16, 10))
        sns.heatmap(matrix, 
                   xticklabels=[f[:25] for f in features],
                   yticklabels=authors,
                   cmap='RdYlGn_r',
                   cbar_kws={'label': 'CI Separation (1=separated, 0=overlapping)'})
        plt.title(f'{self.target_author_name}: CI Overlap with Reference Authors')
        plt.xlabel('Features')
        plt.ylabel('Reference Authors')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(output_path / 'ci_overlap_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_effect_sizes(self, output_path: Path):
        z_scores = self.results.get('z_scores_vs_population', {})
        if not z_scores:
            return
        
        sorted_features = sorted(
            z_scores.items(),
            key=lambda x: abs(x[1]['effect_size']),
            reverse=True
        )[:20]
        
        features = [f[0] for f in sorted_features]
        effect_sizes = [f[1]['effect_size'] for f in sorted_features]
        significant = [f[1]['significant_05'] for f in sorted_features]
        
        colors = ['darkblue' if s else 'lightblue' for s in significant]
        
        plt.figure(figsize=(12, 8))
        y_pos = np.arange(len(features))
        plt.barh(y_pos, effect_sizes, color=colors)
        plt.axvline(x=0, color='black', linewidth=0.5)
        plt.axvline(x=-0.8, color='red', linestyle='--', alpha=0.5, label='Large effect')
        plt.axvline(x=0.8, color='red', linestyle='--', alpha=0.5)
        plt.axvline(x=-0.5, color='orange', linestyle=':', alpha=0.5, label='Medium effect')
        plt.axvline(x=0.5, color='orange', linestyle=':', alpha=0.5)
        plt.yticks(y_pos, features)
        plt.xlabel("Cohen's d (Effect Size)")
        plt.title(f"{self.target_author_name}: Effect Sizes vs Population\n(dark = significant at p<0.05)")
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig(output_path / 'effect_sizes.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_detailed_report(self, output_file: str = None):
        if output_file is None:
            output_file = self.base_path / f'clt_analysis_{self.target_author_name.replace(" ", "_")}_REPORT.md'
        
        z_scores = self.results.get('z_scores_vs_population', {})
        ci_comparisons = self.results.get('ci_comparisons', {})
        target_stats = self.results.get('target_statistics', {})
        pop_stats = self.results.get('population_statistics', {})
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"# CLT-Informed Authorship Analysis: {self.target_author_name}\n\n")
            f.write(f"**Generated:** {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Executive Summary\n\n")
            n_sig_05 = len([z for z in z_scores.values() if z['significant_05']])
            n_sig_01 = len([z for z in z_scores.values() if z['significant_01']])
            n_sig_001 = len([z for z in z_scores.values() if z['significant_001']])
            avg_sep = np.mean([d['separation_rate'] for d in ci_comparisons.values()]) if ci_comparisons else 0
            
            f.write(f"- **Target Author:** {self.target_author_name}\n")
            f.write(f"- **Window Samples:** {len(self.target_window_features)}\n")
            f.write(f"- **Reference Authors:** {len(self.reference_authors)}\n")
            f.write(f"- **Features Analyzed:** {len(z_scores)}\n")
            if len(z_scores) > 0:
                f.write(f"- **Significant at p<0.05:** {n_sig_05} ({100*n_sig_05/len(z_scores):.1f}%)\n")
                f.write(f"- **Significant at p<0.01:** {n_sig_01} ({100*n_sig_01/len(z_scores):.1f}%)\n")
                f.write(f"- **Significant at p<0.001:** {n_sig_001} ({100*n_sig_001/len(z_scores):.1f}%)\n")
            else:
                f.write(f"- **WARNING:** No features could be statistically analyzed\n")
            f.write(f"- **Average CI Separation Rate:** {avg_sep:.1%}\n\n")
            
            if avg_sep >= 0.7 and n_sig_01 / len(z_scores) >= 0.5:
                f.write("**CONCLUSION:** Strong statistical separation from contemporary authors.\n\n")
            elif avg_sep >= 0.4 or n_sig_05 / len(z_scores) >= 0.3:
                f.write("**CONCLUSION:** Moderate statistical separation from contemporary authors.\n\n")
            else:
                f.write("**CONCLUSION:** Limited separation - style within normal variation.\n\n")
            
            f.write("---\n\n")
            f.write("## Methodology\n\n")
            f.write("This analysis applies Central Limit Theorem (CLT) principles to stylometric analysis:\n\n")
            f.write(f"1. **Sliding Window Sampling:** Texts divided into {self.window_size}-word windows ")
            f.write(f"with {self.window_step}-word steps\n")
            f.write(f"2. **Bootstrap Confidence Intervals:** {self.bootstrap_iterations} iterations ")
            f.write(f"at {self.confidence_level:.0%} confidence\n")
            f.write("3. **Population Testing:** Z-scores computed against pooled contemporary author distribution\n")
            f.write("4. **CI Comparisons:** Confidence interval overlap checked with each reference author\n\n")
            f.write("The CLT guarantees that sample means are approximately normally distributed, ")
            f.write("allowing rigorous statistical inference.\n\n")
            
            f.write("---\n\n")
            f.write("## Significant Features (p < 0.05)\n\n")
            f.write("Features where the target author significantly differs from the population mean:\n\n")
            
            sig_features = [(n, d) for n, d in z_scores.items() if d['significant_05']]
            sig_features.sort(key=lambda x: abs(x[1]['z_score']), reverse=True)
            
            f.write("| Feature | Target Mean | Pop. Mean | Pop. Std | Z-Score | p-value | Effect Size |\n")
            f.write("|---------|-------------|-----------|----------|---------|---------|-------------|\n")
            
            for name, data in sig_features:
                sig = "***" if data['significant_001'] else ("**" if data['significant_01'] else "*")
                f.write(f"| {name} | {data['target_mean']:.6f} | {data['population_mean']:.6f} | ")
                f.write(f"{data['population_std']:.6f} | {data['z_score']:+.2f} | ")
                f.write(f"{data['p_value']:.4f}{sig} | {data['effect_size']:+.2f} |\n")
            
            f.write("\n*Significance: \\* p<0.05, \\*\\* p<0.01, \\*\\*\\* p<0.001*\n\n")
            
            f.write("---\n\n")
            f.write("## CI Overlap with Reference Authors\n\n")
            f.write("How many features show non-overlapping confidence intervals:\n\n")
            
            sorted_authors = sorted(ci_comparisons.items(), key=lambda x: x[1]['separation_rate'], reverse=True)
            
            f.write("| Author | Overlap | Separation | Sep. Rate |\n")
            f.write("|--------|---------|------------|----------|\n")
            
            for author, data in sorted_authors:
                f.write(f"| {author} | {data['overlap_count']} | {data['separation_count']} | ")
                f.write(f"{data['separation_rate']:.1%} |\n")
            
            f.write(f"\n**Average Separation Rate:** {avg_sep:.1%}\n\n")
            
            f.write("---\n\n")
            f.write("## Top Effect Sizes\n\n")
            f.write("Features with largest practical differences (Cohen's d):\n\n")
            
            sorted_effects = sorted(z_scores.items(), key=lambda x: abs(x[1]['effect_size']), reverse=True)[:15]
            
            f.write("| Feature | Effect Size | Interpretation | Direction |\n")
            f.write("|---------|-------------|----------------|----------|\n")
            
            for name, data in sorted_effects:
                es = data['effect_size']
                if abs(es) >= 0.8:
                    interp = "Large"
                elif abs(es) >= 0.5:
                    interp = "Medium"
                elif abs(es) >= 0.2:
                    interp = "Small"
                else:
                    interp = "Negligible"
                direction = "Higher" if es > 0 else "Lower"
                f.write(f"| {name} | {es:+.3f} | {interp} | {direction} |\n")
            
            f.write("\n---\n\n")
            f.write("## Feature-by-Feature Details\n\n")
            
            for name in list(z_scores.keys())[:30]:
                z_data = z_scores.get(name, {})
                t_stat = target_stats.get(name, {})
                
                f.write(f"### {name}\n\n")
                f.write(f"- **Target Mean:** {t_stat.get('mean', 0):.6f}\n")
                f.write(f"- **Target 95% CI:** [{t_stat.get('ci_lower', 0):.6f}, {t_stat.get('ci_upper', 0):.6f}]\n")
                f.write(f"- **Population Mean:** {z_data.get('population_mean', 0):.6f}\n")
                f.write(f"- **Population Std:** {z_data.get('population_std', 0):.6f}\n")
                f.write(f"- **Z-Score:** {z_data.get('z_score', 0):+.3f}\n")
                f.write(f"- **P-Value:** {z_data.get('p_value', 1):.6f}\n")
                f.write(f"- **Effect Size:** {z_data.get('effect_size', 0):+.3f}\n")
                f.write(f"- **Significant:** {'Yes' if z_data.get('significant_05') else 'No'}\n\n")
            
            f.write("---\n\n")
            f.write("## Files Generated\n\n")
            f.write(f"- `clt_analysis_{self.target_author_name.replace(' ', '_')}.json` - Full statistical data\n")
            f.write("- `clt_results/z_score_distribution.png` - Distribution of z-scores\n")
            f.write("- `clt_results/feature_comparison.png` - Feature comparison with CIs\n")
            f.write("- `clt_results/ci_overlap_heatmap.png` - CI overlap matrix\n")
            f.write("- `clt_results/effect_sizes.png` - Effect size rankings\n")
        
        print(f"Detailed report saved to: {output_file}")


def main():
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python clt_authorship_analysis.py <target_author_directory> [author_name] [base_path]")
        print("\nExample:")
        print("  python clt_authorship_analysis.py './Paul versus all authors/pauline_letters' Paul ./")
        print("\nThis will:")
        print("  1. Load target author texts from the specified directory")
        print("  2. Load all reference authors from the base corpus")
        print("  3. Apply CLT-informed analysis (sliding windows + bootstrap CIs)")
        print("  4. Generate statistical comparisons and visualizations")
        return
    
    target_dir = sys.argv[1]
    author_name = sys.argv[2] if len(sys.argv) > 2 else "Target"
    base_path = sys.argv[3] if len(sys.argv) > 3 else os.path.dirname(os.path.abspath(__file__))
    
    print(f"Target directory: {target_dir}")
    print(f"Author name: {author_name}")
    print(f"Base path: {base_path}\n")
    
    analyzer = CLTAuthorshipAnalyzer(base_path)
    
    analyzer.load_target_author(target_dir, author_name)
    analyzer.load_reference_authors()
    
    results = analyzer.run_full_analysis()
    
    analyzer.save_results()
    analyzer.generate_visualizations()
    analyzer.generate_detailed_report()
    
    print("CLT analysis complete!")


if __name__ == "__main__":
    main()
