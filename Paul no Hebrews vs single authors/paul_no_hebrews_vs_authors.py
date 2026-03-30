#!/usr/bin/env python3

import os
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from feature_utils import (
    build_feature_spec,
    compute_discriminative_feature_values,
    build_bundle_stats,
    classify_with_bundle,
)



class PaulNoHebrewsVsSingleAuthorsAnalyzer:
    def __init__(self):
        self.has_discriminators = False
        self.discriminative_features = []
        self.feature_spec = None
        self.perfect_combinations = []
        self.author_feature_cache = {}
        self.load_reference_data()
        if getattr(self, 'has_discriminators', False):
            self.find_multi_text_authors()
        else:
            self.multi_text_authors = {}
        
    def load_reference_data(self):
        print("Loading discriminative features...")
        
        results_path = REPO_ROOT / 'results' / 'best_discriminative_features.json'
        with open(results_path, 'r', encoding='utf-8') as f:
            reference_features = json.load(f)
        
        self.discriminative_features = reference_features
        if not self.discriminative_features:
            print("No discriminative features found. Analysis will be skipped.")
            self.feature_spec = None
            self.has_discriminators = False
            return
        self.feature_spec = build_feature_spec(self.discriminative_features)
        self.has_discriminators = True
        print(f"Using {len(self.discriminative_features)} discriminative features")
        self.load_perfect_combinations(results_path.parent)

    def load_perfect_combinations(self, results_dir):
        combos_path = results_dir / 'perfect_feature_combinations.json'
        if combos_path.exists():
            with open(combos_path, 'r', encoding='utf-8') as f:
                self.perfect_combinations = json.load(f)
            print(f"Loaded {len(self.perfect_combinations)} perfect discriminator bundles")
        else:
            self.perfect_combinations = []
            print("No perfect discriminator bundles found.")
    
    def find_multi_text_authors(self):
        print("Finding authors with multiple texts...")
        
        self.multi_text_authors = {}
        
        for item in REPO_ROOT.iterdir():
            if (item.is_dir() and 
                not item.name.startswith('.') and 
                not item.name.startswith('__') and 
                item.name not in ['results', 'results documentation', 'results-fixed',
                                'test_corpora', 'assets', 'pipeline_logs', 'GCP Results',
                                'Paul versus all authors', 'Paul versus single authors',
                                'Paul no Hebrews vs single authors', 'Plato']):
                
                txt_files = list(item.glob('*.txt'))
                if len(txt_files) > 1:
                    total_words = 0
                    for txt_file in txt_files:
                        try:
                            with open(txt_file, 'r', encoding='utf-8') as f:
                                content = f.read()
                                total_words += len(content.split())
                        except:
                            pass
                    
                    if total_words >= 1000:
                        self.multi_text_authors[item.name] = {
                            'num_texts': len(txt_files),
                            'total_words': total_words,
                            'text_files': [f.name for f in txt_files]
                        }
        
        print(f"Found {len(self.multi_text_authors)} authors with multiple texts for comparison:")
        for author, info in self.multi_text_authors.items():
            print(f"  - {author}: {info['num_texts']} texts, {info['total_words']} words")
    
    def clean_text(self, text, filename=""):
        text = unicodedata.normalize('NFD', text)
        greek_pattern = r'[^\u0370-\u03FF\u1F00-\u1FFF\u0300-\u036F\s]'
        text = re.sub(greek_pattern, '', text)
        text = re.sub(r'\s+', ' ', text).strip().lower()
        text = unicodedata.normalize('NFC', text)
        return text
    
    def extract_all_features(self, text, filename=""):
        if not self.discriminative_features or not self.feature_spec:
            return {}
        cleaned_text = self.clean_text(text, filename=filename)
        return compute_discriminative_feature_values(
            cleaned_text,
            self.discriminative_features,
            self.feature_spec,
        )
    
    def extract_paul_features_no_hebrews(self):
        print("Extracting features from Paul's letters (excluding Hebrews)...")
        
        paul_letters_dir = REPO_ROOT / "Paul versus all authors" / "pauline_letters"
        if not paul_letters_dir.exists():
            print("Error: Paul's letters directory not found!")
            return {}
        
        paul_features = {}
        letter_files = list(paul_letters_dir.glob("*.txt"))
        
        letter_files = [f for f in letter_files if f.stem != "Hebrews"]
        
        for letter_file in letter_files:
            print(f"  Processing: {letter_file.name}")
            
            try:
                with open(letter_file, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                features = self.extract_all_features(text, filename=letter_file.name)
                letter_name = letter_file.stem
                paul_features[letter_name] = features
                
            except Exception as e:
                print(f"  Error reading {letter_file.name}: {e}")
        
        print(f"Extracted features from {len(paul_features)} Paul letters (Hebrews excluded)")
        return paul_features
    
    def extract_author_features(self, author_name):
        print(f"  Extracting features for {author_name}...")
        
        author_dir = REPO_ROOT / author_name
        if not author_dir.exists():
            return {}
        
        author_features = {}
        text_files = list(author_dir.glob("*.txt"))
        
        for text_file in text_files:
            try:
                with open(text_file, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                features = self.extract_all_features(text, filename=f"{author_name}/{text_file.name}")
                text_name = text_file.stem
                author_features[text_name] = features
                
            except Exception as e:
                print(f"    Error reading {text_file.name}: {e}")
        
        return author_features
    
    def calculate_author_variance(self, author_features):
        feature_variances = {}

        if not author_features:
            return {}

        discriminative_feature_names = [f['feature'] for f in self.discriminative_features]

        for feature_name in discriminative_feature_names:
            values = []
            for text_features in author_features.values():
                if feature_name in text_features:
                    values.append(text_features[feature_name])

            if len(values) > 1:
                feature_variances[feature_name] = statistics.variance(values)
            elif len(values) == 1:
                feature_variances[feature_name] = None
            else:
                feature_variances[feature_name] = None

        return feature_variances
    
    def compare_paul_to_authors(self):
        print("\n=== Paul (No Hebrews) vs Single Authors Analysis ===")
        if not getattr(self, 'has_discriminators', False):
            print("Skipping analysis because no discriminative features are available.")
            return
        
        paul_features = self.extract_paul_features_no_hebrews()
        if not paul_features:
            print("Could not extract Paul's features!")
            return
        
        paul_variances = self.calculate_author_variance(paul_features)
        print(f"Calculated variances for {len(paul_variances)} features from Paul (no Hebrews)")
        
        author_comparisons = {}
        
        print("\nComparing Paul (no Hebrews) to individual authors:")
        self.author_feature_cache = {}
        for author_name in self.multi_text_authors.keys():
            print(f"\nAnalyzing {author_name}...")
            
            author_features = self.extract_author_features(author_name)
            if len(author_features) < 2:
                print(f"  Insufficient texts for {author_name}")
                continue
            self.author_feature_cache[author_name] = author_features
            
            author_variances = self.calculate_author_variance(author_features)
            
            comparison = self.compare_variances(paul_variances, author_variances, author_name)
            author_comparisons[author_name] = comparison
        
        self.generate_comparative_analysis(paul_features, author_comparisons, paul_variances)
        self.evaluate_perfect_bundles(paul_features)
        
        return author_comparisons
    
    def compare_variances(self, paul_variances, author_variances, author_name):
        feature_comparisons = {}
        paul_higher_count = 0
        total_comparisons = 0

        for feature_name in paul_variances.keys():
            if feature_name in author_variances:
                paul_var = paul_variances[feature_name]
                author_var = author_variances[feature_name]

                if paul_var is None or author_var is None:
                    continue

                if author_var > 0:
                    ratio = paul_var / author_var
                    paul_higher = paul_var > author_var

                    feature_comparisons[feature_name] = {
                        'paul_variance': paul_var,
                        'author_variance': author_var,
                        'ratio': ratio,
                        'paul_higher': paul_higher
                    }

                    if paul_higher:
                        paul_higher_count += 1
                    total_comparisons += 1
        
        consistency_score = 1.0 - (paul_higher_count / total_comparisons) if total_comparisons > 0 else 0.5
        
        return {
            'author_name': author_name,
            'total_comparisons': total_comparisons,
            'paul_higher_count': paul_higher_count,
            'paul_higher_percentage': (paul_higher_count / total_comparisons * 100) if total_comparisons > 0 else 0,
            'consistency_score': consistency_score,
            'feature_comparisons': feature_comparisons
        }
    
    def evaluate_perfect_bundles(self, paul_features):
        if not self.perfect_combinations:
            print("\nNo perfect discriminator bundles available for evaluation.")
            return
        if not self.author_feature_cache:
            print("\nBundle evaluation skipped because no author features were cached.")
            return
        
        print("\n=== PERFECT BUNDLE ACCURACY (Paul w/o Hebrews vs Individual Authors) ===")
        bundle_limit = min(len(self.perfect_combinations), 10)
        for combo in self.perfect_combinations[:bundle_limit]:
            feature_names = combo.get('feature_names') or []
            if not feature_names:
                continue
            print(f"\nBundle: {combo.get('feature')} ({len(feature_names)} features)")
            for author_name, author_features in self.author_feature_cache.items():
                accuracy_info = self.evaluate_bundle_against_author(
                    feature_names,
                    paul_features,
                    author_name,
                    author_features
                )
                if not accuracy_info:
                    continue
                paul_acc = accuracy_info['paul_accuracy']
                author_acc = accuracy_info['author_accuracy']
                print(f"  - vs {author_name}: Paul's letters classified as Paul {paul_acc:.1%}, "
                      f"{author_name}'s texts classified correctly {author_acc:.1%}")
    
    def evaluate_bundle_against_author(self, bundle, paul_features, author_name, author_features):
        paul_texts = list(paul_features.values())
        author_texts = list(author_features.values())
        if not paul_texts or not author_texts:
            return None
        
        author_map = {
            "Paul": paul_texts,
            author_name: author_texts,
        }
        bundle_stats = build_bundle_stats(author_map, bundle)
        
        paul_correct = sum(
            1 for features in paul_texts
            if classify_with_bundle(features, bundle, bundle_stats) == "Paul"
        )
        author_correct = sum(
            1 for features in author_texts
            if classify_with_bundle(features, bundle, bundle_stats) == author_name
        )
        
        return {
            'paul_accuracy': paul_correct / len(paul_texts),
            'author_accuracy': author_correct / len(author_texts)
        }
    
    def generate_comparative_analysis(self, paul_features, author_comparisons, paul_variances):
        print(f"\n{'='*60}")
        print(f"PAUL (NO HEBREWS) VS INDIVIDUAL AUTHORS ANALYSIS")
        print(f"{'='*60}")
        
        total_authors = len(author_comparisons)
        consistency_scores = [comp['consistency_score'] for comp in author_comparisons.values()]
        
        if consistency_scores:
            avg_consistency = statistics.mean(consistency_scores)
            print(f"")
            print(f"Paul's letters analyzed: {len(paul_features)} (Hebrews excluded)")
            print(f"Authors compared against: {total_authors}")
            print(f"Average consistency with single authors: {avg_consistency:.1%}")
            print(f"")
        
        if avg_consistency >= 0.7:
            interpretation = "Paul's variation is NORMAL for a single author"
        elif avg_consistency >= 0.5:
            interpretation = "Paul's variation is MODERATE for a single author"
        elif avg_consistency >= 0.3:
            interpretation = "Paul's variation is HIGH for a single author"
        else:
            interpretation = "Paul's variation is ABNORMALLY HIGH for a single author"
        
        print(f"INTERPRETATION: {interpretation}")
        
        print(f"")
        print(f"IMPROVEMENT FROM EXCLUDING HEBREWS:")
        with_hebrews_consistency = None
        try:
            with open("paul_vs_authors_analysis.json", 'r', encoding='utf-8') as f:
                prev_results = json.load(f)
                with_hebrews_consistency = prev_results.get('average_consistency')
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            pass
        if with_hebrews_consistency is not None:
            print(f"Previous result (with Hebrews): {with_hebrews_consistency:.1%} average consistency")
            print(f"Current result (no Hebrews): {avg_consistency:.1%} average consistency")
            improvement = avg_consistency - with_hebrews_consistency
            if improvement > 0:
                print(f"Improvement: +{improvement:.1%} (better single-author consistency)")
            else:
                print(f"Change: {improvement:.1%} (worse consistency)")
        else:
            print(f"Could not load with-Hebrews baseline (run paul_vs_single_authors.py first)")
            print(f"Current result (no Hebrews): {avg_consistency:.1%} average consistency")
            improvement = None
        print(f"")
        
        sorted_authors = sorted(author_comparisons.items(), 
                               key=lambda x: x[1]['consistency_score'], 
                               reverse=True)
        
        print(f"AUTHORS MOST SIMILAR TO PAUL (lowest variance differences):")
        for i, (author_name, comp) in enumerate(sorted_authors[:5]):
            print(f"  {i+1}. {author_name}")
            print(f"     Consistency: {comp['consistency_score']:.1%}")
            print(f"     Paul higher variance: {comp['paul_higher_percentage']:.1f}% of features")
            print(f"     Comparisons: {comp['total_comparisons']} features")
        
        print(f"")
        print(f"AUTHORS MOST DIFFERENT FROM PAUL (highest variance differences):")
        for i, (author_name, comp) in enumerate(sorted_authors[-5:]):
            print(f"  {len(sorted_authors)-i}. {author_name}")
            print(f"     Consistency: {comp['consistency_score']:.1%}")
            print(f"     Paul higher variance: {comp['paul_higher_percentage']:.1f}% of features")
            print(f"     Comparisons: {comp['total_comparisons']} features")
        
        authors_paul_varies_less = sum(1 for comp in author_comparisons.values() if comp['consistency_score'] > 0.5)
        authors_paul_varies_more = total_authors - authors_paul_varies_less
        
        print(f"")
        print(f"SINGLE AUTHORSHIP ASSESSMENT:")
        print(f"Authors where Paul varies LESS (good): {authors_paul_varies_less}/{total_authors} ({authors_paul_varies_less/total_authors*100:.1f}%)")
        print(f"Authors where Paul varies MORE (bad): {authors_paul_varies_more}/{total_authors} ({authors_paul_varies_more/total_authors*100:.1f}%)")
        
        results = {
            'paul_letters_count': len(paul_features),
            'paul_letters': list(paul_features.keys()),
            'excluded_letters': ['Hebrews'],
            'authors_compared': total_authors,
            'average_consistency': avg_consistency,
            'with_hebrews_consistency': with_hebrews_consistency,
            'improvement_from_excluding_hebrews': improvement,
            'interpretation': interpretation,
            'author_comparisons': author_comparisons,
            'paul_variances': paul_variances,
            'ranked_authors': [(name, comp['consistency_score']) for name, comp in sorted_authors],
            'single_authorship_assessment': {
                'paul_varies_less_than': authors_paul_varies_less,
                'paul_varies_more_than': authors_paul_varies_more,
                'percentage_good': authors_paul_varies_less/total_authors*100
            }
        }
        
        output_file = "paul_no_hebrews_analysis.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"")
        print(f"{'='*60}")
        print(f"Detailed results saved to: {output_file}")

def main():
    analyzer = PaulNoHebrewsVsSingleAuthorsAnalyzer()
    analyzer.compare_paul_to_authors()

if __name__ == "__main__":
    main()
