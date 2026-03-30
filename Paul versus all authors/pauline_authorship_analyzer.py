#!/usr/bin/env python3
"""
Pauline Letters Single Authorship Analyzer
==========================================

This script analyzes the 14 Pauline letters to determine the probability of single authorship
using the discriminative features identified from ancient Greek authors.

Usage: python pauline_authorship_analyzer.py <pauline_letters_directory>

The approach:
1. Extract the top discriminative features from each letter
2. Calculate the variance within the Pauline corpus for each feature  
3. Compare this to the typical variance between different authors
4. Generate a probability score for single vs. multiple authorship
"""

import os
import json
import re
import statistics
import sys
import unicodedata
import numpy as np
from pathlib import Path
from collections import Counter

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from feature_utils import build_feature_spec, compute_discriminative_feature_values


class PaulineAuthorshipAnalyzer:
    def __init__(self):
        self.has_discriminators = False
        self.key_features = []
        self.feature_spec = None
        self.inter_author_stats = {}
        self.load_reference_data()
        
    def load_reference_data(self):
        """Load discriminative features from the ancient Greek analysis."""
        print("Loading reference data...")
        
        with open('results/best_discriminative_features.json', 'r', encoding='utf-8') as f:
            reference_features = json.load(f)
        
        self.key_features = reference_features
        self.feature_spec = build_feature_spec(reference_features)

        if not self.key_features:
            print("No discriminative features found. Analysis cannot proceed.")
            self.inter_author_stats = {}
            self.has_discriminators = False
            return

        print(f"Using {len(self.key_features)} discriminative features")
        
        # Calculate inter-author variance for each feature (how much authors differ)
        self.inter_author_stats = {}
        for feature in self.key_features:
            values = list(feature['author_values'].values())
            self.inter_author_stats[feature['feature']] = {
                'mean': statistics.mean(values),
                'variance': statistics.variance(values),
                'std_dev': statistics.stdev(values),
                'range': max(values) - min(values),
                'separation_score': feature['separation_score']
            }
        self.has_discriminators = True
    
    def clean_text(self, text, filename=""):
        text = unicodedata.normalize('NFD', text)
        greek_pattern = r'[^\u0370-\u03FF\u1F00-\u1FFF\u0300-\u036F\s]'
        text = re.sub(greek_pattern, '', text)
        text = re.sub(r'\s+', ' ', text).strip().lower()
        text = unicodedata.normalize('NFC', text)
        return text

    def extract_all_features(self, text):
        """Extract all discriminative features using shared feature_utils pipeline."""
        cleaned_text = self.clean_text(text)
        if not self.key_features or not self.feature_spec:
            return {}
        return compute_discriminative_feature_values(
            cleaned_text,
            self.key_features,
            self.feature_spec,
        )
    
    def analyze_pauline_corpus(self, corpus_directory):
        """Analyze the Pauline letters for single authorship probability."""
        print(f"\n=== Pauline Letters Authorship Analysis ===")
        print(f"Analyzing: {corpus_directory}")
        if not getattr(self, 'has_discriminators', False):
            print("Cannot analyze because no discriminative features met the accuracy requirement.")
            return
        
        corpus_path = Path(corpus_directory)
        if not corpus_path.exists():
            print(f"Error: Directory {corpus_directory} does not exist")
            return
        
        # Load all letters
        letter_files = list(corpus_path.glob("*.txt"))
        if not letter_files:
            print(f"Error: No .txt files found in {corpus_directory}")
            return
        
        print(f"Found {len(letter_files)} letters")
        
        # Extract features from each letter
        letter_features = {}
        letter_names = []
        
        for letter_file in letter_files:
            print(f"Processing: {letter_file.name}")
            
            try:
                with open(letter_file, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                word_count = len(text.split())
                print(f"  Word count: {word_count}")
                
                if word_count < 50:
                    print(f"  Warning: Very short letter ({word_count} words)")
                
                features = self.extract_all_features(text)
                
                letter_name = letter_file.stem
                letter_features[letter_name] = features
                letter_names.append(letter_name)
                
            except Exception as e:
                print(f"  Error reading {letter_file.name}: {e}")
        
        if len(letter_features) < 2:
            print("Error: Need at least 2 letters for comparison")
            return
        
        # Analyze consistency across letters
        return self.calculate_authorship_probability(letter_features, letter_names)
    
    def calculate_authorship_probability(self, letter_features, letter_names):
        """Calculate probability of single authorship."""
        print(f"\nAnalyzing consistency across {len(letter_names)} letters...")
        
        feature_analysis = {}
        consistency_scores = []
        
        # Analyze each key feature
        for feature_info in self.key_features:
            feature_name = feature_info['feature']
            feature_type = feature_info['feature_type']
            
            if feature_name not in self.inter_author_stats:
                continue
            
            # Collect values for this feature across all letters
            values = []
            for letter_name, features in letter_features.items():
                # Try exact match first, then try without _freq suffix for compatibility
                if feature_name in features:
                    values.append(features[feature_name])
                elif feature_name.replace('_freq', '') in features:
                    values.append(features[feature_name.replace('_freq', '')])
                elif f'{feature_name}_freq' in features:
                    values.append(features[f'{feature_name}_freq'])
                else:
                    # Feature not found, append 0
                    values.append(0.0)
            
            if len(values) < 2:
                continue
            
            # Calculate variance within Pauline corpus
            pauline_variance = statistics.variance(values) if len(values) > 1 else 0
            pauline_mean = statistics.mean(values)
            pauline_range = max(values) - min(values)
            
            # Get expected variance between different authors
            inter_author_variance = self.inter_author_stats[feature_name]['variance']
            inter_author_range = self.inter_author_stats[feature_name]['range']
            separation_score = self.inter_author_stats[feature_name]['separation_score']
            
            # Calculate consistency score
            # If Pauline variance is much smaller than inter-author variance = evidence for single author
            # If Pauline variance approaches inter-author variance = evidence for multiple authors
            
            if inter_author_variance > 0:
                variance_ratio = pauline_variance / inter_author_variance
                range_ratio = pauline_range / inter_author_range
                
                # Combine variance and range ratios (weighted by separation score)
                combined_ratio = (variance_ratio + range_ratio) / 2
                
                # Convert to consistency score (lower ratio = higher consistency = more likely single author)
                consistency = max(0, 1 - combined_ratio)
                
                # Weight by separation score (more reliable features count more)
                weighted_consistency = consistency * separation_score
                
                consistency_scores.append(weighted_consistency)
                
                feature_analysis[feature_name] = {
                    'pauline_values': values,
                    'pauline_variance': pauline_variance,
                    'pauline_mean': pauline_mean,
                    'pauline_range': pauline_range,
                    'inter_author_variance': inter_author_variance,
                    'inter_author_range': inter_author_range,
                    'variance_ratio': variance_ratio,
                    'range_ratio': range_ratio,
                    'consistency_score': consistency,
                    'weighted_consistency': weighted_consistency,
                    'separation_score': separation_score
                }
        
        # Calculate overall probability
        if consistency_scores:
            overall_consistency = statistics.mean(consistency_scores)
            # Convert to probability (0 = definitely multiple authors, 1 = definitely single author)
            probability = max(0.0, min(1.0, overall_consistency))
        else:
            probability = 0.5
            
        # Generate interpretation
        if probability >= 0.8:
            interpretation = "Strong evidence for single authorship"
        elif probability >= 0.6:
            interpretation = "Moderate evidence for single authorship" 
        elif probability >= 0.4:
            interpretation = "Mixed evidence - uncertain"
        elif probability >= 0.2:
            interpretation = "Moderate evidence for multiple authorship"
        else:
            interpretation = "Strong evidence for multiple authorship"
        
        # Generate detailed report
        self.generate_report(probability, interpretation, feature_analysis, letter_names)
        
        return probability, interpretation
    
    def generate_report(self, probability, interpretation, feature_analysis, letter_names):
        """Generate detailed analysis report."""
        print(f"\n{'='*60}")
        print(f"PAULINE LETTERS AUTHORSHIP ANALYSIS")
        print(f"{'='*60}")
        print(f"")
        print(f"Single Authorship Probability: {probability:.1%}")
        print(f"Interpretation: {interpretation}")
        print(f"")
        print(f"Letters analyzed: {len(letter_names)}")
        for name in letter_names:
            print(f"  • {name}")
        print(f"")
        
        # Show top evidence for each side
        sorted_features = sorted(feature_analysis.items(), 
                               key=lambda x: x[1]['weighted_consistency'], 
                               reverse=True)
        
        print(f"EVIDENCE FOR SINGLE AUTHORSHIP:")
        for feature_name, analysis in sorted_features[:3]:
            print(f"  • {feature_name}")
            print(f"    Consistency: {analysis['consistency_score']:.1%}")
            print(f"    Pauline variance: {analysis['pauline_variance']:.6f}")
            print(f"    Inter-author variance: {analysis['inter_author_variance']:.6f}")
            print(f"    Variance ratio: {analysis['variance_ratio']:.2f} (lower = more consistent)")
        
        print(f"")
        print(f"EVIDENCE AGAINST SINGLE AUTHORSHIP:")
        for feature_name, analysis in sorted_features[-3:]:
            print(f"  • {feature_name}")
            print(f"    Consistency: {analysis['consistency_score']:.1%}")
            print(f"    Pauline variance: {analysis['pauline_variance']:.6f}")
            print(f"    Inter-author variance: {analysis['inter_author_variance']:.6f}")
            print(f"    Variance ratio: {analysis['variance_ratio']:.2f} (higher = less consistent)")
        
        print(f"")
        print(f"METHODOLOGY:")
        print(f"- Used {len(self.key_features)} discriminative features from ancient Greek analysis")
        print(f"- Compared variance within Pauline corpus to variance between different authors")
        print(f"- Lower variance within Pauline corpus = evidence for single authorship")
        print(f"- Higher variance within Pauline corpus = evidence for multiple authorship")
        print(f"")
        print(f"{'='*60}")
        
        # Save results
        results = {
            'probability': probability,
            'interpretation': interpretation,
            'letter_count': len(letter_names),
            'letters': letter_names,
            'feature_analysis': feature_analysis,
            'methodology': {
                'features_used': len(feature_analysis),
                'comparison_basis': 'Variance within Pauline corpus vs. variance between 33 ancient Greek authors',
                'key_principle': 'Single author should show lower variance than multiple authors'
            }
        }
        
        output_file = "pauline_authorship_analysis.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"Detailed results saved to: {output_file}")

def main():
    """Main execution function."""
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python pauline_authorship_analyzer.py <pauline_letters_directory>")
        print("")
        print("The directory should contain the 14 Pauline letters as .txt files:")
        print("  Romans.txt, 1_Corinthians.txt, 2_Corinthians.txt, etc.")
        return
    
    corpus_directory = sys.argv[1]
    
    analyzer = PaulineAuthorshipAnalyzer()
    analyzer.analyze_pauline_corpus(corpus_directory)

if __name__ == "__main__":
    main()
