#!/usr/bin/env python3
import os
import sys
import json
import gc
import re
import statistics
import unicodedata
from pathlib import Path
from collections import defaultdict
import numpy as np

os.environ['CLTK_INTERACTIVE'] = 'FALSE'

try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    import logging
    logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers not available")

try:
    import stanza
    STANZA_AVAILABLE = True
except ImportError:
    STANZA_AVAILABLE = False

try:
    from cltk.nlp import NLP as CLTK_NLP_CLASS
    CLTK_AVAILABLE = True
except ImportError:
    CLTK_AVAILABLE = False

from pos_particle_features import compute_particle_pos_features, PARTICLE_VARIANTS

REPO_ROOT = Path(__file__).resolve().parent

MODELS_AND_FEATURES = [
    {
        'name': 'bowphs/GreBerta',
        'type': 'embedding',
        'max_length': 512,
        'top_features': ['char_2gram::ςἀ']
    },
    {
        'name': 'bowphs/PhilBerta',
        'type': 'embedding',
        'max_length': 512,
        'top_features': ['char_2gram::ςἀ', 'embedding_dim_62', 'embedding_dim_75']
    },
    {
        'name': 'nlpaueb/bert-base-greek-uncased-v1',
        'type': 'embedding',
        'max_length': 512,
        'top_features': ['char_2gram::ςἀ']
    },
    {
        'name': 'pranaydeeps/Ancient-Greek-BERT',
        'type': 'embedding',
        'max_length': 512,
        'top_features': ['char_2gram::ςἀ']
    },
    {
        'name': 'lgessler/microbert-ancient-greek-mxp',
        'type': 'embedding',
        'max_length': 256,
        'top_features': ['char_2gram::ςἀ']
    },
    {
        'name': 'lgessler/microbert-ancient-greek-mx',
        'type': 'embedding',
        'max_length': 256,
        'top_features': ['char_2gram::ςἀ']
    },
    {
        'name': 'lgessler/microbert-ancient-greek-m',
        'type': 'embedding',
        'max_length': 256,
        'top_features': ['char_2gram::ςἀ', 'embedding_dim_91', 'embedding_dim_74']
    },
    {
        'name': 'lgessler/greek_mpt',
        'type': 'embedding',
        'max_length': 512,
        'top_features': ['char_2gram::ςἀ', 'embedding_dim_53', 'embedding_dim_34']
    },
    {
        'name': 'bowphs/SPhilBerta',
        'type': 'embedding',
        'max_length': 512,
        'top_features': ['char_2gram::ςἀ', 'embedding_dim_14']
    },
    {
        'name': 'wantuta/roberta_classifier_menander2',
        'type': 'embedding',
        'max_length': 512,
        'top_features': ['char_2gram::ςἀ', 'embedding_dim_83', 'embedding_dim_90']
    },
    {
        'name': 'cltk_odycy',
        'type': 'cltk',
        'max_length': 0,
        'top_features': ['char_2gram::ἀν', 'particle_γαρ_freq', 'particle_γαρ_dep_discourse', 
                         'diphthong_ευ_freq', 'char_2gram::γέ']
    },
    {
        'name': 'stanza_grc_proiel',
        'type': 'stanza',
        'max_length': 0,
        'top_features': ['char_2gram::ςἀ']
    },
]

MULTI_TEXT_AUTHORS = [
    'Heron of Alexandria',
    'Lesbonax',
    'Philodemus',
    'Musonius Rufus',
    'Dionysius of Halicarnassus',
    'Clement of Rome',
    'Bion of Phlossa',
    'Philo of Alexandria',
    'Adamantius',
    'Flavius Josephus',
    'Chariton',
    'Pedianus Discorides',
]


def load_paul_texts():
    paul_dir = REPO_ROOT / 'Paul versus all authors' / 'pauline_letters'
    texts = {}
    for txt_file in paul_dir.glob('*.txt'):
        with open(txt_file, 'r', encoding='utf-8') as f:
            texts[txt_file.stem] = f.read()
    print(f"Loaded {len(texts)} Paul letters")
    return texts


def load_author_texts(author_name):
    author_dir = REPO_ROOT / author_name
    if not author_dir.exists():
        return {}
    texts = {}
    for txt_file in author_dir.glob('*.txt'):
        with open(txt_file, 'r', encoding='utf-8') as f:
            content = f.read()
            if len(content.split()) >= 500:
                texts[txt_file.stem] = content
    return texts


def clean_text_basic(text):
    text = unicodedata.normalize('NFD', text)
    greek_pattern = r'[^\u0370-\u03FF\u1F00-\u1FFF\u0300-\u036F\s]'
    text = re.sub(greek_pattern, '', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    text = text.lower()
    text = unicodedata.normalize('NFC', text)
    return text


def compute_char_2gram_freq(text, bigram):
    cleaned = clean_text_basic(text)
    text_no_spaces = re.sub(r'\s+', '', cleaned)
    total_bigrams = max(1, len(text_no_spaces) - 1)
    count = 0
    for i in range(len(text_no_spaces) - 1):
        if text_no_spaces[i:i+2] == bigram:
            count += 1
    return count / total_bigrams


def compute_diphthong_freq(text, diphthong):
    cleaned = clean_text_basic(text)
    text_no_spaces = re.sub(r'\s+', '', cleaned)
    total_chars = max(1, len(text_no_spaces))
    count = text_no_spaces.count(diphthong)
    return count / total_chars


class EmbeddingExtractor:
    def __init__(self, model_name, max_length=512):
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def load(self):
        try:
            cache_dir = os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface'))
            os.makedirs(cache_dir, exist_ok=True)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, cache_dir=cache_dir, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(self.model_name, cache_dir=cache_dir, trust_remote_code=True)
            self.model.to(self.device)
            self.model.eval()
            return True
        except Exception as e:
            print(f"  Failed to load {self.model_name}: {e}")
            return False
    
    def extract_embedding_features(self, text, feature_dims):
        if not self.tokenizer or not self.model:
            return {}
        
        try:
            words = text.split()
            chunk_size = self.max_length - 50
            all_embeddings = []
            
            for i in range(0, len(words), chunk_size):
                chunk = ' '.join(words[i:i + chunk_size])
                encoded = self.tokenizer(
                    chunk,
                    return_tensors='pt',
                    max_length=self.max_length,
                    truncation=True,
                    padding='max_length'
                )
                input_ids = encoded['input_ids'].to(self.device)
                attention_mask = encoded['attention_mask'].to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                    hidden_states = outputs.last_hidden_state
                    mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                    masked_hidden = hidden_states * mask
                    sum_hidden = masked_hidden.sum(dim=1)
                    count = mask.sum(dim=1)
                    mean_pooled = sum_hidden / count
                    all_embeddings.append(mean_pooled.cpu().numpy())
            
            if not all_embeddings:
                return {}
            
            avg_embedding = np.mean(np.vstack(all_embeddings), axis=0).flatten()
            
            features = {}
            for dim in feature_dims:
                if dim < len(avg_embedding):
                    features[f'embedding_dim_{dim}'] = float(avg_embedding[dim])
            
            return features
            
        except Exception as e:
            return {}
    
    def unload(self):
        if self.model:
            del self.model
            self.model = None
        if self.tokenizer:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class TaggerExtractor:
    def __init__(self, tagger_type):
        self.tagger_type = tagger_type
        self.nlp = None
    
    def load(self):
        try:
            if self.tagger_type == 'cltk':
                if not CLTK_AVAILABLE:
                    return False
                self.nlp = CLTK_NLP_CLASS("grc", suppress_banner=True)
            elif self.tagger_type == 'stanza':
                if not STANZA_AVAILABLE:
                    return False
                stanza.download('grc', processors='tokenize,pos', verbose=False)
                self.nlp = stanza.Pipeline('grc', processors='tokenize,pos', verbose=False)
            return True
        except Exception as e:
            print(f"  Failed to load {self.tagger_type}: {e}")
            return False
    
    def extract_particle_features(self, text):
        if not self.nlp:
            return {}
        
        try:
            if self.tagger_type == 'cltk':
                doc = self.nlp.analyze(text)
                tokens = []
                for word in doc.words:
                    tokens.append({
                        'text': word.string,
                        'pos': getattr(word, 'pos', None),
                        'dep': getattr(word, 'dependency_relation', None),
                        'morph': getattr(word, 'features', {})
                    })
            else:
                doc = self.nlp(text)
                tokens = []
                for sent in doc.sentences:
                    for word in sent.words:
                        tokens.append({
                            'text': word.text,
                            'pos': word.upos,
                            'dep': getattr(word, 'deprel', None),
                            'morph': {}
                        })
            
            token_strings = [t['text'] for t in tokens]
            pos_tags = [t.get('pos', '') or '' for t in tokens]
            dep_labels = [t.get('dep', '') or '' for t in tokens]
            return compute_particle_pos_features(token_strings, pos_tags, dep_labels)
        except Exception as e:
            return {}
    
    def unload(self):
        if self.nlp:
            del self.nlp
            self.nlp = None
        gc.collect()


def extract_features_for_text(text, model_config, extractor=None):
    features = {}
    feature_names = model_config['top_features']
    
    for feat in feature_names:
        if feat.startswith('char_2gram::'):
            bigram = feat.replace('char_2gram::', '')
            features[feat] = compute_char_2gram_freq(text, bigram)
        elif feat.startswith('diphthong_') and feat.endswith('_freq'):
            diphthong = feat.replace('diphthong_', '').replace('_freq', '')
            features[feat] = compute_diphthong_freq(text, diphthong)
        elif feat.startswith('embedding_dim_'):
            dim = int(feat.replace('embedding_dim_', ''))
            if extractor and isinstance(extractor, EmbeddingExtractor):
                emb_feats = extractor.extract_embedding_features(text, [dim])
                if feat in emb_feats:
                    features[feat] = emb_feats[feat]
        elif feat.startswith('particle_'):
            if extractor and isinstance(extractor, TaggerExtractor):
                particle_feats = extractor.extract_particle_features(text)
                if feat in particle_feats:
                    features[feat] = particle_feats[feat]
    
    return features


def compute_variance_comparison(paul_features_by_text, author_features_by_text):
    results = {}
    
    all_features = set()
    for feats in paul_features_by_text.values():
        all_features.update(feats.keys())
    for feats in author_features_by_text.values():
        all_features.update(feats.keys())
    
    for feat in all_features:
        paul_values = [f[feat] for f in paul_features_by_text.values() if feat in f]
        author_values = [f[feat] for f in author_features_by_text.values() if feat in f]
        
        if len(paul_values) >= 2 and len(author_values) >= 2:
            paul_var = statistics.variance(paul_values)
            author_var = statistics.variance(author_values)
            
            results[feat] = {
                'paul_variance': paul_var,
                'author_variance': author_var,
                'paul_higher': paul_var > author_var,
                'ratio': paul_var / author_var if author_var > 0 else float('inf')
            }
    
    return results


def main():
    print("=" * 80)
    print("PAUL'S VARIANCE ON MULTI-MODEL FEATURES")
    print("=" * 80)
    print()
    
    paul_texts = load_paul_texts()
    if not paul_texts:
        print("ERROR: Could not load Paul's letters")
        return
    
    author_texts = {}
    for author in MULTI_TEXT_AUTHORS:
        texts = load_author_texts(author)
        if texts:
            author_texts[author] = texts
            print(f"  {author}: {len(texts)} texts")
    
    print(f"\nLoaded texts for {len(author_texts)} comparison authors")
    print()
    
    all_results = {}
    
    for model_config in MODELS_AND_FEATURES:
        model_name = model_config['name']
        model_type = model_config['type']
        top_features = model_config['top_features']
        
        print("=" * 80)
        print(f"MODEL: {model_name}")
        print(f"Top features: {', '.join(top_features)}")
        print("=" * 80)
        
        extractor = None
        needs_model = any(f.startswith('embedding_dim_') for f in top_features) or \
                      any(f.startswith('particle_') for f in top_features)
        
        if needs_model:
            if model_type == 'embedding':
                extractor = EmbeddingExtractor(model_name, model_config['max_length'])
                if not extractor.load():
                    print(f"  Skipping {model_name} - failed to load")
                    continue
                print(f"  ✓ Loaded {model_name}")
            elif model_type in ['cltk', 'stanza']:
                extractor = TaggerExtractor(model_type)
                if not extractor.load():
                    print(f"  Skipping {model_name} - failed to load")
                    continue
                print(f"  ✓ Loaded {model_name}")
        
        paul_features_by_text = {}
        print("\n  Extracting Paul's features...")
        for letter_name, text in paul_texts.items():
            feats = extract_features_for_text(text, model_config, extractor)
            if feats:
                paul_features_by_text[letter_name] = feats
        
        print(f"  Extracted features from {len(paul_features_by_text)} Paul letters")
        
        model_results = {'features': top_features, 'comparisons': {}}
        
        for author, texts in author_texts.items():
            author_features_by_text = {}
            for text_name, text in texts.items():
                feats = extract_features_for_text(text, model_config, extractor)
                if feats:
                    author_features_by_text[text_name] = feats
            
            if author_features_by_text:
                comparison = compute_variance_comparison(paul_features_by_text, author_features_by_text)
                model_results['comparisons'][author] = comparison
        
        all_results[model_name] = model_results
        
        if extractor:
            extractor.unload()
        
        print(f"\n  Results for {model_name}:")
        for feat in top_features:
            higher_count = 0
            total_count = 0
            for author, comparison in model_results['comparisons'].items():
                if feat in comparison:
                    total_count += 1
                    if comparison[feat]['paul_higher']:
                        higher_count += 1
            
            if total_count > 0:
                pct = (higher_count / total_count) * 100
                print(f"    {feat}: Paul higher variance than {higher_count}/{total_count} authors ({pct:.1f}%)")
        
        print()
        gc.collect()
    
    print("\n" + "=" * 80)
    print("SUMMARY: PAUL'S VARIANCE ACROSS ALL MODELS")
    print("=" * 80)
    
    feature_summary = defaultdict(lambda: {'higher': 0, 'total': 0, 'ratios': []})
    
    for model_name, model_results in all_results.items():
        for author, comparison in model_results['comparisons'].items():
            for feat, data in comparison.items():
                feature_summary[feat]['total'] += 1
                if data['paul_higher']:
                    feature_summary[feat]['higher'] += 1
                if data['ratio'] != float('inf'):
                    feature_summary[feat]['ratios'].append(data['ratio'])
    
    print("\nFeature-by-Feature Analysis:")
    print("-" * 60)
    
    for feat, data in sorted(feature_summary.items(), key=lambda x: -x[1]['higher']/max(1,x[1]['total'])):
        pct = (data['higher'] / data['total']) * 100 if data['total'] > 0 else 0
        avg_ratio = statistics.mean(data['ratios']) if data['ratios'] else 0
        print(f"  {feat}:")
        print(f"    Paul higher than {data['higher']}/{data['total']} comparisons ({pct:.1f}%)")
        if avg_ratio > 0:
            print(f"    Average variance ratio (Paul/Author): {avg_ratio:.2f}x")
    
    total_higher = sum(d['higher'] for d in feature_summary.values())
    total_comparisons = sum(d['total'] for d in feature_summary.values())
    overall_pct = (total_higher / total_comparisons) * 100 if total_comparisons > 0 else 0
    
    print("\n" + "=" * 80)
    print(f"OVERALL: Paul has higher variance in {total_higher}/{total_comparisons} comparisons ({overall_pct:.1f}%)")
    print("=" * 80)
    
    if overall_pct > 75:
        print("\nCONCLUSION: Paul's variation is ABNORMALLY HIGH compared to single authors")
    elif overall_pct > 50:
        print("\nCONCLUSION: Paul shows ELEVATED variation compared to most single authors")
    else:
        print("\nCONCLUSION: Paul's variation is WITHIN NORMAL single-author ranges")
    
    output_path = REPO_ROOT / 'paul_multimodel_variance_results.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            'summary': {
                'total_higher': total_higher,
                'total_comparisons': total_comparisons,
                'percentage': overall_pct
            },
            'feature_summary': {k: {'higher': v['higher'], 'total': v['total'], 
                                     'avg_ratio': statistics.mean(v['ratios']) if v['ratios'] else None}
                                for k, v in feature_summary.items()},
            'detailed_results': {k: {a: {f: {'paul_var': d['paul_variance'], 
                                             'author_var': d['author_variance'],
                                             'paul_higher': d['paul_higher']}
                                        for f, d in comp.items()}
                                    for a, comp in v['comparisons'].items()}
                                for k, v in all_results.items()}
        }, f, indent=2, default=str)
    
    print(f"\nDetailed results saved to: {output_path}")


if __name__ == '__main__':
    main()

