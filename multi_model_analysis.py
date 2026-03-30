#!/usr/bin/env python3

import os
import re
import json
import pickle
import math
import gc
import psutil
from collections import defaultdict, Counter
from pathlib import Path
import unicodedata
import statistics
from itertools import combinations
import numpy as np
from typing import Dict, List, Optional, Tuple
import sys

try:
    from transformers import AutoTokenizer, AutoModel, AutoProcessor
    import torch
    import logging
    logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers library not available. Install with: pip install transformers torch")

from feature_utils import (
    build_feature_spec,
    compute_discriminative_feature_values,
    build_bundle_stats,
    classify_with_bundle,
    CASE_ENDINGS,
    VERB_ENDINGS,
    SIMPLE_VOWELS,
    CONSONANT_CLUSTERS,
    _is_greek_vowel,
    _get_base_char,
    _count_diphthongs,
)
from pos_particle_features import compute_particle_pos_features, PARTICLE_VARIANTS

try:
    import stanza
    STANZA_AVAILABLE = True
except ImportError:
    STANZA_AVAILABLE = False
    stanza = None

try:
    from cltk.nlp import NLP as CLTK_NLP_CLASS
    CLTK_AVAILABLE = True
except ImportError:
    CLTK_AVAILABLE = False
    CLTK_NLP_CLASS = None

SKIPPED_MODELS = [
    'pnadel/llama38B_grc2eng_alignment',  # 8B params, requires ~30GB RAM - too large for most systems
    'clemeth/ancient-greek-bert-finetuned-proiel-tag-parse',  # Tokenizer config broken/missing on HuggingFace
    'ryderwishart/semdom-ancient-greek',  # Tokenizer config broken/missing on HuggingFace
    'altsoph/bert-base-ancientgreek-uncased',  # Consistently fails: stat: path should be string, not NoneType
]

ANCIENT_GREEK_MODELS = [
    # Embedding models
    {'name': 'bowphs/GreBerta', 'type': 'fill-mask', 'max_length': 512, 'run_mode': 'embedding'},
    {'name': 'bowphs/PhilBerta', 'type': 'fill-mask', 'max_length': 512, 'run_mode': 'embedding'},
    {'name': 'nlpaueb/bert-base-greek-uncased-v1', 'type': 'fill-mask', 'max_length': 512, 'run_mode': 'embedding'},
    {'name': 'pranaydeeps/Ancient-Greek-BERT', 'type': 'feature-extraction', 'max_length': 512, 'run_mode': 'embedding'},
    {'name': 'lgessler/microbert-ancient-greek-mxp', 'type': 'feature-extraction', 'max_length': 256, 'run_mode': 'embedding'},
    {'name': 'lgessler/microbert-ancient-greek-mx', 'type': 'feature-extraction', 'max_length': 256, 'run_mode': 'embedding'},
    {'name': 'lgessler/microbert-ancient-greek-m', 'type': 'feature-extraction', 'max_length': 256, 'run_mode': 'embedding'},
    {'name': 'lgessler/greek_mpt', 'type': 'feature-extraction', 'max_length': 512, 'run_mode': 'embedding'},
    {'name': 'bowphs/SPhilBerta', 'type': 'sentence-similarity', 'max_length': 512, 'run_mode': 'embedding'},
    {'name': 'wantuta/roberta_classifier_menander2', 'type': 'text-classification', 'max_length': 512, 'run_mode': 'embedding'},
    # SKIPPED: pnadel/llama38B_grc2eng_alignment - 8B params, uses ~30GB RAM, causes OOM on 62GB systems
    # Tagger models for particle+POS context features
    {'name': 'cltk_odycy', 'type': 'cltk-odycy', 'max_length': 0, 'run_mode': 'tagger'},
    {'name': 'stanza_grc_proiel', 'type': 'stanza', 'max_length': 0, 'run_mode': 'tagger'},
    # SKIPPED: clemeth/ancient-greek-bert-finetuned-proiel-tag-parse - tokenizer config broken
    # SKIPPED: ryderwishart/semdom-ancient-greek - tokenizer config broken
]

FEATURE_ACCURACY_THRESHOLD = 0.5
COMBINATION_MIN_SIZE = 2
COMBINATION_MAX_FEATURES = 25
COMBINATION_CANDIDATE_LIMIT = 25
COMBINATION_RESULTS_LIMIT = 10
COMBINATION_EXPANSION_LIMIT = 50


class ModelFeatureExtractor:
    def __init__(self, model_name: str, model_type: str, max_length: int = 512):
        self.model_name = model_name
        self.model_type = model_type
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def load_model(self):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library required")
        try:
            import os
            cache_dir = os.environ.get('HF_HOME', os.environ.get('TRANSFORMERS_CACHE', os.path.expanduser('~/.cache/huggingface')))
            os.makedirs(cache_dir, exist_ok=True)
            print(f"  Loading {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=cache_dir,
                trust_remote_code=True
            )
            self.model = AutoModel.from_pretrained(
                self.model_name,
                cache_dir=cache_dir,
                trust_remote_code=True
            )
            self.model.to(self.device)
            self.model.eval()
            print(f"  ✓ Loaded {self.model_name} on {self.device}")
            return True
        except Exception as e:
            print(f"  ✗ Failed to load {self.model_name}: {e}")
            return False
    
    def preprocess_with_model(self, text: str) -> str:
        if not self.tokenizer:
            return text
        
        try:
            tokens = self.tokenizer.tokenize(text)
            decoded = self.tokenizer.convert_tokens_to_string(tokens)
            return decoded
        except Exception as e:
            return text
    
    def extract_embeddings(self, text: str) -> Optional[np.ndarray]:
        if not self.tokenizer or not self.model:
            return None
        
        try:
            words = text.split()
            # Estimate ~2 subword tokens per Greek word (conservative for polytonic BPE)
            tokens_per_word = 2
            chunk_size = max(50, (self.max_length - 50) // tokens_per_word)
            word_chunks = []
            for i in range(0, len(words), chunk_size):
                chunk = ' '.join(words[i:i + chunk_size])
                word_chunks.append(chunk)
            
            if not word_chunks:
                word_chunks = [text]
            
            chunk_embeddings = []
            for chunk_text in word_chunks:
                encoded = self.tokenizer(
                    chunk_text,
                    return_tensors='pt',
                    max_length=self.max_length,
                    truncation=True,
                    padding=True
                )
                
                inputs = {
                    'input_ids': encoded['input_ids'].to(self.device),
                    'attention_mask': encoded['attention_mask'].to(self.device)
                }
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                
                if hasattr(outputs, 'last_hidden_state'):
                    emb = outputs.last_hidden_state
                elif hasattr(outputs, 'pooler_output'):
                    emb = outputs.pooler_output
                else:
                    emb = outputs[0]
                
                if len(emb.shape) > 2:
                    emb = emb.mean(dim=1)
                
                chunk_embeddings.append(emb.cpu().numpy().flatten())
            
            if not chunk_embeddings:
                return None
            return np.mean(chunk_embeddings, axis=0)
        except Exception as e:
            print(f"    Error extracting embeddings: {e}")
            return None
    
    def extract_features_from_embeddings(self, embeddings: np.ndarray, feature_dim: int = 100) -> Dict[str, float]:
        if embeddings is None or len(embeddings) == 0:
            return {}
        
        features = {}
        
        if len(embeddings) > feature_dim:
            indices = np.linspace(0, len(embeddings) - 1, feature_dim, dtype=int)
            sampled = embeddings[indices]
        else:
            sampled = embeddings
        
        for i, val in enumerate(sampled):
            features[f'embedding_dim_{i}'] = float(val)
        
        features['embedding_mean'] = float(np.mean(embeddings))
        features['embedding_std'] = float(np.std(embeddings))
        features['embedding_max'] = float(np.max(embeddings))
        features['embedding_min'] = float(np.min(embeddings))
        
        return features
    
    def unload_model(self):
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None


class HFTaggerFeatureExtractor:
    def __init__(self, model_name: str, max_length: int = 512):
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def load_model(self):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library required")
        try:
            from transformers import AutoModelForTokenClassification
            import os
            cache_dir = os.environ.get('HF_HOME', os.environ.get('TRANSFORMERS_CACHE', os.path.expanduser('~/.cache/huggingface')))
            os.makedirs(cache_dir, exist_ok=True)
            print(f"  Loading tagger {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=cache_dir,
                trust_remote_code=True,
                use_fast=True
            )
            self.model = AutoModelForTokenClassification.from_pretrained(
                self.model_name,
                cache_dir=cache_dir,
                trust_remote_code=True
            )
            self.model.to(self.device)
            self.model.eval()
            print(f"  ✓ Loaded tagger {self.model_name} on {self.device}")
            return True
        except Exception as e:
            print(f"  ✗ Failed to load tagger {self.model_name}: {e}")
            return False
    
    def unload_model(self):
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
    
    def predict_tags(self, text: str) -> Optional[Dict[str, List[str]]]:
        if not self.tokenizer or not self.model:
            return None
        try:
            words = text.split()
            if not words:
                return None
            
            max_words = self.max_length - 50
            if len(words) > max_words:
                words = words[:max_words]
            
            inputs = self.tokenizer(
                words,
                is_split_into_words=True,
                return_tensors='pt',
                truncation=True,
                padding=True,
                max_length=self.max_length
            )
            word_ids = inputs.word_ids()
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.model(**inputs)
            logits = outputs.logits.cpu().numpy()
            predictions = logits.argmax(axis=-1)[0]
            id2label = self.model.config.id2label
            
            word_tags = [None] * len(words)
            for idx, word_id in enumerate(word_ids):
                if word_id is None:
                    continue
                if word_tags[word_id] is None:
                    tag = id2label.get(int(predictions[idx]), "UNK")
                    word_tags[word_id] = tag
            word_tags = [t if t is not None else "UNK" for t in word_tags]
            return {"tokens": words, "tags": word_tags}
        except Exception as e:
            print(f"    Tagging failed for {self.model_name}: {e}")
            return None


class StanzaTaggerFeatureExtractor:
    def __init__(self, model_name: str = "stanza_grc_proiel"):
        self.model_name = model_name
        self.pipeline = None
    
    def load_model(self):
        if not STANZA_AVAILABLE:
            print("  ✗ Stanza not available; install stanza to use.")
            return False
        try:
            print("  Loading Stanza grc_proiel (tokenize,pos)...")
            stanza.download('grc', package='proiel', processors='tokenize,pos', verbose=False)
            self.pipeline = stanza.Pipeline('grc', package='proiel', processors='tokenize,pos', tokenize_no_ssplit=True, verbose=False)
            print("  ✓ Loaded Stanza grc_proiel")
            return True
        except Exception as e:
            print(f"  ✗ Failed to load Stanza grc_proiel: {e}")
            return False
    
    def predict_tags(self, text: str) -> Optional[Dict[str, List[str]]]:
        if not self.pipeline:
            return None
        try:
            doc = self.pipeline(text)
            tokens = []
            tags = []
            deps = []
            head_lemmas = []
            head_pos = []
            cases = []
            morphs = []
            head_morphs = []
            for sent in doc.sentences:
                for word in sent.words:
                    tokens.append(word.text)
                    tags.append(word.xpos or word.upos or "UNK")
                    deps.append(word.deprel or "UNK")
                    m_dict = {}
                    if word.feats:
                        for feat in word.feats.split('|'):
                            if '=' in feat:
                                k, v = feat.split('=', 1)
                                m_dict[k] = v
                    morphs.append(m_dict)
                    # head lemma/pos: need head index; stanza head is 0-based? Actually head id
                    h_idx = (word.head - 1) if word.head is not None else None
                    if h_idx is not None and h_idx >= 0 and h_idx < len(sent.words):
                        h_word = sent.words[h_idx]
                        head_lemmas.append(h_word.lemma or h_word.text)
                        head_pos.append(h_word.xpos or h_word.upos or "UNK")
                        h_m_dict = {}
                        if h_word.feats:
                            for feat in h_word.feats.split('|'):
                                if '=' in feat:
                                    k, v = feat.split('=', 1)
                                    h_m_dict[k] = v
                        head_morphs.append(h_m_dict)
                    else:
                        head_lemmas.append("ROOT")
                        head_pos.append("ROOT")
                        head_morphs.append({})
                    # case from feats
                    case_val = None
                    if word.feats:
                        for feat in word.feats.split('|'):
                            if feat.startswith("Case="):
                                case_val = feat.split('=',1)[1]
                                break
                    cases.append(case_val or "UNK")
            if not tokens:
                return None
            return {"tokens": tokens, "tags": tags, "deps": deps, "head_lemmas": head_lemmas, "head_pos": head_pos, "cases": cases, "morphs": morphs, "head_morphs": head_morphs}
        except Exception as e:
            print(f"    Stanza tagging failed: {e}")
            return None
    
    def unload_model(self):
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None


class CLTKOdycyTagger:
    def __init__(self):
        self.model_name = "cltk_odycy"
        self.cltk_nlp = None
    
    def load_model(self):
        if not CLTK_AVAILABLE or CLTK_NLP_CLASS is None:
            print("  ✗ CLTK not available.")
            return False
        try:
            print("  Loading CLTK OdyCy pipeline...")
            self.cltk_nlp = CLTK_NLP_CLASS("grc", suppress_banner=False)
            print("  ✓ Loaded CLTK OdyCy")
            return True
        except Exception as e:
            print(f"  ✗ Failed to load CLTK OdyCy: {e}")
            return False
    
    def predict_tags(self, text: str) -> Optional[Dict[str, List[str]]]:
        if not self.cltk_nlp:
            return None
        try:
            doc = self.cltk_nlp.analyze(text=text)
            tokens = []
            tags = []
            deps = []
            head_lemmas = []
            head_pos = []
            cases = []
            morphs = []
            head_morphs = []
            for w in doc.words:
                tokens.append(w.string)
                # prefer UPOS/pos fields if present
                tag = getattr(w, "upos", None) or getattr(w, "pos", None) or getattr(w, "xpos", None) or "UNK"
                tags.append(tag)
                # deps/head if spaCy attrs present
                dep = getattr(w, "dep", None) or getattr(w, "dependency_relation", None)
                deps.append(dep if dep else "UNK")
                head = getattr(w, "head", None)
                if head:
                    head_lemmas.append(getattr(head, "lemma", None) or getattr(head, "string", None) or "ROOT")
                    head_pos.append(getattr(head, "pos", None) or getattr(head, "upos", None) or getattr(head, "xpos", None) or "ROOT")
                else:
                    head_lemmas.append("ROOT")
                    head_pos.append("ROOT")
                # morph if available
                case_val = None
                morph = getattr(w, "morph", None)
                m_dict = {}
                if morph and hasattr(morph, "get"):
                    for key in ["Case", "Gender", "Number", "Person", "Mood", "Voice", "Tense"]:
                        mval = morph.get(key)
                        if mval:
                            val = mval[0] if isinstance(mval, list) else str(mval)
                            m_dict[key] = val
                    case_val = m_dict.get("Case")
                morphs.append(m_dict)
                cases.append(case_val or "UNK")
                # head morph if available
                if head and hasattr(head, "morph") and hasattr(head.morph, "get"):
                    h_m_dict = {}
                    for key in ["Case", "Gender", "Number", "Person", "Mood", "Voice", "Tense"]:
                        mval = head.morph.get(key)
                        if mval:
                            val = mval[0] if isinstance(mval, list) else str(mval)
                            h_m_dict[key] = val
                    head_morphs.append(h_m_dict)
                else:
                    head_morphs.append({})
            if not tokens:
                return None
            return {"tokens": tokens, "tags": tags, "deps": deps, "head_lemmas": head_lemmas, "head_pos": head_pos, "cases": cases, "morphs": morphs, "head_morphs": head_morphs}
        except Exception as e:
            print(f"    CLTK tagging failed: {e}")
            return None
    
    def unload_model(self):
        if self.cltk_nlp is not None:
            del self.cltk_nlp
            self.cltk_nlp = None


class MultiModelAnalyzer:
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.authors = {}
        self.author_texts = {}
        self.word_count_threshold = 1000
        self.models = []
        self.model_results = {}
        self.char_ngram_sizes = [2, 3, 4]
        self.word_ngram_sizes = [2, 3]
        
    def load_texts(self):
        print("Loading texts (raw, will be preprocessed per model)...")
        
        excluded_dirs = [
            'results',
            'results documentation',
            '__pycache__',
            'Paul versus all authors',
            'Paul versus single authors',
            'Paul no Hebrews vs single authors',
            'test_corpora',
            'Plato',
        ]
        
        for author_dir in self.base_path.iterdir():
            if author_dir.is_dir() and author_dir.name not in excluded_dirs:
                author_name = author_dir.name
                author_texts = []
                total_words = 0
                
                for text_file in author_dir.glob("*.txt"):
                    try:
                        print(f"  Processing {author_name}/{text_file.name}...")
                        with open(text_file, 'r', encoding='utf-8') as f:
                            content = f.read()
                            content = self.clean_text_basic(content)
                            if content:
                                words = len(content.split())
                                total_words += words
                                author_texts.append({
                                    'filename': text_file.name,
                                    'content': content,
                                    'word_count': words
                                })
                                print(f"  Completed {author_name}/{text_file.name}: {words} words total\n")
                    except Exception as e:
                        print(f"  Error reading {text_file}: {e}\n")
                        continue
                
                if total_words >= self.word_count_threshold:
                    self.authors[author_name] = {
                        'texts': author_texts,
                        'total_words': total_words,
                        'num_texts': len(author_texts)
                    }
                    combined_text = ' '.join([text['content'] for text in author_texts])
                    self.author_texts[author_name] = combined_text
                    print(f"✓ {author_name}: {total_words:,} words in {len(author_texts)} texts")
                else:
                    print(f"✗ {author_name}: Only {total_words} words (< {self.word_count_threshold})")
        
        print(f"\nIncluded {len(self.authors)} authors with sufficient text volume.")
        return self.authors
    
    def clean_text_basic(self, text):
        text = unicodedata.normalize('NFD', text)
        greek_pattern = r'[^\u0370-\u03FF\u1F00-\u1FFF\u0300-\u036F\s]'
        text = re.sub(greek_pattern, '', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        text = text.lower()
        text = unicodedata.normalize('NFC', text)
        return text
    
    def load_models(self):
        print("\nPreparing model configurations...")
        print("=" * 80)
        self.model_configs = ANCIENT_GREEK_MODELS
        if SKIPPED_MODELS:
            print(f"⚠ Skipping {len(SKIPPED_MODELS)} model(s) due to memory requirements:")
            for skipped in SKIPPED_MODELS:
                print(f"    - {skipped}")
        print(f"✓ {len(self.model_configs)} models configured for sequential loading")
        return len(self.model_configs) > 0
    
    def _create_extractor(self, model_config):
        run_mode = model_config.get('run_mode', 'embedding')
        extractor = None
        if run_mode == 'embedding':
            extractor = ModelFeatureExtractor(
                model_config['name'],
                model_config['type'],
                model_config.get('max_length', 512)
            )
        elif run_mode == 'tagger':
            if model_config['type'] == 'hf-tagger':
                extractor = HFTaggerFeatureExtractor(
                    model_config['name'],
                    model_config.get('max_length', 512)
                )
            elif model_config['type'] == 'stanza':
                extractor = StanzaTaggerFeatureExtractor(model_config['name'])
            elif model_config['type'] == 'cltk-odycy':
                extractor = CLTKOdycyTagger()
        return extractor
    
    def extract_model_features(self, model_extractor):
        print(f"\nExtracting features using {model_extractor.model_name}...")
        print("-" * 80)
        
        author_features = {}
        text_feature_cache = defaultdict(dict)
        
        # Embedding-style models
        if isinstance(model_extractor, ModelFeatureExtractor):
            print(f"  Using model tokenizer preprocessing")
            for author, data in self.authors.items():
                print(f"  Processing {author}...")
                author_feat_list = []
                
                for text_entry in data['texts']:
                    original_text = text_entry['content']
                    classical = self.compute_classical_features(original_text)
                    processed_text = model_extractor.preprocess_with_model(original_text)
                    embeddings = model_extractor.extract_embeddings(processed_text)
                    if embeddings is not None:
                        emb_features = model_extractor.extract_features_from_embeddings(embeddings)
                        features = {**classical, **emb_features}
                        text_feature_cache[author][text_entry['filename']] = features
                        author_feat_list.append(features)
                    del embeddings
                    gc.collect()
                
                author_features[author] = self._average_feature_maps(author_feat_list)
                del author_feat_list
                gc.collect()
            return author_features, text_feature_cache
        
        # Tagger-style models: particle + POS context features
        if isinstance(model_extractor, (HFTaggerFeatureExtractor, StanzaTaggerFeatureExtractor, CLTKOdycyTagger)):
            has_dep = isinstance(model_extractor, (StanzaTaggerFeatureExtractor, CLTKOdycyTagger))
            print(f"  Using particle + POS context features (dep/morph supported: {has_dep})")
            for author, data in self.authors.items():
                print(f"  Processing {author}...")
                author_feat_list = []
                
                for text_entry in data['texts']:
                    original_text = text_entry['content']
                    classical = self.compute_classical_features(original_text)
                    tagged = model_extractor.predict_tags(original_text)
                    if not tagged:
                        continue
                    tokens = tagged["tokens"]
                    tags = tagged["tags"]
                    deps = tagged.get("deps")
                    head_lemmas = tagged.get("head_lemmas")
                    head_pos = tagged.get("head_pos")
                    cases = tagged.get("cases")
                    morphs = tagged.get("morphs")
                    head_morphs = tagged.get("head_morphs")
                    feat = compute_particle_pos_features(
                        tokens,
                        tags,
                        dep_labels=deps,
                        head_lemmas=head_lemmas,
                        head_pos=head_pos,
                        cases=cases,
                        morphs=morphs,
                        head_morphs=head_morphs,
                    )
                    if feat:
                        merged = {**classical, **feat}
                        author_feat_list.append(merged)
                        text_feature_cache[author][text_entry['filename']] = merged
                    del tagged
                    gc.collect()
                
                author_features[author] = self._average_feature_maps(author_feat_list)
                del author_feat_list
                gc.collect()
            return author_features, text_feature_cache
        
        print("  Unknown model extractor type; skipping.")
        return {}, defaultdict(dict)

    def _average_feature_maps(self, feature_list: List[Dict[str, float]]) -> Dict[str, float]:
        if not feature_list:
            return {}
        agg = defaultdict(float)
        for feat in feature_list:
            for k, v in feat.items():
                agg[k] += v
        return {k: v / len(feature_list) for k, v in agg.items() if len(feature_list) > 0}
    
    def compute_classical_features(self, text: str) -> Dict[str, float]:
        cleaned = self.clean_text_basic(text)
        words = cleaned.split()
        total_words = len(words)
        total_chars = len(cleaned.replace(' ', ''))
        features = {}
        
        # Morphological: particles, case endings, verb endings
        for base, variants in PARTICLE_VARIANTS.items():
            count = sum(1 for w in words if w in variants)
            features[f'particle_{base}_freq'] = count / total_words if total_words else 0.0
        for case_name, endings in CASE_ENDINGS.items():
            count = sum(1 for w in words if any(w.endswith(e) for e in endings))
            features[case_name] = count / total_words if total_words else 0.0
        for verb_name, endings in VERB_ENDINGS.items():
            count = sum(1 for w in words if any(w.endswith(e) for e in endings))
            features[verb_name] = count / total_words if total_words else 0.0
        
        # Phonetic (polytonic-aware)
        if total_chars > 0:
            text_no_spaces = cleaned.replace(' ', '')
            vowel_count = sum(1 for ch in text_no_spaces if _is_greek_vowel(ch))
            features['vowel_ratio'] = vowel_count / total_chars
            for v in SIMPLE_VOWELS:
                features[f'vowel_{v}_freq'] = sum(
                    1 for ch in text_no_spaces if _get_base_char(ch) == v
                ) / total_chars
            for cl in CONSONANT_CLUSTERS:
                features[f'cluster_{cl}_freq'] = text_no_spaces.count(cl) / total_chars
            diphthong_counts = _count_diphthongs(text_no_spaces)
            for key, count in diphthong_counts.items():
                features[key] = count / total_chars
        else:
            features['vowel_ratio'] = 0.0
        
        # Vocabulary richness
        if total_words > 0:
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
        else:
            features['ttr_simple'] = 0.0
        
        # Word lengths
        if words and total_words > 0:
            lengths = [len(w) for w in words]
            features['avg_length'] = statistics.mean(lengths)
            features['median_length'] = statistics.median(lengths)
            features['std_length'] = statistics.stdev(lengths) if len(lengths) > 1 else 0.0
            features['max_length'] = max(lengths)
            features['min_length'] = min(lengths)
            length_freq = Counter(lengths)
            for l in range(1, 21):
                features[f'length_{l}_freq'] = length_freq.get(l, 0) / total_words
        else:
            features['avg_length'] = 0.0
        
        # Char n-grams
        text_no_spaces = re.sub(r'\s+', '', cleaned)
        for n in self.char_ngram_sizes:
            if len(text_no_spaces) >= n:
                ngrams = [text_no_spaces[i:i+n] for i in range(len(text_no_spaces)-n+1)]
                counter = Counter(ngrams)
                total = len(ngrams)
                for gram, cnt in counter.items():
                    features[f'char_{n}gram::{gram}'] = cnt / total
        
        # Word n-grams
        for n in self.word_ngram_sizes:
            if len(words) >= n:
                ngrams = [' '.join(words[i:i+n]) for i in range(len(words)-n+1)]
                counter = Counter(ngrams)
                total = len(ngrams)
                for gram, cnt in counter.items():
                    features[f'word_{n}gram::{gram}'] = cnt / total
        
        return features
    
    def _calculate_mattr(self, words: List[str], window_size: int) -> float:
        if len(words) < window_size:
            return len(set(words)) / len(words) if words else 0.0
        window_size = min(window_size, len(words))
        ttrs = []
        for i in range(len(words) - window_size + 1):
            window = words[i:i+window_size]
            ttrs.append(len(set(window)) / window_size)
        return statistics.mean(ttrs) if ttrs else 0.0
    
    def find_perfect_discriminators(self, author_features: Dict[str, Dict[str, float]], 
                                   text_feature_cache: Dict[str, Dict[str, Dict[str, float]]]):
        candidate_features = []
        candidate_defs = []
        
        all_feature_names = set()
        for features in author_features.values():
            all_feature_names.update(features.keys())
        
        for feature_name in all_feature_names:
            author_values = {}
            for author in author_features.keys():
                author_values[author] = author_features[author].get(feature_name, 0.0)
            
            values = list(author_values.values())
            if len(values) > 1 and len(set(values)) == len(values):
                candidate_features.append({
                    'feature_type': 'model_embedding',
                    'feature': feature_name,
                    'author_values': author_values,
                    'separation_score': self.calculate_separation_score(author_values)
                })
                candidate_defs.append({'feature': feature_name, 'feature_type': 'model_embedding'})
        
        print(f"  Candidate features with cross-author uniqueness: {len(candidate_features)}")
        
        self._prepare_text_feature_cache(candidate_defs, text_feature_cache)
        
        evaluated_features = []
        accurate_features = []
        for candidate in candidate_features:
            performance = self._evaluate_feature_accuracy(candidate['feature'], candidate['author_values'])
            accuracy = performance['accuracy']
            candidate_with_accuracy = dict(candidate)
            candidate_with_accuracy['classification_accuracy'] = accuracy
            candidate_with_accuracy['texts_correct'] = performance['correct_texts']
            candidate_with_accuracy['total_texts'] = performance['total_texts']
            candidate_with_accuracy['perfect_per_text'] = performance['perfect']
            candidate_with_accuracy['per_author_accuracy'] = performance['per_author_accuracy']
            evaluated_features.append(candidate_with_accuracy)
            if accuracy >= FEATURE_ACCURACY_THRESHOLD:
                accurate_features.append(candidate_with_accuracy)
        
        print(f"  Features meeting >= {FEATURE_ACCURACY_THRESHOLD:.0%} text attribution accuracy: {len(accurate_features)}")
        
        # Choose pool for combinations: prefer accurate features; if none, use top evaluated features
        if accurate_features:
            base_pool = sorted(accurate_features, key=lambda x: x['classification_accuracy'], reverse=True)
            print("Using accurate features for combination search.")
        else:
            base_pool = sorted(evaluated_features, key=lambda x: x['classification_accuracy'], reverse=True)
            print("No features passed threshold; using top evaluated features for combination search anyway.")
        
        if base_pool:
            top_accuracy = base_pool[0]['classification_accuracy']
            print(f"Top single-feature accuracy: {top_accuracy:.1%}")
            for feature in base_pool[:5]:
                print(f"  - {feature['feature']}: {feature['classification_accuracy']:.1%}")
        else:
            print("No features to evaluate for combinations.")
        
        perfect_combinations = self.find_high_accuracy_combinations(base_pool, text_feature_cache)
        if perfect_combinations:
            print(f"Found {len(perfect_combinations)} perfect feature combinations.")
        else:
            print("No perfect feature combinations found.")
        
        return accurate_features, perfect_combinations
    
    def _prepare_text_feature_cache(self, feature_definitions, text_feature_cache):
        self.text_feature_cache = text_feature_cache
        self.feature_author_averages = defaultdict(dict)
        self.feature_author_std = defaultdict(dict)

        for author, data in self.authors.items():
            author_cache = self.text_feature_cache.get(author, {})
            feature_sums = defaultdict(float)
            feature_square_sums = defaultdict(float)
            feature_counts = defaultdict(int)

            for text_entry in data['texts']:
                text_values = author_cache.get(text_entry['filename'], {})
                for feature_name in [f['feature'] for f in feature_definitions]:
                    value = text_values.get(feature_name, 0.0)
                    feature_sums[feature_name] += value
                    feature_square_sums[feature_name] += value * value
                    feature_counts[feature_name] += 1

            for feature_name, total in feature_sums.items():
                count = feature_counts.get(feature_name, 0)
                if count > 0:
                    mean = total / count
                    self.feature_author_averages[feature_name][author] = mean
                    if count > 1:
                        mean_sq = feature_square_sums[feature_name] / count
                        pop_variance = max(mean_sq - mean ** 2, 0.0)
                        sample_variance = pop_variance * count / (count - 1)
                        self.feature_author_std[feature_name][author] = math.sqrt(sample_variance)
                    else:
                        self.feature_author_std[feature_name][author] = 0.0

        self.empirical_cv_floor = self._compute_empirical_cv_floor()

    def _compute_empirical_cv_floor(self):
        """Compute median coefficient of variation from multi-text authors.

        Used as the scale floor for single-text authors instead of an arbitrary
        constant. This grounds the imputed variation in observed data.
        """
        cvs = []
        for feature_name, author_stds in self.feature_author_std.items():
            for author, std_val in author_stds.items():
                mean_val = self.feature_author_averages.get(feature_name, {}).get(author, 0.0)
                if std_val > 0 and abs(mean_val) > 1e-6:
                    cvs.append(std_val / abs(mean_val))
        if cvs:
            cvs.sort()
            median_cv = cvs[len(cvs) // 2]
            print(f"  Empirical CV floor (median intra-author variation): {median_cv:.4f} "
                  f"(from {len(cvs)} multi-text author-feature pairs)")
            return median_cv
        print("  No multi-text variation data; falling back to CV floor = 0.05")
        return 0.05
    
    def _evaluate_feature_set_accuracy(self, feature_names, text_feature_cache):
        performance = {
            'total_texts': 0,
            'correct_texts': 0,
            'accuracy': 0.0,
            'per_author_accuracy': {},
            'perfect': False
        }
        if not feature_names or not text_feature_cache:
            return performance
        
        epsilon = 1e-9
        per_author_counts = defaultdict(lambda: {'correct': 0, 'total': 0})
        
        for author, data in self.authors.items():
            text_map = text_feature_cache.get(author, {})
            for text_entry in data['texts']:
                text_values = text_map.get(text_entry['filename'], {}) or {}
                best_author = None
                best_score = None
                tie = False
                
                for other_author in self.authors.keys():
                    score = 0.0
                    for feature_name in feature_names:
                        average_map = self.feature_author_averages.get(feature_name, {})
                        std_map = self.feature_author_std.get(feature_name, {})
                        target_mean = average_map.get(other_author, 0.0)
                        target_std = std_map.get(other_author, 0.0)
                        text_value = text_values.get(feature_name, 0.0)
                        baseline = max(abs(target_mean), 1e-3)
                        scale = max(target_std, self.empirical_cv_floor * baseline, 1e-4)
                        diff = text_value - target_mean
                        score += (diff / (scale + epsilon)) ** 2
                    
                    if best_score is None or score < best_score - epsilon:
                        best_score = score
                        best_author = other_author
                        tie = False
                    elif abs(score - best_score) <= epsilon and other_author != best_author:
                        tie = True
                
                performance['total_texts'] += 1
                per_author_counts[author]['total'] += 1
                
                if not tie and best_author == author:
                    performance['correct_texts'] += 1
                    per_author_counts[author]['correct'] += 1
        
        total = performance['total_texts']
        correct = performance['correct_texts']
        performance['accuracy'] = correct / total if total else 0.0
        performance['perfect'] = total > 0 and correct == total
        performance['per_author_accuracy'] = {
            author: (counts['correct'] / counts['total'] if counts['total'] else 0.0)
            for author, counts in per_author_counts.items()
        }
        return performance
    
    def _evaluate_feature_accuracy(self, feature_name, author_values):
        performance = self._evaluate_feature_set_accuracy([feature_name], self.text_feature_cache)
        performance['author_values'] = author_values
        return performance
    
    def calculate_separation_score(self, feature_values):
        values = list(feature_values.values())
        
        if len(set(values)) <= 1:
            return 0
        
        mean_val = statistics.mean(values)
        if mean_val == 0:
            return 0
        
        std_val = statistics.stdev(values) if len(values) > 1 else 0
        cv = std_val / abs(mean_val)
        
        sorted_values = sorted(values)
        range_gaps = []
        for i in range(1, len(sorted_values)):
            gap = sorted_values[i] - sorted_values[i-1]
            range_gaps.append(gap)
        
        avg_gap = statistics.mean(range_gaps) if range_gaps else 0
        gap_bonus = avg_gap / (max(values) - min(values) + 1e-10)
        
        return cv + gap_bonus
    
    def find_high_accuracy_combinations(self, feature_pool, text_feature_cache):
        if not feature_pool or not text_feature_cache:
            return []
        
        candidate_pool = feature_pool[:COMBINATION_CANDIDATE_LIMIT]
        if len(candidate_pool) < COMBINATION_MIN_SIZE:
            return []
        
        feature_names = [feat['feature'] for feat in candidate_pool]
        max_size = min(len(feature_names), COMBINATION_MAX_FEATURES)
        combos = []
        evaluated_cache = {}
        
        def evaluate_indices(indices):
            key = tuple(indices)
            if key in evaluated_cache:
                return evaluated_cache[key]
            names = [feature_names[i] for i in indices]
            performance = self._evaluate_feature_set_accuracy(names, text_feature_cache)
            evaluated_cache[key] = performance
            return performance
        
        from itertools import combinations
        
        frontier = []
        for indices in combinations(range(len(feature_names)), 2):
            perf = evaluate_indices(indices)
            if perf['accuracy'] >= 0.9999:
                combos.append({
                    'feature_type': 'combination',
                    'feature': ' + '.join([feature_names[i] for i in indices]),
                    'feature_names': [feature_names[i] for i in indices],
                    'classification_accuracy': perf['accuracy'],
                    'texts_correct': perf['correct_texts'],
                    'total_texts': perf['total_texts'],
                    'per_author_accuracy': perf['per_author_accuracy']
                })
                if len(combos) >= COMBINATION_RESULTS_LIMIT:
                    return combos
            frontier.append((perf['accuracy'], indices))
        
        frontier.sort(key=lambda x: x[0], reverse=True)
        frontier = frontier[:COMBINATION_EXPANSION_LIMIT]
        
        for size in range(3, max_size + 1):
            if not frontier:
                break
            next_frontier = []
            for _, combo_indices in frontier:
                last_idx = combo_indices[-1]
                for next_idx in range(last_idx + 1, len(feature_names)):
                    new_indices = combo_indices + (next_idx,)
                    perf = evaluate_indices(new_indices)
                    if perf['accuracy'] >= 0.9999:
                        combos.append({
                            'feature_type': 'combination',
                            'feature': ' + '.join([feature_names[i] for i in new_indices]),
                            'feature_names': [feature_names[i] for i in new_indices],
                            'classification_accuracy': perf['accuracy'],
                            'texts_correct': perf['correct_texts'],
                            'total_texts': perf['total_texts'],
                            'per_author_accuracy': perf['per_author_accuracy']
                        })
                        if len(combos) >= COMBINATION_RESULTS_LIMIT:
                            return combos
                    else:
                        next_frontier.append((perf['accuracy'], new_indices))
            next_frontier.sort(key=lambda x: x[0], reverse=True)
            frontier = next_frontier[:COMBINATION_EXPANSION_LIMIT]
        
        return combos
    
    def run_analysis(self):
        print("=" * 80)
        print("MULTI-MODEL ANCIENT GREEK AUTHORSHIP ANALYSIS")
        print("=" * 80)
        
        if not TRANSFORMERS_AVAILABLE:
            print("ERROR: transformers library required. Install with: pip install transformers torch")
            return
        
        self.load_texts()
        
        if len(self.authors) < 2:
            print("Need at least 2 authors for analysis!")
            return
        
        if not self.load_models():
            print("ERROR: No models loaded successfully.")
            return
        
        results_dir = self.base_path / "results" / "multi_model_analysis"
        results_dir.mkdir(parents=True, exist_ok=True)
        
        successful_models = 0
        
        def log_memory(stage):
            try:
                process = psutil.Process()
                mem_info = process.memory_info()
                rss_gb = mem_info.rss / (1024**3)
                vms_gb = mem_info.vms / (1024**3)
                print(f"  [MEMORY {stage}] RSS: {rss_gb:.2f}GB, VMS: {vms_gb:.2f}GB")
            except:
                pass
        
        log_memory("START")
        
        for model_config in self.model_configs:
            model_name = model_config['name']
            model_name_safe = model_name.replace('/', '_')
            print(f"\n{'=' * 80}")
            print(f"ANALYZING WITH MODEL: {model_name}")
            print(f"{'=' * 80}")
            
            model_extractor = self._create_extractor(model_config)
            if model_extractor is None:
                print(f"  ✗ Unknown model type for {model_name}")
                continue
            
            if not model_extractor.load_model():
                print(f"  ✗ Failed to load {model_name}, skipping...")
                log_memory("AFTER_FAILED_LOAD")
                continue
            
            log_memory("AFTER_MODEL_LOAD")
            successful_models += 1
            
            author_features = None
            text_feature_cache = None
            
            try:
                log_memory("BEFORE_FEATURE_EXTRACTION")
                author_features, text_feature_cache = self.extract_model_features(model_extractor)
                log_memory("AFTER_FEATURE_EXTRACTION")
                
                accurate_features, perfect_combinations = self.find_perfect_discriminators(
                    author_features, text_feature_cache
                )
                log_memory("AFTER_DISCRIMINATOR_SEARCH")
                
                model_result = {
                    'model_name': model_extractor.model_name,
                    'model_type': model_config['type'],
                    'authors_analyzed': len(self.authors),
                    'accurate_features_count': len(accurate_features),
                    'perfect_combinations_count': len(perfect_combinations),
                    'accurate_features': accurate_features,
                    'perfect_combinations': perfect_combinations
                }
                
                output_file = results_dir / f"{model_name_safe}_results.json"
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(model_result, f, indent=2, ensure_ascii=False, default=str)
                
                print(f"\n✓ Results saved to {output_file}")
                
                del model_result
                del accurate_features
                del perfect_combinations
                
            except Exception as e:
                print(f"\n✗ Error analyzing with {model_extractor.model_name}: {e}")
                import traceback
                traceback.print_exc()
            finally:
                log_memory("BEFORE_CLEANUP")
                if hasattr(model_extractor, 'unload_model'):
                    print(f"  Unloading {model_extractor.model_name} to free memory...")
                    model_extractor.unload_model()
                del model_extractor
                if author_features is not None:
                    del author_features
                if text_feature_cache is not None:
                    del text_feature_cache
                
                self.text_feature_cache = None
                self.feature_author_averages = None
                self.feature_author_std = None
                
                gc.collect()
                gc.collect()
                gc.collect()
                if TRANSFORMERS_AVAILABLE and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                log_memory("AFTER_CLEANUP")
                print("")
        
        print(f"\nGenerating summary from individual result files...")
        all_model_results = {}
        for result_file in results_dir.glob("*_results.json"):
            if result_file.name != "all_models_summary.json":
                try:
                    with open(result_file, 'r', encoding='utf-8') as f:
                        result_data = json.load(f)
                        model_key = result_file.stem.replace('_results', '')
                        all_model_results[model_key] = {
                            'model_name': result_data.get('model_name'),
                            'model_type': result_data.get('model_type'),
                            'authors_analyzed': result_data.get('authors_analyzed'),
                            'accurate_features_count': result_data.get('accurate_features_count'),
                            'perfect_combinations_count': result_data.get('perfect_combinations_count')
                        }
                except Exception as e:
                    print(f"  Warning: Could not load {result_file.name}: {e}")
        
        summary_file = results_dir / "all_models_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(all_model_results, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"\n{'=' * 80}")
        print("MULTI-MODEL ANALYSIS COMPLETE")
        print(f"{'=' * 80}")
        print(f"Successfully processed {successful_models}/{len(self.model_configs)} models")
        print(f"Results saved to: {results_dir}")
        print(f"Summary saved to: {summary_file}")


def main():
    import sys
    if len(sys.argv) > 1:
        base_path = sys.argv[1]
    else:
        base_path = os.path.dirname(os.path.abspath(__file__))
    
    print(f"Using base path: {base_path}")
    analyzer = MultiModelAnalyzer(base_path)
    analyzer.run_analysis()


if __name__ == "__main__":
    main()
