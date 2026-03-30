import re
import statistics
import unicodedata
from collections import Counter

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

# Note: Case endings are surface-pattern features, not morphological parsers.
# Single-character endings (ι, ε) match broadly beyond their grammatical categories.
# This is by design: as surface-pattern features applied uniformly across all authors,
# relative cross-author comparisons remain valid for stylometric discrimination.
# Note: 'ας' appears in both genitive_sg_fem and accusative_pl -- this ambiguity
# is inherent in Greek morphology; both are counted independently.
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
_BASE_VOWEL_SET = set(SIMPLE_VOWELS)
CONSONANT_CLUSTERS = ['στ', 'σκ', 'σπ', 'σφ', 'σχ', 'κτ', 'πτ', 'φθ', 'χθ', 'νθ', 'μπ', 'ντ']
_BASE_DIPHTHONG_PAIRS = {('α', 'ι'), ('ε', 'ι'), ('ο', 'ι'), ('υ', 'ι'),
                          ('α', 'υ'), ('ε', 'υ'), ('ο', 'υ'), ('η', 'υ')}


def _get_base_char(ch):
    """Return the base Greek character after stripping all combining marks (NFD decomposition)."""
    decomposed = unicodedata.normalize('NFD', ch)
    return decomposed[0] if decomposed else ch


def _is_greek_vowel(ch):
    """Check if a character is a Greek vowel (including polytonic forms like ἀ, ᾶ, ῆ, etc.)."""
    return _get_base_char(ch) in _BASE_VOWEL_SET


def _count_diphthongs(text_no_spaces):
    """Count diphthong occurrences by checking if adjacent base characters form a diphthong pair."""
    counts = {}
    for pair in _BASE_DIPHTHONG_PAIRS:
        counts[f'diphthong_{"".join(pair)}_freq'] = 0
    i = 0
    while i < len(text_no_spaces) - 1:
        base_a = _get_base_char(text_no_spaces[i])
        base_b = _get_base_char(text_no_spaces[i + 1])
        if (base_a, base_b) in _BASE_DIPHTHONG_PAIRS:
            counts[f'diphthong_{base_a}{base_b}_freq'] += 1
            i += 2
        else:
            i += 1
    return counts


def build_feature_spec(discriminative_features):
    spec = {'char': {}, 'word': {}, 'word_frequency': set()}
    for item in discriminative_features:
        feature_type = (item.get('feature_type') or '').lower()
        feature_name = item['feature']
        if 'char' in feature_type and 'gram' in feature_type:
            size = _extract_first_number(feature_type)
            if size:
                spec['char'].setdefault(size, set()).add(feature_name)
        elif 'word' in feature_type and 'gram' in feature_type:
            size = _extract_first_number(feature_type)
            if size:
                spec['word'].setdefault(size, set()).add(feature_name)
        elif 'word_frequenc' in feature_type:
            spec['word_frequency'].add(feature_name)
    return spec


def compute_discriminative_feature_values(cleaned_text, discriminative_features, feature_spec):
    words = cleaned_text.split()
    total_words = len(words)
    total_chars = len(cleaned_text.replace(' ', ''))
    word_counts = Counter(words)
    morph_features = _compute_morphological_features(words, total_words)
    phonetic_features = _compute_phonetic_features(cleaned_text, total_chars)
    vocabulary_features = _compute_vocabulary_features(words, total_words, word_counts)
    word_length_features = _compute_word_length_features(words, total_words)
    word_frequency_features = (
        {word: count / total_words for word, count in word_counts.items()} if total_words else {}
    )
    char_counts, char_totals = _compute_char_ngrams(cleaned_text, feature_spec.get('char', {}))
    word_counts_map, word_totals = _compute_word_ngrams(words, feature_spec.get('word', {}))
    results = {}
    for feature in discriminative_features:
        name = feature['feature']
        feature_type = (feature.get('feature_type') or '').lower()
        value = 0.0
        if 'char' in feature_type and 'gram' in feature_type:
            size = _extract_first_number(feature_type)
            if size:
                counter = char_counts.get(size)
                total = char_totals.get(size, 0)
                if counter and total:
                    value = counter.get(name, 0) / total
        elif 'word' in feature_type and 'gram' in feature_type:
            size = _extract_first_number(feature_type)
            if size:
                counter = word_counts_map.get(size)
                total = word_totals.get(size, 0)
                if counter and total:
                    value = counter.get(name, 0) / total
        elif 'word_frequenc' in feature_type:
            value = word_frequency_features.get(name, 0.0)
        elif 'morph' in feature_type:
            value = morph_features.get(name, 0.0)
        elif 'phonetic' in feature_type:
            value = phonetic_features.get(name, 0.0)
        elif 'word-length' in feature_type or 'word_lengths' in feature_type or 'word length' in feature_type:
            value = word_length_features.get(name, 0.0)
        elif 'vocabulary' in feature_type:
            value = vocabulary_features.get(name, 0.0)
        else:
            for source in (morph_features, phonetic_features, vocabulary_features,
                           word_length_features, word_frequency_features):
                if name in source:
                    value = source[name]
                    break
        results[name] = value
    return results


def _extract_first_number(text):
    match = re.search(r'(\d+)', text)
    return int(match.group(1)) if match else None


def _compute_morphological_features(words, total_words):
    if total_words == 0:
        return {}
    features = {}
    for name, variants in PARTICLES.items():
        features[name] = sum(1 for word in words if word in variants) / total_words
    for case_name, endings in CASE_ENDINGS.items():
        count = 0
        for word in words:
            if any(word.endswith(ending) for ending in endings):
                count += 1
        features[case_name] = count / total_words
    for verb_name, endings in VERB_ENDINGS.items():
        count = 0
        for word in words:
            if any(word.endswith(ending) for ending in endings):
                count += 1
        features[verb_name] = count / total_words
    return features


def _compute_phonetic_features(cleaned_text, total_chars):
    if total_chars == 0:
        return {}
    features = {}
    text_no_spaces = cleaned_text.replace(' ', '')
    vowel_count = sum(1 for ch in text_no_spaces if _is_greek_vowel(ch))
    features['vowel_ratio'] = vowel_count / total_chars
    for vowel in SIMPLE_VOWELS:
        features[f'vowel_{vowel}_freq'] = sum(
            1 for ch in text_no_spaces if _get_base_char(ch) == vowel
        ) / total_chars
    for cluster in CONSONANT_CLUSTERS:
        features[f'cluster_{cluster}_freq'] = text_no_spaces.count(cluster) / total_chars
    diphthong_counts = _count_diphthongs(text_no_spaces)
    for key, count in diphthong_counts.items():
        features[key] = count / total_chars
    return features


def _compute_vocabulary_features(words, total_words, word_counts):
    if total_words == 0:
        return {}
    features = {}
    unique_words = len(word_counts)
    features['ttr_simple'] = unique_words / total_words if total_words else 0.0
    features['mattr_50'] = _calculate_mattr(words, 50)
    features['mattr_100'] = _calculate_mattr(words, 100)
    features['mattr_200'] = _calculate_mattr(words, 200)
    hapax = sum(1 for freq in word_counts.values() if freq == 1)
    dis = sum(1 for freq in word_counts.values() if freq == 2)
    features['hapax_ratio'] = hapax / total_words
    features['dis_ratio'] = dis / total_words
    features['avg_word_freq'] = statistics.mean(word_counts.values()) if word_counts else 0.0
    top10 = sum(count for count in sorted(word_counts.values(), reverse=True)[:10])
    features['top10_ratio'] = top10 / total_words
    return features


def _compute_word_length_features(words, total_words):
    if not words or total_words == 0:
        return {}
    features = {}
    lengths = [len(word) for word in words]
    features['avg_length'] = statistics.mean(lengths)
    features['median_length'] = statistics.median(lengths)
    features['std_length'] = statistics.stdev(lengths) if len(lengths) > 1 else 0.0
    features['max_length'] = max(lengths)
    features['min_length'] = min(lengths)
    length_freq = Counter(lengths)
    for length in range(1, 21):
        features[f'length_{length}_freq'] = length_freq.get(length, 0) / total_words
    return features


def _compute_char_ngrams(cleaned_text, spec):
    data = {}
    totals = {}
    if not spec:
        return data, totals
    text_no_spaces = re.sub(r'\s+', '', cleaned_text)
    for size, targets in spec.items():
        if not targets:
            continue
        if len(text_no_spaces) >= size:
            ngrams = [text_no_spaces[i:i + size] for i in range(len(text_no_spaces) - size + 1)]
            counter = Counter(ngrams)
            data[size] = counter
            totals[size] = len(ngrams)
        else:
            data[size] = Counter()
            totals[size] = 0
    return data, totals


def _compute_word_ngrams(words, spec):
    data = {}
    totals = {}
    if not spec:
        return data, totals
    for size, targets in spec.items():
        if not targets:
            continue
        if len(words) >= size:
            sequences = [' '.join(words[i:i + size]) for i in range(len(words) - size + 1)]
            counter = Counter(sequences)
            data[size] = counter
            totals[size] = len(sequences)
        else:
            data[size] = Counter()
            totals[size] = 0
    return data, totals


def build_bundle_stats(author_text_features, bundle, epsilon=1e-9):
    stats = {}
    for author, texts in author_text_features.items():
        stats[author] = {'mean': {}, 'std': {}}
        for feature_name in bundle:
            values = [features.get(feature_name, 0.0) for features in texts if features]
            if values:
                mean = statistics.mean(values)
                std = statistics.stdev(values) if len(values) > 1 else 0.0
            else:
                mean = 0.0
                std = 0.0
            stats[author]['mean'][feature_name] = mean
            stats[author]['std'][feature_name] = std
    return stats


def classify_with_bundle(feature_vector, bundle, bundle_stats, epsilon=1e-9, cv_floor=0.05):
    best_author = None
    best_score = None
    tie = False
    for author, stats in bundle_stats.items():
        score = 0.0
        for feature_name in bundle:
            mean = stats['mean'].get(feature_name, 0.0)
            std = stats['std'].get(feature_name, 0.0)
            value = feature_vector.get(feature_name, 0.0)
            baseline = max(abs(mean), 1e-3)
            scale = max(std, cv_floor * baseline, 1e-4)
            diff = value - mean
            score += (diff / (scale + epsilon)) ** 2
        if best_score is None or score < best_score - epsilon:
            best_score = score
            best_author = author
            tie = False
        elif abs(score - best_score) <= epsilon:
            tie = True
    return None if tie else best_author


def evaluate_bundle_accuracy(author_text_features, bundle, bundle_stats=None, epsilon=1e-9):
    if not bundle:
        return {
            'accuracy': 0.0,
            'correct': 0,
            'total': 0,
            'per_author_accuracy': {}
        }
    if bundle_stats is None:
        bundle_stats = build_bundle_stats(author_text_features, bundle, epsilon=epsilon)
    total = 0
    correct = 0
    per_author = {}
    for author, texts in author_text_features.items():
        per_author[author] = {'correct': 0, 'total': 0}
        for features in texts:
            pred = classify_with_bundle(features, bundle, bundle_stats, epsilon=epsilon)
            total += 1
            per_author[author]['total'] += 1
            if pred == author:
                correct += 1
                per_author[author]['correct'] += 1
    accuracy = correct / total if total else 0.0
    per_author_accuracy = {
        author: (counts['correct'] / counts['total'] if counts['total'] else 0.0)
        for author, counts in per_author.items()
    }
    return {
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'per_author_accuracy': per_author_accuracy,
        'bundle_stats': bundle_stats
    }


def _calculate_mattr(words, window_size):
    if not words:
        return 0.0
    if len(words) < window_size:
        return len(set(words)) / len(words)
    values = []
    for i in range(len(words) - window_size + 1):
        window_slice = words[i:i + window_size]
        values.append(len(set(window_slice)) / window_size)
    return statistics.mean(values) if values else 0.0
