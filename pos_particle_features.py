import re
from collections import Counter, defaultdict
from typing import List, Dict

# Reuse particle variants similar to authorship_analysis
PARTICLE_VARIANTS = {
    'δε': ['δε', 'δέ', 'δὲ'],
    'τε': ['τε', 'τέ', 'τὲ'],
    'μεν': ['μεν', 'μέν', 'μὲν'],
    'γαρ': ['γαρ', 'γάρ', 'γὰρ'],
    'ουν': ['ουν', 'οῦν', 'οὖν'],
    'αν': ['αν', 'ἄν', 'ἂν'],
    'ει': ['ει', 'εἰ', 'εἲ'],
    'αλλα': ['αλλα', 'ἀλλά', 'ἀλλὰ', 'αλλά'],
    'ετι': ['ετι', 'ἔτι', 'ἐτι', 'ἒτι'],
    'μη': ['μη', 'μή', 'μὴ'],
    'ουδε': ['ουδε', 'οὐδέ', 'οὐδὲ'],
    'ουτε': ['ουτε', 'οὔτε', 'οὒτε'],
    'μηδε': ['μηδε', 'μηδέ', 'μηδὲ'],
    'αρα': ['αρα', 'ἄρα', 'ἆρα', 'ἀρα'],
    'δη': ['δη', 'δή', 'δὴ'],
    'γε': ['γε', 'γέ', 'γὲ'],
    'περ': ['περ', 'πέρ', 'πὲρ'],
    'τοι': ['τοι', 'τοί', 'τοὶ'],
    'που': ['που', 'πού', 'ποὺ'],
}

PARTICLE_LOOKUP = {}
for base, variants in PARTICLE_VARIANTS.items():
    for v in variants:
        PARTICLE_LOOKUP[v] = base


def _normalize_token(token: str) -> str:
    token = token.strip().lower()
    token = re.sub(r"\W+", "", token)
    return token


def compute_particle_pos_features(
    tokens: List[str],
    pos_tags: List[str],
    dep_labels: List[str] = None,
    head_lemmas: List[str] = None,
    head_pos: List[str] = None,
    cases: List[str] = None,
    morphs: List[Dict[str, str]] = None,
    head_morphs: List[Dict[str, str]] = None,
) -> Dict[str, float]:
    if not tokens or not pos_tags or len(tokens) != len(pos_tags):
        return {}
    
    norm_tokens = [_normalize_token(t) for t in tokens]
    particle_indices = []
    for i, tok in enumerate(norm_tokens):
        if tok in PARTICLE_LOOKUP:
            particle_indices.append((i, PARTICLE_LOOKUP[tok]))
    
    if not particle_indices:
        return {}
    
    counts = Counter()
    total_particles = len(particle_indices)
    
    for idx, base in particle_indices:
        prev_pos = pos_tags[idx - 1] if idx - 1 >= 0 else "<START>"
        next_pos = pos_tags[idx + 1] if idx + 1 < len(pos_tags) else "<END>"
        prev_tok = norm_tokens[idx - 1] if idx - 1 >= 0 else "<START>"
        dep = dep_labels[idx] if dep_labels and len(dep_labels) > idx else None
        head_lem = head_lemmas[idx] if head_lemmas and len(head_lemmas) > idx else None
        head_p = head_pos[idx] if head_pos and len(head_pos) > idx else None
        prev_case = cases[idx - 1] if cases and idx - 1 >= 0 else None
        next_case = cases[idx + 1] if cases and idx + 1 < len(cases) else None
        prev_morph = morphs[idx - 1] if morphs and idx - 1 >= 0 else None
        next_morph = morphs[idx + 1] if morphs and idx + 1 < len(morphs) else None
        head_morph = head_morphs[idx] if head_morphs and len(head_morphs) > idx else None
        
        counts[f"particle_{base}_nextpos_{next_pos}"] += 1
        counts[f"particle_{base}_prevpos_{prev_pos}"] += 1
        counts[f"particle_{base}_prevnext_{prev_pos}_{next_pos}"] += 1
        # Enclitic-focused
        counts[f"particle_{base}_prevtok_{prev_tok}"] += 1
        counts[f"particle_{base}_prevtokpos_{prev_tok}_{prev_pos}"] += 1
        counts[f"particle_bigram_{prev_tok}_{base}"] += 1
        # Dependency / head context
        if dep:
            counts[f"particle_{base}_dep_{dep}"] += 1
        if head_lem:
            counts[f"particle_{base}_head_{head_lem}"] += 1
        if head_p:
            counts[f"particle_{base}_headpos_{head_p}"] += 1
        # Morphology (case)
        if prev_case:
            counts[f"particle_{base}_prevcase_{prev_case}"] += 1
        if next_case:
            counts[f"particle_{base}_nextcase_{next_case}"] += 1
        # Morphology (broader): Gender, Number, Person, Mood, Voice, Tense
        def _add_morph(prefix: str, mdict: Dict[str, str]):
            if not mdict:
                return
            for key in ["Gender", "Number", "Person", "Mood", "Voice", "Tense"]:
                val = mdict.get(key)
                if val:
                    counts[f"particle_{base}_{prefix}{key.lower()}_{val}"] += 1
        _add_morph("prev", prev_morph)
        _add_morph("next", next_morph)
        _add_morph("head", head_morph)
    
    features = {k: v / total_particles for k, v in counts.items() if total_particles > 0}
    return features
