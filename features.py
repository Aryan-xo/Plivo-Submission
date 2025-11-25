import re
from typing import List, Dict

NUM_WORDS = {
    'zero': '0', 'oh': '0', 'o': '0',
    'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
    'six': '6', 'seven': '7', 'eight': '8', 'nine': '9'
}

EMAIL_HINT_WORDS = { 'email', 'gmail', 'yahoo', 'outlook', 'dot', 'at', 'hotmail', 'rediffmail', 'protonmail' }
DOMAIN_EXTENSIONS = { 'com', 'in', 'org', 'net', 'co', 'edu', 'gov' }
PHONE_HINT_WORDS = { 'phone', 'mobile', 'cell', 'number' }
CC_HINT_WORDS = { 'card', 'credit', 'debit', 'visa', 'master', 'number' }

HINGLISH_WORDS = { 'haan', 'naam', 'main', 'rehte', 'mein', 'mera', 'meri', 'ka', 'ki', 'ke' }

def normalize_numbers(text: str) -> str:
    s = text.lower()
    # double/triple expansion
    for k in list(NUM_WORDS.keys()):
        s = re.sub(rf"double\s+{k}", NUM_WORDS[k]*2, s)
        s = re.sub(rf"triple\s+{k}", NUM_WORDS[k]*3, s)
    for w, d in NUM_WORDS.items():
        s = re.sub(rf"\b{w}\b", d, s)
    return s

def digits_count_normalized(s: str) -> int:
    ns = normalize_numbers(s)
    return sum(ch.isdigit() for ch in ns)

def shape_of(token: str) -> str:
    out = []
    for ch in token:
        if ch.isalpha():
            out.append('x')
        elif ch.isdigit():
            out.append('d')
        else:
            out.append(ch)
    return ''.join(out)

def token_features(tokens: List[str], i: int) -> Dict[str, str]:
    t = tokens[i]
    lower = t.lower()
    norm = normalize_numbers(lower)
    digits = ''.join(ch for ch in norm if ch.isdigit())
    
    feats = {
        'bias': '1',
        'token': t,
        'lower': lower,
        'shape': shape_of(t),
        'len': str(len(t)),
        'prefix1': lower[:1],
        'prefix2': lower[:2],
        'prefix3': lower[:3],
        'suffix1': lower[-1:],
        'suffix2': lower[-2:],
        'suffix3': lower[-3:],
        'contains_at': str('@' in t),
        'contains_dot': str('.' in t or ' dot ' in lower),
        'is_digit': str(t.isdigit()),
        'has_digit': str(bool(re.search(r"\d", t))),
        'digits_len': str(len(digits)),
        'is_subword': str(t.startswith('##')),
        'is_email_hint': str(lower in EMAIL_HINT_WORDS or '@' in t or lower in DOMAIN_EXTENSIONS),
        'is_phone_hint': str(lower in PHONE_HINT_WORDS),
        'is_cc_hint': str(lower in CC_HINT_WORDS),
        'is_spoken_digit': str(lower in NUM_WORDS),
    }
    
    # Context window: -3 to +3
    for offset in [-3, -2, -1, 1, 2, 3]:
        idx = i + offset
        if 0 <= idx < len(tokens):
            ot = tokens[idx]
            ol = ot.lower()
            prefix = str(offset)
            if offset > 0: prefix = "+" + prefix
            
            feats.update({
                f'{prefix}:token': ot,
                f'{prefix}:lower': ol,
                f'{prefix}:shape': shape_of(ot),
                f'{prefix}:is_subword': str(ot.startswith('##')),
                f'{prefix}:is_email_hint': str(ol in EMAIL_HINT_WORDS or '@' in ot),
                f'{prefix}:is_phone_hint': str(ol in PHONE_HINT_WORDS),
                f'{prefix}:is_cc_hint': str(ol in CC_HINT_WORDS),
                f'{prefix}:is_spoken_digit': str(ol in NUM_WORDS),
                f'{prefix}:is_domain_ext': str(ol in DOMAIN_EXTENSIONS),
            })
            
            if offset == -1:
                feats['pair_prev_curr'] = ol + '|' + lower
            if offset == 1:
                feats['pair_curr_next'] = lower + '|' + ol
        else:
            if offset < 0: feats[f'BOS{offset}'] = '1'
            if offset > 0: feats[f'EOS{offset}'] = '1'

    return feats
