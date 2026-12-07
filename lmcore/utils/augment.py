import random
import re
from collections import Counter


_WORD = re.compile(r"[A-Z][A-Za-z'.\-]*")
_SUFFIX = re.compile(r'^(.*?)(_\([^)]*\)| \([^)]*\))?$')


def _split(triple):
    return [part.strip() for part in triple.split('|')]


def _is_entity(name):
    return bool(name) and not any(ch.isdigit() for ch in name)


def entity_pool(records):
    names = set()
    for record in records:
        for triple in record['triples']:
            subject, _, obj = _split(triple)
            for name in (subject, obj):
                if _is_entity(name):
                    names.add(name)
    return sorted(names)


def _rename_record(record, pool, rng):
    names = []
    for triple in record['triples']:
        subject, _, obj = _split(triple)
        for name in (subject, obj):
            if _is_entity(name) and name not in names:
                names.append(name)
    taken = set(names)
    mapping = {}
    for name in names:
        for _ in range(20):
            candidate = rng.choice(pool)
            if candidate not in taken:
                break
        else:
            continue
        mapping[name] = candidate
        taken.add(candidate)
    if not mapping:
        return dict(record)
    triples = [' | '.join(mapping.get(part, part) for part in _split(triple)) for triple in record['triples']]
    lookup = {}
    for old, new in mapping.items():
        lookup[old] = new
        lookup[old.replace('_', ' ')] = new.replace('_', ' ')
    pattern = re.compile(r'(?<!\w)(' + '|'.join(re.escape(key) for key in sorted(lookup, key=len, reverse=True)) + r')(?!\w)')
    references = [pattern.sub(lambda match: lookup[match.group(1)], reference) for reference in record['references']]
    renamed = dict(record)
    renamed['triples'] = triples
    renamed['references'] = references
    return renamed


def _entity_counts(records):
    counts = Counter()
    for record in records:
        names = set()
        for triple in record['triples']:
            parts = _split(triple)
            if len(parts) == 3:
                names.update((parts[0], parts[2]))
        counts.update(names)
    return counts


def _vocabulary(records):
    words = set()
    for record in records:
        for triple in record['triples']:
            parts = _split(triple)
            if len(parts) == 3:
                for name in (parts[0], parts[2]):
                    if _is_entity(name):
                        words.update(_WORD.findall(name))
    return sorted(word for word in words if len(word) >= 3)


def _split_name(name):
    quoted = len(name) >= 2 and name[0] == '"' and name[-1] == '"'
    core = name[1:-1] if quoted else name
    base, suffix = _SUFFIX.match(core).groups()
    return quoted, base, suffix or ''


def _is_rare_entity(name, counts, max_freq):
    if not _is_entity(name):
        return False
    _, base, _ = _split_name(name)
    return len(base) >= 3 and base[0].isupper() and counts[name] <= max_freq


def _random_word(rng, length):
    length = max(3, min(12, int(length)))
    first = rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
    rest = ''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(length - 1))
    return first + rest


def _invent(name, vocabulary, rng, taken, mode='vocab'):
    quoted, base, suffix = _split_name(name)
    for _ in range(40):
        if mode == 'oov':
            new_base = _WORD.sub(lambda match: _random_word(rng, len(match.group(0))), base)
        else:
            if not vocabulary:
                return None
            new_base = _WORD.sub(lambda match: rng.choice(vocabulary), base)
        candidate = new_base + suffix
        if quoted:
            candidate = '"' + candidate + '"'
        if new_base != base and candidate not in taken:
            return candidate
    return None


def _rename_invented(record, counts, vocabulary, max_freq, rng, mode='vocab'):
    names = []
    taken = set()
    for triple in record['triples']:
        parts = _split(triple)
        taken.update(parts)
        if len(parts) != 3:
            continue
        for name in (parts[0], parts[2]):
            if name not in names and _is_rare_entity(name, counts, max_freq):
                names.append(name)
    mapping = {}
    for name in names:
        candidate = _invent(name, vocabulary, rng, taken, mode=mode)
        if candidate is None:
            continue
        mapping[name] = candidate
        taken.add(candidate)
    if not mapping:
        return None
    triples = [' | '.join(mapping.get(part, part) for part in _split(triple)) for triple in record['triples']]
    entries = {}
    for old, new in mapping.items():
        _, old_base, old_suffix = _split_name(old)
        _, new_base, new_suffix = _split_name(new)
        for key, value in ((old_base, new_base), (old_base + old_suffix, new_base + new_suffix)):
            entries[key] = value
            entries[key.replace('_', ' ')] = value.replace('_', ' ')
    lookup = {key.lower(): value for key, value in entries.items()}
    alternatives = []
    for key in sorted(entries, key=len, reverse=True):
        escaped = re.escape(key)
        alternatives.append('(?i:%s)' % escaped if re.search(r'[_ ]', key) else escaped)
    pattern = re.compile(r'(?<!\w)(' + '|'.join(alternatives) + r')(?!\w)')
    references = [pattern.sub(lambda match: lookup[match.group(1).lower()], reference) for reference in record['references']]
    joined = ' '.join(record['references']).lower()
    hits = sum(1 for old in mapping if _split_name(old)[1].replace('_', ' ').lower() in joined)
    renamed = dict(record)
    renamed['triples'] = triples
    renamed['references'] = references
    return renamed, hits, len(mapping)


def augment_training_records(records, cfg):
    if not cfg or float(cfg.get('entity_rename_prob', 0.0)) <= 0:
        return records
    prob = float(cfg['entity_rename_prob'])
    rng = random.Random(cfg.get('seed', 0))
    copies = int(cfg.get('copies', 0))
    if copies <= 0:
        pool = entity_pool(records)
        augmented = []
        for record in records:
            if rng.random() < prob:
                augmented.append(_rename_record(record, pool, rng))
            else:
                augmented.append(record)
        return augmented
    counts = _entity_counts(records)
    vocabulary = _vocabulary(records)
    max_freq = int(cfg.get('max_entity_freq', 25))
    mode = str(cfg.get('invent_mode', 'vocab'))
    if mode not in ('vocab', 'oov'):
        raise ValueError('invent_mode must be vocab or oov')
    augmented = list(records)
    hits = total = 0
    for copy_index in range(1, copies + 1):
        for record in records:
            if rng.random() >= prob:
                continue
            result = _rename_invented(record, counts, vocabulary, max_freq, rng, mode=mode)
            if result is None:
                continue
            renamed, found, size = result
            if 'id' in renamed:
                renamed['id'] = '%s-aug%d' % (record['id'], copy_index)
            augmented.append(renamed)
            hits += found
            total += size
    print('augment: mode=%s originals=%d added=%d entities_found_in_references=%.3f' % (
        mode, len(records), len(augmented) - len(records), hits / max(total, 1)))
    return augmented
