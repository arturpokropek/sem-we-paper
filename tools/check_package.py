#!/usr/bin/env python3
"""Check release integrity and key input contracts without R, APIs or training.

Run before regenerating supplied outputs. A changed reference hash requires
review, not automatic manifest replacement. This does not validate SEM estimates.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(condition: bool, message: str) -> None:
    """Keep checks active even when Python is launched with optimization."""
    if not condition:
        raise ValueError(message)


def rows(relative: str, delimiter: str = ',') -> list[dict]:
    with (ROOT / relative).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def main() -> None:
    manifest = json.loads((ROOT / 'docs/reference_sha256.json').read_text())
    for relative, expected in manifest.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        require(actual == expected, f'Reference changed: {relative}')
    print(f'PASS: {len(manifest)} reference artifact checksums')

    scripts = list(ROOT.rglob('*.py'))
    scripts = [p for p in scripts if not any(x in p.parts for x in ('.venv', '.git'))]
    for script in scripts:
        ast.parse(script.read_text(), filename=str(script.relative_to(ROOT)))
    print(f'PASS: {len(scripts)} Python scripts parse')

    synthetic = rows('study1_synthetic/data/tweets_v11.csv', ';')
    require(len(synthetic) == 8400, 'Synthetic post count')
    persons: dict[str, list[dict]] = defaultdict(list)
    for row in synthetic:
        persons[row['person_id']].append(row)
    require(len(persons) == 2800, 'Synthetic persona count')
    require(len({r['tweet'] for r in synthetic}) == 8400, 'Duplicate synthetic text')
    require(len({r['profile'] for r in synthetic}) == 28, 'Synthetic profile count')
    for person, posts in persons.items():
        require(Counter(p['topic'] for p in posts) == Counter(['env', 'mig', 'vax']),
                f'Topic coverage: {person}')
        require(len({tuple(p[k] for k in ('pro_env', 'accept_mig', 'trust_vaccines'))
                     for p in posts}) == 1, f'Inconsistent persona ratings: {person}')
    print('PASS: synthetic corpus units, unique posts, and within-person ratings')

    for name, count, authors in [('human', 16432, 9912), ('llm', 15784, 9436), ('bert', 35365, 6497)]:
        label = rows(f'study5_twitter/data/twitter_{name}.csv')
        require(len(label) == count, f'{name} label count')
        require(len({r['user_id'] for r in label}) == authors, f'{name} author count')
        require(all(r['construct'] in {'PE', 'AM', 'TV'} and int(r['stance']) in {-1, 0, 1}
                    for r in label), f'{name} construct/stance schema')
        require(not ({'text', 'tweet', 'tw'} & set(label[0])), f'{name} includes text')
        # Both copies are used by analysis scripts; detect accidental divergence.
        require((ROOT / f'study5_twitter/data/twitter_{name}.csv').read_bytes() ==
                (ROOT / f'twitter_analysis/twitter_{name}.csv').read_bytes(),
                f'{name} duplicated label files disagree')
    print('PASS: X label schemas, counts, and matching package/pipeline copies')

    for example, count in [(1, 4536), (2, 1776)]:
        for suffix in ['', '_opus']:
            label = rows(f'study3_m4_annotation/data/scores_example{example}{suffix}.csv')
            require(len(label) == count, 'Annotation row count')
            keys = [(r['person_id'], r['construct']) for r in label]
            require(len(set(keys)) == len(keys), 'Duplicate annotation person/construct')
            require(all(r['score'] in {'', '1', '2', '3', '4', '5', 'absent', 'uncertain'}
                        for r in label), 'Unexpected annotation scale')
    print('PASS: annotation keys and score scales')
    print('Package checks complete. See README.md for analysis commands.')


if __name__ == '__main__':
    main()
