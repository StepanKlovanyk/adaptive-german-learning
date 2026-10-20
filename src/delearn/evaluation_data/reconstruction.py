"""Source-anchored TH1 reconstruction shared by independent data builders."""
from __future__ import annotations


def reconstruct(raw: str, left: int, right: int, nodes: list[dict]):
    targets = sorted([n for n in nodes if 'TH1' in n['ann'] and n['left'] >= left and n['right'] <= right], key=lambda n: (n['left'], n['right'], n['id']))
    unique = {}
    for n in targets:
        key = (n['left'], n['right'])
        if key in unique and unique[key]['ann']['TH1'] != n['ann']['TH1']:
            raise ValueError('Conflicting anchored TH1 surfaces')
        unique[key] = n
    position, chunks, offsets = left, [], {}
    for n in unique.values():
        if n['left'] < position:
            raise ValueError('Overlapping anchored TH1 spans')
        chunks.append(raw[position:n['left']])
        value = n['ann']['TH1']
        # Insertions can occupy a whitespace source span. TH1 annotations are
        # token units: never glue inserted words to the next anchored word.
        previous = ''.join(chunks)
        if previous and value and previous[-1].isalnum() and value[0].isalnum():
            chunks.append(' ')
        start = len(''.join(chunks))
        # NULL is a missing table value, not a learner's answer.
        if value == 'NULL':
            raise ValueError('Unresolved TH1 gap')
        chunks.append(value)
        offsets[(n['left'], n['right'])] = (start, start + len(value))
        position = n['right']
    tail = raw[position:right]
    if chunks and tail and ''.join(chunks)[-1:].isalnum() and tail[0].isalnum():
        chunks.append(' ')
    chunks.append(tail)
    return ''.join(chunks), offsets
