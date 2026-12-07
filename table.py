import re
import statistics
import unicodedata

import jiwer
import numpy as np
from num2words import num2words


def normalize(text, numbers=True):
    # убираем разницу в регистре и пунктуации
    text = unicodedata.normalize('NFKC', text).lower().replace('ё', 'е')
    if numbers:
        text = re.sub(r'(?<!\w)\d+(?!\w)', lambda match: num2words(int(match[0]), lang='ru'), text)
    text = re.sub(r'[^\w\s]', ' ', text)
    return ' '.join(text.split())


def quality(rows):
    if any(row['reference'] is None for row in rows):
        return {'wer_pct': None, 'cer_pct': None, 'wer_without_number_conversion_pct': None, 'word_substitutions': None, 'word_deletions': None, 'word_insertions': None, 'reference_words': None}
    reference = [normalize(row['reference']) for row in rows]
    prediction = [normalize(row['prediction']) for row in rows]
    # сравниваем расшифровку с правильным текстом
    words = jiwer.process_words(reference, prediction)
    strict = jiwer.wer([normalize(row['reference'], False) for row in rows], [normalize(row['prediction'], False) for row in rows])
    return {'wer_pct': words.wer * 100, 'cer_pct': jiwer.cer(reference, prediction) * 100, 'wer_without_number_conversion_pct': strict * 100, 'word_substitutions': words.substitutions, 'word_deletions': words.deletions, 'word_insertions': words.insertions, 'reference_words': words.hits + words.substitutions + words.deletions}


def latency(rows):
    # считаем время и берём медиану
    values = [row['seconds'] * 1000 for row in rows]
    return {'median_ms': statistics.median(values), 'p95_ms': float(np.percentile(values, 95)), 'mean_ms': statistics.mean(values), 'rtf': sum(row['seconds'] for row in rows) / sum(row['duration_seconds'] for row in rows), 'mean_text_tokens': statistics.mean(row['text_tokens'] for row in rows), 'token_limit_files': sum(row['hit_token_limit'] for row in rows)}
