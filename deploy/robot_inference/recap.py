"""RECAP input conditioning; no model, SDK or device imports."""
from dataclasses import dataclass
import numpy as np

ENCODING_VERSION = 'pi05_recap_normalized7_{indicator}_v1'


@dataclass(frozen=True)
class RecapTokenize:
    tokenizer: object
    indicator: str = 'positive'

    def __call__(self, sample):
        if self.indicator not in ('positive', 'negative'):
            raise ValueError('RECAP advantage must be positive or negative')
        data = dict(sample)
        prompt = data.pop('prompt')
        prompt = prompt if isinstance(prompt, str) else prompt.item()
        state = np.asarray(data['state'])
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError('RECAP requires seven finite normalized values before padding')
        cleaned = prompt.strip().replace('_', ' ').replace('\n', ' ')
        states = ' '.join(map(str, np.digitize(state, np.linspace(-1, 1, 257)[:-1])-1))
        text = f'Task: {cleaned}, State: {states};\nAdvantage: {self.indicator};\nAction: '
        ids = self.tokenizer._tokenizer.encode(text, add_bos=True)
        limit = self.tokenizer._max_len
        if len(ids) > limit:
            raise ValueError('RECAP prompt exceeds the checkpoint token budget')
        data['tokenized_prompt'] = np.asarray(ids+[0]*(limit-len(ids)))
        data['tokenized_prompt_mask'] = np.arange(limit) < len(ids)
        return data


def conditioning_metadata(enabled, indicator='positive'):
    if enabled and indicator not in ('positive', 'negative'):
        raise ValueError('RECAP advantage must be positive or negative')
    return dict(recap_enabled=bool(enabled),
                advantage_condition=indicator if enabled else None,
                encoding_version=ENCODING_VERSION.format(indicator=indicator) if enabled else None)
