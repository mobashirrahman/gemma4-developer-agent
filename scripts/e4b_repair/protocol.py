"""Restore supervision for protocol tokens the native template does not supply."""
import copy

THOUGHT_OPEN = '<|channel>thought\n'
RESPONSE_END = '<tool_response|>'


def restore_thought_spans(row):
    """Extend only existing supervised continuations; preserve rejected-unit masks."""
    result = copy.deepcopy(row)
    restored = 0
    for span in result['train_spans']:
        start = span[0]
        prefix = start - len(THOUGHT_OPEN)
        if prefix >= 0 and result['text'][prefix:start] == THOUGHT_OPEN:
            if not result['text'][:prefix].endswith(RESPONSE_END):
                raise ValueError('Unexpected thought prefix boundary in ' + row['id'])
            span[0] = prefix
            restored += 1
    result['protocol_mask_version'] = 2
    return result, restored


def boundary_positions(ids, response_end_id, channel_open_id):
    return [i+1 for i, token in enumerate(ids[:-1])
            if token == response_end_id and ids[i+1] == channel_open_id]


def protocol_guard(before, after, mean_slack=0.05, maximum_slack=0.25):
    """Guard per-token continuation probability, independently of SWE outcomes."""
    if not before or len(before) != len(after):
        return False
    changes = [b-a for a, b in zip(before, after, strict=True)]
    return sum(changes)/len(changes) <= mean_slack and max(changes) <= maximum_slack
