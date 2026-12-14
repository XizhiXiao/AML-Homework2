"""Final-answer verifier. Never evaluates model text or reads reasoning numbers."""
import re

def integer(s):
    s = s.strip()
    return int(s) if re.fullmatch(r'[+-]?[0-9]{1,12}', s) else None

def format_valid(text):
    return (text.startswith('<think>') and text.endswith('</s>')
        and text.count('<think>') == text.count('</think>') == text.count('</s>') == 1
        and bool(text.split('</think>')[1][:-4].strip())
        and not any(t in text for t in ['<s>', '<pad>', '<unk>', '<|user|>', '<|assistant|>', '<|reserved_']))

def verify(text, gold, mode='chat'):
    target = integer(str(gold))
    if target is None:
        raise ValueError('Gold must be an integer')
    if mode == 'chat':
        final = text.split('</think>', 1)[1] if text.count('</think>') == 1 else ''
        final = final.strip()
        if final.endswith('</s>'):
            final = final[:-4].strip()
    elif mode == 'fewshot':
        # Only the current answer; do not score a model-invented next question.
        body = re.split(r'\n\s*Question:', text, maxsplit=1)[0].strip()
        if body.endswith('</s>'):
            body = body[:-4].rstrip()
        markers = list(re.finditer(r'(?m)^\s*Answer:', body))
        final = body[markers[0].end():].strip() if len(markers) == 1 else ''
    else:
        raise ValueError(mode)
    pred = integer(final)
    correct = pred is not None and pred == target
    valid = format_valid(text)
    return dict(prediction=pred, correct=correct, answer_parseable=pred is not None,
                format_valid=valid, reward=int(correct and valid))
