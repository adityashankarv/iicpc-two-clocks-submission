"""Check submission.make_engine against the official Qwen canary (data/public-oracle.json, IICPC 21 Dec).
Usage: python scripts/check_public_canary.py [cpu|cuda] [float32|float16]
CPU float32 on 25 Dec: optimized and ablation both [16, 13, 220, 16] = MATCH. T4 float16: NOT RUN."""
import json, sys, torch
sys.path.insert(0, '.')
from twoclocks.practice import load_target
import submission
from twoclocks.kit import read_kit_text
c = json.loads(read_kit_text('data/public-oracle.json'))
torch.set_num_threads(8)
for dtype in [sys.argv[2] if len(sys.argv) > 2 else "float32"]:
    ctx = load_target(sys.argv[1] if len(sys.argv) > 1 else "cpu", dtype)
    for variant in ['optimized', 'ablation']:
        eng = submission.make_engine(ctx, variant)
        out = []
        req = dict(c['request'])
        eng.step([req], lambda rid, t: out.append(int(t)))
        n = 0
        while len(out) < req['output_tokens'] and n < 50:
            eng.step([], lambda rid, t: out.append(int(t))); n += 1
        print(dtype, variant, out, 'MATCH' if out == c['expected_token_ids'] else 'MISMATCH expected %s' % c['expected_token_ids'])
