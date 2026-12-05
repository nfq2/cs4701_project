"""Generate labeled Leduc decisions from independent CFR self-play hands."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryFile

from leduc.agents.cfr_reference import CFRReferenceAgent
from leduc.runner import run_match


def generate_dataset(output, *, hands, seed, split):
    agents = (CFRReferenceAgent(), CFRReferenceAgent())
    count = 0
    with TemporaryFile(mode='w+t', encoding='utf-8') as log:
        run_match(agents, hands=hands, seed=seed, names=('cfr_a', 'cfr_b'),
                  log=log, deal_policy='independent')
        log.seek(0)
        for line in log:
            record = json.loads(line)
            if record['type'] != 'action':
                continue
            observation = record['observation']
            hand_index = observation.pop('hand_index')
            row = {
                'split': split,
                'seed': seed,
                'hand_index': hand_index,
                'observation': observation,
                'sampled_action': record['action'],
                'action_probabilities': record['agent_metadata']['action_probabilities'],
            }
            output.write(json.dumps(row) + '\n')
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hands', required=True, type=int)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--split', required=True, choices=('train', 'validation', 'test'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.hands <= 0 or args.hands % 2:
        parser.error('--hands must be a positive even number')
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as output:
            count = generate_dataset(output, hands=args.hands, seed=args.seed, split=args.split)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'Wrote {count} labeled decisions to {args.output}')


if __name__ == '__main__':
    main()
