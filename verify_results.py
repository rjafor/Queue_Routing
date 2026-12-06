"""Re-evaluate saved policies and compare with archived held-out CSV, without retraining."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train import (ROOT, METHODS, BASELINES, TRAIN_SEEDS, TEST_SEEDS,
                   SCENARIOS, Network, slug, policy_table, evaluate, self_test)


def main():
    torch.set_num_threads(1)
    self_test()
    out = ROOT / 'results'
    rows = []
    for method in BASELINES + METHODS:
        for seed in ([-1] if method in BASELINES else TRAIN_SEEDS):
            if seed == -1:
                policy = method
            else:
                prefix = out / f'{slug(method)}_{seed}'
                policy = np.load(str(prefix) + '_policy.npy', allow_pickle=False)
                if method == 'Q-learning':
                    model = np.load(str(prefix) + '_qtable.npy', allow_pickle=False)
                else:
                    model = Network()
                    model.load_state_dict(torch.load(str(prefix) + '_model.pt', map_location='cpu', weights_only=True))
                    model.eval()
                np.testing.assert_array_equal(policy, policy_table(model))
            for scenario in SCENARIOS:
                records, _ = evaluate(policy, scenario, TEST_SEEDS)
                rows.extend(dict(method=method, train_seed=seed, **r) for r in records)
    keys = ['method', 'train_seed', 'scenario', 'trace_seed']
    expected = pd.read_csv(out / 'heldout_test.csv').set_index(keys).sort_index()
    observed = pd.DataFrame(rows).set_index(keys).sort_index()
    assert len(expected) == len(observed) == 720
    assert expected.index.is_unique and observed.index.is_unique
    pd.testing.assert_frame_equal(expected, observed[expected.columns], check_dtype=False, rtol=1e-9, atol=1e-10)
    print('PASS: all 10 final model/policy pairs and all 720 archived held-out records reproduced.')
    print('No archived data or model files were modified.')


if __name__ == '__main__':
    main()
