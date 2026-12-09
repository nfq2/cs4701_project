import math

import pytest

from leduc.agents.bayesian.experiment import Scores, card_scores, rank_distribution


def test_multiclass_scores_and_calibration_include_low_confidence_errors():
    scores = Scores()
    for label in ('J', 'K'):
        scores.add({'J': 0.75, 'K': 0.25, 'Q': 0.0}, label)
    metrics = scores.summary()
    assert metrics['mean_log_loss'] == pytest.approx(-math.log(.75 * .25) / 2)
    assert metrics['mean_brier'] == pytest.approx((2 * .25**2 + 2 * .75**2) / 2)
    assert metrics['top_label_ece'] == pytest.approx(.25)
    assert metrics['reliability'] == [{'bin': 7, 'count': 2, 'mean_confidence': .75, 'accuracy': .5}]


def test_rank_prior_counts_physical_cards_and_excludes_known_cards():
    assert rank_distribution((card, 1) for card in ('SJ', 'HJ', 'HQ', 'SK')) == {
        'J': .5, 'Q': .25, 'K': .25,
    }


def test_hidden_rank_scoring_includes_folds_and_matches_all_decisions():
    results = card_scores(20, 42)
    scores = results['scores']
    total = sum(match['bayesian_decisions'] for match in results['matches'])
    for method in ('action_conditioned', 'card_removal_prior'):
        assert scores['fold'][method]['decisions'] > 0
        assert scores['showdown'][method]['decisions'] > 0
        assert scores['fold'][method]['decisions'] + scores['showdown'][method]['decisions'] == total
        assert scores['all'][method]['decisions'] == total
    assert all(sum(match['hands_by_ending'].values()) == 20 for match in results['matches'])
