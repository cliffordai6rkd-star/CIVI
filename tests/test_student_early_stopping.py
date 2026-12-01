import pytest

from diffusion_policy.training.early_stopping import StudentEarlyStopping as Stopper


def test_best_checkpoint_is_not_last_epoch():
    stop = Stopper(patience=2, min_epochs=1)
    saved = []
    for epoch, score in enumerate([.5, .3, .4, .35], 1):
        if stop.update(score, epoch):
            saved.append(epoch)
    assert saved == [1, 2]
    assert stop.best_epoch == 2
    assert stop.should_stop(4)


def test_small_new_minimum_saved_without_resetting_patience():
    stop = Stopper(patience=2, min_delta=.01, min_epochs=1)
    assert stop.update(.5, 1)
    assert stop.update(.495, 2)
    assert stop.bad_epochs == 1
    assert stop.update(.489, 3)
    assert stop.bad_epochs == 0


def test_resume_preserves_stopping_and_best_selection():
    stop = Stopper(patience=2, min_epochs=4)
    stop.update(.5, 1)
    stop.update(.6, 2)
    restored = Stopper(**stop.state_dict())
    for epoch, score in [(3, .7), (4, .8)]:
        assert stop.update(score, epoch) == restored.update(score, epoch)
        assert stop.should_stop(epoch) == restored.should_stop(epoch)
    assert restored.should_stop(4)
    assert restored.best_epoch == 1


def test_nonfinite_validation_cannot_select_or_stop_silently():
    with pytest.raises(ValueError):
        Stopper().update(float('nan'), 1)
