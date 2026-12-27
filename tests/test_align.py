import numpy as np
import pytest

from voishy_scoring.phoneme.align import find_sounds


def table(*rows):
    return np.log(np.array(rows, dtype=np.float32))


# Columns: blank, sound 1, sound 2. Two frames of each sound.
CLEAR = table([0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.1, 0.1, 0.8])


def test_each_sound_gets_its_own_frames():
    assert find_sounds(CLEAR, [1, 2]).spans == [(0, 2), (2, 4)]


def test_doubt_columns_worked_out_by_hand():
    doubt = find_sounds(CLEAR, [1, 2]).doubt
    assert doubt == pytest.approx(np.array([[np.log(0.8), 0, 0.04]] * 2), abs=1e-5)


def test_a_wrong_sound_is_doubted():
    only_first = table(*[[0.1, 0.8, 0.1]] * 4)
    doubt = find_sounds(only_first, [2]).doubt
    assert doubt[0, 1] == pytest.approx(np.log(0.1 / 0.8), abs=1e-5)


@pytest.mark.parametrize(("frames", "sounds"), [(1, [1, 2]), (2, [1, 1]), (0, [1]), (4, [])])
def test_too_little_audio_or_text_gives_none(frames, sounds):
    assert find_sounds(CLEAR[:frames], sounds) is None
