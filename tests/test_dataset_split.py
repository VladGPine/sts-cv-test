from collections import Counter

import pytest

from src.prepare_dataset import group_key, split_dataset


REAL_STEMS = [
    '0 - 2025-04-16 16-59-56-449_00009570', '0 - 2025-04-16 16-59-56-449_00026790',
    '000000012993', '000000137491', '000000403134', '000000566364',
    '01-04-2023 183852', '05-04-2023 220421', '05-04-2023 220626', '05-04-2023 220818', '05-04-2023 220839',
    '102_9aug202317009', '10_9aug202317009', '11_170709082023', '12_170709082023',
    '15-08-2021_Погоня_Усть-Кут38', '1649839828.0003297', '1_170709082023', '2_170709082023',
    '2ca2bd9s-1920', '3f481679a0862dadddb7d97b7351cf67', '4d3c2d6s-1920', 'Licoil_wide_1213',
    'Screenshot from 2023-06-05 14-31-50', 'Screenshot_112', 'screenshot_1529', 'screenshot_1760',
    'vlcsnap-2022-09-01-11h49m01s294',
    'Снимок экрана от 2023-06-05 14-24-28', 'Снимок экрана от 2023-06-05 14-29-47',
    'Снимок экрана от 2023-06-05 16-05-35', 'Снимок экрана от 2023-06-06 10-13-51',
    'Снимок экрана от 2023-06-07 14-29-35', 'Снимок экрана от 2023-06-07 14-47-51',
    'Снимок экрана от 2023-06-07 14-48-31', 'Снимок экрана от 2023-06-07 14-51-32',
    'Снимок экрана от 2023-06-07 16-42-06', 'Снимок экрана от 2023-06-08 11-35-27',
    'Снимок экрана от 2023-06-08 11-38-38', 'Снимок экрана от 2023-06-08 11-38-52',
]


@pytest.mark.parametrize(
    'stem, expected',
    [
        pytest.param('1_170709082023', '170709082023', id='frame_number_prefix'),
        pytest.param('12_170709082023', '170709082023', id='two_digit_frame_number'),
        pytest.param('102_9aug202317009', '9aug202317009', id='three_digit_frame_number'),
        pytest.param('0 - 2025-04-16 16-59-56-449_00009570', '0 - 2025-04-16 16-59-56-449', id='frame_number_suffix'),
        pytest.param('05-04-2023 220421', '05-04-2023', id='date_and_time'),
        pytest.param('Снимок экрана от 2023-06-07 14-29-35', 'screenshot 2023-06-07', id='ru_screenshot'),
        pytest.param('Screenshot from 2023-06-05 14-31-50', 'screenshot 2023-06-05', id='en_screenshot'),
    ]
)
def test_series_get_common_key(stem, expected):
    assert group_key(stem) == expected


@pytest.mark.parametrize(
    'stem',
    [
        pytest.param('000000012993', id='coco_id'),
        pytest.param('1649839828.0003297', id='timestamp_with_dot'),
        pytest.param('screenshot_1529', id='short_number_suffix'),
        pytest.param('Screenshot_112', id='screenshot_without_date'),
        pytest.param('15-08-2021_Погоня_Усть-Кут38', id='cyrillic_title'),
        pytest.param('vlcsnap-2022-09-01-11h49m01s294', id='vlc_snapshot'),
    ]
)
def test_single_images_are_their_own_group(stem):
    assert group_key(stem) == stem


def test_frames_of_one_video_share_group():
    stems = ['1_170709082023', '2_170709082023', '11_170709082023', '12_170709082023']

    assert len({group_key(stem) for stem in stems}) == 1


def test_screenshots_of_different_days_are_different_groups():
    assert group_key('Снимок экрана от 2023-06-07 14-29-35') != group_key('Снимок экрана от 2023-06-08 11-35-27')


def test_ru_and_en_screenshots_of_one_day_share_group():
    assert group_key('Снимок экрана от 2023-06-05 14-24-28') == group_key('Screenshot from 2023-06-05 14-31-50')


def test_every_image_gets_exactly_one_split():
    result = split_dataset(REAL_STEMS, seed=42)

    assert sorted(result) == sorted(REAL_STEMS)
    assert set(result.values()) == {'train', 'val', 'test'}


def test_same_seed_gives_same_split():
    assert split_dataset(REAL_STEMS, seed=42) == split_dataset(REAL_STEMS, seed=42)


def test_different_seed_gives_different_split():
    assert split_dataset(REAL_STEMS, seed=42) != split_dataset(REAL_STEMS, seed=7)


def test_input_order_does_not_matter():
    assert split_dataset(REAL_STEMS, seed=42) == split_dataset(list(reversed(REAL_STEMS)), seed=42)


@pytest.mark.parametrize('seed', [0, 1, 7, 42, 123])
def test_group_never_crosses_splits(seed):
    result = split_dataset(REAL_STEMS, seed=seed)

    splits_by_group = {}
    for stem, split in result.items():
        splits_by_group.setdefault(group_key(stem), set()).add(split)

    assert all(len(splits) == 1 for splits in splits_by_group.values())


@pytest.mark.parametrize('seed', [0, 1, 7, 42, 123])
def test_split_sizes_do_not_exceed_targets(seed):
    counts = Counter(split_dataset(REAL_STEMS, seed=seed).values())

    assert 1 <= counts['test'] <= 6   # 15% of 40
    assert 1 <= counts['val'] <= 6
    assert counts['train'] == 40 - counts['test'] - counts['val']


def test_zero_ratios_put_everything_to_train():
    result = split_dataset(REAL_STEMS, seed=42, val_ratio=0, test_ratio=0)

    assert set(result.values()) == {'train'}


def test_big_group_that_does_not_fit_goes_to_train():
    stems = [f'{i}_bigvideo' for i in range(1, 9)] + ['a', 'b', 'c', 'd']

    result = split_dataset(stems, seed=42, val_ratio=0.25, test_ratio=0.25)

    assert {result[f'{i}_bigvideo'] for i in range(1, 9)} == {'train'}
