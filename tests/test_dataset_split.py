import pytest

from src.prepare_dataset import group_key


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