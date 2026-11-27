import pytest
from pydantic import ValidationError

from src.validate_labels import YoloBox


FIELDS = ['class_id', 'x', 'y', 'w', 'h']


def create_box(line: str, n_classes: int) -> YoloBox:
    return YoloBox.model_validate(
        dict(zip(FIELDS, line.split())),
        context={'n_classes': n_classes}
    )


def test_valid_line():
    box = create_box('0 0.5 0.25 0.1 0.3', 3)

    assert box.model_dump() == {'class_id': 0, 'x': 0.5, 'y': 0.25, 'w': 0.1, 'h': 0.3}


@pytest.mark.parametrize(
    'line, bad_field',
    [
        pytest.param('0 1.5 0.5 0.2 0.2', 'x', id='x_above_one'),
        pytest.param('0 0.5 -0.1 0.2 0.2', 'y', id='y_negative'),
        pytest.param('0 0.5 0.5 1.01 0.2', 'w', id='w_above_one'),
        pytest.param('0 0.5 0.5 0.2 -1', 'h', id='h_negative'),
        pytest.param('0 nan 0.5 0.2 0.2', 'x', id='x_nan'),
        pytest.param('0 0.5 inf 0.2 0.2', 'y', id='y_inf'),
        pytest.param('0 0.5 0.5 -inf 0.2', 'w', id='w_minus_inf'),
        pytest.param('0 0.5 0.5 0.2 abc', 'h', id='h_not_a_number'),
        pytest.param('-1 0.5 0.5 0.2 0.2', 'class_id', id='class_negative'),
        pytest.param('a 0.5 0.5 0.2 0.2', 'class_id', id='class_letter'),
        pytest.param('2.4 0.5 0.5 0.2 0.2', 'class_id', id='class_float'),
    ]
)
def test_invalid_value(line, bad_field):
    with pytest.raises(ValidationError) as exc_info:
        create_box(line, 3)

    error_fields = exc_info.value.errors()[0]

    assert error_fields['loc'][0] == bad_field
