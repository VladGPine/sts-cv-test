import pytest

from src.validate_labels import check_line


def codes(line: str, n_classes: int = 3) -> list[str]:
    issues = check_line(file='a.txt', line=line, line_number=1, n_classes=n_classes)

    return sorted(issue.code for issue in issues)


@pytest.mark.parametrize(
    'line',
    [
        pytest.param('0 0.5 0.5 0.2 0.2', id='plain'),
        pytest.param('  0 0.5 0.5 0.2 0.2  ', id='extra_spaces'),
        pytest.param('0\t0.5\t0.5\t0.2\t0.2', id='tabs'),
        pytest.param('0 0.5 0.5 0.2 0.2\r', id='windows_line_ending')
    ]
)
def test_valid_line_has_no_issues(line):
    assert codes(line) == []


@pytest.mark.parametrize(
    'line, expected',
    [
        pytest.param('0 0.5 0.5 0.2', ['bad_format'], id='four_values'),
        pytest.param('0 0.5 0.5 0.2 0.2 0.3', ['bad_format'], id='six_values'),
        pytest.param('0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9', ['bad_format'], id='segmentation_polygon'),
        pytest.param('a 0.5 0.5 0.2 0.2', ['bad_format'], id='class_letter'),
        pytest.param('1.5 0.5 0.5 0.2 0.2', ['bad_format'], id='class_fractional'),
        pytest.param('0 0.5 0.5 0.2 abc', ['bad_format'], id='coord_letter'),
        pytest.param('3 0.5 0.5 0.2 0.2', ['unknown_class'], id='class_too_big'),
        pytest.param('-1 0.5 0.5 0.2 0.2', ['unknown_class'], id='class_negative'),
        pytest.param('0 1.5 0.5 0.2 0.2', ['coord_out_of_range'], id='coord_above_one'),
        pytest.param('0 0.5 -0.1 0.2 0.2', ['coord_out_of_range'], id='coord_negative'),
        pytest.param('0 nan 0.5 0.2 0.2', ['coord_out_of_range'], id='coord_nan'),
        pytest.param('0 0.5 0.5 0 0.2', ['size_error'], id='zero_size'),
        pytest.param('0 0.95 0.5 0.2 0.2', ['outside_of_image'], id='outside_image'),
        pytest.param(
            '-1 1.5 nan 0.2 0.2',
            ['coord_out_of_range', 'coord_out_of_range', 'unknown_class'],
            id='several_errors',
        )
    ]
)
def test_invalid_line_codes(line, expected):
    assert codes(line) == expected


def test_blank_line_is_warning():
    issues = check_line(file='a.txt', line='   ', line_number=4, n_classes=3)

    assert [(i.file, i.line, i.code, i.severity) for i in issues] == [('a.txt', 4, 'blank_line', 'warning')]


def test_issue_carries_location():
    issues = check_line(file='labels/frame 01.txt', line='3 0.5 0.5 0.2 0.2', line_number=7, n_classes=3)

    assert [(i.file, i.line, i.code, i.severity) for i in issues] == [
        ('labels/frame 01.txt', 7, 'unknown_class', 'error'),
    ]