from lekalm.text_cleaning import clean_training_text


def test_repairs_complete_mojibake() -> None:
    text = "The girl couldnâ€™t visit the cafÃ©."

    assert clean_training_text(text) == (
        "The girl couldn't visit the café."
    )


def test_repairs_incomplete_closing_quote() -> None:
    text = 'She said, â€œHello!â€'

    assert clean_training_text(text) == (
        'She said, "Hello!"'
    )


def test_repairs_incomplete_opening_quote() -> None:
    text = "The boy said, â€How do we do that?â€"

    assert clean_training_text(text) == (
        'The boy said, "How do we do that?"'
    )


def test_preserves_paragraphs() -> None:
    text = "First paragraph.\n\nSecond paragraph."

    assert clean_training_text(text) == text


def test_repairs_dagger_as_closing_quote() -> None:
    text = (
        'The girl said, "That sounds fun!'
        '†Her friend smiled.'
    )

    assert clean_training_text(text) == (
        'The girl said, "That sounds fun!" '
        'Her friend smiled.'
    )


def test_removes_zero_width_space() -> None:
    text = "The boy was helpful.\u200b"

    assert clean_training_text(text) == (
        "The boy was helpful."
    )


def test_normalizes_angle_quotes() -> None:
    text = "«Yes!» said Jane."

    assert clean_training_text(text) == (
        '"Yes!" said Jane.'
    )


def test_preserves_spanish_text() -> None:
    text = "¡Mira mi muñeca, es bonita y suave!"

    assert clean_training_text(text) == text