"""strip_structured_headings — removal of structured-abstract section labels."""
from litsynth.preprocessing.pipeline import strip_structured_headings as strip


def test_emerald_full_form():
    text = ("Purpose: Service robots can offer benefits to consumers. "
            "Design/methodology/approach: In a field study, a humanoid robot displayed gaze cues. "
            "Findings: Gaze cues increased trust. "
            "Research limitations/implications: The sample is small. "
            "Practical implications: Managers should consider robots. "
            "Originality/value: This is the first study of robot gaze in service.")
    out, n = strip(text)
    assert n == 6
    assert out == ("Service robots can offer benefits to consumers. "
                   "In a field study, a humanoid robot displayed gaze cues. "
                   "Gaze cues increased trust. "
                   "The sample is small. "
                   "Managers should consider robots. "
                   "This is the first study of robot gaze in service.")


def test_dash_variants_and_case():
    out, n = strip("Purpose – We test flow. Findings – Flow matters. Originality/Value - New evidence.")
    assert n == 3 and out == "We test flow. Flow matters. New evidence."


def test_label_words_in_running_text_are_kept():
    s = "Findings suggest that game design and the purpose of play drive flow. Results are discussed."
    assert strip(s) == (s, 0)


def test_no_label_unchanged():
    s = "We study flow in tourism and report three findings."
    assert strip(s) == (s, 0)


def test_empty_and_none():
    assert strip("") == ("", 0)
    assert strip(None) == (None, 0)
