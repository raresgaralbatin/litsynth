"""strip_copyright_trailer — the publisher-trailer cut applied before tokenisation."""
from litsynth.preprocessing.pipeline import strip_copyright_trailer as strip


def test_elsevier_trailer_cut():
    t, did = strip("We study flow in tourism. Results are discussed. © 2019 Elsevier Ltd")
    assert did and t == "We study flow in tourism. Results are discussed."


def test_cc_licence_tail_cut_entirely():
    body = "Findings are reported for three samples and implications discussed."
    tail = " © The Author(s) 2024. This article is distributed under the terms of the Creative Commons Attribution 4.0 License (https://creativecommons.org/licenses/by/4.0/) which permits any use."
    t, did = strip(body + tail)
    assert did and t == body


def test_emerald_comma_form_and_copyright_word():
    assert strip("Body text here that is long enough. © 2020, Emerald Publishing Limited")[0].endswith("enough.")
    assert strip("Body text here that is long enough. Copyright © 2018 Wiley Periodicals, Inc.")[0].endswith("enough.")
    assert strip("Body text here that is long enough. Copyright 2016 by the Academy.")[0].endswith("enough.")


def test_no_marker_unchanged():
    s = "Nothing to strip here, no notice at all."
    assert strip(s) == (s, False)


def test_early_marker_left_alone():
    s = "© is a symbol we discuss at length in this abstract about copyright and consumers of media."
    assert strip(s) == (s, False)


def test_none_and_empty():
    assert strip(None) == (None, False)
    assert strip("") == ("", False)
