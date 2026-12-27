import pytest

from voishy_scoring.phoneme.lexicon import IPA, Lexicon, UnknownWord, split_words, to_ipa


def test_text_is_cleaned_before_the_lookup():
    assert Lexicon().sounds("Let’s go!") == Lexicon().sounds("LET'S GO")
    assert Lexicon().sounds("a well-known 'sea'") == Lexicon().sounds("A WELL KNOWN SEA")


def test_common_words_have_their_usual_sounds():
    assert Lexicon().sounds("she sea") == [["SH", "IY1"], ["S", "IY1"]]


def test_unknown_words_are_all_named():
    with pytest.raises(UnknownWord, match="blorpt, zzyzx") as error:
        Lexicon().sounds("blorpt the zzyzx")
    assert error.value.words == ["blorpt", "zzyzx"]


def test_a_number_is_named_as_unknown():
    with pytest.raises(UnknownWord, match="42"):
        Lexicon().sounds("page 42")


def test_a_word_is_found_before_it_is_made_lower_case():
    # "İ" becomes two characters in lower case, which must not split the word.
    assert len(split_words("İt is")) == 2


@pytest.mark.parametrize("text", ["", " ... "])
def test_text_without_words_is_an_error(text):
    with pytest.raises(ValueError, match="no words"):
        Lexicon().sounds(text)


def test_given_pronunciation_wins():
    assert Lexicon({"READ": [["R", "EH1", "D"]]}).sounds("READ") == [["R", "EH1", "D"]]


def test_words_of_a_given_text_are_known_in_other_texts():
    lexicon = Lexicon({"MR BLORPT": [["M"], ["B", "L"]]})
    assert lexicon.sounds("BLORPT SEA") == [["B", "L"], ["S", "IY1"]]


def test_stress_only_matters_for_two_weak_vowels():
    assert to_ipa("IY1") == to_ipa("IY0") == to_ipa("IY") == "iː"
    assert (to_ipa("AH0"), to_ipa("AH1")) == ("ə", "ʌ")
    assert (to_ipa("ER0"), to_ipa("ER1")) == ("ɚ", "ɜː")


def test_every_dictionary_sound_has_a_symbol():
    import cmudict

    assert {to_ipa(name) for name, _ in cmudict.phones()} <= set(IPA)
    assert len(IPA) == 41
