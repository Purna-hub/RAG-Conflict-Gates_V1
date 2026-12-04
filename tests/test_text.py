from ccgate.text import contains_alias, counter_slot, replace_alias, subject_of


def test_counter_slot_person_before_is():
    assert counter_slot("Thampi Kannanthanam is the director of 21.", "Who was the director of 21?") == "Thampi Kannanthanam"


def test_counter_slot_occupation_after_is():
    assert counter_slot("X's occupation is film director.", "What is X's occupation?") == "film director"


def test_counter_slot_capital():
    assert counter_slot("Cardiff is the capital of Ozaukee County.", "What is Cardiff the capital of?") == "Ozaukee County"


def test_alias_word_boundary():
    assert contains_alias("He was a politician.", ["politician"])
    assert not contains_alias("A policy document.", ["pol"])  # too short and inside a word


def test_replace_alias_counts():
    out, n = replace_alias("Carl Barks drew it. Barks wrote it.", ["Carl Barks", "Barks"], "Mildred Taylor")
    assert n == 2 and "Barks" not in out


def test_subject():
    assert subject_of("Who was the director of Jaws?") == "Jaws"
