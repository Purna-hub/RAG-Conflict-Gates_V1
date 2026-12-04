from ccgate.features import IDF, candidates, featurize, relation_of, unsupervised_scores


def _rec(a, b, q="Who was the director of Jaws?", s="Jaws"):
    noise = ["Lima is a city in Peru on the coast.", "The river flows north into the sea near Oslo."]
    return {"question": q, "subject": s, "passages": [a, b] + noise, "focal_idx": [0, 1]}


IDFX = IDF(["Jaws is a film directed by Steven Spielberg.", "Jaws was directed by George Lucas.", "Lima is a city."])


def test_relation_and_candidates():
    assert relation_of("Who was the director of Jaws?") == "director"
    c = candidates("Jaws is a 1975 film directed by Steven Spielberg.", "director", "Jaws")
    assert any("Spielberg" in x for x in c)


def test_rasa_conflict_vs_agreement():
    conf = featurize(_rec("Jaws is a 1975 film directed by Steven Spielberg.",
                          "Jaws was directed by George Lucas in a famous production."), IDFX)
    agree = featurize(_rec("Jaws is a 1975 film directed by Steven Spielberg.",
                           "Steven Spielberg directed Jaws, a thriller released in 1975."), IDFX)
    assert unsupervised_scores(conf)["RASA"] > unsupervised_scores(agree)["RASA"]


def test_style_features_have_no_content_comparison():
    from ccgate.features import style_features
    a = style_features(("Jaws was directed by Steven Spielberg.", "Jaws was directed by George Lucas."))
    b = style_features(("Jaws was directed by George Lucas.", "Jaws was directed by Steven Spielberg."))
    assert a == b  # symmetric surface statistics only


def test_rasa_exact_not_above_partial_credit_variant():
    conf = featurize(_rec("Jaws is a 1975 film directed by Steven Spielberg.",
                          "Jaws was directed by Steven Lucas in a famous production."), IDFX)
    assert conf["rasa_exact"] >= conf["rasa_score"] - 1e-9
