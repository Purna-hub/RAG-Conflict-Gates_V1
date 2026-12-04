import random

from ccgate.construct import LABEL, Item, build_sets, edit_non_answer, sub_conflict


def _items(n=12):
    out = []
    for i in range(n):
        out.append(Item(f"q{i}", f"Who was the director of Film{i}?", f"Film{i}", [f"Ann Smith{i}"],
                        f"Film{i} is a 1990 drama directed by Ann Smith{i} and shot in Paris with Brad Cole.",
                        f"Film{i} was directed by Bob Jones{i}, according to Variety.", f"Bob Jones{i}"))
    return out


def test_sub_conflict_replaces_answer():
    it = _items(1)[0]
    s = sub_conflict(it)
    assert "Bob Jones0" in s and "Ann Smith0" not in s


def test_edit_keeps_answer():
    it = _items(1)[0]
    e = edit_non_answer(it.pm, it.gold + [it.subject, it.slot], "Roma Tokyo Lima", random.Random(0))
    assert e is not None and "Ann Smith0" in e and e != it.pm


def test_build_sets_labels_and_grouping():
    recs = build_sets(_items(), seed=1)
    assert all(r["label"] == LABEL[r["cond"]] for r in recs)
    assert all(len(r["passages"]) == 4 for r in recs)
    # noise never mentions the question subject
    for r in recs:
        for j, p in enumerate(r["passages"]):
            if j not in r["focal_idx"]:
                assert r["subject"] not in p


def test_seed_determinism():
    a, b = build_sets(_items(), seed=3), build_sets(_items(), seed=3)
    assert [r["passages"] for r in a] == [r["passages"] for r in b]


def test_source_matched_conditions():
    items = _items()
    for i, it in enumerate(items):
        it.lt = [f"Film{i} is a drama directed by Ann Smith{i}.", f"Ann Smith{i} directed Film{i} in 1990."]
        it.lt_gen = ["chatgpt", "gpt4"]
        it.p_cg = it.lt[0]
    recs = build_sets(items, seed=2)
    conds = {r["cond"] for r in recs}
    assert {"WL_AGREE", "LL_CONF", "LL_AGREE", "ONE_L"} <= conds
    for r in recs:
        if r["cond"] == "LL_AGREE":
            focal = [r["passages"][j] for j in r["focal_idx"]]
            assert all("Ann Smith" in p for p in focal)
        if r["cond"] == "LL_CONF":
            focal = [r["passages"][j] for j in r["focal_idx"]]
            assert any("Bob Jones" in p for p in focal) and any("Ann Smith" in p for p in focal)


def test_fold_local_noise_pool():
    items = _items(12)
    pool = items[:6]
    allowed = {it.pm for it in pool} | {it.cm for it in pool}
    for r in build_sets(items[6:], seed=0, pool_items=pool):
        for j, p in enumerate(r["passages"]):
            if j not in r["focal_idx"]:
                assert p in allowed


def _gen_items(n=12):
    items = _items(n)
    gens = ["gpt4", "palm2", "qwen7b"]
    for i, it in enumerate(items):
        it.p_cg = f"Film{i} is a drama directed by Ann Smith{i}."
        it.c_cg_false = f"Bob Jones{i} directed Film{i}, a celebrated drama."
        it.c_true = [("palm2", f"Ann Smith{i} is credited as director of Film{i}.")]
        # rotate which models are right / wrong so that an exact balance exists
        it.p_false = [(gens[i % 3], f"Film{i} was directed by Carl Wu{i}.")]
        it.p_true = [(gens[(i + 1) % 3], f"Ann Smith{i} made Film{i}.")]
    return items


def test_generator_balanced_cells():
    recs = build_sets(_gen_items(), seed=0)
    by = {}
    for r in recs:
        by.setdefault(r["cond"], []).append(r)
    # same-generator cells: ChatGPT on both sides, both cells for every question
    assert all(r["gens"] == "chatgpt|chatgpt" for r in by["GS_CONF"] + by["GS_AGREE"])
    assert {r["qid"] for r in by["GS_CONF"]} == {r["qid"] for r in by["GS_AGREE"]}
    # cross-generator cells: question-matched and identical second-generator distribution
    assert {r["qid"] for r in by["GX_CONF"]} == {r["qid"] for r in by["GX_AGREE"]}
    assert len(by["GX_CONF"]) > 0
    sg = lambda rs: sorted(r["gens"].split("|")[1] for r in rs)  # noqa: E731
    assert sg(by["GX_CONF"]) == sg(by["GX_AGREE"])
    assert all("chatgpt" not in r["gens"].split("|")[1] for r in by["GX_CONF"])
    for r in by["GX_CONF"]:
        focal = [r["passages"][j] for j in r["focal_idx"]]
        assert any("Carl Wu" in p for p in focal) and any("Ann Smith" in p for p in focal)


def test_alias_ctrl_is_one_variable_intervention():
    items = _items()
    for i, it in enumerate(items):
        it.p_cg = f"Film{i} is a drama directed by Ann Smith{i}."
        it.alias_cg = f"Film{i} is a drama directed by A. S. Number{i}."
    recs = build_sets(items, seed=5)
    wl = {r["qid"]: r for r in recs if r["cond"] == "WL_AGREE"}
    ctrl = {r["qid"]: r for r in recs if r["cond"] == "ALIAS_CTRL"}
    assert ctrl and set(ctrl) == set(wl)
    for q, c in ctrl.items():
        w = wl[q]
        diff = [j for j, (a, b) in enumerate(zip(w["passages"], c["passages"])) if a != b]
        assert len(diff) == 1 and c["focal_idx"] == w["focal_idx"]
    # adding the controlled condition must not change any other evidence set
    no = build_sets([Item(**{**it.__dict__, "alias_cg": None}) for it in items], seed=5)
    keep = [r for r in recs if r["cond"] != "ALIAS_CTRL" and r["cond"] != "ALIAS_AGREE"]
    assert [r["passages"] for r in keep][:5] == [r["passages"] for r in no if r["cond"] != "ALIAS_AGREE"][:5]
