from comfy_extras.nodes_string import RegexExtract


def test_y4_all_groups_with_non_participating_group():
    result = RegexExtract.execute("ab", r"(a)|(b)", "All Groups", True, False, False, 2).result[0]
    assert result == "\nb"


def test_y4_first_group_with_non_participating_group():
    result = RegexExtract.execute("a", r"(a)|(b)", "First Group", True, False, False, 2).result[0]
    assert result == ""
