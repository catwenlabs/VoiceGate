from voicegate.polish.rules import clean_final_rules, clean_live_interim


def test_clean_live_interim_removes_leading_fillers_and_stutters():
    assert clean_live_interim("嗯嗯，我觉得那个那个方案不错") == "我觉得那个方案不错"
    assert clean_live_interim("中 文 测 试 Hello World") == "中文测试 Hello World"


def test_clean_final_rules_removes_fillers_and_duplicate_punct():
    raw = "嗯，呃，我觉得，那个，货币乘数其实就是说，银行放贷创造货币。。嗯"
    cleaned = clean_final_rules(raw)
    assert cleaned.startswith("我觉得")
    assert "嗯" not in cleaned
    assert "呃" not in cleaned
    assert "。。" not in cleaned


def test_clean_final_rules_preserves_meaningful_short_input():
    assert clean_final_rules("好") == "好"
    assert clean_final_rules("OK") == "OK"
