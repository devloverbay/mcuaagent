from mcuaagent.obs.observer import should_use_ocr


def test_ocr_trigger_when_interactive_nodes_sparse():
    assert should_use_ocr(interactive_count=4, ax_node_count=12, dom_count=0, has_rich_ax_text=False, n_sparse=5) is True
    assert should_use_ocr(interactive_count=0, ax_node_count=0, dom_count=0, has_rich_ax_text=False, n_sparse=5) is True


def test_no_ocr_when_tree_is_rich_enough():
    assert should_use_ocr(interactive_count=5, ax_node_count=100, dom_count=0, has_rich_ax_text=False, n_sparse=5) is False
    assert should_use_ocr(interactive_count=20, ax_node_count=400, dom_count=3, has_rich_ax_text=False, n_sparse=5) is False


def test_no_ocr_when_ax_already_exposes_rich_text():
    # Terminal-like: 4 interactive nodes but the AXTextArea AXValue holds the readable buffer
    assert should_use_ocr(interactive_count=4, ax_node_count=12, dom_count=0, has_rich_ax_text=True, n_sparse=5) is False
