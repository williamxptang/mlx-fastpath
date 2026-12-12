"""gguf_diff.py: which tensors of two GGUF files differ in layout or bytes."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "llama_server"))
import gguf_diff  # noqa: E402


def test_diff_separates_layout_changes_from_byte_changes():
    # blk.1 changes quant type (and so its bytes): a layout change, not listed again as a byte change;
    # blk.2 changes only its shape; blk.40 keeps its layout and changes its bytes
    old = {"blk.0.w": ("Q4_K", (8, 8), "a"), "blk.40.w": ("Q5_K", (8, 8), "b"), "blk.1.w": ("Q4_K", (8, 8), "c"),
           "blk.2.w": ("Q4_K", (8, 8), "f"), "gone": ("F32", (8,), "d")}
    new = {"blk.0.w": ("Q4_K", (8, 8), "a"), "blk.40.w": ("Q5_K", (8, 8), "B"), "blk.1.w": ("Q6_K", (8, 8), "C"),
           "blk.2.w": ("Q4_K", (4, 16), "f"), "added": ("F32", (8,), "e")}
    assert gguf_diff.diff(old, new) == (["gone"], ["added"], ["blk.1.w", "blk.2.w"], ["blk.40.w"])


def test_identical_files_have_no_differences():
    t = {"blk.0.w": ("Q4_K", (8, 8), "a")}
    assert gguf_diff.diff(t, dict(t)) == ([], [], [], [])
