import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ltx_core")

from kukkiri import ltx


def test_time_axis_marked_dynamic_except_length_one():
    seen = []
    call = ltx._any_length(lambda x, *a: seen.append(("compiled", x)), lambda x, *a: seen.append(("plain", x)))
    call(torch.zeros(1, 3, 9, 8, 8))
    call(torch.zeros(1, 3, 1, 8, 8))
    assert [k for k, _ in seen] == ["compiled", "plain"]
    assert seen[0][1]._dynamo_weak_dynamic_indices == {2}
    assert not hasattr(seen[1][1], "_dynamo_weak_dynamic_indices")


@pytest.mark.parametrize("any_length, leads", [(True, [True]), (False, [False, True])])
def test_warm_up_skips_the_plain_clip_when_one_compile_serves_all(any_length, leads):
    r = ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    r.any_length, calls = any_length, []
    r.restore_canvas = lambda crops, lead=None: calls.append(lead is not None)
    r._warm_clips(8)
    assert calls == leads
