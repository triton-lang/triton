import pytest
import torch

from triton.runtime.jit import MockTensor, TensorWrapper, ptr_args_disjoint

PTR = ("*fp32", "D")


def _args():
    a, b, buf = torch.zeros(100), torch.zeros(100), torch.zeros(200)
    return {
        "distinct tensors": ([PTR, PTR], [a, b], True),
        "same tensor twice": ([PTR, PTR], [a, a], False),
        # Views of one storage count as overlapping even when their elements do not.
        "views of one storage": ([PTR, PTR], [buf[:100], buf[100:]], False),
        "reinterpret of another tensor": ([PTR, PTR], [a, TensorWrapper(b, torch.int32)], True),
        "reinterpret of the same tensor": ([PTR, PTR], [a, TensorWrapper(a, torch.int32)], False),
        "raw integer pointer": ([PTR, PTR], [a, b.data_ptr()], False),
        "one pointer and a scalar": ([PTR, ("i32", "")], [a, 5], True),
        "constexpr None": ([PTR, ("constexpr", None)], [a, None], True),
        "pointers in a tuple": ([PTR, (("*fp32", "*fp32"), None)], [a, (b, b)], False),
        # warmup() by dtype compiles the variant that launches with distinct tensors use.
        "warmup by dtype": ([PTR, PTR], [MockTensor(torch.float32),
                                         MockTensor(torch.float32)], True),
    }


@pytest.mark.parametrize("case", list(_args()))
def test_ptr_args_disjoint(case):
    specialization, args, expected = _args()[case]
    assert ptr_args_disjoint(specialization, args) == expected
