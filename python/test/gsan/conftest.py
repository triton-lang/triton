import pytest
import torch
import triton
from triton.experimental.gsan import create_mem_pool


@pytest.fixture()
def with_gsan(fresh_knobs, shadow_granularity):
    triton.knobs.compilation.instrumentation_mode = "gsan"
    pool = create_mem_pool(shadow_granularity=shadow_granularity)
    with torch.cuda.use_mem_pool(pool):
        yield shadow_granularity
