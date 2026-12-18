import pytest

from triton.tools.link import HeaderParser, LinkerError


@pytest.mark.parametrize("first, second", [
    ("int x", "int x, int y"),
    ("int x, int y", "int x"),
])
def test_rejects_specializations_with_different_argument_counts(first, second):
    parser = HeaderParser()
    parser.extract_linker_meta(f"// tt-linker: kernel_aaaa_: {first}:algo")
    with pytest.raises(LinkerError, match="Mismatched signature"):
        parser.extract_linker_meta(f"// tt-linker: kernel_bbbb_0d: {second}:algo")
