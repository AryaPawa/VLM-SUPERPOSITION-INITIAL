"""Dataset specs with Windows drive-letter paths (patch 0003).

Specs are ':'-separated, so 'C:\\x' used to split into 'C' and '\\x'. These are pure string tests:
they exercise the Windows case on any OS."""
import pytest

from csc_vlm.data import parse_cocoml_spec, split_spec
from csc_vlm.vqa import load_vqa


@pytest.mark.parametrize("spec,want", [
    # POSIX / relative paths: unchanged behaviour
    ("cocoml:data/ml:cup", ["cocoml", "data/ml", "cup"]),
    ("cocoml:/abs/ml", ["cocoml", "/abs/ml"]),
    ("pope:hf:adversarial", ["pope", "hf", "adversarial"]),
    ("gqa:hf:100", ["gqa", "hf", "100"]),
    ("pope:a:b:random+popular", ["pope", "a", "b", "random+popular"]),
    ("coco:x:dog:cat", ["coco", "x", "dog", "cat"]),
    # Windows drive letters (backslash and forward slash)
    ("cocoml:C:\\Users\\me\\ml:cup", ["cocoml", "C:\\Users\\me\\ml", "cup"]),
    ("cocoml:c:/data/ml", ["cocoml", "c:/data/ml"]),
    ("pope:C:\\p\\json:D:\\p\\img:adversarial", ["pope", "C:\\p\\json", "D:\\p\\img", "adversarial"]),
    ("pope:C:/p/json:C:/p/img", ["pope", "C:/p/json", "C:/p/img"]),
    ("coco_person:E:\\coco:2", ["coco_person", "E:\\coco", "2"]),
    # a one-letter category is not a drive (next field does not start with a separator)
    ("cocoml:data:a", ["cocoml", "data", "a"]),
    ("", [""]),
])
def test_split_spec(spec, want):
    assert split_spec(spec) == want


def test_parse_cocoml_spec_windows():
    assert parse_cocoml_spec("cocoml:C:\\Users\\me\\ml:cup") == ("C:\\Users\\me\\ml", "cup")
    assert parse_cocoml_spec("cocoml:D:/ml") == ("D:/ml", "bottle")          # default category


def test_load_vqa_windows_split_validation():
    # split validation runs before any file access, so a fake Windows path is enough here
    with pytest.raises(ValueError, match="bogus"):
        load_vqa("pope:C:\\nope\\json:C:\\nope\\img:bogus")
