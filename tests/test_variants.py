import pytest

from mdat.variants import DEFAULT_ABLATION, VARIANT_SETS, Variant, discover_checkpoints, parse_variant, variant_from_modules


def test_keys_and_labels():
    assert parse_variant("baseline").key == "od0dw0tr0"
    assert parse_variant("full").key == "od1dw1tr1"
    assert parse_variant("no_tr").key == "od1dw1tr0"
    assert parse_variant("baseline").label == "Baseline YOLOv5"
    assert parse_variant("full").label == "MDAT-YOLO (full)"
    assert parse_variant("no_od").label == "+ DWConv_O + C3TR"
    assert parse_variant("od").label == "+ ODConv++"
    assert parse_variant("no_tr").letters == "A+B" and parse_variant("tr").letters == "C" and parse_variant("baseline").letters == "-"
    assert parse_variant("od1dw0tr1") == Variant(True, False, True)


def test_paper_ablation_is_table8():
    keys = [parse_variant(v).key for v in DEFAULT_ABLATION]
    # Table 8: baseline, +B, +B+C, +C, +A, +A+B, full
    assert keys == ["od0dw0tr0", "od0dw1tr0", "od0dw1tr1", "od0dw0tr1", "od1dw0tr0", "od1dw1tr0", "od1dw1tr1"]


def test_leave_one_out_and_core_sets():
    assert {parse_variant(v).key for v in VARIANT_SETS["loo"]} == {"od0dw0tr0", "od1dw1tr1", "od0dw1tr1", "od1dw0tr1", "od1dw1tr0"}
    assert [parse_variant(v).key for v in VARIANT_SETS["core"]] == ["od0dw0tr0", "od1dw1tr1"]


def test_unknown_variant():
    with pytest.raises(ValueError):
        parse_variant("turbo")


def test_demo_checkbox_mapping():
    assert variant_from_modules(["ODConv++", "C3TR"]) == Variant(True, False, True)
    assert variant_from_modules([]) == Variant()


def test_discover_checkpoints(tmp_path):
    for name in ("od1dw1tr1", "od0dw0tr0", "junk"):
        (tmp_path / name / "weights").mkdir(parents=True)
        (tmp_path / name / "weights" / "best.pt").write_bytes(b"x")
    (tmp_path / "od1dw0tr0" / "weights").mkdir(parents=True)      # no best.pt
    found = discover_checkpoints(tmp_path)
    assert set(found) == {"od1dw1tr1", "od0dw0tr0"}
    assert discover_checkpoints(tmp_path / "missing") == {}
