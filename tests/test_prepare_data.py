"""Unit tests for RDD2022 PASCAL VOC XML parsing and 70/15/15 split logic."""

from __future__ import annotations

import pandas as pd
import pytest

from src.prepare_data import create_splits, parse_voc_xml_bytes


def test_parse_voc_xml_damaged_with_official_codes() -> None:
    xml_damaged = b"""<annotation>
        <filename>Czech_000123.jpg</filename>
        <size><width>600</width><height>600</height><depth>3</depth></size>
        <object><name>D00</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>100</xmax><ymax>200</ymax></bndbox></object>
        <object><name>D40</name><bndbox><xmin>50</xmin><ymin>60</ymin><xmax>120</xmax><ymax>180</ymax></bndbox></object>
    </annotation>"""
    parsed = parse_voc_xml_bytes(xml_damaged, valid_damage_classes={"D00", "D10", "D20", "D40"})
    assert parsed["filename"] == "Czech_000123.jpg"
    assert parsed["label"] == 1
    assert parsed["label_name"] == "damaged"
    assert parsed["num_damage_boxes"] == 2
    assert parsed["damage_codes"] == ["D00", "D40"]


def test_parse_voc_xml_undamaged_when_no_objects() -> None:
    xml_empty = b"""<annotation>
        <filename>Czech_000000.jpg</filename>
        <size><width>600</width><height>600</height><depth>3</depth></size>
    </annotation>"""
    parsed = parse_voc_xml_bytes(xml_empty, valid_damage_classes={"D00", "D10", "D20", "D40"})
    assert parsed["label"] == 0
    assert parsed["label_name"] == "undamaged"
    assert parsed["num_damage_boxes"] == 0
    assert parsed["damage_codes"] == []


def test_parse_voc_xml_ignores_non_target_classes() -> None:
    xml_non_target = b"""<annotation>
        <filename>India_000010.jpg</filename>
        <object><name>D99</name></object>
    </annotation>"""
    parsed = parse_voc_xml_bytes(xml_non_target, valid_damage_classes={"D00", "D10", "D20", "D40"})
    assert parsed["label"] == 0
    assert parsed["other_codes"] == ["D99"]


def test_create_splits_two_countries_stratified_no_overlap() -> None:
    rows = []
    for i in range(200):
        rows.append(
            {
                "image_path": f"data/raw/img_{i:04d}.jpg",
                "label": 1 if i % 4 != 0 else 0,  # 75% damaged, 25% undamaged
                "label_name": "damaged" if i % 4 != 0 else "undamaged",
                "country": "Czech" if i < 100 else "India",
            }
        )
    df = pd.DataFrame(rows)
    train_df, val_df, test_df, strategy = create_splits(
        df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        min_countries_for_country_split=3,
    )

    assert "stratified_random_70_15_15" in strategy
    assert len(train_df) == 140
    assert len(val_df) == 30
    assert len(test_df) == 30

    # Strict disjointness check (zero data leakage)
    train_paths = set(train_df["image_path"])
    val_paths = set(val_df["image_path"])
    test_paths = set(test_df["image_path"])
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)

    # Stratification check (~75% damaged in every split)
    for split_df in (train_df, val_df, test_df):
        assert pytest.approx(split_df["label"].mean(), abs=0.05) == 0.75


def test_create_splits_three_countries_groups_by_country() -> None:
    rows = []
    for country, count in [("India", 140), ("Czech", 30), ("Japan", 30)]:
        for i in range(count):
            rows.append(
                {
                    "image_path": f"data/raw/{country}_{i:04d}.jpg",
                    "label": i % 2,
                    "country": country,
                }
            )
    df = pd.DataFrame(rows)
    train_df, val_df, test_df, strategy = create_splits(
        df,
        seed=42,
        min_countries_for_country_split=3,
    )
    assert "country_grouped" in strategy
    assert set(train_df["country"]).isdisjoint(set(val_df["country"]))
    assert set(train_df["country"]).isdisjoint(set(test_df["country"]))
    assert set(val_df["country"]).isdisjoint(set(test_df["country"]))


def test_parse_voc_xml_rejects_malformed_xml() -> None:
    with pytest.raises(ValueError, match="Invalid PASCAL VOC XML"):
        parse_voc_xml_bytes(b"<annotation><unclosed>", valid_damage_classes={"D00", "D40"})


def test_create_splits_rejects_non_positive_or_invalid_ratios() -> None:
    df = pd.DataFrame({"image_path": ["a.jpg", "b.jpg"], "label": [0, 1], "country": ["Czech", "India"]})
    with pytest.raises(ValueError, match="strictly positive"):
        create_splits(df, train_ratio=0.0, val_ratio=0.5, test_ratio=0.5)
    with pytest.raises(ValueError, match="sum to 1.0"):
        create_splits(df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.1)

