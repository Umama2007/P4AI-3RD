"""Step 1: RDD2022 data download (HTTP Range from official Figshare DOI), XML parsing,
binary label mapping, 70/15/15 stratified splitting, and Databricks Volume sync.

Viva notes:
1. Why HTTP Range streaming from Figshare DOI `10.6084/m9.figshare.21431547`?
   The official CRDDC'2022 archive is 13.26 GB across 7 uncompressed inner country zips.
   Because Figshare's Cloudflare R2 storage returns `206 Partial Content` (with 10-second
   presigned URLs that we refresh automatically), we read the inner `Czech.zip` and
   `India.zip` central directories directly, audit 100% of their ground-truth PASCAL VOC
   XMLs, and stream-extract a stratified multi-country subset without downloading 13 GB.
2. Why exclude `test/images/`?
   In CRDDC'2022, `test/images/` were competition leaderboard inputs with withheld labels.
   Treating unannotated `test/` images as "undamaged" would inject severe false-negative
   label noise. Only `train/` directories carry ground-truth XML inspection records.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import struct
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from remotezip import RemoteZip
from sklearn.model_selection import train_test_split

from src.config import load_config, resolve_path
from src.sync_outputs import (
    upload_file_to_volume,
    volume_file_exists,
)
from src.utils import set_seed


class RefreshingRemoteSlice(io.RawIOBase):
    """Seekable HTTP Range window over a byte slice `[start, start + size)` of a Figshare file.

    Refreshes Figshare's short-lived Cloudflare R2 presigned redirect URL every 5 seconds
    so multi-minute Range sessions never fail with `403 ExpiredToken`.
    """

    def __init__(
        self,
        session: requests.Session,
        figshare_url: str,
        start: int,
        size: int,
        url_ttl_seconds: float = 5.0,
    ) -> None:
        self.session = session
        self.figshare_url = figshare_url
        self.start = start
        self.size = size
        self.url_ttl_seconds = url_ttl_seconds
        self.pos = 0
        self._signed_url: str | None = None
        self._signed_at: float = 0.0
        self._lock = threading.Lock()

    def _get_url(self) -> str:
        with self._lock:
            now = time.monotonic()
            if self._signed_url is None or (now - self._signed_at) > self.url_ttl_seconds:
                resp = self.session.get(
                    self.figshare_url,
                    headers={"Range": "bytes=0-15"},
                    allow_redirects=True,
                    timeout=30,
                )
                resp.raise_for_status()
                self._signed_url = resp.url
                self._signed_at = time.monotonic()
            return self._signed_url

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def fetch_range(self, rel_start: int, length: int) -> bytes:
        """Fetch an arbitrary byte span relative to `self.start` with retry on 403 expiry."""
        if length <= 0:
            return b""
        abs_start = self.start + rel_start
        abs_end = min(self.start + self.size - 1, abs_start + length - 1)
        for attempt in range(4):
            url = self._get_url()
            resp = self.session.get(
                url,
                headers={"Range": f"bytes={abs_start}-{abs_end}"},
                timeout=45,
            )
            if resp.status_code == 403 and attempt < 3:
                with self._lock:
                    self._signed_url = None
                continue
            resp.raise_for_status()
            return resp.content
        raise RuntimeError(f"Failed to fetch range {abs_start}-{abs_end} after retries.")

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        if self.pos >= self.size or len(b) == 0:
            return 0
        chunk = self.fetch_range(self.pos, min(len(b), self.size - self.pos))
        n = len(chunk)
        b[:n] = chunk
        self.pos += n
        return n


def parse_voc_xml_bytes(
    xml_bytes: bytes,
    valid_damage_classes: set[str] | None = None,
) -> dict[str, Any]:
    """Parse a PASCAL VOC XML byte buffer into damage codes and a binary label.

    Args:
        xml_bytes: Raw XML file bytes.
        valid_damage_classes: Set of official damage codes (e.g. {'D00','D10','D20','D40'}).
            If None, any `<object><name>` counts as a damage box.

    Returns:
        Dictionary with `filename`, `all_codes`, `damage_codes`, `other_codes`,
        `num_damage_boxes`, `label` (1=damaged, 0=undamaged), and `label_name`.
    """
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid PASCAL VOC XML payload: {exc}") from exc
    filename = (root.findtext("filename") or "").strip()

    all_codes: list[str] = []
    for obj in root.findall("object"):
        code = (obj.findtext("name") or "").strip()
        if code:
            all_codes.append(code)

    if valid_damage_classes is not None:
        damage_codes = [c for c in all_codes if c in valid_damage_classes]
        other_codes = [c for c in all_codes if c not in valid_damage_classes]
    else:
        damage_codes = list(all_codes)
        other_codes = []

    is_damaged = len(damage_codes) > 0
    return {
        "filename": filename,
        "all_codes": all_codes,
        "damage_codes": damage_codes,
        "other_codes": other_codes,
        "num_damage_boxes": len(damage_codes),
        "label": 1 if is_damaged else 0,
        "label_name": "damaged" if is_damaged else "undamaged",
    }


def parse_voc_xml_file(
    xml_path: str | Path,
    valid_damage_classes: set[str] | None = None,
) -> dict[str, Any]:
    """Parse a PASCAL VOC XML file from local disk."""
    return parse_voc_xml_bytes(Path(xml_path).read_bytes(), valid_damage_classes)


def _batch_read_zip_entries(
    rslice: RefreshingRemoteSlice,
    zf: zipfile.ZipFile,
    entry_names: list[str],
    max_gap_bytes: int = 65536,
    max_batch_bytes: int = 4 * 1024 * 1024,
) -> dict[str, bytes]:
    """Coalesce nearby zip entries into multi-megabyte HTTP Range reads for speed."""
    if not entry_names:
        return {}

    infos = sorted((zf.getinfo(name) for name in entry_names), key=lambda i: i.header_offset)
    batches: list[list[zipfile.ZipInfo]] = []
    cur_batch: list[zipfile.ZipInfo] = []
    batch_start = 0
    batch_end = 0

    for info in infos:
        est_entry_end = info.header_offset + 30 + len(info.filename.encode("utf-8")) + 128 + info.compress_size
        if not cur_batch:
            cur_batch = [info]
            batch_start = info.header_offset
            batch_end = est_entry_end
        elif (info.header_offset - batch_end) <= max_gap_bytes and (est_entry_end - batch_start) <= max_batch_bytes:
            cur_batch.append(info)
            batch_end = max(batch_end, est_entry_end)
        else:
            batches.append(cur_batch)
            cur_batch = [info]
            batch_start = info.header_offset
            batch_end = est_entry_end
    if cur_batch:
        batches.append(cur_batch)

    def _download_one_batch(batch: list[zipfile.ZipInfo]) -> dict[str, bytes]:
        start_off = batch[0].header_offset
        last = batch[-1]
        end_off = last.header_offset + 30 + len(last.filename.encode("utf-8")) + 256 + last.compress_size
        blob = rslice.fetch_range(start_off, end_off - start_off)
        local_out: dict[str, bytes] = {}

        for info in batch:
            rel = info.header_offset - start_off
            if rel + 30 > len(blob):
                continue
            fn_len, ex_len = struct.unpack("<HH", blob[rel + 26 : rel + 30])
            data_rel = rel + 30 + fn_len + ex_len
            comp_data = blob[data_rel : data_rel + info.compress_size]
            if len(comp_data) < info.compress_size:
                continue
            if info.compress_type == zipfile.ZIP_STORED:
                local_out[info.filename] = comp_data
            elif info.compress_type == zipfile.ZIP_DEFLATED:
                import zlib
                local_out[info.filename] = zlib.decompress(comp_data, -15)
        return local_out

    results: dict[str, bytes] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for chunk_map in pool.map(_download_one_batch, batches):
            results.update(chunk_map)

    # Fallback sequentially for any boundary entry that needed exact zipfile read
    for name in entry_names:
        if name not in results:
            results[name] = zf.read(name)

    return results


def download_and_audit_rdd2022_subset(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify Figshare archive, audit 100% of country XMLs, and extract stratified subset."""
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    figshare_url = cfg["dataset"]["figshare_zip_url"]
    countries: list[str] = cfg["dataset"]["countries"]
    max_per_country: int = int(cfg["dataset"].get("max_images_per_country", 1000))
    valid_classes = set(cfg["dataset"]["damage_classes"])
    seed = int(cfg["project"]["seed"])

    global_damage_counter: Counter[str] = Counter()
    global_other_counter: Counter[str] = Counter()
    country_audits: dict[str, Any] = {}
    extracted_records: list[dict[str, Any]] = []

    with requests.Session() as session:
        probe = session.get(figshare_url, headers={"Range": "bytes=0-15"}, allow_redirects=True, timeout=30)
        if probe.status_code != 206:
            raise RuntimeError(f"Expected HTTP 206 Partial Content from Figshare, got {probe.status_code}")

        outer_offsets: dict[str, tuple[int, int]] = {}
        with RemoteZip(probe.url) as outer_zf:
            for country in countries:
                member = f"RDD2022/{country}.zip"
                info = outer_zf.getinfo(member)
                if info.compress_type != zipfile.ZIP_STORED:
                    raise RuntimeError(
                        f"Inner archive {member} is compressed (type={info.compress_type}); cannot slice directly."
                    )
                hdr = session.get(
                    probe.url,
                    headers={"Range": f"bytes={info.header_offset}-{info.header_offset + 29}"},
                    timeout=30,
                ).content
                fn_len, ex_len = struct.unpack("<HH", hdr[26:30])
                outer_offsets[country] = (info.header_offset + 30 + fn_len + ex_len, info.file_size)

        for country in countries:
            start_byte, byte_len = outer_offsets[country]
            print(f"\n[{country}] Streaming XML annotations via HTTP Range ({byte_len / 1e6:.1f} MB inner archive)...")
            rslice = RefreshingRemoteSlice(session, figshare_url, start_byte, byte_len)
            buffered = io.BufferedReader(rslice, buffer_size=65536)

            with zipfile.ZipFile(buffered) as zf:
                names = zf.namelist()
                train_img_entries = {Path(n).stem: n for n in names if "/train/images/" in n and n.lower().endswith(".jpg")}
                train_xml_entries = {Path(n).stem: n for n in names if "/train/annotations/xmls/" in n and n.lower().endswith(".xml")}
                test_img_entries = [n for n in names if "/test/images/" in n and n.lower().endswith(".jpg")]

                # Audit ALL ground-truth train XMLs in this country
                xml_blobs = _batch_read_zip_entries(rslice, zf, list(train_xml_entries.values()))

                country_rows: list[dict[str, Any]] = []
                country_damage_counts: Counter[str] = Counter()
                country_other_counts: Counter[str] = Counter()
                train_imgs_without_xml = 0

                for stem, img_entry in sorted(train_img_entries.items()):
                    xml_entry = train_xml_entries.get(stem)
                    if xml_entry is None:
                        train_imgs_without_xml += 1
                        continue
                    parsed = parse_voc_xml_bytes(xml_blobs[xml_entry], valid_classes)
                    country_damage_counts.update(parsed["damage_codes"])
                    country_other_counts.update(parsed["other_codes"])
                    global_damage_counter.update(parsed["damage_codes"])
                    global_other_counter.update(parsed["other_codes"])

                    country_rows.append(
                        {
                            "stem": stem,
                            "img_entry": img_entry,
                            "xml_entry": xml_entry,
                            "xml_bytes": xml_blobs[xml_entry],
                            "country": country,
                            "label": parsed["label"],
                            "label_name": parsed["label_name"],
                            "num_damage_boxes": parsed["num_damage_boxes"],
                            "damage_codes": ";".join(parsed["damage_codes"]),
                        }
                    )

                full_df = pd.DataFrame(country_rows)
                n_damaged_full = int((full_df["label"] == 1).sum())
                n_undamaged_full = int((full_df["label"] == 0).sum())

                # Deterministically sample stratified subset for laptop CPU feasibility
                if max_per_country and len(full_df) > max_per_country:
                    sampled_df, _ = train_test_split(
                        full_df,
                        train_size=max_per_country,
                        stratify=full_df["label"],
                        random_state=seed,
                    )
                    sampled_df = sampled_df.sort_values("stem").reset_index(drop=True)
                else:
                    sampled_df = full_df

                country_img_dir = raw_dir / country / "train" / "images"
                country_xml_dir = raw_dir / country / "train" / "annotations" / "xmls"
                country_img_dir.mkdir(parents=True, exist_ok=True)
                country_xml_dir.mkdir(parents=True, exist_ok=True)

                missing_entries: list[str] = []
                for row in sampled_df.itertuples(index=False):
                    local_img = country_img_dir / f"{row.stem}.jpg"
                    local_xml = country_xml_dir / f"{row.stem}.xml"
                    if not local_xml.exists():
                        local_xml.write_bytes(row.xml_bytes)
                    if not local_img.exists():
                        missing_entries.append(row.img_entry)

                if missing_entries:
                    print(f"[{country}] Downloading {len(missing_entries)} sampled road images via HTTP Range...", flush=True)
                    img_blobs = _batch_read_zip_entries(
                        rslice,
                        zf,
                        missing_entries,
                        max_gap_bytes=512 * 1024,
                        max_batch_bytes=8 * 1024 * 1024,
                    )
                    for entry_name, img_bytes in img_blobs.items():
                        (country_img_dir / f"{Path(entry_name).stem}.jpg").write_bytes(img_bytes)

                for row in sampled_df.itertuples(index=False):
                    rel_img_path = Path("data") / "raw" / country / "train" / "images" / f"{row.stem}.jpg"
                    extracted_records.append(
                        {
                            "image_path": rel_img_path.as_posix(),
                            "label": int(row.label),
                            "label_name": str(row.label_name),
                            "country": str(country),
                            "num_damage_boxes": int(row.num_damage_boxes),
                            "damage_codes": str(row.damage_codes),
                        }
                    )

                country_audits[country] = {
                    "full_train_images": len(train_img_entries),
                    "full_train_xmls": len(train_xml_entries),
                    "train_images_missing_xml": train_imgs_without_xml,
                    "unannotated_competition_test_images_excluded": len(test_img_entries),
                    "full_train_damaged": n_damaged_full,
                    "full_train_undamaged": n_undamaged_full,
                    "sampled_total": len(sampled_df),
                    "sampled_damaged": int((sampled_df["label"] == 1).sum()),
                    "sampled_undamaged": int((sampled_df["label"] == 0).sum()),
                    "damage_code_box_counts_full": dict(sorted(country_damage_counts.items())),
                    "non_target_code_box_counts_full": dict(sorted(country_other_counts.items())),
                }

    return {
        "records_df": pd.DataFrame(extracted_records),
        "country_audits": country_audits,
        "global_damage_code_counts": dict(sorted(global_damage_counter.items())),
        "global_non_target_code_counts": dict(sorted(global_other_counter.items())),
    }


def create_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    min_countries_for_country_split: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Split dataset 70/15/15, either by country (>=3 countries) or stratified random (<3).

    Returns:
        `(train_df, val_df, test_df, split_strategy_description)`
    """
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("Each split ratio (train, val, test) must be strictly positive.")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    unique_countries = sorted(df["country"].unique().tolist()) if "country" in df.columns else ["unknown"]

    if len(unique_countries) >= min_countries_for_country_split:
        # Deterministic assignment: largest ~70% countries to train, remaining split between val & test
        counts = df.groupby("country").size().sort_values(ascending=False)
        ordered = counts.index.tolist()
        val_country = ordered[-2]
        test_country = ordered[-1]
        train_countries = [c for c in ordered if c not in {val_country, test_country}]

        train_df = df[df["country"].isin(train_countries)].reset_index(drop=True)
        val_df = df[df["country"] == val_country].reset_index(drop=True)
        test_df = df[df["country"] == test_country].reset_index(drop=True)
        strategy = (
            f"country_grouped (train={train_countries}, val={[val_country]}, test={[test_country]})"
        )
        return train_df, val_df, test_df, strategy

    # < 3 countries: confirmed decision is stratified 70/15/15 random split with fixed seed.
    # Stratify jointly by country + binary label when sample counts allow so each country
    # and each class is equally represented across train, val, and test.
    if "country" in df.columns and len(unique_countries) > 1:
        joint_key = df["country"].astype(str) + "_" + df["label"].astype(str)
        strat_col = joint_key if joint_key.value_counts().min() >= 4 else df["label"]
    else:
        strat_col = df["label"]

    train_df, temp_df, _, temp_strat = train_test_split(
        df,
        strat_col,
        train_size=train_ratio,
        stratify=strat_col,
        random_state=seed,
    )

    relative_val = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=relative_val,
        stratify=temp_strat,
        random_state=seed,
    )

    strategy = (
        f"stratified_random_70_15_15 (seed={seed}; {len(unique_countries)} countries < "
        f"{min_countries_for_country_split} threshold for country-grouped split)"
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        strategy,
    )


def _print_summary_tables(
    audit_info: dict[str, Any],
    splits: dict[str, pd.DataFrame],
    strategy: str,
) -> None:
    """Print clear viva-ready tables of damage class codes, unannotated counts, and splits."""
    code_descriptions = {
        "D00": "Longitudinal crack",
        "D10": "Transverse crack",
        "D20": "Alligator crack",
        "D40": "Pothole",
    }
    print("\n" + "=" * 74)
    print("RDD2022 PASCAL VOC XML DAMAGE CLASS SUMMARY (FULL COUNTRY ARCHIVES)")
    print("=" * 74)
    print(f"{'Code':<8} {'Description':<24} {'Bounding Boxes':>16}")
    print("-" * 74)
    for code, count in audit_info["global_damage_code_counts"].items():
        desc = code_descriptions.get(code, "Official damage class")
        print(f"{code:<8} {desc:<24} {count:>16,d}")
    if audit_info["global_non_target_code_counts"]:
        for code, count in audit_info["global_non_target_code_counts"].items():
            print(f"{code:<8} {'Non-target (ignored)':<24} {count:>16,d}")
    else:
        print("(Verified: 0 non-standard class codes present in downloaded archives)")

    print("\n" + "=" * 74)
    print("UNANNOTATED / EMPTY-ANNOTATION AUDIT BY COUNTRY")
    print("=" * 74)
    for country, info in audit_info["country_audits"].items():
        print(
            f"- {country}: train_imgs={info['full_train_images']:,}, "
            f"train_xmls={info['full_train_xmls']:,}, "
            f"train_missing_xml={info['train_images_missing_xml']}, "
            f"damaged(>=1 box)={info['full_train_damaged']:,}, "
            f"undamaged(0 boxes in XML)={info['full_train_undamaged']:,}, "
            f"excluded_unlabeled_test_imgs={info['unannotated_competition_test_images_excluded']:,}"
        )

    print("\n" + "=" * 74)
    print(f"FINAL SPLIT CLASS COUNTS ({strategy})")
    print("=" * 74)
    print(f"{'Split':<10} {'Total':>8} {'Undamaged (0)':>16} {'Damaged (1)':>14} {'Damaged %':>12}")
    print("-" * 74)
    for split_name, sdf in splits.items():
        total = len(sdf)
        undam = int((sdf["label"] == 0).sum())
        dam = int((sdf["label"] == 1).sum())
        pct = (100.0 * dam / total) if total else 0.0
        print(f"{split_name:<10} {total:>8,d} {undam:>16,d} {dam:>14,d} {pct:>11.1f}%")
    print("=" * 74 + "\n")


def prepare_data(force: bool = False, sync_volume: bool = True, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run end-to-end RDD2022 data preparation with Volume idempotency checks."""
    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)
    splits_subdir = cfg["databricks"]["volume_subdirs"]["splits"]

    split_files = ["train.csv", "val.csv", "test.csv", "data_summary.json"]
    local_all_exist = all((splits_dir / f).exists() for f in split_files)

    # Check Databricks Volume first before recomputing unnecessarily
    if not force and sync_volume:
        remote_all_exist = all(
            volume_file_exists(f"{splits_subdir}/{f}", cfg=cfg) for f in split_files
        )
        if remote_all_exist and local_all_exist:
            sample_df = pd.read_csv(splits_dir / "train.csv")
            first_img = resolve_path(sample_df.iloc[0]["image_path"])
            if first_img.exists():
                print("Split CSVs and raw images already exist locally and on Databricks Volume. Skipping recomputation.")
                return json.loads((splits_dir / "data_summary.json").read_text(encoding="utf-8"))

    audit_info = download_and_audit_rdd2022_subset(cfg)
    records_df: pd.DataFrame = audit_info["records_df"]

    ratios = cfg["dataset"]["split_ratios"]
    train_df, val_df, test_df, strategy = create_splits(
        records_df,
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["val"]),
        test_ratio=float(ratios["test"]),
        seed=seed,
        min_countries_for_country_split=int(cfg["dataset"]["min_countries_for_country_split"]),
    )

    splits_map = {"train": train_df, "val": val_df, "test": test_df}
    for name, sdf in splits_map.items():
        sdf.to_csv(splits_dir / f"{name}.csv", index=False)

    _print_summary_tables(audit_info, splits_map, strategy)

    summary = {
        "figshare_doi": cfg["dataset"]["figshare_doi"],
        "countries": cfg["dataset"]["countries"],
        "max_images_per_country": cfg["dataset"]["max_images_per_country"],
        "seed": seed,
        "split_strategy": strategy,
        "global_damage_code_counts": audit_info["global_damage_code_counts"],
        "global_non_target_code_counts": audit_info["global_non_target_code_counts"],
        "country_audits": audit_info["country_audits"],
        "splits": {
            name: {
                "total": int(len(sdf)),
                "undamaged": int((sdf["label"] == 0).sum()),
                "damaged": int((sdf["label"] == 1).sum()),
                "damaged_ratio": round(float((sdf["label"] == 1).mean()), 4),
            }
            for name, sdf in splits_map.items()
        },
    }
    summary_path = splits_dir / "data_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if sync_volume:
        for fname in split_files:
            remote_uri = upload_file_to_volume(
                splits_dir / fname,
                f"{splits_subdir}/{fname}",
                overwrite=True,
                cfg=cfg,
            )
            print(f"Uploaded {fname} -> {remote_uri}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RDD2022 binary classification splits.")
    parser.add_argument("--force", action="store_true", help="Recompute splits even if already present.")
    parser.add_argument("--no-volume-sync", action="store_true", help="Skip Databricks Volume upload.")
    args = parser.parse_args()
    prepare_data(force=args.force, sync_volume=not args.no_volume_sync)


if __name__ == "__main__":
    main()

