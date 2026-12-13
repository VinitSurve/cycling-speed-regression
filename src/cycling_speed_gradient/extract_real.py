"""Extract 800 real-world cycling observations from GoldenCheetah OpenData / GCclean."""

from __future__ import annotations

import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from cycling_speed_gradient.config import (
    DATA_CACHE_DIR,
    EXCLUDED_DEFAULT_WEIGHT_KG,
    GCCLEAN_BASE_URL,
    INDOOR_VIRTUAL_SPORT_REGEX,
    MAX_ALT_RESIDUAL_STD_M,
    MAX_AVERAGE_SPEED_KMH,
    MAX_OLS_NET_GRAD_DIFF_PCT,
    MAX_RIDER_WEIGHT_KG,
    MAX_ROAD_GRADIENT_PCT,
    MAX_SEGMENT_DIST_M,
    MAX_SEGMENT_DURATION_S,
    MAX_STEP_ALT_M,
    MAX_STEP_SPEED_MS,
    MIN_AVERAGE_SPEED_KMH,
    MIN_RIDER_WEIGHT_KG,
    MIN_RIDE_ALT_PTP_M,
    MIN_RIDE_MEASURED_S,
    MIN_ROAD_GRADIENT_PCT,
    MIN_SEGMENT_DIST_M,
    MIN_SEGMENT_DURATION_S,
    MIN_STEP_DIST_M,
    OPENDATA_TEST_BASE_URL,
    OSF_DOI,
    REAL_DATA_SOURCE_NAME,
    REAL_RAW_CSV,
    REAL_SAMPLING_SEED,
    REAL_WEIGHT_PROVENANCE_LABEL,
    SOURCE_LICENSE,
    TARGET_REAL_COUNT,
)

TIMESERIES_COLS = [
    "athlete_id",
    "activity_id",
    "year",
    "time_s",
    "distance_m",
    "altitude_m",
    "is_gap",
    "is_live",
]


def _athlete_rng(athlete_id: str, seed: int = REAL_SAMPLING_SEED) -> np.random.Generator:
    """Return a deterministic per-athlete RNG independent of thread scheduling."""
    digest = hashlib.sha256(f"{seed}:{athlete_id}".encode("utf-8")).digest()
    int_seed = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(int_seed)


def _download_if_missing(url: str, dest: Path) -> Path:
    """Download a metadata file to cache if not already present."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    tmp_path.replace(dest)
    return dest


def load_metadata_tables(cache_dir: Path = DATA_CACHE_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ensure GCclean metadata Parquet files exist locally and load them."""
    gcclean_dir = cache_dir / "gcclean"
    files = {
        "athletes": ("data/athletes/athletes.parquet", gcclean_dir / "athletes.parquet"),
        "athlete_years": ("data/athlete_years/athlete_years.parquet", gcclean_dir / "athlete_years.parquet"),
        "activities": ("data/activities/activities.parquet", gcclean_dir / "activities.parquet"),
        "manifest": ("data/manifest/manifest.parquet", gcclean_dir / "manifest.parquet"),
    }
    for rel_url, path in files.values():
        _download_if_missing(f"{GCCLEAN_BASE_URL}/{rel_url}", path)

    return (
        pd.read_parquet(files["athletes"][1]),
        pd.read_parquet(files["athlete_years"][1]),
        pd.read_parquet(files["activities"][1]),
        pd.read_parquet(files["manifest"][1]),
    )


def _fetch_opendata_weights_part(part_idx: int, candidate_aids: set[str]) -> pd.DataFrame:
    """Stream athlete_id, activity_id, athlete_weight from one opendata-test activities file."""
    url = f"{OPENDATA_TEST_BASE_URL}/data/activities/part-{part_idx:05d}.parquet"
    fs = fsspec.filesystem("https")
    chunks: list[pd.DataFrame] = []
    with fs.open(url, "rb", block_size=64 * 1024, cache_type="bytes") as fh:
        pf = pq.ParquetFile(fh)
        for rg_idx in range(pf.num_row_groups):
            df = pf.read_row_group(
                rg_idx, columns=["athlete_id", "activity_id", "athlete_weight"]
            ).to_pandas()
            sub = df[df["athlete_id"].isin(candidate_aids)]
            if not sub.empty:
                chunks.append(sub)
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def load_or_fetch_ride_weights(
    candidate_rides: pd.DataFrame, cache_dir: Path = DATA_CACHE_DIR
) -> pd.DataFrame:
    """Load or fetch non-default ride-level athlete_weight metadata from GoldenCheetah/opendata-test."""
    weights_path = cache_dir / "opendata_ride_weights.parquet"
    if not weights_path.exists():
        candidate_aids = set(candidate_rides["athlete_id"].unique())
        with ThreadPoolExecutor(max_workers=6) as pool:
            parts = list(
                pool.map(
                    lambda idx: _fetch_opendata_weights_part(idx, candidate_aids),
                    range(9),
                )
            )
        raw_weights = pd.concat(parts, ignore_index=True)
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        raw_weights.to_parquet(weights_path, index=False)

    wdf = pd.read_parquet(weights_path)
    valid_w = wdf[
        wdf["athlete_weight"].notna()
        & (wdf["athlete_weight"] >= MIN_RIDER_WEIGHT_KG)
        & (wdf["athlete_weight"] <= MAX_RIDER_WEIGHT_KG)
        & (wdf["athlete_weight"] != EXCLUDED_DEFAULT_WEIGHT_KG)
    ].copy()
    return valid_w.drop_duplicates(subset=["athlete_id", "activity_id"])


def build_candidate_pool(cache_dir: Path = DATA_CACHE_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter GCclean rides for outdoor GPS cycling with non-default ride-level athlete_weight."""
    _, athlete_years, activities, manifest = load_metadata_tables(cache_dir)

    outdoor_flags = (
        activities["data_flags"].str.contains("G", na=False)
        & activities["data_flags"].str.contains("A", na=False)
        & activities["data_flags"].str.contains("D", na=False)
        & activities["data_flags"].str.contains("S", na=False)
        & ~activities["data_flags"].str.contains("R", na=False)
    )
    indoor_sport = activities["sport"].str.contains(
        INDOOR_VIRTUAL_SPORT_REGEX, case=False, regex=True, na=False
    )
    outdoor = activities[
        outdoor_flags & ~indoor_sport & (activities["active_measured_s"] >= MIN_RIDE_MEASURED_S)
    ].copy()

    ay_valid = athlete_years[
        (athlete_years["median_body_mass_kg"] >= MIN_RIDER_WEIGHT_KG)
        & (athlete_years["median_body_mass_kg"] <= MAX_RIDER_WEIGHT_KG)
        & (athlete_years["median_body_mass_kg"] != EXCLUDED_DEFAULT_WEIGHT_KG)
    ]
    cand = outdoor.merge(
        ay_valid[["athlete_id", "year", "median_body_mass_kg"]],
        on=["athlete_id", "year"],
        how="inner",
    )

    ride_weights = load_or_fetch_ride_weights(cand, cache_dir=cache_dir)
    cand = cand.merge(ride_weights, on=["athlete_id", "activity_id"], how="inner")
    cand = cand.merge(
        manifest[["athlete_id", "part_file", "gcod_zip_sha256"]],
        on="athlete_id",
        how="inner",
    )
    return cand, manifest


def extract_steady_segments_from_ride(ride_df: pd.DataFrame) -> list[dict[str, float]]:
    """Extract non-overlapping ~1 km steady-gradient segments from a single 1 Hz ride."""
    if len(ride_df) < 120:
        return []
    g = ride_df.sort_values("time_s")
    alt_vals = g["altitude_m"].dropna()
    if len(alt_vals) < 120 or float(alt_vals.max() - alt_vals.min()) < MIN_RIDE_ALT_PTP_M:
        return []

    dt = g["time_s"].diff()
    dd = g["distance_m"].diff()
    da = g["altitude_m"].diff()
    valid = (
        (g["is_gap"] == 0)
        & (g["is_live"] == 1)
        & g["distance_m"].notna()
        & g["altitude_m"].notna()
    )
    contig = (
        valid
        & (dt == 1.0)
        & (dd >= MIN_STEP_DIST_M)
        & (dd <= MAX_STEP_SPEED_MS)
        & (da.abs() <= MAX_STEP_ALT_M)
    )
    block_ids = (~contig).cumsum()

    segments: list[dict[str, float]] = []
    for _, blk in g[contig].groupby(block_ids[contig]):
        if len(blk) < 60:
            continue
        d0 = blk["distance_m"].to_numpy(dtype=np.float64)
        t0 = blk["time_s"].to_numpy(dtype=np.float64)
        a0 = blk["altitude_m"].to_numpy(dtype=np.float64)
        if d0[-1] - d0[0] < MIN_SEGMENT_DIST_M:
            continue

        idx = 0
        n_pts = len(blk)
        while idx < n_pts - 45:
            end_idx = int(np.searchsorted(d0, d0[idx] + MIN_SEGMENT_DIST_M))
            if end_idx >= n_pts:
                break
            seg_dist = float(d0[end_idx] - d0[idx])
            seg_dur = float(t0[end_idx] - t0[idx])
            if (
                MIN_SEGMENT_DURATION_S <= seg_dur <= MAX_SEGMENT_DURATION_S
                and MIN_SEGMENT_DIST_M <= seg_dist <= MAX_SEGMENT_DIST_M
            ):
                x = d0[idx : end_idx + 1] - d0[idx]
                y = a0[idx : end_idx + 1] - a0[idx]
                slope, intercept = np.polyfit(x, y, 1)
                resid_std = float(np.std(y - (slope * x + intercept)))
                ols_grad = float(slope * 100.0)
                elev_change = float(a0[end_idx] - a0[idx])
                net_grad = (elev_change / seg_dist) * 100.0
                avg_speed = (seg_dist / seg_dur) * 3.6

                if (
                    resid_std <= MAX_ALT_RESIDUAL_STD_M
                    and abs(ols_grad - net_grad) <= MAX_OLS_NET_GRAD_DIFF_PCT
                    and MIN_ROAD_GRADIENT_PCT <= ols_grad <= MAX_ROAD_GRADIENT_PCT
                    and MIN_AVERAGE_SPEED_KMH <= avg_speed <= MAX_AVERAGE_SPEED_KMH
                ):
                    segments.append(
                        {
                            "road_gradient": round(ols_grad, 4),
                            "average_speed": round(avg_speed, 4),
                            "segment_distance_m": round(seg_dist, 2),
                            "segment_duration_s": round(seg_dur, 1),
                            "elevation_change_m": round(elev_change, 2),
                            "gradient_residual_std_m": round(resid_std, 4),
                        }
                    )
            idx = end_idx
    return segments


def _process_part_file(
    part_file: str,
    target_athletes: list[str],
    cand_df: pd.DataFrame,
    local_override: Path | None = None,
) -> list[dict[str, Any]]:
    """Stream needed row groups from one GCclean timeseries part file for target athletes."""
    sub_cand = cand_df[cand_df["athlete_id"].isin(target_athletes)]
    ride_lookup = {
        (row.athlete_id, row.activity_id): row
        for row in sub_cand.itertuples(index=False)
    }
    valid_ride_keys = set(ride_lookup.keys())

    fs = fsspec.filesystem("https")
    url = f"{GCCLEAN_BASE_URL}/data/timeseries/{part_file}"

    def _open_pq():
        if local_override is not None and local_override.exists():
            return open(local_override, "rb")
        return fs.open(url, "rb", block_size=64 * 1024, cache_type="bytes")

    for attempt in range(3):
        try:
            return _process_part_file_once(
                target_athletes=target_athletes,
                ride_lookup=ride_lookup,
                valid_ride_keys=valid_ride_keys,
                open_pq_fn=_open_pq,
            )
        except Exception as exc:
            if attempt == 2:
                raise
            print(f"[extract_real] retrying {part_file} after error: {exc}")
            time.sleep(2 ** attempt)
    return []


def _process_part_file_once(
    target_athletes: list[str],
    ride_lookup: dict[tuple[str, str], Any],
    valid_ride_keys: set[tuple[str, str]],
    open_pq_fn: Any,
) -> list[dict[str, Any]]:
    """Open one Parquet part file once and extract up to 1 segment per target athlete."""
    results: list[dict[str, Any]] = []
    with open_pq_fn() as fh:
        pf = pq.ParquetFile(fh)
        col_idx = pf.schema.names.index("athlete_id")

        # Map each target athlete to matching row groups via Parquet min/max stats
        athlete_rgs: dict[str, list[int]] = {aid: [] for aid in target_athletes}
        for rg_i in range(pf.num_row_groups):
            st = pf.metadata.row_group(rg_i).column(col_idx).statistics
            amin = st.min.decode("utf-8") if isinstance(st.min, bytes) else str(st.min)
            amax = st.max.decode("utf-8") if isinstance(st.max, bytes) else str(st.max)
            for aid in target_athletes:
                if amin <= aid <= amax:
                    athlete_rgs[aid].append(rg_i)

        # Deterministic selection of up to 3 row groups per athlete
        rg_to_athletes: dict[int, list[str]] = {}
        athlete_rg_order: dict[str, list[int]] = {}
        for aid in target_athletes:
            rgs = athlete_rgs[aid]
            if not rgs:
                continue
            rng = _athlete_rng(aid)
            perm = rng.permutation(len(rgs))
            ordered = [rgs[int(k)] for k in perm[:3]]
            athlete_rg_order[aid] = ordered
            for rg_i in ordered:
                rg_to_athletes.setdefault(rg_i, []).append(aid)

        # Cache decoded row groups only until all assigned athletes finish
        attempted: set[str] = set()
        rg_cache: dict[int, pd.DataFrame] = {}

        def _get_rg(rg_i: int) -> pd.DataFrame:
            if rg_i not in rg_cache:
                rg_cache[rg_i] = pf.read_row_group(rg_i, columns=TIMESERIES_COLS).to_pandas()
            return rg_cache[rg_i]

        for aid in target_athletes:
            if aid in attempted or aid not in athlete_rg_order:
                attempted.add(aid)
                continue
            rng = _athlete_rng(aid)
            for rg_i in athlete_rg_order[aid]:
                df_rg = _get_rg(rg_i)
                df_ath = df_rg[df_rg["athlete_id"] == aid]
                if df_ath.empty:
                    continue
                act_ids = [
                    act_id
                    for act_id in df_ath["activity_id"].unique()
                    if (aid, act_id) in valid_ride_keys
                ]
                if not act_ids:
                    continue
                ride_order = [act_ids[int(k)] for k in rng.permutation(len(act_ids))]
                found_seg = False
                for act_id in ride_order:
                    ride_df = df_ath[df_ath["activity_id"] == act_id]
                    segs = extract_steady_segments_from_ride(ride_df)
                    if segs:
                        chosen = segs[int(rng.integers(0, len(segs)))]
                        meta = ride_lookup[(aid, act_id)]
                        sport_clean = (
                            meta.sport.strip() if isinstance(meta.sport, str) and meta.sport.strip() else "Unspecified"
                        )
                        sport_clean = re.sub(r"\s+", " ", sport_clean)
                        results.append(
                            {
                                "road_gradient": chosen["road_gradient"],
                                "rider_weight": round(float(meta.athlete_weight), 4),
                                "average_speed": chosen["average_speed"],
                                "data_source": REAL_DATA_SOURCE_NAME,
                                "data_type": "real",
                                "source_reference": (
                                    f"osf:{OSF_DOI}|athlete:{aid}|activity:{act_id}"
                                    f"|zip_sha256:{meta.gcod_zip_sha256[:12]}"
                                ),
                                "athlete_id": aid,
                                "activity_id": act_id,
                                "sport": sport_clean,
                                "segment_distance_m": chosen["segment_distance_m"],
                                "segment_duration_s": chosen["segment_duration_s"],
                                "elevation_change_m": chosen["elevation_change_m"],
                                "gradient_residual_std_m": chosen["gradient_residual_std_m"],
                                "ride_athlete_weight_source": REAL_WEIGHT_PROVENANCE_LABEL,
                                "license": SOURCE_LICENSE,
                                "osf_sha256": meta.gcod_zip_sha256,
                            }
                        )
                        found_seg = True
                        break
                if found_seg:
                    break

            attempted.add(aid)
            for rg_i in list(rg_cache.keys()):
                if all(a in attempted for a in rg_to_athletes.get(rg_i, [])):
                    del rg_cache[rg_i]

    return results


def extract_real_dataset(
    target_count: int = TARGET_REAL_COUNT,
    candidate_pool_size: int = 980,
    max_workers: int = 8,
    cache_dir: Path = DATA_CACHE_DIR,
    output_path: Path = REAL_RAW_CSV,
) -> pd.DataFrame:
    """Extract exactly `target_count` real observations from distinct athletes."""
    cand_df, _ = build_candidate_pool(cache_dir=cache_dir)
    unique_athletes = sorted(cand_df["athlete_id"].unique())
    rng = np.random.default_rng(REAL_SAMPLING_SEED)
    perm_idx = rng.permutation(len(unique_athletes))
    ordered_athletes = [unique_athletes[int(i)] for i in perm_idx]

    # Select candidate pool across all part files
    pool_athletes = ordered_athletes[:candidate_pool_size]
    ath_to_part = (
        cand_df[["athlete_id", "part_file"]]
        .drop_duplicates("athlete_id")
        .set_index("athlete_id")["part_file"]
        .to_dict()
    )

    part_to_athletes: dict[str, list[str]] = {}
    for aid in pool_athletes:
        pf_name = ath_to_part[aid]
        part_to_athletes.setdefault(pf_name, []).append(aid)

    local_p0 = cache_dir / "gcclean" / "part-00000.parquet"
    collected: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _process_part_file,
                pf_name,
                aids,
                cand_df,
                local_p0 if pf_name == "part-00000.parquet" else None,
            ): pf_name
            for pf_name, aids in sorted(part_to_athletes.items())
        }
        for fut in as_completed(futures):
            pf_name = futures[fut]
            rows = fut.result()
            collected.extend(rows)
            print(f"[extract_real] {pf_name}: +{len(rows)} athletes (total={len(collected)})")

    if len(collected) < target_count:
        raise RuntimeError(
            f"Only extracted {len(collected)} distinct real athletes; needed {target_count}."
        )

    # Order deterministically by shuffled athlete priority and keep exact target_count
    rank = {aid: i for i, aid in enumerate(pool_athletes)}
    collected.sort(key=lambda r: rank[r["athlete_id"]])
    selected = collected[:target_count]

    df_out = pd.DataFrame(selected)
    df_out.insert(
        0,
        "observation_id",
        [f"OBS_{i:04d}" for i in range(1, len(df_out) + 1)],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_path, index=False)
    print(f"[extract_real] Saved {len(df_out)} real observations to {output_path}")
    return df_out


if __name__ == "__main__":
    extract_real_dataset()
