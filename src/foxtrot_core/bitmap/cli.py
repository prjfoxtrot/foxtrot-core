"""
foxtrot_core.bitmap.cli
=======================

Production-ready **Typer** CLI for the Bitmap phase:
mapping offsets → features → clustering → plotting.

Heavy/optional stacks (NumPy, Pandas, Matplotlib, Seaborn, etc.) are
imported **lazily** within commands to keep `--help` fast.

Commands
--------
version
    Show installed ``foxtrot-core`` version (for the Bitmap subpackage).
info
    Print environment info (e.g., RAPIDS availability) and known mappers.
mappings
    List available offset→(x, y) mapping names.
features
    Build a features DataFrame from offsets (+ optional masks).
eval
    Evaluate **one** configuration for **one** frame size.
sweep
    Sweep a small parameter grid and save a metrics table.
plot-metrics
    Plot metrics from a saved Parquet/CSV table.
plot-clusters
    Plot clustered points from a saved CSV file.
hash
    Compute a deterministic data hash for offsets + masks.

Examples
--------
Build features and save to Parquet::

    python -m foxtrot_core bitmap features offsets.off -L 128 -m row_major -o features.parquet

Evaluate a configuration using DBSCAN::

    python -m foxtrot_core bitmap eval offsets.off -L 128 -m row_major -a dbscan --eps 4.0 --min-samples 6
"""
from __future__ import annotations

# std-lib imports
import itertools
import json
from pathlib import Path
from typing import List, Optional

# third-party imports
import typer

app = typer.Typer(
    help="Bitmap CLI — mapping ⇢ features ⇢ clustering ⇢ plots",
    no_args_is_help=True,
)

# ───────────────────────────────── helpers ───────────────────────────────── #


def _read_ints(path: Path) -> list[int]:
    """Read integers from a text file (whitespace- and comma-separated).

    Parameters
    ----------
    path
        Path to a ``.off``/text file with integer offsets.

    Returns
    -------
    list of int
        Parsed integer values in file order.
    """
    vals: list[int] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        for tok in raw.replace(",", " ").split():
            vals.append(int(tok))
    return vals


def _parse_masks(items: list[str]) -> list[dict[str, object]]:
    """Parse ``--mask`` specifications of the form ``desc=path/to/file``."""
    out: list[dict[str, object]] = []
    for spec in items:
        if "=" not in spec:
            raise typer.BadParameter("Mask must look like 'desc=path/to/file'")
        desc, fp = spec.split("=", 1)
        offs = set(_read_ints(Path(fp)))
        out.append({"description": desc, "offsets": offs})
    return out


def _list_mappers() -> list[str]:
    """Return known mapping names (falling back to a small default set)."""
    # Import lazily to keep --help light
    import foxtrot_core.bitmap.mapping as _mapping_mod  # type: ignore

    try:
        names = sorted(_mapping_mod._MAPPERS.keys())  # type: ignore[attr-defined]
    except Exception:
        names = ["row_major", "column_major", "square_snake"]
    return names


# ───────────────────────────────── commands ──────────────────────────────── #


@app.command("version", help="Show Bitmap module version")
def version() -> None:
    """Print the installed version for troubleshooting purposes."""
    import importlib.metadata as _meta  # lazy

    try:
        ver = _meta.version("foxtrot-core")
    except _meta.PackageNotFoundError:
        ver = "0.0.0+local"
    typer.echo(f"foxtrot-core (bitmap) {ver}")


@app.command("info", help="Show environment info (GPU support, mappers)")
def info() -> None:
    """Display RAPIDS availability and known mapping implementations."""
    from foxtrot_core.bitmap.config import RAPIDS_AVAILABLE  # lazy

    typer.echo(f"RAPIDS available: {RAPIDS_AVAILABLE}")
    typer.echo("Mappings: " + ", ".join(_list_mappers()))


@app.command("mappings", help="List available mapping names")
def mappings() -> None:
    """List only the mapping names (one per line)."""
    for name in _list_mappers():
        typer.echo(name)


@app.command("features", help="Offsets → features DataFrame (CSV/Parquet)")
def features_cmd(
    offsets: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    frame_size: int = typer.Option(..., "--frame-size", "-L", help="Frame size L"),
    mapping: str = typer.Option("row_major", "--mapping", "-m", help="Mapping name"),
    mask: List[str] = typer.Option([], "--mask", "-M", help="Repeat: 'desc=path'"),
    scale: bool = typer.Option(False, help="Standardize numeric columns"),
    pca: bool = typer.Option(False, help="Apply PCA to numeric features"),
    n_components: int = typer.Option(2, help="Components for PCA (if enabled)"),
    out: Path = typer.Option(..., "--out", "-o", help="*.csv or *.parquet"),
) -> None:
    """Compute features from offsets and persist to CSV/Parquet."""
    from foxtrot_core.bitmap.features import calculate_features  # lazy

    offs = _read_ints(offsets)
    ff_data = _parse_masks(mask) if mask else None
    df = calculate_features(
        offs,
        frame_size,
        feature_files_data=ff_data,
        preprocess={"scale": scale, "pca": pca, "n_components": n_components},
        mapping=mapping,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        df.to_csv(out, index=False)
    else:
        df.to_parquet(out, index=False)
    typer.secho(f"✅ wrote {out}", fg=typer.colors.GREEN)


@app.command("eval", help="Evaluate ONE config or do a small sweep")
def eval_cmd(
    offsets: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    frame_size: Optional[int] = typer.Option(
        None,
        "--frame-size",
        "-L",
        help="Frame size L (required unless --frames-list is used)",
    ),
    mapping: str = typer.Option("row_major", "--mapping", "-m"),
    algorithm: str = typer.Option(..., "--algo", "-a", help="kmeans | dbscan"),
    # KMeans (single or list)
    k: int = typer.Option(0, "--k", help="K for KMeans (algo=kmeans)"),
    k_list: Optional[str] = typer.Option(
        None, "--k-list", help="Comma-list of K values (enables sweep)"
    ),
    # DBSCAN (single or list)
    eps: float = typer.Option(0.0, "--eps", help="eps (algo=dbscan)"),
    eps_list: Optional[str] = typer.Option(
        None, "--eps-list", help="Comma-list of eps values (enables sweep)"
    ),
    min_samples: int = typer.Option(5, "--min-samples", help="min_samples (dbscan)"),
    min_samples_list: Optional[str] = typer.Option(
        None, "--min-samples-list", help="Comma-list of min_samples (enables sweep)"
    ),
    # Frames (single or list)
    frames_list: Optional[str] = typer.Option(
        None,
        "--frames-list",
        help="Comma-list of frame sizes L (overrides --frame-size)",
    ),
    # common
    metrics: Optional[str] = typer.Option(
        None, "--metrics", help="Comma-list or '*' for all"
    ),
    keep_clustering_data: bool = typer.Option(
        False,
        "--keep-clustering-data",
        help="Include 'df'/'clustered_df' in results (RAM heavy)",
    ),
    cluster_csv: Optional[Path] = typer.Option(
        None, "--cluster-csv", help="Save clustered points to CSV (single eval only)"
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Save metrics table (Parquet/CSV)"
    ),
    workers: Optional[int] = typer.Option(
        None, "--workers", "-j", help="Threads for sweep-via-eval"
    ),
) -> None:
    """Run a single evaluation *or* a small sweep (feature reuse per frame size)."""
    import pandas as pd  # lazy
    from foxtrot_core.bitmap.features import calculate_features  # lazy
    from foxtrot_core.bitmap.evaluation import evaluate_config  # lazy
    from foxtrot_core.bitmap.pipeline import ClusteringPipeline  # lazy

    # --- helpers -----------------------------------------------------------
    def _csv_ints(s: Optional[str]) -> list[int]:
        return [int(x) for x in (s or "").split(",") if x.strip()]

    def _csv_floats(s: Optional[str]) -> list[float]:
        return [float(x) for x in (s or "").split(",") if x.strip()]

    def _materialize_heavy_row(row: dict, out_path: Path) -> dict:
        """Write 'df' / 'clustered_df' sidecars and replace with relative paths."""
        assets = out_path.parent / (out_path.stem + ".assets")
        assets.mkdir(parents=True, exist_ok=True)
        if isinstance(row.get("df"), pd.DataFrame):
            fp = assets / "row0_df.parquet"
            row["df"].to_parquet(fp, index=False)
            row["df"] = str(fp.relative_to(out_path.parent))
        if isinstance(row.get("clustered_df"), pd.DataFrame):
            fp = assets / "row0_clustered_df.parquet"
            row["clustered_df"].to_parquet(fp, index=False)
            row["clustered_df"] = str(fp.relative_to(out_path.parent))
        return row

    def _materialize_heavy_table(df_tbl: pd.DataFrame, out_path: Path) -> pd.DataFrame:
        """Write per-row sidecars and replace cells with relative paths."""
        heavy_cols = [c for c in ("df", "clustered_df") if c in df_tbl.columns]
        if not heavy_cols:
            return df_tbl
        assets = out_path.parent / (out_path.stem + ".assets")
        assets.mkdir(parents=True, exist_ok=True)

        out_df = df_tbl.copy()
        for i, row in out_df.iterrows():
            for col in heavy_cols:
                obj = row[col]
                if isinstance(obj, pd.DataFrame):
                    fp = assets / f"row{i}_{col}.parquet"
                    obj.to_parquet(fp, index=False)
                    out_df.at[i, col] = str(fp.relative_to(out_path.parent))
                else:
                    out_df.at[i, col] = None
        return out_df

    # --- load offsets & basic params --------------------------------------
    offs = _read_ints(offsets)
    algo = algorithm.lower().strip()
    enabled_metrics = (
        None
        if (metrics or "").strip() == "*"
        else ([p.strip() for p in (metrics or "").split(",")] if metrics else None)
    )

    # --- frames: require -L or --frames-list -------------------------------
    frames = (
        _csv_ints(frames_list)
        if frames_list
        else ([frame_size] if frame_size is not None else [])
    )
    if not frames:
        raise typer.BadParameter(
            "Provide either --frame-size/-L or --frames-list (comma-separated)."
        )

    # --- collect values / detect mini-sweep --------------------------------
    k_vals = [int(k)] if (algo == "kmeans" and k > 0) else []
    if k_list:
        k_vals = _csv_ints(k_list)

    eps_vals = [float(eps)] if (algo == "dbscan" and eps > 0) else []
    if eps_list:
        eps_vals = _csv_floats(eps_list)

    ms_vals = [int(min_samples)] if (algo == "dbscan" and min_samples > 0) else []
    if min_samples_list:
        ms_vals = _csv_ints(min_samples_list)

    is_sweep = (len(frames) > 1) or (
        (algo == "kmeans" and len(k_vals) > 1)
        or (algo == "dbscan" and (len(eps_vals) > 1 or len(ms_vals) > 1))
    )

    # --- SINGLE EVAL PATH --------------------------------------------------
    if not is_sweep:
        # Sanity checks for single run
        if algo == "kmeans":
            if not k_vals:
                if k <= 0:
                    raise typer.BadParameter("--k must be > 0 for kmeans")
                k_vals = [k]
        elif algo == "dbscan":
            if not eps_vals:
                if eps <= 0:
                    raise typer.BadParameter("--eps must be > 0 for dbscan")
                eps_vals = [eps]
            if not ms_vals:
                ms_vals = [min_samples]
        else:
            raise typer.BadParameter("Unsupported --algo (use 'kmeans' or 'dbscan')")

        # Build features and run once
        L = frames[0]
        df_feats = calculate_features(offs, L, mapping=mapping)

        cfg: dict = {
            "algorithm": algo,
            "return_clustered_df": keep_clustering_data,
            "enabled_metrics": enabled_metrics,
        }
        if algo == "kmeans":
            cfg["n_clusters"] = k_vals[0]
        else:
            cfg.update({"eps": eps_vals[0], "min_samples": ms_vals[0]})

        res = evaluate_config(cfg, df_feats)
        res.update({"frame_size": L, "mapping": mapping, "algorithm": algo})
        typer.echo(json.dumps(res, default=lambda o: "<ndarray>", indent=2))

        # Optional artifacts
        if keep_clustering_data and cluster_csv and "clustered_df" in res:
            pd.DataFrame(res["clustered_df"]).to_csv(cluster_csv, index=False)
            typer.secho(f"💾 clusters → {cluster_csv}", fg=typer.colors.GREEN)

        # Persist metrics table (single-row)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            row = {
                **cfg,
                **res,
                "frame_size": L,
                "mapping": mapping,
                "algorithm": algo,
            }
            if keep_clustering_data:
                row = _materialize_heavy_row(row, out)

            rec = pd.DataFrame([row])
            if out.suffix.lower() == ".csv":
                rec.to_csv(out, index=False)
            else:
                rec.to_parquet(out, index=False)
            typer.secho(f"💾 metrics → {out}", fg=typer.colors.GREEN)
        return

    # --- SWEEP VIA EVAL PATH ----------------------------------------------
    # Build a small param grid (reusing features per frame size)
    param_grid: list[dict] = []
    if algo == "kmeans":
        if not k_vals:
            raise typer.BadParameter(
                "Provide --k (single) or --k-list for kmeans sweep"
            )
        for L in frames:
            for kval in k_vals:
                param_grid.append(
                    {
                        "algorithm": "kmeans",
                        "n_clusters": kval,
                        "frame_size": L,
                        "mapping": mapping,
                        "enabled_metrics": enabled_metrics,
                    }
                )
    elif algo == "dbscan":
        if not eps_vals:
            raise typer.BadParameter(
                "Provide --eps (single) or --eps-list for dbscan sweep"
            )
        if not ms_vals:
            ms_vals = [min_samples] if min_samples > 0 else [4, 6, 8]
        for L in frames:
            for e in eps_vals:
                for m in ms_vals:
                    param_grid.append(
                        {
                            "algorithm": "dbscan",
                            "eps": e,
                            "min_samples": m,
                            "frame_size": L,
                            "mapping": mapping,
                            "enabled_metrics": enabled_metrics,
                        }
                    )
    else:
        raise typer.BadParameter("Unsupported --algo (use 'kmeans' or 'dbscan')")

    def build_features(L: int) -> pd.DataFrame:
        return calculate_features(offs, L, mapping=mapping)

    def run_once(cfg: dict, features_df: pd.DataFrame) -> dict:
        extra = {"return_clustered_df": keep_clustering_data}
        return evaluate_config(cfg | extra, features_df)

    df = ClusteringPipeline(param_grid, build_features, run_once, workers=workers).run()

    # Print JSON array for CLI UX (heavy columns show as placeholder strings)
    typer.echo(
        json.dumps(
            df.to_dict(orient="records"), default=lambda o: "<ndarray>", indent=2
        )
    )

    # Persist table if requested
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        if keep_clustering_data:
            df_to_save = _materialize_heavy_table(df, out)
        else:
            df_to_save = df.drop(columns=["df", "clustered_df"], errors="ignore")

        if out.suffix.lower() == ".csv":
            df_to_save.to_csv(out, index=False)
        else:
            df_to_save.to_parquet(out, index=False)
        typer.secho(f"✅ wrote {out}", fg=typer.colors.GREEN)


@app.command("sweep", help="Sweep a small grid and save metrics (Parquet)")
def sweep_cmd(
    offsets: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    frames: str = typer.Option(
        ..., "--frames", "-L", help="Comma-list of L (e.g. 64,128)"
    ),
    mapping: str = typer.Option("row_major", "--mapping", "-m"),
    algo: str = typer.Option(..., "--algo", "-a", help="kmeans | dbscan"),
    # KMeans grid
    k_list: str = typer.Option("", "--k", help="Comma-list of K (kmeans)"),
    # DBSCAN grid
    eps_list: str = typer.Option("", "--eps", help="Comma-list of eps (dbscan)"),
    min_samples_list: str = typer.Option(
        "", "--min-samples", help="Comma-list of min_samples (dbscan)"
    ),
    metrics: Optional[str] = typer.Option(
        None, "--metrics", help="Comma-list or '*' for all"
    ),
    workers: Optional[int] = typer.Option(
        None, "--workers", "-j", help="Thread workers"
    ),
    out: Path = typer.Option(..., "--out", "-o", help="Output Parquet/CSV"),
    keep_clustering_data: bool = typer.Option(
        False,
        "--keep-clustering-data",
        help="Store 'df' and 'clustered_df' for each config (RAM heavy)",
    ),
    save_full: bool = typer.Option(
        False,
        "--save-full",
        help="Write heavy columns too (persist df/clustered_df as sidecars)",
    ),
) -> None:
    """Evaluate a parameter grid and save metric rows as a table."""
    import pandas as pd  # lazy
    from foxtrot_core.bitmap.features import calculate_features  # lazy
    from foxtrot_core.bitmap.evaluation import evaluate_config  # lazy
    from foxtrot_core.bitmap.pipeline import ClusteringPipeline  # lazy

    offs = _read_ints(offsets)
    frames_i = [int(x) for x in frames.split(",") if x]
    algo = algo.lower().strip()

    enabled_metrics = (
        None
        if (metrics or "").strip() == "*"
        else ([p.strip() for p in (metrics or "").split(",")] if metrics else None)
    )

    def build_features(L: int) -> pd.DataFrame:
        return calculate_features(offs, L, mapping=mapping)

    param_grid: list[dict] = []
    if algo == "kmeans":
        ks = [int(x) for x in k_list.split(",") if x] or [2, 3, 4, 5]
        for L, k in itertools.product(frames_i, ks):
            param_grid.append(
                {
                    "algorithm": "kmeans",
                    "n_clusters": k,
                    "frame_size": L,
                    "mapping": mapping,
                    "enabled_metrics": enabled_metrics,
                }
            )
    elif algo == "dbscan":
        eps_vals = [float(x) for x in eps_list.split(",") if x] or [2.0, 4.0, 6.0]
        ms_vals = [int(x) for x in min_samples_list.split(",") if x] or [4, 6, 8]
        for L, e, m in itertools.product(frames_i, eps_vals, ms_vals):
            param_grid.append(
                {
                    "algorithm": "dbscan",
                    "eps": e,
                    "min_samples": m,
                    "frame_size": L,
                    "mapping": mapping,
                    "enabled_metrics": enabled_metrics,
                }
            )
    else:
        raise typer.BadParameter("Unsupported --algo (use 'kmeans' or 'dbscan')")

    def run_once(cfg: dict, features_df: pd.DataFrame) -> dict:
        cfg_local = dict(cfg)
        if keep_clustering_data:
            cfg_local["return_clustered_df"] = True
        return evaluate_config(cfg_local, features_df)

    df = ClusteringPipeline(param_grid, build_features, run_once, workers=workers).run()

    # ── Helper to persist heavy columns as sidecars (if requested)
    def _materialize_heavy(df_tbl: pd.DataFrame, out_path: Path) -> pd.DataFrame:
        heavy_cols = [c for c in ("df", "clustered_df") if c in df_tbl.columns]
        if not heavy_cols:
            return df_tbl
        assets = out_path.parent / (out_path.stem + ".assets")
        assets.mkdir(parents=True, exist_ok=True)

        df_tbl = df_tbl.copy()
        for i, row in df_tbl.iterrows():
            for col in heavy_cols:
                obj = row[col]
                if isinstance(obj, pd.DataFrame):
                    fp = assets / f"row{i}_{col}.parquet"
                    obj.to_parquet(fp, index=False)
                    df_tbl.at[i, col] = str(fp.relative_to(out_path.parent))
                else:
                    df_tbl.at[i, col] = None
        return df_tbl

    out.parent.mkdir(parents=True, exist_ok=True)
    if save_full and keep_clustering_data:
        df_to_save = _materialize_heavy(df, out)
    else:
        df_to_save = df.drop(columns=["df", "clustered_df"], errors="ignore")

    if out.suffix.lower() == ".csv":
        df_to_save.to_csv(out, index=False)
    else:
        df_to_save.to_parquet(out, index=False)
    typer.secho(f"✅ wrote {out}", fg=typer.colors.GREEN)


@app.command("plot-metrics", help="Plot metrics from Parquet/CSV")
def plot_metrics_cmd(
    table: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    style: str = typer.Option("IEEE", "--style"),
) -> None:
    """Open an interactive window with clustering-metrics plots."""
    import pandas as pd  # lazy
    from foxtrot_core.bitmap.plotting.metrics_plot import (
        plot_clustering_metrics,
    )  # lazy

    df = (
        pd.read_parquet(table) if table.suffix.lower() != ".csv" else pd.read_csv(table)
    )
    plot_clustering_metrics(df, style=style)


@app.command("plot-clusters", help="Plot clustered points from CSV/Parquet")
def plot_clusters_cmd(
    clustered_file: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True
    ),
    algorithm: str = typer.Option("Algorithm", "--algo"),
    num_clusters: Optional[int] = typer.Option(None, "--k"),
    style: str = typer.Option("IEEE", "--style"),
) -> None:
    import pandas as pd  # lazy
    from foxtrot_core.bitmap.plotting.clusters_plot import plot_clusters  # lazy

    if clustered_file.suffix.lower() == ".parquet":
        df = pd.read_parquet(clustered_file)
    else:
        df = pd.read_csv(clustered_file)

    params = {"clustered_df": df, "num_clusters": num_clusters, "algorithm": algorithm}
    plot_clusters(params, style=style)


@app.command("hash", help="Compute a deterministic data hash for offsets + masks")
def hash_cmd(
    offsets: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    mask: List[Path] = typer.Option(
        [], "--mask", "-M", exists=True, dir_okay=False, readable=True
    ),
) -> None:
    """Print a stable SHA hash of offsets (+ optional mask files)."""
    from foxtrot_core.bitmap.features import compute_data_hash  # lazy

    h = compute_data_hash(offsets, mask)
    if h:
        typer.echo(h)
    else:
        raise typer.Exit(code=1)


def main() -> None:
    """Entrypoint used by ``python -m foxtrot_core.bitmap`` console script."""
    app()


if __name__ == "__main__":
    main()
