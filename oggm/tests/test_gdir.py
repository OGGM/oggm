"""Tests for the v2 glacier directory format.

Covers dataset group access (``open_group``/``write_group``) and later
steps: gridded/climate funnels, geoparquet vectors, zip containers,
v2 converters and streaming.
"""

import glob
import io
import json
import os
import shutil
import tarfile
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from oggm import cfg, utils, workflow

pytestmark = pytest.mark.test_env("utils")


def _demo_dataset(seed=0):
    """A small gridded-style dataset with CF-ish attrs."""
    rng = np.random.default_rng(seed)
    ds = xr.Dataset(
        {
            "topo": (("y", "x"), rng.random((4, 5))),
            "glacier_mask": (("y", "x"), rng.integers(0, 2, (4, 5))),
        },
        coords={"x": np.arange(5) * 100.0, "y": np.arange(4) * 100.0},
        attrs={"pyproj_srs": "+proj=tmerc", "author": "OGGM"},
    )
    ds["topo"].attrs["units"] = "m"
    return ds


class TestGroupAccess:
    """open_group / write_group on GlacierDirectory."""

    def test_write_group_roundtrip(self, tmp_path, hef_gdir):
        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir
        ds = _demo_dataset()

        gdir.write_group(ds, "gridded_data", filesuffix="_v2test", mode="w")

        # v1 netCDF file, not an npz store entry
        fp = gdir.get_filepath("gridded_data", filesuffix="_v2test")
        assert os.path.isfile(fp)
        assert not os.path.exists(
            gdir.get_store_filepath("gridded_data", filesuffix="_v2test")
        )

        with gdir.open_group("gridded_data", filesuffix="_v2test") as back:
            assert_allclose(back["topo"].values, ds["topo"].values)
            assert back.attrs["pyproj_srs"] == "+proj=tmerc"
            assert back["topo"].attrs["units"] == "m"
            # zlib 4 for size, shuffle for speed
            for name in back.data_vars:
                enc = back[name].encoding
                assert enc.get("zlib") is True, name
                assert enc.get("shuffle") is True, name
                assert enc.get("complevel") == 4, name

    def test_write_group_filesuffix_and_has_file(self, tmp_path, hef_gdir):
        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir
        ds = _demo_dataset(1)

        gdir.write_group(ds, "gcm_data", filesuffix="_CCSM4_v2test", mode="w")

        # single underscore, matching the read_store convention
        assert os.path.isfile(
            os.path.join(gdir.dir, "gcm_data_CCSM4_v2test.nc")
        )
        assert gdir.has_file("gcm_data", filesuffix="_CCSM4_v2test")
        gdir.delete_group("gcm_data", filesuffix="_CCSM4_v2test")
        assert not gdir.has_file("gcm_data", filesuffix="_CCSM4_v2test")

    def test_write_group_append_adds_variable(self, tmp_path, hef_gdir):
        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir
        ds = _demo_dataset(2)
        gdir.write_group(ds, "gridded_data", filesuffix="_v2app", mode="w")

        extra = xr.Dataset(
            {"consensus": (("y", "x"), np.ones((4, 5)))},
            coords={"x": ds.x, "y": ds.y},
        )
        gdir.write_group(extra, "gridded_data", filesuffix="_v2app", mode="a")

        with gdir.open_group("gridded_data", filesuffix="_v2app") as back:
            # old variables survive, new one is there
            assert "topo" in back
            assert "consensus" in back
            assert_allclose(back["consensus"].values, 1.0)

    def test_write_group_w_replaces_group(self, tmp_path, hef_gdir):
        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir
        gdir.write_group(
            _demo_dataset(3), "gridded_data", filesuffix="_v2rep", mode="w"
        )
        ds2 = xr.Dataset({"only_var": ("z", np.arange(3.0))})
        gdir.write_group(ds2, "gridded_data", filesuffix="_v2rep", mode="w")

        with gdir.open_group("gridded_data", filesuffix="_v2rep") as back:
            assert "only_var" in back
            assert "topo" not in back

    def test_open_group_reads_v1_netcdf4_file(self, tmp_path, hef_gdir):
        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir
        # an uncompressed v1 .nc written by the netCDF4 engine
        ds = _demo_dataset(5)
        fp = gdir.get_filepath("gcm_data", filesuffix="_v2legacy")
        ds.to_netcdf(fp)
        with gdir.open_group("gcm_data", filesuffix="_v2legacy") as back:
            assert "topo" in back
            assert_allclose(back["topo"].values, ds["topo"].values)

    def test_open_group_missing_raises(self, tmp_path, hef_gdir):
        cfg.PATHS["working_dir"] = str(tmp_path)
        with pytest.raises(FileNotFoundError):
            hef_gdir.open_group("gcm_data", filesuffix="_does_not_exist")

    def test_filesuffix_none_never_makes_none_group(self, tmp_path, hef_gdir):
        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir

        gdir.write_group(
            _demo_dataset(4), "gcm_data", filesuffix=None, mode="w"
        )
        gdir.write_store(
            {"a": np.arange(3.0)}, "inversion_input", filesuffix=None
        )

        assert not glob.glob(os.path.join(gdir.dir, "*None*"))
        assert gdir.has_file("gcm_data", filesuffix=None)
        with gdir.open_group("gcm_data", filesuffix=None) as back:
            assert "topo" in back
        out = gdir.read_store("inversion_input", filesuffix=None)
        assert_allclose(out["a"], np.arange(3.0))


class TestGriddedFunnel:
    """GriddedNcdfFile keeps its API and writes the group."""

    def test_gridded_ncdf_file_syncs_group(self, tmp_path, hef_gdir):
        from oggm.core.gis import GriddedNcdfFile

        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir

        # regression reference: the gridded content before the shim run
        with gdir.open_group("gridded_data") as ds:
            ref = ds.load()

        with GriddedNcdfFile(gdir) as nc:
            v = nc.createVariable("v2_shim_test", "f4", ("y", "x"))
            v.units = "m"
            v[:] = 1.5

        assert os.path.isfile(gdir.get_filepath("gridded_data"))

        # group content: what was there before plus the new variable
        with gdir.open_group("gridded_data") as ds:
            for name in ref.data_vars:
                assert_allclose(ds[name].values, ref[name].values, err_msg=name)
            assert ds.attrs["pyproj_srs"] == ref.attrs["pyproj_srs"]
            assert_allclose(ds["v2_shim_test"].values, 1.5)
            assert ds["v2_shim_test"].attrs["units"] == "m"

    def test_task_writes_reach_the_group(self, tmp_path, hef_gdir):
        from oggm import tasks

        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir
        tasks.glacier_masks(gdir)

        assert gdir.has_file("gridded_data")
        with gdir.open_group("gridded_data") as ds:
            assert "glacier_mask" in ds
            assert ds["glacier_mask"].values.sum() > 0
            assert ds["glacier_mask"].encoding.get("zlib") is True


class TestClimateFunnel:
    """write_monthly_climate_file writes to the store."""

    def test_climate_write_creates_group_and_reads_back(
        self, tmp_path, hef_gdir
    ):
        from oggm.core.massbalance import MonthlyTIModel

        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir
        time = pd.date_range("2000-01-01", periods=36, freq="MS")
        rng = np.random.default_rng(42)
        prcp = rng.random(36).astype(np.float32) * 100
        temp = rng.random(36).astype(np.float32) * 10 - 5

        gdir.write_climate_file(
            time,
            prcp,
            temp,
            2500.0,
            10.0,
            46.0,
            source="v2test",
            file_name="gcm_data",
            filesuffix="_v2clim",
            daily=False,
        )

        fp = gdir.get_filepath("gcm_data", filesuffix="_v2clim")
        with xr.open_dataset(fp, decode_times=False) as ds:
            assert ds["time"].dtype == np.int32
            assert ds["prcp"].encoding.get("complevel") == 4

        mb = MonthlyTIModel(
            gdir, filename="gcm_data", input_filesuffix="_v2clim"
        )
        assert mb.ref_hgt == 2500.0
        assert mb.climate_source == "v2test"
        assert mb.ys == 2000
        assert mb.ye == 2002
        assert_allclose(
            mb.prcp, prcp.astype(np.float64) * mb.prcp_fac, rtol=1e-6
        )

    def test_climate_noleap_calendar_roundtrip(self, tmp_path, hef_gdir):
        from oggm.core.massbalance import MonthlyTIModel

        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir
        time = xr.date_range(
            "2000-01-01",
            periods=24,
            freq="MS",
            calendar="noleap",
            use_cftime=True,
        )
        prcp = np.ones(24, np.float32) * 42
        temp = np.zeros(24, np.float32)

        gdir.write_climate_file(
            time,
            prcp,
            temp,
            2000.0,
            10.0,
            46.0,
            calendar="noleap",
            source="v2noleap",
            file_name="gcm_data",
            filesuffix="_v2nl",
            daily=False,
        )
        mb = MonthlyTIModel(gdir, filename="gcm_data", input_filesuffix="_v2nl")
        assert mb.ys == 2000
        assert mb.ye == 2001
        assert len(mb.prcp) == 24


class TestVectorFunnel:
    """write_shapefile/read_shapefile use geoparquet."""

    def test_legacy_tar_readable_then_parquet_written(self, tmp_path, hef_gdir):
        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir

        # the fixture dir ships legacy shapefile-tars: reading must work
        gdf = gdir.read_shapefile("outlines")
        assert gdf.crs is not None

        # writing goes to parquet now
        gdir.write_shapefile(gdf, "outlines")
        fp_parquet = gdir.get_filepath("outlines").replace(".shp", ".parquet")
        assert os.path.exists(fp_parquet)

        # and reading prefers it, CRS preserved
        back = gdir.read_shapefile("outlines")
        assert back.crs == gdf.crs
        assert back.geometry.iloc[0].equals(gdf.geometry.iloc[0])
        assert gdir.has_file("outlines")

    def test_gdir_init_from_parquet_only_dir(self, tmp_path, hef_gdir):
        import glob as _glob

        import oggm

        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir
        gdf = gdir.read_shapefile("outlines")
        gdir.write_shapefile(gdf, "outlines")
        # drop every legacy outlines artefact
        for f in _glob.glob(os.path.join(gdir.dir, "outlines.tar*")):
            os.remove(f)
        for f in _glob.glob(os.path.join(gdir.dir, "outlines.sh[px]")):
            os.remove(f)

        # re-open the directory from disk: outlines come from parquet
        new_gdir = oggm.GlacierDirectory(gdir.rgi_id, base_dir=gdir.base_dir)
        assert new_gdir.rgi_id == gdir.rgi_id

    def test_write_shape_tar_keeps_unrelated_siblings(self, tmp_path, hef_gdir):
        from oggm.utils._workflow import _write_shape_to_disk

        cfg.PATHS["working_dir"] = str(tmp_path)
        gdf = hef_gdir.read_shapefile("outlines")

        scratch = tmp_path / "shpglob"
        scratch.mkdir()
        fpath = str(scratch / "outlines.shp")
        parquet = str(scratch / "outlines.parquet")
        gdf.to_parquet(parquet)

        _write_shape_to_disk(gdf, fpath, to_tar=True)

        tar_fp = fpath.replace(".shp", ".tar")
        if cfg.PARAMS["use_compression"]:
            tar_fp += ".gz"
        with tarfile.open(tar_fp, "r:*") as tf:
            names = tf.getnames()

        # the parquet sibling is neither tarred nor deleted
        assert "outlines.parquet" not in names
        assert os.path.exists(parquet)
        # the shapefile parts are tarred and removed
        assert "outlines.shp" in names
        assert not os.path.exists(fpath)


class _FakeGdir:
    def __init__(self, path, base_dir):
        self.dir = path
        self.base_dir = base_dir
        self.rgi_id = os.path.basename(path)


def _make_fake_gdir_dir(path):
    """Minimal on-disk glacier dir: two files plus one npz store group."""
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "diagnostics.json"), "w") as f:
        json.dump({"a": 1}, f)
    with open(os.path.join(path, "dem.tif"), "wb") as f:
        f.write(b"not really a tif")
    np.savez(
        os.path.join(path, "inversion_flowlines.npz"),
        thick=np.arange(5, dtype=float),
    )
    return path


def _build_zip_bundle(path, rid, with_manifest=None):
    """Write a zip-of-zip bundle (bundle/<rid>.zip) as downloads look."""
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w", zipfile.ZIP_STORED) as inner:
        inner.writestr(f"{rid}/diagnostics.json", '{"a": 1}\n')
        if with_manifest is not None:
            label = with_manifest["label"]
            inner.writestr(
                f"{rid}/{label}.manifest.json", json.dumps(with_manifest)
            )
        inner.writestr(f"{rid}/filler.bin", os.urandom(40000))
    bundle = f"{rid[:-6]}.{rid[-5:-2]}"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as outer:
        outer.writestr(f"{bundle}/{rid}.zip", inner_buf.getvalue())


class TestZipContainers:
    """gdir_to_archive / base_dir_to_bundles / robust_archive_extract."""

    def test_gdir_to_archive_zip(self, tmp_path):
        rid = "RGI60-07.00001"
        gdir_dir = _make_fake_gdir_dir(str(tmp_path / rid))
        fake = _FakeGdir(gdir_dir, str(tmp_path))

        opath = utils.gdir_to_archive.unwrapped(fake, delete=False, fmt="zip")
        assert opath.endswith(rid + ".zip")
        with zipfile.ZipFile(opath) as zf:
            names = zf.namelist()
            assert f"{rid}/diagnostics.json" in names
            assert f"{rid}/dem.tif" in names
            assert any(
                n == f"{rid}/inversion_flowlines.npz" for n in names
            )
            # the files of a glacier are compressed
            assert all(
                zi.compress_type == zipfile.ZIP_DEFLATED
                for zi in zf.infolist()
            )

    def test_gdir_to_archive_zip_include(self, tmp_path):
        rid = "RGI60-07.00001"
        gdir_dir = _make_fake_gdir_dir(str(tmp_path / rid))
        fake = _FakeGdir(gdir_dir, str(tmp_path))

        opath = utils.gdir_to_archive.unwrapped(
            fake,
            delete=False,
            fmt="zip",
            include=["diagnostics.json", "inversion_flowlines.npz"],
        )
        with zipfile.ZipFile(opath) as zf:
            names = zf.namelist()
        assert f"{rid}/diagnostics.json" in names
        assert not any("dem.tif" in n for n in names)
        assert any(
            n == f"{rid}/inversion_flowlines.npz" for n in names
        )

    def test_gdir_to_archive_tar_delegation(self, tmp_path):
        # fmt='tar' keeps the old behavior, but gdir_to_tar still works
        rid = "RGI60-07.00001"
        gdir_dir = _make_fake_gdir_dir(str(tmp_path / rid))
        fake = _FakeGdir(gdir_dir, str(tmp_path))
        opath = utils.gdir_to_archive.unwrapped(fake, delete=False, fmt="tar")
        assert opath.endswith(rid + ".tar.gz")
        with tarfile.open(opath, "r:gz") as tf:
            assert f"{rid}/diagnostics.json" in tf.getnames()

    @pytest.mark.parametrize(
        "rgi_ids",
        [
            ["RGI60-07.00001", "RGI60-07.00099", "RGI60-07.00100"],
            [
                "RGI2000-v7.0-G-07-00001",
                "RGI2000-v7.0-G-07-00099",
                "RGI2000-v7.0-G-07-00100",
            ],
        ],
        ids=["RGI6", "RGI7"],
    )
    def test_zip_bundle_roundtrip(self, tmp_path, rgi_ids):
        # zip analog of TestStartFromTar::test_bundle_tar_roundtrip
        base_dir = str(tmp_path / "per_glacier")

        for rid in rgi_ids:
            gdir_dir = os.path.join(base_dir, rid[:-6], rid[:-3], rid)
            _make_fake_gdir_dir(gdir_dir)
            fake = _FakeGdir(gdir_dir, base_dir)
            utils.gdir_to_archive.unwrapped(fake, delete=True, fmt="zip")

        utils.base_dir_to_bundles(base_dir, fmt="zip")

        for rid in rgi_ids:
            bundle = f"{rid[:-6]}.{rid[-5:-2]}"
            outer = os.path.join(base_dir, rid[:-6], bundle + ".zip")
            assert os.path.isfile(outer)
            with zipfile.ZipFile(outer) as zf:
                assert f"{bundle}/{rid}.zip" in zf.namelist()
                assert all(
                    zi.compress_type == zipfile.ZIP_STORED
                    for zi in zf.infolist()
                )
            # per-glacier zips were consumed into the bundle
            assert not os.path.exists(
                os.path.join(base_dir, rid[:-6], rid[:-3], rid + ".zip")
            )

            # the member path gdir_from_prepro constructs
            member = os.path.join(base_dir, rid[:-6], bundle, rid + ".zip")
            to_dir = str(tmp_path / "extracted" / rid)
            utils.robust_archive_extract(member, to_dir)
            assert os.path.isfile(os.path.join(to_dir, "diagnostics.json"))
            assert os.path.isfile(
                os.path.join(to_dir, "inversion_flowlines.npz")
            )

    def test_robust_archive_extract_delegates_to_tar(self, tmp_path):
        rid = "RGI60-07.00001"
        gdir_dir = _make_fake_gdir_dir(str(tmp_path / rid))
        fake = _FakeGdir(gdir_dir, str(tmp_path))
        opath = utils.gdir_to_tar.unwrapped(fake, delete=False)
        # extraction lands in dirname(to_dir)/<archive prefix>, so
        # to_dir is named after the RGI ID (as GlacierDirectory does)
        to_dir = str(tmp_path / "out" / rid)
        os.makedirs(os.path.dirname(to_dir))
        utils.robust_archive_extract(opath, to_dir)
        assert os.path.isfile(os.path.join(to_dir, "diagnostics.json"))

    def test_robust_archive_extract_direct_zip(self, tmp_path):
        rid = "RGI60-07.00001"
        gdir_dir = _make_fake_gdir_dir(str(tmp_path / rid))
        fake = _FakeGdir(gdir_dir, str(tmp_path))
        opath = utils.gdir_to_archive.unwrapped(fake, delete=False, fmt="zip")
        to_dir = str(tmp_path / "out" / rid)
        os.makedirs(os.path.dirname(to_dir))
        utils.robust_archive_extract(opath, to_dir)
        assert os.path.isfile(os.path.join(to_dir, "diagnostics.json"))

    def test_robust_archive_extract_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            utils.robust_archive_extract(
                str(tmp_path / "nowhere" / "RGI60-07.00001.zip"),
                str(tmp_path / "out"),
            )

    def test_mixed_tar_and_zip_layering(self, tmp_path):
        # a tar root topped by a zip delta merges cleanly
        rid = "RGI60-07.00001"
        gdir_dir = _make_fake_gdir_dir(str(tmp_path / rid))
        fake = _FakeGdir(gdir_dir, str(tmp_path))
        tar_path = utils.gdir_to_tar.unwrapped(fake, delete=False)

        # the "delta": one new file, packaged as zip
        delta_dir = str(tmp_path / "delta" / rid)
        os.makedirs(delta_dir)
        with open(os.path.join(delta_dir, "mb_calib.json"), "w") as f:
            json.dump({"melt_f": 5.0}, f)
        fake_delta = _FakeGdir(delta_dir, str(tmp_path / "delta"))
        zip_path = utils.gdir_to_archive.unwrapped(
            fake_delta, delete=False, fmt="zip"
        )

        to_dir = str(tmp_path / "merged" / rid)
        os.makedirs(os.path.dirname(to_dir))
        from oggm.utils._workflow import _extract_tars

        _extract_tars([tar_path, zip_path], to_dir)
        assert os.path.isfile(os.path.join(to_dir, "diagnostics.json"))
        assert os.path.isfile(os.path.join(to_dir, "mb_calib.json"))


class TestZipPrepro:
    """zip probing + manifest peek on the download path."""

    def test_peek_level_manifest_zip(self, tmp_path):
        rid = "RGI60-07.00001"
        bundle = f"{rid[:-6]}.{rid[-5:-2]}"
        zip_base = str(tmp_path / f"{bundle}.zip")

        # legacy-ish zip bundle without a manifest -> None
        _build_zip_bundle(zip_base, rid)
        assert workflow._peek_level_manifest(zip_base, rid, "L2") is None

        manifest = {
            "schema_version": "2.0",
            "label": "L2",
            "kind": "delta",
            "parent": {"base_url": None, "label": "L1", "id": "0" * 64},
        }
        _build_zip_bundle(zip_base, rid, with_manifest=manifest)
        assert workflow._peek_level_manifest(zip_base, rid, "L2") == manifest

        # truncated zip -> None, not a crash
        size = os.path.getsize(zip_base)
        with open(zip_base, "r+b") as f:
            f.truncate(size - 20000)
        assert workflow._peek_level_manifest(zip_base, rid, "L2") is None

    def test_prepro_probes_zip_first(self, tmp_path, monkeypatch):
        from oggm.utils import _downloads

        rid = "RGI60-07.00001"
        bundle = f"{rid[:-6]}.{rid[-5:-2]}"
        zip_base = str(tmp_path / f"{bundle}.zip")
        _build_zip_bundle(zip_base, rid)

        requested = []

        def fake_downloader(url, *args, **kwargs):
            requested.append(url)
            return zip_base if url.endswith(".zip") else None

        monkeypatch.setattr(_downloads, "file_downloader", fake_downloader)
        monkeypatch.setattr(_downloads, "_prepro_bundle_format", {})

        out = _downloads._get_prepro_gdir_unlocked(
            "62", rid, 80, 3, base_url="https://fake.example/gdirs/"
        )
        assert out == zip_base
        assert requested[0].endswith(f"{bundle}.zip")
        # format is cached: a second call goes straight to zip
        requested.clear()
        out = _downloads._get_prepro_gdir_unlocked(
            "62", rid, 80, 3, base_url="https://fake.example/gdirs/"
        )
        assert out == zip_base
        assert len(requested) == 1

    def test_prepro_zip_missing_falls_back_to_tar(self, tmp_path, monkeypatch):
        from oggm.utils import _downloads

        rid = "RGI60-07.00001"
        bundle = f"{rid[:-6]}.{rid[-5:-2]}"
        tar_base = str(tmp_path / f"{bundle}.tar")
        with tarfile.open(tar_base, "w") as tf:
            payload = b"x"
            ti = tarfile.TarInfo(f"{bundle}/{rid}.tar.gz")
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))

        def fake_downloader(url, *args, **kwargs):
            return tar_base if url.endswith(f"{bundle}.tar") else None

        monkeypatch.setattr(_downloads, "file_downloader", fake_downloader)
        monkeypatch.setattr(_downloads, "_prepro_bundle_format", {})

        out = _downloads._get_prepro_gdir_unlocked(
            "62", rid, 80, 3, base_url="https://fake.example/gdirs/"
        )
        assert out == tar_base

_DS = dict(border=40, rgi_version="62")


@pytest.fixture(scope="module")
def v1_tree(hef_gdir_base, tmp_path_factory):
    """A v1.6 parent-chain tree of HEF, as prepro_levels publishes it.

    L1 is the standalone root, L2 to L4 are deltas (L3 adds a gridded
    variable, so it ships a netCDF patch, and L4 removes a file added by
    L2) and L5 is a standalone with L4 as its parent. The
    directory is converted to v1.6 payload formats first, since the
    fixture glacier is written in v2 formats.
    """
    from oggm.utils import _compat

    rid = hef_gdir_base.rgi_id
    tmp = tmp_path_factory.mktemp("v1_tree")
    out = tmp / "tree"
    tree = out / "RGI62" / "b_040"
    src = str(tmp / "src")
    workdir = os.path.join(src, rid[:-6], rid[:-3], rid)
    shutil.copytree(hef_gdir_base.dir, workdir)
    _compat.convert_gdir_to_v16(workdir)

    def publish(label, wdir, base, include=None):
        utils.gdir_to_tar.unwrapped(
            _FakeGdir(wdir, base),
            base_dir=str(tree / label),
            delete=False,
            include=include,
        )
        utils.base_dir_to_tar(str(tree / label))

    def delta(label, parent, write=None, rm=(), nc_var=None):
        prev = utils.snapshot_gdir_state(workdir)
        for name, text in (write or {}).items():
            with open(os.path.join(workdir, name), "w") as f:
                f.write(text)
        for name in rm:
            os.remove(os.path.join(workdir, name))
        if nc_var is not None:
            fp = os.path.join(workdir, "gridded_data.nc")
            with utils.ncDataset(fp, "a") as nc:
                v = nc.createVariable(nc_var, "f4", ("y", "x"), zlib=True,
                                      fill_value=np.nan)
                v[:] = 3.5
        _, changed = utils.write_level_manifest(
            workdir, label, prev, parent=parent, **_DS
        )
        publish(label, workdir, src, include=changed)

    utils.write_level_manifest(workdir, "L1", {}, kind="standalone", **_DS)
    publish("L1", workdir, src)
    delta("L2", "L1", write={"l2.txt": "l2"})
    delta("L3", "L2", write={"l3.txt": "l3"}, nc_var="l3_v")
    delta("L4", "L3", write={"l4.txt": "l4"}, rm=["l2.txt"])

    # the L5 mini directory holds no manifests of the levels below
    mini = str(tmp / "mini")
    minidir = os.path.join(mini, rid[:-6], rid[:-3], rid)
    shutil.copytree(workdir, minidir)
    for fp in glob.glob(os.path.join(minidir, "*.manifest.json")):
        os.remove(fp)
    utils.write_level_manifest(
        minidir, "L5", {}, parent="L4", parent_dir=workdir,
        kind="standalone", **_DS
    )
    publish("L5", minidir, mini)
    return SimpleNamespace(root=str(out), tree=str(tree), rid=rid)


@pytest.fixture(scope="module")
def v2_tree(v1_tree, tmp_path_factory):
    """The v2 (zip/npz/netCDF/parquet) conversion of ``v1_tree``."""
    from oggm.utils import _compat

    tmp = tmp_path_factory.mktemp("v2_tree")
    return _compat.convert_prepro_to_v2_artefacts(
        v1_tree.root,
        [v1_tree.rid],
        str(tmp / "tree"),
        workdir=str(tmp / "wk"),
        **_DS,
    )


def _member(tree, label, rid, ext):
    region = rid[:-6]
    bundle = f"{region}.{rid[-5:-2]}"
    return os.path.join(tree, label, region, bundle, rid + ext)


def _inner_names(tree, label, rid):
    region, bundle = rid[:-6], f"{rid[:-6]}.{rid[-5:-2]}"
    with zipfile.ZipFile(os.path.join(tree, label, region, bundle + ".zip")) as o:
        with o.open(f"{bundle}/{rid}.zip") as fobj:
            with zipfile.ZipFile(fobj) as inner:
                return set(inner.namelist())


class TestV2Converters:

    def test_convert_gdir_to_v2_and_back(self, tmp_path, v1_tree):
        from oggm.utils import _compat

        rid = v1_tree.rid
        gdir_dir = os.path.join(str(tmp_path), rid[:-6], rid[:-3], rid)
        os.makedirs(os.path.dirname(gdir_dir))
        utils.robust_archive_extract(
            _member(v1_tree.tree, "L1", rid, ".tar.gz"), gdir_dir
        )
        assert os.path.exists(os.path.join(gdir_dir, "outlines.tar.gz"))

        # reference content before conversion
        with xr.open_dataset(os.path.join(gdir_dir, "gridded_data.nc")) as ds:
            ref_grid = ds.load()
        with xr.open_dataset(
            os.path.join(gdir_dir, "climate_historical.nc")
        ) as ds:
            ref_clim = ds.load()

        gdir = _compat.convert_gdir_to_v2(gdir_dir)

        # groups rewritten compressed in place, shapefiles -> parquet
        assert not os.path.exists(os.path.join(gdir_dir, "outlines.tar.gz"))
        assert os.path.exists(os.path.join(gdir_dir, "outlines.parquet"))

        with gdir.open_group("gridded_data") as ds:
            assert_allclose(ds["topo"].values, ref_grid["topo"].values)
            assert ds["topo"].encoding.get("complevel") == 4
            assert ds["topo"].encoding.get("shuffle") is True
        with gdir.open_group("climate_historical") as ds:
            assert_allclose(ds["temp"].values, ref_clim["temp"].values)
            assert ds.attrs["ref_hgt"] == ref_clim.attrs["ref_hgt"]
        gdf = gdir.read_shapefile("outlines")
        assert gdf.crs is not None

        # and back to v1.6
        _compat.convert_gdir_to_v16(gdir_dir)
        assert os.path.exists(os.path.join(gdir_dir, "outlines.tar.gz"))
        with xr.open_dataset(
            os.path.join(gdir_dir, "climate_historical.nc")
        ) as ds:
            assert_allclose(ds["temp"].values, ref_clim["temp"].values)
        with xr.open_dataset(os.path.join(gdir_dir, "gridded_data.nc")) as ds:
            assert_allclose(ds["topo"].values, ref_grid["topo"].values)

    def test_convert_prepro_to_v2_artefacts(self, v2_tree, v1_tree):
        rid = v1_tree.rid
        region, bundle = rid[:-6], f"{rid[:-6]}.{rid[-5:-2]}"
        ms = {}
        for label in ("L1", "L2", "L3", "L4", "L5"):
            ms[label] = workflow._peek_level_manifest(
                os.path.join(v2_tree, label, region, bundle + ".zip"),
                rid,
                label,
            )
            assert ms[label]["schema_version"] == "2.0"

        # each v1 level keeps its kind and parent, with v2 parent ids
        assert ms["L1"]["kind"] == "standalone"
        assert ms["L1"]["parent"] is None
        for label, parent in (("L2", "L1"), ("L3", "L2"), ("L4", "L3")):
            assert ms[label]["kind"] == "delta"
            assert ms[label]["parent"]["label"] == parent
            assert ms[label]["parent"]["base_url"] is None
            assert ms[label]["parent"]["id"] == ms[parent]["id"]
        assert ms["L5"]["kind"] == "standalone"
        assert ms["L5"]["parent"]["id"] == ms["L4"]["id"]
        assert ms["L4"]["files"]["removed"] == ["l2.txt"]

        # L3's v1 netCDF patch is applied, then shipped as a v2 patch: the
        # v1 patch file is never a file of its own
        sec = ms["L3"]["files"]["variables"]["gridded_data.nc"]
        assert list(sec["added"]) == ["l3_v"]
        assert not any(n.endswith(".patch.nc") for n in ms["L3"]["files"]["added"])
        assert f"{rid}/gridded_data.L3.patch.nc" in _inner_names(v2_tree, "L3", rid)

        # the converted root holds v2 payload formats only
        names = _inner_names(v2_tree, "L1", rid)
        assert f"{rid}/gridded_data.nc" in names
        assert f"{rid}/climate_historical.nc" in names
        assert f"{rid}/inversion_flowlines.npz" in names
        assert f"{rid}/outlines.parquet" in names
        assert not any(n.endswith((".pkl", ".tar.gz")) for n in names)

        # re-converting the layered parent is a fixed point, so a delta
        # ships what its v1 level changed and nothing else
        assert _inner_names(v2_tree, "L4", rid) == {
            f"{rid}/l4.txt",
            f"{rid}/L4.manifest.json",
        }

    def test_v2_tree_loads_from_disk(self, v2_tree, v1_tree, tmp_path):
        cfg.PATHS["working_dir"] = str(tmp_path / "wd")
        gdir = workflow.gdir_from_tar(v1_tree.rid, os.path.join(v2_tree, "L4"))
        for label in ("L1", "L2", "L3", "L4"):
            assert os.path.isfile(
                os.path.join(gdir.dir, f"{label}.manifest.json")
            )
        assert os.path.isfile(os.path.join(gdir.dir, "l3.txt"))
        assert not os.path.exists(os.path.join(gdir.dir, "l2.txt"))
        assert gdir.read_shapefile("outlines").crs is not None
        assert not glob.glob(os.path.join(gdir.dir, "*.patch.nc"))
        with gdir.open_group("gridded_data") as ds:
            assert_allclose(ds["l3_v"].values, 3.5)


@pytest.mark.download
def test_live_bremen_zip_probe_falls_back_to_tar(tmp_path):
    """Against the real (v1, tar-only) Bremen sample tree, the new
    .zip probe must fall through to the tar bundles transparently.

    The v2 counterpart (zip probe hits) is
    test_live_bremen_v2_zip_server below.
    """
    from oggm.utils import _downloads

    cfg.initialize()
    cfg.PATHS["working_dir"] = str(tmp_path / "wd")
    os.makedirs(cfg.PATHS["working_dir"], exist_ok=True)
    cfg.PARAMS["download_url_allowlist"] += [
        "cluster.klima.uni-bremen.de/~ngampierakis/test_bundles/",
    ]
    _downloads._prepro_bundle_format.clear()

    gdirs = workflow.init_glacier_directories(
        ["RGI60-07.00001"],
        from_prepro_level=3,
        prepro_border=80,
        prepro_rgi_version="62",
        prepro_base_url=(
            "https://cluster.klima.uni-bremen.de/~ngampierakis/" "test_bundles/"
        ),
    )
    assert gdirs[0].has_file("gridded_data")


@pytest.mark.skip(
    reason="remote v2 tree predates the npz format. Run once published."
)
@pytest.mark.download
def test_live_bremen_v2_zip_server(tmp_path):
    """TestV2Server against the real v2 zip tree on Bremen (no
    monkeypatch): the .zip probe hits live, L4 layers from two real
    fetches into a functional directory, and the streaming peek reads
    a manifest out of the remote bundle via HTTP ranges.
    """
    from oggm import tasks
    from oggm.utils import _downloads
    from oggm.utils._downloads import peek_remote_manifest

    base_url = "https://cluster.klima.uni-bremen.de/~ngampierakis/test_stream/"
    cfg.initialize()
    cfg.PATHS["working_dir"] = str(tmp_path / "wd")
    os.makedirs(cfg.PATHS["working_dir"], exist_ok=True)
    cfg.PARAMS["download_url_allowlist"] += [
        "cluster.klima.uni-bremen.de/~ngampierakis/test_stream/",
    ]
    _downloads._prepro_bundle_format.clear()

    rid = "RGI60-07.00001"
    gdirs = workflow.init_glacier_directories(
        [rid],
        from_prepro_level=4,
        prepro_border=80,
        prepro_rgi_version="62",
        prepro_base_url=base_url,
    )
    gdir = gdirs[0]
    # the probe confirmed zip bundles live (no tar fallback)
    assert "zip" in _downloads._prepro_bundle_format.values()
    assert gdir.has_file("gridded_data")
    assert gdir.has_file("climate_historical")
    fls = gdir.read_store("model_flowlines")
    assert len(fls) >= 1

    tasks.run_from_climate_data(
        gdir, ys=2004, ye=2006, output_filesuffix="_v2live"
    )
    with xr.open_dataset(
        gdir.get_filepath("model_diagnostics", filesuffix="_v2live")
    ) as ds:
        assert ds.volume_m3.isel(time=-1) > 0

    # streaming: one ranged read of the L3 manifest, no download
    m = peek_remote_manifest(
        base_url + "RGI62/b_080/L3/RGI60-07/RGI60-07.000.zip", rid, "L3"
    )
    assert m["schema_version"] == "2.0"


class TestV2Server:
    """End-to-end: init_glacier_directories against a v2 zip server."""

    BASE_URL = "https://fake.example/gdirs/v2/"

    @pytest.fixture
    def served_calls(self, v2_tree, monkeypatch, tmp_path):
        from oggm.utils import _downloads

        server = os.path.dirname(os.path.dirname(v2_tree))
        calls = []

        def fake_file_downloader(www_path, **kwargs):
            local = os.path.join(server, www_path.replace(self.BASE_URL, ""))
            if not os.path.isfile(local):
                return None
            calls.append(www_path)
            return local

        monkeypatch.setattr(_downloads, "file_downloader", fake_file_downloader)
        monkeypatch.setattr(_downloads, "_prepro_bundle_format", {})
        wd = str(tmp_path / "wd")
        os.makedirs(wd, exist_ok=True)
        cfg.PATHS["working_dir"] = wd
        cfg.PARAMS["has_internet"] = False
        return calls

    def test_init_level4_and_run(self, served_calls, v1_tree):
        from oggm import tasks

        calls = served_calls
        gdirs = workflow.init_glacier_directories(
            [v1_tree.rid],
            from_prepro_level=4,
            prepro_border=40,
            prepro_rgi_version="62",
            prepro_base_url=self.BASE_URL,
        )
        gdir = gdirs[0]
        # the L4 delta and the chain down to the L1 root, all zip
        assert [c.split("/")[-3] for c in calls] == ["L4", "L3", "L2", "L1"]
        assert all(c.endswith(".zip") for c in calls)

        # a functional glacier directory: groups + vectors + run
        assert gdir.has_file("gridded_data")
        assert gdir.has_file("climate_historical")
        gdf = gdir.read_shapefile("outlines")
        assert gdf.crs is not None
        fls = gdir.read_store("model_flowlines")
        assert len(fls) >= 1

        tasks.run_from_climate_data(
            gdir, ys=1990, ye=1992, output_filesuffix="_v2run"
        )
        with xr.open_dataset(
            gdir.get_filepath("model_diagnostics", filesuffix="_v2run")
        ) as ds:
            assert ds.volume_m3.isel(time=-1) > 0

    def test_init_level5_single_fetch(self, served_calls, v1_tree):
        calls = served_calls
        gdirs = workflow.init_glacier_directories(
            [v1_tree.rid],
            from_prepro_level=5,
            prepro_border=40,
            prepro_rgi_version="62",
            prepro_base_url=self.BASE_URL,
        )
        assert len(calls) == 1
        assert calls[0].endswith(".zip") and "/L5/" in calls[0]
        fls = gdirs[0].read_store("model_flowlines")
        assert len(fls) >= 1


@pytest.fixture(scope="class")
def range_server(request, v2_tree):
    """A local HTTP server with Range support over the ``v2_tree`` root.

    SimpleHTTPRequestHandler does NOT support Range, so this implements
    just enough: HEAD (size discovery) and single-range GET, recording
    response statuses and bytes served.
    """
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    root = os.path.dirname(os.path.dirname(v2_tree))
    stats = {"statuses": [], "bytes": 0, "ranges": []}

    class RangeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _path(self):
            fp = os.path.normpath(os.path.join(root, self.path.lstrip("/")))
            return fp if fp.startswith(os.path.normpath(root)) else None

        def do_HEAD(self):
            fp = self._path()
            if not (fp and os.path.isfile(fp)):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(os.path.getsize(fp)))
            self.end_headers()

        def do_GET(self):
            fp = self._path()
            if not (fp and os.path.isfile(fp)):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                stats["statuses"].append(404)
                return
            size = os.path.getsize(fp)
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start_s, _, end_s = rng[6:].partition("-")
                start = int(start_s) if start_s else 0
                end = min(int(end_s) if end_s else size - 1, size - 1)
                with open(fp, "rb") as f:
                    f.seek(start)
                    body = f.read(end - start + 1)
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                stats["statuses"].append(206)
                stats["bytes"] += len(body)
                stats["ranges"].append((self.path, start, end))
            else:
                with open(fp, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                stats["statuses"].append(200)
                stats["bytes"] += len(body)
                stats["ranges"].append((self.path, 0, size - 1))

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield url, stats
    finally:
        server.shutdown()
        server.server_close()


class TestStreaming:
    """Remote reads via HTTP ranges (mock server)."""

    BUNDLE = "RGI62/b_040/L1/RGI50-11/RGI50-11.008.zip"
    RID = "RGI50-11.00897"

    @pytest.fixture(autouse=True)
    def online(self, range_server, monkeypatch):
        url, _ = range_server
        monkeypatch.setitem(cfg.PARAMS, "has_internet", True)
        monkeypatch.setitem(cfg.PARAMS, "download_url_allowlist", [url])

    def test_peek_remote_manifest(self, range_server):
        from oggm.utils._downloads import peek_remote_manifest

        url, stats = range_server
        m = peek_remote_manifest(f"{url}/{self.BUNDLE}", self.RID, "L1")
        assert m["schema_version"] == "2.0"
        assert m["kind"] == "standalone"
        assert m["rgi_id"] == self.RID
        # missing label -> None, not a crash
        assert peek_remote_manifest(f"{url}/{self.BUNDLE}", self.RID, "L9") is None

    def test_fetch_bundle_member(self, range_server, tmp_path, v2_tree):
        from oggm.utils._downloads import fetch_bundle_member

        url, stats = range_server
        stats["statuses"].clear()
        stats["ranges"].clear()

        fp = fetch_bundle_member(
            f"{url}/{self.BUNDLE}", self.RID, str(tmp_path / "member.zip")
        )
        assert fp == str(tmp_path / "member.zip")

        # the same zip as in the bundle on the server
        bundle = os.path.join(
            os.path.dirname(os.path.dirname(v2_tree)), self.BUNDLE
        )
        name = f"{os.path.basename(bundle)[:-4]}/{self.RID}.zip"
        with zipfile.ZipFile(bundle) as outer:
            assert outer.getinfo(name).compress_type == zipfile.ZIP_STORED
            with open(fp, "rb") as f:
                assert f.read() == outer.read(name)
        # its files are compressed
        with zipfile.ZipFile(fp) as inner:
            assert f"{self.RID}/L1.manifest.json" in inner.namelist()
            assert all(
                zi.compress_type == zipfile.ZIP_DEFLATED
                for zi in inner.infolist()
            )

        # two ranged requests: the index of the bundle, then the glacier
        assert stats["statuses"] == [206, 206]

    def test_fetch_bundle_member_not_there(self, range_server, tmp_path):
        from oggm.utils._downloads import fetch_bundle_member

        url, _ = range_server
        out = str(tmp_path / "member.zip")
        # a glacier which is not in the bundle, and a bundle which is not
        # on the server: no file, and the caller downloads the bundle
        assert fetch_bundle_member(
            f"{url}/{self.BUNDLE}", "RGI50-11.00899", out) is None
        assert fetch_bundle_member(
            f"{url}/{self.BUNDLE[:-4]}9.zip", self.RID, out) is None
        assert not os.path.exists(out)

    def test_init_fetches_single_glaciers(
        self, range_server, tmp_path, monkeypatch
    ):
        from oggm import tasks
        from oggm.utils import _downloads

        url, stats = range_server
        wd = str(tmp_path / "wd")
        os.makedirs(wd)
        cache = str(tmp_path / "dl_cache")
        monkeypatch.setitem(cfg.PATHS, "working_dir", wd)
        monkeypatch.setitem(cfg.PATHS, "dl_cache_dir", cache)
        monkeypatch.setitem(cfg.PARAMS, "dl_cache_readonly", False)
        monkeypatch.setattr(_downloads, "_prepro_bundle_format", {})
        # the mock server has no page for a folder
        monkeypatch.setattr(utils, "url_exists", lambda url: True)
        stats["statuses"].clear()

        def init():
            return workflow.init_glacier_directories(
                [self.RID],
                from_prepro_level=4,
                prepro_border=40,
                prepro_rgi_version="62",
                prepro_base_url=url + "/",
            )[0]

        gdir = init()
        # L4 and its parents down to L1: each with two ranged requests at
        # most (one if the bundle is so small that the request for its
        # index holds it all), and no bundle is downloaded whole (that
        # would be a 200)
        assert set(stats["statuses"]) == {206}
        assert 4 <= len(stats["statuses"]) <= 8
        assert not glob.glob(os.path.join(cache, "**", "RGI50-11.008.zip"),
                             recursive=True)
        members = glob.glob(os.path.join(cache, "**", self.RID + ".zip"),
                            recursive=True)
        assert len(members) == 4

        # a functional glacier directory
        assert gdir.has_file("gridded_data")
        assert gdir.read_shapefile("outlines").crs is not None
        tasks.run_from_climate_data(
            gdir, ys=1990, ye=1992, output_filesuffix="_single"
        )
        with xr.open_dataset(
            gdir.get_filepath("model_diagnostics", filesuffix="_single")
        ) as ds:
            assert ds.volume_m3.isel(time=-1) > 0

        # a second time everything comes from the cache
        stats["statuses"].clear()
        init()
        assert stats["statuses"] == []

    def test_single_fetch_ids(self):
        from oggm.workflow import _single_fetch_ids

        few = [f"RGI60-11.008{i:02d}" for i in range(9)]
        many = [f"RGI60-11.009{i:02d}" for i in range(10)]
        rgi7 = ["RGI2000-v7.0-G-11-00897"]
        # fewer than 10 glaciers of a bundle are fetched one by one
        assert _single_fetch_ids(few + many + rgi7) == frozenset(few + rgi7)

    def test_peek_remote_manifest_direct_ranges(self, range_server):
        # Phase C: the peek also fetches each byte region at most once
        from oggm.utils._downloads import peek_remote_manifest

        url, stats = range_server
        stats["statuses"].clear()
        stats["ranges"].clear()

        m = peek_remote_manifest(f"{url}/{self.BUNDLE}", self.RID, "L1")
        assert m["rgi_id"] == self.RID

        assert 206 in stats["statuses"]
        assert 200 not in stats["statuses"]
        spans = sorted((s, e) for _, s, e in stats["ranges"])
        for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
            assert next_start > prev_end, f"overlapping range fetches: {spans}"
