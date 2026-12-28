"""Tests for the glacier directories shipped as zip bundles.

Covers the outlines as GeoParquet, the zip archives and bundles, and the
fetch of single glaciers out of a bundle over HTTP range requests.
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
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from oggm import cfg, utils, workflow

pytestmark = pytest.mark.test_env("utils")


class TestGeoParquet:
    """write_shapefile/read_shapefile use GeoParquet."""

    def test_read_then_parquet_written(self, tmp_path, hef_gdir):
        cfg.PATHS["working_dir"] = str(tmp_path)
        gdir = hef_gdir

        # reading works whatever the format of the fixture directory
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
        # drop every other outlines file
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
    """Minimal on-disk glacier dir: two files plus one npz store."""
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

    @pytest.mark.parametrize("fmt", ["zip", "tar"])
    def test_gdir_to_archive_include_missing(self, tmp_path, fmt):
        # e.g. a manifest listing a file which is not there
        rid = "RGI60-07.00001"
        gdir_dir = _make_fake_gdir_dir(str(tmp_path / rid))
        fake = _FakeGdir(gdir_dir, str(tmp_path))
        with pytest.raises(FileNotFoundError, match="not_there.json"):
            utils.gdir_to_archive.unwrapped(
                fake, delete=False, fmt=fmt,
                include=["diagnostics.json", "not_there.json"],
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

        # zip bundle without a manifest -> None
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
def zip_tree(hef_gdir_base, tmp_path_factory):
    """A parent-chain tree of HEF in zip bundles, as prepro_levels
    publishes it.

    L1 is the standalone root, L2 to L4 are deltas (L3 adds a gridded
    variable, so it ships a netCDF patch, and L4 removes a file added by
    L2) and L5 is a standalone with L4 as its parent.
    """
    rid = hef_gdir_base.rgi_id
    tmp = tmp_path_factory.mktemp("zip_tree")
    out = tmp / "tree"
    tree = out / "RGI62" / "b_040"
    src = str(tmp / "src")
    workdir = os.path.join(src, rid[:-6], rid[:-3], rid)
    shutil.copytree(hef_gdir_base.dir, workdir)

    def publish(label, wdir, base, include=None):
        utils.gdir_to_archive.unwrapped(
            _FakeGdir(wdir, base),
            base_dir=str(tree / label),
            delete=False,
            include=include,
        )
        utils.base_dir_to_bundles(str(tree / label))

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


def _inner_names(tree, label, rid):
    region, bundle = rid[:-6], f"{rid[:-6]}.{rid[-5:-2]}"
    with zipfile.ZipFile(os.path.join(tree, label, region, bundle + ".zip")) as o:
        with o.open(f"{bundle}/{rid}.zip") as fobj:
            with zipfile.ZipFile(fobj) as inner:
                return set(inner.namelist())


class TestZipTree:

    def test_tree_content(self, zip_tree):
        rid, tree = zip_tree.rid, zip_tree.tree
        region, bundle = rid[:-6], f"{rid[:-6]}.{rid[-5:-2]}"
        ms = {}
        for label in ("L1", "L2", "L3", "L4", "L5"):
            ms[label] = workflow._peek_level_manifest(
                os.path.join(tree, label, region, bundle + ".zip"),
                rid,
                label,
            )
            assert ms[label]["schema_version"] == "2.0"

        assert ms["L1"]["kind"] == "standalone"
        assert ms["L1"]["parent"] is None
        for label, parent in (("L2", "L1"), ("L3", "L2"), ("L4", "L3")):
            assert ms[label]["kind"] == "delta"
            assert ms[label]["parent"]["label"] == parent
            assert ms[label]["parent"]["id"] == ms[parent]["id"]
        assert ms["L5"]["kind"] == "standalone"
        assert ms["L5"]["parent"]["id"] == ms["L4"]["id"]
        assert ms["L4"]["files"]["removed"] == ["l2.txt"]

        # the root holds the outlines as GeoParquet, and no tar
        names = _inner_names(tree, "L1", rid)
        assert f"{rid}/gridded_data.nc" in names
        assert f"{rid}/climate_historical.nc" in names
        assert f"{rid}/inversion_flowlines.npz" in names
        assert f"{rid}/outlines.parquet" in names
        assert not any(n.endswith((".pkl", ".tar.gz")) for n in names)

        # a delta ships what its level changed and nothing else
        assert f"{rid}/gridded_data.L3.patch.nc" in _inner_names(tree, "L3", rid)
        assert _inner_names(tree, "L4", rid) == {
            f"{rid}/l4.txt",
            f"{rid}/L4.manifest.json",
        }

    def test_tree_loads_from_disk(self, zip_tree, tmp_path):
        cfg.PATHS["working_dir"] = str(tmp_path / "wd")
        gdir = workflow.gdir_from_tar(
            zip_tree.rid, os.path.join(zip_tree.tree, "L4"))
        for label in ("L1", "L2", "L3", "L4"):
            assert os.path.isfile(
                os.path.join(gdir.dir, f"{label}.manifest.json")
            )
        assert os.path.isfile(os.path.join(gdir.dir, "l3.txt"))
        assert not os.path.exists(os.path.join(gdir.dir, "l2.txt"))
        assert gdir.read_shapefile("outlines").crs is not None
        assert not glob.glob(os.path.join(gdir.dir, "*.patch.nc"))
        with xr.open_dataset(gdir.get_filepath("gridded_data")) as ds:
            assert_allclose(ds["l3_v"].values, 3.5)


class TestZipServer:
    """End-to-end: init_glacier_directories against a zip server."""

    BASE_URL = "https://fake.example/gdirs/zip/"

    @pytest.fixture
    def served_calls(self, zip_tree, monkeypatch, tmp_path):
        from oggm.utils import _downloads

        server = zip_tree.root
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

    def test_init_level4_and_run(self, served_calls, zip_tree):
        from oggm import tasks

        calls = served_calls
        gdirs = workflow.init_glacier_directories(
            [zip_tree.rid],
            from_prepro_level=4,
            prepro_border=40,
            prepro_rgi_version="62",
            prepro_base_url=self.BASE_URL,
        )
        gdir = gdirs[0]
        # the L4 delta and the chain down to the L1 root, all zip
        assert [c.split("/")[-3] for c in calls] == ["L4", "L3", "L2", "L1"]
        assert all(c.endswith(".zip") for c in calls)

        # a functional glacier directory
        assert gdir.has_file("gridded_data")
        assert gdir.has_file("climate_historical")
        gdf = gdir.read_shapefile("outlines")
        assert gdf.crs is not None
        fls = gdir.read_store("model_flowlines")
        assert len(fls) >= 1

        tasks.run_from_climate_data(
            gdir, ys=1990, ye=1992, output_filesuffix="_ziprun"
        )
        with xr.open_dataset(
            gdir.get_filepath("model_diagnostics", filesuffix="_ziprun")
        ) as ds:
            assert ds.volume_m3.isel(time=-1) > 0

    def test_init_level5_one_download(self, served_calls, zip_tree):
        calls = served_calls
        gdirs = workflow.init_glacier_directories(
            [zip_tree.rid],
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
def range_server(request, zip_tree):
    """A local HTTP server with Range support over the ``zip_tree`` root.

    SimpleHTTPRequestHandler does NOT support Range, so this implements
    just enough: HEAD (size discovery) and single-range GET, recording
    response statuses and bytes served.
    """
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    root = zip_tree.root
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
                # (recorded before the answer is sent: the client can read
                # the stats as soon as it has the answer)
                stats["statuses"].append(404)
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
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
                stats["statuses"].append(206)
                stats["bytes"] += len(body)
                stats["ranges"].append((self.path, start, end))
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                with open(fp, "rb") as f:
                    body = f.read()
                stats["statuses"].append(200)
                stats["bytes"] += len(body)
                stats["ranges"].append((self.path, 0, size - 1))
                self.send_response(200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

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


class TestSingleFetch:
    """Single glaciers out of a bundle via HTTP ranges (mock server)."""

    BUNDLE = "RGI62/b_040/L1/RGI50-11/RGI50-11.008.zip"
    RID = "RGI50-11.00897"

    @pytest.fixture(autouse=True)
    def online(self, range_server, monkeypatch):
        url, _ = range_server
        monkeypatch.setitem(cfg.PARAMS, "has_internet", True)
        monkeypatch.setitem(cfg.PARAMS, "download_url_allowlist", [url])

    def test_fetch_bundle_member(self, range_server, tmp_path, zip_tree):
        from oggm.utils._downloads import fetch_bundle_member

        url, stats = range_server
        stats["statuses"].clear()
        stats["ranges"].clear()

        fp = fetch_bundle_member(
            f"{url}/{self.BUNDLE}", self.RID, str(tmp_path / "member.zip")
        )
        assert fp == str(tmp_path / "member.zip")

        # the same zip as in the bundle on the server
        bundle = os.path.join(zip_tree.root, self.BUNDLE)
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

    def test_fetch_bundle_member_server_without_ranges(
        self, zip_tree, tmp_path, monkeypatch
    ):
        # A server which ignores `Range` answers with the whole bundle:
        # no file, and the caller downloads the bundle
        import threading
        from functools import partial
        from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

        from oggm.utils._downloads import fetch_bundle_member

        class Quiet(SimpleHTTPRequestHandler):
            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(Quiet, directory=zip_tree.root)
        )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        monkeypatch.setitem(cfg.PARAMS, "download_url_allowlist", [url])
        out = str(tmp_path / "member.zip")
        try:
            assert fetch_bundle_member(
                f"{url}/{self.BUNDLE}", self.RID, out) is None
        finally:
            server.shutdown()
            server.server_close()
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


class TestArchiveTask:

    def test_archive_as_task_deletes_the_directory(self, hef_gdir, caplog):
        # Called as a task (not `.unwrapped`), with the default
        # delete=True: nothing is logged into the deleted directory
        gdir_dir = hef_gdir.dir
        with caplog.at_level("WARNING", logger="oggm.utils._workflow"):
            opath = utils.gdir_to_archive(hef_gdir)
        assert os.path.isfile(opath)
        assert not os.path.exists(gdir_dir)
        assert "Could not write to logfile" not in caplog.text

        # and the directory comes back from its zip
        import oggm
        gdir = oggm.GlacierDirectory(
            hef_gdir.rgi_id, base_dir=hef_gdir.base_dir, from_tar=True
        )
        assert gdir.has_file("gridded_data")
        assert gdir.read_shapefile("outlines").crs is not None
