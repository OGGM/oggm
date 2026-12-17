"""Pytest fixtures to be used in other test modules"""
import copy
import os
import shutil
import logging
import getpass
import tempfile
import threading
from functools import wraps

import numpy as np
import pytest
import shapely.geometry as shpg
import matplotlib.pyplot as plt

from oggm import cfg, tasks
from oggm.exceptions import DownloadOutageError
from oggm.core import flowline
from oggm.tests.funcs import init_hef
from oggm import utils
from oggm.utils import mkdir
from oggm.utils import _downloads
from oggm.tests import HAS_MPL_FOR_TESTS, HAS_INTERNET
from oggm.workflow import reset_multiprocessing

logger = logging.getLogger(__name__)


def pytest_configure(config):
    for marker in ["slow", "download", "creds", "internet", "test_env",
                   "graphic", "static_map"]:
        config.addinivalue_line("markers", marker)
    if os.environ.get("PYTEST_XDIST_WORKER") and os.name == "posix":
        # xdist workers share the download cache and the sample data, so
        # they need a lock across processes
        lock_file = os.path.join(tempfile.gettempdir(),
                                 "oggm_xdist_download_%s.lock"
                                 % getpass.getuser())
        utils.set_lock(_FileLock(lock_file))


class _FileLock:
    """A lock shared by all processes on the machine, through flock on a
    file (the lock is released if a process dies)."""

    def __init__(self, path):
        self.path = path
        self._thread_lock = threading.Lock()
        self._fh = None

    def __enter__(self):
        import fcntl
        self._thread_lock.acquire()
        try:
            self._fh = open(self.path, "a")
            fcntl.flock(self._fh, fcntl.LOCK_EX)
        except BaseException:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            self._thread_lock.release()
            raise
        return self

    def __exit__(self, *exc):
        import fcntl
        try:
            fcntl.flock(self._fh, fcntl.LOCK_UN)
            self._fh.close()
        finally:
            self._fh = None
            self._thread_lock.release()


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="Run slow tests")
    parser.addoption("--run-download", action="store_true", default=False,
                     help="Run download tests")
    parser.addoption("--run-creds", action="store_true", default=False,
                     help="Run download tests requiring credentials")
    parser.addoption("--run-test-env", metavar="ENVNAME", default="",
                     help="Run only specified test env")
    parser.addoption("--no-run-internet", action="store_true", default=False,
                     help="Don't run any tests accessing the internet")


def pytest_collection_modifyitems(config, items):
    use_internet = HAS_INTERNET and not config.getoption("--no-run-internet")
    skip_slow = not config.getoption("--run-slow")
    skip_download = not use_internet or not config.getoption("--run-download")
    skip_cred = skip_download or not config.getoption("--run-creds")
    run_test_env = config.getoption("--run-test-env")
    skip_static = (("STATIC_MAP_API_KEY" not in os.environ) or
                   (not os.environ.get("STATIC_MAP_API_KEY")))

    slow_marker = pytest.mark.skip(reason="need --run-slow option to run")
    download_marker = pytest.mark.skip(reason="need --run-download option to "
                                              "run, internet access is "
                                              "required")
    cred_marker = pytest.mark.skip(reason="need --run-creds option to run, "
                                          "internet access is required")
    internet_marker = pytest.mark.skip(reason="internet access is required")
    static_marker = pytest.mark.skip(reason="requires STATIC_MAP_API_KEY env variable")
    test_env_marker = pytest.mark.skip(reason="only test_env=%s tests are run"
                                              % run_test_env)
    graphic_marker = pytest.mark.skip(reason="requires mpl V1.5+ and "
                                             "pytest-mpl")

    if run_test_env:
        # CI runs every job with --run-test-env, which skips the tests
        # without a test_env marker: they would never run anywhere (#2058)
        missing = [item.nodeid for item in items
                   if item.get_closest_marker("test_env") is None]
        if missing:
            raise pytest.UsageError(
                "These tests have no test_env marker, so --run-test-env "
                "skips them and they never run in CI. Add "
                "@pytest.mark.test_env(...) to them (or a module-level "
                "pytestmark):\n  " + "\n  ".join(missing))

    for item in items:
        if skip_slow and "slow" in item.keywords:
            item.add_marker(slow_marker)
        if skip_download and "download" in item.keywords:
            item.add_marker(download_marker)
        if skip_cred and "creds" in item.keywords:
            item.add_marker(cred_marker)
        if skip_static and "static_map" in item.keywords:
            item.add_marker(static_marker)
        if not use_internet and "internet" in item.keywords:
            item.add_marker(internet_marker)

        if run_test_env:
            test_env = item.get_closest_marker("test_env")
            if not test_env or test_env.args[0] != run_test_env:
                item.add_marker(test_env_marker)

        if "graphic" in item.keywords:
            def wrap_graphic_test(test):
                @wraps(test)
                def test_wrapper(*args, **kwargs):
                    try:
                        return test(*args, **kwargs)
                    finally:
                        plt.close()
                return test_wrapper
            item.obj = wrap_graphic_test(item.obj)

            if not HAS_MPL_FOR_TESTS:
                item.add_marker(graphic_marker)


"""
Label failures caused by a download outage and name them in the
terminal summary and the GitHub Actions report. If every failure was an
outage, the exit code changes to 75. This is piped to GitHub Actions to
distinguish infrastructure outages from test failures.

The outage is stored in the test report (``user_properties``), not in
the config: with pytest-xdist the tests run in the workers, while the
exit code and the summary are made by the controller, which only gets
the reports.
"""
# user_properties key, value is (nodeid, url, detail, probable)
_OUTAGE_PROPERTY = "oggm_download_outage"


def _failures(config):
    """Return the nodeids of every failed test, and the outage entries.

    Read from the reports collected by the terminal reporter, which
    also gets the reports of the xdist workers.
    """
    failed, outages = set(), []
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None or hasattr(config, "workerinput"):
        # no reporter, or an xdist worker: the controller reports
        return failed, outages
    for key in ("failed", "error"):
        for rep in reporter.stats.get(key, []):
            if not rep.failed:
                continue
            failed.add(rep.nodeid)
            for name, value in getattr(rep, "user_properties", ()):
                if name == _OUTAGE_PROPERTY:
                    outages.append(tuple(value))
    return failed, outages


def _find_outage(exc: BaseException | None) -> DownloadOutageError | None:
    """Return the first DownloadOutageError in an exception's chain.

    Follows ``__cause__``, then ``__context__``. Exceptions already seen
    are tracked by ``id`` so a cyclic chain cannot loop forever.
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, DownloadOutageError):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Record the size of ``_downloads.OUTAGES`` before the test starts.

    ``pytest_runtest_makereport`` reads ``item._outages_before`` to tell
    whether the test appended an outage.
    """
    item._outages_before = len(_downloads.OUTAGES)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Label a failed test as a download outage.

    Only failures in setup or call are labelled, so a teardown failure
    keeps the run's exit code at 1. A failure is a direct outage if a
    ``DownloadOutageError`` is in its exception chain, and a probable
    outage if ``_downloads.OUTAGES`` grew during the test, e.g. when
    ``continue_on_error`` swallowed the error and the test failed later.
    """
    rep = yield
    if not rep.failed or call.when not in ("setup", "call"):
        return rep
    err = _find_outage(call.excinfo.value)
    if err is not None:
        entry = (
            item.nodeid,
            err.url,
            f"{err.attempts} attempts: {err.last_error}",
            False,
        )
    elif len(_downloads.OUTAGES) > getattr(item, "_outages_before", 0):
        # continue_on_error logged the outage and the test failed later
        entry = (item.nodeid, *_downloads.OUTAGES[-1], True)
    else:
        return rep
    # a new list: rep.user_properties is the item's list, shared with the
    # item's other reports
    rep.user_properties = [*rep.user_properties, (_OUTAGE_PROPERTY, entry)]
    rep.sections.append(("INFRA OUTAGE", _outage_line(entry)))
    return rep


def _outage_line(entry: tuple[str, str, str, bool]) -> str:
    """Format an ``_OUTAGES`` entry as ``[probable: ]url: detail``."""
    nodeid, url, detail, probable = entry
    return f"{'probable: ' if probable else ''}{url}: {detail}"


def pytest_terminal_summary(terminalreporter):
    """Report labelled outages at the end of the run.

    Under ``GITHUB_ACTIONS``, each outage is written as an ``::error``
    annotation, otherwise as an ``INFRA OUTAGE`` section. If
    ``GITHUB_STEP_SUMMARY`` is set, a table of outages is appended to
    that file as well.
    """
    _, outages = _failures(terminalreporter.config)
    if not outages:
        return
    if os.environ.get("GITHUB_ACTIONS"):
        for nodeid, url, _, _ in outages:
            terminalreporter.write_line(
                f"::error title=Download outage::{nodeid}: {url}"
            )
    else:
        terminalreporter.section("INFRA OUTAGE")
        for entry in outages:
            terminalreporter.write_line(f"{entry[0]}: {_outage_line(entry)}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(
                "\n### Download outages\n\n"
                "| Test | URL | Detail | Probable |\n|---|---|---|---|\n"
            )
            for nodeid, url, detail, probable in outages:
                detail = detail.replace("|", "\\|")
                f.write(
                    f"| `{nodeid}` | {url} | {detail} | "
                    f"{'yes' if probable else 'no'} |\n"
                )


def pytest_sessionfinish(session, exitstatus):
    """Exit with ``os.EX_TEMPFAIL`` (75) if every failure was an outage.

    The run still fails, but CI can tell an infrastructure outage from a
    test failure. Any other exit status is left alone.
    """
    failed, outages = _failures(session.config)
    labelled = {e[0] for e in outages}
    if exitstatus == 1 and failed and failed <= labelled:
        # 75, if this is changed, also change the check in ci/run_tests.sh
        session.exitstatus = os.EX_TEMPFAIL


@pytest.fixture(scope='function', autouse=True)
def restore_oggm_cfg():
    """Ensures a test cannot pollute cfg for other tests running after it"""
    old_cfg = cfg.pack_config()
    reset_multiprocessing()
    yield
    cfg.unpack_config(old_cfg)


@pytest.fixture(scope='class', autouse=True)
def restore_oggm_class_cfg():
    """Ensures a test-class cannot pollute cfg for other tests running after it"""
    old_cfg = cfg.pack_config()
    yield
    cfg.unpack_config(old_cfg)


@pytest.fixture(autouse=True)
def patch_data_urls():
    """This makes sure we never download the big files with our tests"""
    url = 'https://cluster.klima.uni-bremen.de/~oggm/test_climate/'

    basenames = {
        'ERA5': {
            'inv': 'era5/monthly/v1.2/flattened/era5_glacier_invariant_flat_v2026.01.14.nc',
            'pre': 'era5/monthly/v1.2/flattened/era5_tp_global_monthly_1940_2025_flat_glaciers_v2026.01.14.nc',
            'tmp': 'era5/monthly/v1.2/flattened/era5_t2m_global_monthly_1940_2025_flat_glaciers_v2026.01.14.nc'
        },
        'ERA5L': {
            'inv': 'era5-land/monthly/v1.0/era5_land_invariant_flat.nc',
            'pre': 'era5-land/monthly/v1.0/era5_land_monthly_prcp_1981-2018_flat'
                   '.nc',
            'tmp': 'era5-land/monthly/v1.0/era5_land_monthly_t2m_1981-2018_flat.nc'
        },
        'CERA': {
            'inv': 'cera-20c/monthly/v1.0/cera-20c_invariant.nc',
            'pre': 'cera-20c/monthly/v1.0/cera-20c_pcp_1901-2010.nc',
            'tmp': 'cera-20c/monthly/v1.0/cera-20c_t2m_1901-2010.nc'
        },
        'ERA5dr': {
            'inv': 'era5/monthly/vdr/ERA5_geopotential_monthly.nc',
            'lapserates': 'era5/monthly/vdr/ERA5_lapserates_monthly.nc',
            'tmp': 'era5/monthly/vdr/ERA5_temp_monthly.nc',
            'tempstd': 'era5/monthly/vdr/ERA5_tempstd_monthly.nc',
            'pre': 'era5/monthly/vdr/ERA5_totalprecip_monthly.nc',
        }
    }
    old_do_log = cfg.PARAMS.do_log
    cfg.PARAMS.do_log = False
    cfg.PARAMS['gswp3_w5e5_server'] = url
    cfg.PARAMS['cru_server'] = url + 'cru/'
    cfg.PARAMS['cru_base'] = 'cru_ts3.23.1901.2014.{}.dat.nc'
    cfg.PARAMS['histalp_server'] = url + 'histalp/'
    cfg.PARAMS['ecmwf_server'] = url
    cfg.PARAMS['ecmwf_basenames'] = basenames
    cfg.PARAMS.do_log = old_do_log


@pytest.fixture(autouse=True)
def patch_download_url_allowlist():

    old_do_log = cfg.PARAMS.do_log
    cfg.PARAMS.do_log = False
    cfg.PARAMS['download_url_allowlist'] = [
        'github',
        'cluster.klima.uni-bremen.de/~oggm/ref_mb_params/',
        'cluster.klima.uni-bremen.de/~oggm/test_gdirs/',
        'cluster.klima.uni-bremen.de/~oggm/demo_gdirs/',
        'cluster.klima.uni-bremen.de/~oggm/test_climate/',
        'cluster.klima.uni-bremen.de/~oggm/test_files/',
        'klima.uni-bremen.de/~oggm/climate/cru/cru_cl2.nc.zip',
        'klima.uni-bremen.de/~oggm/geodetic_ref_mb',
        'klima.uni-bremen.de/~oggm/g2ti',
        'klima.uni-bremen.de/~oggm/ice_thickness/iceboost_v2/',
        'RGI2000-v7.0-regions.zip',
    ]
    cfg.PARAMS.do_log = old_do_log


@pytest.fixture()
def dummy_constant_bed():
    dx = 1.

    hmax = 3000.
    hmin = 1000.
    nx = 200
    map_dx = 100.
    widths = 3.

    surface_h = np.linspace(hmax, hmin, nx)
    bed_h = surface_h
    widths = surface_h * 0. + widths
    coords = np.arange(0, nx - 0.5, 1)
    line = shpg.LineString(np.vstack([coords, coords * 0.]).T)
    return [flowline.RectangularBedFlowline(line, dx, map_dx, surface_h,
                                            bed_h, widths)]


def _setup_case_dir(call, tmp_path_factory):
    # mktemp because it numbers directories to avoid collisions
    return str(tmp_path_factory.mktemp(call.__name__))


def _teardown_case_dir(casedir):
    if os.path.exists(casedir):
        shutil.rmtree(casedir)


@pytest.fixture(scope='function')
def case_dir(request, tmp_path_factory):
    """Provides a unique temporary directory named after the
    current test function.

    As a function-scoped fixture, a new directory is created for each
    function that uses this and then cleaned up when the case completes.
    """
    cd = _setup_case_dir(request.function, tmp_path_factory)
    yield cd
    _teardown_case_dir(cd)


@pytest.fixture(scope='class')
def class_case_dir(request, tmp_path_factory):
    """Provides a unique temporary directory named after the current
    test class.

    As a class-scoped fixture, a class directory is
    created once for the current class and used by each test inside it.
    It is cleaned up when the all the cases in the class complete.
    """
    # pytest scopes module-level tests per function as they're not
    # inside a class, so each test resets the directory
    cd = _setup_case_dir(request.cls or request.module, tmp_path_factory)
    yield cd
    _teardown_case_dir(cd)


@pytest.fixture(scope="session")
def hef_base_dir(tmp_path_factory):
    """Provides the directory the HEF base fixtures build into.

    A fresh temporary directory per session, so every session starts from
    a new build. Builds are keyed by the init_hef arguments, so each
    variant is built once and reused by later modules.
    """
    return str(tmp_path_factory.mktemp("hef_base"))


# The cfg set by init_hef, per HEF directory (see _init_hef)
_HEF_CFG = {}


def _module_border(request):
    """The DOM_BORDER of the test module, 40 if it has none."""
    border = getattr(request.module, 'DOM_BORDER', None)
    return 40 if border is None else border


def _init_hef(**kwargs):
    """Runs init_hef and keeps the cfg it sets, for the class copies.

    init_hef sets the cfg of the HEF directories, but the base fixtures run
    it only once per module, and the cfg is restored after each class
    (restore_oggm_class_cfg). The class copies (_copy_hef_gdir) therefore
    apply this cfg themselves, whatever ran before them.
    """
    gdir = init_hef(**kwargs)
    _HEF_CFG[gdir.dir] = cfg.pack_config()
    return gdir


def _copy_hef_gdir(gdir_base, class_case_dir):
    """Copies a HEF base directory for a test class, with its cfg."""
    cfg.unpack_config(_HEF_CFG[gdir_base.dir])
    return tasks.copy_to_basedir(gdir_base, base_dir=class_case_dir,
                                 setup='all')


@pytest.fixture(scope='module')
def hef_gdir_base(request, hef_base_dir):
    """ Provides an initialized Hintereisferner glacier directory.
        As a module fixture, the initialization is run only once per test
        module that uses it.
        IMPORTANT: To preserve a constant starting condition, hef_gdir_base
        should almost never be directly injected into a test case. Test cases
        should use the below hef_gdir fixture to provide a directory that has
        been copied into an ephemeral case directory, with the cfg of
        init_hef.
    """
    return _init_hef(border=_module_border(request), base_dir=hef_base_dir)


@pytest.fixture(scope="module")
def hef_copy_gdir_base(request, hef_base_dir):
    """same as hef_gdir but with another RGI ID (for workflow testing)"""
    return _init_hef(border=_module_border(request),
                     rgi_id="RGI50-11.99999", base_dir=hef_base_dir)


@pytest.fixture(scope="module")
def hef_elev_gdir_base(request, hef_base_dir):
    """ Same as hef_gdir, but with elevation bands instead of centerlines.
        Further, also a different RGI ID so that a unique directory is created
        (as the RGI ID defines the final folder name) and to have no
        collisions with hef_gdir
    """
    return _init_hef(border=_module_border(request),
                     flowline_type="elevation_bands",
                     rgi_id="RGI50-11.99998", base_dir=hef_base_dir)


@pytest.fixture(scope="module")
def hef_unrounded_gdir_base(hef_base_dir):
    """Same as hef_gdir_base, but with an unrounded topo_smoothed, which
    the image comparison tests were set up with.
    """
    return _init_hef(round_smoothed_dem=False, base_dir=hef_base_dir)


@pytest.fixture(scope='class')
def hef_gdir(hef_gdir_base, class_case_dir):
    """ Provides a copy of the base Hintereisenferner glacier directory in
        a case directory specific to the current test class. All cases in
        the test class will use the same copy of this glacier directory.
        Also sets the cfg of init_hef for the class: a class using two of
        these copies gets the cfg of the last one set up.
    """
    return _copy_hef_gdir(hef_gdir_base, class_case_dir)


@pytest.fixture(scope='class')
def hef_copy_gdir(hef_copy_gdir_base, class_case_dir):
    """Same as hef_gdir but with another RGI ID (for testing)
    """
    return _copy_hef_gdir(hef_copy_gdir_base, class_case_dir)


@pytest.fixture(scope='class')
def hef_elev_gdir(hef_elev_gdir_base, class_case_dir):
    """ Same as hef_gdir but with elevation bands instead of centerlines.
    """
    return _copy_hef_gdir(hef_elev_gdir_base, class_case_dir)


@pytest.fixture(scope="class")
def hef_unrounded_gdir(hef_unrounded_gdir_base, class_case_dir):
    """Same as hef_gdir but with an unrounded topo_smoothed."""
    return _copy_hef_gdir(hef_unrounded_gdir_base, class_case_dir)


@pytest.fixture(scope="session")
def rgi62_itmix_df():
    """Provides a reference to the rgi62_itmix_df for the entire test session.

    Named after the current git revision.
    As a session-scoped fixture, this will only be created once and
    then injected to each test that depends on it.
    """
    dl_path = "https://cluster.klima.uni-bremen.de/~oggm/g2ti/rgi62_itmix_df_v20260617.parquet"
    return utils.file_downloader(dl_path)
