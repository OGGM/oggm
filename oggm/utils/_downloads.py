"""Automated data download and IO."""

# Builtins
import glob
import io
import os
import gzip
import bz2
import hashlib
import shutil
import zipfile
import sys
import csv
import math
import logging
from functools import partial, wraps
import time
import fnmatch
from collections.abc import Callable
import urllib.request
import urllib.error
from urllib.parse import urlparse
import socket
import multiprocessing
from netrc import netrc
import ftplib
import ssl
import tarfile
import json
import warnings
from pathlib import Path

# External libs
import pandas as pd
import numpy as np
import shapely.geometry as shpg
import requests
import urllib3

# Optional libs
try:
    import geopandas as gpd
except ImportError:
    pass
try:
    import salem
    from salem import wgs84
except ImportError:
    pass
try:
    import rasterio
    from rasterio.merge import merge as merge_tool
except ImportError:
    pass

# Locals
import oggm.cfg as cfg
from oggm.exceptions import (InvalidParamsError, NoInternetException,
                             DownloadVerificationFailedException,
                             DownloadCredentialsMissingException,
                             HttpDownloadError, HttpContentTooShortError,
                             InvalidDEMError, FTPSDownloadError,
                             DownloadOutageError)

# Python 3.12+ gives a deprecation warning if TarFile.extraction_filter is None.
# https://docs.python.org/3.12/library/tarfile.html#tarfile-extraction-filter
if hasattr(tarfile, "fully_trusted_filter"):
    tarfile.TarFile.extraction_filter = staticmethod(tarfile.fully_trusted_filter)  # type: ignore

# Module logger
logger = logging.getLogger('.'.join(__name__.split('.')[:-1]))

# Github repository and commit hash/branch name/tag name on that repository
# The given commit will be downloaded from github and used as source for
# all sample data
SAMPLE_DATA_GH_REPO = 'OGGM/oggm-sample-data'
SAMPLE_DATA_COMMIT = '8fdc5136fe1af6cdaa6d13043fdbc7fac94e2bbc'

# Recommended url for runs
DEFAULT_BASE_URL = ('https://cluster.klima.uni-bremen.de/~oggm/gdirs/oggm_v1.6/'
                    'L3-L5_files/2025.6/elev_bands/W5E5/per_glacier_spinup/')

# Web mercator proj constants
WEB_N_PIX = 256
WEB_EARTH_RADUIS = 6378137.

DEM_SOURCES = ['GIMP', 'ARCTICDEM', 'RAMP', 'TANDEM', 'AW3D30', 'MAPZEN', 'DEM3',
               'ASTER', 'SRTM', 'REMA', 'ALASKA', 'COPDEM30', 'COPDEM90', 'NASADEM']
DEM_SOURCES_PER_GLACIER = None

_RGI_METADATA = dict()

DEM3REG = {
    'ISL': [-25., -13., 63., 67.],  # Iceland
    'SVALBARD': [9., 35.99, 75., 84.],
    'JANMAYEN': [-10., -7., 70., 72.],
    'FJ': [36., 68., 79., 90.],  # Franz Josef Land
    'FAR': [-8., -6., 61., 63.],  # Faroer
    'BEAR': [18., 20., 74., 75.],  # Bear Island
    'SHL': [-3., 0., 60., 61.],  # Shetland
    # Antarctica tiles as UTM zones, large files
    '01-15': [-180., -91., -90, -60.],
    '16-30': [-91., -1., -90., -60.],
    '31-45': [-1., 89., -90., -60.],
    '46-60': [89., 189., -90., -60.],
    # Greenland tiles
    'GL-North': [-72., -11., 76., 84.],
    'GL-West': [-62., -42., 64., 76.],
    'GL-South': [-52., -40., 59., 64.],
    'GL-East': [-42., -17., 64., 76.]
}

# Function
tuple2int = partial(np.array, dtype=np.int64)

lock = None

# Cache of the resolved bundle layout per prepro url: maps a resolved prepro
# url to "new" (100-glacier bundles) or "old" (1000-glacier bundles), so we
# don't re-probe (and 404) the new-format url for every glacier of a legacy
# dataset. Populated only on a confirmed download (see _get_prepro_gdir_unlocked).
_prepro_bundle_format = {}


def mkdir(path, reset=False):
    """Checks if directory exists and if not, create one.

    Parameters
    ----------
    reset: erase the content of the directory if exists

    Returns
    -------
    the path
    """

    if reset and os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    return path


def del_empty_dirs(s_dir):
    """Delete empty directories."""
    b_empty = True
    for s_target in os.listdir(s_dir):
        s_path = os.path.join(s_dir, s_target)
        if os.path.isdir(s_path):
            if not del_empty_dirs(s_path):
                b_empty = False
        else:
            b_empty = False
    if b_empty:
        os.rmdir(s_dir)
    return b_empty


def findfiles(root_dir, endswith):
    """Finds all files with a specific ending in a directory

    Parameters
    ----------
    root_dir : str
       The directory to search fo
    endswith : str
       The file ending (e.g. '.hgt'

    Returns
    -------
    the list of files
    """
    out = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in [f for f in filenames if f.endswith(endswith)]:
            out.append(os.path.join(dirpath, filename))
    return out


def get_lock():
    """Get multiprocessing lock."""
    global lock
    if lock is None:
        # Global Lock
        if cfg.PARAMS.get('use_mp_spawn', False):
            lock = multiprocessing.get_context('spawn').Lock()
        else:
            lock = multiprocessing.Lock()
    return lock


def set_lock(new_lock):
    """Set the lock returned by get_lock(), e.g. one shared by processes.

    Use this rather than assigning ``utils.lock``: that only rebinds the
    name re-exported in ``oggm.utils``, and get_lock() would not see it.
    """
    global lock
    lock = new_lock


def _call_dl_func(dl_func, cache_path):
    """Helper so the actual call to downloads can be overridden
    """
    return dl_func(cache_path)


def _is_complete(path: str) -> bool:
    """Check if an archive is complete.

    Only ``.zip`` and ``.tar`` files are checked. Every other file,
    including ``.tar.gz``, ``.gz``, and ``.tif``, is assumed complete.

    Parameters
    ----------
    path : str
        The path to the file.

    Returns
    -------
    bool
        False for a truncated zip or tar file, True otherwise.
    """
    # TODO: extend to gzip, parquet, tif, and netCDF files.
    if path.endswith(".zip"):
        return zipfile.is_zipfile(path)
    if path.endswith(".tar"):
        if os.path.getsize(path) < 1024:
            return False
        with open(path, "rb") as f:
            f.seek(-1024, os.SEEK_END)
            return f.read() == bytes(1024)
    return True

_CACHE_MAX_AGE = 24 * 3600  # Set high enough to not delete an ongoing download


def _delete_stale_cache(path: str) -> None:
    """Delete stale temporary files from the cache.

    Catches files left over from ``SIGKILL`` or OOM kill. Age is
    measured from the last write.

    Parameters
    ----------
    path : str
        The path to the cached file.
    """
    cutoff = time.time() - _CACHE_MAX_AGE
    for tmp in glob.glob(glob.escape(path) + ".tmp*"):
        try:
            if os.path.getmtime(tmp) < cutoff:
                os.remove(tmp)
        except OSError:
            # another process got there first
            pass


def _is_cache_hit(path: str) -> bool:
    """Check if a cached file exists and is complete.

    If a file is truncated or not cached, this will log a warning and
    return False to indicate the file should be redownloaded.

    Parameters
    ----------
    path : str
        The path to the cached file.

    Returns
    -------
    bool
        True if the file exists and passes :py:func:`_is_complete`.
    """
    if not os.path.isfile(path):
        return False
    if _is_complete(path):
        return True
    logger.warning(f"Cached file {path} is truncated, downloading it again.")
    return False


def _cache_dirs() -> tuple[str, bool, str, bool]:
    """The folders of the download cache.

    Returns
    -------
    tuple
        ``(cache_dir, cache_ro, fb_cache_dir, check_fb_dir)``: the cache
        directory and whether it is read-only, the fallback cache
        directory (written to when the cache is read-only), and whether
        only the sample data may be written to the fallback directory.

    Raises
    ------
    InvalidParamsError
        If there is no cache directory and no working directory.
    """
    cache_dir = cfg.PATHS['dl_cache_dir']
    cache_ro = cfg.PARAMS['dl_cache_readonly']

    # A lot of logic below could be simplified but it's also not too important
    wd = cfg.PATHS.get('working_dir')
    if wd:
        # this is for real runs
        fb_cache_dir = os.path.join(wd, 'cache')
        check_fb_dir = False
    else:
        # Nothing have been set up yet, this is bad - find a place to write
        # This should happen on read-only cluster only but still
        wd = os.environ.get('OGGM_WORKDIR')
        if wd is not None and os.path.isdir(wd):
            fb_cache_dir = os.path.join(wd, 'cache')
        else:
            fb_cache_dir = os.path.join(cfg.CACHE_DIR, 'cache')
        check_fb_dir = True

    if not cache_dir:
        # Defaults to working directory: it must be set!
        if not cfg.PATHS['working_dir']:
            raise InvalidParamsError("Need a valid PATHS['working_dir']!")
        cache_dir = fb_cache_dir
        cache_ro = False

    return cache_dir, cache_ro, fb_cache_dir, check_fb_dir


def _cached_file(url: str) -> str | None:
    """The path of a URL's file in the download cache, if it is there.

    Only looks: nothing is downloaded and nothing is written.

    Returns
    -------
    str | None
        The path to the complete cached file, or None.
    """
    try:
        cache_dir, _, fb_cache_dir, _ = _cache_dirs()
    except InvalidParamsError:
        return None
    name = _get_url_cache_name(url)
    for d in (fb_cache_dir, cache_dir):
        path = os.path.join(d, name)
        if _is_cache_hit(path):
            return path
    return None


def _cached_download_helper(
    cache_obj_name: str,
    dl_func: Callable[[str], str | None],
    reset: bool = False,
) -> str | None:
    """Get the path to a cached file, downloading it if it isn't cached.

    Takes care of checking if the file is already cached. Only calls the
    actual download function when no cached version exists or if the
    file is truncated (see :py:func:`_is_cache_hit`).

    Parameters
    ----------
    cache_obj_name : str
        The file's path relative to the cache directory.
    dl_func : callable
        Called with the temporary path to write to. Returns the path it
        wrote to.
    reset : bool, default False
        Download the file even if it's already cached.

    Returns
    -------
    str | None
        The path to the cached file. If ``dl_func`` returns anything
        other than the temporary path, including ``None``, that value is
        returned as-is and nothing is moved into the cache.

    Raises
    ------
    InvalidParamsError
        If no working directory is set, or if a read-only global cache
        would be bypassed for anything but the sample data.
    NoInternetException
        If a download is needed and ``cfg.PARAMS['has_internet']`` is
        False.
    Exception
        Anything ``dl_func`` raises propagates once the temporary file
        is removed.
    """
    cache_dir, cache_ro, fb_cache_dir, check_fb_dir = _cache_dirs()

    fb_path = os.path.join(fb_cache_dir, cache_obj_name)
    if not reset and _is_cache_hit(fb_path):
        _delete_stale_cache(fb_path)
        return fb_path

    cache_path = os.path.join(cache_dir, cache_obj_name)
    if not reset and _is_cache_hit(cache_path):
        # A job resubmitted soon after a kill re-downloads while its
        # orphan is still young, and every later call is a hit.
        if not cache_ro:
            _delete_stale_cache(cache_path)
        return cache_path

    if cache_ro:
        if check_fb_dir:
            # Add a manual check that we are caching sample data download
            if 'oggm-sample-data' not in fb_path:
                raise InvalidParamsError('Attempting to download something '
                                         'with invalid global settings.')
        cache_path = fb_path

    if not cfg.PARAMS['has_internet']:
        raise NoInternetException("Download required, but "
                                  "`has_internet` is False.")

    mkdir(os.path.dirname(cache_path))
    _delete_stale_cache(cache_path)

    # so a killed process can never leave a truncated file in cache, and
    # prevent concurrent downloads by using the pid
    tmp_path = f"{cache_path}.tmp{os.getpid()}"
    try:
        dl_path = _call_dl_func(dl_func, tmp_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    if dl_path == tmp_path:
        os.replace(tmp_path, cache_path)
        return cache_path
    return dl_path


def _requests_urlretrieve(
    url: str,
    path: str,
    reporthook: Callable[[int, int, int], None] | None,
    auth: tuple[str, str] | None = None,
    timeout: float | None = None,
) -> None:
    """Implement the required features of urlretrieve on top of requests.

    Parameters
    ----------
    url : str
        The URL to download.
    path : str
        The local path to write to.
    reporthook : callable or None
        Called with ``(chunk_count, chunk_size, total_size)`` after each
        chunk. ``total_size`` is -1 if the server sends no
        Content-Length.
    auth : tuple of (str, str), optional
        Username and password.
    timeout : float, optional
        Timeout in seconds, passed to ``requests.get``.

    Raises
    ------
    HttpDownloadError
        On any status other than 200.
    HttpContentTooShortError
        If the body is shorter than its Content-Length or the connection
        drops mid-body (``ChunkedEncodingError``).
    requests.ReadTimeout
        If the response or its body stalls past the read timeout.
        ``requests`` reports a stall in the body as a plain
        ``ConnectionError``, which is converted back here.
    requests.ConnectionError
        If the host can't be reached, or on an SSL error, including one
        raised mid-body.
    """

    chunk_size = 128 * 1024
    chunk_count = 0

    with requests.get(url, stream=True, auth=auth, timeout=timeout) as r:
        if r.status_code != 200:
            raise HttpDownloadError(r.status_code, url)
        r.raise_for_status()

        size = r.headers.get('content-length') or -1
        size = int(size)

        if reporthook:
            reporthook(chunk_count, chunk_size, size)

        with open(path, 'wb') as f:
            try:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    f.write(chunk)
                    chunk_count += 1
                    if reporthook:
                        reporthook(chunk_count, chunk_size, size)
            except requests.exceptions.ChunkedEncodingError as err:
                # only one retry because urllib3 enforces Content-Length
                raise HttpContentTooShortError(url) from err
            except requests.exceptions.ConnectionError as err:
                # Anything else here is an SSLError (host-level)
                cause = err.args[0] if err.args else None
                if isinstance(cause, urllib3.exceptions.ReadTimeoutError):
                    raise requests.ReadTimeout(
                        *err.args, request=err.request, response=r
                    ) from err
                raise
            n_bytes = f.tell()

        if n_bytes < size:
            raise HttpContentTooShortError(url)


def _classic_urlretrieve(
    url: str,
    path: str,
    reporthook: Callable[[int, int, int], None] | None,
    auth: tuple[str, str] | None = None,
    timeout: float | None = None,
) -> None:
    """Thin wrapper around urllib's urlretrieve.

    Parameters
    ----------
    url : str
        The URL to download.
    path : str
        The local path to write to.
    reporthook : callable or None
        Called with ``(chunk_count, chunk_size, total_size)`` after each
        chunk. ``total_size`` is -1 if the server sends no
        Content-Length.
    auth : tuple of (str, str), optional
        Username and password.
    timeout : float, optional
        Timeout in seconds, passed to ``requests.get``.

    Raises
    ------
    HttpDownloadError
        On an HTTP error status.
    HttpContentTooShortError
        If the body is shorter than its Content-Length
        (``urllib.error.ContentTooShortError``).
    """

    ourl = url
    if auth:
        u = urlparse(url)
        if '@' not in u.netloc:
            netloc = auth[0] + ':' + auth[1] + '@' + u.netloc
            url = u._replace(netloc=netloc).geturl()

    old_def_timeout = socket.getdefaulttimeout()
    if timeout is not None:
        socket.setdefaulttimeout(timeout)

    try:
        urllib.request.urlretrieve(url, path, reporthook)
    except urllib.error.HTTPError as e:
        raise HttpDownloadError(e.code, ourl)
    except urllib.error.ContentTooShortError:
        raise HttpContentTooShortError(ourl)
    finally:
        socket.setdefaulttimeout(old_def_timeout)


class ImplicitFTPTLS(ftplib.FTP_TLS):
    """ FTP_TLS subclass that automatically wraps sockets in SSL to support
        implicit FTPS.

        Taken from https://stackoverflow.com/a/36049814
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sock = None

    @property
    def sock(self):
        """Return the socket."""
        return self._sock

    @sock.setter
    def sock(self, value):
        """When modifying the socket, ensure that it is ssl wrapped."""
        if value is not None and not isinstance(value, ssl.SSLSocket):
            value = self.context.wrap_socket(value)
        self._sock = value


def url_exists(url):
    """Checks if a given a URL exists or not."""
    request = requests.get(url)
    return request.status_code < 400


def _ftps_retrieve(url, path, reporthook, auth=None, timeout=None):
    """ Wrapper around ftplib to download from FTPS server
    """

    if not auth:
        raise DownloadCredentialsMissingException('No authentication '
                                                  'credentials given!')

    upar = urlparse(url)

    # Decide if Implicit or Explicit FTPS is used based on the port in url
    if upar.port == 990:
        ftps = ImplicitFTPTLS()
    elif upar.port == 21:
        ftps = ftplib.FTP_TLS()

    try:
        # establish ssl connection
        ftps.connect(host=upar.hostname, port=upar.port, timeout=timeout)
        ftps.login(user=auth[0], passwd=auth[1])
        ftps.prot_p()

        logger.info('Established connection %s' % upar.hostname)

        # meta for progress bar size
        count = 0
        total = ftps.size(upar.path)
        bs = 12*1024

        def _ftps_progress(data):
            outfile.write(data)
            nonlocal count
            count += 1
            reporthook(count, count*bs, total)

        with open(path, 'wb') as outfile:
            ftps.retrbinary('RETR ' + upar.path, _ftps_progress, blocksize=bs)

    except (ftplib.error_perm, socket.timeout, socket.gaierror) as err:
        raise FTPSDownloadError(err)
    finally:
        ftps.close()


def _get_url_cache_name(url):
    """Returns the cache name for any given url.
    """

    res = urlparse(url)
    return res.netloc.split(':', 1)[0] + res.path


def _assert_url_in_allowlist(url):
    """Fail if a URL is not in the optional download allowlist."""

    allowlist = cfg.PARAMS.get('download_url_allowlist')
    if not allowlist:
        return

    if isinstance(allowlist, str):
        allowlist = [allowlist]

    if any(entry in url for entry in allowlist):
        return

    raise InvalidParamsError('URL is not in cfg.PARAMS["download_url_allowlist"]: '
                             f'{url}')


def oggm_urlretrieve(
    url: str,
    cache_obj_name: str | None = None,
    reset: bool = False,
    reporthook: Callable[[int, int, int], None] | None = None,
    auth: tuple[str, str] | None = None,
    timeout: float | None = None,
) -> str | None:
    """Wrapper around urlretrieve, to implement our caching logic.

    Instead of accepting a destination path, it decides where to store
    the file and returns the local path.

    Parameters
    ----------
    url : str
        The URL to download.
    cache_obj_name : str, optional
        The file's path relative to the cache directory. Defaults to the
        URL's host and path.
    reset : bool, default False
        Download the file even if it is cached.
    reporthook : callable, optional
        Progress callback, see :py:func:`_requests_urlretrieve`.
    auth : tuple of (str, str), optional
        Username and password.
    timeout : float, optional
        Timeout in seconds.

    Returns
    -------
    str | None
        The local path to the file.

    Raises
    ------
    InvalidParamsError
        If the URL is not in ``cfg.PARAMS['download_url_allowlist']``.
    DownloadOutageError
        On a cache miss, if the URL or its host failed within the last
        ``_DEAD_HOST_TTL`` seconds (see ``_DEAD_URLS`` and
        ``_DEAD_HOSTS``).
    NoInternetException
        On a cache miss, if ``cfg.PARAMS['has_internet']`` is False.
    HttpDownloadError, HttpContentTooShortError
        From the underlying download, see
        :py:func:`_requests_urlretrieve`.
    requests.ConnectionError, requests.Timeout
        From ``requests``. :py:func:`file_downloader` retries these.
    FTPSDownloadError
        From an ``ftps://`` download.
    """

    _assert_url_in_allowlist(url)

    if cache_obj_name is None:
        cache_obj_name = _get_url_cache_name(url)

    def _dlf(cache_path):
        # here rather than in file_downloader, so cache hits still work.
        # The fast-fail is an outage too, so it is recorded in OUTAGES.
        host = urlparse(url).netloc
        now = time.monotonic()
        dead = (
            host
            if _DEAD_HOSTS.get(host, 0) > now
            else url if _DEAD_URLS.get(url, 0) > now else None
        )
        if dead:
            err = DownloadOutageError(url, 0, f"{dead} failed recently")
            OUTAGES.append((url, str(err)))
            raise err
        logger.info(f"Downloading {url} to {cache_path}...")
        try:
            _requests_urlretrieve(url, cache_path, reporthook, auth, timeout)
        except requests.exceptions.InvalidSchema:
            if 'ftps://' in url:
                _ftps_retrieve(url, cache_path, reporthook, auth, timeout)
            else:
                _classic_urlretrieve(url, cache_path, reporthook, auth,
                                     timeout)
        return cache_path

    return _cached_download_helper(cache_obj_name, _dlf, reset)


def _progress_urlretrieve(url, cache_name=None, reset=False,
                          auth=None, timeout=None):
    """Downloads a file, returns its local path, and shows a progressbar."""

    try:
        from progressbar import DataTransferBar, UnknownLength
        pbar = None

        def _upd(count, size, total):
            nonlocal pbar
            if pbar is None:
                pbar = DataTransferBar()
                if not pbar.is_terminal:
                    pbar.min_poll_interval = 15
            if pbar.max_value is None:
                if total > 0:
                    pbar.start(total)
                else:
                    pbar.start(UnknownLength)
            pbar.update(min(count * size, total))
            sys.stdout.flush()
        res = oggm_urlretrieve(url, cache_obj_name=cache_name, reset=reset,
                               reporthook=_upd, auth=auth, timeout=timeout)
        try:
            pbar.finish()
        except BaseException:
            pass
        return res
    except ImportError:
        return oggm_urlretrieve(url, cache_obj_name=cache_name,
                                reset=reset, auth=auth, timeout=timeout)


def aws_file_download(aws_path, cache_name=None, reset=False):
    with get_lock():
        return _aws_file_download_unlocked(aws_path, cache_name, reset)


def _aws_file_download_unlocked(aws_path, cache_name=None, reset=False):
    """Download a file from the AWS drive s3://astgtmv2/

    **Note:** you need AWS credentials for this to work.

    Parameters
    ----------
    aws_path: path relative to s3://astgtmv2/
    """

    while aws_path.startswith('/'):
        aws_path = aws_path[1:]

    if cache_name is not None:
        cache_obj_name = cache_name
    else:
        cache_obj_name = 'astgtmv2/' + aws_path

    def _dlf(cache_path):
        raise NotImplementedError("Downloads from AWS are no longer supported")

    return _cached_download_helper(cache_obj_name, _dlf, reset)


_DEAD_HOST_TTL = 120  # timeout for an unreachable host or URL in seconds
_DEAD_HOSTS = {}  # connection errors, connect timeouts, FTPS errors
_DEAD_URLS = {}  # file misbehaviour (5xx, truncation, stalled read)

# (url, message) is appended per-process before every
# `raise DownloadOutageError`, so the test suite can label failures
# missed with `continue_on_error`.
OUTAGES = []  # TODO(ON-125): this is currently unbounded. and should be capped


def file_downloader(
    www_path: str,
    retry_max: int = 3,
    sleep_on_retry: float = 5,
    cache_name: str | None = None,
    reset: bool = False,
    auth: tuple[str, str] | None = None,
    timeout: float = 60,
) -> str | None:
    """A slightly better downloader: it tries more than once.

    Downloads a file, retrying transient errors and signalling outages.
    Transient errors (5xx, connection errors, timeouts, truncated
    bodies, and FTPS errors) are retried. Once the retries are
    exhausted, a host or URL is marked dead for ``_DEAD_HOST_TTL`` (120)
    seconds and a :py:class:`DownloadOutageError` is raised. During this
    time, downloads of that host or URL that miss the cache fail at
    once. Cache hits still work.

    .. note::
        What is marked as "dead" depends on the last error:

        - host: connection errors, connect timeouts, and FTPS errors
        - URL: 5xx responses, truncated bodies, and read timeouts

    Parameters
    ----------
    www_path : str
        The URL of the file to download.
    retry_max : int, default 3
        The maximum number of attempts.
    sleep_on_retry : float, default 5
        The backoff base in seconds. Attempt ``n`` waits
        ``sleep_on_retry * 3**(n - 1)`` before the next one, i.e. 5 then
        15 s with the defaults.
    cache_name : str, optional
        The file's path relative to the cache directory. Defaults to the
        URL's host and path.
    reset : bool, default False
        Download the file even if it is cached.
    auth : tuple of (str, str), optional
        Username and password.
    timeout : float, default 60
        Timeout in seconds, per request.

    Returns
    -------
    str | None
        The path to the downloaded file, or ``None`` for a 404 or 300
        response.

    Raises
    ------
    DownloadOutageError
        If a transient error persists over ``retry_max`` attempts, or
        (with ``attempts=0``) if the URL or its host failed within the
        last ``_DEAD_HOST_TTL`` seconds.
    HttpDownloadError
        On any other 4xx response, without retrying.
    InvalidParamsError
        If the URL is not in ``cfg.PARAMS['download_url_allowlist']``.
    """

    last = None
    for attempt in range(1, retry_max + 1):
        try:
            return _progress_urlretrieve(
                www_path,
                cache_name=cache_name,
                reset=reset,
                auth=auth,
                timeout=timeout,
            )
        except HttpDownloadError as err:
            if err.code in (404, 300):
                return None
            if not 500 <= err.code < 600:
                raise
            last = err
        except DownloadVerificationFailedException as err:
            #  TODO: remove after cache integrity clean-up as this is never raised
            if (cfg.PATHS['dl_cache_dir'] and
                  err.path.startswith(cfg.PATHS['dl_cache_dir']) and
                  cfg.PARAMS['dl_cache_readonly']):
                if not cache_name:
                    cache_name = _get_url_cache_name(www_path)
                cache_name = "GLOBAL_CACHE_INVALID/" + cache_name
                logger.info("Global cache for %s is invalid!")
            else:
                try:
                    os.remove(err.path)
                except FileNotFoundError:
                    pass
                logger.info("Downloading %s failed with "
                            "DownloadVerificationFailedException\n %s\n"
                            "The file might have changed or is corrupted. "
                            "File deleted. Re-downloading... %s/%s" %
                            (www_path, err.msg, attempt, retry_max))
            continue
        except (
            requests.ConnectionError,
            requests.Timeout,
            HttpContentTooShortError,
            FTPSDownloadError,
        ) as err:
            last = err
        if attempt < retry_max:
            wait = sleep_on_retry * 3 ** (attempt - 1)
            logger.info(
                f"Downloading {www_path} failed with "
                f"{type(last).__name__}, retrying in {wait} s... "
                f"{attempt}/{retry_max}"
            )
            time.sleep(wait)

    deadline = time.monotonic() + _DEAD_HOST_TTL
    if isinstance(
        last,
        (HttpDownloadError, HttpContentTooShortError, requests.ReadTimeout),
    ):
        _DEAD_URLS[www_path] = deadline
    else:
        _DEAD_HOSTS[urlparse(www_path).netloc] = deadline
    err = DownloadOutageError(www_path, retry_max, last)
    OUTAGES.append((www_path, str(err)))
    raise err from last


def locked_func(func):
    """To decorate a function that needs to be locked for multiprocessing"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with get_lock():
            return func(*args, **kwargs)
    return wrapper


def _write_atomic(path, write):
    """Write a file through a temporary file in the same folder.

    ``write(f)`` writes to the temporary file, which is then renamed to
    ``path``. Other processes never see a partial file at ``path``, and a
    killed process only leaves a ``.tmp<pid>`` file, which
    ``_delete_stale_cache`` deletes later.
    """
    _delete_stale_cache(path)
    tmp_path = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp_path, 'wb') as f:
            write(f)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def file_extractor(file_path):
    """For archives with only one file inside extract the file to tmpdir."""

    filename, file_extension = os.path.splitext(file_path)
    # Second one for tar.gz files
    f2, ex2 = os.path.splitext(filename)
    if ex2 == '.tar':
        filename, file_extension = f2, '.tar.gz'
    bname = os.path.basename(file_path)

    # This is to give a unique name to the tmp file
    hid = hashlib.md5(file_path.encode()).hexdigest()[:7] + '_'

    # extract directory
    tmpdir = cfg.PATHS['tmp_dir']
    mkdir(tmpdir)

    # Check output extension
    def _check_ext(f):
        _, of_ext = os.path.splitext(f)
        if of_ext not in ['.nc', '.tif']:
            raise InvalidParamsError('Extracted file extension not recognized'
                                     ': {}'.format(of_ext))
        return of_ext

    if file_extension == '.zip':
        with zipfile.ZipFile(file_path) as zf:
            members = zf.namelist()
            if len(members) != 1:
                raise RuntimeError('Cannot extract multiple files')
            o_name = hid + members[0]
            o_path = os.path.join(tmpdir, o_name)
            of_ext = _check_ext(o_path)
            if not os.path.exists(o_path):
                logger.info('Extracting {} to {}...'.format(bname, o_path))
                _write_atomic(o_path, lambda f: f.write(zf.read(members[0])))
    elif file_extension == '.gz':
        # Gzip files cannot be inspected. It's always only one file
        # Decide on its name
        o_name = hid + os.path.basename(filename)
        o_path = os.path.join(tmpdir, o_name)
        of_ext = _check_ext(o_path)
        if not os.path.exists(o_path):
            logger.info('Extracting {} to {}...'.format(bname, o_path))
            with gzip.GzipFile(file_path) as zf:
                _write_atomic(o_path, lambda f: shutil.copyfileobj(zf, f))
    elif file_extension == '.bz2':
        # bzip2 files cannot be inspected. It's always only one file
        # Decide on its name
        o_name = hid + os.path.basename(filename)
        o_path = os.path.join(tmpdir, o_name)
        of_ext = _check_ext(o_path)
        if not os.path.exists(o_path):
            logger.info('Extracting {} to {}...'.format(bname, o_path))
            with bz2.open(file_path) as zf:
                _write_atomic(o_path, lambda f: shutil.copyfileobj(zf, f))
    elif file_extension in ['.tar.gz', '.tar']:
        with tarfile.open(file_path) as zf:
            members = zf.getmembers()
            if len(members) != 1:
                raise RuntimeError('Cannot extract multiple files')
            o_name = hid + members[0].name
            o_path = os.path.join(tmpdir, o_name)
            of_ext = _check_ext(o_path)
            if not os.path.exists(o_path):
                logger.info('Extracting {} to {}...'.format(bname, o_path))
                _write_atomic(o_path, lambda f: f.write(
                    zf.extractfile(members[0]).read()))
    else:
        raise InvalidParamsError('Extension not recognized: '
                                 '{}'.format(file_extension))

    # Be sure we don't overfill the folder
    cfg.get_lru_handler(tmpdir, ending=of_ext).append(o_path)

    return o_path


def download_with_authentication(wwwfile, key):
    """ Uses credentials from a local .netrc file to download files

    Parameters
    ----------
    wwwfile : str
        path to the file to download
    key : str
        the machine to to look at in the .netrc file

    Returns
    -------

    """
    # Check the cache first. Use dummy download function to assure nothing is
    # tried to be downloaded without credentials:

    def _always_none(foo):
        return None

    cache_obj_name = _get_url_cache_name(wwwfile)
    dest_file = _cached_download_helper(cache_obj_name, _always_none)

    # Grab auth parameters
    if not dest_file:
        authfile = os.path.expanduser('~/.netrc')

        if not os.path.isfile(authfile):
            raise DownloadCredentialsMissingException(
                (authfile, ' does not exist. Add necessary credentials for ',
                 key, ' with `oggm_netrc_credentials. You may have to ',
                 'register at the respective service first.'))

        try:
            netrc(authfile).authenticators(key)[0]
        except TypeError:
            raise DownloadCredentialsMissingException(
                ('Credentials for ', key, ' are not in ', authfile, '. Add ',
                 'credentials for with `oggm_netrc_credentials`.'))

        dest_file = file_downloader(
            wwwfile, auth=(netrc(authfile).authenticators(key)[0],
                           netrc(authfile).authenticators(key)[2]))

    return dest_file


def download_oggm_files():
    with get_lock():
        return _download_oggm_files_unlocked()


def _download_oggm_files_unlocked():
    """Checks if the demo data is already on the cache and downloads it."""

    zip_url = 'https://github.com/%s/archive/%s.zip' % \
              (SAMPLE_DATA_GH_REPO, SAMPLE_DATA_COMMIT)
    odir = os.path.join(cfg.CACHE_DIR)
    sdir = os.path.join(cfg.CACHE_DIR,
                        'oggm-sample-data-%s' % SAMPLE_DATA_COMMIT)

    # download only if necessary
    if not os.path.exists(sdir):
        ofile = file_downloader(zip_url)
        with zipfile.ZipFile(ofile) as zf:
            zf.extractall(odir)
        assert os.path.isdir(sdir)

    # list of files for output
    out = dict()
    for root, directories, filenames in os.walk(sdir):
        for filename in filenames:
            if filename in out:
                # This was a stupid thing, and should not happen
                # TODO: duplicates in sample data...
                k = os.path.join(os.path.basename(root), filename)
                assert k not in out
                out[k] = os.path.join(root, filename)
            else:
                out[filename] = os.path.join(root, filename)

    return out


def _download_srtm_file(zone):
    with get_lock():
        return _download_srtm_file_unlocked(zone)


def _download_srtm_file_unlocked(zone):
    """Checks if the srtm data is in the directory and if not, download it.
    """

    # extract directory
    tmpdir = cfg.PATHS['tmp_dir']
    mkdir(tmpdir)
    outpath = os.path.join(tmpdir, 'srtm_' + zone + '.tif')

    # check if extracted file exists already
    if os.path.exists(outpath):
        return outpath

    # Did we download it yet?
    wwwfile = ('http://srtm.csi.cgiar.org/wp-content/uploads/files/srtm_5x5/'
               'TIFF/srtm_' + zone + '.zip')
    dest_file = file_downloader(wwwfile)

    # None means we tried hard but we couldn't find it
    if not dest_file:
        return None

    # ok we have to extract it
    if not os.path.exists(outpath):
        with zipfile.ZipFile(dest_file) as zf:
            zf.extractall(tmpdir)

    # See if we're good, don't overfill the tmp directory
    assert os.path.exists(outpath)
    cfg.get_lru_handler(tmpdir).append(outpath)
    return outpath


def _download_nasadem_file(zone):
    with get_lock():
        return _download_nasadem_file_unlocked(zone)


def _download_nasadem_file_unlocked(zone):
    """Checks if the NASADEM data is in the directory and if not, download it.
    """

    # extract directory
    tmpdir = cfg.PATHS['tmp_dir']
    mkdir(tmpdir)
    wwwfile = ('https://e4ftl01.cr.usgs.gov/MEASURES/NASADEM_HGT.001/'
               '2000.02.11/NASADEM_HGT_{}.zip'.format(zone))
    demfile = '{}.hgt'.format(zone)
    outpath = os.path.join(tmpdir, demfile)

    # check if extracted file exists already
    if os.path.exists(outpath):
        return outpath

    # Did we download it yet?
    dest_file = file_downloader(wwwfile)

    # None means we tried hard but we couldn't find it
    if not dest_file:
        return None

    # ok we have to extract it
    if not os.path.exists(outpath):
        with zipfile.ZipFile(dest_file) as zf:
            zf.extract(demfile, path=tmpdir)

    # See if we're good, don't overfill the tmp directory
    assert os.path.exists(outpath)
    cfg.get_lru_handler(tmpdir).append(outpath)
    return outpath


def _download_tandem_file(zone):
    with get_lock():
        return _download_tandem_file_unlocked(zone)


def _download_tandem_file_unlocked(zone):
    """Checks if the tandem data is in the directory and if not, download it.
    """

    # extract directory
    tmpdir = cfg.PATHS['tmp_dir']
    mkdir(tmpdir)
    bname = zone.split('/')[-1] + '_DEM.tif'
    wwwfile = ('https://download.geoservice.dlr.de/TDM90/files/DEM/'
               '{}.zip'.format(zone))
    outpath = os.path.join(tmpdir, bname)

    # check if extracted file exists already
    if os.path.exists(outpath):
        return outpath

    dest_file = download_with_authentication(wwwfile, 'geoservice.dlr.de')

    # That means we tried hard but we couldn't find it
    if not dest_file:
        return None
    elif not zipfile.is_zipfile(dest_file):
        # If the TanDEM-X tile does not exist, a invalid file is created.
        # See https://github.com/OGGM/oggm/issues/893 for more details
        return None

    # ok we have to extract it
    if not os.path.exists(outpath):
        with zipfile.ZipFile(dest_file) as zf:
            for fn in zf.namelist():
                if 'DEM/' + bname in fn:
                    break
            with open(outpath, 'wb') as fo:
                fo.write(zf.read(fn))

    # See if we're good, don't overfill the tmp directory
    assert os.path.exists(outpath)
    cfg.get_lru_handler(tmpdir).append(outpath)
    return outpath


def _download_dem3_viewpano(zone):
    with get_lock():
        return _download_dem3_viewpano_unlocked(zone)


def _download_dem3_viewpano_unlocked(zone):
    """Checks if the DEM3 data is in the directory and if not, download it.
    """

    # extract directory
    tmpdir = cfg.PATHS['tmp_dir']
    mkdir(tmpdir)
    outpath = os.path.join(tmpdir, zone + '.tif')
    extract_dir = os.path.join(tmpdir, 'tmp_' + zone)
    mkdir(extract_dir, reset=True)

    # check if extracted file exists already
    if os.path.exists(outpath):
        return outpath

    # OK, so see if downloaded already
    # some files have a newer version 'v2'
    if zone in ['R33', 'R34', 'R35', 'R36', 'R37', 'R38', 'Q32', 'Q33', 'Q34',
                'Q35', 'Q36', 'Q37', 'Q38', 'Q39', 'Q40', 'P31', 'P32', 'P33',
                'P34', 'P35', 'P36', 'P37', 'P38', 'P39', 'P40']:
        ifile = 'http://viewfinderpanoramas.org/dem3/' + zone + 'v2.zip'
    elif zone in DEM3REG.keys():
        # We prepared these files as tif already
        ifile = ('https://cluster.klima.uni-bremen.de/~oggm/dem/'
                 'DEM3_MERGED/{}.tif'.format(zone))
        return file_downloader(ifile)
    else:
        ifile = 'http://viewfinderpanoramas.org/dem3/' + zone + '.zip'

    dfile = file_downloader(ifile)

    # None means we tried hard but we couldn't find it
    if not dfile:
        return None

    # ok we have to extract it
    with zipfile.ZipFile(dfile) as zf:
        zf.extractall(extract_dir)

    # Serious issue: sometimes, if a southern hemisphere URL is queried for
    # download and there is none, a NH zip file is downloaded.
    # Example: http://viewfinderpanoramas.org/dem3/SN29.zip yields N29!
    # BUT: There are southern hemisphere files that download properly. However,
    # the unzipped folder has the file name of
    # the northern hemisphere file. Some checks if correct file exists:
    if len(zone) == 4 and zone.startswith('S'):
        zonedir = os.path.join(extract_dir, zone[1:])
    else:
        zonedir = os.path.join(extract_dir, zone)
    globlist = glob.glob(os.path.join(zonedir, '*.hgt'))

    # take care of the special file naming cases
    if zone in DEM3REG.keys():
        globlist = glob.glob(os.path.join(extract_dir, '*', '*.hgt'))

    if not globlist:
        # Final resort
        globlist = (findfiles(extract_dir, '.hgt') or
                    findfiles(extract_dir, '.HGT'))
        if not globlist:
            raise RuntimeError("We should have some files here, but we don't")

    # merge the single HGT files (can be a bit ineffective, because not every
    # single file might be exactly within extent...)
    rfiles = [rasterio.open(s) for s in globlist]
    dest, output_transform = merge_tool(rfiles)
    profile = rfiles[0].profile
    if 'affine' in profile:
        profile.pop('affine')
    profile['transform'] = output_transform
    profile['height'] = dest.shape[1]
    profile['width'] = dest.shape[2]
    profile['driver'] = 'GTiff'
    with rasterio.open(outpath, 'w', **profile) as dst:
        dst.write(dest)
    for rf in rfiles:
        rf.close()

    # delete original files to spare disk space
    for s in globlist:
        os.remove(s)
    del_empty_dirs(tmpdir)

    # See if we're good, don't overfill the tmp directory
    assert os.path.exists(outpath)
    cfg.get_lru_handler(tmpdir).append(outpath)
    return outpath


def _download_aster_file(zone):
    with get_lock():
        return _download_aster_file_unlocked(zone)


def _download_aster_file_unlocked(zone):
    """Checks if the ASTER data is in the directory and if not, download it.
    """

    # extract directory
    tmpdir = cfg.PATHS['tmp_dir']
    mkdir(tmpdir)
    wwwfile = ('https://e4ftl01.cr.usgs.gov/ASTT/ASTGTM.003/'
               '2000.03.01/{}.zip'.format(zone))
    outpath = os.path.join(tmpdir, zone + '_dem.tif')

    # check if extracted file exists already
    if os.path.exists(outpath):
        return outpath

    # download from NASA Earthdata with credentials
    dest_file = download_with_authentication(wwwfile, 'urs.earthdata.nasa.gov')

    # That means we tried hard but we couldn't find it
    if not dest_file:
        return None

    # ok we have to extract it
    if not os.path.exists(outpath):
        with zipfile.ZipFile(dest_file) as zf:
            zf.extractall(tmpdir)

    # See if we're good, don't overfill the tmp directory
    assert os.path.exists(outpath)
    cfg.get_lru_handler(tmpdir).append(outpath)
    return outpath


def _download_topo_file_from_cluster(fname):
    with get_lock():
        return _download_topo_file_from_cluster_unlocked(fname)


def _download_topo_file_from_cluster_unlocked(fname):
    """Checks if the special topo data is in the directory and if not,
    download it from the cluster.
    """

    # extract directory
    tmpdir = cfg.PATHS['tmp_dir']
    mkdir(tmpdir)
    outpath = os.path.join(tmpdir, fname)

    url = 'https://cluster.klima.uni-bremen.de/data/dems/'
    url += fname + '.zip'
    dfile = file_downloader(url)

    if not os.path.exists(outpath):
        logger.info('Extracting ' + fname + '.zip to ' + outpath + '...')
        with zipfile.ZipFile(dfile) as zf:
            zf.extractall(tmpdir)

    # See if we're good, don't overfill the tmp directory
    assert os.path.exists(outpath)
    cfg.get_lru_handler(tmpdir).append(outpath)
    return outpath


def _download_copdem_file(tileurl):
    with get_lock():
        return _download_copdem_file_unlocked(tileurl)


def _download_copdem_file_unlocked(tileurl):
    """Checks if Copernicus DEM file is in the directory, if not download it.
    """
    if not tileurl:
        return None
    dest_file = file_downloader(tileurl)
    # None means we tried hard but we couldn't find it
    if not dest_file:
        return None
    return dest_file


def _download_aw3d30_file(zone):
    with get_lock():
        return _download_aw3d30_file_unlocked(zone)


def _download_aw3d30_file_unlocked(fullzone):
    """Checks if the AW3D30 data is in the directory and if not, download it.
    """

    # extract directory
    tmpdir = cfg.PATHS['tmp_dir']
    mkdir(tmpdir)

    # tarfiles are extracted in directories per each tile
    tile = fullzone.split('/')[1]
    demfile = os.path.join(tmpdir, tile, tile + '_AVE_DSM.tif')

    # check if extracted file exists already
    if os.path.exists(demfile):
        return demfile

    # Did we download it yet?
    ftpfile = ('ftp://ftp.eorc.jaxa.jp/pub/ALOS/ext1/AW3D30/release_v1804/'
               + fullzone + '.tar.gz')
    try:
        dest_file = file_downloader(ftpfile, timeout=180)
    except urllib.error.URLError:
        # This error is raised if file is not available, could be water
        return None

    # None means we tried hard but we couldn't find it
    if not dest_file:
        return None

    # ok we have to extract it
    if not os.path.exists(demfile):
        from oggm.utils import robust_tar_extract
        dempath = os.path.dirname(demfile)
        robust_tar_extract(dest_file, dempath)

    # See if we're good, don't overfill the tmp directory
    assert os.path.exists(demfile)
    # this tarfile contains several files
    for file in os.listdir(dempath):
        cfg.get_lru_handler(tmpdir).append(os.path.join(dempath, file))
    return demfile


def _download_mapzen_file(zone):
    with get_lock():
        return _download_mapzen_file_unlocked(zone)


def _download_mapzen_file_unlocked(zone):
    """Checks if the mapzen data is in the directory and if not, download it.
    """
    bucket = 'elevation-tiles-prod'
    prefix = 'geotiff'
    url = 'http://s3.amazonaws.com/%s/%s/%s' % (bucket, prefix, zone)

    # That's all
    return file_downloader(url, timeout=180)


def get_prepro_gdir(rgi_version, rgi_id, border, prepro_level, base_url=None,
                    single=False):
    """Path to the downloaded bundle holding a preprocessed glacier directory.

    With ``single``, and if the dataset has zip bundles which are not in the
    download cache yet, only the glacier's own zip is fetched out of the
    bundle (see :py:func:`fetch_bundle_member`) and its path is returned
    instead of the path of the bundle.
    """
    with get_lock():
        return _get_prepro_gdir_unlocked(rgi_version, rgi_id, border,
                                         prepro_level, base_url=base_url,
                                         single=single)


def _rgi_version_or_default(version, stacklevel=3):
    """The RGI version to use when a function got ``version=None``.

    There is no default RGI version anymore: this gives a FutureWarning and
    the former default ('62'), or the deprecated
    ``cfg.PARAMS['rgi_version']`` if the user has set it (no second warning
    then). To be replaced by an error in OGGM v1.8.
    """
    if version is not None:
        return version
    version = cfg.deprecated_param('rgi_version')
    if version is not None:
        return version
    warnings.warn("The RGI version was not given and '62' is used. The RGI "
                  "version will be a required argument in OGGM v1.8: "
                  "please set it (`version` or `rgi_version`, e.g. '62' or "
                  "'70G').", FutureWarning, stacklevel=stacklevel)
    return cfg.DEPRECATED_PARAMS['rgi_version'][0]


def _prepro_border_or_default(border, stacklevel=3):
    """The map border of the preprocessed directories to start from.

    It used to default to ``cfg.PARAMS['border']``, which is the border of
    the directories one builds, not of the ones one downloads. Without a
    value, this still gives ``cfg.PARAMS['border']``, with a FutureWarning.
    To be replaced by an error in OGGM v1.8.
    """
    if border is not None:
        return int(border)
    border = int(cfg.PARAMS['border'])
    warnings.warn("The map border of the preprocessed directories was not "
                  f"given, and cfg.PARAMS['border'] ({border}) is used. It "
                  "will be a required argument in OGGM v1.8 "
                  "(`prepro_border` in `init_glacier_directories`): please "
                  f"set it (e.g. `prepro_border={border}`).", FutureWarning,
                  stacklevel=stacklevel)
    return border


def prepro_rgi_version_from_id(rgi_id):
    """The RGI version of the preprocessed directories of a glacier.

    This is the name of the RGI version in the preprocessed directories
    (``RGI62``, ``RGI70G``, ``RGI70C``), found from the glacier id.

    Parameters
    ----------
    rgi_id : str
        the glacier id (e.g. ``RGI60-11.00897`` or
        ``RGI2000-v7.0-G-11-00897``)

    Returns
    -------
    str
        '62' for the RGI6 ids, '70G' or '70C' for the RGI7 ones
    """
    rgi_id = str(rgi_id)
    if rgi_id.startswith('RGI60-'):
        return '62'
    parts = rgi_id.split('-')
    if (len(parts) > 2 and parts[0] == 'RGI2000' and parts[1] == 'v7.0'
            and parts[2] in ['G', 'C']):
        return '70' + parts[2]
    raise InvalidParamsError(f'Cannot find the RGI version of the glacier '
                             f'id `{rgi_id}`: please set it explicitly.')


def get_prepro_base_url(base_url=None, rgi_version=None, border=None,
                        prepro_level=None):
    """Extended base url where to find the desired gdirs."""

    if base_url is None:
        raise InvalidParamsError('Starting with v1.6, users now have to '
                                 'explicitly indicate the url they want '
                                 'to start from.')

    if not base_url.endswith('/'):
        base_url += '/'

    rgi_version = _rgi_version_or_default(rgi_version)

    border = _prepro_border_or_default(border)

    url = base_url
    url += 'RGI{}/'.format(rgi_version)
    url += 'b_{:03d}/'.format(int(border))
    # str() rather than {:d}: the preprocessing also knows the half
    # levels '3a' and '4a' (see oggm.cli.prepro_levels)
    url += 'L{}/'.format(prepro_level)
    return url


def _get_prepro_gdir_unlocked(
    rgi_version: str,
    rgi_id: str,
    border: int,
    prepro_level,
    base_url: str = None,
    single: bool = False,
) -> str:

    url = get_prepro_base_url(
        rgi_version=rgi_version,
        border=border,
        prepro_level=prepro_level,
        base_url=base_url,
    )
    # The region dir, the new 100-glacier bundle name and the old
    # 1000-glacier bundle name can all be derived from the RGI ID with the
    # same slices for both RGI6 (14 char IDs) and RGI7 (23 char IDs), since
    # the glacier number is always the last 5 characters of the ID.
    # TODO: add support for bundle sizes of 10 and 1
    region = rgi_id[:-6]                      # RGI60-07 / RGI2000-v7.0-G-01
    new_bundle = f"{region}.{rgi_id[-5:-2]}"  # 100-bundle, e.g. RGI60-07.000
    old_bundle = rgi_id[:-3]                  # 1000-bundle, e.g. RGI60-07.00

    # The bundle layout (100- vs 1000-glacier) is uniform across a published
    # prepro dataset, so once we have confirmed it for this url we go straight
    # to the right file instead of re-probing (and 404-ing) the new-format url
    # for every glacier. We only cache on a confirmed download: a bare 404 on
    # the new-format url is ambiguous (legacy dataset vs. a glacier that is
    # simply missing), so caching it could wrongly downgrade sibling glaciers.
    fmt = _prepro_bundle_format.get(url)

    zip_url = f"{url}{region}/{new_bundle}.zip"
    new_url = f"{url}{region}/{new_bundle}.tar"
    old_url = f"{url}{region}/{old_bundle}.tar"

    # A bundle which is in the download cache needs no request at all. This
    # also makes cached datasets work offline, whatever their layout.
    for bundle_url in (zip_url, new_url, old_url):
        try:
            _assert_url_in_allowlist(bundle_url)
        except InvalidParamsError:
            continue
        cached = _cached_file(bundle_url)
        if cached is not None:
            return cached

    # Newer datasets publish zip bundles, so probe those first
    if single and fmt in (None, "zip"):
        # Only this glacier's zip, if the bundle is not in the cache yet.
        # If that does not work (a tar dataset, a server without ranges)
        # the bundles are downloaded as usual below.
        member = get_bundle_member(zip_url, rgi_id)
        if member is not None:
            _prepro_bundle_format[url] = "zip"
            return member
    if fmt in (None, "zip"):
        try:
            zip_base = file_downloader(zip_url)
        except InvalidParamsError:
            # zip URL not in allowlist -> fall back to tar layouts
            zip_base = None
        if zip_base is not None:
            _prepro_bundle_format[url] = "zip"
            return zip_base
        if fmt == "zip":
            # confirmed zip dataset, so this glacier is simply missing
            raise RuntimeError(f"Could not find file at {zip_url}")

    # Try the new 100-glacier bundle first, unless we already know this dataset
    # is legacy.
    if fmt in (None, "new"):
        try:
            tar_base = file_downloader(new_url)
        except InvalidParamsError:
            # new format URL not in allowlist -> fall back to the old layout
            tar_base = None
        if tar_base is not None:
            _prepro_bundle_format[url] = "new"
            return tar_base
        if fmt == "new":
            # confirmed new-format dataset, so this glacier is simply missing
            raise RuntimeError(f"Could not find file at {new_url}")

    # Fall back to the old 1000-glacier bundle for legacy base_urls.
    tar_base = file_downloader(old_url)
    if tar_base is None:
        raise RuntimeError(f"Could not find file at {old_url}")

    _prepro_bundle_format[url] = "old"
    return tar_base


class _HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests.

    Reads are block-aligned and cached in memory, so every byte region of
    the remote file is fetched at most once; contiguous runs of missing
    blocks are coalesced into a single range request. All requests of a
    file share one connection, and transient errors (connection errors,
    timeouts, 5xx) are tried again.

    The cache has no size limit: this is for reading the index and a few
    members of a bundle, not for reading a whole bundle.

    Raises
    ------
    InvalidParamsError
        If the URL is not in ``cfg.PARAMS['download_url_allowlist']``.
    NoInternetException
        If ``cfg.PARAMS['has_internet']`` is False.
    OSError
        If the file is not there, or if the server does not serve ranges
        (the errors of ``requests`` are OSErrors).
    """

    _RETRIES = 3

    def __init__(self, url, block_size=8192):
        _assert_url_in_allowlist(url)
        if not cfg.PARAMS['has_internet']:
            raise NoInternetException("Download required, but "
                                      "`has_internet` is False.")
        self._url = url
        self._bs = block_size
        self._pos = 0
        self._blocks = {}
        self._session = requests.Session()
        self._size = 0
        try:
            req = self._request("HEAD")
            self._size = int(req.headers["Content-Length"])
        except KeyError:
            self._session.close()
            raise IOError(f"server sent no Content-Length: {url}") from None
        except BaseException:
            self._session.close()
            raise

    def _request(self, method, headers=None, stream=False):
        """One request, tried again after a transient error."""
        for attempt in range(1, self._RETRIES + 1):
            try:
                req = self._session.request(method, self._url, timeout=120,
                                            headers=headers, stream=stream)
                if req.status_code < 500:
                    req.raise_for_status()
                    return req
                err = IOError(f"HTTP {req.status_code}: {self._url}")
            except (requests.ConnectionError, requests.Timeout) as e:
                err = e
            if attempt == self._RETRIES:
                raise err
            time.sleep(attempt)

    def close(self):
        # also called when __init__ raised before there was a session
        if getattr(self, "_session", None) is not None:
            self._session.close()
        super().close()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        return self._pos

    def _fetch(self, first, last):
        """Ensure blocks [first, last] are cached (coalesced requests)."""
        i = first
        while i <= last:
            if i in self._blocks:
                i += 1
                continue
            j = i
            while j < last and (j + 1) not in self._blocks:
                j += 1
            lo = i * self._bs
            hi = min((j + 1) * self._bs, self._size) - 1
            # stream: a server which ignores the range answers with the
            # whole file, which must not be read
            req = self._request("GET", headers={"Range": f"bytes={lo}-{hi}"},
                                stream=True)
            if req.status_code != 206:
                req.close()
                raise IOError(
                    f"server did not honor the range request "
                    f"(HTTP {req.status_code}): {self._url}"
                )
            data = req.content
            for k in range(i, j + 1):
                off = (k - i) * self._bs
                self._blocks[k] = data[off : off + self._bs]
            i = j + 1

    def prefetch(self, start, stop):
        """Fetch the bytes [start, stop) ahead of the reads, in as few
        requests as possible (one if none of them is cached yet)."""
        start = max(0, min(start, self._size))
        stop = max(0, min(stop, self._size))
        if stop > start:
            self._fetch(start // self._bs, (stop - 1) // self._bs)

    def read(self, size=-1):
        if size is None or size < 0:
            size = self._size - self._pos
        size = max(0, min(size, self._size - self._pos))
        if size == 0:
            return b""
        start, end = self._pos, self._pos + size - 1
        first, last = start // self._bs, end // self._bs
        self._fetch(first, last)
        data = b"".join(self._blocks[k] for k in range(first, last + 1))
        off = start - first * self._bs
        self._pos += size
        return data[off : off + size]


# The index of a 100-glacier bundle is about 10 kB, at the end of the file
_BUNDLE_INDEX_BYTES = 32768


def _open_remote_bundle(bundle_url, block_size=8192):
    """Open a remote zip bundle over HTTP range requests.

    Returns ``(http_file, outer_zip)``. The index of the bundle (at the end
    of the file) is fetched in one request.
    """
    http_file = _HTTPRangeFile(bundle_url, block_size=block_size)
    try:
        size = http_file.seek(0, io.SEEK_END)
        http_file.prefetch(size - _BUNDLE_INDEX_BYTES, size)
        http_file.seek(0)
        return http_file, zipfile.ZipFile(http_file)
    except BaseException:
        http_file.close()
        raise


def fetch_bundle_member(bundle_url: str, rgi_id: str, path: str) -> str | None:
    """Download one glacier's zip out of a remote zip bundle.

    Only the index of the bundle and the glacier's zip are fetched, over
    HTTP range requests (three requests in all): the bundle itself is not
    downloaded. Works because the per-glacier zips are STORED in the
    bundle.

    Parameters
    ----------
    bundle_url : str
        URL of the bundle zip, e.g. ``.../L3/RGI60-07/RGI60-07.000.zip``.
    rgi_id : str
        The glacier's RGI ID.
    path : str
        Where to write the glacier's zip.

    Returns
    -------
    str | None
        ``path``, or None if the glacier's zip could not be fetched this
        way: the bundle or the glacier is not there, or the server does
        not serve ranges. The caller then downloads the whole bundle.

    Raises
    ------
    InvalidParamsError
        If the URL is not in ``cfg.PARAMS['download_url_allowlist']``.
    NoInternetException
        If ``cfg.PARAMS['has_internet']`` is False.
    """
    name = f"{os.path.basename(bundle_url)[:-4]}/{rgi_id}.zip"
    try:
        http_file, outer = _open_remote_bundle(bundle_url)
        with http_file, outer:
            zi = outer.getinfo(name)
            # The member's header (30 bytes, its name, and an extra field
            # of unknown but small size) and its data, in one request
            http_file.prefetch(
                zi.header_offset,
                zi.header_offset + 30 + len(name) + 1024 + zi.compress_size,
            )
            data = outer.read(name)  # checks the CRC
    except (OSError, KeyError, zipfile.BadZipFile) as err:
        logger.info("Can't fetch %s alone out of %s (%s).", rgi_id,
                    bundle_url, err)
        return None
    with open(path, "wb") as f:
        f.write(data)
    return path


def get_bundle_member(zip_url: str, rgi_id: str) -> str | None:
    """One glacier's zip of a zip bundle, without downloading the bundle.

    Used for the preprocessed glacier directories and for the add-ons. The
    glacier's zip is kept in the download cache, next to where the bundle
    would be: ``<bundle name>/<rgi_id>.zip``.

    Parameters
    ----------
    zip_url : str
        URL of the bundle zip, e.g. ``.../L3/RGI60-07/RGI60-07.000.zip``.
    rgi_id : str
        The glacier's RGI ID.

    Returns
    -------
    str | None
        The path to the glacier's zip. None if the bundle is in the
        download cache already (there is nothing to fetch then), or if
        the glacier's zip can't be fetched alone (see
        :py:func:`fetch_bundle_member`). In both cases the caller goes on
        with the whole bundle.
    """
    if _cached_file(zip_url) is not None:
        return None
    cache_name = _get_url_cache_name(zip_url)
    try:
        return _cached_download_helper(
            f"{cache_name[:-4]}/{rgi_id}.zip",
            partial(fetch_bundle_member, zip_url, rgi_id),
        )
    except (InvalidParamsError, NoInternetException):
        # not in the allowlist, or offline: as when downloading the bundle
        return None


def get_dataframe_from_file(file_path: Path | str, **kwargs) -> pd.DataFrame:
    """Fetches a dataframe from a file.

    Parameters
    ----------
    file_path : str or Path
        Path to the file to read. Supports csv and parquet files, with
        deprecation warning for hdf files.
    **kwargs
        Additional keyword arguments to pass to the pandas read function.

    Returns
    -------
    pd.DataFrame
        The dataframe read from the file.

    Raises
    ------
    NotImplementedError
        If the file extension is not supported.

    Warns
    -----
    DeprecationWarning
        If reading from hdf files, a warning is raised that support will
        be removed in a future release.
    """
    extension = Path(file_path).suffix.lower()

    if extension == ".csv":
        df = pd.read_csv(file_path, **kwargs)
    elif extension in [".hdf", ".h5"]:
        warnings.warn(
            "Reading directly from hdf files will be removed in a future "
            "release and replaced with geoparquet.",
            DeprecationWarning,
            stacklevel=2,
        )
        df = pd.read_hdf(file_path, **kwargs)
    elif extension == ".parquet":
        df = pd.read_parquet(file_path, engine="pyarrow", **kwargs)
    else:
        raise NotImplementedError(f"File type not supported: {extension}")

    return df


def get_geodetic_mb_dataframe(file_path=None, rgi_version=None, regional=False):
    """Fetches the reference geodetic dataframe for calibration.

    Currently that's the data from Hughonnet et al 2021, corrected for
    outliers and with void filled. The data preparation script is
    available at
    https://nbviewer.jupyter.org/urls/cluster.klima.uni-bremen.de/~oggm/geodetic_ref_mb/convert.ipynb

    The data is indexed by glacier id, i.e. there is one file per RGI version.

    With `regional=True` this returns the regional averages published by
    Hugonnet et al. instead, which is a different (and much smaller) file: one
    row per region and period, indexed by the region number. These values
    include an extrapolation to the glaciers which could not be measured, and
    they come with an error estimate. Watch out for the area they refer to:
    `dmdtda` is relative to the *measured* area (`tarea`), while `dmdt` is the
    regional total, i.e. extrapolated to the full regional area (`area`).
    Comparing a model estimate (which covers all glaciers) to `dmdtda` will
    therefore show a bias which is not the model's. Use `dmdt` (or the
    `dmdtda_full_area` column we add here, which is `dmdt` divided by `area`).

    Parameters
    ----------
    file_path : str
        in case you have your own file to parse (check the format first!).
        Can be a url as well. If provided, `rgi_version` is ignored.
    rgi_version : str
        the RGI version to fetch the file for: '62' (or the equivalent '60',
        '61') or '70G'. RGI70C is not available yet. Defaults to the one
        specified in cfg.PARAMS. Ignored if `regional=True`: the regional file
        is available for RGI6 only.
    regional : bool
        if True, fetch the regional averages instead of the per glacier data
        (see above). The regional file is based on RGI6.

    Returns
    -------
    a DataFrame with the data.
    """

    # fetch the file online or read custom file
    base_url = 'https://cluster.klima.uni-bremen.de/~oggm/geodetic_ref_mb/'
    if file_path is None and regional:
        # There is one file only - RGI6 based
        file_path = file_downloader(base_url +
                                    'hugonnet_2021_regional_avg.csv')
    elif file_path is None:
        rgi_version = _rgi_version_or_default(rgi_version)

        if rgi_version in ['60', '61', '62']:
            rgi_str = 'rgi60'
        elif rgi_version == '70G':
            rgi_str = 'rgi70G'
        else:
            raise NotImplementedError('No geodetic mass balance data available '
                                      f'for RGI version: {rgi_version}')

        file_name = (f'hugonnet_2021_ds_{rgi_str}_pergla_rates_10_20_'
                     'worldwide_filled.parquet')
        file_path = file_downloader(base_url + file_name)

    if file_path.startswith('http'):
        file_path = file_downloader(file_path)

    # Did we open it yet? The two flavors are indexed differently, so they
    # cannot share a cache entry (a custom file_path could be given to both)
    cache_key = file_path + '_regional' if regional else file_path
    if cache_key in cfg.DATA:
        return cfg.DATA[cache_key]

    # If not let's go
    df = get_dataframe_from_file(file_path)

    if regional:
        # Index by region number, and add the value which is comparable to a
        # model estimate covering the entire region (see docstring).
        df['reg'] = df['reg'].astype(int)
        df = df.set_index('reg')
        # dmdt is in Gt yr-1, area in m2 -> m w.e. yr-1
        df['dmdtda_full_area'] = df['dmdt'] * 1e12 / df['area'] / 1000
        df['err_dmdtda_full_area'] = df['err_dmdt'] * 1e12 / df['area'] / 1000
        cfg.DATA[cache_key] = df
        return df

    # Check for missing data (old files)
    if len(df.loc[df['dmdtda'].isnull()]) > 0:
        raise InvalidParamsError('The reference file you are using has missing '
                                 'data and is probably outdated (sorry for '
                                 'that). Delete the file at '
                                 f'{file_path} and start again.')
    cfg.DATA[file_path] = df
    return df


def get_temp_bias_dataframe(file_path):
    """Reads the temperature bias dataframe used by `informed_threestep`.

    There is no default file: it has to be created for the exact setup it is
    used with (climate dataset, RGI version, OGGM version...), and its path
    given explicitly. To create such a file, run the preprocessing with the
    `temp_melt` calibration strategy (``oggm_prepro --temp-bias-run``) and
    summarize its glacier statistics with the ``oggm_temp_bias`` command (see
    :py:func:`utils.compute_temp_bias_dataframe`). The method is further
    explained in the `OGGM mass balance tutorial <https://tutorials.oggm.org/stable/notebooks/tutorials/massbalance_calibration.html>`_.

    The files used by the OGGM preprocessed directories are available on the
    cluster, e.g. for W5E5 and RGI6:
    https://cluster.klima.uni-bremen.de/~oggm/ref_mb_params/oggm_v1.6/w5e5_rgi6_perglacier_temp_bias_v2025.6.2.csv

    Parameters
    ----------
    file_path : str
        path to the temperature bias file (check the format first!).
        Can be a url as well.

    Returns
    -------
    a DataFrame with the data.
    """

    if file_path.startswith('http'):
        file_path = file_downloader(file_path)

    # Did we open it yet?
    if file_path in cfg.DATA:
        return cfg.DATA[file_path]

    # If not let's go
    df = get_dataframe_from_file(file_path, index_col=0)

    cfg.DATA[file_path] = df
    return df


def srtm_zone(lon_ex, lat_ex):
    """Returns a list of SRTM zones covering the desired extent.
    """

    # SRTM are sorted in tiles of 5 degrees
    srtm_x0 = -180.
    srtm_y0 = 60.
    srtm_dx = 5.
    srtm_dy = -5.

    # quick n dirty solution to be sure that we will cover the whole range
    mi, ma = np.min(lon_ex), np.max(lon_ex)
    # int() to avoid Deprec warning:
    lon_ex = np.linspace(mi, ma, int(np.ceil((ma - mi) + 3)))
    mi, ma = np.min(lat_ex), np.max(lat_ex)
    # int() to avoid Deprec warning
    lat_ex = np.linspace(mi, ma, int(np.ceil((ma - mi) + 3)))

    zones = []
    for lon in lon_ex:
        for lat in lat_ex:
            dx = lon - srtm_x0
            dy = lat - srtm_y0
            if dy > 0:
                continue
            zx = np.ceil(dx / srtm_dx)
            zy = np.ceil(dy / srtm_dy)
            zones.append('{:02.0f}_{:02.0f}'.format(zx, zy))
    return list(sorted(set(zones)))


def _tandem_path(lon_tile, lat_tile):

    # OK we have a proper tile now
    # This changed in December 2022

    # First folder level is sorted from S to N
    level_0 = 'S' if lat_tile < 0 else 'N'
    level_0 += '{:02d}'.format(abs(lat_tile))

    # Second folder level is sorted from W to E, but in 10 steps
    level_1 = 'W' if lon_tile < 0 else 'E'
    level_1 += '{:03d}'.format(divmod(abs(lon_tile), 10)[0] * 10)

    # Level 2 is formatting, but depends on lat
    level_2 = 'W' if lon_tile < 0 else 'E'
    if abs(lat_tile) <= 60:
        level_2 += '{:03d}'.format(abs(lon_tile))
    elif abs(lat_tile) <= 80:
        level_2 += '{:03d}'.format(divmod(abs(lon_tile), 2)[0] * 2)
    else:
        level_2 += '{:03d}'.format(divmod(abs(lon_tile), 4)[0] * 4)

    # Final path
    out = (level_0 + '/' + level_1 + '/' +
           'TDM1_DEM__30_{}{}'.format(level_0, level_2))
    return out


def tandem_zone(lon_ex, lat_ex):
    """Returns a list of TanDEM-X zones covering the desired extent.
    """

    # Files are one by one tiles, so lets loop over them
    # For higher lats they are stored in steps of 2 and 4. My code below
    # is probably giving more files than needed but better safe than sorry
    lat_tiles = np.arange(np.floor(lat_ex[0]), np.ceil(lat_ex[1]+1e-9),
                          dtype=int)
    zones = []
    for lat in lat_tiles:
        if abs(lat) < 60:
            l0 = np.floor(lon_ex[0])
            l1 = np.floor(lon_ex[1])
        elif abs(lat) < 80:
            l0 = divmod(lon_ex[0], 2)[0] * 2
            l1 = divmod(lon_ex[1], 2)[0] * 2
        elif abs(lat) < 90:
            l0 = divmod(lon_ex[0], 4)[0] * 4
            l1 = divmod(lon_ex[1], 4)[0] * 4
        lon_tiles = np.arange(l0, l1+1, dtype=int)
        for lon in lon_tiles:
            zones.append(_tandem_path(lon, lat))
    return list(sorted(set(zones)))


def _aw3d30_path(lon_tile, lat_tile):

    # OK we have a proper tile now

    # Folders are sorted with N E S W in 5 degree steps
    # But in N and E the lower boundary is indicated
    # e.g. N060 contains N060 - N064
    # e.g. E000 contains E000 - E004
    # but S and W indicate the upper boundary:
    # e.g. S010 contains S006 - S010
    # e.g. W095 contains W091 - W095

    # get letters
    ns = 'S' if lat_tile < 0 else 'N'
    ew = 'W' if lon_tile < 0 else 'E'

    # get lat/lon
    lon = abs(5 * np.floor(lon_tile/5))
    lat = abs(5 * np.floor(lat_tile/5))

    folder = '%s%.3d%s%.3d' % (ns, lat, ew, lon)
    filename = '%s%.3d%s%.3d' % (ns, abs(lat_tile), ew, abs(lon_tile))

    # Final path
    out = folder + '/' + filename
    return out


def aw3d30_zone(lon_ex, lat_ex):
    """Returns a list of AW3D30 zones covering the desired extent.
    """

    # Files are one by one tiles, so lets loop over them
    lon_tiles = np.arange(np.floor(lon_ex[0]), np.ceil(lon_ex[1]+1e-9),
                          dtype=int)
    lat_tiles = np.arange(np.floor(lat_ex[0]), np.ceil(lat_ex[1]+1e-9),
                          dtype=int)
    zones = []
    for lon in lon_tiles:
        for lat in lat_tiles:
            zones.append(_aw3d30_path(lon, lat))
    return list(sorted(set(zones)))


def _extent_to_polygon(lon_ex, lat_ex, to_crs=None):

    if lon_ex[0] == lon_ex[1] and lat_ex[0] == lat_ex[1]:
        out = shpg.Point(lon_ex[0], lat_ex[0])
    else:
        x = [lon_ex[0], lon_ex[1], lon_ex[1], lon_ex[0], lon_ex[0]]
        y = [lat_ex[0], lat_ex[0], lat_ex[1], lat_ex[1], lat_ex[0]]
        out = shpg.Polygon(np.array((x, y)).T)
    if to_crs is not None:
        out = salem.transform_geometry(out, to_crs=to_crs)
    return out


def arcticdem_zone(lon_ex, lat_ex):
    """Returns a list of Arctic-DEM zones covering the desired extent.
    """

    gdf = gpd.read_file(get_demo_file('ArcticDEM_Tile_Index_Rel7_by_tile.shp'))
    p = _extent_to_polygon(lon_ex, lat_ex, to_crs=gdf.crs)
    gdf = gdf.loc[gdf.intersects(p)]
    return gdf.tile.values if len(gdf) > 0 else []


def rema_zone(lon_ex, lat_ex):
    """Returns a list of REMA-DEM zones covering the desired extent.
    """

    gdf = gpd.read_file(get_demo_file('REMA_Tile_Index_Rel1.1.shp'))
    p = _extent_to_polygon(lon_ex, lat_ex, to_crs=gdf.crs)
    gdf = gdf.loc[gdf.intersects(p)]
    return gdf.tile.values if len(gdf) > 0 else []


def alaska_dem_zone(lon_ex, lat_ex):
    """Returns a list of Alaska-DEM zones covering the desired extent.
    """

    gdf = gpd.read_file(get_demo_file('Alaska_albers_V3_tiles.shp'))
    p = _extent_to_polygon(lon_ex, lat_ex, to_crs=gdf.crs)
    gdf = gdf.loc[gdf.intersects(p)]
    return gdf.tile.values if len(gdf) > 0 else []


def _copdem_tilelist():
    """Fetches the list of tiles."""

    key = 'copdem_tilelist'

    # Did we open it yet?
    if key in cfg.DATA:
        return cfg.DATA[key]

    # If not let's go
    list_url = ('https://cluster.klima.uni-bremen.de/~oggm/'
                'test_files/copdem/copdem_tiles_202504.csv')
    with open(file_downloader(list_url), 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        coord_set = set(tuple(row) for row in reader)

    cfg.DATA[key] = coord_set
    return coord_set


def copdem_zone(lon_ex, lat_ex, source):
    """Returns a list of Copernicus DEM urls and tilenames.

    None if url is not available.

    New: we now go for the AWS bucket from OpenTopography: https://doi.org/10.5069/G9028PQB
    """

    # because we use both meters and arc secs in our filenames...
    dxm = source[-2:]
    if dxm == '90':
        asec = '30'
    elif dxm == '30':
        asec = '10'
    else:
        raise InvalidDEMError('COPDEM Version not valid.')

    # Available tiles
    tile_list = _copdem_tilelist()

    # adding small buffer for unlikely case where one lon/lat_ex == xx.0
    lons = np.arange(np.floor(lon_ex[0]-1e-9), np.ceil(lon_ex[1]+1e-9))
    lats = np.arange(np.floor(lat_ex[0]-1e-9), np.ceil(lat_ex[1]+1e-9))

    base_url = f'https://opentopography.s3.sdsc.edu/raster/COP{dxm}/COP{dxm}_hh'

    flist = []
    for lat in lats:
        # north or south?
        ns = 'S' if lat < 0 else 'N'
        for lon in lons:
            # east or west?
            ew = 'W' if lon < 0 else 'E'
            lat_str = '{}{:02.0f}'.format(ns, abs(lat))
            lon_str = '{}{:03.0f}'.format(ew, abs(lon))
            tilename = f'Copernicus_DSM_{asec}_{lat_str}_00_{lon_str}_00_DEM'
            if (lat_str, lon_str) in tile_list:
                out = (f'{base_url}/{tilename}.tif', tilename)
            else:
                out = (None, tilename)
            flist.append(out)

    return flist


def dem3_viewpano_zone(lon_ex, lat_ex):
    """Returns a list of DEM3 zones covering the desired extent.

    http://viewfinderpanoramas.org/Coverage%20map%20viewfinderpanoramas_org3.htm
    """

    for _f in DEM3REG.keys():

        if (np.min(lon_ex) >= DEM3REG[_f][0]) and \
           (np.max(lon_ex) <= DEM3REG[_f][1]) and \
           (np.min(lat_ex) >= DEM3REG[_f][2]) and \
           (np.max(lat_ex) <= DEM3REG[_f][3]):

            # test some weird inset files in Antarctica
            if (np.min(lon_ex) >= -91.) and (np.max(lon_ex) <= -90.) and \
               (np.min(lat_ex) >= -72.) and (np.max(lat_ex) <= -68.):
                return ['SR15']

            elif (np.min(lon_ex) >= -47.) and (np.max(lon_ex) <= -43.) and \
                 (np.min(lat_ex) >= -61.) and (np.max(lat_ex) <= -60.):
                return ['SP23']

            elif (np.min(lon_ex) >= 162.) and (np.max(lon_ex) <= 165.) and \
                 (np.min(lat_ex) >= -68.) and (np.max(lat_ex) <= -66.):
                return ['SQ58']

            # test some rogue Greenland tiles as well
            elif (np.min(lon_ex) >= -72.) and (np.max(lon_ex) <= -66.) and \
                 (np.min(lat_ex) >= 76.) and (np.max(lat_ex) <= 80.):
                return ['T19']

            elif (np.min(lon_ex) >= -72.) and (np.max(lon_ex) <= -66.) and \
                 (np.min(lat_ex) >= 80.) and (np.max(lat_ex) <= 83.):
                return ['U19']

            elif (np.min(lon_ex) >= -66.) and (np.max(lon_ex) <= -60.) and \
                 (np.min(lat_ex) >= 80.) and (np.max(lat_ex) <= 83.):
                return ['U20']

            elif (np.min(lon_ex) >= -60.) and (np.max(lon_ex) <= -54.) and \
                 (np.min(lat_ex) >= 80.) and (np.max(lat_ex) <= 83.):
                return ['U21']

            elif (np.min(lon_ex) >= -54.) and (np.max(lon_ex) <= -48.) and \
                 (np.min(lat_ex) >= 80.) and (np.max(lat_ex) <= 83.):
                return ['U22']

            elif (np.min(lon_ex) >= -25.) and (np.max(lon_ex) <= -13.) and \
                 (np.min(lat_ex) >= 63.) and (np.max(lat_ex) <= 67.):
                return ['ISL']

            else:
                return [_f]

    # if the tile doesn't have a special name, its name can be found like this:
    # corrected SRTMs are sorted in tiles of 6 deg longitude and 4 deg latitude
    srtm_x0 = -180.
    srtm_y0 = 0.
    srtm_dx = 6.
    srtm_dy = 4.

    # quick n dirty solution to be sure that we will cover the whole range
    mi, ma = np.min(lon_ex), np.max(lon_ex)
    # TODO: Fabien, find out what Johannes wanted with this +3
    # +3 is just for the number to become still a bit larger
    # int() to avoid Deprec warning
    lon_ex = np.linspace(mi, ma, int(np.ceil((ma - mi) / srtm_dy) + 3))
    mi, ma = np.min(lat_ex), np.max(lat_ex)
    # int() to avoid Deprec warning
    lat_ex = np.linspace(mi, ma, int(np.ceil((ma - mi) / srtm_dx) + 3))

    zones = []
    for lon in lon_ex:
        for lat in lat_ex:
            dx = lon - srtm_x0
            dy = lat - srtm_y0
            zx = np.ceil(dx / srtm_dx)
            # convert number to letter
            zy = chr(int(abs(dy / srtm_dy)) + ord('A'))
            if lat >= 0:
                zones.append('%s%02.0f' % (zy, zx))
            else:
                zones.append('S%s%02.0f' % (zy, zx))
    return list(sorted(set(zones)))


def aster_zone(lon_ex, lat_ex):
    """Returns a list of ASTGTMV3 zones covering the desired extent.

    ASTER v3 tiles are 1 degree x 1 degree
    N50 contains 50 to 50.9
    E10 contains 10 to 10.9
    S70 contains -69.99 to -69.0
    W20 contains -19.99 to -19.0
    """

    # adding small buffer for unlikely case where one lon/lat_ex == xx.0
    lons = np.arange(np.floor(lon_ex[0]-1e-9), np.ceil(lon_ex[1]+1e-9))
    lats = np.arange(np.floor(lat_ex[0]-1e-9), np.ceil(lat_ex[1]+1e-9))

    zones = []
    for lat in lats:
        # north or south?
        ns = 'S' if lat < 0 else 'N'
        for lon in lons:
            # east or west?
            ew = 'W' if lon < 0 else 'E'
            filename = 'ASTGTMV003_{}{:02.0f}{}{:03.0f}'.format(ns, abs(lat),
                                                                ew, abs(lon))
            zones.append(filename)
    return list(sorted(set(zones)))


def nasadem_zone(lon_ex, lat_ex):
    """Returns a list of NASADEM zones covering the desired extent.

    NASADEM tiles are 1 degree x 1 degree
    N50 contains 50 to 50.9
    E10 contains 10 to 10.9
    S70 contains -69.99 to -69.0
    W20 contains -19.99 to -19.0
    """

    # adding small buffer for unlikely case where one lon/lat_ex == xx.0
    lons = np.arange(np.floor(lon_ex[0]-1e-9), np.ceil(lon_ex[1]+1e-9))
    lats = np.arange(np.floor(lat_ex[0]-1e-9), np.ceil(lat_ex[1]+1e-9))

    zones = []
    for lat in lats:
        # north or south?
        ns = 's' if lat < 0 else 'n'
        for lon in lons:
            # east or west?
            ew = 'w' if lon < 0 else 'e'
            filename = '{}{:02.0f}{}{:03.0f}'.format(ns, abs(lat), ew,
                                                     abs(lon))
            zones.append(filename)
    return list(sorted(set(zones)))


def mapzen_zone(lon_ex, lat_ex, dx_meter=None, zoom=None):
    """Returns a list of AWS mapzen zones covering the desired extent.

    For mapzen one has to specify the level of detail (zoom) one wants. The
    best way in OGGM is to specify dx_meter of the underlying map and OGGM
    will decide which zoom level works best.
    """

    if dx_meter is None and zoom is None:
        raise InvalidParamsError('Need either zoom level or dx_meter.')

    bottom, top = lat_ex
    left, right = lon_ex
    ybound = 85.0511
    if bottom <= -ybound:
        bottom = -ybound
    if top <= -ybound:
        top = -ybound
    if bottom > ybound:
        bottom = ybound
    if top > ybound:
        top = ybound
    if right >= 180:
        right = 179.999
    if left >= 180:
        left = 179.999

    if dx_meter:
        # Find out the zoom so that we are close to the desired accuracy
        lat = np.max(np.abs([bottom, top]))
        zoom = int(np.ceil(math.log2((math.cos(lat * math.pi / 180) *
                                      2 * math.pi * WEB_EARTH_RADUIS) /
                                     (WEB_N_PIX * dx_meter))))

        # According to this we should just always stay above 10 (sorry)
        # https://github.com/tilezen/joerd/blob/master/docs/data-sources.md
        zoom = 10 if zoom < 10 else zoom

    # Code from planetutils
    size = 2 ** zoom
    xt = lambda x: int((x + 180.0) / 360.0 * size)
    yt = lambda y: int((1.0 - math.log(math.tan(math.radians(y)) +
                                       (1 / math.cos(math.radians(y))))
                        / math.pi) / 2.0 * size)
    tiles = []
    for x in range(xt(left), xt(right) + 1):
        for y in range(yt(top), yt(bottom) + 1):
            tiles.append('/'.join(map(str, [zoom, x, str(y) + '.tif'])))
    return tiles


def get_demo_file(fname):
    """Returns the path to the desired OGGM-sample-file.

    If Sample data is not cached it will be downloaded from
    https://github.com/OGGM/oggm-sample-data

    Parameters
    ----------
    fname : str
        Filename of the desired OGGM-sample-file

    Returns
    -------
    str
        Absolute path to the desired file.
    """

    d = download_oggm_files()
    if fname in d:
        return d[fname]
    else:
        return None


def get_wgms_files():
    """Get the path to the default WGMS-RGI link file and the data dir.

    Returns
    -------
    (file, dir) : paths to the files
    """

    download_oggm_files()
    sdir = os.path.join(cfg.CACHE_DIR,
                        'oggm-sample-data-%s' % SAMPLE_DATA_COMMIT,
                        'wgms')
    datadir = os.path.join(sdir, 'mbdata')
    assert os.path.exists(datadir)

    outf = os.path.join(sdir, 'rgi_wgms_links_20220112.csv')
    outf = pd.read_csv(outf, dtype={'RGI_REG': object})

    return outf, datadir


def get_glathida_file():
    """Get the path to the default GlaThiDa-RGI link file.

    Returns
    -------
    file : paths to the file
    """

    # Roll our own
    download_oggm_files()
    sdir = os.path.join(cfg.CACHE_DIR,
                        'oggm-sample-data-%s' % SAMPLE_DATA_COMMIT,
                        'glathida')
    outf = os.path.join(sdir, 'rgi_glathida_links.csv')
    assert os.path.exists(outf)
    return outf


def get_rgi_dir(version=None, reset=False):
    """Path to the RGI directory.

    If the RGI files are not present, download them.

    Parameters
    ----------
    version : str
        '5', '6', '62', '70G', '70C'. Will be required in OGGM v1.8
        (currently: '62' with a warning if not set)
    reset : bool
        If True, deletes the RGI directory first and downloads the data

    Returns
    -------
    str
        path to the RGI directory
    """

    version = _rgi_version_or_default(version)
    with get_lock():
        return _get_rgi_dir_unlocked(version=version, reset=reset)


def _get_rgi_dir_unlocked(version=None, reset=False):

    rgi_dir = cfg.PATHS['rgi_dir']
    version = _rgi_version_or_default(version)

    if len(version) == 1:
        version += '0'

    # Be sure the user gave a sensible path to the RGI dir
    if not rgi_dir:
        raise InvalidParamsError('The RGI data directory has to be'
                                 'specified explicitly.')
    rgi_dir = os.path.abspath(os.path.expanduser(rgi_dir))
    rgi_dir = os.path.join(rgi_dir, 'RGIV' + version)
    mkdir(rgi_dir, reset=reset)

    pattern = '*_rgi{}_*.zip'.format(version)
    test_file = os.path.join(rgi_dir, f'*_rgi*{version}_manifest.txt')

    if version == '50':
        dfile = 'https://cluster.klima.uni-bremen.de/~oggm/rgi/www.glims.org/RGI/rgi50_files/rgi50.zip'
    elif version == '60':
        dfile = 'https://cluster.klima.uni-bremen.de/~oggm/rgi/www.glims.org/RGI/rgi60_files/rgi60.zip'
    elif version == '61':
        raise InvalidParamsError('You should use RGI62 instead of 61.')
    elif version == '62':
        dfile = 'https://cluster.klima.uni-bremen.de/~oggm/rgi/rgi62.zip'
    elif version == '70G':
        pattern = 'RGI2000-*.zip'
        test_file = os.path.join(rgi_dir, 'RGI2000-v7.0-G-01_alaska', 'README.md')
        dfile = 'https://daacdata.apps.nsidc.org/pub/DATASETS/nsidc0770_rgi_v7/'
        dfile += 'global_files/RGI2000-v7.0-G-global.zip'
    elif version == '70C':
        pattern = 'RGI2000-*.zip'
        test_file = os.path.join(rgi_dir, 'RGI2000-v7.0-C-01_alaska', 'README.md')
        dfile = 'https://daacdata.apps.nsidc.org/pub/DATASETS/nsidc0770_rgi_v7/'
        dfile += 'global_files/RGI2000-v7.0-C-global.zip'
    else:
        raise InvalidParamsError(f'RGI version not valid: {version}')

    if len(glob.glob(test_file)) == 0:
        # if not there download it
        ofile = file_downloader(dfile, reset=reset)
        if ofile is None:
            raise RuntimeError(f'Could not download RGI file: {dfile}')
        # Extract root
        try:
            with zipfile.ZipFile(ofile) as zf:
                zf.extractall(rgi_dir)
        except zipfile.BadZipFile:
            raise zipfile.BadZipFile(f'RGI file BadZipFile error: {ofile}')
        # Extract subdirs
        for root, dirs, files in os.walk(cfg.PATHS['rgi_dir']):
            for filename in fnmatch.filter(files, pattern):
                zfile = os.path.join(root, filename)
                with zipfile.ZipFile(zfile) as zf:
                    ex_root = zfile.replace('.zip', '')
                    mkdir(ex_root)
                    zf.extractall(ex_root)
                # delete the zipfile after success
                os.remove(zfile)
        if len(glob.glob(test_file)) == 0:
            raise RuntimeError('Could not find a readme file in the RGI '
                               'directory: ' + rgi_dir)
    return rgi_dir


def get_rgi_region_file(region, version=None, reset=False):
    """Path to the RGI region file.

    If the RGI files are not present, download them.

    Parameters
    ----------
    region : str
        from '01' to '19'
    version : str
        '62', '70G', '70C'. Will be required in OGGM v1.8 (currently:
        '62' with a warning if not set)
    reset : bool
        If True, deletes the RGI directory first and downloads the data

    Returns
    -------
    str
        path to the RGI shapefile
    """

    version = _rgi_version_or_default(version)
    rgi_dir = get_rgi_dir(version=version, reset=reset)
    if version in ['70G', '70C']:
        f = list(glob.glob(rgi_dir + f"/*/*-{region}_*.shp"))
    else:
        f = list(glob.glob(rgi_dir + "/*/*{}_*.shp".format(region)))
    assert len(f) == 1
    return f[0]


def get_rgi_glacier_entities(rgi_ids, version=None):
    """Get a list of glacier outlines selected from their RGI IDs.

    Will download RGI data if not present.

    Parameters
    ----------
    rgi_ids : list of str
        the glaciers you want the outlines for
    version : str
        the rgi version ('62', '70G', '70C'). Found from the ids for
        RGI7. For RGI6 ids it will be required in OGGM v1.8 (currently:
        '62' with a warning if not set)

    Returns
    -------
    geopandas.GeoDataFrame
        containing the desired RGI glacier outlines, in the same order
        as ``rgi_ids``
    """

    if version is None:
        if len(rgi_ids[0]) == 14:
            # RGI6
            version = _rgi_version_or_default(version)
        else:
            # RGI7 RGI2000-v7.0-G-02-00003
            assert rgi_ids[0].split('-')[1] == 'v7.0'
            version = '70' + rgi_ids[0].split('-')[2]

    if version in ['70G', '70C']:
        regions = [s.split('-')[-2] for s in rgi_ids]
    else:
        regions = [s.split('-')[1].split('.')[0] for s in rgi_ids]

    selection = []
    for reg in sorted(np.unique(regions)):
        sh = gpd.read_file(get_rgi_region_file(reg, version=version))
        try:
            selection.append(sh.loc[sh.RGIId.isin(rgi_ids)])
        except AttributeError:
            selection.append(sh.loc[sh.rgi_id.isin(rgi_ids)])

    # Make a new dataframe of those
    selection = pd.concat(selection)
    selection.set_crs(crs=sh.crs, inplace=True, allow_override=True)  # for geolocalisation
    if len(selection) != len(rgi_ids):
        raise RuntimeError('Could not find all RGI ids')

    # Same order as the input list
    col = 'RGIId' if 'RGIId' in selection else 'rgi_id'
    order = pd.Index(selection[col]).get_indexer(rgi_ids)
    selection = selection.iloc[order]

    return selection


def get_rgi_intersects_dir(version=None, reset=False):
    """Path to the RGI directory containing the intersect files.

    If the files are not present, download them.

    Parameters
    ----------
    version : str
        '5', '6', '70G'. Will be required in OGGM v1.8 (currently: '62'
        with a warning if not set)
    reset : bool
        If True, deletes the intersects before redownloading them

    Returns
    -------
    str
        path to the directory
    """

    version = _rgi_version_or_default(version)
    with get_lock():
        return _get_rgi_intersects_dir_unlocked(version=version, reset=reset)


def _get_rgi_intersects_dir_unlocked(version=None, reset=False):

    rgi_dir = cfg.PATHS['rgi_dir']
    version = _rgi_version_or_default(version)

    if len(version) == 1:
        version += '0'

    # Be sure the user gave a sensible path to the RGI dir
    if not rgi_dir:
        raise InvalidParamsError('The RGI data directory has to be'
                                 'specified explicitly.')

    rgi_dir = os.path.abspath(os.path.expanduser(rgi_dir))
    mkdir(rgi_dir)

    dfile = 'https://cluster.klima.uni-bremen.de/data/rgi/'
    dfile += 'RGI_V{}_Intersects.zip'.format(version)
    if version == '62':
        dfile = ('https://cluster.klima.uni-bremen.de/~oggm/rgi/'
                 'rgi62_Intersects.zip')
    if version == '70G':
        dfile = 'https://daacdata.apps.nsidc.org/pub/DATASETS/nsidc0770_rgi_v7/'
        dfile += 'global_files/RGI2000-v7.0-I-global.zip'

    odir = os.path.join(rgi_dir, 'RGI_V' + version + '_Intersects')
    if reset and os.path.exists(odir):
        shutil.rmtree(odir)

    # A lot of code for backwards compat (sigh...)
    if version in ['50', '60']:
        test_file = os.path.join(odir, 'Intersects_OGGM_Manifest.txt')
        if not os.path.exists(test_file):
            # if not there download it
            ofile = file_downloader(dfile, reset=reset)
            # Extract root
            with zipfile.ZipFile(ofile) as zf:
                zf.extractall(odir)
            if not os.path.exists(test_file):
                raise RuntimeError('Could not find a manifest file in the RGI '
                                   'directory: ' + odir)
    elif version == '62':
        test_file = os.path.join(odir, '*ntersect*anifest.txt')
        if len(glob.glob(test_file)) == 0:
            # if not there download it
            ofile = file_downloader(dfile, reset=reset)
            # Extract root
            with zipfile.ZipFile(ofile) as zf:
                zf.extractall(odir)
            # Extract subdirs
            pattern = '*_rgi{}_*.zip'.format(version)
            for root, dirs, files in os.walk(cfg.PATHS['rgi_dir']):
                for filename in fnmatch.filter(files, pattern):
                    zfile = os.path.join(root, filename)
                    with zipfile.ZipFile(zfile) as zf:
                        ex_root = zfile.replace('.zip', '')
                        mkdir(ex_root)
                        zf.extractall(ex_root)
                    # delete the zipfile after success
                    os.remove(zfile)
            if len(glob.glob(test_file)) == 0:
                raise RuntimeError('Could not find a manifest file in the RGI '
                                   'directory: ' + odir)
    elif version == '70G':
        test_file = os.path.join(odir, 'README.md')
        if len(glob.glob(test_file)) == 0:
            # if not there download it
            ofile = file_downloader(dfile, reset=reset)
            # Extract root
            with zipfile.ZipFile(ofile) as zf:
                zf.extractall(odir)
            # Extract subdirs
            pattern = 'RGI2000-*.zip'
            for root, dirs, files in os.walk(cfg.PATHS['rgi_dir']):
                for filename in fnmatch.filter(files, pattern):
                    zfile = os.path.join(root, filename)
                    with zipfile.ZipFile(zfile) as zf:
                        ex_root = zfile.replace('.zip', '')
                        mkdir(ex_root)
                        zf.extractall(ex_root)
                    # delete the zipfile after success
                    os.remove(zfile)
            if len(glob.glob(test_file)) == 0:
                raise RuntimeError('Could not find a README file in the RGI intersects'
                                   'directory: ' + odir)

    return odir


def get_rgi_intersects_region_file(region=None, version=None, reset=False):
    """Path to the RGI regional intersect file.

    If the RGI files are not present, download them.

    Parameters
    ----------
    region : str
        from '00' to '19', with '00' being the global file (deprecated).
        From RGI version '61' onwards, please use `get_rgi_intersects_entities`
        with a list of glaciers instead of relying to the global file.
    version : str
        '5', '6', '61', '70G'. Will be required in OGGM v1.8 (currently:
        '62' with a warning if not set)
    reset : bool
        If True, deletes the intersect file before redownloading it

    Returns
    -------
    str
        path to the RGI intersects shapefile
    """

    version = _rgi_version_or_default(version)
    if len(version) == 1:
        version += '0'

    rgi_dir = get_rgi_intersects_dir(version=version, reset=reset)

    if region == '00':
        if version in ['50', '60']:
            version = 'AllRegs'
            region = '*'
        else:
            raise InvalidParamsError("From RGI version 61 onwards, please use "
                                     "get_rgi_intersects_entities() instead.")

    if version == '70G':
        f = list(glob.glob(os.path.join(rgi_dir, "*", f'*-{region}_*.shp')))
    else:
        f = list(glob.glob(os.path.join(rgi_dir, "*", '*intersects*' + region +
                                        '_rgi*' + version + '*.shp')))
    assert len(f) == 1
    return f[0]


def get_rgi_intersects_entities(rgi_ids, version=None):
    """Get a list of glacier intersects selected from their RGI IDs.

    Parameters
    ----------
    rgi_ids: list of str
        list of rgi_ids you want to look for intersections for
    version: str
        '5', '6', '61', '70G'. Will be required in OGGM v1.8 (currently:
        '62' with a warning if not set)

    Returns
    -------
    geopandas.GeoDataFrame
        with the selected intersects
    """

    version = _rgi_version_or_default(version)

    if len(version) == 1:
        version += '0'

    # RGI V6 or 7
    if version == '70G':
        regions = [s.split('-')[-2] for s in rgi_ids]
    else:
        try:
            regions = [s.split('-')[3] for s in rgi_ids]
        except IndexError:
            regions = [s.split('-')[1].split('.')[0] for s in rgi_ids]

    selection = []
    for reg in sorted(np.unique(regions)):
        sh = gpd.read_file(get_rgi_intersects_region_file(reg, version=version))
        if version == '70G':
            selection.append(sh.loc[sh.rgi_g_id_1.isin(rgi_ids) |
                                    sh.rgi_g_id_2.isin(rgi_ids)])
        else:
            selection.append(sh.loc[sh.RGIId_1.isin(rgi_ids) |
                                    sh.RGIId_2.isin(rgi_ids)])

    # Make a new dataframe of those
    selection = pd.concat(selection)
    selection.set_crs(crs=sh.crs, inplace=True, allow_override=True)  # for geolocalisation

    return selection


def get_rgi7c_to_g_links(region, version='70C', reset=False):
    """Path to the RGI7 glacier complex to glacier json file.

    This is for version 7C only!

    Parameters
    ----------
    region : str
        from '01' to '19'
    version : str
        '70C', defaults to 70C
    reset : bool
        If True, deletes the RGI directory first and downloads the data

    Returns
    -------
    a dictionary containing the links
    """
    jfile = get_rgi_region_file(region, version=version, reset=reset)
    jfile = jfile.replace('.shp', '-CtoG_links.json')
    with open(jfile) as f:
        out = json.load(f)
    return out


def is_dem_source_available(source, lon_ex, lat_ex):
    """Checks if a DEM source is available for your purpose.

    This is only a very rough check! It doesn't mean that the data really is
    available, but at least it's worth a try.

    Parameters
    ----------
    source : str, required
        the source you want to check for
    lon_ex : tuple or int, required
        a (min_lon, max_lon) tuple delimiting the requested area longitudes
    lat_ex : tuple or int, required
        a (min_lat, max_lat) tuple delimiting the requested area latitudes

    Returns
    -------
    True or False
    """
    from oggm.utils import tolist
    lon_ex = tolist(lon_ex, length=2)
    lat_ex = tolist(lat_ex, length=2)

    def _in_grid(grid_json, lon, lat):
        i, j = cfg.DATA['dem_grids'][grid_json].transform(lon, lat,
                                                          maskout=True)
        return np.all(~ (i.mask | j.mask))

    if source == 'GIMP':
        return _in_grid('gimpdem_90m_v01.1.json', lon_ex, lat_ex)
    elif source == 'ARCTICDEM':
        return _in_grid('arcticdem_mosaic_100m_v3.0.json', lon_ex, lat_ex)
    elif source == 'RAMP':
        return _in_grid('AntarcticDEM_wgs84.json', lon_ex, lat_ex)
    elif source == 'REMA':
        return _in_grid('REMA_100m_dem.json', lon_ex, lat_ex)
    elif source == 'ALASKA':
        return _in_grid('Alaska_albers_V3.json', lon_ex, lat_ex)
    elif source == 'TANDEM':
        return True
    elif source == 'AW3D30':
        return np.min(lat_ex) > -60
    elif source == 'MAPZEN':
        return True
    elif source == 'DEM3':
        return True
    elif source == 'ASTER':
        return True
    elif source == 'SRTM':
        return np.max(np.abs(lat_ex)) < 60
    elif source in ['COPDEM30', 'COPDEM90']:
        return True
    elif source == 'NASADEM':
        return (np.min(lat_ex) > -56) and (np.max(lat_ex) < 60)
    elif source == 'USER':
        return True
    elif source is None:
        return True


def get_topo_file(lon_ex=None, lat_ex=None, gdir=None, *,
                  dx_meter=None, zoom=None, source=None):
    """Path(s) to the DEM file(s) covering the desired extent.

    If the needed files for covering the extent are not present, download them.

    The default behavior is to try a list of DEM sources in order, and
    stop once the downloaded data is covering a large enough part of the
    glacier. The DEM sources are tested in the following order:

    'NASADEM' -> 'COPDEM' -> 'GIMP' -> 'REMA' -> 'TANDEM' -> 'MAPZEN'

    To force usage of a certain data source, use the ``source`` kwarg argument.

    Parameters
    ----------
    lon_ex : tuple or int, required
        a (min_lon, max_lon) tuple delimiting the requested area longitudes
    lat_ex : tuple or int, required
        a (min_lat, max_lat) tuple delimiting the requested area latitudes
    gdir : GlacierDirectory, required if source=None
        the glacier id, used to decide on the DEM source
    rgi_region : str, optional
        the RGI region number (required for the GIMP DEM)
    rgi_subregion : str, optional
        the RGI subregion str (useful for RGI Reg 19)
    dx_meter : float, required for source='MAPZEN'
        the resolution of the glacier map (to decide the zoom level of mapzen)
    zoom : int, optional
        if you know the zoom already (for MAPZEN only)
    source : str or list of str, optional
        Name of specific DEM source. see utils.DEM_SOURCES for a list

    Returns
    -------
    tuple: (list with path(s) to the DEM file(s), data source str)
    """
    from oggm.utils import tolist
    lon_ex = tolist(lon_ex, length=2)
    lat_ex = tolist(lat_ex, length=2)

    if source is not None and not isinstance(source, str):
        # check all user options
        for s in source:
            demf, source_str = get_topo_file(lon_ex=lon_ex, lat_ex=lat_ex,
                                             gdir=gdir, source=s)
            if demf[0]:
                return demf, source_str

    # Did the user specify a specific DEM file?
    if 'dem_file' in cfg.PATHS and os.path.isfile(cfg.PATHS['dem_file']):
        source = 'USER' if source is None else source
        if source == 'USER':
            return [cfg.PATHS['dem_file']], source

    # Some logic to decide which source to take if unspecified
    if source is None:
        if gdir is None:
            raise InvalidParamsError('gdir is needed if source=None')
        source = getattr(gdir, 'rgi_dem_source')
        if source is None:
            raise InvalidParamsError('DEM source now needs to be specified '
                                     'explicitly, either via the RGI file '
                                     'or the `source` kwarg.')

    if source not in DEM_SOURCES:
        raise InvalidParamsError('`source` must be one of '
                                 '{}'.format(DEM_SOURCES))

    # OK go
    files = []
    if source == 'GIMP':
        _file = _download_topo_file_from_cluster('gimpdem_90m_v01.1.tif')
        files.append(_file)

    if source == 'ARCTICDEM':
        zones = arcticdem_zone(lon_ex, lat_ex)
        for z in zones:
            with get_lock():
                url = 'https://cluster.klima.uni-bremen.de/~oggm/'
                url += 'dem/ArcticDEM_100m_v3.0/'
                url += '{}_100m_v3.0/{}_100m_v3.0_reg_dem.tif'.format(z, z)
                files.append(file_downloader(url))

    if source == 'RAMP':
        _file = _download_topo_file_from_cluster('AntarcticDEM_wgs84.tif')
        files.append(_file)

    if source == 'ALASKA':
        zones = alaska_dem_zone(lon_ex, lat_ex)
        for z in zones:
            with get_lock():
                url = 'https://cluster.klima.uni-bremen.de/~oggm/'
                url += 'dem/Alaska_albers_V3/'
                url += '{}_Alaska_albers_V3/'.format(z)
                url += '{}_Alaska_albers_V3.tif'.format(z)
                files.append(file_downloader(url))

    if source == 'REMA':
        zones = rema_zone(lon_ex, lat_ex)
        for z in zones:
            with get_lock():
                url = 'https://cluster.klima.uni-bremen.de/~oggm/'
                url += 'dem/REMA_100m_v1.1/'
                url += '{}_100m_v1.1/{}_100m_v1.1_reg_dem.tif'.format(z, z)
                files.append(file_downloader(url))

    if source == 'TANDEM':
        zones = tandem_zone(lon_ex, lat_ex)
        for z in zones:
            files.append(_download_tandem_file(z))

    if source == 'AW3D30':
        zones = aw3d30_zone(lon_ex, lat_ex)
        for z in zones:
            files.append(_download_aw3d30_file(z))

    if source == 'MAPZEN':
        zones = mapzen_zone(lon_ex, lat_ex, dx_meter=dx_meter, zoom=zoom)
        for z in zones:
            files.append(_download_mapzen_file(z))

    if source == 'ASTER':
        zones = aster_zone(lon_ex, lat_ex)
        for z in zones:
            files.append(_download_aster_file(z))

    if source == 'DEM3':
        zones = dem3_viewpano_zone(lon_ex, lat_ex)
        for z in zones:
            files.append(_download_dem3_viewpano(z))

    if source == 'SRTM':
        zones = srtm_zone(lon_ex, lat_ex)
        for z in zones:
            files.append(_download_srtm_file(z))

    if source in ['COPDEM30', 'COPDEM90']:
        tilenames = copdem_zone(lon_ex, lat_ex, source)
        for tile_url, _ in tilenames:
            files.append(_download_copdem_file(tile_url))

    if source == 'NASADEM':
        zones = nasadem_zone(lon_ex, lat_ex)
        for z in zones:
            files.append(_download_nasadem_file(z))

    # filter for None (e.g. oceans)
    files = [s for s in files if s]
    if files:
        return files, source
    else:
        raise InvalidDEMError('Source: {2} no topography file available for '
                              'extent lat:{0}, lon:{1}!'.
                              format(lat_ex, lon_ex, source))
