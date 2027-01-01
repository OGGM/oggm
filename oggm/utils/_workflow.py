"""Classes and functions used by the OGGM workflow"""

# Builtins
import glob
import io
import os
import tempfile
import gzip
import hashlib
import json
import time
import random
import shutil
import tarfile
import sys
import signal
import datetime
import logging
import pickle
import warnings
import itertools
import zipfile
import threading
from contextlib import contextmanager
from collections import OrderedDict
from functools import partial, wraps, lru_cache
from types import SimpleNamespace
from time import gmtime, strftime
import fnmatch
import platform
import struct
import importlib
import re as regexp
from pathlib import Path

# External libs
import pandas as pd
import numpy as np
from scipy import stats
import xarray as xr
import shapely.geometry as shpg
import shapely.affinity as shpa
from shapely.ops import transform as shp_trafo
import netCDF4

# Optional libs
try:
    import geopandas as gpd
except ImportError:
    pass
try:
    import salem
except ImportError:
    pass
try:
    from salem import wgs84
    from salem.gis import transform_proj
except ImportError:
    pass
try:
    import pyproj
except ImportError:
    pass
try:
    import yaml
except ImportError:
    pass

# Python 3.12+ gives a deprecation warning if TarFile.extraction_filter is None.
# https://docs.python.org/3.12/library/tarfile.html#tarfile-extraction-filter
if hasattr(tarfile, "fully_trusted_filter"):
    tarfile.TarFile.extraction_filter = staticmethod(tarfile.fully_trusted_filter)  # type: ignores

# Locals
from oggm import __version__
from oggm.utils._funcs import (calendardate_to_hydrodate, date_to_floatyear,
                               tolist, filter_rgi_name, parse_rgi_meta,
                               haversine, multipolygon_to_polygon,
                               recursive_valid_polygons,
                               weighted_quantile_1d)
from oggm.utils._downloads import (get_demo_file, get_wgms_files,
                                   get_rgi_glacier_entities,
                                   prepro_rgi_version_from_id,
                                   _rgi_version_or_default)
import oggm.utils.transcoder as transcoder
from oggm import cfg
from oggm.exceptions import (InvalidParamsError, InvalidWorkflowError,
                             BuildParamsMismatchError)


def _get_xr_cftime_kwargs():
    try:
        return {'decode_times': xr.coders.CFDatetimeCoder(use_cftime=True)}
    except AttributeError:
        return {'use_cftime': True}


# Default RGI date (median per region in RGI6)
RGI_DATE = {'01': 2009,
            '02': 2004,
            '03': 1999,
            '04': 2001,
            '05': 2001,
            '06': 2000,
            '07': 2008,
            '08': 2002,
            '09': 2001,
            '10': 2011,
            '11': 2003,
            '12': 2001,
            '13': 2006,
            '14': 2001,
            '15': 2001,
            '16': 2000,
            '17': 2000,
            '18': 1978,
            '19': 1989,
            }

# Module logger
log = logging.getLogger('.'.join(__name__.split('.')[:-1]))


@lru_cache(maxsize=1)
def _warn_store_fallback():
    """Warn once per process that read_store fell back to a pickle.

    Many stores are still pickles, so this fallback is expected and
    floods the logs. Cached so it only fires once, tests can reset it
    via ``cache_clear()``.
    """
    warnings.warn(
        "Store data not found, attempting to read pickle file instead."
    )


def empty_cache():
    """Empty oggm's cache directory."""

    if os.path.exists(cfg.CACHE_DIR):
        shutil.rmtree(cfg.CACHE_DIR)
    os.makedirs(cfg.CACHE_DIR)


def expand_path(p):
    """Helper function for os.path.expanduser and os.path.expandvars"""

    return os.path.expandvars(os.path.expanduser(p))


def gettempdir(dirname='', reset=False, home=False):
    """Get a temporary directory.

    The default is to locate it in the system's temporary directory as
    given by python's `tempfile.gettempdir()/OGGM'. You can set `home=True` for
    a directory in the user's `home/tmp` folder instead (this isn't really
    a temporary folder but well...)

    Parameters
    ----------
    dirname : str
        if you want to give it a name
    reset : bool
        if it has to be emptied first.
    home : bool
        if True, returns `HOME/tmp/OGGM` instead

    Returns
    -------
    the path to the temporary directory
    """

    basedir = (os.path.join(os.path.expanduser('~'), 'tmp') if home
               else tempfile.gettempdir())
    return mkdir(os.path.join(basedir, 'OGGM', dirname), reset=reset)


# alias
get_temp_dir = gettempdir


def get_sys_info():
    """Returns system information as a list of tuples"""

    blob = []
    try:
        (sysname, nodename, release,
         version, machine, processor) = platform.uname()
        blob.extend([
            ("python", "%d.%d.%d.%s.%s" % sys.version_info[:]),
            ("python-bits", struct.calcsize("P") * 8),
            ("OS", "%s" % (sysname)),
            ("OS-release", "%s" % (release)),
            ("machine", "%s" % (machine)),
            ("processor", "%s" % (processor)),
        ])
    except BaseException:
        pass

    return blob


def get_env_info():
    """Returns env information as a list of tuples"""

    deps = [
        # (MODULE_NAME, f(mod) -> mod version)
        ("oggm", lambda mod: mod.__version__),
        ("numpy", lambda mod: mod.__version__),
        ("scipy", lambda mod: mod.__version__),
        ("pandas", lambda mod: mod.__version__),
        ("geopandas", lambda mod: mod.__version__),
        ("netCDF4", lambda mod: mod.__version__),
        ("matplotlib", lambda mod: mod.__version__),
        ("rasterio", lambda mod: mod.__version__),
        ("fiona", lambda mod: mod.__version__),
        ("pyproj", lambda mod: mod.__version__),
        ("shapely", lambda mod: mod.__version__),
        ("xarray", lambda mod: mod.__version__),
        ("dask", lambda mod: mod.__version__),
        ("salem", lambda mod: mod.__version__),
    ]

    deps_blob = list()
    for (modname, ver_f) in deps:
        try:
            if modname in sys.modules:
                mod = sys.modules[modname]
            else:
                mod = importlib.import_module(modname)
            ver = ver_f(mod)
            deps_blob.append((modname, ver))
        except BaseException:
            deps_blob.append((modname, None))

    return deps_blob


def get_git_ident():
    ident_str = '$Id$'
    if ":" not in ident_str:
        return 'no_git_id'
    return ident_str.replace("$", "").replace("Id:", "").replace(" ", "")


def show_versions(logger=None):
    """Prints the OGGM version and other system information.

    Parameters
    ----------
    logger : optional
        the logger you want to send the printouts to. If None, will use stdout

    Returns
    -------
    the output string
    """

    sys_info = get_sys_info()
    deps_blob = get_env_info()

    out = ['# OGGM environment: ']
    out.append("## System info:")
    for k, stat in sys_info:
        out.append("    %s: %s" % (k, stat))
    out.append("## Packages info:")
    for k, stat in deps_blob:
        out.append("    %s: %s" % (k, stat))

    if logger is not None:
        logger.workflow('\n'.join(out))

    return '\n'.join(out)


def raise_oob_error(data: np.ndarray, name: str, msg: str = ""):
    """Raises an out-of-bound error and displays data bounds."""
    text = f"{name} is OOB: {data.min()}, {data.max()}.\n{msg}"
    raise ValueError(text)


class SuperclassMeta(type):
    """Metaclass for abstract base classes.

    http://stackoverflow.com/questions/40508492/python-sphinx-inherit-
    method-documentation-from-superclass
    """
    def __new__(mcls, classname, bases, cls_dict):
        cls = super().__new__(mcls, classname, bases, cls_dict)
        for name, member in cls_dict.items():
            if not getattr(member, '__doc__'):
                try:
                    member.__doc__ = getattr(bases[-1], name).__doc__
                except AttributeError:
                    pass
        return cls


class LRUFileCache():
    """A least recently used cache for temporary files.

    The files which are no longer used are deleted from the disk.
    """

    def __init__(self, l0=None, maxsize=None):
        """Instantiate.

        Parameters
        ----------
        l0 : list
            a list of file paths
        maxsize : int
            the max number of files to keep
        """
        self.files = [] if l0 is None else l0
        # if no maxsize is specified, use value from configuration
        maxsize = cfg.PARAMS['lru_maxsize'] if maxsize is None else maxsize
        self.maxsize = maxsize
        self.purge()

    def purge(self):
        """Remove expired entries."""
        if len(self.files) > self.maxsize:
            fpath = self.files.pop(0)
            if os.path.exists(fpath):
                os.remove(fpath)

    def append(self, fpath):
        """Append a file to the list."""
        if fpath not in self.files:
            self.files.append(fpath)
        self.purge()


def lazy_property(fn):
    """Decorator that makes a property lazy-evaluated."""

    attr_name = '_lazy_' + fn.__name__

    @property
    @wraps(fn)
    def _lazy_property(self):
        if not hasattr(self, attr_name):
            setattr(self, attr_name, fn(self))
        return getattr(self, attr_name)

    return _lazy_property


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
        # deleting stuff takes time
        while os.path.exists(path):  # check if it still exists
            pass
    try:
        os.makedirs(path)
    except FileExistsError:
        pass
    return path


def include_patterns(*patterns):
    """Factory function that can be used with copytree() ignore parameter.

    Arguments define a sequence of glob-style patterns
    that are used to specify what files to NOT ignore.
    Creates and returns a function that determines this for each directory
    in the file hierarchy rooted at the source directory when used with
    shutil.copytree().

    https://stackoverflow.com/questions/35155382/copying-specific-files-to-a-
    new-folder-while-maintaining-the-original-subdirect
    """

    def _ignore_patterns(path, names):
        # This is our cuisine
        bname = os.path.basename(path)
        if 'divide' in bname or 'log' in bname:
            keep = []
        else:
            keep = set(name for pattern in patterns
                       for name in fnmatch.filter(names, pattern))
        ignore = set(name for name in names
                     if name not in keep and not
                     os.path.isdir(os.path.join(path, name)))
        return ignore

    return _ignore_patterns


class ncDataset(netCDF4.Dataset):
    """Wrapper around netCDF4 setting auto_mask to False"""

    def __init__(self, *args, **kwargs):
        super(ncDataset, self).__init__(*args, **kwargs)
        self.set_auto_mask(False)


def pipe_log(gdir, task_func_name, err=None):
    """Log the error in a specific directory."""

    time_str = datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')

    # Defaults to working directory: it must be set!
    if not cfg.PATHS['working_dir']:
        warnings.warn("Cannot log to file without a valid "
                      "cfg.PATHS['working_dir']!", RuntimeWarning)
        return

    fpath = os.path.join(cfg.PATHS['working_dir'], 'log')
    mkdir(fpath)

    fpath = os.path.join(fpath, gdir.rgi_id)

    sep = '; '

    if err is not None:
        fpath += '.ERROR'
    else:
        return  # for now
        fpath += '.SUCCESS'

    with open(fpath, 'a') as f:
        f.write(time_str + sep + task_func_name + sep)
        if err is not None:
            f.write(err.__class__.__name__ + sep + '{}\n'.format(err))
        else:
            f.write(sep + '\n')


class DisableLogger():
    """Context manager to temporarily disable all loggers."""

    def __enter__(self):
        logging.disable(logging.CRITICAL)

    def __exit__(self, a, b, c):
        logging.disable(logging.NOTSET)


class _TaskTimeoutError(TimeoutError):
    """Raised in a task which runs longer than PARAMS['task_timeout']."""


def _timeout_handler(signum, frame):
    raise _TaskTimeoutError('This task was killed because of timeout')


class entity_task(object):
    """Decorator for common job-controlling logic.

    All tasks share common operations. This decorator is here to handle them:
    exceptions, logging, and (some day) database for job-controlling.
    """

    def __init__(self, log, writes=[], fallback=None,
                 workflow_return_value=True, name_kwarg=None):
        """Decorator syntax: ``@entity_task(log, writes=['dem', 'outlines'])``

        Parameters
        ----------
        log: logger
            module logger
        writes: list
            list of files that the task will write down to disk (must be
            available in ``cfg.BASENAMES``)
        fallback: python function
            will be executed on gdir if entity_task fails
        workflow_return_value: bool
            whether ``workflow.execute_entity_task`` collects the return
            value of this task. Set this to False for tasks returning objects
            which are not useful in production but use a lot of memory (the
            model objects returned by the ``run_*`` tasks, for example).
            Calling the task directly (``tasks.run_random_climate(gdir)``)
            is unaffected by this, and callers of ``execute_entity_task``
            can still ask for the values explicitly with ``return_value=True``.
        name_kwarg: str
            the name of a keyword argument whose value is appended to the
            task name in the glacier directory log, for tasks which run once
            per value (e.g. ``apply_addon``, once per add-on). Otherwise
            ``auto_skip_task`` would skip all runs after the first one.
        """
        self.log = log
        self.writes = writes
        self.fallback = fallback
        self.workflow_return_value = workflow_return_value
        self.name_kwarg = name_kwarg

        cnt = ['    Notes']
        cnt += ['    -----']
        cnt += ['    Files written to the glacier directory:']

        for k in sorted(writes):
            cnt += [cfg.BASENAMES.doc_str(k)]
        self.iodoc = '\n'.join(cnt)

    def __call__(self, task_func):
        """Decorate."""

        # Add to the original docstring
        if task_func.__doc__ is None:
            raise RuntimeError('Entity tasks should have a docstring!')

        task_func.__doc__ = '\n'.join((task_func.__doc__, self.iodoc))

        @wraps(task_func)
        def _entity_task(gdir, *, reset=None, print_log=True,
                         return_value=True, continue_on_error=None,
                         add_to_log_file=True, **kwargs):

            settings_filesuffix = kwargs.get('settings_filesuffix', '')
            gdir.settings_filesuffix = settings_filesuffix

            observations_filesuffix = kwargs.get('observations_filesuffix', '')
            gdir.observations_filesuffix = observations_filesuffix

            if reset is None:
                reset = not cfg.PARAMS['auto_skip_task']

            if continue_on_error is None:
                continue_on_error = cfg.PARAMS['continue_on_error']

            task_name = task_func.__name__

            # Filesuffix are typically used to differentiate tasks
            fsuffix = settings_filesuffix
            if kwargs.get('filesuffix', False):
                fsuffix += kwargs.get('filesuffix', False)
            if kwargs.get('output_filesuffix', False):
                fsuffix += kwargs.get('output_filesuffix', False)
            if fsuffix:
                task_name += fsuffix
            if self.name_kwarg and kwargs.get(self.name_kwarg):
                task_name += f'_{kwargs[self.name_kwarg]}'

            # Do we need to run this task?
            s = gdir.get_task_status(task_name)
            if not reset and s and ('SUCCESS' in s):
                return

            # Log what we are doing
            if print_log:
                self.log.info('(%s) %s', gdir.rgi_id, task_name)

            # Run the task. Its name is kept in the gdir while it runs:
            # the settings record which task read a build parameter first
            running_tasks = gdir.__dict__.setdefault('_running_tasks', [])
            running_tasks.append(task_func.__name__)
            # The timeout is for the outermost task: a task called by
            # another task (run_with_hydro calls the run tasks, the dynamic
            # melt_f calibration calls run_dynamic_spinup many times) must
            # not restart or cancel the alarm of the task which called it
            is_nested = len(running_tasks) > 1
            # an integer number of seconds (signal.alarm accepts nothing
            # else), also when the parameter was set as a float
            task_timeout = 0
            if not is_nested:
                task_timeout = int(np.ceil(gdir.settings['task_timeout']))
            try:
                if task_timeout > 0:
                    signal.signal(signal.SIGALRM, _timeout_handler)
                    signal.alarm(task_timeout)
                ex_t = time.time()
                try:
                    out = task_func(gdir, **kwargs)
                finally:
                    # also when the task fails: the alarm would otherwise
                    # go off later, outside of the task
                    if task_timeout > 0:
                        signal.alarm(0)
                ex_t = time.time() - ex_t
                # these delete the directory: there is nothing to log to
                if task_name not in ('gdir_to_tar', 'gdir_to_archive'):
                    if add_to_log_file:
                        gdir.log(task_name, task_time=ex_t)
            except Exception as err:
                # Something happened
                out = None
                if add_to_log_file:
                    gdir.log(task_name, err=err)
                    pipe_log(gdir, task_name, err=err)
                if print_log:
                    self.log.error('%s occurred during task %s on %s: %s',
                                   type(err).__name__, task_name,
                                   gdir.rgi_id, str(err))
                # a timeout ends the outermost task, not only the nested
                # task which was running when the time was over
                if (not continue_on_error or
                        isinstance(err, BuildParamsMismatchError) or
                        (is_nested and isinstance(err, _TaskTimeoutError))):
                    raise

                if self.fallback is not None:
                    out = self.fallback(gdir)
            finally:
                running_tasks.pop()
            if return_value:
                return out

        _entity_task.__dict__['is_entity_task'] = True
        # read by workflow.execute_entity_task to decide whether the return
        # values are worth shipping back to the main process (see __init__)
        _entity_task.__dict__['workflow_return_value'] = self.workflow_return_value
        # adds the possibility to use a function, decorated as entity_task,
        # without its decoration.
        _entity_task.unwrapped = task_func
        return _entity_task


class global_task(object):
    """Decorator for common job-controlling logic.

    Indicates that this task expects a list of all GlacierDirs as parameter
    instead of being called once per dir.
    """

    def __init__(self, log):
        """Decorator syntax: ``@global_task(log)``

        Parameters
        ----------
        log: logger
            module logger
        """
        self.log = log

    def __call__(self, task_func):
        """Decorate."""

        @wraps(task_func)
        def _global_task(gdirs, **kwargs):

            # Should be iterable
            gdirs = tolist(gdirs)

            self.log.workflow('Applying global task %s on %s glaciers',
                              task_func.__name__, len(gdirs))

            # Run the task
            return task_func(gdirs, **kwargs)

        _global_task.__dict__['is_global_task'] = True
        return _global_task


def get_ref_mb_glaciers_candidates(rgi_version=None):
    """Reads in the WGMS list of glaciers with available MB data.

    Can be found afterwards (and extended) in cdf.DATA['RGIXX_ref_ids'].
    """

    rgi_version = _rgi_version_or_default(rgi_version)

    if len(rgi_version) == 2:
        # We might change this one day
        rgi_version = rgi_version[:1]

    key = 'RGI{}0_ref_ids'.format(rgi_version)

    if key not in cfg.DATA:
        flink, _ = get_wgms_files()
        cfg.DATA[key] = flink['RGI{}0_ID'.format(rgi_version)].tolist()

    return cfg.DATA[key]


@global_task(log)
def get_ref_mb_glaciers(gdirs, y0=None, y1=None):
    """Get the list of glaciers we have valid mass balance measurements for.

    To be valid glaciers must have more than 5 years of measurements and
    be land terminating. Therefore, the list depends on the time period of the
    baseline climate data and this method selects them out of a list
    of potential candidates (`gdirs` arg).

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        list of glaciers to check for valid reference mass balance data
    y0 : int
        first year of the period to consider. Default: the first year of
        the baseline climate data
    y1 : int
        last year of the period to consider. Default: the last year of
        the baseline climate data

    Returns
    -------
    ref_gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        list of those glaciers with valid reference mass balance data

    See Also
    --------
    get_ref_mb_glaciers_candidates
    """

    # Get the links
    ref_ids = get_ref_mb_glaciers_candidates(gdirs[0].rgi_version)

    # We remove tidewater glaciers and glaciers with < 5 years
    ref_gdirs = []
    for g in gdirs:
        if g.rgi_id not in ref_ids or g.is_tidewater:
            continue
        try:
            mbdf = g.get_ref_mb_data(y0=y0, y1=y1)
            if len(mbdf) >= 5:
                ref_gdirs.append(g)
        except RuntimeError as e:
            if 'Please process some climate data before call' in str(e):
                raise
    return ref_gdirs


def get_rgi70C_year(rgi_id):
    """Temporary function to fetch the rgi outline year for RGI70C ids.
    """

    key = 'RGI70C_rgi_year'
    if key not in cfg.DATA:
        from oggm.utils._downloads import get_lock, file_downloader
        with get_lock():
            if key not in cfg.DATA:
                fp = file_downloader('https://cluster.klima.uni-bremen.de/~oggm/'
                                     'ref_mb_params/oggm_v1.6/inv_rgi7/'
                                     'rgi7c_rgi_year_2025.1.csv')
                cfg.DATA[key] = pd.read_csv(fp, index_col=0)['rgi_year']

    return int(cfg.DATA[key].loc[rgi_id])


def _chaikins_corner_cutting(line, refinements=5):
    """Some magic here.

    https://stackoverflow.com/questions/47068504/where-to-find-python-
    implementation-of-chaikins-corner-cutting-algorithm
    """
    coords = np.array(line.coords)

    for _ in range(refinements):
        L = coords.repeat(2, axis=0)
        R = np.empty_like(L)
        R[0] = L[0]
        R[2::2] = L[1:-1:2]
        R[1:-1:2] = L[2::2]
        R[-1] = L[-1]
        coords = L * 0.75 + R * 0.25

    return shpg.LineString(coords)


@entity_task(log)
def get_centerline_lonlat(gdir,
                          keep_main_only=False,
                          flowlines_output=False,
                          ensure_exterior_match=False,
                          geometrical_widths_output=False,
                          corrected_widths_output=False,
                          to_crs='wgs84',
                          simplify_line_before=0,
                          corner_cutting=0,
                          simplify_line_after=0):
    """Helper task to convert the centerlines to a shapefile

    Parameters
    ----------
    gdir : the glacier directory
    flowlines_output : create a shapefile for the flowlines
    ensure_exterior_match : per design, OGGM centerlines match the underlying
    DEM grid. This may imply that they do not "touch" the exterior outlines
    of the glacier in vector space. Set this to True to correct for that.
    geometrical_widths_output : for the geometrical widths
    corrected_widths_output : for the corrected widths

    Returns
    -------
    a shapefile
    """
    if flowlines_output or geometrical_widths_output or corrected_widths_output:
        cls = gdir.read_store('inversion_flowlines')
    else:
        cls = gdir.read_store('centerlines')

    exterior = None
    if ensure_exterior_match:
        exterior = gdir.read_shapefile('outlines')
        # Transform to grid
        tra_func = partial(gdir.grid.transform, crs=exterior.crs)
        exterior = shpg.Polygon(shp_trafo(tra_func, exterior.geometry[0].exterior))

    tra_func = partial(gdir.grid.ij_to_crs, crs=to_crs)

    olist = []
    for j, cl in enumerate(cls):
        mm = 1 if j == (len(cls)-1) else 0
        if keep_main_only and mm == 0:
            continue
        if corrected_widths_output:
            dis_on_line = cl.dis_on_line * gdir.grid.dx
            for wi, cur, (n1, n2), wi_m, d in zip(cl.widths, cl.line.coords,
                                                  cl.normals, cl.widths_m,
                                                  dis_on_line):
                _l = shpg.LineString([shpg.Point(cur + wi / 2. * n1),
                                      shpg.Point(cur + wi / 2. * n2)])
                gs = dict()
                gs['RGIID'] = gdir.rgi_id
                gs['SEGMENT_ID'] = j
                gs['DISONLINE'] = d
                gs['MAIN'] = mm
                gs['WIDTH_m'] = wi_m
                gs['geometry'] = shp_trafo(tra_func, _l)
                olist.append(gs)
        elif geometrical_widths_output:
            dis_on_line = cl.dis_on_line * gdir.grid.dx
            for _l, d in zip(cl.geometrical_widths, dis_on_line):
                wi_m = _l.length * gdir.grid.dx
                gs = dict()
                gs['RGIID'] = gdir.rgi_id
                gs['SEGMENT_ID'] = j
                gs['DISONLINE'] = d
                gs['MAIN'] = mm
                gs['WIDTH_m'] = wi_m
                gs['geometry'] = shp_trafo(tra_func, _l)
                olist.append(gs)
        else:
            gs = dict()
            gs['RGIID'] = gdir.rgi_id
            gs['SEGMENT_ID'] = j
            gs['STRAHLER'] = cl.order
            if mm == 0:
                gs['OUTFLOW_ID'] = cls.index(cl.flows_to)
            else:
                gs['OUTFLOW_ID'] = -1
            gs['LE_SEGMENT'] = np.rint(np.max(cl.dis_on_line) * gdir.grid.dx)
            gs['MAIN'] = mm
            line = cl.line
            if ensure_exterior_match:
                # Extend line at the start by 10
                fs = shpg.LineString(line.coords[:2])
                # First check if this is necessary - this segment should
                # be within the geometry or it's already good to go
                if fs.within(exterior):
                    fs = shpa.scale(fs, xfact=3, yfact=3, origin=fs.boundary.geoms[1])
                    line = shpg.LineString([*fs.coords, *line.coords[2:]])
                # If last also extend at the end
                if mm == 1:
                    ls = shpg.LineString(line.coords[-2:])
                    if ls.within(exterior):
                        ls = shpa.scale(ls, xfact=3, yfact=3, origin=ls.boundary.geoms[0])
                        line = shpg.LineString([*line.coords[:-2], *ls.coords])

                # Simplify and smooth?
                if simplify_line_before:
                    line = line.simplify(simplify_line_before)
                if corner_cutting:
                    line = _chaikins_corner_cutting(line, corner_cutting)
                if simplify_line_after:
                    line = line.simplify(simplify_line_after)

                # Intersect with exterior geom
                line = line.intersection(exterior)
                if line.geom_type in ['MultiLineString', 'GeometryCollection']:
                    # Take the longest
                    lens = [il.length for il in line.geoms]
                    line = line.geoms[np.argmax(lens)]

                # Recompute length
                gs['LE_SEGMENT'] = np.rint(line.length * gdir.grid.dx)
            gs['geometry'] = shp_trafo(tra_func, line)
            olist.append(gs)

    return olist


def _write_shape_to_disk(
    gdf: gpd.GeoDataFrame, fpath: str | Path, to_tar: bool = False
) -> None:
    """Write a shapefile to disk with optional compression.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        The data to write
    fpath : str or Path
        Where to write the file - should end with .shp
    to_tar : bool, default False
        Put the files in a `.tar` file.
        If `cfg.PARAMS['use_compression']`, also compress to .gz
    """

    if isinstance(fpath, Path):
        fpath = str(fpath)

    if not fpath.endswith(".shp"):
        raise ValueError("File ending should be .shp")

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'GeoSeries.notna', UserWarning)
        gdf.to_file(fpath)

    if not to_tar:
        # Done here
        return

    # Write them in tar
    fpath = fpath.replace('.shp', '.tar')
    mode = 'w'
    if cfg.PARAMS['use_compression']:
        fpath += '.gz'
        mode += ':gz'
    if os.path.exists(fpath):
        os.remove(fpath)

    # bare `<stem>.*` glob would catch unrelated siblings like `<stem>.parquet`
    stem = fpath.replace('.gz', '').replace('.tar', '')
    side_exts = ('.shp', '.shx', '.dbf', '.prj', '.cpg', '.properties')
    fs = [stem + ext for ext in side_exts if os.path.exists(stem + ext)]
    # Add them to tar
    with tarfile.open(fpath, mode=mode) as tf:
        for ff in fs:
            tf.add(ff, arcname=os.path.basename(ff))

    # Delete the old ones
    for ff in fs:
        os.remove(ff)


@global_task(log)
def write_centerlines_to_shape(gdirs, *, path=True, to_tar=False,
                               to_crs='EPSG:4326',
                               filesuffix='', flowlines_output=False,
                               ensure_exterior_match=False,
                               geometrical_widths_output=False,
                               corrected_widths_output=False,
                               keep_main_only=False,
                               simplify_line_before=0,
                               corner_cutting=0,
                               simplify_line_after=0):
    """Write the centerlines to a shapefile.

    Parameters
    ----------
    gdirs:
        the list of GlacierDir to process.
    path: str or bool
        Set to "True" in order  to store the shape in the working directory
        Set to a str path to store the file to your chosen location
    to_tar : bool
        put the files in a .tar file. If cfg.PARAMS['use_compression'],
        also compress to .gz
    filesuffix : str
        add a suffix to the output file
    flowlines_output : bool
        output the OGGM flowlines instead of the centerlines
    geometrical_widths_output : bool
        output the geometrical widths instead of the centerlines
    corrected_widths_output : bool
        output the corrected widths instead of the centerlines
    ensure_exterior_match : bool
        per design, the centerlines will match the underlying DEM grid.
        This may imply that they do not "touch" the exterior outlines of the
        glacier in vector space. Set this to True to correct for that.
    to_crs : str
        write the shape to another coordinate reference system (CRS)
    keep_main_only : bool
        write only the main flowlines to the output files
    simplify_line_before : float
        apply shapely's `simplify` method to the line before corner cutting.
        It is a cosmetic option: it avoids hard "angles" in the centerlines.
        All points in the simplified object will be within the tolerance
        distance of the original geometry (units: grid points). A good
        value to test first is 0.75
    corner_cutting : int
        apply the Chaikin's corner cutting algorithm to the geometry before
        writing. The integer represents the number of refinements to apply.
        A good first value to test is 3.
    simplify_line_after : float
        apply shapely's `simplify` method to the line *after* corner cutting.
        This is to reduce the size of the geometries after they have been
        smoothed. The default value of 0 is fine if you use corner cutting less
        than 4. Otherwize try a small number, like 0.05 or 0.1.
    """
    from oggm.workflow import execute_entity_task

    if isinstance(path, bool) and path:
        path = os.path.join(
            cfg.PATHS["working_dir"],
            "glacier_centerlines" + filesuffix + ".shp",
        )

    _to_crs = salem.check_crs(to_crs)
    if not _to_crs:
        raise InvalidParamsError(f'CRS not understood: {to_crs}')

    log.workflow('write_centerlines_to_shape on {} ...'.format(path))

    olist = execute_entity_task(get_centerline_lonlat, gdirs,
                                flowlines_output=flowlines_output,
                                ensure_exterior_match=ensure_exterior_match,
                                geometrical_widths_output=geometrical_widths_output,
                                corrected_widths_output=corrected_widths_output,
                                keep_main_only=keep_main_only,
                                simplify_line_before=simplify_line_before,
                                corner_cutting=corner_cutting,
                                simplify_line_after=simplify_line_after,
                                to_crs=_to_crs)
    # filter for none
    olist = [o for o in olist if o is not None]
    odf = gpd.GeoDataFrame(itertools.chain.from_iterable(olist), crs=to_crs)
    odf = odf.sort_values(by=['RGIID', 'SEGMENT_ID'])
    # Sanity checks to avoid bad surprises
    gtype = np.array([g.geom_type for g in odf.geometry])
    if 'GeometryCollection' in gtype:
        errdf = odf.loc[gtype == 'GeometryCollection']
        with warnings.catch_warnings():
            # errdf.length warns because of use of wgs84
            warnings.filterwarnings("ignore", category=UserWarning)
            if not np.all(errdf.length) == 0:
                errdf = errdf.loc[errdf.length > 0]
                raise RuntimeError('Some geometries are non-empty GeometryCollection '
                                   f'at RGI Ids: {errdf.RGIID.values}')
    _write_shape_to_disk(odf, path, to_tar=to_tar)


class compile_to_netcdf(object):
    """Decorator for common compiling NetCDF files logic.

    All compile_* tasks can be optimized the same way, by using temporary
    files and merging them afterwards.
    """

    def __init__(self, log):
        """Decorator syntax: ``@compile_to_netcdf(log, n_tmp_files=100)``

        Parameters
        ----------
        log: logger
            module logger
        tmp_file_size: int
            number of glacier directories per temporary files
        """
        self.log = log

    def __call__(self, task_func):
        """Decorate."""

        @wraps(task_func)
        def _compile_to_netcdf(gdirs, input_filesuffix='',
                               output_filesuffix='',
                               path=True,
                               tmp_file_size=100,
                               **kwargs):

            if not output_filesuffix:
                output_filesuffix = input_filesuffix

            gdirs = tolist(gdirs)
            task_name = task_func.__name__
            output_base = task_name.replace('compile_', '')

            if path is True:
                path = os.path.join(cfg.PATHS['working_dir'],
                                    output_base + output_filesuffix + '.nc')

            self.log.workflow('Applying %s on %d gdirs.',
                              task_name, len(gdirs))

            # Run the task
            # If small gdir size, no need for temporary files
            if len(gdirs) < tmp_file_size or not path:
                return task_func(gdirs, input_filesuffix=input_filesuffix,
                                 path=path, **kwargs)

            # Otherwise, divide and conquer
            sub_gdirs = [gdirs[i: i + tmp_file_size] for i in
                         range(0, len(gdirs), tmp_file_size)]

            tmp_paths = [os.path.join(cfg.PATHS['working_dir'],
                                      'compile_tmp_{:06d}.nc'.format(i))
                         for i in range(len(sub_gdirs))]

            good_paths = []
            failed_exception = None
            for spath, sgdirs in zip(tmp_paths, sub_gdirs):
                try:
                    task_func(sgdirs, input_filesuffix=input_filesuffix,
                              path=spath, **kwargs)
                    good_paths.append(spath)
                except BaseException as err:
                    failed_exception = err
                    # If this chunk failed, remove its temporary file
                    try:
                        os.remove(spath)
                    except FileNotFoundError:
                        pass

            if not good_paths:
                raise failed_exception

            tmp_paths = good_paths

            # Ok, now merge and return
            try:
                with xr.open_mfdataset(tmp_paths, combine='nested',
                                       concat_dim='rgi_id') as ds:
                    # the .load() is actually quite uncool here, but it solves
                    # an unbelievable stalling problem in multiproc
                    ds.load().to_netcdf(path)
            except TypeError:
                # xr < v 0.13
                with xr.open_mfdataset(tmp_paths, concat_dim='rgi_id') as ds:
                    # the .load() is actually quite uncool here, but it solves
                    # an unbelievable stalling problem in multiproc
                    ds.load().to_netcdf(path)

            # The temporary files are merged, we don't need them anymore
            for spath in tmp_paths:
                os.remove(spath)

            # We can't return the dataset without loading it, so we don't
            return None

        return _compile_to_netcdf


@entity_task(log)
def merge_consecutive_run_outputs(gdir,
                                  input_filesuffix_1=None,
                                  input_filesuffix_2=None,
                                  output_filesuffix=None,
                                  delete_input=False):
    """Merges the output of two model_diagnostics files into one.

    It assumes that the last time of file1 is equal to the first time of file2.

    Parameters
    ----------
    gdir : the glacier directory
    input_filesuffix_1 : str
        how to recognize the first file
    input_filesuffix_2 : str
        how to recognize the second file
    output_filesuffix : str
        where to write the output (default: no suffix)

    Returns
    -------
    The merged dataset
    """

    # Read in the input files and check
    fp1 = gdir.get_filepath('model_diagnostics', filesuffix=input_filesuffix_1)
    with xr.open_dataset(fp1) as ds:
        ds1 = ds.load()
    fp2 = gdir.get_filepath('model_diagnostics', filesuffix=input_filesuffix_2)
    with xr.open_dataset(fp2) as ds:
        ds2 = ds.load()
    if ds1.time[-1] != ds2.time[0]:
        raise InvalidWorkflowError('The two files are incompatible by time')

    # Samity check for all variables as well
    for v in ds1:
        if not np.all(np.isfinite(ds1[v].data[-1])):
            # This is the last year of hydro output - we will discard anyway
            continue
        if np.allclose(ds1[v].data[-1], ds2[v].data[0]):
            # This means that we're OK - the two match
            continue

        # This has to be a bucket of some sort, probably snow or calving
        if len(ds2[v].data.shape) == 1:
            if ds2[v].data[0] != 0:
                raise InvalidWorkflowError('The two files seem incompatible '
                                           f'by data on variable : {v}')
            bucket = ds1[v].data[-1]
        elif len(ds2[v].data.shape) == 2:
            if ds2[v].data[0, 0] != 0:
                raise InvalidWorkflowError('The two files seem incompatible '
                                           f'by data on variable : {v}')
            bucket = ds1[v].data[-1, -1]
        # Carry it to the rest
        ds2[v] = ds2[v] + bucket

    # Merge by removing the last step of file 1 and delete the files if asked
    out_ds = xr.concat([ds1.isel(time=slice(0, -1)), ds2], dim='time')
    # xr.concat keeps the attrs of the first file only, which silently loses
    # the ones set by the second run alone - e.g. the `partial_output` and
    # `error_during_run` flags of a truncated run. Keep both, the first file
    # winning on the keys they share (as before).
    out_ds.attrs = {**ds2.attrs, **ds1.attrs}
    if delete_input:
        os.remove(fp1)
        os.remove(fp2)
    # Write out and return
    fp = gdir.get_filepath('model_diagnostics', filesuffix=output_filesuffix)
    out_ds.to_netcdf(fp)
    return out_ds


def _time_index(time, t):
    """Index in `time` (sorted ascending) of the entry matching `t`.

    Robust to tiny floating point representation differences between files
    (used by compile_run_output instead of an exact `==` lookup, which can
    raise an opaque IndexError). Asserts a near-exact match so genuine
    misalignment still errors clearly.
    """
    time = np.asarray(time)
    idx = int(np.searchsorted(time, t))
    cands = [c for c in (idx - 1, idx, idx + 1) if 0 <= c < len(time)]
    best = min(cands, key=lambda c: abs(time[c] - t))
    if not np.isclose(time[best], t, atol=1e-4):
        raise InvalidWorkflowError(
            'Could not align time {} when compiling output (closest '
            'available time is {}).'.format(t, time[best]))
    return best


@global_task(log)
@compile_to_netcdf(log)
def compile_run_output(gdirs, path=True, input_filesuffix='',
                       use_compression=True):
    """Compiles the output of the model runs of several gdirs into one file.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    path : str
        where to store (default is on the working dir).
        Set to `False` to disable disk storage.
    input_filesuffix : str
        the filesuffix of the files to be compiled
    use_compression : bool
        use zlib compression on the output netCDF files

    Returns
    -------
    ds : :py:class:`xarray.Dataset`
        compiled output
    """

    # Get the dimensions of all this
    rgi_ids = [gd.rgi_id for gd in gdirs]

    # To find the longest time, we have to open all files unfortunately, we
    # also create a list of all data variables (in case not all files contain
    # the same data variables), and finally we decide on the name of "3d"
    # variables in case we have daily
    time_info = {}
    time_keys = ['hydro_year', 'hydro_month', 'calendar_year', 'calendar_month']
    allowed_data_vars = ['volume_m3', 'volume_bsl_m3', 'volume_bwl_m3',
                         'volume_m3_min_h',  # only here for back compatibility
                         # as it is a variable in gdirs v1.6 2023.1
                         'area_m2', 'area_min_h_m2', 'length_m', 'calving_m3',
                         'calving_rate_myr', 'off_area',
                         'on_area', 'model_mb', 'is_fixed_geometry_spinup',
                         'volume_ice_m3', 'volume_firn_m3', 'mass_kg',
                         'mass_ice_kg', 'mass_firn_kg']
    for gi in range(10):
        allowed_data_vars += [f'terminus_thick_{gi}']
    # this hydro variables can be _monthly or _daily
    hydro_vars = ['melt_off_glacier', 'melt_on_glacier',
                  'snow_melt_on_glacier', 'firn_melt_on_glacier',
                  'ice_melt_on_glacier',
                  'liq_prcp_off_glacier', 'liq_prcp_on_glacier',
                  'snowfall_off_glacier', 'snowfall_on_glacier',
                  'melt_residual_off_glacier', 'melt_residual_on_glacier',
                  'snow_bucket', 'residual_mb',
                  # These two are per glacier means, i.e. a regional average
                  # has to be area-weighted by the user
                  'temp_on_glacier', 'temp_ref_area']
    for v in hydro_vars:
        allowed_data_vars += [v]
        allowed_data_vars += [v + '_monthly']
        allowed_data_vars += [v + '_daily']
    data_vars = {}
    name_2d_dim = 'month_2d'
    contains_3d_data = False
    for gd in gdirs:
        fp = gd.get_filepath('model_diagnostics', filesuffix=input_filesuffix)
        try:
            with ncDataset(fp) as ds:
                time = ds.variables['time'][:]
                if 'time' not in time_info:
                    time_info['time'] = time
                    for cn in time_keys:
                        time_info[cn] = ds.variables[cn][:]
                else:
                    # Here we may need to append or add stuff
                    ot = time_info['time']
                    if time[0] > ot[-1] or time[-1] < ot[0]:
                        raise InvalidWorkflowError('Trying to compile output '
                                                   'without overlap.')
                    if time[-1] > ot[-1]:
                        p = _time_index(time, ot[-1]) + 1
                        time_info['time'] = np.append(ot, time[p:])
                        for cn in time_keys:
                            time_info[cn] = np.append(time_info[cn],
                                                      ds.variables[cn][p:])
                    if time[0] < ot[0]:
                        p = _time_index(time, ot[0])
                        time_info['time'] = np.append(time[:p], ot)
                        for cn in time_keys:
                            time_info[cn] = np.append(ds.variables[cn][:p],
                                                      time_info[cn])

                # check if their are new data variables and add them
                for vn in ds.variables:
                    # exclude time variables
                    if vn in ['month_2d', 'calendar_month_2d',
                              'hydro_month_2d']:
                        name_2d_dim = 'month_2d'
                        contains_3d_data = True
                    elif vn in ['day_2d', 'calendar_day_2d', 'hydro_day_2d']:
                        name_2d_dim = 'day_2d'
                        contains_3d_data = True
                    elif vn in allowed_data_vars:
                        # check if data variable is new
                        if vn not in data_vars.keys():
                            data_vars[vn] = dict()
                            data_vars[vn]['dims'] = ds.variables[vn].dimensions
                            data_vars[vn]['attrs'] = dict()
                            for attr in ds.variables[vn].ncattrs():
                                if attr not in ['_FillValue', 'coordinates',
                                                'dtype']:
                                    data_vars[vn]['attrs'][attr] = getattr(
                                        ds.variables[vn], attr)
                    elif vn not in ['time'] + time_keys:
                        # This check has future developments in mind.
                        # If you end here it means the current data variable is
                        # not under the allowed_data_vars OR not under the
                        # defined time dimensions. If it is a new data variable
                        # add it to allowed_data_vars above (also add it to
                        # test_compile_run_output). If it is a new dimension
                        # handle it in the if/elif statements.
                        raise InvalidParamsError(f'The data variable "{vn}" '
                                                 'is not known. Is it new or '
                                                 'is it a new dimension? '
                                                 'Check comment above this '
                                                 'raise for more info!')

            # If this worked, keep it as template
            ppath = fp
        except FileNotFoundError:
            pass

    if 'time' not in time_info:
        raise RuntimeError('Found no valid glaciers!')

    # OK found it, open it and prepare the output
    with xr.open_dataset(ppath) as ds_diag:

        # Prepare output
        ds = xr.Dataset()

        # Global attributes
        ds.attrs['description'] = 'OGGM model output'
        ds.attrs['oggm_version'] = __version__
        ds.attrs['calendar'] = '365-day no leap'
        ds.attrs['creation_date'] = strftime("%Y-%m-%d %H:%M:%S", gmtime())

        # Copy coordinates
        time = time_info['time']
        ds.coords['time'] = ('time', time)
        ds['time'].attrs['description'] = 'Floating year'
        # New coord
        ds.coords['rgi_id'] = ('rgi_id', rgi_ids)
        ds['rgi_id'].attrs['description'] = 'RGI glacier identifier'
        # This is just taken from there
        for cn in ['hydro_year', 'hydro_month',
                   'calendar_year', 'calendar_month']:
            ds.coords[cn] = ('time', time_info[cn])
            ds[cn].attrs['description'] = ds_diag[cn].attrs['description']

        # Prepare the 2D variables
        shape = (len(time), len(rgi_ids))
        out_2d = dict()
        for vn in data_vars:
            if name_2d_dim in data_vars[vn]['dims']:
                continue
            var = dict()
            var['data'] = np.full(shape, np.nan)
            var['attrs'] = data_vars[vn]['attrs']
            out_2d[vn] = var

        # 1D Variables
        out_1d = dict()
        for vn, attrs in [('water_level', {'description': 'Calving water level',
                                           'units': 'm'}),
                          ('glen_a', {'description': 'Simulation Glen A',
                                      'units': ''}),
                          ('fs', {'description': 'Simulation sliding parameter',
                                  'units': ''}),
                          ]:
            var = dict()
            var['data'] = np.full(len(rgi_ids), np.nan)
            var['attrs'] = attrs
            out_1d[vn] = var

        # Maybe 3D?
        out_3d = dict()
        if contains_3d_data:
            # We have some 3d vars
            month_2d = ds_diag[name_2d_dim]
            ds.coords[name_2d_dim] = (name_2d_dim, month_2d.data)
            cn = f'calendar_{name_2d_dim}'
            ds.coords[cn] = (name_2d_dim, ds_diag[cn].values)

            shape = (len(time), len(month_2d), len(rgi_ids))
            for vn in data_vars:
                if name_2d_dim not in data_vars[vn]['dims']:
                    continue
                var = dict()
                var['data'] = np.full(shape, np.nan)
                var['attrs'] = data_vars[vn]['attrs']
                out_3d[vn] = var

    # Per-glacier run status (from global attributes). NaN means the file was
    # missing, 0 a complete run, 1 a run truncated by a mid-run error.
    is_partial = np.full(len(rgi_ids), np.nan)
    run_errors = np.array([''] * len(rgi_ids), dtype=object)

    # Read out
    for i, gdir in enumerate(gdirs):
        try:
            ppath = gdir.get_filepath('model_diagnostics',
                                      filesuffix=input_filesuffix)
            with ncDataset(ppath) as ds_diag:
                it = ds_diag.variables['time'][:]
                # A truncated file (store_output_on_error) is shorter - place
                # its data where it belongs and leave the rest as NaN.
                a = _time_index(time, it[0])
                b = _time_index(time, it[-1]) + 1
                for vn, var in out_2d.items():
                    # try statement if some data variables not in all files
                    try:
                        var['data'][a:b, i] = ds_diag.variables[vn][:]
                    except KeyError:
                        pass
                for vn, var in out_3d.items():
                    # try statement if some data variables not in all files
                    try:
                        var['data'][a:b, :, i] = ds_diag.variables[vn][:]
                    except KeyError:
                        pass
                for vn, var in out_1d.items():
                    var['data'][i] = ds_diag.getncattr(vn)
                # Did this run fail mid-simulation (store_output_on_error)?
                try:
                    ds_diag.getncattr('partial_output')
                    is_partial[i] = 1.
                    try:
                        run_errors[i] = ds_diag.getncattr('error_during_run')
                    except AttributeError:
                        pass
                except AttributeError:
                    is_partial[i] = 0.
        except FileNotFoundError:
            pass

    # To xarray
    for vn, var in out_2d.items():
        # Backwards compatibility - to remove one day...
        for r in ['_m3', '_m2', '_myr', '_m']:
            # Order matters
            vn = regexp.sub(r + '$', '', vn)
        ds[vn] = (('time', 'rgi_id'), var['data'])
        ds[vn].attrs = var['attrs']
    for vn, var in out_3d.items():
        ds[vn] = (('time', name_2d_dim, 'rgi_id'), var['data'])
        ds[vn].attrs = var['attrs']
    for vn, var in out_1d.items():
        ds[vn] = (('rgi_id', ), var['data'])
        ds[vn].attrs = var['attrs']

    # Run status (one value per glacier). Always present so that downstream
    # code can rely on it, even when no run was truncated.
    ds['is_partial_output'] = (('rgi_id', ), is_partial)
    ds['is_partial_output'].attrs['description'] = (
        'Whether the run was truncated by a mid-run error (1), completed '
        '(0) or the output file was missing (NaN)')
    ds['error_during_run'] = (('rgi_id', ), run_errors)
    ds['error_during_run'].attrs['description'] = (
        'Error message if the run failed mid-simulation, empty otherwise')

    # To file?
    if path:
        enc_var = {'dtype': 'float32'}
        if use_compression:
            enc_var['complevel'] = 5
            enc_var['zlib'] = True
        # Only the (numeric) float variables get the float32 encoding - not
        # e.g. the string `error_during_run`.
        encoding = {v: enc_var for v in ds.data_vars
                    if np.issubdtype(ds[v].dtype, np.floating)}
        ds.to_netcdf(path, encoding=encoding)

    return ds


@global_task(log)
@compile_to_netcdf(log)
def compile_climate_input(gdirs, path=True, filename='climate_historical',
                          input_filesuffix='', use_compression=True):
    """Merge the climate input files in the glacier directories into one file.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    path : str
        where to store (default is on the working dir).
        Set to `False` to disable disk storage.
    filename : str
        BASENAME of the climate input files
    input_filesuffix : str
        the filesuffix of the files to be compiled
    use_compression : bool
        use zlib compression on the output netCDF files

    Returns
    -------
    ds : :py:class:`xarray.Dataset`
        compiled climate data
    """

    # Get the dimensions of all this
    rgi_ids = [gd.rgi_id for gd in gdirs]

    # The first gdir might have blown up, try some others
    i = 0
    while True:
        if i >= len(gdirs):
            raise RuntimeError('Found no valid glaciers!')
        try:
            pgdir = gdirs[i]
            ppath = pgdir.get_filepath(filename=filename,
                                       filesuffix=input_filesuffix)
            with xr.open_dataset(ppath, **_get_xr_cftime_kwargs()) as ds_clim:
                ds_clim.time.values
            # If this worked, we have a valid gdir
            break
        except BaseException:
            i += 1

    with xr.open_dataset(ppath, **_get_xr_cftime_kwargs()) as ds_clim:
        cyrs = ds_clim['time.year']
        cmonths = ds_clim['time.month']
        sm = pgdir.settings['hydro_month_' + pgdir.hemisphere]
        hyrs, hmonths = calendardate_to_hydrodate(cyrs, cmonths, start_month=sm)
        time = date_to_floatyear(cyrs, cmonths)

    # Prepare output
    ds = xr.Dataset()

    # Global attributes
    ds.attrs['description'] = 'OGGM model output'
    ds.attrs['oggm_version'] = __version__
    ds.attrs['calendar'] = '365-day no leap'
    ds.attrs['creation_date'] = strftime("%Y-%m-%d %H:%M:%S", gmtime())

    # Coordinates
    ds.coords['time'] = ('time', time)
    ds.coords['rgi_id'] = ('rgi_id', rgi_ids)
    ds.coords['calendar_year'] = ('time', cyrs.data)
    ds.coords['calendar_month'] = ('time', cmonths.data)
    ds.coords['hydro_year'] = ('time', hyrs)
    ds.coords['hydro_month'] = ('time', hmonths)
    ds['time'].attrs['description'] = 'Floating year'
    ds['rgi_id'].attrs['description'] = 'RGI glacier identifier'
    ds['hydro_year'].attrs['description'] = 'Hydrological year'
    ds['hydro_month'].attrs['description'] = 'Hydrological month'
    ds['calendar_year'].attrs['description'] = 'Calendar year'
    ds['calendar_month'].attrs['description'] = 'Calendar month'

    shape = (len(time), len(rgi_ids))
    temp = np.zeros(shape) * np.nan
    prcp = np.zeros(shape) * np.nan

    ref_hgt = np.zeros(len(rgi_ids)) * np.nan
    ref_pix_lon = np.zeros(len(rgi_ids)) * np.nan
    ref_pix_lat = np.zeros(len(rgi_ids)) * np.nan

    for i, gdir in enumerate(gdirs):
        try:
            ppath = gdir.get_filepath(filename=filename,
                                      filesuffix=input_filesuffix)
            with xr.open_dataset(ppath, **_get_xr_cftime_kwargs()) as ds_clim:
                prcp[:, i] = ds_clim.prcp.values
                temp[:, i] = ds_clim.temp.values
                ref_hgt[i] = ds_clim.ref_hgt
                ref_pix_lon[i] = ds_clim.ref_pix_lon
                ref_pix_lat[i] = ds_clim.ref_pix_lat
        except BaseException:
            pass

    ds['temp'] = (('time', 'rgi_id'), temp)
    ds['temp'].attrs['units'] = 'DegC'
    ds['temp'].attrs['description'] = '2m Temperature at height ref_hgt'
    ds['prcp'] = (('time', 'rgi_id'), prcp)
    ds['prcp'].attrs['units'] = 'kg m-2'
    ds['prcp'].attrs['description'] = 'total monthly precipitation amount'
    ds['ref_hgt'] = ('rgi_id', ref_hgt)
    ds['ref_hgt'].attrs['units'] = 'm'
    ds['ref_hgt'].attrs['description'] = 'reference height'
    ds['ref_pix_lon'] = ('rgi_id', ref_pix_lon)
    ds['ref_pix_lon'].attrs['description'] = 'longitude'
    ds['ref_pix_lat'] = ('rgi_id', ref_pix_lat)
    ds['ref_pix_lat'].attrs['description'] = 'latitude'

    if path:
        enc_var = {'dtype': 'float32'}
        if use_compression:
            enc_var['complevel'] = 5
            enc_var['zlib'] = True
        vars = ['temp', 'prcp']
        encoding = {v: enc_var for v in vars}
        ds.to_netcdf(path, encoding=encoding)
    return ds


@global_task(log)
def compile_task_log(gdirs, task_names=[], filesuffix='', path=True,
                     append=True):
    """Gathers the log output for the selected task(s)

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    task_names : list of str
        The tasks to check for
    filesuffix : str
        add suffix to output file
    path:
        Set to `True` in order  to store the info in the working directory
        Set to a path to store the file to your chosen location
        Set to `False` to omit disk storage
    append:
        If a task log file already exists in the working directory, the new
        logs will be added to the existing file

    Returns
    -------
    out : :py:class:`pandas.DataFrame`
        log output
    """

    out_df = []
    for gdir in gdirs:
        d = OrderedDict()
        d['rgi_id'] = gdir.rgi_id
        for task_name in task_names:
            ts = gdir.get_task_status(task_name)
            if ts is None:
                ts = ''
            d[task_name] = ts.replace(',', ' ')
        out_df.append(d)

    out = pd.DataFrame(out_df).set_index('rgi_id')
    if path:
        if path is True:
            path = os.path.join(cfg.PATHS['working_dir'],
                                'task_log' + filesuffix + '.csv')
        if os.path.exists(path) and append:
            odf = pd.read_csv(path, index_col=0)
            out = odf.join(out, rsuffix='_n')
        out.to_csv(path)
    return out


@global_task(log)
def compile_task_time(gdirs, task_names=[], filesuffix='', path=True,
                      append=True):
    """Gathers the time needed for the selected task(s) to run

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    task_names : list of str
        The tasks to check for
    filesuffix : str
        add suffix to output file
    path:
        Set to `True` in order  to store the info in the working directory
        Set to a path to store the file to your chosen location
        Set to `False` to omit disk storage
    append:
        If a task log file already exists in the working directory, the new
        logs will be added to the existing file

    Returns
    -------
    out : :py:class:`pandas.DataFrame`
        log output
    """

    out_df = []
    for gdir in gdirs:
        d = OrderedDict()
        d['rgi_id'] = gdir.rgi_id
        for task_name in task_names:
            d[task_name] = gdir.get_task_time(task_name)
        out_df.append(d)

    out = pd.DataFrame(out_df).set_index('rgi_id')
    if path:
        if path is True:
            path = os.path.join(cfg.PATHS['working_dir'],
                                'task_time' + filesuffix + '.csv')
        if os.path.exists(path) and append:
            odf = pd.read_csv(path, index_col=0)
            out = odf.join(out, rsuffix='_n')
        out.to_csv(path)
    return out


@entity_task(log)
def glacier_statistics(gdir, settings_filesuffix='',
                       inversion_only=False, apply_func=None):
    """Gather as much statistics as possible about this glacier.

    It can be used to do result diagnostics and other stuffs. If the data
    necessary for a statistic is not available (e.g.: flowlines length) it
    will simply be ignored.

    Parameters
    ----------
    inversion_only : bool
        if one wants to summarize the inversion output only (including calving)
    apply_func : function
        if one wants to summarize further information about a glacier, set
        this kwarg to a function that accepts a glacier directory as first
        positional argument, and the directory to fill in with data as
        second argument. The directory should only store scalar values (strings,
        float, int)
    """

    d = OrderedDict()

    # Easy stats - this should always be possible
    d['rgi_id'] = gdir.rgi_id
    d['rgi_region'] = gdir.rgi_region
    d['rgi_subregion'] = gdir.rgi_subregion
    d['name'] = gdir.name
    d['cenlon'] = gdir.cenlon
    d['cenlat'] = gdir.cenlat
    d['rgi_area_km2'] = gdir.rgi_area_km2
    d['rgi_year'] = gdir.rgi_date
    d['glacier_type'] = gdir.glacier_type
    d['terminus_type'] = gdir.terminus_type
    d['is_tidewater'] = gdir.is_tidewater
    d['status'] = gdir.status

    # The rest is less certain. We put these in a try block and see
    # We're good with any error - we store the dict anyway below
    # TODO: should be done with more preselected errors
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)

        try:
            # Grid stuff
            d['grid_dx'] = gdir.grid.dx
            d['grid_nx'] = gdir.grid.nx
            d['grid_ny'] = gdir.grid.ny
        except BaseException:
            pass

        try:
            # Geom stuff
            outline = gdir.read_shapefile('outlines')
            d['geometry_type'] = outline.type.iloc[0]
            d['geometry_is_valid'] = outline.is_valid.iloc[0]
            d['geometry_area_km2'] = outline.to_crs({'proj': 'cea'}).area.iloc[0] * 1e-6
        except BaseException:
            pass

        try:
            # Inversion
            if gdir.has_file('inversion_output'):
                vol = []
                vol_bsl = []
                vol_bwl = []
                cl = gdir.read_store('inversion_output')
                for c in cl:
                    vol.extend(c['volume'])
                    vol_bsl.extend(c.get('volume_bsl', [0]))
                    vol_bwl.extend(c.get('volume_bwl', [0]))
                d['inv_volume_km3'] = np.nansum(vol) * 1e-9
                area = gdir.rgi_area_km2
                d['vas_volume_km3'] = 0.034 * (area ** 1.375)
                # BSL / BWL
                d['inv_volume_bsl_km3'] = np.nansum(vol_bsl) * 1e-9
                d['inv_volume_bwl_km3'] = np.nansum(vol_bwl) * 1e-9
        except BaseException:
            pass

        try:
            # Diagnostics
            diags = gdir.get_diagnostics()
            for k, v in diags.items():
                d[k] = v
        except BaseException:
            pass

        try:
            # Glen A used by the inversion, and its ratio to the default A
            # in cfg.PARAMS (easier to read than A itself)
            if gdir.has_file('inversion_output'):
                glen_a = gdir.settings['inversion_glen_a']
                d['inversion_glen_a'] = glen_a
                d['inversion_glen_a_factor'] = (
                    glen_a / cfg.PARAMS['inversion_glen_a_default'])
        except BaseException:
            pass

        if inversion_only:
            return d

        try:
            # Error log
            errlog = gdir.get_error_log()
            if errlog is not None:
                d['error_task'] = errlog.split(';')[-2]
                d['error_msg'] = errlog.split(';')[-1]
            else:
                d['error_task'] = None
                d['error_msg'] = None
        except BaseException:
            pass

        try:
            # Masks related stuff
            fpath = gdir.get_filepath('gridded_data')
            with ncDataset(fpath) as nc:
                mask = nc.variables['glacier_mask'][:] == 1
                topo = nc.variables['topo'][:][mask]
            d['dem_mean_elev'] = np.mean(topo)
            d['dem_med_elev'] = np.median(topo)
            d['dem_min_elev'] = np.min(topo)
            d['dem_max_elev'] = np.max(topo)
        except BaseException:
            pass

        try:
            # Ext related stuff
            fpath = gdir.get_filepath('gridded_data')
            with ncDataset(fpath) as nc:
                ext = nc.variables['glacier_ext'][:] == 1
                mask = nc.variables['glacier_mask'][:] == 1
                topo = nc.variables['topo'][:]
            d['dem_max_elev_on_ext'] = np.max(topo[ext])
            d['dem_min_elev_on_ext'] = np.min(topo[ext])
            a = np.sum(mask & (topo > d['dem_max_elev_on_ext']))
            d['dem_perc_area_above_max_elev_on_ext'] = a / np.sum(mask)
            # Terminus loc
            j, i = np.nonzero((topo[ext].min() == topo) & ext)
            lon, lat = gdir.grid.ij_to_crs(i[0], j[0], crs=salem.wgs84)
            d['terminus_lon'] = lon
            d['terminus_lat'] = lat
        except BaseException:
            pass

        try:
            # Centerlines
            cls = gdir.read_store('centerlines')
            longest = 0.
            for cl in cls:
                longest = np.max([longest, cl.dis_on_line[-1]])
            d['n_centerlines'] = len(cls)
            d['longest_centerline_km'] = longest * gdir.grid.dx / 1000.
        except BaseException:
            pass

        try:
            # Flowline related stuff
            h = np.array([])
            widths = np.array([])
            slope = np.array([])
            fls = gdir.read_store('inversion_flowlines')
            dx = fls[0].dx * gdir.grid.dx
            for fl in fls:
                hgt = fl.surface_h
                h = np.append(h, hgt)
                widths = np.append(widths, fl.widths * gdir.grid.dx)
                slope = np.append(slope, np.arctan(-np.gradient(hgt, dx)))
                length = len(hgt) * dx
            d['main_flowline_length'] = length
            d['inv_flowline_glacier_area'] = np.sum(widths * dx)
            d['flowline_mean_elev'] = np.average(h, weights=widths)
            d['flowline_max_elev'] = np.max(h)
            d['flowline_min_elev'] = np.min(h)
            d['flowline_avg_slope'] = np.mean(slope)
            d['flowline_avg_width'] = np.mean(widths)
            d['flowline_last_width'] = fls[-1].widths[-1] * gdir.grid.dx
            d['flowline_last_5_widths'] = np.mean(fls[-1].widths[-5:] *
                                                  gdir.grid.dx)
        except BaseException:
            pass

        try:
            # climate
            info = gdir.get_climate_info()
            for k, v in info.items():
                d[k] = v
        except BaseException:
            pass

        try:
            # MB calib
            for k in ['rgi_id', 'bias', 'melt_f', 'prcp_fac', 'temp_bias',
                      'reference_mb', 'reference_mb_err', 'reference_period',
                      'mb_global_params', 'baseline_climate_source']:
                v = gdir.settings[k]
                if np.isscalar(v):
                    d[k] = v
                else:
                    for k2, v2 in v.items():
                        d[k2] = v2
        except BaseException:
            pass

        if apply_func:
            # User defined statistics
            try:
                apply_func(gdir, d)
            except BaseException:
                pass

    return d


@global_task(log)
def compile_glacier_statistics(gdirs, filesuffix='', path=True,
                               inversion_only=False, apply_func=None):
    """Gather as much statistics as possible about a list of glaciers.

    It can be used to do result diagnostics and other stuffs. If the data
    necessary for a statistic is not available (e.g.: flowlines length) it
    will simply be ignored.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    filesuffix : str
        add suffix to output file
    path : str, bool
        Set to "True" in order  to store the info in the working directory
        Set to a path to store the file to your chosen location
    inversion_only : bool
        if one wants to summarize the inversion output only (including calving)
    apply_func : function
        if one wants to summarize further information about a glacier, set
        this kwarg to a function that accepts a glacier directory as first
        positional argument, and the directory to fill in with data as
        second argument. The directory should only store scalar values (strings,
        float, int).
        !Careful! For multiprocessing, the function cannot be located at the
        top level, i.e. you may need to import it from a module for this to work,
        or from a dummy class (https://stackoverflow.com/questions/8804830)
    """
    from oggm.workflow import execute_entity_task

    out_df = execute_entity_task(glacier_statistics, gdirs,
                                 apply_func=apply_func,
                                 inversion_only=inversion_only)

    out = pd.DataFrame(out_df).set_index('rgi_id')

    if path:
        if path is True:
            out.to_csv(os.path.join(cfg.PATHS['working_dir'],
                                    ('glacier_statistics' +
                                     filesuffix + '.csv')))
        else:
            out.to_csv(path)
    return out


@entity_task(log)
def _write_fl_diagnostics(gdir, input_filesuffix='', folder_map=None):
    """Copy the flowline diagnostics file to the folder in folder_map.
    """
    try:
        src_fp = gdir.get_filepath('fl_diagnostics', filesuffix=input_filesuffix)
        dst_folder = folder_map[gdir.rgi_id]
        original_name = os.path.basename(src_fp)
        dst_filename = f"{gdir.rgi_id}_{original_name}"
        dst_fp = os.path.join(dst_folder, dst_filename)
        shutil.copy(src_fp, dst_fp)
    except:
        pass


@global_task(log)
def compile_fl_diagnostics(gdirs, *,
                           path=True,
                           group_size=100,
                           input_filesuffix='',
                           compress=True,
                           delete_folders=False):
    """Write the flowline diagnostics to batches of tar files.

    This is mostly useful for people not using OGGM.

    Parameters
    ----------
    gdirs:
        the list of GlacierDir to process.
    path: str or bool
        Set to "True" in order to store the files in the working directory
        Set to a str path to store the files to your chosen location
        Must be a path to a dir
    group_size : int
        The number of glaciers per tarfile
    input_filesuffix : str
        the input filesuffix to use for the fl_diagnostics files
        (e.g. '_historical')
    compress : bool
        also compress the files in a tar file
    delete_folders : bool
        also deletes the tared folders
    """
    from oggm.workflow import execute_entity_task

    if path is True:
        path = os.path.join(cfg.PATHS['working_dir'],
                            'fl_diagnostics' + input_filesuffix)

    # Assign each glacier to a batch folder based on its index
    mkdir(path)
    folder_map = {}
    for idx, gdir in enumerate(gdirs):
        batch_idx = (idx // group_size) * group_size
        batch_name = f"RGI{gdir.rgi_version}-{gdir.rgi_region}."
        batch_name += f'{batch_idx:05d}'[:2]
        batch_dir = os.path.join(path, batch_name)
        mkdir(batch_dir)
        folder_map[gdir.rgi_id] = batch_dir

    log.workflow('compile_fl_diagnostics to {} ...'.format(path))

    execute_entity_task(_write_fl_diagnostics, gdirs,
                        input_filesuffix=input_filesuffix,
                        folder_map=folder_map)

    if compress:
        # Get unique batch folders
        batch_folders = set(folder_map.values())
        for batch_folder in sorted(batch_folders):
            batch_name = os.path.basename(batch_folder)
            tar_path = os.path.join(path, f"{batch_name}.tar.gz")
            with tarfile.open(tar_path, "w:gz") as tar:
                tar.add(batch_folder, arcname=batch_name)

            if delete_folders:
                shutil.rmtree(batch_folder)


@entity_task(log)
def read_glacier_hypsometry(gdir):
    """Utility function to read the glacier hypsometry in the folder.

    Parameters
    ----------
    gdir :  :py:class:`oggm.GlacierDirectory` object
        the glacier directory to process

    Returns
    -------
    the dataframe
    """
    try:
        out = pd.read_csv(gdir.get_filepath('hypsometry')).iloc[0]
    except:
        out = pd.Series({'rgi_id': gdir.rgi_id})
    return out


@global_task(log)
def compile_glacier_hypsometry(gdirs, filesuffix='', path=True,
                               add_column=None):
    """Gather as much statistics as possible about a list of glaciers.

    It can be used to do result diagnostics and other stuffs. If the data
    necessary for a statistic is not available (e.g.: flowlines length) it
    will simply be ignored.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    filesuffix : str
        add suffix to output file
    path : str, bool
        Set to "True" in order  to store the info in the working directory
        Set to a path to store the file to your chosen location
    add_column : tuple
        if you feel like adding a key - value pair to the compiled dataframe.
    """
    from oggm.workflow import execute_entity_task

    out_df = execute_entity_task(read_glacier_hypsometry, gdirs)

    out = pd.DataFrame(out_df).set_index('rgi_id')

    # Sort only hypsometry bin columns (named as ints) while preserving the
    # position of all non-bin columns.
    cols = list(out.columns)
    bin_pos = []
    bin_cols = []
    for i, c in enumerate(cols):
        try:
            int(c)
            bin_pos.append(i)
            bin_cols.append(c)
        except (ValueError, TypeError):
            pass
    for i, c in zip(bin_pos, sorted(bin_cols, key=int)):
        cols[i] = c
    out = out[cols].copy()

    if add_column is not None:
        out[add_column[0]] = add_column[1]

    if path:
        if path is True:
            out.to_csv(os.path.join(cfg.PATHS['working_dir'],
                                    ('glacier_hypsometry' +
                                     filesuffix + '.csv')))
        else:
            out.to_csv(path)
    return out


@global_task(log)
def compile_fixed_geometry_mass_balance(gdirs, settings_filesuffix='',
                                        filesuffix='',
                                        path=True, csv=False,
                                        use_inversion_flowlines=True,
                                        ys=None, ye=None, years=None,
                                        climate_filename='climate_historical',
                                        climate_input_filesuffix='',
                                        temperature_bias=None,
                                        precipitation_factor=None,
                                        mb_model_class=None,
                                        ):

    """Compiles a table of specific mass balance timeseries for all glaciers.

    By default, the file is stored in a parquet file (not csv) per default.
    Use ``pd.read_parquet`` to open it.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    settings_filesuffix: str
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments.
    filesuffix : str
        add suffix to output file
    path : str, bool
        Set to "True" in order  to store the info in the working directory
        Set to a path to store the file to your chosen location (file
        extension matters)
    csv : bool
        Set to store the data in csv instead of parquet.
    use_inversion_flowlines : bool
        whether to use the inversion flowlines or the model flowlines
    ys : int
        start year of the model run (default: from the climate file)
        date)
    ye : int
        end year of the model run (default: from the climate file)
    years : array of ints
        override ys and ye with the years of your choice
    climate_filename : str
        name of the climate file, e.g. 'climate_historical' (default) or
        'gcm_data'
    climate_input_filesuffix: str
        filesuffix for the input climate file
    temperature_bias : float
        add a bias to the temperature timeseries
    precipitation_factor: float
        multiply a factor to the precipitation time series
        default is None and means that the precipitation factor from the
        calibration is applied (``gdir.settings['prcp_fac']``)
    mb_model_class : MassBalanceModel, defaults to ``MonthlyTIModel``
        The MassBalanceModel class to use.
    """

    from oggm.workflow import execute_entity_task
    from oggm.core.massbalance import fixed_geometry_mass_balance

    out_df = execute_entity_task(fixed_geometry_mass_balance, gdirs,
                                 settings_filesuffix=settings_filesuffix,
                                 use_inversion_flowlines=use_inversion_flowlines,
                                 ys=ys, ye=ye, years=years, climate_filename=climate_filename,
                                 climate_input_filesuffix=climate_input_filesuffix,
                                 temperature_bias=temperature_bias,
                                 precipitation_factor=precipitation_factor,
                                 mb_model_class=mb_model_class,
                                 )

    for idx, s in enumerate(out_df):
        if s is None:
            out_df[idx] = pd.Series(np.nan)

    out = pd.concat(out_df, axis=1, keys=[gd.rgi_id for gd in gdirs])
    out = out.dropna(axis=0, how='all')

    if path:
        if path is True:
            fpath = os.path.join(cfg.PATHS['working_dir'],
                                 'fixed_geometry_mass_balance' + filesuffix)
            if csv:
                out.to_csv(fpath + '.csv')
            else:
                out.to_parquet(fpath + '.parquet', engine='pyarrow')
        else:
            ext = os.path.splitext(path)[-1]
            if ext.lower() == '.csv':
                out.to_csv(path)
            elif ext.lower() == '.parquet':
                out.to_parquet(path, engine='pyarrow')
    return out


@global_task(log)
def compile_ela(gdirs, settings_filesuffix='', filesuffix='',
                path=True, csv=False, ys=None, ye=None,
                years=None, climate_filename='climate_historical', temperature_bias=None,
                precipitation_factor=None, climate_input_filesuffix='',
                mb_model_class=None):
    """Compiles a table of ELA timeseries for all glaciers for a given years,
    using the mb_model_class (default MonthlyTIModel).

    By default, the file is stored in a parquet file (not csv). Use
    ``pd.read_parquet`` to open it.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    settings_filesuffix: str
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments.
    filesuffix : str
        add suffix to output file
    path : str, bool
        Set to "True" in order  to store the info in the working directory
        Set to a path to store the file to your chosen location (file
        extension matters)
    csv : bool
        Set to store the data in csv instead of parquet.
    ys : int
        start year
    ye : int
        end year
    years : array of ints
        override ys and ye with the years of your choice
    climate_filename : str
        name of the climate file, e.g. 'climate_historical' (default) or
        'gcm_data'
    climate_input_filesuffix : str
        filesuffix for the input climate file
    temperature_bias : float
        add a bias to the temperature timeseries
    precipitation_factor: float
        multiply a factor to the precipitation time series
        default is None and means that the precipitation factor from the
        calibration is applied (``gdir.settings['prcp_fac']``)
    mb_model_class : MassBalanceModel class
        the MassBalanceModel class to use, default is MonthlyTIModel
    """
    from oggm.workflow import execute_entity_task
    from oggm.core.massbalance import compute_ela, MonthlyTIModel

    if mb_model_class is None:
        mb_model_class = MonthlyTIModel

    out_df = execute_entity_task(compute_ela, gdirs,
                                 settings_filesuffix=settings_filesuffix,
                                 ys=ys, ye=ye, years=years,
                                 climate_filename=climate_filename,
                                 climate_input_filesuffix=climate_input_filesuffix,
                                 temperature_bias=temperature_bias,
                                 precipitation_factor=precipitation_factor,
                                 mb_model_class=mb_model_class)

    for idx, s in enumerate(out_df):
        if s is None:
            out_df[idx] = pd.Series(np.nan)

    out = pd.concat(out_df, axis=1, keys=[gd.rgi_id for gd in gdirs])
    out = out.dropna(axis=0, how='all')

    if path:
        if path is True:
            fpath = os.path.join(cfg.PATHS['working_dir'],
                                 'ELA' + filesuffix)
            if csv:
                out.to_csv(fpath + '.csv')
            else:
                out.to_parquet(fpath + '.parquet', engine='pyarrow')
        else:
            ext = os.path.splitext(path)[-1]
            if ext.lower() == '.csv':
                out.to_csv(path)
            elif ext.lower() == '.parquet':
                out.to_parquet(path, engine='pyarrow')
    return out


@entity_task(log)
def climate_statistics(gdir, add_climate_period=1995, halfsize=15,
                       input_filesuffix=''):
    """Gather as much statistics as possible about this glacier.

    It can be used to do result diagnostics and other stuffs. If the data
    necessary for a statistic is not available (e.g.: flowlines length) it
    will simply be ignored.

    Important note: the climate is extracted from the mass-balance model and
    is therefore "corrected" according to the mass-balance calibration scheme
    (e.g. the precipitation factor and the temp bias correction). For more
    flexible information about the raw climate data, use `compile_climate_input`
    or `raw_climate_statistics`.

    Parameters
    ----------
    add_climate_period : int or list of ints
        compile climate statistics for the halfsize*2 + 1 yrs period
        around the selected date.
    halfsize : int
        the half size of the window
    """
    from oggm.core.massbalance import (ConstantMassBalance,
                                       MultipleFlowlineMassBalance)

    d = OrderedDict()

    # Easy stats - this should always be possible
    d['rgi_id'] = gdir.rgi_id
    d['rgi_region'] = gdir.rgi_region
    d['rgi_subregion'] = gdir.rgi_subregion
    d['name'] = gdir.name
    d['cenlon'] = gdir.cenlon
    d['cenlat'] = gdir.cenlat
    d['rgi_area_km2'] = gdir.rgi_area_km2
    d['glacier_type'] = gdir.glacier_type
    d['terminus_type'] = gdir.terminus_type
    d['status'] = gdir.status

    # The rest is less certain
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        try:
            # Flowline related stuff
            h = np.array([])
            widths = np.array([])
            fls = gdir.read_store('inversion_flowlines')
            dx = fls[0].dx * gdir.grid.dx
            for fl in fls:
                hgt = fl.surface_h
                h = np.append(h, hgt)
                widths = np.append(widths, fl.widths * dx)
            d['flowline_mean_elev'] = np.average(h, weights=widths)
            d['flowline_max_elev'] = np.max(h)
            d['flowline_min_elev'] = np.min(h)
        except BaseException:
            pass

        # Climate and MB at specified dates
        add_climate_period = tolist(add_climate_period)
        for y0 in add_climate_period:
            try:
                fs = '{}-{}'.format(y0 - halfsize, y0 + halfsize)
                mbcl = ConstantMassBalance
                mbmod = MultipleFlowlineMassBalance(gdir, mb_model_class=mbcl,
                                                    y0=y0, halfsize=halfsize,
                                                    use_inversion_flowlines=True,
                                                    input_filesuffix=input_filesuffix)
                h, w, mbh = mbmod.get_annual_mb_on_flowlines()
                mbh = mbh * cfg.SEC_IN_YEAR * gdir.settings['ice_density']
                pacc = np.where(mbh >= 0)
                pab = np.where(mbh < 0)
                d[fs + '_aar'] = np.sum(w[pacc]) / np.sum(w)
                try:
                    # Try to get the slope
                    mb_slope, _, _, _, _ = stats.linregress(h[pab], mbh[pab])
                    d[fs + '_mb_grad'] = mb_slope
                except BaseException:
                    # we don't mind if something goes wrong
                    d[fs + '_mb_grad'] = np.nan
                d[fs + '_ela_h'] = mbmod.get_ela()
                # Climate
                t, tm, p, ps = mbmod.flowline_mb_models[0].get_annual_climate(
                    [d[fs + '_ela_h'],
                     d['flowline_mean_elev'],
                     d['flowline_max_elev'],
                     d['flowline_min_elev']])
                for n, v in zip(['temp', 'tempmelt', 'prcpsol'], [t, tm, ps]):
                    d[fs + '_avg_' + n + '_ela_h'] = v[0]
                    d[fs + '_avg_' + n + '_mean_elev'] = v[1]
                    d[fs + '_avg_' + n + '_max_elev'] = v[2]
                    d[fs + '_avg_' + n + '_min_elev'] = v[3]
                d[fs + '_avg_prcp'] = p[0]
            except BaseException:
                pass

    return d


@entity_task(log)
def raw_climate_statistics(gdir, add_climate_period=1995, halfsize=15,
                           input_filesuffix=''):
    """Gather as much statistics as possible about this glacier.

    This is like "climate_statistics" but without relying on the
    mass-balance model, i.e. closer to the actual data (uncorrected)

    Parameters
    ----------
    add_climate_period : int or list of ints
        compile climate statistics for the 30 yrs period around the selected
        date.
    """
    d = OrderedDict()
    # Easy stats - this should always be possible
    d['rgi_id'] = gdir.rgi_id
    d['rgi_region'] = gdir.rgi_region
    d['rgi_subregion'] = gdir.rgi_subregion
    d['name'] = gdir.name
    d['cenlon'] = gdir.cenlon
    d['cenlat'] = gdir.cenlat
    d['rgi_area_km2'] = gdir.rgi_area_km2
    d['glacier_type'] = gdir.glacier_type
    d['terminus_type'] = gdir.terminus_type
    d['status'] = gdir.status

    # The rest is less certain
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)

        # Climate and MB at specified dates
        add_climate_period = tolist(add_climate_period)

        # get non-corrected winter daily mean prcp (kg m-2 day-1) for
        # the chosen time period
        for y0 in add_climate_period:
            fs = '{}-{}'.format(y0 - halfsize, y0 + halfsize)
            try:
                # get non-corrected winter daily mean prcp (kg m-2 day-1)
                # it is easier to get this directly from the raw climate files
                fp = gdir.get_filepath('climate_historical',
                                       filesuffix=input_filesuffix)
                with xr.open_dataset(fp).prcp as ds_pr:
                    # just select winter months
                    if gdir.hemisphere == 'nh':
                        m_winter = [10, 11, 12, 1, 2, 3, 4]
                    else:
                        m_winter = [4, 5, 6, 7, 8, 9, 10]
                    ds_pr_winter = ds_pr.where(ds_pr['time.month'].isin(m_winter), drop=True)
                    # select the correct year time period
                    ds_pr_winter = ds_pr_winter.sel(time=slice(f'{fs[:4]}-01-01',
                                                               f'{fs[-4:]}-12-01'))
                    # check if we have the full time period
                    n_years = int(fs[-4:]) - int(fs[:4]) + 1
                    # BUG: fails with daily data
                    assert len(ds_pr_winter.time) == n_years * 7, 'chosen time-span invalid'
                    ds_d_pr_winter_mean = (ds_pr_winter / ds_pr_winter.time.dt.daysinmonth).mean()
                    d[f'{fs}_uncorrected_winter_daily_mean_prcp'] = ds_d_pr_winter_mean.values
            except BaseException:
                pass
    return d


@global_task(log)
def compile_climate_statistics(gdirs, filesuffix='', path=True,
                               add_climate_period=1995,
                               halfsize=15,
                               add_raw_climate_statistics=False,
                               input_filesuffix=''):
    """Gather as much statistics as possible about a list of glaciers.

    It can be used to do result diagnostics and other stuffs. If the data
    necessary for a statistic is not available (e.g.: flowlines length) it
    will simply be ignored.

    Parameters
    ----------
    gdirs: the list of GlacierDir to process.
    filesuffix : str
        add suffix to output file
    path : str, bool
        Set to "True" in order  to store the info in the working directory
        Set to a path to store the file to your chosen location
    add_climate_period : int or list of ints
        compile climate statistics for the 30 yrs period around the selected
        date.
    input_filesuffix : str
        filesuffix of the used climate_historical file, default is no filesuffix
    """
    from oggm.workflow import execute_entity_task

    out_df = execute_entity_task(climate_statistics, gdirs,
                                 add_climate_period=add_climate_period,
                                 halfsize=halfsize,
                                 input_filesuffix=input_filesuffix)
    out = pd.DataFrame(out_df).set_index('rgi_id')

    if add_raw_climate_statistics:
        out_df = execute_entity_task(raw_climate_statistics, gdirs,
                                     add_climate_period=add_climate_period,
                                     halfsize=halfsize,
                                     input_filesuffix=input_filesuffix)
        out = out.merge(pd.DataFrame(out_df).set_index('rgi_id'))

    if path:
        if path is True:
            out.to_csv(os.path.join(cfg.PATHS['working_dir'],
                                    ('climate_statistics' +
                                     filesuffix + '.csv')))
        else:
            out.to_csv(path)
    return out


# Columns of the temperature bias file, in the order in which they are
# written out. The index of the file is `unique_id`.
TEMP_BIAS_FILE_COLUMNS = [
    'lon_id', 'lat_id', 'lon_val', 'lat_val', 'rgi_area_km2', 'n_glaciers',
    'median_temp_bias', 'median_temp_bias_w_area', 'median_temp_bias_w_err',
    'n_glaciers_grouped', 'search_radius', 'median_temp_bias_grouped',
    'median_temp_bias_w_area_grouped', 'median_temp_bias_w_err_grouped',
    'rgi_version', 'baseline_climate_source',
]


def _read_glacier_statistics_files(glacier_statistics):
    """Read and concatenate glacier statistics files.

    Parameters
    ----------
    glacier_statistics : pandas.DataFrame, str, Path or list
        a DataFrame (used as is), or one or more paths. A path can point to a
        csv file, to a directory (all `glacier_statistics*.csv` files therein
        are read) or be a glob pattern.

    Returns
    -------
    (DataFrame with one row per glacier, list of the files which were read)
    """

    if isinstance(glacier_statistics, pd.DataFrame):
        return glacier_statistics.copy(), ['<DataFrame>']

    files = []
    for item in tolist(glacier_statistics):
        item = str(item)
        if os.path.isdir(item):
            found = sorted(glob.glob(os.path.join(item,
                                                  'glacier_statistics*.csv')))
            if not found:
                raise InvalidParamsError('No `glacier_statistics*.csv` file '
                                         f'found in directory: {item}')
        elif os.path.isfile(item):
            found = [item]
        else:
            found = sorted(glob.glob(item))
            if not found:
                raise InvalidParamsError(f'No such file or directory: {item}')
        files.extend(found)

    log.workflow(f'Reading {len(files)} glacier statistics file(s).')

    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files],
                   axis=0, ignore_index=True)

    if 'rgi_id' in df:
        n_before = len(df)
        df = df.drop_duplicates(subset='rgi_id').set_index('rgi_id').sort_index()
        if len(df) != n_before:
            log.warning(f'{n_before - len(df)} duplicated glaciers were found '
                        'in the input files and were removed.')
    return df, files


def _failed_tasks_hint(df):
    """What the error columns of a glacier statistics file have to say.

    `glacier_statistics` writes only the data it could gather, i.e. a task
    which failed for all the glaciers takes its columns down with it. When
    that happens, the `error_task` / `error_msg` columns are the ones telling
    us why, so we add them to the error messages below.

    Returns an empty string if the statistics have nothing to say about it.
    """

    if 'error_task' not in df or len(df) == 0:
        return ''

    errs = df['error_task'].value_counts()
    if len(errs) == 0:
        # No glacier errored - the reason is somewhere else
        return ''

    task = errs.index[0]
    out = (f' Note that the `{task}` task failed for {errs.iloc[0]} of the '
           f'{len(df)} glaciers')
    if 'error_msg' in df:
        msgs = df.loc[df['error_task'] == task, 'error_msg'].value_counts()
        if len(msgs) > 0:
            out += f' (most frequent error: "{msgs.index[0]}")'
    return out + ' - this is the more likely problem.'


def _infer_grid_spacing(values, name):
    """Infer the spacing of a regular grid from the coordinates in use.

    Returns None if all the glaciers sit in the same band, in which case the
    caller falls back on the spacing of the other axis.
    """

    uniq = np.unique(values)
    if len(uniq) < 2:
        log.warning(f'Cannot infer the climate grid {name} spacing: all '
                    f'glaciers are in the same {name} band. Falling back on '
                    'the spacing of the other axis.')
        return None
    return float(np.min(np.diff(uniq)))


def compute_temp_bias_dataframe(glacier_statistics, min_glaciers=12,
                                max_radius=10, err_fill_quantile=0.9,
                                rgi_region=None, rgi_subregion=None,
                                path=None, plot_path=None, summary_path=None):
    """Computes the temperature bias prior file out of a `temp_melt` run.

    This is the counterpart of :py:func:`utils.get_temp_bias_dataframe`: it
    creates the file which the `informed_threestep` mass balance calibration
    reads as a prior (see `mb_calibration_from_geodetic_mb`).

    The input is the `glacier_statistics` file(s) of a preprocessing run made
    with the `temp_melt` calibration strategy, i.e. a run in which the melt
    factor was kept at its default and the temperature bias was chosen so as
    to match the geodetic observations. This function summarizes these
    per-glacier temperature biases per climate grid point, using the (weighted)
    median of all glaciers within the grid point. Grid points with fewer than
    `min_glaciers` glaciers are grouped with their neighbours, by growing a
    square search radius until enough glaciers are found.

    The climate grid is reconstructed from the
    `baseline_climate_ref_pix_lon` / `baseline_climate_ref_pix_lat` columns of
    the statistics file, i.e. the very coordinates the calibration matches
    against. Note that the resulting `lon_id` / `lat_id` columns (and hence the
    index) are relative to the extent of the data, not absolute indices into
    the climate file. They are used internally only.

    Since the grouping of grid points crosses RGI region borders, this should
    be applied to the statistics files of *all* the regions at once.

    Parameters
    ----------
    glacier_statistics : pandas.DataFrame, str, Path or list
        the glacier statistics of a `temp_melt` run: a DataFrame, or one or
        more paths to csv files, directories or glob patterns.
    min_glaciers : int, default 12
        minimum number of glaciers per grid point. Grid points with fewer
        glaciers are grouped with their neighbours.
    max_radius : int, default 10
        the maximum search radius (in grid points) used for the grouping.
    err_fill_quantile : float, default 0.9
        glaciers with a missing (or zero) reference mass balance error are
        attributed this quantile of the error distribution.
    rgi_region : str or list, optional
        select only these RGI regions (e.g. '11').
    rgi_subregion : str or list, optional
        select only these RGI subregions (e.g. '11-01').
    path : str or Path, optional
        where to write the resulting csv file.
    plot_path : str or Path, optional
        base path for the diagnostic plots (without extension). Two files are
        written: `{plot_path}_map.png` and `{plot_path}_hist.png`.
    summary_path : str or Path, optional
        where to write the diagnostic summary (a text file). The same content
        is sent to the log, but the file is what you will still have after the
        fact. Recommended!

    Returns
    -------
    a DataFrame with one row per climate grid point.
    """

    # Everything worth reporting is collected in here as we go along
    diag = {'min_glaciers': min_glaciers, 'max_radius': max_radius,
            'err_fill_quantile': err_fill_quantile,
            'rgi_region': rgi_region, 'rgi_subregion': rgi_subregion}

    df, diag['files'] = _read_glacier_statistics_files(glacier_statistics)

    if rgi_region is not None:
        regs = ['{:02d}'.format(int(r)) for r in tolist(rgi_region)]
        sel = df['rgi_region'].apply(lambda r: '{:02d}'.format(int(r)))
        df = df.loc[sel.isin(regs)]
    if rgi_subregion is not None:
        df = df.loc[df['rgi_subregion'].isin(tolist(rgi_subregion))]

    needed = ['rgi_area_km2', 'temp_bias', 'reference_mb_err',
              'baseline_climate_ref_pix_lon', 'baseline_climate_ref_pix_lat']
    missing = [c for c in needed if c not in df]
    if missing:
        raise InvalidWorkflowError(
            f'The glacier statistics file(s) are missing the {missing} '
            'column(s). Are you sure they come from a level 3 run with the '
            '`temp_melt` mass balance calibration strategy?' +
            _failed_tasks_hint(df))

    diag['n_input'] = len(df)
    diag['area_input'] = df['rgi_area_km2'].sum()

    # Sanitize: glaciers without a calibrated temp bias are of no use here
    no_bias = df['temp_bias'].isnull()
    no_pix = (df['baseline_climate_ref_pix_lon'].isnull() |
              df['baseline_climate_ref_pix_lat'].isnull())
    odf = df.loc[~(no_bias | no_pix)].copy()
    if len(odf) == 0:
        raise InvalidWorkflowError('No glacier with a valid temperature bias '
                                   'found in the glacier statistics file(s).' +
                                   _failed_tasks_hint(df))

    diag['n_used'] = len(odf)
    diag['area_used'] = odf['rgi_area_km2'].sum()
    diag['n_no_bias'] = int(no_bias.sum())
    diag['n_no_pix'] = int((no_pix & ~no_bias).sum())
    # Why did the discarded ones fail? The stats file tells us
    if 'error_task' in df:
        errs = df.loc[no_bias | no_pix, 'error_task'].value_counts()
        diag['error_tasks'] = errs.head(5)

    log.workflow('compute_temp_bias_dataframe: using {} glaciers out of {} '
                 '({:.1f}% of the area was discarded because the calibration '
                 'failed).'.format(len(odf), diag['n_input'],
                                   (1 - diag['area_used'] /
                                    diag['area_input']) * 100))

    # The MB error is used as a weight - fill the missing ones
    err = odf['reference_mb_err'].copy()
    invalid = err.isnull() | (err <= 0)
    if invalid.all():
        log.warning('compute_temp_bias_dataframe: no glacier has a valid '
                    'reference MB error - using uniform weights instead.')
        err = pd.Series(1., index=err.index)
        invalid = pd.Series(False, index=err.index)
    err_fill = err.loc[~invalid].quantile(err_fill_quantile)
    diag['n_err_filled'] = int(invalid.sum())
    diag['err_fill'] = err_fill
    if invalid.sum() > 0:
        log.workflow('compute_temp_bias_dataframe: {} glaciers have no valid '
                     'reference MB error - using the {} quantile instead '
                     '({:.1f} kg m-2 yr-1).'.format(invalid.sum(),
                                                    err_fill_quantile,
                                                    err_fill))
        err.loc[invalid] = err_fill
    odf['reference_mb_err'] = err

    # Per region accounting - useful to spot a region which went wrong
    if 'rgi_region' in df:
        reg = df['rgi_region'].astype(str).str.zfill(2)
        diag['per_region'] = pd.DataFrame({
            'n_input': reg.groupby(reg).size(),
            'n_used': reg.loc[odf.index].groupby(reg.loc[odf.index]).size(),
            'area_input': df['rgi_area_km2'].groupby(reg).sum(),
            'area_used': odf['rgi_area_km2'].groupby(reg.loc[odf.index]).sum(),
        }).fillna(0)

    # The climate grid, inferred from the coordinates the calibration uses
    lon = odf['baseline_climate_ref_pix_lon'].values.astype(float)
    lat = odf['baseline_climate_ref_pix_lat'].values.astype(float)
    dlon = _infer_grid_spacing(lon, 'longitude')
    dlat = _infer_grid_spacing(lat, 'latitude')
    if dlon is None and dlat is None:
        raise InvalidWorkflowError(
            'Cannot infer the climate grid spacing: all the glaciers are in '
            'the same grid point. The temperature bias file needs glaciers '
            'spread over at least two grid points.')
    dlon = dlat if dlon is None else dlon
    dlat = dlon if dlat is None else dlat
    lon0, lat0 = lon.min(), lat.min()
    lon_id = np.round((lon - lon0) / dlon).astype(int)
    lat_id = np.round((lat - lat0) / dlat).astype(int)
    if not (np.allclose(lon0 + lon_id * dlon, lon, atol=dlon / 100) and
            np.allclose(lat0 + lat_id * dlat, lat, atol=dlat / 100)):
        raise InvalidWorkflowError(
            'The climate grid points do not lie on a regular lon-lat grid '
            f'(inferred spacing: {dlon} x {dlat}). This is not supported.')

    # Number of longitudes of the (assumed global) grid, for the wrap-around
    nlon = int(np.round(360 / dlon))

    odf['lon_id'] = lon_id
    odf['lat_id'] = lat_id
    odf['unique_id'] = ['{:03d}_{:03d}'.format(i, j)
                        for i, j in zip(lon_id, lat_id)]

    # Numpy arrays - the grouping below is a hot loop
    temp_bias = odf['temp_bias'].values.astype(float)
    areas = odf['rgi_area_km2'].values.astype(float)
    weights = 1 / odf['reference_mb_err'].values.astype(float)

    # Positional indices of the glaciers in each grid point
    groups = odf.groupby('unique_id').indices

    diag['dlon'], diag['dlat'] = dlon, dlat
    diag['n_grid_points'] = len(groups)
    log.workflow('compute_temp_bias_dataframe: inferred a {} x {} deg '
                 'lon-lat climate grid, with {} grid points containing '
                 'glaciers.'.format(dlon, dlat, len(groups)))

    def _stats(sel):
        """The three flavors of median for a selection of glaciers."""
        return (np.median(temp_bias[sel]),
                weighted_quantile_1d(temp_bias[sel], areas[sel], 0.5),
                weighted_quantile_1d(temp_bias[sel], weights[sel], 0.5))

    rows = []
    for uid in sorted(groups.keys()):
        sel = groups[uid]
        s_lon_id, s_lat_id = lon_id[sel[0]], lat_id[sel[0]]
        med, med_area, med_err = _stats(sel)

        d = {'unique_id': uid,
             'lon_id': s_lon_id,
             'lat_id': s_lat_id,
             'lon_val': lon[sel[0]],
             'lat_val': lat[sel[0]],
             'rgi_area_km2': areas[sel].sum(),
             'n_glaciers': len(sel),
             'median_temp_bias': med,
             'median_temp_bias_w_area': med_area,
             'median_temp_bias_w_err': med_err,
             }

        if len(sel) >= min_glaciers:
            # Enough glaciers in this grid point - no grouping needed
            d.update({'n_glaciers_grouped': len(sel),
                      'search_radius': 0,
                      'median_temp_bias_grouped': med,
                      'median_temp_bias_w_area_grouped': med_area,
                      'median_temp_bias_w_err_grouped': med_err,
                      })
            rows.append(d)
            continue

        # Grow a square search radius until we have enough glaciers
        d_lat_id = np.abs(lat_id - s_lat_id)
        d_lon_id = np.abs(lon_id - s_lon_id)
        d_lon_id = np.minimum(d_lon_id, nlon - d_lon_id)  # wrap-around
        radius = 1
        while radius <= max_radius:
            sel = np.nonzero((d_lon_id <= radius) & (d_lat_id <= radius))[0]
            med_g, med_area_g, med_err_g = _stats(sel)
            d.update({'n_glaciers_grouped': len(sel),
                      'search_radius': radius,
                      'median_temp_bias_grouped': med_g,
                      'median_temp_bias_w_area_grouped': med_area_g,
                      'median_temp_bias_w_err_grouped': med_err_g,
                      })
            if len(sel) >= min_glaciers:
                break
            radius += 1
        rows.append(d)

    mdf = pd.DataFrame(rows).set_index('unique_id')

    # Which RGI version was this file made for? The calibration checks it,
    # since prior files are not interchangeable between RGI versions.
    # RGI2000-v7.0-G-02-00003 -> 70G, RGI60-01.00001 -> 60
    ids = odf['rgi_id'] if 'rgi_id' in odf else odf.index
    versions = {'70' + str(i).split('-')[2] if str(i).startswith('RGI2000-')
                else str(i).split('-')[0][-2:] for i in ids}
    version = versions.pop() if len(versions) == 1 else None
    valid = ['50', '60', '70G', '70C']
    mdf['rgi_version'] = version if version in valid else None

    # Same for the climate data it was calibrated on
    sources = (odf['baseline_climate_source'].dropna().unique()
               if 'baseline_climate_source' in odf else [])
    mdf['baseline_climate_source'] = sources[0] if len(sources) == 1 else None

    mdf = mdf[TEMP_BIAS_FILE_COLUMNS]
    for c in ['lon_id', 'lat_id', 'n_glaciers', 'n_glaciers_grouped',
              'search_radius']:
        mdf[c] = mdf[c].astype(int)

    if path is not None:
        mdf.to_csv(path)

    # The summary: to the log, and to a file so that it survives the terminal
    summary = _temp_bias_summary(mdf, diag, path=path)
    log.workflow('compute_temp_bias_dataframe summary:\n' + summary)
    if summary_path is not None:
        with open(summary_path, 'w') as f:
            f.write(summary)

    if plot_path is not None:
        _plot_temp_bias_dataframe(mdf, odf, plot_path,
                                  dlon=dlon, dlat=dlat, lon0=lon0, lat0=lat0)

    return mdf


def _temp_bias_summary(mdf, diag, path=None):
    """The diagnostic summary of `compute_temp_bias_dataframe`, as text."""

    min_glaciers = diag['min_glaciers']
    lines = []
    add = lines.append

    def title(t):
        add('')
        add(t)
        add('-' * len(t))

    add('OGGM temperature bias file - diagnostic summary')
    add('=' * 47)
    add('Created on {} with OGGM {}'
        ''.format(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                  __version__))
    if path is not None:
        add(f'Output file: {path}')
    add('')
    add('Input files ({}):'.format(len(diag['files'])))
    for f in diag['files']:
        add(f'    {f}')
    add('Parameters:')
    for k in ['min_glaciers', 'max_radius', 'err_fill_quantile',
              'rgi_region', 'rgi_subregion']:
        add('    {:<18s}: {}'.format(k, diag[k]))

    title('Input glaciers')
    n_in, a_in = diag['n_input'], diag['area_input']
    n_us, a_us = diag['n_used'], diag['area_used']
    add('    in the input file(s)     : {:>8d}  ({:>12.1f} km2)'
        ''.format(n_in, a_in))
    add('    used for this file       : {:>8d}  ({:>12.1f} km2, {:.2f}% of '
        'the area)'.format(n_us, a_us, a_us / a_in * 100))
    add('    MISSING from this file   : {:>8d}  ({:>12.1f} km2, {:.2f}% of '
        'the area)'.format(n_in - n_us, a_in - a_us,
                           (1 - a_us / a_in) * 100))
    add('        no calibrated temp_bias  : {:>8d}'.format(diag['n_no_bias']))
    add('        no climate ref pixel     : {:>8d}'.format(diag['n_no_pix']))
    if diag.get('error_tasks') is not None and len(diag['error_tasks']):
        add('    tasks the missing glaciers failed on:')
        for k, v in diag['error_tasks'].items():
            add('        {:>8d}  {}'.format(v, k))
    add('    with no valid reference MB error (weight set to the {} '
        'quantile,'.format(diag['err_fill_quantile']))
    add('        i.e. {:.1f} kg m-2 yr-1) : {:>8d}'
        ''.format(diag['err_fill'], diag['n_err_filled']))

    if diag.get('per_region') is not None:
        title('Per RGI region')
        add('    {:>4s} {:>9s} {:>9s} {:>9s} {:>14s} {:>12s}'
            ''.format('reg', 'n_input', 'n_used', 'n_missing',
                      'area_used_km2', 'area_miss_%'))
        for r, s in diag['per_region'].iterrows():
            add('    {:>4s} {:>9d} {:>9d} {:>9d} {:>14.1f} {:>12.2f}'
                ''.format(r, int(s.n_input), int(s.n_used),
                          int(s.n_input - s.n_used), s.area_used,
                          (1 - s.area_used / s.area_input) * 100
                          if s.area_input else 0))

    title('Climate grid')
    add('    inferred grid spacing    : {} x {} deg'
        ''.format(diag['dlon'], diag['dlat']))
    add('    grid points with glaciers: {:>8d}'.format(diag['n_grid_points']))
    n = mdf['n_glaciers']
    add('    glaciers per grid point  : min {}, median {:.0f}, mean {:.1f}, '
        'max {}'.format(n.min(), n.median(), n.mean(), n.max()))

    title('Grouping of the sparse grid points (min_glaciers = {})'
          ''.format(min_glaciers))
    grouped = mdf['search_radius'] > 0
    add('    grid points used as is (radius 0) : {:>8d}  ({:.1f}%)'
        ''.format(int((~grouped).sum()), (~grouped).mean() * 100))
    add('    grid points grouped               : {:>8d}  ({:.1f}%)'
        ''.format(int(grouped.sum()), grouped.mean() * 100))
    add('    glaciers whose own grid point had to be grouped, i.e. which have')
    add('        no bias of their own pixel    : {:>8d}  ({:.1f}% of the used '
        'glaciers)'.format(int(mdf.loc[grouped, 'n_glaciers'].sum()),
                           mdf.loc[grouped, 'n_glaciers'].sum() / n_us * 100))
    add('    grid points per search radius:')
    for k, v in mdf['search_radius'].value_counts().sort_index().items():
        add('        radius {:>2d} : {:>8d}'.format(k, v))
    failed = mdf['n_glaciers_grouped'] < min_glaciers
    add('    grid points STILL below min_glaciers after radius {}: {}'
        ''.format(diag['max_radius'], int(failed.sum())))
    if failed.sum():
        fdf = mdf.loc[failed]
        add('        they hold {} glaciers, {:.1f} km2 ({:.2f}% of the used '
            'area); their bias'.format(int(fdf['n_glaciers'].sum()),
                                       fdf['rgi_area_km2'].sum(),
                                       fdf['rgi_area_km2'].sum() /
                                       diag['area_used'] * 100))
        add('        rests on as few as {} glacier(s) - check the largest '
            'ones below!'.format(int(fdf['n_glaciers_grouped'].min())))
        add('        {:>9s} {:>9s} {:>6s} {:>8s} {:>12s} {:>9s}'
            ''.format('lon', 'lat', 'n_gla', 'n_grpd', 'area_km2', 'bias_K'))
        top = fdf.sort_values('rgi_area_km2', ascending=False).head(10)
        for _, s in top.iterrows():
            add('        {:>9.2f} {:>9.2f} {:>6d} {:>8d} {:>12.1f} {:>9.3f}'
                ''.format(s.lon_val, s.lat_val, int(s.n_glaciers),
                          int(s.n_glaciers_grouped), s.rgi_area_km2,
                          s.median_temp_bias_w_err_grouped))

    title('Final bias values (K)')
    add('    {:<32s} {:>7s} {:>7s} {:>7s} {:>7s} {:>7s} {:>7s} {:>7s} {:>7s} '
        '{:>7s} {:>9s}'.format('column', 'mean', 'std', 'min', '5%', '25%',
                               '50%', '75%', '95%', 'max', 'w_area*'))
    for c in ['median_temp_bias', 'median_temp_bias_w_area',
              'median_temp_bias_w_err', 'median_temp_bias_grouped',
              'median_temp_bias_w_area_grouped',
              'median_temp_bias_w_err_grouped']:
        s = mdf[c]
        q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        add('    {:<32s} {:>7.3f} {:>7.3f} {:>7.3f} {:>7.3f} {:>7.3f} {:>7.3f} '
            '{:>7.3f} {:>7.3f} {:>7.3f} {:>9.3f}'
            ''.format(c, s.mean(), s.std(), s.min(), *q.values, s.max(),
                      np.average(s, weights=mdf['rgi_area_km2'])))
    add('    * w_area: mean weighted by the glacier area of the grid point.')
    add('    The two columns OGGM reads are `median_temp_bias_w_err_grouped`')
    add('    (per-glacier calibration) and `median_temp_bias_w_area_grouped`')
    add('    (regional calibration, use_regional_avg=True).')
    add('')

    return '\n'.join(lines)


def _plot_temp_bias_dataframe(mdf, odf, plot_path, dlon=None, dlat=None,
                              lon0=None, lat0=None):
    """Diagnostic plots for `compute_temp_bias_dataframe`.

    Writes `{plot_path}_map.png` and `{plot_path}_hist.png`.
    """
    import matplotlib.pyplot as plt

    # Map of the final bias
    nx = int(mdf['lon_id'].max()) + 1
    ny = int(mdf['lat_id'].max()) + 1
    data = np.full((ny, nx), np.nan)
    data[mdf['lat_id'].values, mdf['lon_id'].values] = \
        mdf['median_temp_bias_w_err_grouped'].values
    extent = [lon0 - dlon / 2, lon0 + (nx - 0.5) * dlon,
              lat0 - dlat / 2, lat0 + (ny - 0.5) * dlat]
    vmax = np.nanpercentile(np.abs(data), 98)

    f, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(data, origin='lower', extent=extent, cmap='RdBu_r',
                   vmin=-vmax, vmax=vmax, interpolation='nearest')
    f.colorbar(im, ax=ax, label='Temp bias (K)')
    ax.set_xlabel('Longitude (deg)')
    ax.set_ylabel('Latitude (deg)')
    ax.set_title('Median temp bias per climate grid point '
                 '(weighted by the MB error)')
    f.savefig(f'{plot_path}_map.png', dpi=150, bbox_inches='tight')
    plt.close(f)

    # Histograms
    f, axs = plt.subplots(2, 2, figsize=(12, 8))
    odf['temp_bias'].plot.hist(bins=101, ax=axs[0, 0])
    axs[0, 0].set_title('Per-glacier temp bias (K)')
    odf['reference_mb_err'].plot.hist(bins=101, ax=axs[0, 1])
    axs[0, 1].set_title('Reference MB error (kg m-2 yr-1)')
    mdf['search_radius'].value_counts().sort_index().plot.bar(ax=axs[1, 0])
    axs[1, 0].set_title('Grid points per search radius')
    mdf['median_temp_bias_w_err_grouped'].plot.hist(bins=101, ax=axs[1, 1])
    axs[1, 1].set_title('Final temp bias per grid point (K)')
    f.tight_layout()
    f.savefig(f'{plot_path}_hist.png', dpi=150, bbox_inches='tight')
    plt.close(f)


def extend_past_climate_run(past_run_file=None,
                            fixed_geometry_mb_file=None,
                            glacier_statistics_file=None,
                            path=False,
                            use_compression=True):
    """Utility function to extend past MB runs prior to the RGI date.

    We use a fixed geometry (and a fixed calving rate) for all dates prior
    to the RGI date.

    This is not parallelized, i.e a bit slow.

    Parameters
    ----------
    past_run_file : str
        path to the historical run (nc)
    fixed_geometry_mb_file : str
        path to the MB file (csv)
    glacier_statistics_file : str
        path to the glacier stats file (csv)
    path : str
        where to store the file
    use_compression : bool

    Returns
    -------
    the extended dataset
    """

    log.workflow('Applying extend_past_climate_run on '
                 '{}'.format(past_run_file))

    fixed_geometry_mb_df = pd.read_csv(fixed_geometry_mb_file, index_col=0,
                                       low_memory=False)
    stats_df = pd.read_csv(glacier_statistics_file, index_col=0,
                           low_memory=False)

    with xr.open_dataset(past_run_file) as past_ds:

        # We need at least area and vol to do something
        if 'volume' not in past_ds.data_vars or 'area' not in past_ds.data_vars:
            raise InvalidWorkflowError('Need both volume and area to proceed')

        y0_run = int(past_ds.time[0])
        y1_run = int(past_ds.time[-1])
        if (y1_run - y0_run + 1) != len(past_ds.time):
            raise NotImplementedError('Currently only supports annual outputs')
        y0_clim = int(fixed_geometry_mb_df.index[0])
        y1_clim = int(fixed_geometry_mb_df.index[-1])
        if y0_clim > y0_run or y1_clim < y0_run:
            raise InvalidWorkflowError('Dates do not match.')
        if y1_clim != y1_run - 1:
            raise InvalidWorkflowError('Dates do not match.')
        if len(past_ds.rgi_id) != len(fixed_geometry_mb_df.columns):
            # This might happen if we are testing on new directories
            fixed_geometry_mb_df = fixed_geometry_mb_df[past_ds.rgi_id]
        if len(past_ds.rgi_id) != len(stats_df.index):
            stats_df = stats_df.loc[past_ds.rgi_id]

        # Make sure we agree on order
        df = fixed_geometry_mb_df[past_ds.rgi_id]

        # Output data
        years = np.arange(y0_clim, y1_run+1)
        ods = past_ds.reindex({'time': years}).load()

        # Time
        ods['hydro_year'].data[:] = years
        ods['hydro_month'].data[:] = ods['hydro_month'][-1].item()
        ods['calendar_year'].data[:] = years
        ods['calendar_month'].data[:] = ods['calendar_month'][-1].item()
        for vn in ['hydro_year', 'hydro_month', 'calendar_year', 'calendar_month']:
            ods[vn] = ods[vn].astype(int)

        # New vars
        for vn in ['volume', 'volume_ice', 'volume_firn', 'volume_m3_min_h',
                   'volume_bsl', 'volume_bwl', 'area', 'area_min_h', 'length',
                   'calving', 'calving_rate']:
            if vn in ods.data_vars:
                ods[vn + '_ext'] = ods[vn].copy(deep=True)
                ods[vn + '_ext'].attrs['description'] += ' (extended with MB data)'

        vn = 'volume_fixed_geom_ext'
        ods[vn] = ods['volume'].copy(deep=True)
        ods[vn].attrs['description'] += ' (replaced with fixed geom data)'

        rho = cfg.PARAMS['ice_density']

        # Everything the loop below needs is materialized here. The frames
        # returned by `read_csv` have one block per column, which makes
        # `DataFrame.values` O(n_glaciers) per call - repeating it once per
        # glacier made this loop quadratic. The xarray attribute lookups are
        # cheaper but add up as well.
        rgi_ids = ods.rgi_id.data
        mb_vals = df.to_numpy()

        def _calving_from_stats(cn):
            # Same semantics as the previous per-glacier `stats_df.loc`
            # lookup: a missing column, a missing glacier or a non-finite
            # value all mean "no calving".
            if cn not in stats_df.columns:
                return np.zeros(len(rgi_ids))
            out = stats_df[cn].reindex(rgi_ids).to_numpy(dtype=float)
            return np.where(np.isfinite(out), out, 0)

        calv_flux_all = _calving_from_stats('calving_flux') * 1e9
        calv_rate_all = _calving_from_stats('calving_rate_myr')

        # The `_ext` arrays are written to in place below - `.data` on a
        # loaded variable returns the underlying array, not a copy.
        vol_data = ods['volume'].data
        vol_ext = ods['volume_ext'].data
        area_ext = ods['area_ext'].data
        vol_fg_ext = ods['volume_fixed_geom_ext'].data
        length_ext = ods['length_ext'].data if 'length' in ods.data_vars else None
        calv_ext = ods['calving_ext'].data if 'calving' in ods.data_vars else None
        calv_rate_ext = (ods['calving_rate_ext'].data
                         if 'calving_rate' in ods.data_vars else None)
        vol_ice_ext = (ods['volume_ice_ext'].data
                       if 'volume_ice' in ods.data_vars else None)
        vol_firn_ext = (ods['volume_firn_ext'].data
                        if 'volume_firn' in ods.data_vars else None)
        has_bsl = 'volume_bsl' in ods.data_vars
        has_bwl = 'volume_bwl' in ods.data_vars
        bsl_data = ods['volume_bsl'].data if has_bsl else None
        bsl_ext = ods['volume_bsl_ext'].data if has_bsl else None
        bwl_data = ods['volume_bwl'].data if has_bwl else None
        bwl_ext = ods['volume_bwl_ext'].data if has_bwl else None

        # Loop over the ids
        for i in range(len(rgi_ids)):
            # Both do not need to be same length but they need to start same
            mb_ts = mb_vals[:, i]
            orig_vol_ts = vol_ext[:, i]
            if not (np.isfinite(mb_ts[-1]) and np.isfinite(orig_vol_ts[-1])):
                # Not a valid glacier
                continue
            if np.isfinite(orig_vol_ts[0]):
                # Nothing to extend, really
                continue

            # First valid id
            fid = np.argmax(np.isfinite(orig_vol_ts))

            # Add calving to the mix
            calv_flux = calv_flux_all[i]
            calv_rate = calv_rate_all[i]

            # Fill area and length which stays constant before date
            orig_area_ts = area_ext[:, i]
            orig_area_ts[:fid] = orig_area_ts[fid]

            # We convert SMB to volume
            mb_vol_ts = (mb_ts / rho * orig_area_ts[fid] - calv_flux).cumsum()
            calv_ts = (mb_ts * 0 + calv_flux).cumsum()

            # The -1 is because the volume change is known at end of year
            mb_vol_ts = mb_vol_ts + orig_vol_ts[fid] - mb_vol_ts[fid-1]

            # Now back to netcdf
            vol_fg_ext[1:, i] = mb_vol_ts
            vol_ext[1:fid, i] = mb_vol_ts[0:fid-1]
            area_ext[:, i] = orig_area_ts

            # Optional variables
            if length_ext is not None:
                orig_length_ts = length_ext[:, i]
                orig_length_ts[:fid] = orig_length_ts[fid]
                length_ext[:, i] = orig_length_ts

            if calv_ext is not None:
                orig_calv_ts = calv_ext[:, i]
                # The -1 is because the volume change is known at end of year
                calv_ts = calv_ts + orig_calv_ts[fid] - calv_ts[fid-1]
                calv_ext[1:fid, i] = calv_ts[0:fid-1]

            if calv_rate_ext is not None:
                orig_calv_rate_ts = calv_rate_ext[:, i]
                # +1 because calving rate at year 0 is unknown from the dyns model
                orig_calv_rate_ts[:fid+1] = calv_rate
                calv_rate_ext[:, i] = orig_calv_rate_ts

            if vol_ice_ext is not None:
                # we can not calculate a ice volume for the fixed geometry
                vol_ice_ext[:fid, i] = np.nan

            if vol_firn_ext is not None:
                # we can not calculate a ice volume for the fixed geometry
                vol_firn_ext[:fid, i] = np.nan

            # Extend vol bsl by assuming that % stays constant
            if has_bsl:
                bsl = bsl_data[fid, i] / vol_data[fid, i]
                bsl_ext[:fid, i] = bsl * vol_ext[:fid, i]
            if has_bwl:
                bwl = bwl_data[fid, i] / vol_data[fid, i]
                bwl_ext[:fid, i] = bwl * vol_ext[:fid, i]

        # Remove old vars
        for vn in list(ods.data_vars):
            if '_ext' not in vn and 'time' in ods[vn].dims:
                del ods[vn]

        # Rename vars to their old names
        ods = ods.rename(dict((o, o.replace('_ext', ''))
                              for o in ods.data_vars))

        # Remove t0 (which is nan)
        ods = ods.isel(time=slice(1, None))

        # To file?
        if path:
            enc_var = {'dtype': 'float32'}
            if use_compression:
                enc_var['complevel'] = 5
                enc_var['zlib'] = True
            # Only the (numeric) float variables get the float32 encoding - not
            # e.g. the string `error_during_run` carried over from compilation.
            encoding = {v: enc_var for v in ods.data_vars
                        if np.issubdtype(ods[v].dtype, np.floating)}
            ods.to_netcdf(path, encoding=encoding)

    return ods


def idealized_gdir(surface_h, widths_m, map_dx, flowline_dx=1,
                   base_dir=None, reset=False):
    """Creates a glacier directory with flowline input data only.

    This is useful for testing, or for idealized experiments.

    Parameters
    ----------
    surface_h : ndarray
        the surface elevation of the flowline's grid points (in m).
    widths_m : ndarray
        the widths of the flowline's grid points (in m).
    map_dx : float
        the grid spacing (in m)
    flowline_dx : int
        the flowline grid spacing (in units of map_dx, often it should be 1)
    base_dir : str
        path to the directory where to open the directory.
        Defaults to `cfg.PATHS['working_dir'] + /per_glacier/`
    reset : bool, default=False
        empties the directory at construction

    Returns
    -------
    a GlacierDirectory instance
    """

    from oggm.core.centerlines import Centerline

    # Area from geometry
    area_km2 = np.sum(widths_m * map_dx * flowline_dx) * 1e-6

    # Dummy entity - should probably also change the geometry
    entity = gpd.read_file(get_demo_file('Hintereisferner_RGI5.shp')).iloc[0]
    entity.Area = area_km2
    entity.CenLat = 0
    entity.CenLon = 0
    entity.Name = ''
    entity.RGIId = 'RGI50-00.00000'
    entity.O1Region = '00'
    entity.O2Region = '0'
    # An idealized glacier has no intersects
    gdir = GlacierDirectory(entity, base_dir=base_dir, reset=reset,
                            intersects=gpd.GeoDataFrame())
    gdir.write_shapefile(gpd.GeoDataFrame([entity], crs='EPSG:4326'), 'outlines')

    # Idealized flowline
    coords = np.arange(0, len(surface_h) - 0.5, 1)
    line = shpg.LineString(np.vstack([coords, coords * 0.]).T)
    fl = Centerline(line, dx=flowline_dx, surface_h=surface_h, map_dx=map_dx)
    fl.widths = widths_m / map_dx
    fl.is_rectangular = np.ones(fl.nx).astype(bool)

    gdir.write_store([fl], 'inversion_flowlines')

    # Idealized map
    grid = salem.Grid(nxny=(1, 1), dxdy=(map_dx, map_dx), x0y0=(0, 0))
    grid.to_json(gdir.get_filepath('glacier_grid'))

    return gdir


def _back_up_retry(func, exceptions, max_count=5):
    """Re-Try an action up to max_count times.
    """

    count = 0
    while count < max_count:
        try:
            if count > 0:
                time.sleep(random.uniform(0.05, 0.1))
            return func()
        except exceptions:
            count += 1
            if count >= max_count:
                raise


def _robust_extract(to_dir, *args, **kwargs):
    """For some obscure reason this operation randomly fails.

    Try to make it more robust.
    """

    def func():
        with tarfile.open(*args, **kwargs) as tf:
            if not len(tf.getnames()):
                raise RuntimeError("Empty tarfile")
            tf.extractall(os.path.dirname(to_dir))

    _back_up_retry(func, FileExistsError)


def robust_tar_extract(
    from_tar: str, to_dir: str, delete_tar: bool = False
) -> None:
    """Extract a tar file - also checks for a "tar in tar" situation.

    Parameters
    ----------
    from_tar : str
        Path to the tar file to extract.
    to_dir : str
        Path to the directory where to extract the tar file.
    delete_tar : bool, default False
        Whether to delete the tar file after extraction.
    """

    if os.path.isfile(from_tar):
        _robust_extract(to_dir, from_tar, "r")
    else:
        # maybe a tar in tar
        bname = os.path.basename(from_tar)
        # 1000-glacier bundles: subregion dir is tarred
        base_tar = os.path.dirname(from_tar) + ".tar"
        dirbname = os.path.basename(os.path.dirname(from_tar))
        if not os.path.isfile(base_tar):
            # 100-glacier bundle: RGI60-11.006.tar in the region dir
            # TODO: Really ought to consider switching to pathlib!
            rgi_id = bname[:-7]  # strip .tar.gz
            # The bundle name slices work for both RGI6 (14 char IDs) and
            # RGI7 (23 char IDs).
            if len(rgi_id) in (14, 23):
                dirbname = f"{rgi_id[:-6]}.{rgi_id[-5:-2]}"  # e.g. RGI60-11.006
                region_dir = os.path.dirname(os.path.dirname(from_tar))
                base_tar = os.path.join(region_dir, dirbname + ".tar")
        if not os.path.isfile(base_tar):
            raise FileNotFoundError(
                f"Could not find a tarfile with path: {from_tar}"
            )
        if delete_tar:
            raise InvalidParamsError("Cannot delete tar in tar.")

        def func():
            with tarfile.open(base_tar, "r") as tf:
                i_from_tar = tf.getmember(os.path.join(dirbname, bname))
                with tf.extractfile(i_from_tar) as fileobj:
                    _robust_extract(to_dir, fileobj=fileobj)

        _back_up_retry(func, RuntimeError)

    if delete_tar:
        os.remove(from_tar)


def robust_archive_extract(
    from_archive: str, to_dir: str, delete_archive: bool = False
) -> None:
    """Extract a per-glacier archive, including bundle members.

    The zip analog of :func:`robust_tar_extract`, to which non-zip paths
    are delegated. A path pointing inside a 100-glacier bundle
    (``.../RGI60-07.000/RGI60-07.00001.zip``) is resolved to the bundle
    zip and the member is extracted from it (zip-in-zip; the per-glacier
    zips are STORED in the bundle, so they can be read in place).

    Parameters
    ----------
    from_archive : str
        Path to the archive to extract.
    to_dir : str
        Path to the output extraction directory.
    delete_archive : bool, default False
        Whether to delete the archive after extraction.
    """
    if not str(from_archive).endswith(".zip"):
        return robust_tar_extract(
            from_archive, to_dir, delete_tar=delete_archive
        )

    if os.path.isfile(from_archive):

        def func():
            with zipfile.ZipFile(from_archive) as zf:
                if not zf.namelist():
                    raise RuntimeError("Empty zipfile")
                zf.extractall(os.path.dirname(to_dir))

        _back_up_retry(func, FileExistsError)
    else:
        # maybe a zip in a bundle zip
        bname = os.path.basename(from_archive)
        rgi_id = bname[:-4]
        # member path from gdir_from_prepro, so parent dir is the bundle name
        base_zip = os.path.dirname(from_archive) + ".zip"
        dirbname = os.path.basename(os.path.dirname(from_archive))
        if not os.path.isfile(base_zip) and len(rgi_id) in (14, 23):
            # 100-glacier bundle in the region dir, e.g. RGI60-07.000.zip
            dirbname = f"{rgi_id[:-6]}.{rgi_id[-5:-2]}"
            region_dir = os.path.dirname(os.path.dirname(from_archive))
            base_zip = os.path.join(region_dir, dirbname + ".zip")
        if not os.path.isfile(base_zip):
            raise FileNotFoundError(
                f"Could not find a zipfile with path: {from_archive}"
            )
        if delete_archive:
            raise InvalidParamsError("Cannot delete zip in zip.")

        def func():
            with zipfile.ZipFile(base_zip) as outer:
                # zip member names always use '/'
                with outer.open(f"{dirbname}/{bname}") as fobj:
                    with zipfile.ZipFile(fobj) as inner:
                        if not inner.namelist():
                            raise RuntimeError("Empty zipfile")
                        inner.extractall(os.path.dirname(to_dir))

        _back_up_retry(func, RuntimeError)

    if delete_archive:
        os.remove(from_archive)


def _default_archive(gdir_dir: str) -> str:
    """The archive next to a glacier directory: its zip (see
    :func:`gdir_to_archive`) if there is one, its tar otherwise."""
    if os.path.isfile(gdir_dir + '.zip'):
        return gdir_dir + '.zip'
    return gdir_dir + '.tar.gz'


def _extract_tars(from_tar: str, to_dir: str, delete_tar: bool = False):
    """Extract one archive or layer several level archives into a directory.

    Lists are extracted in order (root first), later members overwriting
    earlier ones, after which the merged directory is finalised by
    checking the level manifests. Tar and zip archives can be mixed.

    Parameters
    ----------
    from_tar : str or list of str
        Path(s) to the tar or zip file(s) to extract.
    to_dir : str
        Path to the directory where to extract the archive(s).
    delete_tar : bool, default False
        Whether to delete the archive(s) after extraction.
    """
    tars = from_tar if isinstance(from_tar, (list, tuple)) else [from_tar]
    for ft in tars:
        robust_archive_extract(ft, to_dir, delete_archive=delete_tar)
    if len(tars) > 1:
        _finalize_merged_dir(to_dir)


def utm_proj4_from_lonlat(lon, lat, utm_zone=None):
    """Find the UTM projection covering a given point on the globe.

    UTM is only defined between 80°S and 84°N. For locations outside of this
    band no UTM zone exists and an ``InvalidParamsError`` is raised.

    Parameters
    ----------
    lon : float
        the point longitude (degrees). Ignored if ``utm_zone`` is provided.
    lat : float
        the point latitude (degrees). Ignored if ``utm_zone`` is provided.
    utm_zone : int, optional
        force a specific UTM zone number (e.g. the one shipped with RGI7),
        in which case ``lon`` and ``lat`` are not used for the lookup.

    Returns
    -------
    The CRS specification (a proj4 dict or an EPSG code string) understood
    by pyproj.
    """
    if utm_zone:
        return {'proj': 'utm', 'zone': utm_zone}

    from pyproj.aoi import AreaOfInterest
    from pyproj.database import query_utm_crs_info
    utm_crs_list = query_utm_crs_info(
        datum_name="WGS 84",
        area_of_interest=AreaOfInterest(
            west_lon_degree=lon,
            south_lat_degree=lat,
            east_lon_degree=lon,
            north_lat_degree=lat,
        ),
    )
    if not utm_crs_list:
        raise InvalidParamsError(
            f"No UTM zone is defined for the location "
            f"(lon={lon:.4f}, lat={lat:.4f}). UTM is only valid between "
            f"80°S and 84°N. Set cfg.PARAMS['map_proj'] = 'tmerc' for "
            f"locations outside this band."
        )
    return utm_crs_list[0].code


def _entity_rgi_id(entity):
    """The RGI id of an RGI entity (RGI7 or older)."""
    try:
        return entity.rgi_id
    except AttributeError:
        return entity.RGIId


def _split_intersects(gdf, rgi_ids):
    """The rows of the intersects table concerning each glacier of rgi_ids.

    One sorted search instead of a selection per glacier, which is too slow
    on region wide tables.

    Returns
    -------
    a list of (possibly empty) GeoDataFrames, one per id, with the rows in
    their original order
    """
    if len(gdf) == 0:
        return [gdf] * len(rgi_ids)
    c1, c2 = ('RGIId_1', 'RGIId_2') if 'RGIId_1' in gdf else ('rgi_g_id_1',
                                                              'rgi_g_id_2')
    if len(rgi_ids) == 1:
        # No need to sort for a single glacier
        return [gdf.loc[(gdf[c1] == rgi_ids[0]) | (gdf[c2] == rgi_ids[0])]]
    ids = np.concatenate([gdf[c1].values, gdf[c2].values]).astype(str)
    pos = np.tile(np.arange(len(gdf)), 2)
    order = np.argsort(ids, kind='stable')
    ids, pos = ids[order], pos[order]
    rgi_ids = np.asarray(rgi_ids).astype(str)
    lo = np.searchsorted(ids, rgi_ids, side='left')
    hi = np.searchsorted(ids, rgi_ids, side='right')
    return [gdf.iloc[np.unique(pos[i:j])] for i, j in zip(lo, hi)]


class GlacierDirectory(object):
    """Organizes read and write access to the glacier's files.

    It handles a glacier directory created in a base directory (default
    is the "per_glacier" folder in the working directory). The role of a
    GlacierDirectory is to give access to file paths and to I/O operations.
    The user should not care about *where* the files are
    located, but should know their name (see :ref:`basenames`).

    If the directory does not exist, it will be created.

    See :ref:`glacierdir` for more information.

    Attributes
    ----------
    dir : str
        path to the directory
    base_dir : str
        path to the base directory
    rgi_id : str
        The glacier's RGI identifier
    glims_id : str
        The glacier's GLIMS identifier (when available)
    rgi_area_km2 : float
        The glacier's RGI area (km2)
    cenlon, cenlat : float
        The glacier centerpoint's lon/lat
    rgi_date : int
        The RGI's BGNDATE year attribute if available. Otherwise, defaults to
        the median year for the RGI region
    rgi_region : str
        The RGI region ID
    rgi_subregion : str
        The RGI subregion ID
    rgi_version : str
        The RGI version name
    rgi_region_name : str
        The RGI region name
    rgi_subregion_name : str
        The RGI subregion name
    name : str
        The RGI glacier name (if available)
    hemisphere : str
        `nh` or `sh`
    glacier_type : str
        The RGI glacier type ('Glacier', 'Ice cap', 'Perennial snowfield',
        'Seasonal snowfield')
    terminus_type : str
        The RGI terminus type ('Land-terminating', 'Marine-terminating',
        'Lake-terminating', 'Dry calving', 'Regenerated', 'Shelf-terminating')
    is_tidewater : bool
        Is the glacier a calving glacier?
    is_lake_terminating : bool
        Is the glacier a lake terminating glacier?
    is_nominal : bool
        Is the glacier an RGI nominal glacier?
    is_icecap : bool
        Is the glacier an ice cap?
    extent_ll : list
        Extent of the glacier in lon/lat
    logfile : str
        Path to the log file (txt)
    inversion_calving_rate : float
        Calving rate used for the inversion
    grid
    dem_info
    dem_daterange
    intersects_ids
    rgi_area_m2
    rgi_area_km2
    """

    def __init__(
        self,
        rgi_entity,
        base_dir=None,
        reset=False,
        from_tar=False,
        delete_tar=False,
        settings_filesuffix='',
        observations_filesuffix='',
        intersects=None,
    ):
        """Creates a new directory or opens an existing one.

        Parameters
        ----------
        rgi_entity : a ``geopandas.GeoSeries`` or str
            glacier entity read from the shapefile (or a valid RGI ID if the
            directory exists). If the directory exists already (and without
            `reset` or `from_tar`), it is opened as it is: the entity is
            only used to find it, and the outlines in the directory are
            the ones that count. Use ``reset=True`` to change them.
        base_dir : str
            path to the directory where to open the directory.
            Defaults to `cfg.PATHS['working_dir'] + /per_glacier/`
        reset : bool, default=False
            empties the directory at construction (careful!)
        from_tar : str, list of str or bool, default=False
            path to a tar or zip file to extract the gdir data from. If set
            to `True`, will check for a zip file, then for a tar file, at
            the expected location in `base_dir`. A list of paths (the level
            archives of a chain, root first) are layered into the directory
            in ascending order.
        delete_tar : bool, default=False
            delete the original archive after extraction.
        settings_filesuffix : str, default=''
            a filesuffix for a settings file to use
        observations_filesuffix : str, default=''
            a filesuffix for a observations file to use
        intersects : str or geopandas.GeoDataFrame, optional
            the glacier intersects (a path or a table, which may contain
            other glaciers). Only used when a new directory is created from
            an RGI entity, to write ``intersects.shp``: they are not needed
            (and ignored) to open an existing directory. If None, the
            deprecated global set with ``cfg.set_intersects_db`` is used,
            and without it an error is raised (except for RGI7 glacier
            complexes). Ignored if ``cfg.PARAMS['use_intersects']`` is False.
        """

        if base_dir is None:
            if not cfg.PATHS.get('working_dir', None):
                raise ValueError("Need a valid PATHS['working_dir']!")
            base_dir = os.path.join(cfg.PATHS['working_dir'], 'per_glacier')

        if not isinstance(rgi_entity, str) and not reset and not from_tar:
            # An existing directory is opened as it is: its outlines (and
            # intersects) are only written when it is created
            _id = _entity_rgi_id(rgi_entity)
            _shp = os.path.join(base_dir, _id[:-6], _id[:-3], _id,
                                'outlines.shp')
            if self._shapefile_exists(_shp):
                rgi_entity = _id

        # RGI IDs are also valid entries
        if isinstance(rgi_entity, str):
            # Get the meta from the shape file directly
            if from_tar:
                _dir = os.path.join(base_dir, rgi_entity[:-6], rgi_entity[:-3],
                                    rgi_entity)
                # Avoid bad surprises
                if os.path.exists(_dir):
                    shutil.rmtree(_dir)
                if from_tar is True:
                    from_tar = _default_archive(_dir)
                _extract_tars(from_tar, _dir, delete_tar=delete_tar)
                from_tar = False  # to not re-unpack later below
                _shp = os.path.join(_dir, 'outlines.shp')
            else:
                _shp = os.path.join(base_dir, rgi_entity[:-6], rgi_entity[:-3],
                                    rgi_entity, 'outlines.shp')
            rgi_entity = self._read_shapefile_from_path(_shp)
            rgi_entity = rgi_entity.to_crs('wgs84').iloc[0]
            write_shp = False
        else:
            write_shp = True

        # Extent of the glacier in lon/lat
        g = rgi_entity['geometry']
        xx, yy = ([g.bounds[0], g.bounds[2]],
                  [g.bounds[1], g.bounds[3]])
        self.extent_ll = [xx, yy]

        is_rgi7 = False
        is_glacier_complex = False
        try:
            self.rgi_id = rgi_entity.rgi_id
            is_rgi7 = True
            try:
                self.glims_id = rgi_entity.glims_id
            except AttributeError:
                # Complex product
                self.glims_id = ''
                is_glacier_complex = True
        except AttributeError:
            # RGI V6
            self.rgi_id = rgi_entity.RGIId
            self.glims_id = rgi_entity.GLIMSId

        # Root directory
        self.base_dir = os.path.normpath(base_dir)
        self.dir = os.path.join(self.base_dir, self.rgi_id[:-6],
                                self.rgi_id[:-3], self.rgi_id)

        # Do we have to extract the files first?
        # This has to happen before the settings are read below.
        if (reset or from_tar) and os.path.exists(self.dir):
            shutil.rmtree(self.dir)

        is_new = not (os.path.isdir(self.dir) and os.listdir(self.dir))
        if from_tar:
            if from_tar is True:
                from_tar = _default_archive(self.dir)
            _extract_tars(from_tar, self.dir, delete_tar=delete_tar)
            write_shp = False
        else:
            mkdir(self.dir)

        if not os.path.isdir(self.dir):
            raise RuntimeError('GlacierDirectory %s does not exist!' % self.dir)

        # define the initial settings for this gdir
        self._running_tasks = []
        if is_new and write_shp:
            # The build parameters are recorded in the directories which
            # are new, and therefore have a complete record
            ModelSettings(self)._start_recording()
        self._settings_filesuffix = settings_filesuffix
        self.settings = self._get_settings_class(
            filesuffix=settings_filesuffix)

        # define the initial observations for this gdir
        self._observations_filesuffix = observations_filesuffix
        self.observations = self._get_observations_class(
            filesuffix=observations_filesuffix)

        # Do we want to use the RGI center point or ours?
        if self.settings['use_rgi_area']:
            if is_rgi7:
                self.cenlon = float(rgi_entity.cenlon)
                self.cenlat = float(rgi_entity.cenlat)
            else:
                self.cenlon = float(rgi_entity.CenLon)
                self.cenlat = float(rgi_entity.CenLat)
        else:
            cenlon, cenlat = rgi_entity.geometry.representative_point().xy
            self.cenlon = float(cenlon[0])
            self.cenlat = float(cenlat[0])

        if is_glacier_complex:
            rgi_entity['glac_name'] = ''
            if 'src_date' not in rgi_entity:
                rgi_year = get_rgi70C_year(self.rgi_id)
                rgi_entity['src_date'] = f'{rgi_year}-01-01 00:00:00'
            if 'dem_source' not in rgi_entity:
                rgi_entity['dem_source'] = None
            rgi_entity['term_type'] = 9

        if is_rgi7:
            self.rgi_region = rgi_entity.o1region
            self.rgi_subregion = rgi_entity.o2region
            name = rgi_entity.glac_name
            rgi_datestr = rgi_entity.src_date
            self.rgi_version = '70G'
            self.glacier_type = 'Glacier'
            self.status = 'Glacier'
            ttkeys = {0: 'Land-terminating',
                      1: 'Marine-terminating',
                      2: 'Lake-terminating',
                      3: 'Shelf-terminating',
                      9: 'Not assigned',
                      }
            self.terminus_type = ttkeys[int(rgi_entity['term_type'])]
            if is_glacier_complex:
                self.rgi_version = '70C'
                self.glacier_type = 'Glacier complex'
                self.status = 'Glacier complex'
            self.rgi_dem_source = rgi_entity.dem_source
            # (numbers come back as str from the outlines on disk)
            self.utm_zone = int(rgi_entity.utm_zone)

            # New attrs
            try:
                self.rgi_termlon = float(rgi_entity.termlon)
                self.rgi_termlat = float(rgi_entity.termlat)
            except AttributeError:
                pass
        else:
            self.rgi_region = '{:02d}'.format(int(rgi_entity.O1Region))
            self.rgi_subregion = f'{self.rgi_region}-{int(rgi_entity.O2Region):02d}'
            name = rgi_entity.Name
            rgi_datestr = rgi_entity.BgnDate

            try:
                # RGI5
                gtype = rgi_entity.GlacType
            except AttributeError:
                # RGI V6
                gtype = [str(rgi_entity.Form), str(rgi_entity.TermType)]

            try:
                # RGI5
                gstatus = rgi_entity.RGIFlag[0]
            except AttributeError:
                # RGI V6
                gstatus = rgi_entity.Status

            rgi_version = self.rgi_id.split('-')[0][-2:]
            if rgi_version not in ['50', '60', '61']:
                raise RuntimeError('RGI Version not supported: '
                                   '{}'.format(self.rgi_version))
            self.rgi_version = rgi_version

            # Mechanism to pass DEM source via the RGI entity
            self.rgi_dem_source = rgi_entity.get('dem_source', None)

            # Read glacier attrs
            gtkeys = {'0': 'Glacier',
                      '1': 'Ice cap',
                      '2': 'Perennial snowfield',
                      '3': 'Seasonal snowfield',
                      '9': 'Not assigned',
                      }
            ttkeys = {'0': 'Land-terminating',
                      '1': 'Marine-terminating',
                      '2': 'Lake-terminating',
                      '3': 'Dry calving',
                      '4': 'Regenerated',
                      '5': 'Shelf-terminating',
                      '9': 'Not assigned',
                      }
            stkeys = {'0': 'Glacier or ice cap',
                      '1': 'Glacier complex',
                      '2': 'Nominal glacier',
                      '9': 'Not assigned',
                      }
            self.glacier_type = gtkeys[gtype[0]]
            self.terminus_type = ttkeys[gtype[1]]
            self.status = stkeys['{}'.format(gstatus)]

        # remove spurious characters and trailing blanks
        self.name = filter_rgi_name(name)

        # RGI region
        reg_names, subreg_names = parse_rgi_meta(version=self.rgi_version[0])
        reg_name = reg_names.loc[int(self.rgi_region)]

        # RGI V6
        if not isinstance(reg_name, str):
            reg_name = reg_name.values[0]

        self.rgi_region_name = self.rgi_region + ': ' + reg_name
        try:
            subreg_name = subreg_names.loc[self.rgi_subregion]
            # RGI V6
            if not isinstance(subreg_name, str):
                subreg_name = subreg_name.values[0]
            self.rgi_subregion_name = self.rgi_subregion + ': ' + subreg_name
        except KeyError:
            self.rgi_subregion_name = self.rgi_subregion + ': NoName'

        # Decide what is a tidewater glacier
        user = self.settings['tidewater_type']
        if user == 1:
            sel = ['Marine-terminating']
        elif user == 2:
            sel = ['Marine-terminating', 'Shelf-terminating']
        elif user == 3:
            sel = ['Marine-terminating', 'Lake-terminating']
        elif user == 4:
            sel = ['Marine-terminating', 'Lake-terminating', 'Shelf-terminating']
        else:
            raise InvalidParamsError("PARAMS['tidewater_type'] not understood")
        self.is_tidewater = self.terminus_type in sel
        self.is_lake_terminating = self.terminus_type == 'Lake-terminating'
        self.is_marine_terminating = self.terminus_type == 'Marine-terminating'
        self.is_shelf_terminating = self.terminus_type == 'Shelf-terminating'
        self.is_nominal = self.status == 'Nominal glacier'
        self.inversion_calving_rate = 0.
        self.is_icecap = self.glacier_type == 'Ice cap'

        # Hemisphere
        if self.cenlat < 0 or self.rgi_region == '16':
            self.hemisphere = 'sh'
        else:
            self.hemisphere = 'nh'

        # convert the date
        rgi_date = int(rgi_datestr[0:4])
        if rgi_date < 0:
            rgi_date = RGI_DATE[self.rgi_region]
        if rgi_date >= 2020:
            log.warning(f'{self.rgi_id}: rgi_date {rgi_date} modified '
                        'to 2019 for workflow reasons.')
            rgi_date = 2019
        self.rgi_date = rgi_date

        # logging file
        self.logfile = os.path.join(self.dir, 'log.txt')

        if write_shp:
            # Write shapefile
            self._reproject_and_write_shapefile(rgi_entity, intersects)

        # Optimization
        self._mbdf = None
        self._mbprofdf = None
        self._mbprofdf_cte_dh = None

    def __getstate__(self):
        # settings/observations are dropped from the pickled state (and
        # rebuilt in __setstate__) so that they don't have to be re-shipped
        # (with a private copy of cfg.PARAMS) on every multiprocessing task
        state = self.__dict__.copy()
        del state['settings']
        del state['observations']
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.settings = self._get_settings_class(
            filesuffix=self._settings_filesuffix)
        self.observations = self._get_observations_class(
            filesuffix=self._observations_filesuffix)

    def __repr__(self):

        summary = ['<oggm.GlacierDirectory>']
        summary += ['  RGI id: ' + self.rgi_id]
        summary += ['  Region: ' + self.rgi_region_name]
        summary += ['  Subregion: ' + self.rgi_subregion_name]
        if self.name:
            summary += ['  Name: ' + self.name]
        summary += ['  Glacier type: ' + str(self.glacier_type)]
        summary += ['  Terminus type: ' + str(self.terminus_type)]
        summary += ['  Status: ' + str(self.status)]
        summary += ['  Area: ' + str(self.rgi_area_km2) + ' km2']
        summary += ['  Lon, Lat: (' + str(self.cenlon) + ', ' +
                    str(self.cenlat) + ')']
        if os.path.isfile(self.get_filepath('glacier_grid')):
            summary += ['  Grid (nx, ny): (' + str(self.grid.nx) + ', ' +
                        str(self.grid.ny) + ')']
            summary += ['  Grid (dx, dy): (' + str(self.grid.dx) + ', ' +
                        str(self.grid.dy) + ')']
        return '\n'.join(summary) + '\n'

    def _reproject_and_write_shapefile(self, entity, intersects=None):
        settings = self.settings

        # Make a local glacier map
        if settings['map_proj'] == 'utm':
            # RGI7 ships a UTM zone; otherwise we look it up from the center
            proj4_str = utm_proj4_from_lonlat(
                self.cenlon, self.cenlat,
                utm_zone=entity.get('utm_zone', False))
        elif settings['map_proj'] == 'tmerc':
            params = dict(name='tmerc', lat_0=0., lon_0=self.cenlon,
                          k=0.9996, x_0=0, y_0=0, datum='WGS84')
            proj4_str = ("+proj={name} +lat_0={lat_0} +lon_0={lon_0} +k={k} "
                         "+x_0={x_0} +y_0={y_0} +datum={datum}".format(**params))
        else:
            raise InvalidParamsError("'map_proj' must be one of "
                                     "'tmerc', 'utm'.")
        # Reproject
        proj_in = pyproj.Proj("epsg:4326", preserve_units=True)
        proj_out = pyproj.Proj(proj4_str, preserve_units=True)

        # transform geometry to map
        project = partial(transform_proj, proj_in, proj_out)
        geometry = shp_trafo(project, entity['geometry'])
        if len(self.rgi_id) == 23 and (not geometry.is_valid or
                                       not isinstance(geometry, shpg.Polygon)):
            # In RGI7 we know that the geometries are valid in the source file,
            # so we have to validate them after projection them as well
            # Try buffer first
            geometry = geometry.buffer(0)
            if not geometry.is_valid:
                correct = recursive_valid_polygons([geometry], crs=proj4_str)
                if len(correct) != 1:
                    raise RuntimeError('Cant correct this geometry')
                geometry = correct[0]
            if isinstance(geometry, shpg.MultiPolygon):
                geoms = list(geometry.geoms)
                if not geoms or not all(isinstance(g, shpg.Polygon) for g in geoms):
                    raise ValueError(f'{self.rgi_id}: geometry not valid')
                geometry = max(geoms, key=lambda g: g.area)
            if not isinstance(geometry, shpg.Polygon):
                raise ValueError(f'{self.rgi_id}: geometry not valid')
        elif not settings['keep_multipolygon_outlines']:
            geometry = multipolygon_to_polygon(geometry, gdir=self)

        # Save transformed geometry to disk
        entity = entity.copy()
        entity['geometry'] = geometry

        # Do we want to use the RGI area or ours?
        if not settings['use_rgi_area']:
            # Update Area
            try:
                area = geometry.area * 1e-6
            except:
                area = geometry.area_m2 * 1e-6
            entity['Area'] = area

        # Avoid fiona bug: https://github.com/Toblerity/Fiona/issues/365
        for k, s in entity.items():
            if type(s) in [np.int32, np.int64]:
                entity[k] = int(s)
        towrite = gpd.GeoDataFrame(entity).T.set_geometry('geometry')
        towrite.set_crs(crs=proj4_str, inplace=True, allow_override=True)

        # The outlines are written last: they are what makes this an
        # existing directory, which is opened as it is the next time. If
        # something goes wrong before, the directory still has to be created
        self._write_intersects(intersects, proj_out)
        self.write_shapefile(towrite, 'outlines')

    def _write_intersects(self, intersects, proj_out):
        """Writes the intersects of this glacier in the local projection."""
        if not self.settings['use_intersects']:
            return
        if intersects is None:
            # Not given: fall back to the deprecated global
            # (cfg.set_intersects_db)
            intersects = cfg.INTERSECTS_GDF
        if intersects is None:
            if self.rgi_version == '70C':
                # RGI7 glacier complexes have no intersects
                return
            # A table without entries for this glacier is fine, but no
            # table at all is probably a mistake
            raise InvalidParamsError(
                f'{self.rgi_id}: no intersects given to create this glacier '
                'directory. Pass them with the `intersects` argument of '
                '`workflow.init_glacier_directories` or `GlacierDirectory` '
                '(a table, possibly without entries for this glacier, or a '
                'file path, e.g. from `utils.get_rgi_intersects_region_file`'
                '). To run without intersects, set '
                "cfg.PARAMS['use_intersects'] = False.")
        if isinstance(intersects, (str, os.PathLike)):
            intersects = gpd.read_file(intersects)

        gdf = _split_intersects(intersects, [self.rgi_id])[0]
        if len(gdf) > 0:
            gdf = salem.transform_geopandas(gdf, to_crs=proj_out)
            if hasattr(gdf.crs, 'srs'):
                # salem uses pyproj
                gdf.set_crs(gdf.crs.srs, allow_override=True, inplace=True)
            self.write_shapefile(gdf, 'intersects')

    def grid_from_params(self):
        """If the glacier_grid.json file is lost, reconstruct it."""
        from oggm.core.gis import glacier_grid_params
        utm_proj, nx, ny, ulx, uly, dx = glacier_grid_params(self)
        x0y0 = (ulx+dx/2, uly-dx/2)  # To pixel center coordinates
        return salem.Grid(proj=utm_proj, nxny=(nx, ny), dxdy=(dx, -dx),
                          x0y0=x0y0)

    @lazy_property
    def grid(self):
        """A ``salem.Grid`` handling the georeferencing of the local grid"""
        try:
            return salem.Grid.from_json(self.get_filepath('glacier_grid'))
        except FileNotFoundError:
            raise InvalidWorkflowError('This glacier directory seems to '
                                       'have lost its glacier_grid.json file.'
                                       'Use .grid_from_params(), but make sure'
                                       'that the PARAMS are the ones you '
                                       'want.')

    @lazy_property
    def rgi_area_km2(self):
        """The glacier's RGI area (km2)."""
        try:
            _area = self.read_shapefile('outlines')['Area']
        except OSError:
            raise RuntimeError('No outlines available')
        except KeyError:
            # RGI V7
            _area = self.read_shapefile('outlines')['area_km2']
        return float(_area.iloc[0])

    @lazy_property
    def intersects_ids(self):
        """The glacier's intersects RGI ids."""
        try:
            gdf = self.read_shapefile('intersects')
            try:
                ids = np.append(gdf['RGIId_1'], gdf['RGIId_2'])
            except KeyError:
                ids = np.append(gdf['rgi_g_id_1'], gdf['rgi_g_id_2'])
            ids = list(np.unique(np.sort(ids)))
            ids.remove(self.rgi_id)
            return ids
        except OSError:
            return []

    @lazy_property
    def dem_daterange(self):
        """Years in which most of the DEM data was acquired"""
        source_txt = self.get_filepath('dem_source')
        if os.path.isfile(source_txt):
            with open(source_txt, 'r') as f:
                for line in f.readlines():
                    if 'Date range:' in line:
                        return tuple(map(int, line.split(':')[1].split('-')))
        # we did not find the information in the dem_source file
        log.warning('No DEM date range specified in `dem_source.txt`')
        return None

    @lazy_property
    def dem_info(self):
        """More detailed information on the acquisition of the DEM data"""
        source_file = self.get_filepath('dem_source')
        source_text = ''
        if os.path.isfile(source_file):
            with open(source_file, 'r') as f:
                for line in f.readlines():
                    source_text += line
        else:
            log.warning('No DEM source file found.')
        return source_text

    @property
    def rgi_area_m2(self):
        """The glacier's RGI area (m2)."""
        return self.rgi_area_km2 * 10**6

    def get_filepath(self, filename, delete=False, filesuffix='',
                     _deprecation_check=True):
        """Absolute path to a specific file.

        Parameters
        ----------
        filename : str
            file name (must be listed in cfg.BASENAME)
        delete : bool
            delete the file if exists
        filesuffix : str
            append a suffix to the filename (useful for model runs). Note
            that the BASENAME remains same.

        Returns
        -------
        The absolute path to the desired file
        """

        if filename not in cfg.BASENAMES:
            raise ValueError(filename + ' not in cfg.BASENAMES.')

        fname = cfg.BASENAMES[filename]
        if filesuffix:
            fname = fname.split('.')
            assert len(fname) == 2
            fname = fname[0] + filesuffix + '.' + fname[1]

        out = os.path.join(self.dir, fname)
        if delete and os.path.isfile(out):
            os.remove(out)
        return out

    def has_file(self, filename, filesuffix='', _deprecation_check=True):
        """Checks if a file exists.

        Parameters
        ----------
        filename : str
            file name (must be listed in cfg.BASENAME)
        filesuffix : str
            append a suffix to the filename (useful for model runs). Note
            that the BASENAME remains same.
        """
        filesuffix = filesuffix or ''
        fp = self.get_filepath(filename, filesuffix=filesuffix,
                               _deprecation_check=_deprecation_check)
        if '.shp' in fp:
            # GeoParquet first, as in `_read_shapefile_from_path`
            if os.path.exists(fp.replace('.shp', '.parquet')):
                return True
            if cfg.PARAMS['use_tar_shapefiles']:
                fp = fp.replace('.shp', '.tar')
                if cfg.PARAMS['use_compression']:
                    fp += '.gz'
        if os.path.exists(fp):
            return True

        # check if data exists as a group in the npz store
        return os.path.exists(
            self.get_store_filepath(filename, filesuffix=filesuffix)
        )

    def add_to_diagnostics(self, key, value):
        """Write a key, value pair to the gdir's runtime diagnostics.

        Parameters
        ----------
        key : str
            dict entry key
        value : str or number
            dict entry value
        """

        d = self.get_diagnostics()
        d[key] = value
        with open(self.get_filepath('diagnostics'), 'w') as f:
            json.dump(d, f)

    def get_diagnostics(self):
        """Read the gdir's runtime diagnostics.

        Returns
        -------
        the diagnostics dict
        """
        # If not there, create an empty one
        if not self.has_file('diagnostics'):
            with open(self.get_filepath('diagnostics'), 'w') as f:
                json.dump(dict(), f)

        # Read and return
        with open(self.get_filepath('diagnostics'), 'r') as f:
            out = json.load(f)
        return out

    def _read_pickle(self, filename, use_compression=None, filesuffix=''):
        """Reads a pickle located in the directory.

        Parameters
        ----------
        filename : str
            file name (must be listed in cfg.BASENAME)
        use_compression : bool
            whether or not the file ws compressed. Default is to use
            cfg.PARAMS['use_compression'] for this (recommended)
        filesuffix : str
            append a suffix to the filename (useful for experiments).

        Returns
        -------
        An object read from the pickle
        """

        use_comp = (use_compression if use_compression is not None
                    else cfg.PARAMS['use_compression'])
        _open = gzip.open if use_comp else open
        fp = self.get_filepath(filename, filesuffix=filesuffix)
        with _open(fp, 'rb') as f:
            try:
                out = pickle.load(f)
            except ModuleNotFoundError as err:
                if err.name == "shapely.io":
                    err.msg = "You need shapely version 2.0 or higher for this to work."
                raise

        # Some new attrs to add to old pre-processed directories
        if filename == 'model_flowlines':
            if getattr(out[0], 'map_trafo', None) is None:
                try:
                    # This may fail for very old gdirs
                    grid = self.grid
                except InvalidWorkflowError:
                    return out

                # Add the trafo
                trafo = partial(grid.ij_to_crs, crs=salem.wgs84)
                for fl in out:
                    fl.map_trafo = trafo

        return out

    def get_store_filepath(self, filename: str, filesuffix: str = "") -> str:
        """Absolute path to a group of the npz data store.

        Each group of the store is one npz file at the top level of the
        glacier directory, named after the filename and its suffix, so
        that a group can be written or replaced without touching the rest
        of the store.

        Parameters
        ----------
        filename : str
            File name (must be listed in cfg.BASENAMES).
        filesuffix : str, optional
            Append a suffix to the filename (useful for experiments).

        Returns
        -------
        str
            The absolute path to the group's npz file.
        """
        return os.path.join(self.dir, f"{filename}{filesuffix or ''}.npz")

    def read_npz(self, filename: str, filesuffix: str = "", **kwargs) -> dict:
        """Reads an npz file located in the directory.

        Parameters
        ----------
        filename : str
            file name (must be listed in cfg.BASENAME)
        filesuffix : str
            append a suffix to the filename (useful for experiments).
        **kwargs
            Additional keyword arguments to pass to numpy.load().

        Returns
        -------
        An object read from the npz file
        """
        fp = self.get_store_filepath(filename, filesuffix=filesuffix)
        with np.load(fp, allow_pickle=False, **kwargs) as data:
            meta = json.loads(str(data["__meta__"]))
            arrays = {k: data[k] for k in data.files if k != "__meta__"}

        return transcoder.decode_npz(arrays, meta, filename)

    def read_store(
        self, filename: str, filesuffix: str = "", **kwargs
    ) -> dict | list:
        """Reads a data store located in the glacier directory.

        Supports npz and pickle. Each group of the npz store is one file
        in the glacier directory, named after the filename and its suffix.
        If the group is not found, falls back to reading a pickle file
        with the same name and suffix.

        Parameters
        ----------
        filename : str
            File name (must be listed in cfg.BASENAMES).
        filesuffix : str, optional
            Append a suffix to the filename (useful for experiments).
        **kwargs
            Additional keyword arguments to pass to ``read_npz()``.

        Returns
        -------
        list or dict
            The data read from the store, in the structures the older
            pickle files held.
        """

        try:
            return self.read_npz(
                filename=filename, filesuffix=filesuffix, **kwargs
            )
        except FileNotFoundError:  # fall back to pickle if npz not found
            fp = self.get_filepath(filename, filesuffix=filesuffix)
            if os.path.exists(fp):
                _warn_store_fallback()
            else:
                raise FileNotFoundError(f"No npz or pickle found for {fp}")

            return self._read_pickle(
                filename=filename, use_compression=None, filesuffix=filesuffix
            )

    def _write_pickle(self, var, filename, use_compression=None, filesuffix=''):
        """ Writes a variable to a pickle on disk.

        Parameters
        ----------
        var : object
            the variable to write to disk
        filename : str
            file name (must be listed in cfg.BASENAME)
        use_compression : bool
            whether or not the file is compressed. Default is to use
            cfg.PARAMS['use_compression'] for this (recommended)
        filesuffix : str
            append a suffix to the filename (useful for experiments).
        """

        filesuffix = filesuffix or ''  # avoid issues with None
        use_comp = (use_compression if use_compression is not None
                    else cfg.PARAMS['use_compression'])
        _open = gzip.open if use_comp else open
        fp = self.get_filepath(filename, filesuffix=filesuffix)

        # avoid serving stale data from the store if a user fell back to
        # using a pickle.
        store_fp = self.get_store_filepath(filename, filesuffix=filesuffix)
        if os.path.exists(store_fp):
            os.remove(store_fp)

        with _open(fp, "wb") as f:
            pickle.dump(var, f, protocol=4)

    def write_npz(
        self, var: object, filename: str, filesuffix: str = "", **kwargs
    ) -> None:
        """Writes a variable to an npz file on disk.

        Parameters
        ----------
        var : object
            The variable to write to disk
        filename : str
            File name (must be listed in cfg.BASENAME)
        filesuffix : str
            Append a suffix to the filename (useful for experiments).
        **kwargs
            Additional keyword arguments to pass to numpy.savez().
        """
        group = f"{filename}{filesuffix}"
        arrays, meta = transcoder.encode_npz(var, group)
        fp = self.get_store_filepath(filename, filesuffix=filesuffix)
        # Write beside the target and move it into place, so that an
        # interrupted write cannot leave a half-written group behind.
        tmp_fp = f"{fp}.tmp{os.getpid()}"
        try:
            with open(tmp_fp, "wb") as f:
                np.savez(
                    f,
                    **arrays,
                    __meta__=json.dumps(meta),
                    allow_pickle=False,
                    **kwargs,
                )
            os.replace(tmp_fp, fp)
        finally:
            if os.path.exists(tmp_fp):
                os.remove(tmp_fp)

    def write_store(
        self,
        data,
        filename: str = "",
        filesuffix: str = "",
        use_pickle: bool = False,
        **kwargs,
    ):
        """Writes data to disk.

        Parameters
        ----------
        data : object
            Data or variable to write to disk
        filename : str
            File name (must be listed in cfg.BASENAME)
        filesuffix : str
            Append a suffix to the filename (useful for experiments).
        use_pickle : bool, default False
            Whether to use pickle for storage. If False, attempts to
            write to npz, and falls back to pickle if this fails.
        **kwargs
            Additional keyword arguments to pass either to
            ``write_npz()`` or ``write_pickle()``.
        """

        filesuffix = filesuffix or ''
        if not use_pickle:
            try:
                self.write_npz(
                    var=data,
                    filename=filename,
                    filesuffix=filesuffix,
                    **kwargs,
                )
            except Exception as e:
                # Data that cannot be represented still belongs on disk,
                # so keep the pickle as a fallback.
                fp = self.get_store_filepath(filename, filesuffix=filesuffix)
                if os.path.exists(fp):
                    os.remove(fp)
                warnings.warn(
                    f"{e} Failed to write npz store, falling back to pickle.",
                    RuntimeWarning,
                )
                self._write_pickle(
                    var=data, filename=filename, filesuffix=filesuffix
                )
        else:
            self._write_pickle(
                var=data, filename=filename, filesuffix=filesuffix, **kwargs
            )

    def read_json(self, filename, filesuffix='', allow_empty=False):
        """Reads a JSON file located in the directory.

        Parameters
        ----------
        filename : str
            file name (must be listed in cfg.BASENAME)
        filesuffix : str
            append a suffix to the filename (useful for experiments).
        allow_empty : bool
            if True, does not raise an error if the file is not there.

        Returns
        -------
        A dictionary read from the JSON file
        """

        fp = self.get_filepath(filename, filesuffix=filesuffix)
        if allow_empty:
            try:
                with open(fp, 'r') as f:
                    out = json.load(f)
            except FileNotFoundError:
                out = {}
        else:
            with open(fp, 'r') as f:
                out = json.load(f)
        return out

    def write_json(self, var, filename, filesuffix=''):
        """ Writes a variable to a pickle on disk.

        Parameters
        ----------
        var : object
            the variable to write to JSON (must be a dictionary)
        filename : str
            file name (must be listed in cfg.BASENAME)
        filesuffix : str
            append a suffix to the filename (useful for experiments).
        """

        def np_convert(o):
            if isinstance(o, np.int64):
                return int(o)
            raise TypeError

        fp = self.get_filepath(filename, filesuffix=filesuffix)
        with open(fp, 'w') as f:
            json.dump(var, f, default=np_convert)

    def read_yml(self, filename, filesuffix='', allow_empty=False):
        """Reads a yml file located in the directory.

        Parameters
        ----------
        filename : str
            file name (must be listed in cfg.BASENAME)
        filesuffix : str
            append a suffix to the filename (useful for experiments).
        allow_empty : bool
            if True, does not raise an error if the file is not there.

        Returns
        -------
        A dictionary read from the yml file
        """

        fp = self.get_filepath(filename, filesuffix=filesuffix)
        if allow_empty:
            try:
                with open(fp, 'r') as f:
                    out = _yaml_safe_load(f)
            except FileNotFoundError:
                out = {}
        else:
            with open(fp, 'r') as f:
                out = _yaml_safe_load(f)
        return out

    def write_yml(self, var, filename, filesuffix=''):
        """ Writes a variable to a yml file on disk.

        Parameters
        ----------
        var : object
            the variable to write to yml (must be a dictionary)
        filename : str
            file name (must be listed in cfg.BASENAME)
        filesuffix : str
            append a suffix to the filename (useful for experiments).
        """

        fp = self.get_filepath(filename, filesuffix=filesuffix)
        _write_yaml_atomic(fp, var)

    def get_climate_info(self, filename='climate_historical',
                         input_filesuffix=''):
        """Convenience function to read attributes of the historical climate.

        Parameters
        ----------
        filename : str
            the filename of the climate file we want to get the info.
            Default is 'climate_historical'.
        input_filesuffix : str
            input_filesuffix of the climate_historical that should be used.
        """
        out = {}
        try:
            f = self.get_filepath(filename,
                                  filesuffix=input_filesuffix)
            with ncDataset(f) as nc:
                out['baseline_climate_source'] = nc.climate_source
                try:
                    out['baseline_yr_0'] = nc.yr_0
                except AttributeError:
                    # needed for back-compatibility before v1.6
                    out['baseline_yr_0'] = nc.hydro_yr_0
                try:
                    out['baseline_yr_1'] = nc.yr_1
                except AttributeError:
                    # needed for back-compatibility before v1.6
                    out['baseline_yr_1'] = nc.hydro_yr_1
                out['baseline_climate_ref_hgt'] = nc.ref_hgt
                out['baseline_climate_ref_pix_lon'] = nc.ref_pix_lon
                out['baseline_climate_ref_pix_lat'] = nc.ref_pix_lat
        except FileNotFoundError:
            pass

        return out

    def read_text(self, filename, filesuffix=''):
        """Reads a text file located in the directory.

        Parameters
        ----------
        filename : str
            file name (must be listed in cfg.BASENAME)
        filesuffix : str
            append a suffix to the filename (useful for experiments).

        Returns
        -------
        the text
        """

        fp = self.get_filepath(filename, filesuffix=filesuffix)
        with open(fp, 'r') as f:
            out = f.read()
        return out

    @staticmethod
    def _shapefile_exists(fp):
        """If a shapefile is there, in the format we are told to use."""
        # GeoParquet first, as in `_read_shapefile_from_path`
        if os.path.exists(fp.replace('.shp', '.parquet')):
            return True
        if cfg.PARAMS['use_tar_shapefiles']:
            fp = fp.replace('.shp', '.tar')
            if cfg.PARAMS['use_compression']:
                fp += '.gz'
        return os.path.exists(fp)

    @classmethod
    def _read_shapefile_from_path(cls, fp):
        if '.shp' not in fp:
            raise ValueError('File ending not that of a shapefile')

        # GeoParquet first; tar and shapefiles for older directories
        fp_parquet = fp.replace('.shp', '.parquet')
        if os.path.exists(fp_parquet):
            return gpd.read_parquet(fp_parquet)

        if cfg.PARAMS['use_tar_shapefiles']:
            fp = 'tar://' + fp.replace('.shp', '.tar')
            if cfg.PARAMS['use_compression']:
                fp += '.gz'

        shp = gpd.read_file(fp)

        # .properties file is created for compressed shapefiles. github: #904
        _properties = fp.replace('tar://', '') + '.properties'
        if os.path.isfile(_properties):
            # remove it, to keep GDir slim
            os.remove(_properties)

        return shp

    def read_shapefile(self, filename, filesuffix=''):
        """Reads a shapefile located in the directory.

        Parameters
        ----------
        filename : str
            file name (must be listed in cfg.BASENAME)
        filesuffix : str
            append a suffix to the filename (useful for experiments).

        Returns
        -------
        A geopandas.DataFrame
        """
        fp = self.get_filepath(filename, filesuffix=filesuffix)
        return self._read_shapefile_from_path(fp)

    def write_shapefile(self, var, filename, filesuffix=""):
        """Writes a variable to a shapefile on disk.

        Parameters
        ----------
        var : object
            the variable to write to shapefile (must be a geopandas.DataFrame)
        filename : str
            file name (must be listed in cfg.BASENAME)
        filesuffix : str
            append a suffix to the filename (useful for experiments).

        The file is written as GeoParquet. `use_tar_shapefiles` only affects
        the reading of older directories.
        """
        fp = self.get_filepath(filename, filesuffix=filesuffix)
        # index=False mimics shapefiles, which never stored the index
        var.to_parquet(
            fp.replace(".shp", ".parquet"),
            engine="pyarrow",
            compression="zstd",  # brotli is smaller but slower to write
            index=False,
        )

    def write_climate_file(self, time, prcp, temp,
                           ref_pix_hgt, ref_pix_lon, ref_pix_lat, *,
                           temp_std=None,
                           time_unit=None,
                           calendar=None,
                           source=None,
                           file_name='climate_historical',
                           filesuffix='',
                           daily=False):
        """Creates a netCDF4 file with climate data timeseries.

        Parameters
        ----------
        time : ndarray
            the time array, in a format understood by netCDF4
        prcp : ndarray
            the precipitation array (unit: 'kg m-2 month-1')
        temp : ndarray
            the temperature array (unit: 'degC')
        ref_pix_hgt : float
            the elevation of the dataset's reference altitude
            (for correction). In practice, it is the same altitude as the
            baseline climate.
        ref_pix_lon : float
            the location of the gridded data's grid point
        ref_pix_lat : float
            the location of the gridded data's grid point
        temp_std : ndarray, optional
            the daily standard deviation of temperature (useful for PyGEM)
        time_unit : str
            the reference time unit for your time array. This should be chosen
            depending on the length of your data. The default is to choose
            it ourselves based on the starting year.
        calendar : str
            If you use an exotic calendar (e.g. 'noleap')
        source : str
            the climate data source (required)
        file_name : str
            How to name the file
        filesuffix : str
            Apply a suffix to the file
        daily : bool, default False
            Temporal resolution of the data. If True, adjust variable
            long name in NetCDF file.
        """

        if isinstance(prcp, xr.DataArray):
            prcp = prcp.values
        if isinstance(temp, xr.DataArray):
            temp = temp.values
        if isinstance(temp_std, xr.DataArray):
            temp_std = temp_std.values
        # overwrite as default
        fpath = self.get_filepath(file_name, filesuffix=filesuffix)
        if os.path.exists(fpath):
            os.remove(fpath)

        if source is None:
            raise InvalidParamsError('`source` kwarg is required')

        zlib = cfg.PARAMS['compress_climate_netcdf']

        try:
            y0 = time[0].year
            y1 = time[-1].year
        except AttributeError:
            time = pd.DatetimeIndex(time)
            y0 = time[0].year
            y1 = time[-1].year

        if time_unit is None:
            # http://pandas.pydata.org/pandas-docs/stable/timeseries.html
            # #timestamp-limitations
            if y0 > 1800:
                time_unit = 'days since 1801-01-01 00:00:00'
            elif y0 >= 0:
                time_unit = ('days since {:04d}-01-01 '
                             '00:00:00'.format(time[0].year))
            else:
                raise InvalidParamsError('Time format not supported')

        with ncDataset(fpath, 'w', format='NETCDF4') as nc:
            nc.ref_hgt = ref_pix_hgt
            nc.ref_pix_lon = ref_pix_lon
            nc.ref_pix_lat = ref_pix_lat
            nc.ref_pix_dis = haversine(self.cenlon, self.cenlat,
                                       ref_pix_lon, ref_pix_lat)
            nc.climate_source = source

            nc.yr_0 = y0
            nc.yr_1 = y1

            nc.createDimension('time', None)

            nc.author = 'OGGM'
            nc.author_info = 'Open Global Glacier Model'

            timev = nc.createVariable('time', 'i4', ('time',))

            tatts = {'units': time_unit}
            if calendar is None:
                calendar = 'standard'

            tatts['calendar'] = calendar
            try:
                numdate = netCDF4.date2num([t for t in time], time_unit,
                                           calendar=calendar)
            except TypeError:
                # numpy's broken datetime only works for us precision
                time = time.astype('M8[us]').astype(datetime.datetime)
                numdate = netCDF4.date2num(time, time_unit, calendar=calendar)

            timev.setncatts(tatts)
            timev[:] = numdate

            v = nc.createVariable('prcp', 'f4', ('time',), zlib=zlib)
            v.units = "kg m-2"

            if not daily:
                resolution = "monthly"
            else:
                resolution = "daily"
                if not len(prcp) > (nc.yr_1 - nc.yr_0 + 1) * 28 * 12:
                    raise ValueError(
                        f"Data is not in daily resolution: {len(prcp)}"
                    )
                elif not (prcp.max() > 1):
                    raise_oob_error(
                        prcp, "Precipitation", "Check units are in kg m-2."
                    )
            v.long_name = f"total {resolution} precipitation amount"

            v[:] = prcp

            v = nc.createVariable('temp', 'f4', ('time',), zlib=zlib)
            v.units = 'degC'
            v.long_name = f'2m {resolution} temperature at height ref_hgt'
            v[:] = temp

            if temp_std is not None:
                v = nc.createVariable('temp_std', 'f4', ('time',), zlib=zlib)
                v.units = 'degC'
                v.long_name = 'standard deviation of daily temperatures'
                v[:] = temp_std
                if daily and not np.all(v[:].data < 1e5):
                    raise_oob_error(
                        temp_std,
                        "Temperature STD",
                        "Ensure there are no fill values.",
                    )

    def get_inversion_flowline_hw(self):
        """ Shortcut function to read the heights and widths of the glacier.

        Parameters
        ----------

        Returns
        -------
        (height, widths) in units of m
        """

        h = np.array([])
        w = np.array([])
        fls = self.read_store('inversion_flowlines')
        for fl in fls:
            w = np.append(w, fl.widths)
            h = np.append(h, fl.surface_h)
        return h, w * self.grid.dx

    def set_ref_mb_data(self, mb_df=None):
        """Adds reference mass balance data to this glacier.

        The format should be a dataframe with the years as index and
        'ANNUAL_BALANCE' as values in mm yr-1.
        """

        if self.is_tidewater:
            log.warning('You are trying to set MB data on a tidewater glacier!'
                        ' These data will be ignored by the MB model '
                        'calibration routine.')

        if mb_df is None:

            flink, mbdatadir = get_wgms_files()
            c = 'RGI{}0_ID'.format(self.rgi_version[0])
            wid = flink.loc[flink[c] == self.rgi_id]
            if len(wid) == 0:
                raise RuntimeError('Not a reference glacier!')
            wid = wid.WGMS_ID.values[0]

            # file
            reff = os.path.join(mbdatadir,
                                'mbdata_WGMS-{:05d}.csv'.format(wid))
            # list of years
            mb_df = pd.read_csv(reff).set_index('YEAR')

        # Quality checks
        if 'ANNUAL_BALANCE' not in mb_df:
            raise InvalidParamsError('Need an "ANNUAL_BALANCE" column in the '
                                     'dataframe.')
        mb_df.index.name = 'YEAR'
        self._mbdf = mb_df

    def get_ref_mb_data(self, y0=None, y1=None, input_filesuffix=''):
        """Get the reference mb data from WGMS (for some glaciers only!).

        Raises an Error if it isn't a reference glacier at all.

        Parameters
        ----------
        y0 : int
            first year of the period to return. Default: the first year of
            the baseline climate data
        y1 : int
            last year of the period to return. Default: the last year of
            the baseline climate data
        input_filesuffix : str
            input_filesuffix of the climate_historical that should be used
            if y0 and y1 are not given. The default is to take the
            climate_historical without input_filesuffix
        """

        if self._mbdf is None:
            self.set_ref_mb_data()

        # logic for period. The deprecated parameter is still used if the
        # user has set it (to be removed in OGGM v1.8)
        t0, t1 = cfg.deprecated_param('ref_mb_valid_window') or (0, 0)
        if t0 > 0 and y0 is None:
            y0 = t0
        if t1 > 0 and y1 is None:
            y1 = t1

        if y0 is None or y1 is None:
            ci = self.get_climate_info(input_filesuffix=input_filesuffix)
            if 'baseline_yr_0' not in ci:
                raise InvalidWorkflowError('Please process some climate data '
                                           'before call')
            y0 = ci['baseline_yr_0'] if y0 is None else y0
            y1 = ci['baseline_yr_1'] if y1 is None else y1

        if len(self._mbdf) > 1:
            out = self._mbdf.loc[y0:y1]
        else:
            # Some files are just empty
            out = self._mbdf
        return out.dropna(subset=['ANNUAL_BALANCE'])

    def get_ref_mb_profile(self, input_filesuffix='', constant_dh=False, obs_ratio_needed=0):
        """Get the reference mb profile data from WGMS (if available!).

        Returns None if this glacier has no profile and an Error if it isn't
        a reference glacier at all.

        Parameters
        ----------
        input_filesuffix : str
            input_filesuffix of the climate_historical that should be used. The
            default is to take the climate_historical without input_filesuffix
        constant_dh : boolean
            If set to True, it outputs the MB profiles with a constant step size
            of dh=50m by using interpolation. This can be useful for comparisons
            between years. Default is False which gives the raw
            elevation-dependent point MB
        obs_ratio_needed : float
            necessary relative amount of observations per elevation band in order
            to be included in the MB profile (0<=obs_ratio_needed<=1).
            If obs_ratio_needed set to 0, the output shows all elevation-band
            observations (default is 0).
            When estimating mean MB profiles, it is advisable to set obs_ratio_needed
            to 0.6. E.g. if there are in total 5 years of measurements only those elevation
            bands with at least 3 years of measurements are used. If obs_ratio_needed is not
            0, constant_dh has to be set to True.
        """

        if obs_ratio_needed != 0 and constant_dh is False:
            raise InvalidParamsError('If a filter is applied, you have to set'
                                     ' constant_dh to True')
        if obs_ratio_needed < 0 or obs_ratio_needed > 1:
            raise InvalidParamsError('obs_ratio_needed is the ratio of necessary relative amount'
                                     'of observations per elevation band. It has to be between'
                                     '0 and 1!')

        if self._mbprofdf is None and not constant_dh:
            flink, mbdatadir = get_wgms_files()
            c = 'RGI{}0_ID'.format(self.rgi_version[0])
            wid = flink.loc[flink[c] == self.rgi_id]
            if len(wid) == 0:
                raise RuntimeError('Not a reference glacier!')
            wid = wid.WGMS_ID.values[0]

            # file
            mbdatadir = os.path.join(os.path.dirname(mbdatadir), 'mb_profiles')
            reff = os.path.join(mbdatadir,
                                'profile_WGMS-{:05d}.csv'.format(wid))
            if not os.path.exists(reff):
                return None
            # list of years
            self._mbprofdf = pd.read_csv(reff, index_col=0)

        if self._mbprofdf_cte_dh is None and constant_dh:
            flink, mbdatadir = get_wgms_files()
            c = 'RGI{}0_ID'.format(self.rgi_version[0])
            wid = flink.loc[flink[c] == self.rgi_id]
            if len(wid) == 0:
                raise RuntimeError('Not a reference glacier!')
            wid = wid.WGMS_ID.values[0]

            # file
            mbdatadir = os.path.join(os.path.dirname(mbdatadir), 'mb_profiles_constant_dh')
            reff = os.path.join(mbdatadir,
                                'profile_constant_dh_WGMS-{:05d}.csv'.format(wid))
            if not os.path.exists(reff):
                return None
            # list of years
            self._mbprofdf_cte_dh = pd.read_csv(reff, index_col=0)

        ci = self.get_climate_info(input_filesuffix=input_filesuffix)
        if 'baseline_yr_0' not in ci:
            raise RuntimeError('Please process some climate data before call')
        y0 = ci['baseline_yr_0']
        y1 = ci['baseline_yr_1']
        if not constant_dh:
            if len(self._mbprofdf) > 1:
                out = self._mbprofdf.loc[y0:y1]
            else:
                # Some files are just empty
                out = self._mbprofdf
        else:
            if len(self._mbprofdf_cte_dh) > 1:
                out = self._mbprofdf_cte_dh.loc[y0:y1]
                if obs_ratio_needed != 0:
                    # amount of years with any observation
                    n_obs = len(out.index)
                    # amount of years with observations for each elevation band
                    n_obs_h = out.describe().loc['count']
                    # relative amount of observations per elevation band
                    rel_obs_h = n_obs_h / n_obs
                    # select only those elevation bands with a specific ratio
                    # of years with available measurements
                    out = out[rel_obs_h[rel_obs_h >= obs_ratio_needed].index]

            else:
                # Some files are just empty
                out = self._mbprofdf_cte_dh
        out.columns = [float(c) for c in out.columns]
        return out.dropna(axis=1, how='all').dropna(axis=0, how='all')

    def get_ref_length_data(self):
        """Get the glacier length data from P. Leclercq's data base.

         https://folk.uio.no/paulwl/data.php

         For some glaciers only!
         """

        df = pd.read_csv(get_demo_file('rgi_leclercq_links_2014_RGIV6.csv'))
        df = df.loc[df.RGI_ID == self.rgi_id]
        if len(df) == 0:
            raise RuntimeError('No length data found for this glacier!')
        ide = df.LID.values[0]

        f = get_demo_file('Glacier_Lengths_Leclercq.nc')
        with xr.open_dataset(f) as dsg:
            # The database is not sorted by ID. Don't ask me...
            grp_id = np.argwhere(dsg['index'].values == ide)[0][0] + 1
        with xr.open_dataset(f, group=str(grp_id)) as ds:
            df = ds.to_dataframe()
            df.name = ds.glacier_name
        return df

    def log(self, task_name, *, err=None, task_time=None):
        """Logs a message to the glacier directory.

        It is usually called by the :py:class:`entity_task` decorator, normally
        you shouldn't take care about that.

        Parameters
        ----------
        func : a function
            the function which wants to log
        err : Exception
            the exception which has been raised by func (if no exception was
            raised, a success is logged)
        time : float
            the time (in seconds) that the task needed to run
        """

        # a line per function call
        nowsrt = datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')
        line = nowsrt + ';' + task_name + ';'

        if task_time is not None:
            line += 'time:{};'.format(task_time)

        if err is None:
            line += 'SUCCESS'
        else:
            line += err.__class__.__name__ + ': {}'.format(err)\

        line = line.replace('\n', ' ')

        count = 0
        while count < 5:
            try:
                with open(self.logfile, 'a') as logfile:
                    logfile.write(line + '\n')
                break
            except FileNotFoundError:
                # I really don't know when this error happens
                # In this case sleep and try again
                time.sleep(0.05)
                count += 1

        if count == 5:
            log.warning('Could not write to logfile: ' + line)

    def get_task_status(self, task_name):
        """Opens this directory's log file to check for a task's outcome.

        Parameters
        ----------
        task_name : str
            the name of the task which has to be tested for

        Returns
        -------
        The last message for this task (SUCCESS if was successful),
        None if the task was not run yet
        """

        if not os.path.isfile(self.logfile):
            return None

        with open(self.logfile) as logfile:
            lines = logfile.readlines()

        lines = [l.replace('\n', '') for l in lines
                 if ';' in l and (task_name == l.split(';')[1])]
        if lines:
            # keep only the last log
            return lines[-1].split(';')[-1]
        else:
            return None

    def get_task_time(self, task_name):
        """Opens this directory's log file to check for a task's run time.

        Parameters
        ----------
        task_name : str
            the name of the task which has to be tested for

        Returns
        -------
        The timing that the last call of this task needed.
        None if the task was not run yet, or if it errored
        """

        if not os.path.isfile(self.logfile):
            return None

        with open(self.logfile) as logfile:
            lines = logfile.readlines()

        lines = [l.replace('\n', '') for l in lines
                 if task_name == l.split(';')[1]]
        if lines:
            line = lines[-1]
            # Last log is message
            if 'ERROR' in line.split(';')[-1] or 'time:' not in line:
                return None
            # Get the time
            return float(line.split('time:')[-1].split(';')[0])
        else:
            return None

    def get_error_log(self):
        """Reads the directory's log file to find the invalid task (if any).

        Returns
        -------
        The first error message in this log, None if all good
        """

        if not os.path.isfile(self.logfile):
            return None

        with open(self.logfile) as logfile:
            lines = logfile.readlines()

        for l in lines:
            if 'SUCCESS' in l:
                continue
            return l.replace('\n', '')

        # OK all good
        return None

    @property
    def settings_filesuffix(self):
        return self._settings_filesuffix

    @settings_filesuffix.setter
    def settings_filesuffix(self, value):
        self._settings_filesuffix = value
        self.settings = self._get_settings_class(filesuffix=value)

    def _get_settings_class(self, filesuffix, **kwargs):
        return ModelSettings(
            self, filesuffix=filesuffix, always_reload_data=False, **kwargs)

    def _create_new_settings_or_observations(self, name, filesuffix, data=None,
                                             ignore_existing=False,
                                             overwrite=False, **kwargs):
        """Create a new settings.yml or observations.yml file with content.

        Parameters
        ----------
        name : str
            Whether to create a 'settings' or 'observations' file.
        filesuffix : str
            The filesuffix identifying the settings or observations file.
        data : dict, optional
            The data to write into the file.
        ignore_existing : bool
            If False (default), raises an error if the file already exists.
            If True, adds the new data to the existing file (see also
            ``overwrite``).
        overwrite : bool
            If False (default), raises an error if any key in ``data`` is
            already present in the file. If True, existing values are
            overwritten silently.
        **kwargs
            Passed to the underlying settings or observations class (e.g.
            ``parent_filesuffix`` for settings files).

        Returns
        -------
        None
        """
        path = Path(self.get_filepath(name,
                                      filesuffix=filesuffix))

        if path.exists() and not ignore_existing:
            raise ValueError(f"{name}{filesuffix}.yml already "
                             f"exists. You can ignore by using "
                             f"ignore_existing=True.")

        if data is None:
            data = {}

        # this will create a new file if it does not exist
        if name == 'settings':
            existed = path.exists()
            try:
                self._get_settings_class(filesuffix=filesuffix, **kwargs)
                self.write_to_settings(data, filesuffix=filesuffix,
                                       overwrite=overwrite)
            except BaseException:
                # Do not leave a new file without its data behind. A file
                # with data is left alone: another process created the
                # same file at the same time (`ignore_existing=True`) and
                # filled it
                if not existed and path.exists():
                    _remove_settings_file_without_data(path)
                raise
        elif name == 'observations':
            self._get_observations_class(filesuffix=filesuffix,
                                         **kwargs)
            self.write_to_observations(data, filesuffix=filesuffix,
                                       overwrite=overwrite)
        else:
            raise NotImplementedError()

        return None

    def _read_settings_and_observations(self, name, filesuffix, keys,
                                        **kwargs):
        """Read variables from a settings.yml or observations.yml file.

        Parameters
        ----------
        name : str
            Whether to read from 'settings' or 'observations'.
        filesuffix : str
            The filesuffix identifying the settings or observations file.
        keys : str or list or None
            The parameter name(s) to return. If None, all stored parameters
            are returned.
        **kwargs
            Passed to the underlying settings or observations class.

        Returns
        -------
        dict
            A dictionary containing the requested parameters and the
            ``filesuffix`` of the file they were read from.
        """
        out = {f"filesuffix": filesuffix}

        if keys is None:
            if name == 'settings':
                keys = self.get_stored_settings(filesuffix=filesuffix)
            elif name == 'observations':
                keys = self.get_stored_observations(
                    filesuffix=filesuffix)
            else:
                raise NotImplementedError()

        if not isinstance(keys, list):
            keys = [keys]

        if name == 'settings':
            data = self._get_settings_class(
                filesuffix=filesuffix, **kwargs)
        elif name == 'observations':
            data = self._get_observations_class(
                filesuffix=filesuffix, **kwargs)

        for v in keys:
            out[v] = data[v]

        return out

    def _write_to_settings_and_observations(self, name, filesuffix, data,
                                            overwrite=False, **kwargs):
        """Write variables to a settings.yml or observations.yml file.

        Parameters
        ----------
        name : str
            Whether to write to 'settings' or 'observations'.
        filesuffix : str
            The filesuffix identifying the file. The file is created if it
            does not exist yet.
        data : dict
            The data to write.
        overwrite : bool
            If False (default), raises an error if any key in ``data`` is
            already present in the file. If True, existing values are
            overwritten silently.
        **kwargs
            Passed to the underlying settings or observations class.

        Returns
        -------
        None
        """
        if name == 'settings':
            yml_file_handler = self._get_settings_class(
                filesuffix=filesuffix, **kwargs)
        elif name == 'observations':
            yml_file_handler = self._get_observations_class(
                filesuffix=filesuffix, **kwargs)
        else:
            raise NotImplementedError()

        # one write for all keys. The check for existing keys is done under
        # the lock of the file, and nothing is written if it fails
        yml_file_handler.update(data, overwrite=overwrite)

        return None

    def _get_stored_settings_and_observations(self, name, filesuffix):
        return list(self.read_yml(name, filesuffix=filesuffix,
                                  allow_empty=True).keys())

    def create_new_settings(self, filesuffix, data=None,
                            parent_filesuffix=None, ignore_existing=False,
                            overwrite=False, **kwargs):
        """Create a new settings file (settings<filesuffix>.yml).

        A settings file with a suffix holds the parameters of an experiment
        in the same glacier directory. All parameters which are not in the
        file are read from its parent. Among the build parameters
        (``cfg.BUILD_PARAMS``), only the ones of
        ``cfg.BUILD_PARAMS_SETTINGS`` can be set in such a file.

        Parameters
        ----------
        filesuffix : str
            Identifier for the new settings file. Use an empty string for the
            default ``settings.yml``.
        data : dict, optional
            Parameters to store in the new file.
        parent_filesuffix : str, optional
            The filesuffix of the settings file to use as a fallback when a
            parameter is not found in this file. Defaults to ``''``, the
            settings file without suffix (``settings.yml``), which itself
            falls back to ``cfg.PARAMS``. Another settings file with a
            suffix is possible as well.
        ignore_existing : bool
            If False (default), raises an error if the file already exists.
            If True, adds ``data`` to the existing file.
        overwrite : bool
            If False (default), raises an error if any key in ``data`` is
            already present in the file. If True, existing values are
            overwritten silently.
        """
        return self._create_new_settings_or_observations(
            name='settings', filesuffix=filesuffix, data=data,
            ignore_existing=ignore_existing, overwrite=overwrite,
            parent_filesuffix=parent_filesuffix, **kwargs)

    def read_settings(self, keys=None, filesuffix='', **kwargs):
        """Read parameters from a settings file.

        Follows the parent chain defined by ``parent_filesuffix`` until the
        requested parameter is found, falling back to ``cfg.PARAMS`` if
        needed.

        Parameters
        ----------
        keys : str or list, optional
            The parameter name(s) to retrieve. If None, all stored parameters
            are returned.
        filesuffix : str
            The filesuffix identifying the settings file to read from.
            Defaults to the default ``settings.yml`` (empty string).

        Returns
        -------
        dict
            A dictionary containing the requested parameters and the
            ``filesuffix`` of the file they were read from.
        """
        return self._read_settings_and_observations(
            name='settings', filesuffix=filesuffix, keys=keys,
            **kwargs)

    def write_to_settings(self, data, filesuffix='', overwrite=False,
                          **kwargs):
        """Write parameters to a settings file.

        The build parameters (``cfg.BUILD_PARAMS``) are recorded by OGGM in
        ``settings.yml`` and cannot be written to it. A settings file with
        a suffix accepts the ones of ``cfg.BUILD_PARAMS_SETTINGS``, and then
        uses its own value (see ``oggm.utils.ModelSettings``).

        Parameters
        ----------
        data : dict
            The parameters to write.
        filesuffix : str
            The filesuffix identifying the settings file to write to.
            The file is created if it does not exist yet.
        overwrite : bool
            If False (default), raises an error if any key in ``data`` is
            already present in the file. If True, existing values are
            overwritten silently.
        """
        return self._write_to_settings_and_observations(
            name='settings', filesuffix=filesuffix, data=data,
            overwrite=overwrite, **kwargs)

    def get_stored_settings(self, filesuffix=''):
        return self._get_stored_settings_and_observations(
            name='settings', filesuffix=filesuffix)

    @property
    def observations_filesuffix(self):
        return self._observations_filesuffix

    @observations_filesuffix.setter
    def observations_filesuffix(self, value):
        self._observations_filesuffix = value
        self.observations = self._get_observations_class(filesuffix=value)

    def _get_observations_class(self, filesuffix, **kwargs):
        return Observations(self, filesuffix=filesuffix, **kwargs)

    def create_new_observations(self, filesuffix, data=None,
                                ignore_existing=False, overwrite=False,
                                **kwargs):
        """Create a new observations file (observations<filesuffix>.yml).

        Parameters
        ----------
        filesuffix : str
            Identifier for the new observations file. Use an empty string for
            the default ``observations.yml``.
        data : dict, optional
            Observations to store in the new file. Each entry should follow
            the standard structure with at least a ``'value'`` key and a
            ``'year'`` or ``'period'`` key.
        ignore_existing : bool
            If False (default), raises an error if the file already exists.
            If True, adds ``data`` to the existing file.
        overwrite : bool
            If False (default), raises an error if any key in ``data`` is
            already present in the file. If True, existing values are
            overwritten silently.
        """
        self._create_new_settings_or_observations(
            name='observations', filesuffix=filesuffix, data=data,
            ignore_existing=ignore_existing, overwrite=overwrite, **kwargs)

    def read_observations(self, keys=None, filesuffix='',
                          **kwargs):
        """Read observations from an observations file.

        Parameters
        ----------
        keys : str or list, optional
            The observation name(s) to retrieve. If None, all stored
            observations are returned.
        filesuffix : str
            The filesuffix identifying the observations file to read from.
            Defaults to the default ``observations.yml`` (empty string).

        Returns
        -------
        dict
            A dictionary containing the requested observations and the
            ``filesuffix`` of the file they were read from.
        """
        return self._read_settings_and_observations(
            name='observations', filesuffix=filesuffix, keys=keys,
            **kwargs)

    def write_to_observations(self, data, filesuffix='',
                              overwrite=False, **kwargs):
        """Write observations to an observations file.

        Parameters
        ----------
        data : dict
            The observations to write. Each entry should follow the standard
            structure with at least a ``'value'`` key and a ``'year'`` or
            ``'period'`` key.
        filesuffix : str
            The filesuffix identifying the observations file to write to.
            The file is created if it does not exist yet.
        overwrite : bool
            If False (default), raises an error if any key in ``data`` is
            already present in the file. If True, existing values are
            overwritten silently.
        """
        return self._write_to_settings_and_observations(
            name='observations', filesuffix=filesuffix, data=data,
            overwrite=overwrite, **kwargs)

    def get_stored_observations(self, filesuffix=''):
        return self._get_stored_settings_and_observations(
            name='observations', filesuffix=filesuffix)


@entity_task(log)
def copy_to_basedir(gdir, base_dir=None, setup='run'):
    """Copies the glacier directories and their content to a new location.

    This utility function allows to select certain files only, thus
    saving time at copy.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory to copy
    base_dir : str
        path to the new base directory (should end with "per_glacier"
        most of the time)
    setup : str
        set up you want the copied directory to be useful for. Currently
        supported are 'all' (copy the entire directory), 'inversion'
        (copy the necessary files for the inversion AND the run)
        , 'run' (copy the necessary files for a dynamical run) or 'run/spinup'
        (copy the necessary files and all already conducted model runs, e.g.
        from a dynamic spinup).

    Returns
    -------
    New glacier directories from the copied folders
    """
    base_dir = os.path.abspath(base_dir)
    new_dir = os.path.join(base_dir, gdir.rgi_id[:-6],
                           gdir.rgi_id[:-3], gdir.rgi_id)
    if setup == 'run':
        paths = ['model_flowlines', 'inversion_params', 'outlines',
                 'settings', 'climate_historical', 'glacier_grid',
                 'gcm_data', 'diagnostics', 'log']
        paths = ('*' + p + '*' for p in paths)
        # One npz per store group, each named after its BASENAME, so the
        # patterns select the store's files along with the rest.
        shutil.copytree(gdir.dir, new_dir,
                        ignore=include_patterns(*paths))
    elif setup == 'inversion':
        paths = ['inversion_params', 'downstream_line', 'outlines',
                 'inversion_flowlines', 'glacier_grid', 'diagnostics',
                 'settings', 'climate_historical', 'gridded_data',
                 'gcm_data', 'log']
        paths = ('*' + p + '*' for p in paths)
        shutil.copytree(gdir.dir, new_dir,
                        ignore=include_patterns(*paths))
    elif setup == 'run/spinup':
        paths = ['model_flowlines', 'inversion_params', 'outlines',
                 'settings', 'climate_historical', 'glacier_grid',
                 'gcm_data', 'diagnostics', 'log', 'model_run',
                 'model_diagnostics', 'model_geometry', 'mb_model_state']
        paths = ('*' + p + '*' for p in paths)
        shutil.copytree(gdir.dir, new_dir,
                        ignore=include_patterns(*paths))
    elif setup == 'all':
        shutil.copytree(gdir.dir, new_dir)
    else:
        raise ValueError('setup not understood: {}'.format(setup))
    return GlacierDirectory(gdir.rgi_id, base_dir=base_dir)


def initialize_merged_gdir(main, tribs=[], glcdf=None,
                           filename='climate_historical',
                           input_filesuffix='',
                           dem_source=None):
    """Creates a new GlacierDirectory if tributaries are merged to a glacier

    This function should be called after centerlines.intersect_downstream_lines
    and before flowline.merge_tributary_flowlines.
    It will create a new GlacierDirectory, with a suitable DEM and reproject
    the flowlines of the main glacier.

    Parameters
    ----------
    main : oggm.GlacierDirectory
        the main glacier
    tribs : list or dictionary containing oggm.GlacierDirectories
        true tributary glaciers to the main glacier
    glcdf: geopandas.GeoDataFrame
        which contains the main glacier, will be downloaded if None
    filename: str
        Baseline climate file
    input_filesuffix: str
        Filesuffix to the climate file
    dem_source: str
        the DEM source to use
    Returns
    -------
    merged : oggm.GlacierDirectory
        the new GDir
    """
    from oggm.core.gis import define_glacier_region, merged_glacier_masks

    # If its a dict, select the relevant ones
    if isinstance(tribs, dict):
        tribs = tribs[main.rgi_id]
    # make sure tributaries are iterable
    tribs = tolist(tribs)

    # read flowlines of the Main glacier
    mfls = main.read_store('model_flowlines')

    # ------------------------------
    # 0. create the new GlacierDirectory from main glaciers GeoDataFrame
    # Should be passed along, if not download it
    if glcdf is None:
        glcdf = get_rgi_glacier_entities(
            [main.rgi_id], version=prepro_rgi_version_from_id(main.rgi_id))
    # Get index location of the specific glacier
    idx = glcdf.loc[glcdf.RGIId == main.rgi_id].index
    maindf = glcdf.loc[idx].copy()

    # add tributary geometries to maindf
    merged_geometry = maindf.loc[idx, 'geometry'].iloc[0].buffer(0)
    for trib in tribs:
        geom = trib.read_store('geometries')['polygon_hr']
        geom = salem.transform_geometry(geom, crs=trib.grid)
        merged_geometry = merged_geometry.union(geom).buffer(0)

    # to get the center point, maximal extensions for DEM and single Polygon:
    new_geometry = merged_geometry.convex_hull
    maindf.loc[idx, 'geometry'] = new_geometry

    # make some adjustments to the rgi dataframe
    # 1. calculate central point of new glacier
    #    reproject twice to avoid Warning, first to flat projection
    flat_centroid = salem.transform_geometry(new_geometry,
                                             to_crs=main.grid).centroid
    #    second reprojection of centroid to wgms
    new_centroid = salem.transform_geometry(flat_centroid, crs=main.grid)
    maindf.loc[idx, 'CenLon'] = new_centroid.x
    maindf.loc[idx, 'CenLat'] = new_centroid.y
    # 2. update names
    maindf.loc[idx, 'RGIId'] += '_merged'
    if maindf.loc[idx, 'Name'].iloc[0] is None:
        maindf.loc[idx, 'Name'] = main.name + ' (merged)'
    else:
        maindf.loc[idx, 'Name'] += ' (merged)'

    # finally create new Glacier Directory
    # 1. set dx spacing to the one used for the flowlines
    dx_method = cfg.PARAMS['grid_dx_method']
    dx_spacing = cfg.PARAMS['fixed_dx']
    cfg.PARAMS['grid_dx_method'] = 'fixed'
    cfg.PARAMS['fixed_dx'] = mfls[-1].map_dx
    # (the merged glacier has no intersects)
    merged = GlacierDirectory(maindf.loc[idx].iloc[0],
                              intersects=gpd.GeoDataFrame())

    # run define_glacier_region to get a fitting DEM and proper grid
    define_glacier_region(merged, entity=maindf.loc[idx].iloc[0],
                          source=dem_source)

    # write gridded data and geometries for visualization
    merged_glacier_masks(merged, merged_geometry)

    # reset dx method
    cfg.PARAMS['grid_dx_method'] = dx_method
    cfg.PARAMS['fixed_dx'] = dx_spacing

    # copy main climate file, climate info and calib to new gdir
    climfilename = filename + '_' + main.rgi_id + input_filesuffix + '.nc'
    climfile = os.path.join(merged.dir, climfilename)
    shutil.copyfile(main.get_filepath(filename, filesuffix=input_filesuffix),
                    climfile)
    _mufile = os.path.basename(merged.get_filepath('mb_calib')).split('.')
    mufile = _mufile[0] + '_' + main.rgi_id + '.' + _mufile[1]
    shutil.copyfile(main.get_filepath('mb_calib'),
                    os.path.join(merged.dir, mufile))

    # reproject the flowlines to the new grid
    for nr, fl in reversed(list(enumerate(mfls))):

        # 1. Step: Change projection to the main glaciers grid
        _line = salem.transform_geometry(fl.line,
                                         crs=main.grid, to_crs=merged.grid)
        # 2. set new line
        fl.set_line(_line)

        # 3. set flow to attributes
        if fl.flows_to is not None:
            fl.set_flows_to(fl.flows_to)
        # remove inflow points, will be set by other flowlines if need be
        fl.inflow_points = []

        # 5. set grid size attributes
        dx = [shpg.Point(fl.line.coords[i]).distance(
            shpg.Point(fl.line.coords[i+1]))
            for i, pt in enumerate(fl.line.coords[:-1])]  # get distance
        # and check if equally spaced
        if not np.allclose(dx, np.mean(dx), atol=1e-2):
            raise RuntimeError('Flowline is not evenly spaced.')
        # dx might very slightly change, but should not
        fl.dx = np.mean(dx).round(2)
        # map_dx should stay exactly the same
        # fl.map_dx = mfls[-1].map_dx
        fl.dx_meter = fl.map_dx * fl.dx

        # replace flowline within the list
        mfls[nr] = fl

    # Write the reprojecflowlines
    merged.write_store(mfls, 'model_flowlines')

    return merged


# Readers compare the major part only: a minor bump stays readable, a major
# bump raises in `_finalize_merged_dir`. Major 2 is for the directories
# shipped as zip bundles, with the outlines as GeoParquet (which an older
# OGGM can't read). Major 1 is for the tar bundles, with the outlines as
# tarred shapefiles; "1.1" added `grid_id` and the add-ons.
_MANIFEST_SCHEMA = "2.0"
_MANIFEST_KINDS = ("delta", "standalone", "addon")


def manifest_id(manifest: dict) -> str:
    """Content id of one artefact, chained to its parent's id.

    Hashes the content fields only, so two identical builds share an id
    whatever their ``created`` time or ``oggm_version``. The parent's
    ``base_url`` is left out, so a mirror serves the same id.

    .. caution::
        Regenerating a parent changes the id recorded by every child
        built upon it.

    Parameters
    ----------
    manifest : dict
        A level manifest, as written by :func:`write_level_manifest`.

    Returns
    -------
    str
        A sha256 hex digest.
    """
    fields = ("rgi_id", "label", "border", "rgi_version", "files")
    key = {k: manifest[k] for k in fields}
    key["parent"] = (manifest.get("parent") or {}).get("id")
    if "grid_id" in manifest:  # only when known, so older ids stay put
        key["grid_id"] = manifest["grid_id"]
    blob = json.dumps(key, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def _schema_major(manifest: dict) -> int:
    """The major part of a manifest's ``schema_version``."""
    return int(str(manifest.get("schema_version", 1)).split(".")[0])


def grid_id(grid) -> str:
    """Content id of a glacier grid, used to match add-ons to a gdir.

    Hashes the grid's parameters rather than the bytes of
    ``glacier_grid.json``, so a change in how the file is formatted does
    not change the id.

    .. caution::
        The projection is hashed as its proj string. If the string
        written for the same projection changes, the id changes.

    Parameters
    ----------
    grid : salem.Grid
        The glacier grid, e.g. ``gdir.grid``.

    Returns
    -------
    str
        A sha256 hex digest.
    """
    blob = json.dumps(grid.to_dict(), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


# netCDF "patches": a subset of the variables of a gridded file, which is
# applied by adding (or replacing) these variables in the target file. They
# carry the gridded data of the level deltas and of the add-ons, so that
# neither has to ship the whole of gridded_data.nc again.


# The netCDF files which the level deltas diff variable by variable: a level
# adding one variable ships only that variable, in a patch file
_PATCHED_NC = ("gridded_data.nc",)


def _nc_patch_name(name: str, label: str) -> str:
    """The patch file of a level, e.g. ``gridded_data.L2.patch.nc``."""
    return f"{name[:-3]}.{label}.patch.nc"


def _nc_attrs(obj) -> dict:
    """The netCDF attributes of a dataset or a variable, as a dict."""
    return {k: obj.getncattr(k) for k in obj.ncattrs()}


def _jsonable(value):
    """A netCDF attribute value, as something json can write."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _nc_meta_digest(meta: dict) -> str:
    """sha256 hex digest of a (json serialisable) dict of metadata."""
    blob = json.dumps(meta, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def _nc_var_digests(fp: str) -> dict:
    """Content digests of each variable of a netCDF file.

    A variable's digest covers its dimensions, dtype, attributes and raw
    data, so it does not depend on how the file was written (engine,
    compression, order of the variables). This tells which variables a
    processing level changed, while the bytes of the file change as soon
    as one variable is added.

    Parameters
    ----------
    fp : str
        Path to the netCDF file.

    Returns
    -------
    dict
        Mapping of variable name to sha256 hex digest, plus ``"@attrs"``
        for the global attributes and ``"@dims"`` for the grid: the
        dimension sizes and the coordinate variables (e.g. ``x``, ``y``),
        which are not listed on their own.
    """

    def var_digest(var):
        h = hashlib.sha256()
        h.update(_nc_meta_digest({
            "dims": var.dimensions,
            "dtype": str(var.dtype),
            "attrs": {k: _jsonable(v) for k, v in _nc_attrs(var).items()},
        }).encode())
        h.update(np.ascontiguousarray(var[:]).tobytes())
        return h.hexdigest()

    out = {}
    with ncDataset(fp) as nc:
        nc.set_auto_maskandscale(False)
        out["@attrs"] = _nc_meta_digest(
            {k: _jsonable(v) for k, v in _nc_attrs(nc).items()})
        out["@dims"] = _nc_meta_digest({
            d: [len(dim), var_digest(nc.variables[d])
                if d in nc.variables else None]
            for d, dim in nc.dimensions.items()
        })
        for name, var in nc.variables.items():
            if name not in nc.dimensions:
                out[name] = var_digest(var)
    return out


def _nc_copy_vars(src, dst, names: list,
                  least_significant_digit: dict | None = None):
    """Copies variables (and the dimensions they need) between datasets.

    Both datasets must have ``set_auto_maskandscale(False)``, so that the
    raw data is copied.

    ``least_significant_digit`` maps some of the variables to the number
    of decimals to keep: netCDF4 rounds them before compressing them,
    which makes noisy data (e.g. velocities) much smaller. The default
    keeps the data as it is.
    """
    lsd = least_significant_digit or {}
    for name in names:
        for d in src.variables[name].dimensions:
            if d not in dst.dimensions:
                dim = src.dimensions[d]
                dst.createDimension(d, None if dim.isunlimited() else len(dim))
    for name in names:
        v = src.variables[name]
        attrs = _nc_attrs(v)
        fill_value = attrs.pop("_FillValue", None)
        kwargs = {}
        if lsd.get(name) is not None:
            kwargs["least_significant_digit"] = lsd[name]
        nv = dst.createVariable(name, v.dtype, v.dimensions, zlib=True,
                                fill_value=fill_value, **kwargs)
        nv.set_auto_maskandscale(False)
        nv.setncatts(attrs)
        nv[:] = v[:]


def _write_nc_patch(src_fp: str, dst_fp: str, variables: list,
                    least_significant_digit: dict | None = None):
    """Writes some variables of a gridded netCDF file to a patch file.

    The patch also holds the coordinate variables and the global
    attributes of the source file.

    Parameters
    ----------
    src_fp : str
        Path to the source file, e.g. a glacier's gridded_data.nc.
    dst_fp : str
        Path to the patch file to write.
    variables : list of str
        The variables to write.
    least_significant_digit : dict, optional
        The number of decimals to keep for some of the variables (see
        :func:`_nc_copy_vars`). The default keeps the data as it is.
    """
    with ncDataset(src_fp) as src:
        missing = [v for v in variables if v not in src.variables]
        if missing:
            raise ValueError(f"{missing} not found in {src_fp}.")
        src.set_auto_maskandscale(False)
        coords = [d for d in src.dimensions if d in src.variables]
        names = coords + [v for v in variables if v not in coords]
        with ncDataset(dst_fp, "w", format=src.data_model) as dst:
            dst.setncatts(_nc_attrs(src))
            _nc_copy_vars(src, dst, names,
                          least_significant_digit=least_significant_digit)


def _apply_nc_patch(target_fp: str, patch_fp: str, removed=(),
                    patch_attrs: bool = True):
    """Adds (or replaces) the variables of a patch file to a netCDF file.

    The patch's coordinates must be the ones of the target: a patch made
    on another grid is refused. The global attributes of the patch are
    added to the ones of the target (see ``patch_attrs``). The target is
    rewritten beside and then moved into place, so it is never left half
    written.

    Parameters
    ----------
    target_fp : str
        Path to the file to patch, e.g. a glacier's gridded_data.nc. If it
        does not exist yet, the patch becomes the file.
    patch_fp : str
        Path to the patch file.
    removed : list of str, optional
        Variables to remove from the target.
    patch_attrs : bool, default True
        Add the global attributes of the patch to the ones of the target,
        replacing the ones they share. Right for a level's patch, which
        holds the attributes as the level left them. False keeps the
        target's attributes as they are: an add-on's patch holds the
        attributes of the directory it was made from (e.g. its
        ``max_h_glacier``), which are not the target's.

    Raises
    ------
    InvalidWorkflowError
        If the dimensions or coordinates of the patch and the target
        differ.
    """
    if not os.path.exists(target_fp):
        shutil.copyfile(patch_fp, target_fp)
        return

    tmp = f"{target_fp}.tmp{os.getpid()}"
    try:
        with ncDataset(target_fp) as old, ncDataset(patch_fp) as patch:
            old.set_auto_maskandscale(False)
            patch.set_auto_maskandscale(False)
            for d, dim in patch.dimensions.items():
                if d not in old.dimensions:
                    continue
                same = len(old.dimensions[d]) == len(dim)
                if same and d in patch.variables and d in old.variables:
                    same = np.array_equal(old.variables[d][:],
                                          patch.variables[d][:])
                if not same:
                    raise InvalidWorkflowError(
                        f"{os.path.basename(patch_fp)} was made on another "
                        f"grid than {target_fp} (dimension `{d}` differs)."
                    )
            new_vars = [v for v in patch.variables
                        if v not in patch.dimensions or v not in old.variables]
            old_vars = [v for v in old.variables
                        if v not in new_vars and v not in removed]
            with ncDataset(tmp, "w", format=old.data_model) as new:
                attrs = _nc_attrs(old)
                if patch_attrs:
                    attrs.update(_nc_attrs(patch))
                new.setncatts(attrs)
                _nc_copy_vars(old, new, old_vars)
                _nc_copy_vars(patch, new, new_vars)
        os.replace(tmp, target_fp)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _finalize_merged_dir(dirpath: str):
    """Reconstruct a directory after layering level tars into it.

    This orders layered manifests by following a leaf's links to its
    root, checking each parent is the one its child was built on and
    deleting files removed by the delta encoding chain.

    .. note::
        A file removed by one level and written again by a later one
        stays. Add-on manifests sit beside the chain and are skipped.

    Parameters
    ----------
    dirpath : str
        Path to the merged glacier directory.

    Raises
    ------
    InvalidWorkflowError
        If a manifest's schema major version or its kind is unknown to
        this OGGM version, if the manifests do not form one chain, or if
        the chain mixes schema majors (levels from tar and zip bundles).
        Also raised if a parent manifest is missing, or its ``id``
        differs from the child's ``parent.id``. This happens with a
        stale download cache or a regenerated parent. Either way the
        directory is left as the tars extracted it, without the removal
        pass.
    """
    manifests = {}
    for fp in glob.glob(os.path.join(dirpath, "*.manifest.json")):
        with open(fp) as f:
            m = json.load(f)
        version = str(m.get("schema_version", 1))
        if _schema_major(m) > _schema_major({"schema_version": _MANIFEST_SCHEMA}):
            raise InvalidWorkflowError(
                f"{os.path.basename(fp)} uses manifest schema {version}, "
                f"but this OGGM version reads schema {_MANIFEST_SCHEMA}. "
                "Upgrade OGGM, or rebuild the level."
            )
        if m.get("kind") not in _MANIFEST_KINDS:
            raise InvalidWorkflowError(
                f"{os.path.basename(fp)} has the manifest kind "
                f"{m.get('kind')!r}, unknown to this OGGM version. "
                "Upgrade OGGM."
            )
        if m["kind"] != "addon":  # add-ons sit beside the chain
            manifests[m["label"]] = m
    if not manifests:
        return

    # The tars are layered from the root to the requested level, so only
    # the requested level is no other level's parent
    named = {(m.get("parent") or {}).get("label") for m in manifests.values()}
    leaves = [m for lbl, m in manifests.items() if lbl not in named]
    if len(leaves) != 1:
        raise InvalidWorkflowError(
            f"The manifests layered in {dirpath} "
            f"({', '.join(sorted(manifests))}) do not form one chain."
        )
    chain = leaves
    while (
        chain[-1]["kind"] == "delta"
        and chain[-1].get("parent")
        and len(chain) <= len(manifests)
    ):
        child, ref = chain[-1], chain[-1]["parent"]
        found = manifests.get(ref["label"])
        if found is None or found["id"] != ref["id"]:
            raise InvalidWorkflowError(
                f"({child['rgi_id']}) {child['label']} was built on "
                f"{ref['label']} id {ref['id'][:8]} at "
                f"{ref['base_url'] or 'the same tree'}, but the layered "
                f"{ref['label']} has "
                + (f"id {found['id'][:8]}" if found else "no manifest")
                + ". Clear the download cache, or rebuild "
                f"{child['label']}."
            )
        chain.append(found)

    majors = sorted({_schema_major(m) for m in chain})
    if len(majors) > 1:
        raise InvalidWorkflowError(
            f"({chain[0]['rgi_id']}) The levels layered in {dirpath} mix "
            f"manifest schemas {' and '.join(map(str, majors))}, i.e. "
            "levels from tar bundles and levels from zip bundles. Load "
            "every level from trees of the same format."
        )

    # The netCDF patches, in chain order. The tars were extracted on top of
    # each other, so a level which ships the whole file replaced it: only
    # the patches of the levels after it apply. This is the level creating
    # the file, or the levels made before the patches (schema 1.0), which
    # ship the whole file each time they change it.
    ordered = chain[::-1]
    for name in _PATCHED_NC:
        start = 0
        for i, m in enumerate(ordered):
            files = m["files"]
            if name in files["added"] or name in files["updated"]:
                start = i
        target = os.path.join(dirpath, name)
        for m in ordered[start:]:
            sec = m["files"].get("variables", {}).get(name)
            if sec is None:
                continue
            patch = os.path.join(dirpath, _nc_patch_name(name, m["label"]))
            if not os.path.exists(patch):
                raise InvalidWorkflowError(
                    f"({m['rgi_id']}) {m['label']} changed {name}, but its "
                    f"patch file is missing. Clear the download cache."
                )
            _apply_nc_patch(target, patch, removed=sec["removed"])
    for fp in glob.glob(os.path.join(dirpath, "*.patch.nc")):
        os.remove(fp)

    alive = {}
    for m in ordered:
        for rel in m["files"].get("removed", []):
            alive[rel] = False
        for rel in [*m["files"]["added"], *m["files"]["updated"]]:
            alive[rel] = True
    for rel, keep in alive.items():
        fp = os.path.join(dirpath, rel)
        if not keep and os.path.exists(fp):
            os.remove(fp)


def _is_top_level(rel: str, suffix: str) -> bool:
    """Whether a relative path is a file of the directory's top level
    with this suffix, e.g. a manifest (``.manifest.json``)."""
    return "/" not in rel and rel.endswith(suffix)


def snapshot_gdir_state(gdir_or_dir: GlacierDirectory | str) -> dict:
    """Content hashes of a glacier directory, for computing level deltas.

    Maps each relative file path to a sha256 hex digest of its content.
    Each group of the data store is one npz file, so a group added or
    rewritten by a prepro level shows up as its own key, e.g.
    ``inversion_flowlines.npz``.

    ``gridded_data.nc`` is hashed variable by variable instead (see
    :func:`_nc_var_digests`), with keys like ``gridded_data.nc#topo``, so
    that a level adding one variable ships only that variable.

    Parameters
    ----------
    gdir_or_dir : GlacierDirectory | str
        The glacier directory (or its path) to snapshot.

    Returns
    -------
    dict
        Mapping of relative file path to sha256 hex digest.
    """

    root = os.path.normpath(getattr(gdir_or_dir, "dir", gdir_or_dir))
    state = {}
    for cur, _, files in os.walk(root):
        for fname in files:
            if regexp.search(r"\.tmp\d+$", fname):
                continue  # remove partial write_npz outputs
            fpath = os.path.join(cur, fname)
            rel = os.path.relpath(fpath, root).replace(os.sep, "/")
            if _is_top_level(rel, ".patch.nc"):
                continue  # a level's patch, already in its tar
            if rel in _PATCHED_NC:
                for var, digest in _nc_var_digests(fpath).items():
                    state[f"{rel}#{var}"] = digest
                continue
            with open(fpath, "rb") as f:
                state[rel] = hashlib.file_digest(f, "sha256").hexdigest()
    return state


def _split_nc_state(state: dict) -> tuple[dict, dict]:
    """Splits a state into its files and its netCDF variables.

    Returns
    -------
    tuple[dict, dict]
        ``{path: digest}`` of the files, and ``{name: {var: digest}}`` of
        the files hashed variable by variable.
    """
    files, ncs = {}, {}
    for key, digest in state.items():
        name, sep, var = key.partition("#")
        if sep:
            ncs.setdefault(name, {})[var] = digest
        else:
            files[key] = digest
    return files, ncs


def _dir_grid_id(root: str) -> str | None:
    """The :func:`grid_id` of a glacier directory, if it has a grid."""
    fp = os.path.join(root, cfg.BASENAMES["glacier_grid"])
    if not os.path.exists(fp):
        return None
    return grid_id(salem.Grid.from_json(fp))


def write_level_manifest(
    gdir_or_dir: GlacierDirectory | str,
    label: str,
    prev_state: dict,
    parent: str | None = None,
    parent_base_url: str | None = None,
    parent_dir: str | None = None,
    kind: str = "delta",
    border: int | None = None,
    rgi_version: str | None = None,
    grid_id: str | None = None,
    addon: dict | None = None,
) -> tuple[str, list[str]]:
    """Diffs a glacier directory against a snapshot and writes a manifest.

    Compares the current state (see :func:`snapshot_gdir_state`) with
    ``prev_state`` and records what this artefact added, changed, or
    removed in a ``{label}.manifest.json`` file inside the glacier
    directory. Per-label file names mean a layered directory
    self-documents every artefact applied to it.

    The parent's id is read from its manifest, so a level can't be built
    on a legacy (cumulative) directory, which has none.

    Parameters
    ----------
    gdir_or_dir : GlacierDirectory | str
        The glacier directory or its path.
    label : str
        The artefact's label, which is also its folder name in the
        published tree, e.g. ``"L3"``.
    prev_state : dict
        Snapshot of the parent's state. Ignored for a ``'standalone'``
        or an ``'addon'``, which ship every file.
    parent : str | None, optional
        Label of the artefact this one was built on. Required for a
        ``'delta'``, optional for a ``'standalone'``, which keeps it for
        provenance only, and forbidden for an ``'addon'``.
    parent_base_url : str | None, optional
        Base URL of the tree holding the parent. None means the same tree
        as this manifest.
    parent_dir : str | None, optional
        Directory holding ``{parent}.manifest.json``. Defaults to the
        glacier directory.
    kind : str, default ``'delta'``
        ``'delta'`` (changes against its parent), ``'standalone'``
        (every file it needs, e.g. the L1 root or the L5 bundle), or
        ``'addon'`` (optional data for any gdir on the same grid).
    border : int | None, optional
        Map border of the dataset; defaults to the one of the glacier
        directory (``gdir.settings['border']``).
    rgi_version : str | None, optional
        RGI version of the dataset; defaults to the one of the glacier
        directory (found from its id).
    grid_id : str | None, optional
        :func:`grid_id` of the grid the add-on was built on. Required for
        an ``'addon'``. The other kinds record the grid of the glacier
        directory, if it has one.
    addon : dict | None, optional
        For an ``'addon'``: what it holds (``variables``) and where its
        data comes from (e.g. ``source``, ``version``).

    Returns
    -------
    tuple[str, list[str]]
        Path to the written manifest and the list of changed relative
        paths, including the manifest itself, passed to
        ``gdir_to_archive(include=...)``.

    Notes
    -----
    ``gridded_data.nc`` is diffed variable by variable. When a delta
    changes some of its variables, the manifest lists
    them under ``files["variables"]`` and only these variables are written
    to a ``gridded_data.{label}.patch.nc`` file, which is shipped instead
    of the whole file and applied when the levels are layered.

    The variables and files of the add-ons applied to the glacier
    directory (see :func:`apply_addon`) are optional data, and a delta
    leaves them out. This does not cover everything: an artefact shipping
    the whole of ``gridded_data.nc`` (a standalone, or the delta which
    creates the file) ships the add-on variables in it, and the columns
    which :func:`bin_gridded_variables` adds to the elevation band tables
    are shipped with these tables.
    """

    if kind not in _MANIFEST_KINDS:
        raise ValueError(
            f"Invalid manifest kind: {kind!r}. "
            f"Must be one of {_MANIFEST_KINDS}."
        )
    if kind == "delta" and parent is None:
        raise ValueError(
            f"A delta needs a parent, got label={label!r}. The root of a "
            "chain is a 'standalone'."
        )
    if kind == "addon" and parent is not None:
        raise ValueError(f"An addon has no parent, got parent={parent!r}.")
    if kind == "addon" and grid_id is None:
        raise ValueError("An addon needs the grid_id of its grid.")
    if kind != "delta":
        prev_state = {}  # self-sufficient: ship every file

    root = os.path.normpath(getattr(gdir_or_dir, "dir", gdir_or_dir))
    rgi_id = getattr(gdir_or_dir, "rgi_id", os.path.basename(root))
    if border is None or rgi_version is None:
        # what the glacier directory itself says
        if not hasattr(gdir_or_dir, "rgi_id"):
            raise InvalidParamsError(
                "`border` and `rgi_version` are required when a folder "
                "is given instead of a glacier directory.")
        d_version, d_border = _dataset_keys(gdir_or_dir)
        border = d_border if border is None else border
        rgi_version = d_version if rgi_version is None else rgi_version

    parent_ref = None
    if parent is not None:
        fp = os.path.join(parent_dir or root, f"{parent}.manifest.json")
        with open(fp) as f:
            parent_ref = {
                "base_url": parent_base_url,
                "label": parent,
                "id": json.load(f)["id"],
            }

    def is_manifest(rel):
        return _is_top_level(rel, ".manifest.json")

    prev_files, prev_ncs = _split_nc_state(prev_state)
    state, ncs = _split_nc_state(snapshot_gdir_state(root))

    # Add-on data (variables and files) is left out of the levels
    addon_vars, addon_files = set(), set()
    for fp in glob.glob(os.path.join(root, "*.manifest.json")):
        with open(fp) as f:
            m = json.load(f)
        if m.get("kind") == "addon" and os.path.basename(fp) != \
                f"{label}.manifest.json":
            addon_vars |= set((m.get("addon") or {}).get("variables", []))
            addon_files |= set((m.get("addon") or {}).get("files", []))
    if addon_vars or addon_files:
        log.warning(f"({rgi_id}) {label} leaves out the add-on data "
                    f"{sorted(addon_vars | addon_files)}.")
        for nc in (ncs, prev_ncs):
            for v in nc.values():
                for var in addon_vars:
                    v.pop(var, None)
        for files in (state, prev_files):
            for name in addon_files:
                files.pop(name, None)
    added, updated = {}, {}
    for rel, digest in sorted(state.items()):
        if is_manifest(rel) or prev_files.get(rel) == digest:
            continue
        if rel in prev_files:
            updated[rel] = digest
        else:
            added[rel] = digest
    removed = sorted(
        r for r in set(prev_files) - set(state) if not is_manifest(r)
    )

    # The netCDF files: patches of the changed variables, unless the file
    # is new. A level never changes the grid
    variables, patches = {}, []
    for name in sorted(set(ncs) | set(prev_ncs)):
        now, prev = ncs.get(name, {}), prev_ncs.get(name, {})
        if not now:
            removed = sorted(removed + [name])
            continue
        if not prev:
            added[name] = _nc_meta_digest(now)
            continue
        if prev["@dims"] != now["@dims"]:
            raise InvalidWorkflowError(
                f"({rgi_id}) {label} changed the dimensions or coordinates "
                f"of {name}: a level can't change the glacier grid."
            )
        sec = {
            "added": {v: d for v, d in sorted(now.items()) if v not in prev},
            "updated": {v: d for v, d in sorted(now.items())
                        if v in prev and prev[v] != d},
            "removed": sorted(set(prev) - set(now)),
        }
        if not any(sec.values()):
            continue
        variables[name] = sec
        patch = _nc_patch_name(name, label)
        changed_vars = [v for v in [*sec["added"], *sec["updated"]]
                        if not v.startswith("@")]
        _write_nc_patch(os.path.join(root, name), os.path.join(root, patch),
                        changed_vars)
        patches.append(patch)

    manifest_name = f"{label}.manifest.json"
    manifest = {
        "schema_version": _MANIFEST_SCHEMA,
        "kind": kind,
        "rgi_id": rgi_id,
        "label": label,
        "parent": parent_ref,
        "border": int(border),
        "rgi_version": str(rgi_version),
        "oggm_version": __version__,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "files": {"added": added, "updated": updated, "removed": removed},
    }
    if variables:
        manifest["files"]["variables"] = variables
    if addon is not None:
        manifest["addon"] = addon
    if kind != "addon":
        grid_id = _dir_grid_id(root)
    if grid_id is not None:
        manifest["grid_id"] = grid_id
    manifest["id"] = manifest_id(manifest)
    manifest_path = os.path.join(root, manifest_name)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    changed_paths = list(added) + list(updated) + patches + [manifest_name]
    return manifest_path, changed_paths


# Add-ons: optional data (e.g. a velocity product, or thickness observations)
# for any glacier directory on the same grid, whatever chain it was built
# from. An add-on ships gridded_data variables (merged into gridded_data.nc,
# so from L1 to L4) and/or whole files. Each add-on is published in its own
# tree, laid out as the level trees, with an index per region of the
# glaciers it has data for:
# {base_url}/RGI{v}/b_{border:03d}/{region}/{region}.{xxx}.zip
# {base_url}/RGI{v}/b_{border:03d}/index/{region}.csv

# The published add-ons, by name. Pass `base_url` to `apply_addon` for the
# others.
ADDON_URLS = {}

# Add-on manifests sit beside the level manifests in a glacier directory, so
# their labels must not look like a level's
_LEVEL_LABEL = regexp.compile(r"L\d+[a-z]?$")

# The columns of the add-on indexes
_ADDON_INDEX_COLUMNS = ["rgi_id", "grid_id", "variables", "files"]


def _dataset_keys(gdir: GlacierDirectory) -> tuple[str, int]:
    """The RGI version and map border of a glacier directory.

    Read from its level manifests. For a directory without any (e.g. one
    built locally), the border is the one recorded in its settings (or
    ``cfg.PARAMS['border']`` for a directory without record), and the
    version is the one of its outlines.
    """
    for fp in sorted(glob.glob(os.path.join(gdir.dir, "*.manifest.json"))):
        with open(fp) as f:
            m = json.load(f)
        if m.get("kind") != "addon":
            return str(m["rgi_version"]), int(m["border"])
    # The recorded value, read without the check against cfg.PARAMS: this
    # is about what the directory is, not about what the user has set
    stored = YAMLFileObject(gdir.get_filepath("settings")).data
    border = stored.get("border", cfg.PARAMS["border"])
    rgi_version = cfg.deprecated_param("rgi_version")
    if rgi_version is None:
        try:
            rgi_version = prepro_rgi_version_from_id(gdir.rgi_id)
        except InvalidParamsError:
            # no preprocessed directories for this version (e.g. RGI5)
            rgi_version = gdir.rgi_version
    return str(rgi_version), int(border)


@entity_task(log, name_kwarg="label")
def write_addon(
    gdir: GlacierDirectory,
    label: str,
    output_dir: str,
    variables: list | None = None,
    files: list | None = None,
    source: str | None = None,
    version: str | None = None,
    preserve_totals: bool | list = True,
    least_significant_digit: int | dict | None = None,
) -> str:
    """Packs data of a glacier as an add-on.

    An add-on is optional data, e.g. a velocity product or thickness
    observations, that any glacier directory on the same grid can take
    with :func:`apply_addon`, whatever chain it was built from. It holds
    variables of ``gridded_data`` (as a netCDF patch) and/or whole files,
    and an ``'addon'`` manifest holding the :func:`grid_id`. Writes them to
    ``{output_dir}/RGI{v}/b_{border:03d}/{region}/{rid[:-3]}/{rid}.zip``.
    Bundle them, and write the index of the add-on, with
    :func:`bundle_addon`.

    Parameters
    ----------
    gdir : GlacierDirectory
        The glacier directory holding the data.
    label : str
        The add-on's name, e.g. ``"itslive"``. It names the add-on
        manifest in the glacier directories it is applied to, so it can't
        look like a level (``"L2"``).
    output_dir : str
        Root of the add-on tree.
    variables : list of str, optional
        Variables of ``gridded_data`` to ship.
    files : list of str, optional
        Files of the glacier directory to ship, e.g.
        ``["glathida_data.csv"]``.
    source : str, optional
        Where the data comes from, recorded in the manifest.
    version : str, optional
        The version of the data, recorded in the manifest.
    preserve_totals : bool or list of bool, default True
        For each variable, whether binning it onto the flowlines (see
        :func:`apply_addon`) preserves its total over the glacier. True
        for extensive quantities (e.g. a thickness, whose total is the
        volume), False for intensive ones (e.g. a velocity).
    least_significant_digit : int or dict, optional
        The number of decimals to keep in the variables, passed to the
        ``least_significant_digit`` option of netCDF4-python's
        ``createVariable``. The values are rounded to a binary step at
        least that fine before they are compressed: for 1 decimal,
        multiples of 1/16 = 0.0625 (an error of at most 0.031), for 2,
        multiples of 1/128 (at most 0.004). Binary steps leave the last
        bits of the float32 values at zero, so noisy data (e.g. ITS_LIVE
        velocities) compresses several times better. The file stays a
        normal float32 netCDF file, which any reader reads as usual. An
        int applies to all variables, a dict to the ones it names. The
        default keeps the data as it is. The precision is recorded in the
        ``least_significant_digit`` attribute of the variables.

    Returns
    -------
    str
        The path to the glacier's add-on zip file.
    """
    if _LEVEL_LABEL.match(label):
        raise InvalidParamsError(f"An add-on can't be named like a level: "
                                 f"{label!r}.")
    variables = tolist(variables) if variables else []
    files = tolist(files) if files else []
    if not (variables or files):
        raise InvalidParamsError("An add-on needs variables or files.")
    bad = [f for f in files if "/" in f or f in _PATCHED_NC
           or f.endswith((".manifest.json", ".patch.nc"))]
    if bad:
        raise InvalidParamsError(f"These can't be add-on files: {bad}. Use "
                                 "`variables` for gridded_data.")

    rgi_version, border = _dataset_keys(gdir)
    rid = gdir.rgi_id
    root = os.path.join(output_dir, f"RGI{rgi_version}", f"b_{border:03d}",
                        rid[:-6], rid[:-3], rid)
    mkdir(root, reset=True)
    meta = {}
    if variables:
        lsd = least_significant_digit
        if lsd is not None and not isinstance(lsd, dict):
            lsd = dict.fromkeys(variables, lsd)
        _write_nc_patch(gdir.get_filepath("gridded_data"),
                        os.path.join(root, f"{label}.nc"), variables,
                        least_significant_digit=lsd)
        preserve_totals = tolist(preserve_totals, length=len(variables))
        meta["variables"] = variables
        meta["preserve_totals"] = dict(zip(variables,
                                           map(bool, preserve_totals)))
    for name in files:
        shutil.copyfile(os.path.join(gdir.dir, name), os.path.join(root, name))
    if files:
        meta["files"] = files
    if source is not None:
        meta["source"] = source
    if version is not None:
        meta["version"] = version
    gid = grid_id(gdir.grid)
    write_level_manifest(
        root, label, {}, kind="addon", grid_id=gid,
        border=border, rgi_version=rgi_version, addon=meta,
    )
    # the same zip as a level's, so that a glacier can be fetched alone
    # out of its bundle (see `apply_addon`)
    opath = gdir_to_archive.unwrapped(SimpleNamespace(dir=root), fmt="zip")

    # This glacier's row of the add-on index, gathered by `bundle_addon`
    with open(root + ".index.json", "w") as f:
        json.dump({"rgi_id": rid, "grid_id": gid,
                   "variables": ";".join(variables),
                   "files": ";".join(files)}, f)
    return opath


def bundle_addon(output_dir: str, regions: list | None = None) -> None:
    """Bundles an add-on tree and writes its index.

    Groups the glacier zips written by :func:`write_addon` into bundles
    (see :func:`base_dir_to_bundles`), and writes the index of the glaciers
    the add-on has data for, one file per region:
    ``RGI{v}/b_{border:03d}/index/{region}.csv``. :func:`apply_addon`
    reads it first, so that a glacier without data is skipped.

    A region can be made in several runs, as long as each run holds whole
    bundles (100 glaciers, e.g. ``RGI60-11.008``): a bundle is written
    again with the glaciers of the current run only, and the index
    follows.

    Parameters
    ----------
    output_dir : str
        Root of the add-on tree (the ``output_dir`` of
        :func:`write_addon`).
    regions : list of str, optional
        The regions processed, e.g. ``["RGI60-11"]``. A region without
        any glacier with data then gets an empty index, which tells
        :func:`apply_addon` that the add-on has no data there (and not
        that it was not made for this region).
    """
    rows = {}
    pattern = os.path.join(output_dir, "RGI*", "b_*", "*", "*", "*.index.json")
    for fp in sorted(glob.glob(pattern)):
        with open(fp) as f:
            row = json.load(f)
        # .../RGI62/b_080/{region}/{subregion}/{rid}.index.json
        tree, region = fp.rsplit(os.sep, 3)[:2]
        rows.setdefault((tree, region), []).append(row)
        os.remove(fp)
    for region in regions or []:
        for tree in glob.glob(os.path.join(output_dir, "RGI*", "b_*")):
            rows.setdefault((tree, region), [])

    for (tree, region), rr in rows.items():
        index_dir = os.path.join(tree, "index")
        mkdir(index_dir)
        fp = os.path.join(index_dir, f"{region}.csv")
        df = pd.DataFrame(rr, columns=_ADDON_INDEX_COLUMNS)
        if os.path.exists(fp):
            # A region made in several runs. `base_dir_to_bundles` below writes
            # the bundles of this run's glaciers again, so the earlier rows
            # of these bundles are gone with them
            old = pd.read_csv(fp, dtype=str, keep_default_na=False)
            rewritten = set(df["rgi_id"].map(_bundle_name))
            old = old.loc[~old["rgi_id"].map(_bundle_name).isin(rewritten)]
            df = pd.concat([old, df])
        df.sort_values("rgi_id").to_csv(fp, index=False)

    base_dir_to_bundles(output_dir, fmt="zip")


def _bundle_name(rgi_id: str) -> str:
    """The 100-glacier bundle of a glacier, e.g. ``RGI60-11.008``."""
    return f"{rgi_id[:-6]}.{rgi_id[-5:-2]}"


def _addon_path(base_url: str, rel: str) -> str | None:
    """The local path to a file of an add-on tree.

    ``base_url`` is a URL (the file is downloaded if needed) or a local
    folder. Returns None if the tree has no such file (also for a 404).
    """
    from oggm.utils import _downloads  # module lookup, so tests can patch

    if os.path.isdir(base_url):
        fp = os.path.join(base_url, rel)
        return fp if os.path.exists(fp) else None
    return _downloads.file_downloader(base_url.rstrip("/") + "/" + rel)


@entity_task(log, writes=["gridded_data"], name_kwarg="addon")
def apply_addon(
    gdir: GlacierDirectory,
    addon: str,
    base_url: str | None = None,
    bin: bool = True,
    single: bool = False,
) -> None:
    """Adds an add-on's data to a glacier directory.

    The add-on's variables are added to ``gridded_data.nc``, so they can
    only be added from L1 to L4 (L5 directories have no gridded data). The
    global attributes of ``gridded_data.nc`` are left as they are. Its
    files are copied to the glacier directory. A glacier for which the
    add-on has no data (it is not in the add-on's index) is skipped.
    Refuses an add-on built on another grid: matching ``dx`` and border is
    not enough, since the grid origin also depends on the outlines and the
    projection.

    The add-on's manifest is copied into the glacier directory as a record
    of what was applied (with ``fetched_from``). Applying it twice
    overwrites its own data. The level deltas built on this glacier
    directory leave the add-on data out (see the notes of
    :func:`write_level_manifest` for the exceptions).

    The add-on is read from the 100-glacier bundle of the glacier, which
    is downloaded if needed. With ``single``, only the glacier's own zip
    is fetched out of the bundle, as for the glacier directories (see
    :py:func:`oggm.utils.get_prepro_gdir`).

    Parameters
    ----------
    gdir : GlacierDirectory
        The glacier directory to add the data to.
    addon : str
        The add-on's name, e.g. ``"itslive"``.
    base_url : str, optional
        URL of the add-on tree, i.e. the folder holding the ``RGI{v}``
        folders. This also accepts local paths. Defaults to the published
        add-on (see ``ADDON_URLS``).
    bin : bool, default True
        Also bin the variables onto the elevation band flowline, if the
        directory has one (see :func:`bin_gridded_variables`).
    single : bool, default False
        Fetch only this glacier's zip out of the bundle, if the bundle is
        not in the download cache yet. Cheaper for a few glaciers, more
        requests for many: :py:func:`oggm.workflow.apply_addons` decides
        it from the number of glaciers per bundle.

    Raises
    ------
    InvalidWorkflowError
        If the add-on tree has no index for this glacier's region, if the
        add-on was made on another grid, or if it has variables and the
        glacier directory has no gridded data.
    """
    from oggm.core.centerlines import bin_gridded_variables

    rid = gdir.rgi_id
    if base_url is None:
        base_url = ADDON_URLS.get(addon)
        if base_url is None:
            raise InvalidParamsError(
                f"No published add-on named {addon!r}: pass its `base_url`."
            )
    base_url = os.fspath(base_url)
    rgi_version, border = _dataset_keys(gdir)
    tree = f"RGI{rgi_version}/b_{border:03d}"

    # The index: is there data for this glacier, and on which grid?
    fp = _addon_path(base_url, f"{tree}/index/{rid[:-6]}.csv")
    if fp is None:
        raise InvalidWorkflowError(
            f"({rid}) no {tree}/index/{rid[:-6]}.csv at {base_url}: this is "
            f"not a {addon!r} add-on tree, or it was not made for this "
            "region, RGI version or border."
        )
    df = pd.read_csv(fp, dtype=str, keep_default_na=False)
    row = df.loc[df["rgi_id"] == rid]
    if row.empty:
        log.info("(%s) the %s add-on has no data for this glacier.", rid,
                 addon)
        return
    row = row.iloc[0]
    want = grid_id(gdir.grid)
    if row["grid_id"] != want:
        raise InvalidWorkflowError(
            f"({rid}) the {addon} add-on at {base_url} was made on grid "
            f"{row['grid_id'][:8]}, but this glacier directory has grid "
            f"{want[:8]}."
        )
    target = gdir.get_filepath("gridded_data")
    if row["variables"] and not os.path.exists(target):
        raise InvalidWorkflowError(
            f"({rid}) has no gridded_data.nc: add-on variables can be added "
            "to glacier directories from L1 to L4 (L5 has no gridded data)."
        )

    rel = f"{tree}/{rid[:-6]}/{_bundle_name(rid)}.zip"
    missing = RuntimeError(f"({rid}) the {addon} add-on bundle listed in its "
                           f"index is missing at {base_url}.")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.join(tmp, rid)
        member = None
        if single and not os.path.isdir(base_url):
            from oggm.utils import _downloads  # so that tests can patch
            with _downloads.get_lock():
                member = _downloads.get_bundle_member(
                    base_url.rstrip("/") + "/" + rel, rid)
        if member is None:
            zip_fp = _addon_path(base_url, rel)
            if zip_fp is None:
                raise missing
            member = os.path.join(zip_fp[:-4], rid + ".zip")
        robust_archive_extract(member, tmp)
        mf = os.path.join(tmp, f"{addon}.manifest.json")
        if not os.path.exists(mf):
            raise InvalidWorkflowError(
                f"({rid}) the zip at {base_url} holds no {addon!r} add-on."
            )
        with open(mf) as f:
            m = json.load(f)
        if (m["kind"], m["rgi_id"], m.get("grid_id")) != ("addon", rid, want):
            raise InvalidWorkflowError(
                f"({rid}) {m['label']} at {base_url} is a {m['kind']} for "
                f"{m['rgi_id']} on grid {str(m.get('grid_id'))[:8]}, but "
                f"this glacier directory has grid {want[:8]}."
            )
        meta = m.get("addon") or {}
        for name, expected in m["files"]["added"].items():
            with open(os.path.join(tmp, name), "rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != expected:
                raise InvalidWorkflowError(
                    f"({rid}) {name} of the {addon} add-on does not match "
                    "its manifest. Clear the download cache."
                )
        if meta.get("variables"):
            _apply_nc_patch(target, os.path.join(tmp, f"{addon}.nc"),
                            patch_attrs=False)
        for name in meta.get("files", []):
            shutil.copyfile(os.path.join(tmp, name),
                            os.path.join(gdir.dir, name))
        m["fetched_from"] = base_url
        with open(os.path.join(gdir.dir, f"{addon}.manifest.json"), "w") as f:
            json.dump(m, f, indent=2)

    variables = meta.get("variables", [])
    if not (bin and variables):
        return
    if gdir.get_diagnostics().get("flowline_type") == "elevation_band":
        preserve = meta.get("preserve_totals", {})
        bin_gridded_variables(
            gdir, bin_variables=variables,
            preserve_totals=[preserve.get(v, True) for v in variables])
    else:
        log.info("(%s) %s: no elevation band flowline, the variables are "
                 "not binned.", rid, addon)


def _unstamped_manifest(path: str) -> bytes | None:
    """A manifest's content without its ``fetched_from`` field.

    The ``fetched_from`` field shows which layer an archive is linked
    from, which may be a local path. For security reasons, this field is
    removed before adding a manifest to published archives.

    Returns
    -------
    bytes | None
        The stripped manifest, or None for other paths and manifests
        without the field, which are added unchanged.
    """
    if not path.endswith(".manifest.json") or not os.path.isfile(path):
        return None
    with open(path) as f:
        m = json.load(f)
    if not isinstance(m, dict) or "fetched_from" not in m:
        return None
    del m["fetched_from"]
    return json.dumps(m, indent=2).encode()  # as `write_level_manifest`


@entity_task(log)
def gdir_to_archive(
    gdir: GlacierDirectory,
    base_dir: str = None,
    delete: bool = True,
    include: list = None,
    keep_fetched_from: bool = False,
    fmt: str = "zip",
) -> str:
    """Writes the content of a glacier directory to an archive file.

    The archive is located at the same location of the original directory.
    The glacier directory objects are useless if deleted!

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        The glacier directory to write to an archive.
    base_dir : str, optional
        Path to the basedir where to write the directory (defaults to
        the same location of the original directory).
    delete : bool, default True
        Delete the original directory afterwards.
    include : list of str, optional
        Only add these paths (relative to the glacier directory) to the
        archive, e.g. the changed paths from ``write_level_manifest``
        when building a per-level delta, such as
        ``<group>.npz``. Directories are added recursively.
        The default adds the whole directory.
    keep_fetched_from : bool, default False
        Keep the ``fetched_from`` field of the manifests, which is
        otherwise dropped. Only for archives which are never published,
        since the field may hold local paths: the ``L3a`` directories of
        a chunked run use it to tell the next stage where L2 came from.
    fmt : str, default 'zip'
        ``zip`` writes ``<rgi_id>.zip`` with compressed (deflated) members.
        The bundles made of these zips store them uncompressed (see
        :func:`base_dir_to_bundles`), so that one glacier can be fetched
        out of a remote bundle with an HTTP range request.
        ``tar`` writes the legacy ``<rgi_id>.tar.gz``.

    Returns
    -------
    str
        The path to the archive file.
    """
    if fmt not in ("zip", "tar"):
        raise InvalidParamsError(f"fmt must be 'zip' or 'tar', got {fmt!r}")

    source_dir = os.path.normpath(gdir.dir)
    opath = source_dir + (".zip" if fmt == "zip" else ".tar.gz")
    if base_dir is not None:
        opath = os.path.join(base_dir, os.path.relpath(opath, gdir.base_dir))
        mkdir(os.path.dirname(opath))

    arcbase = os.path.basename(source_dir)

    def _walk_paths():
        """(abspath, arcname) pairs for the requested content.

        Zipfile and tarfile have different APIs for adding files, and we
        need to support both formats.
        """
        roots = (
            [source_dir]
            if include is None
            else [os.path.join(source_dir, rel) for rel in sorted(set(include))]
        )
        for root in roots:
            if not os.path.exists(root):
                raise FileNotFoundError(
                    f"{root} is listed in `include` but does not exist."
                )
            if os.path.isfile(root):
                yield root, os.path.join(
                    arcbase, os.path.relpath(root, source_dir)
                )
            else:
                for dirpath, _, filenames in os.walk(root):
                    for fname in sorted(filenames):
                        # level patches are never shipped whole: their
                        # level's archive holds them
                        if dirpath == source_dir and fname.endswith(".patch.nc"):
                            continue
                        fp = os.path.join(dirpath, fname)
                        yield fp, os.path.join(
                            arcbase, os.path.relpath(fp, source_dir)
                        )

    def _content():
        """(abspath, arcname, stripped manifest bytes or None) triples."""
        for fp, arcname in _walk_paths():
            data = None if keep_fetched_from else _unstamped_manifest(fp)
            yield fp, arcname, data

    if fmt == "zip":
        with zipfile.ZipFile(
            opath, "w", zipfile.ZIP_DEFLATED, allowZip64=True
        ) as zf:
            for fp, arcname, data in _content():
                if data is None:
                    zf.write(fp, arcname)
                else:
                    zf.writestr(zipfile.ZipInfo.from_file(fp, arcname), data,
                                compress_type=zipfile.ZIP_DEFLATED)
    else:
        with tarfile.open(opath, "w:gz") as tar:
            for fp, arcname, data in _content():
                if data is None:
                    tar.add(fp, arcname=arcname)
                else:
                    ti = tar.gettarinfo(fp, arcname=arcname)
                    ti.size = len(data)
                    tar.addfile(ti, io.BytesIO(data))

    if delete:
        shutil.rmtree(source_dir)

    return opath


@entity_task(log)
def gdir_to_tar(
    gdir: GlacierDirectory,
    base_dir: str = None,
    delete: bool = True,
    include: list = None,
    keep_fetched_from: bool = False,
) -> str:
    """Writes the content of a glacier directory to a tar file.

    Thin convenience wrapper around :func:`gdir_to_archive` with
    ``fmt='tar'``. See there for the parameters.
    """
    return gdir_to_archive.unwrapped(
        gdir,
        base_dir=base_dir,
        delete=delete,
        include=include,
        keep_fetched_from=keep_fetched_from,
        fmt="tar",
    )


def base_dir_to_tar(
    base_dir: Path | str | None = None,
    delete: bool = True,
    bundle_size: int = 100,
) -> None:
    """Merge the directories into tar bundle files.

    The tar file is located at the same location of the original directory.

    Parameters
    ----------
    base_dir : Path | str | None
        Path to the basedir to parse (defaults to the working directory)
    delete : bool
        Delete the original directory tars afterwards (default)
    bundle_size : int, default 100
        Size of the glacier bundles to create. Must be either 100 (the new
        default, which makes for faster downloads) or 1000 (the legacy
        layout). With 100, the individual glacier .tar.gz files (from
        gdir_to_tar) are grouped into bundles named from each glacier's RGI
        ID, e.g. RGI60-07.000 contains glaciers 00000-00099. Both RGI6 and
        RGI7 IDs are supported.
    """

    if base_dir is None:
        if not cfg.PATHS.get("working_dir", None):
            raise ValueError("Need a valid PATHS['working_dir']!")
        base_dir = os.path.join(cfg.PATHS["working_dir"], "per_glacier")

    # The read side (robust_tar_extract, gdir_from_tar, _get_prepro_gdir)
    # only knows how to locate 100- and 1000-glacier bundles, so reject
    # anything else rather than silently producing unreadable bundles.
    if bundle_size not in (100, 1000):
        raise InvalidParamsError(
            "bundle_size must be 100 or 1000, got {}".format(bundle_size)
        )

    if bundle_size == 100:
        # Group the glacier .tar.gz files into 100-glacier bundles named from
        # the RGI ID, e.g. RGI60-07.000 holds glaciers 00000-00099. The slices
        # below work for both RGI6 (14 char IDs) and RGI7 (23 char IDs).
        # region_dir is derived from the walk so it's correct regardless of
        # whether base_dir points to working_dir or per_glacier directly.
        bundles = {}
        src_dirs = set()
        for dirpath, _, filenames in os.walk(base_dir):
            for fname in sorted(filenames):
                if not fname.endswith(".tar.gz"):
                    continue
                rgi_id = fname[:-7]
                # check for a valid RGI ID, e.g. `centerlines_11` is also
                # 14 chars long but is not an RGI ID
                if not (len(rgi_id) in (14, 23) and "RGI" in rgi_id):
                    continue
                bundle_name = f"{rgi_id[:-6]}.{rgi_id[-5:-2]}"
                region_dir = os.path.dirname(dirpath)
                if bundle_name not in bundles:
                    bundles[bundle_name] = (region_dir, [])
                bundles[bundle_name][1].append(os.path.join(dirpath, fname))
                src_dirs.add(dirpath)

        to_delete = []
        for bundle_name, (region_dir, tar_paths) in sorted(bundles.items()):
            opath = os.path.join(region_dir, bundle_name + ".tar")
            with tarfile.open(opath, "w") as tar:
                for tp in sorted(tar_paths):
                    # Store as bundle_name/file.tar.gz so robust_tar_extract
                    # can locate the member via os.path.join(dirbname, bname)
                    # Also ensures correct transfer between the download-cache
                    tar.add(
                        tp,
                        arcname=os.path.join(bundle_name, os.path.basename(tp)),
                    )
            if delete:
                to_delete.extend(tar_paths)

        for tp in to_delete:
            os.remove(tp)
        if delete:
            # Remove the now-empty subregion directories left behind, to match
            # the 1000-bundle behavior which removes the source dirs.
            for d in src_dirs:
                if os.path.isdir(d) and not os.listdir(d):
                    os.rmdir(d)
        return

    to_delete = []
    for dirname, subdirlist, filelist in os.walk(base_dir):
        # RGI60-01.00
        bname = os.path.basename(dirname)
        # second argument for RGI7 naming convention
        if not (
            (len(bname) == 11 and bname[-3] == ".")
            or (len(bname) == 20 and bname[-3] == "-")
        ):
            continue
        opath = dirname + ".tar"
        with tarfile.open(opath, "w") as tar:
            tar.add(dirname, arcname=os.path.basename(dirname))
        if delete:
            to_delete.append(dirname)

    for dirname in to_delete:
        shutil.rmtree(dirname)


def base_dir_to_bundles(
    base_dir: Path | str | None = None,
    delete: bool = True,
    bundle_size: int = 100,
    fmt: str = "zip",
) -> None:
    """Merge per-glacier archives into bundle files.

    The format-dispatching successor of :func:`base_dir_to_tar` (to
    which ``fmt='tar'`` delegates). ``fmt='zip'`` groups the per-glacier
    ``<rgi_id>.zip`` files (from ``gdir_to_archive``) into 100-glacier
    ``<bundle>.zip`` files. The per-glacier zips are compressed already
    and are STORED as they are in the bundle, so that a remote client can
    fetch one glacier out of a bundle with an HTTP range request.

    Parameters
    ----------
    base_dir : Path | str | None
        Path to the basedir to parse (defaults to the working directory)
    delete : bool
        Delete the original per-glacier archives afterwards (default)
    bundle_size : int, default 100
        Size of the glacier bundles. zip bundles only support 100.
    fmt : str, default 'zip'
        ``'zip'`` or ``'tar'``.
    """
    if fmt == "tar":
        return base_dir_to_tar(base_dir, delete=delete, bundle_size=bundle_size)
    if fmt != "zip":
        raise InvalidParamsError(f"fmt must be 'zip' or 'tar', got {fmt!r}")
    if bundle_size != 100:
        raise InvalidParamsError(
            "zip bundles only support bundle_size=100, got {}".format(
                bundle_size
            )
        )

    if base_dir is None:
        if not cfg.PATHS.get("working_dir", None):
            raise ValueError("Need a valid PATHS['working_dir']!")
        base_dir = os.path.join(cfg.PATHS["working_dir"], "per_glacier")

    # Same 100-glacier grouping as base_dir_to_tar, over .zip files
    bundles = {}
    src_dirs = set()
    for dirpath, _, filenames in os.walk(base_dir):
        for fname in sorted(filenames):
            if not fname.endswith(".zip"):
                continue
            rgi_id = fname[:-4]
            if not (len(rgi_id) in (14, 23) and "RGI" in rgi_id):
                continue
            bundle_name = f"{rgi_id[:-6]}.{rgi_id[-5:-2]}"
            region_dir = os.path.dirname(dirpath)
            if bundle_name not in bundles:
                bundles[bundle_name] = (region_dir, [])
            bundles[bundle_name][1].append(os.path.join(dirpath, fname))
            src_dirs.add(dirpath)

    to_delete = []
    for bundle_name, (region_dir, zip_paths) in sorted(bundles.items()):
        opath = os.path.join(region_dir, bundle_name + ".zip")
        with zipfile.ZipFile(
            opath, "w", zipfile.ZIP_STORED, allowZip64=True
        ) as zf:
            for zp in sorted(zip_paths):
                # bundle_name/<rgi_id>.zip, mirroring the tar bundles
                zf.write(zp, f"{bundle_name}/{os.path.basename(zp)}")
        if delete:
            to_delete.extend(zip_paths)

    for zp in to_delete:
        os.remove(zp)
    if delete:
        for d in src_dirs:
            if os.path.isdir(d) and not os.listdir(d):
                os.rmdir(d)


def _yaml_safe_load(stream):
    """Same as ``yaml.safe_load``, with the C parser if available.

    The C implementation is about 10 times faster than the python one, and
    the settings files are read and written at each task. yaml is an
    optional dependency: the classes are looked up at call time.
    """
    loader = getattr(yaml, 'CSafeLoader', None) or yaml.SafeLoader
    return yaml.load(stream, Loader=loader)


def _yaml_safe_dump(data, stream=None):
    """Same as ``yaml.safe_dump``, with the C emitter if available."""
    dumper = getattr(yaml, 'CSafeDumper', None) or yaml.SafeDumper
    return yaml.dump(data, stream, Dumper=dumper)


def _write_yaml_atomic(path, data, dump=None):
    """Write ``data`` to the yaml file ``path``.

    Writes a temporary file in the same directory and moves it in place. The
    move is atomic, so that another process reading the file at the same time
    sees the old or the new content, never a half-written file.

    ``dump`` is the yaml function to use, by default ``yaml.dump``.
    """
    if dump is None:
        dump = yaml.dump
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.'
                         f'{threading.get_ident()}.tmp')
    try:
        with open(tmp, 'w') as f:
            dump(data, f)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class YAMLFileObject(object):
    def __init__(self, path, allow_empty=True, always_reload_data=True):
        self.path = Path(path)
        self.allow_empty = allow_empty
        self.always_reload_data = always_reload_data
        self.data = self._load()

    def _load(self):
        if self.path.exists():
            with open(self.path, 'r') as f:
                return _yaml_safe_load(f) or {}
        elif not self.allow_empty:
            raise FileNotFoundError(self.path)
        return {}

    def _save(self):
        _write_yaml_atomic(self.path, self.data, dump=_yaml_safe_dump)

    @contextmanager
    def _locked(self):
        """Exclusive access to the yml files of this directory.

        Held during "read the file, change one key, write the file", so that
        two processes changing different keys of the same file do not lose
        each other's change. The lock is a file in the same directory and
        works between processes, whether they come from a multiprocessing
        pool, MPI or separate scripts. Do not nest: locking twice in the
        same thread would wait forever.
        """
        try:
            import fcntl
        except ImportError:
            # no fcntl on Windows: writes are still atomic, see _save
            yield
            return
        # 'a': creates the file if needed and gives a writable file
        # descriptor, which network file systems need for a lock
        with open(self.path.with_name('.yml.lock'), 'a') as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX)
                locked = True
            except OSError:
                # file system without lock support
                locked = False
            try:
                yield
            finally:
                if locked:
                    fcntl.flock(fh, fcntl.LOCK_UN)

    def _check_yaml_serializable(self, value):
        try:
            _yaml_safe_dump(value)
        except yaml.YAMLError as e:
            raise ValueError(f"Value '{value}' is not YAML serializable ({e})")

    def _to_native_type(self, value):
        if isinstance(value, (np.generic,)):
            return value.item()
        elif isinstance(value, dict):
            return {k: self._to_native_type(v) for k, v in value.items()}
        elif isinstance(value, list) or isinstance(value, np.ndarray):
            return [self._to_native_type(v) for v in value]
        return value

    def get(self, key):
        if self.always_reload_data:
            # to be always synced, if several objects work on the same file
            self.data = self._load()
        if key in self.data:
            return self.data[key]
        else:
            raise KeyError(f"Key '{key}' not found!")

    def set(self, key, value):
        self.update({key: value})

    def update(self, data, overwrite=True):
        """Store all keys and values of the dict ``data`` in the file.

        The file is written once. Keys of the file which are not in ``data``
        are kept, also if another process wrote them in the meantime.

        With ``overwrite=False`` a ValueError is raised if one of the keys
        is already in the file, and nothing is written.
        """
        data = {k: self._to_native_type(v) for k, v in data.items()}
        for value in data.values():
            self._check_yaml_serializable(value)
        with self._locked():
            # to be always synced, if several objects work on the same file
            self.data = self._load()
            if not overwrite:
                for k in data:
                    if k in self.data:
                        raise ValueError(
                            f"{k} present in {self.path.name}, use "
                            f"overwrite=True if you want to overwrite.")
            self.data.update(data)
            self._save()

    def setdefault(self, key, value):
        """Store ``value`` under ``key`` if the file has no such key yet.

        Returns the value which is in the file afterwards. If several
        processes call this at the same time, the first one writes and all
        of them get its value.
        """
        value = self._to_native_type(value)
        self._check_yaml_serializable(value)
        with self._locked():
            self.data = self._load()
            if key not in self.data:
                self.data[key] = value
                self._save()
            return self.data[key]

    def __getitem__(self, key):
        return self.get(key)

    def __setitem__(self, key, value):
        self.set(key, value)

    def __repr__(self):
        return repr(self.data)

    def __contains__(self, key):
        return key in self.data


def _same_param_value(a, b):
    """True if two parameter values are the same once written to a file."""

    def _norm(v):
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, (list, tuple, np.ndarray)):
            return [_norm(vv) for vv in v]
        if isinstance(v, dict):
            return {k: _norm(vv) for k, vv in v.items()}
        return v

    return _norm(a) == _norm(b)


def _remove_settings_file_without_data(path):
    """Delete a settings file which has nothing but its parent in it."""
    fobj = YAMLFileObject(path, allow_empty=True)
    with fobj._locked():
        try:
            data = fobj._load()
        except Exception:
            data = {}
        if set(data) <= {'parent_filesuffix'}:
            path.unlink()


class ModelSettings(YAMLFileObject):
    """The parameters of a glacier directory (``settings<filesuffix>.yml``).

    A parameter which is not in the file is read from the parent of the
    file. The chain is always the same: a settings file with a suffix has
    the settings file without suffix (``settings.yml``, the "root" file) as
    parent, possibly via other settings files with a suffix, and the parent
    of the root file is ``cfg.PARAMS``.

    The build parameters (``cfg.BUILD_PARAMS``) are the parameters the data
    in the directory depends on. They are handled by OGGM:

    - the first time a build parameter is read, its value in ``cfg.PARAMS``
      is recorded in the root file, with the name of the task which read it
      (under the key ``build_params_first_read_by``)
    - from then on, reading it raises an ``InvalidWorkflowError`` if
      ``cfg.PARAMS`` has another value than the recorded one
    - a build parameter cannot be written to the root file. The ones of
      ``cfg.BUILD_PARAMS_SETTINGS`` can be written to a settings file with
      a suffix, which then uses its own value.

    ``cfg.PARAMS['check_settings_against_params'] = False`` switches all
    of this off.
    """

    # where the root file keeps the name of the task which read a build
    # parameter first
    first_read_key = 'build_params_first_read_by'

    # the build parameters which are read each time a glacier directory is
    # opened (GlacierDirectory.__init__)
    creation_params = ('use_rgi_area', 'tidewater_type')

    def __init__(self, gdir, filesuffix='', parent_filesuffix=None,
                 reset_parent_filesuffix=False, allow_empty=True,
                 always_reload_data=True,
                 ):
        path = gdir.get_filepath('settings', filesuffix=filesuffix)

        super(ModelSettings, self).__init__(path, allow_empty=allow_empty,
                                            always_reload_data=always_reload_data,
                                            )
        self.filesuffix = filesuffix
        self.gdir = gdir
        self.is_root = filesuffix == ''
        # set if the file cannot be written to (see _get_build_param)
        self._read_only = False

        # The file to read from when a parameter is not in this file
        if self.is_root:
            if parent_filesuffix not in [None, 'cfg.PARAMS']:
                raise InvalidWorkflowError(
                    "The parent of the settings file without suffix "
                    "(settings.yml) is always cfg.PARAMS, you provided "
                    f"parent_filesuffix='{parent_filesuffix}'.")
            parent_filesuffix = 'cfg.PARAMS'
        elif parent_filesuffix == 'cfg.PARAMS':
            raise InvalidWorkflowError(
                f"settings{filesuffix}.yml: a settings file with a suffix "
                "cannot have cfg.PARAMS as parent. Its parent is the "
                "settings file without suffix (parent_filesuffix='', the "
                "default) or another settings file with a suffix.")
        elif parent_filesuffix == filesuffix:
            raise InvalidWorkflowError(
                f"settings{filesuffix}.yml cannot be its own parent.")

        if 'parent_filesuffix' not in self.data:
            # setdefault: if another process creates the file at the same
            # time, both end up with the same parent
            default = '' if parent_filesuffix is None else parent_filesuffix
            try:
                YAMLFileObject.setdefault(self, 'parent_filesuffix', default)
            except OSError:
                # a directory we cannot write to can still be read
                self.data['parent_filesuffix'] = default

        if self.is_root:
            if self.data['parent_filesuffix'] != 'cfg.PARAMS':
                raise InvalidWorkflowError(
                    f"{gdir.rgi_id}: the parent of settings.yml should be "
                    "cfg.PARAMS, but the file has parent_filesuffix="
                    f"'{self.data['parent_filesuffix']}'.")
        elif self.data['parent_filesuffix'] == 'cfg.PARAMS':
            # Files written by development versions of OGGM (2026)
            log.warning(f"({gdir.rgi_id}) settings{filesuffix}.yml has "
                        "cfg.PARAMS as parent, which is no longer possible "
                        "for a settings file with a suffix. Its parent is "
                        "now settings.yml.")
            try:
                YAMLFileObject.update(self, {'parent_filesuffix': ''})
            except OSError:
                self.data['parent_filesuffix'] = ''

        if (isinstance(parent_filesuffix, str) and
                self.data['parent_filesuffix'] != parent_filesuffix):
            if not reset_parent_filesuffix:
                raise InvalidWorkflowError(
                    f"Current parent_filesuffix="
                    f"{self.data['parent_filesuffix']}, you provided "
                    f"{parent_filesuffix}. If you want to set a new value "
                    f"you can use reset_parent_filesuffix=True")
            else:
                self._refuse_cycle_of_parents(parent_filesuffix)
                YAMLFileObject.update(
                    self, {'parent_filesuffix': parent_filesuffix})

        if self.is_root:
            # not a copy: a change of cfg.PARAMS after the directory was
            # opened is seen by the next read
            self.defaults = cfg.PARAMS
        else:
            parent = self.data['parent_filesuffix']
            self.defaults = ModelSettings(gdir,
                                          filesuffix=parent,
                                          # check if the parent exists.
                                          # settings.yml is created when
                                          # needed, like everywhere else
                                          allow_empty=parent == '',
                                          always_reload_data=always_reload_data,
                                          )

    def _refuse_cycle_of_parents(self, parent_filesuffix):
        """Raise if this file is among the parents of its new parent."""
        chain = [self.filesuffix]
        suffix = parent_filesuffix
        while suffix not in ['', 'cfg.PARAMS']:
            chain.append(suffix)
            if suffix == self.filesuffix:
                names = ' -> '.join(f'settings{c}.yml' for c in chain)
                raise InvalidWorkflowError(
                    f"{self.gdir.rgi_id}: settings{parent_filesuffix}.yml "
                    f"cannot be the parent of settings{self.filesuffix}.yml"
                    f", because settings{self.filesuffix}.yml is one of "
                    f"its own parents ({names}).")
            path = self.gdir.get_filepath('settings', filesuffix=suffix)
            if not os.path.exists(path):
                # the usual error is raised when the parent is opened
                break
            parent = YAMLFileObject(path, allow_empty=False)
            suffix = parent.data.get('parent_filesuffix', '')

    def _start_recording(self):
        """Mark settings.yml: the build parameters are recorded from now on.

        Called when a glacier directory is created. In a directory without
        this mark (built by an earlier OGGM version, or with the recording
        switched off) nothing is recorded or checked: a record started
        later would contain the current values of cfg.PARAMS, not the ones
        the directory was built with.
        """
        if cfg.PARAMS.get('check_settings_against_params', True):
            YAMLFileObject.setdefault(self, self.first_read_key, {})

    def _check_build_params(self):
        """Are the build parameters recorded and checked here?"""
        if not cfg.PARAMS.get('check_settings_against_params', True):
            return False
        root = self
        while not root.is_root:
            root = root.defaults
        return self.first_read_key in root.data

    def get(self, key):
        if self.always_reload_data:
            # to be always synced, if several objects work on the same file
            self.data = self._load()

        is_build_param = (key in cfg.BUILD_PARAMS and
                          self._check_build_params())

        if key in self.data:
            if is_build_param:
                if self.is_root:
                    return self._get_build_param(key)
                if key in cfg.BUILD_PARAMS_GDIR:
                    raise InvalidWorkflowError(
                        self._refused_msg(key, in_file=True))
            return self.data[key]

        if self.is_root:
            # the following is for backwards compatibility
            if key in ['bias', 'melt_f', 'prcp_fac', 'temp_bias',
                       'mb_global_params', 'baseline_climate_source']:
                # this is for backwards compatibility when mb_calib files was used
                try:
                    return self.gdir.read_json('mb_calib')[key]
                except FileNotFoundError:
                    pass

            if key in ['inversion_glen_a', 'inversion_fs', 'calving_water_level',
                       ]:  # TODO: add calving variables
                # this is for backwards compatibility when some parameters were
                # stored in the diagnostics
                try:
                    return self.gdir.get_diagnostics()[key]
                except KeyError:
                    pass

            if is_build_param:
                return self._get_build_param(key)

        # We try to get the parameter from the parent
        if self.is_root and key in cfg.DEPRECATED_PARAM_NAMES:
            # the parameter of one glacier, not a global one: there is no value
            # before the task has run (reading it from cfg.PARAMS would give
            # the default, which has another name now)
            raise KeyError(f"Key '{key}' not found!")
        if self.is_root and key in cfg.DEPRECATED_PARAMS:
            # no longer a parameter: there is a value only if the user has
            # set it (reading it from cfg.PARAMS would give a warning and
            # the former default)
            value = cfg.deprecated_param(key)
            if value is None:
                raise KeyError(f"Key '{key}' not found!")
            return value
        try:
            return self.defaults[key]
        except KeyError:
            raise KeyError(f"Key '{key}' not found!")

    def _get_build_param(self, key):
        """Value of a build parameter, recorded and checked (root file)."""
        try:
            value = cfg.PARAMS[key]
        except KeyError:
            raise KeyError(f"Key '{key}' not found!")

        if key in self.data:
            recorded = self.data[key]
        elif self._read_only:
            return value
        else:
            running = getattr(self.gdir, '_running_tasks', None)
            task = running[-1] if running else ''
            try:
                recorded = self._record_build_param(key, value, task)
            except OSError as err:
                # A directory we cannot write to (read-only file system,
                # no permission) can still be read
                log.debug(f'({self.gdir.rgi_id}) could not record {key} in '
                          f'settings.yml: {err}')
                self._read_only = True
                return value

        if not _same_param_value(recorded, value):
            raise BuildParamsMismatchError(self._mismatch_msg(key, recorded,
                                                              value))
        return value

    def _record_build_param(self, key, value, task):
        """Write a build parameter to the file, if it is not there yet.

        Returns the value which is in the file afterwards: if several
        processes read the parameter for the first time together, the first
        one writes and all of them get its value.
        """
        value = self._to_native_type(value)
        self._check_yaml_serializable(value)
        with self._locked():
            self.data = self._load()
            if key not in self.data:
                self.data[key] = value
                self.data.setdefault(self.first_read_key, {})[key] = task
                self._save()
            return self.data[key]

    def _mismatch_msg(self, key, recorded, value):
        task = self.data.get(self.first_read_key, {}).get(key)
        if key in self.creation_params:
            # used when the directory is created, and read again each time
            # it is opened: there is no earlier state to start from
            msg = (f"{self.gdir.rgi_id}: this glacier directory was created "
                   f"with {key}={recorded!r}, but cfg.PARAMS['{key}'] is "
                   f"{value!r}. This parameter can only be chosen when a "
                   "glacier directory is created from the glacier outlines: "
                   f"set cfg.PARAMS['{key}'] = {recorded!r} to work with "
                   "this directory, or create a new glacier directory from "
                   "the outlines (not from a preprocessed level) with "
                   f"cfg.PARAMS['{key}'] = {value!r}.")
        else:
            if task:
                used_by = f' (first used by the task {task})'
                before = 'this task'
            else:
                used_by = ''
                before = 'this parameter is used'
            msg = (f"{self.gdir.rgi_id}: this glacier directory was built "
                   f"with {key}={recorded!r}{used_by}, but "
                   f"cfg.PARAMS['{key}'] is {value!r}. Set "
                   f"cfg.PARAMS['{key}'] = {recorded!r} to work with this "
                   "directory, or start again from a directory built "
                   f"before {before}.")
        if key in cfg.BUILD_PARAMS_SETTINGS:
            msg += (" To use another value in the same directory, write it "
                    "to a settings file with a suffix "
                    "(gdir.create_new_settings).")
        others = []
        for k in sorted(cfg.BUILD_PARAMS):
            if k == key or k not in self.data or k not in cfg.PARAMS:
                continue
            if not _same_param_value(self.data[k], cfg.PARAMS[k]):
                others.append(f"{k} ({self.data[k]!r}, cfg.PARAMS: "
                              f"{cfg.PARAMS[k]!r})")
        if others:
            msg += (" Other recorded parameters which differ from "
                    "cfg.PARAMS: " + ', '.join(others) + '.')
        return msg

    def _refused_msg(self, key, in_file=False):
        if in_file:
            msg = f"settings{self.filesuffix}.yml contains `{key}`, but "
        else:
            msg = f"Cannot write `{key}` to settings{self.filesuffix}.yml: "
        msg = f"{self.gdir.rgi_id}: " + msg
        if key == self.first_read_key:
            return msg + "this key is managed by OGGM."
        if key in cfg.BUILD_PARAMS_GDIR:
            return msg + (
                "it is a parameter the glacier directory itself is built "
                "with (cfg.BUILD_PARAMS_GDIR). It is recorded by OGGM in "
                "settings.yml when it is first used and cannot be changed "
                f"afterwards. Set cfg.PARAMS['{key}'] before the task which "
                "uses it, in a new glacier directory or one built before "
                "this task.")
        return msg + (
            "it is a build parameter (cfg.BUILD_PARAMS_SETTINGS). It is "
            "recorded by OGGM in settings.yml when it is first used and "
            f"cannot be changed afterwards. Set cfg.PARAMS['{key}'] before "
            "the task which uses it, or write it to a settings file with a "
            "suffix (gdir.create_new_settings) to use another value in the "
            "same glacier directory.")

    def _refuse_build_params(self, data):
        """Raise if ``data`` has keys which cannot be written to this file."""
        if self.first_read_key in data:
            raise InvalidWorkflowError(self._refused_msg(self.first_read_key))
        if not self._check_build_params():
            return
        keys = [k for k in data if k in cfg.BUILD_PARAMS]
        if not keys:
            return
        if self.is_root:
            # writing the value which is recorded already changes nothing
            self.data = self._load()
            keys = [k for k in keys if not (
                k in self.data and _same_param_value(self.data[k], data[k]))]
        else:
            keys = [k for k in keys if k in cfg.BUILD_PARAMS_GDIR]
        if keys:
            raise InvalidWorkflowError(self._refused_msg(keys[0]))

    def update(self, data, overwrite=True):
        self._refuse_build_params(data)
        super(ModelSettings, self).update(data, overwrite=overwrite)

    def setdefault(self, key, value):
        self._refuse_build_params({key: value})
        return super(ModelSettings, self).setdefault(key, value)

    def __repr__(self):
        return ("filesuffix: "
                f"{self.filesuffix if self.filesuffix != '' else 'None'}\n"
                f"data: {repr(self.data)}")


class Observations(YAMLFileObject):
    def __init__(self, gdir, filesuffix='', allow_empty=True,
                 always_reload_data=True,
                 ):
        path = gdir.get_filepath('observations', filesuffix=filesuffix)

        super(Observations, self).__init__(path, allow_empty=allow_empty,
                                           always_reload_data=always_reload_data,
                                           )

        self.filesuffix = filesuffix
        self.gdir = gdir

    def __repr__(self):
        return ("filesuffix: "
                f"{self.filesuffix if self.filesuffix != '' else 'None'}\n"
                f"data: {repr(self.data)}")


def compile_settings(gdirs, keys, filesuffix=''):
    """Compile parameter values from settings files across one or more glacier
    directories into a single DataFrame.

    Parameters
    ----------
    gdirs : :py:class:`oggm.GlacierDirectory` or list thereof
        The glacier directory or directories to read settings from.
    keys : str or list
        The parameter name(s) to retrieve from each settings file.
    filesuffix : str or list of str
        The filesuffix or list of filesuffixes identifying the settings files
        to read from. Defaults to the default ``settings.yml`` (empty string).

    Returns
    -------
    pandas.DataFrame
        A DataFrame with one row per (gdir, filesuffix) combination. Columns
        include ``rgi_id``, ``filesuffix``, and one column per requested
        parameter.
    """
    if not isinstance(gdirs, list):
        gdirs = [gdirs]

    if not isinstance(filesuffix, list):
        filesuffix = [filesuffix]

    data = []
    for gdir in gdirs:
        for suffix in filesuffix:
            out = {'rgi_id': gdir.rgi_id}
            out.update(gdir.read_settings(
                keys, filesuffix=suffix))
            data.append(out)

    return pd.DataFrame(data)


def create_new_settings(gdirs, filesuffix, data=None,
                        parent_filesuffix=None, ignore_existing=False,
                        overwrite=False, **kwargs):
    """Create a new settings file for each glacier directory in a list.

    Convenience wrapper around :py:meth:`GlacierDirectory.create_new_settings`
    that applies the same settings file to multiple glacier directories at
    once.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory`
        The glacier directories to create settings files for.
    filesuffix : str
        Identifier for the new settings file. Use an empty string for the
        default ``settings.yml``.
    data : dict, optional
        Parameters to store in the new file.
    parent_filesuffix : str, optional
        The filesuffix of the settings file to use as a fallback when a
        parameter is not found in this file. Defaults to ``''``, the
        settings file without suffix (``settings.yml``), which itself falls
        back to ``cfg.PARAMS``.
    ignore_existing : bool
        If False (default), raises an error if the file already exists.
        If True, adds ``data`` to the existing file.
    overwrite : bool
        If False (default), raises an error if any key in ``data`` is already
        present in the file. If True, existing values are overwritten silently.
    """
    for gdir in gdirs:
        try:
            gdir.create_new_settings(filesuffix=filesuffix,
                                     data=data,
                                     parent_filesuffix=parent_filesuffix,
                                     ignore_existing=ignore_existing,
                                     overwrite=overwrite,
                                     **kwargs)
        except InvalidWorkflowError:
            # (a ValueError as well: the message names the glacier already)
            raise
        except ValueError as e:
            raise ValueError(f"{gdir.rgi_id}: {e}")
