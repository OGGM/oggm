"""Wrappers for the single tasks, multi processor handling."""
# Built ins
import json
import logging
import os
import re
import shutil
import warnings
import tarfile
import multiprocessing
import zipfile
from collections.abc import Sequence

# External libs
import numpy as np
import pandas as pd
import xarray as xr
from scipy import optimize as optimization

# Locals
import oggm
from oggm import cfg, tasks, utils
from oggm.core import centerlines, flowline, climate, gis
from oggm.exceptions import InvalidParamsError, InvalidWorkflowError
from oggm.utils import global_task, entity_task
from oggm.utils._workflow import _entity_rgi_id, _split_intersects
from oggm.utils._downloads import _prepro_border_or_default

# MPI
try:
    import oggm.mpi as ogmpi
    _have_ogmpi = True
except ImportError:
    _have_ogmpi = False

# Module logger
log = logging.getLogger(__name__)

# Highest sliding parameter tried by the Glen A calibrations when the
# glaciers are too thick even at the highest A (Oerlemans, 1997)
FALLBACK_INVERSION_FS = 5.7e-20

# Default reference volume tables ("IceBoost v2") used by
# calibrate_inversion_from_ref_table, one parquet file per RGI version /
# subtype (RGI6, RGI7 glaciers '7G', RGI7 complexes '7C')
ICEBOOST_V2_BASE_URL = ('https://cluster.klima.uni-bremen.de/~oggm/'
                        'ice_thickness/iceboost_v2/')
ICEBOOST_V2_FILES = {
    '6': 'iceboostv2_compiled_rgi62_v20261116.parquet',
    '7G': 'iceboostv2_compiled_rgi70G_v20261116.parquet',
    '7C': 'iceboostv2_compiled_rgi70C_v20261116.parquet',
}

# Farinotti et al. (2019) consensus (ITMIX) reference volume table (RGI6 only)
CONSENSUS_REF_TABLE_URL = ('https://cluster.klima.uni-bremen.de/~oggm/g2ti/'
                           'rgi62_itmix_df_v20260617.parquet')

# Multiprocessing Pool
_mp_manager = None
_mp_pool = None


def _init_pool_globals(_cfg_contents, global_lock, logging_level=None):
    if logging_level is not None:
        cfg.set_logging_config()
        logging.getLogger().setLevel(logging_level)
    cfg.unpack_config(_cfg_contents, pool_worker=True)
    utils.set_lock(global_lock)


def init_mp_pool(reset=False):
    """Necessary because at import time, cfg might be uninitialized"""
    global _mp_manager, _mp_pool
    if _mp_pool and _mp_manager and not reset:
        return _mp_pool

    cfg.CONFIG_MODIFIED = False
    if _mp_pool:
        _mp_pool.terminate()
        _mp_pool.join()  # wait for workers to exit before shutting down manager
        _mp_pool = None
    if _mp_manager:
        cfg.set_manager(None)
        _mp_manager.shutdown()
        _mp_manager = None

    if cfg.PARAMS['use_mp_spawn']:
        mp = multiprocessing.get_context('spawn')
    else:
        mp = multiprocessing

    _mp_manager = mp.Manager()

    cfg.set_manager(_mp_manager)
    cfg_contents = cfg.pack_config()

    global_lock = _mp_manager.Lock()

    # Forked workers inherit the logging setup of the main process (including
    # handlers added by the user). The others (spawn, and forkserver which is
    # the default on Linux since Python 3.14) start without any.
    logging_level = None
    if mp.get_start_method() != 'fork':
        logging_level = logging.getLogger().level

    mpp = cfg.PARAMS['mp_processes']
    _mp_pool = mp.Pool(mpp, initializer=_init_pool_globals,
                       initargs=(cfg_contents, global_lock, logging_level))
    return _mp_pool


def _merge_dicts(*dicts):
    r = {}
    for d in dicts:
        r.update(d)
    return r


class _pickle_copier(object):
    """Pickleable alternative to functools.partial,
    Which is not pickleable in python2 and thus doesn't work
    with Multiprocessing."""

    def __init__(self, func, kwargs):
        self.call_func = func
        self.out_kwargs = kwargs

    def _call_internal(self, call_func, gdir, kwargs):
        # If the function is None, assume gdir is tuple with task function
        if not call_func:
            call_func, gdir = gdir

        # Merge main kwargs with per-task kwargs
        kwargs = _merge_dicts(self.out_kwargs, kwargs)

        # If gdir is a sequence, again assume it's a tuple with per-gdir kwargs.
        if isinstance(gdir, Sequence) and not isinstance(gdir, str):
            gdir, gdir_kwargs = gdir
            kwargs.update(gdir_kwargs)

        return call_func(gdir, **kwargs)

    def __call__(self, arg):
        res = None
        for func in self.call_func:
            func, kwargs = func
            res = self._call_internal(func, arg, kwargs)
        return res


def reset_multiprocessing():
    """Reset multiprocessing state

    Call this if you changed configuration parameters mid-run and need them to
    be re-propagated to child processes.
    """
    global _mp_pool, _mp_manager
    if _mp_pool:
        _mp_pool.terminate()
        _mp_pool.join()  # wait for workers to fully exit
        _mp_pool = None
    if _mp_manager:
        # next test should start with clean state
        cfg.set_manager(None)
        _mp_manager.shutdown()
        _mp_manager = None
    cfg.CONFIG_MODIFIED = False


def execute_entity_task(task, gdirs, **kwargs):
    """Execute a task on gdirs.

    If you asked for multiprocessing, it will do it.

    If ``task`` has more arguments than `gdir` they have to be keyword
    arguments.

    Parameters
    ----------
    task : function or sequence of functions
         The entity task(s) to apply.
         Can be None, in which case each gdir is expected to be a tuple of (task, gdir).
         When passing a sequence, each item can also optionally be a tuple of (task, dictionary).
         In this case the dictionary items will be passed to the task as kwargs.
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        The glacier directories to process.
        Each individual gdir can optionally be a tuple of (gdir, dictionary).
        In this case, the values in the dictionary will be passed to the task as
        keyword arguments for that specific gdir.

    Returns
    -------
    List of results from task. Last task if a list of tasks was given.
    Tasks declared with ``@entity_task(log, workflow_return_value=False)``
    (the ``run_*`` tasks, whose model objects are expensive to keep around)
    return a list of ``None`` instead - pass ``return_value=True`` to get
    them anyway.
    """

    # Normalize task into list of tuples for simplicity
    if not isinstance(task, Sequence):
        task = [task]
    tasks = []
    for t in task:
        if isinstance(t, tuple):
            tasks.append(t)
        else:
            tasks.append((t, {}))

    # Reject global tasks
    for t in tasks:
        if t[0].__dict__.get('is_global_task', False):
            raise InvalidWorkflowError('execute_entity_task cannot be used on '
                                       'global tasks.')

    # Some tasks return objects which are useless here but expensive to keep
    # around (the run_* tasks return the full model, mass balance model
    # included). With multiprocessing these are pickled back to the main
    # process and stored in a list of one element per glacier - for large
    # regions this alone is enough to run out of memory. Unless the caller
    # explicitly asked for the values, we tell those tasks not to return
    # anything. This is decided per task and applied with and without
    # multiprocessing, so that the outcome does not depend on it.
    if 'return_value' not in kwargs:
        for i, (t, t_kwargs) in enumerate(tasks):
            if getattr(t, 'workflow_return_value', True):
                continue
            if 'return_value' in t_kwargs:
                continue
            # copy: the dict may belong to the caller
            tasks[i] = (t, _merge_dicts(t_kwargs, {'return_value': False}))

    # Should be iterable
    gdirs = utils.tolist(gdirs)
    ng = len(gdirs)
    if ng == 0:
        log.workflow('Called execute_entity_task on 0 glaciers. Returning...')
        return

    log.workflow('Execute entity tasks [%s] on %d glaciers',
                 ', '.join([t[0].__name__ for t in tasks]), ng)

    pc = _pickle_copier(tasks, kwargs)

    if _have_ogmpi:
        if ogmpi.OGGM_MPI_COMM is not None:
            return ogmpi.mpi_master_spin_tasks(pc, gdirs)

    if cfg.PARAMS['use_multiprocessing'] and ng > 1:
        mppool = init_mp_pool(cfg.CONFIG_MODIFIED)
        out = mppool.map(pc, gdirs, chunksize=1)
    else:
        if ng > 3:
            log.workflow('WARNING: you are trying to run an entity task on '
                         '%d glaciers with multiprocessing turned off. OGGM '
                         'will run faster with multiprocessing turned on.', ng)
        out = [pc(gdir) for gdir in gdirs]

    return out


def execute_parallel_tasks(gdir, tasks):
    """Execute a list of task on a single gdir (experimental!).

    This is useful when running a non-sequential list of task on a gdir,
    mostly for e.g. different experiments with different output files.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
         the directory to process.
    tasks : list
         the the list of entity tasks to apply.
         Optionally, each list element can be a tuple, with the first element
         being the task, and the second element a dict that
         will be passed to the task function as ``**kwargs``.
    """

    pc = _pickle_copier(None, {})

    _tasks = []
    for task in tasks:
        kwargs = {}
        if isinstance(task, Sequence):
            task, kwargs = task
        _tasks.append((task, (gdir, kwargs)))

    if _have_ogmpi:
        if ogmpi.OGGM_MPI_COMM is not None:
            ogmpi.mpi_master_spin_tasks(pc, _tasks)
            return

    if cfg.PARAMS['use_multiprocessing']:
        mppool = init_mp_pool(cfg.CONFIG_MODIFIED)
        mppool.map(pc, _tasks, chunksize=1)
    else:
        for task, (gd, kw) in _tasks:
            task(gd, **kw)


def _peek_level_manifest(tar_base: str, rgi_id: str, label: str) -> dict | None:
    """Read a glacier's level manifest from inside a cached bundle.

    Parameters
    ----------
    tar_base : str
        Path to the cached bundle file, a tar or a zip.
        Also the glacier's own zip (``{rgi_id}.zip``), when it was fetched
        alone out of a zip bundle.
    rgi_id : str
        The glacier's RGI ID.
    label : str
        The label of the manifest to read, e.g. ``"L3"``.

    Returns
    -------
    dict | None
        The parsed ``{label}.manifest.json`` of the glacier's member
        archive, or None for legacy (pre-manifest) bundles.
    """
    bundle_dir = os.path.basename(tar_base)
    if bundle_dir == f"{rgi_id}.zip":
        # the glacier's own zip
        try:
            with zipfile.ZipFile(tar_base) as inner:
                with inner.open(f"{rgi_id}/{label}.manifest.json") as mf:
                    return json.load(mf)
        except (KeyError, zipfile.BadZipFile, OSError):
            return None
    if bundle_dir.endswith((".tar", ".zip")):
        bundle_dir = bundle_dir[:-4]
    if tar_base.endswith(".zip"):
        # zip-of-zip bundle; member names always use '/'
        try:
            with zipfile.ZipFile(tar_base) as outer:
                with outer.open(f"{bundle_dir}/{rgi_id}.zip") as fobj:
                    with zipfile.ZipFile(fobj) as inner:
                        with inner.open(f"{rgi_id}/{label}.manifest.json") as mf:
                            return json.load(mf)
        # KeyError means a bundle without a manifest
        # BadZipFile means a possible truncated download
        except (KeyError, zipfile.BadZipFile, OSError):
            return None
    try:
        with tarfile.open(tar_base, "r") as tf:
            member = tf.getmember(os.path.join(bundle_dir, rgi_id + ".tar.gz"))
            with tf.extractfile(member) as fobj:
                with tarfile.open(fileobj=fobj, mode="r:gz") as inner:
                    mf = inner.extractfile(
                        os.path.join(rgi_id, f"{label}.manifest.json")
                    )
                    if mf is None:
                        return None
                    with mf:
                        return json.load(mf)
    # KeyError means a legacy, pre-manifest bundle
    # ReadError means a possible truncated download
    except (KeyError, tarfile.ReadError, OSError):
        return None


def _layered_level_tars(
    tar_base: str,
    rgi_id: str,
    label: str,
    base_url: str | None,
    locate,
    source: str | None = None,
) -> tuple[list[str], dict[str, str | None]]:
    """Gets the bundle tars to layer for a glacier, root first.

    A delta names its parent, which may live in another tree. This
    method walks through links until it reaches a standalone level
    (e.g. the L1 root). A legacy (cumulative) bundle has no manifest, so
    it is the only tar.

    .. important::
        This doesn't check artefact ids. `_finalize_merged_dir` does
        that after the tars are layered.

    Parameters
    ----------
    tar_base : str
        Path to the bundle tar of the requested label.
    rgi_id : str
        The glacier's RGI ID.
    label : str
        The requested label, e.g. ``"L3"``.
    base_url : str | None
        Base URL of the tree holding ``tar_base``. A parent link of None
        resolves to the tree of the manifest holding it.
    locate : callable
        ``locate(base_url, label)`` returns the path to a bundle tar and
        the tree root it was found in.
    source : str | None, optional
        Tree root of ``tar_base``. Defaults to ``base_url``.

    Returns
    -------
    tuple[list[str], dict[str, str | None]]
        The bundle tars to layer, root first, and the tree root each
        label was fetched from.
    """

    tars = [tar_base]
    sources = {label: source or base_url}
    m = _peek_level_manifest(tar_base, rgi_id, label)
    while m and m.get("kind") == "delta" and m.get("parent"):
        p = m["parent"]
        base_url = p["base_url"] or base_url  # null = this manifest's tree
        path, sources[p["label"]] = locate(base_url, p["label"])
        tars.append(path)
        m = _peek_level_manifest(path, rgi_id, p["label"])
    return tars[::-1], sources


def _stamp_fetched_from(dirpath: str, sources: dict[str, str | None]):
    """Records in each layer's manifest the tree root it came from.

    Runs after the tars are layered, so that `_finalize_merged_dir`
    checks the manifests as they were published. Legacy directories are
    skipped because they have no manifest.
    """
    for label, src in sources.items():
        fp = os.path.join(dirpath, f"{label}.manifest.json")
        if not os.path.isfile(fp):
            continue
        with open(fp) as f:
            m = json.load(f)
        m["fetched_from"] = src
        with open(fp, "w") as f:
            json.dump(m, f, indent=2)


def _member_tars(tars, rgi_id):
    """Per-glacier member paths of bundles, as one path if alone.

    A glacier's own zip, fetched alone out of a zip bundle, is its own
    member path.
    """
    out = [
        tb if os.path.basename(tb) == rgi_id + ".zip" else
        os.path.join(
            tb[:-4], rgi_id + (".zip" if tb.endswith(".zip") else ".tar.gz")
        )
        for tb in tars
    ]
    return out[0] if len(out) == 1 else out


def _prepro_rgi_version_of(rgi_ids):
    """The RGI version of the preprocessed directories, from the ids.

    The deprecated ``cfg.PARAMS['rgi_version']`` wins if the user has set
    it.
    """
    version = cfg.deprecated_param('rgi_version')
    if version is not None:
        return version
    versions = {utils.prepro_rgi_version_from_id(rid) for rid in rgi_ids}
    if len(versions) != 1:
        raise InvalidParamsError('The glacier ids are from several RGI '
                                 f'versions ({sorted(versions)}): cannot '
                                 'find `prepro_rgi_version`.')
    return versions.pop()


def gdir_from_prepro(entity, from_prepro_level=None,
                     prepro_border=None, prepro_rgi_version=None,
                     base_url=None, single_ids=None):
    """A glacier directory from a preprocessed level.

    The glaciers listed in ``single_ids`` are fetched alone out of their
    bundles, if the dataset allows it (see ``utils.get_prepro_gdir``). The
    bundles of the others are downloaded whole.
    """

    rid = _rgi_id_of(entity)
    prepro_border = _prepro_border_or_default(prepro_border)
    if prepro_rgi_version is None:
        prepro_rgi_version = _prepro_rgi_version_of([rid])
    single = single_ids is not None and rid in single_ids

    tar_base = utils.get_prepro_gdir(prepro_rgi_version, rid, prepro_border,
                                     from_prepro_level, base_url=base_url,
                                     single=single)

    # Legacy bundles without manifest are cumulative so one fetch is enough
    tars, sources = _layered_level_tars(
        tar_base,
        rid,
        f'L{from_prepro_level}',
        base_url,
        lambda url, lbl: (
            utils.get_prepro_gdir(
                prepro_rgi_version, rid, prepro_border, lbl[1:], base_url=url,
                single=single,
            ),
            url,
        ),
    )
    gdir = oggm.GlacierDirectory(entity, from_tar=_member_tars(tars, rid))
    _stamp_fetched_from(gdir.dir, sources)
    return gdir


def gdir_from_tar(entity, from_tar, base_url=None, prepro_border=None,
                  prepro_rgi_version=None):

    rgi_id = _rgi_id_of(entity)

    # The region dir, the new 100-glacier bundle name and the old
    # 1000-glacier bundle name use the same slices for RGI6 and RGI7.
    # TODO: add support for bundle sizes of 10 and 1
    region = rgi_id[:-6]
    new_bundle = f"{region}.{rgi_id[-5:-2]}"

    def locate(level_dir):
        for path in (
            os.path.join(level_dir, region, new_bundle + ".zip"),
            os.path.join(level_dir, region, new_bundle + ".tar"),
            os.path.join(level_dir, region, rgi_id[:-3] + ".tar"),
        ):
            if os.path.exists(path):
                return path
        raise FileNotFoundError(
            "Cannot find bundle for {} in {}".format(rgi_id, level_dir)
        )

    tar_base = locate(from_tar)
    # A parent in this local tree (so a null link) is a sibling folder,
    # otherwise it comes from `base_url`. A chunked run writes L3 and L4
    # to disk, whilst only L1 and L2 are published.
    root, name = os.path.split(os.path.normpath(from_tar))
    # A `<tree>/RGIxx/b_yyy/<label>` layout is recorded as `<tree>`, so
    # that it reads like a `base_url`. Other layouts keep `root`.
    tree, b_dir = os.path.split(root)
    local_source = root
    if re.fullmatch(r"b_\d{3}", b_dir) and os.path.basename(tree).startswith(
        "RGI"
    ):
        local_source = os.path.dirname(tree)

    def locate_label(url, lbl):
        if url is None:
            try:
                return locate(os.path.join(root, lbl)), local_source
            except FileNotFoundError:
                if base_url is None:
                    raise
            url = base_url
        # A parent which is not in this tree: the version is the one of
        # the glacier, and the border the one of the tree
        border, version = prepro_border, prepro_rgi_version
        if re.fullmatch(r"b_\d{3}", b_dir) and os.path.basename(
                tree).startswith("RGI"):
            # the same dataset as the local tree
            border = int(b_dir[2:]) if border is None else border
            version = version or os.path.basename(tree)[3:]
        path = utils.get_prepro_gdir(
            version or _prepro_rgi_version_of([rgi_id]),
            rgi_id,
            _prepro_border_or_default(border),
            lbl[1:],
            base_url=url,
        )
        return path, url

    # A folder without its own manifest (e.g. L3a) loads as one tar
    tars, sources = _layered_level_tars(
        tar_base, rgi_id, name, None, locate_label, source=local_source
    )
    gdir = oggm.GlacierDirectory(entity, from_tar=_member_tars(tars, rgi_id))
    _stamp_fetched_from(gdir.dir, sources)
    return gdir


def _check_rgi_input(rgidf=None, err_on_lvl2=False):
    """Complain if the input has duplicates."""

    if rgidf is None:
        return

    msg = ('You have glaciers with connectivity level 2 in your list. '
           'OGGM does not provide pre-processed directories for these.')

    # Check if dataframe or list of strs
    is_dataframe = isinstance(rgidf, pd.DataFrame)
    if is_dataframe:
        try:
            rgi_ids = rgidf.RGIId
            # if dataframe we can also check for connectivity
            if 'Connect' in rgidf and np.any(rgidf['Connect'] == 2):
                if err_on_lvl2:
                    raise RuntimeError(msg)
        except AttributeError:
            # RGI7
            rgi_ids = rgidf.rgi_id
    else:
        rgi_ids = utils.tolist(rgidf)
        # Check for Connectivity level 2 here as well
        not_good_ids = pd.read_csv(utils.get_demo_file('rgi6_ids_conn_lvl2.csv'),
                                   index_col=0)
        try:
            if err_on_lvl2 and len(not_good_ids.loc[rgi_ids]) > 0:
                raise RuntimeError(msg)
        except KeyError:
            # Were good
            pass

    u, c = np.unique(rgi_ids, return_counts=True)
    if len(u) < len(rgi_ids):
        raise InvalidWorkflowError('Found duplicates in the list of '
                                   'RGI IDs: {}'.format(u[c > 1]))


# With fewer glaciers than this in a 100-glacier bundle, each is fetched
# alone out of the bundle instead of downloading the bundle
_SINGLE_FETCH_MAX = 10


def _single_fetch_ids(entities):
    """The glaciers to fetch alone out of their bundles.

    Fetching one glacier takes three requests and its own size, a bundle
    one request and the size of 100 glaciers: for a few glaciers of a
    bundle the first is cheaper, and what tutorials and single-glacier
    studies need. Only datasets with zip bundles allow it.
    """
    rids = [_rgi_id_of(e) for e in entities]
    # the 100-glacier bundle of each glacier, e.g. RGI60-07.000
    bundles = [f"{rid[:-6]}.{rid[-5:-2]}" for rid in rids]
    counts = pd.Series(bundles).value_counts()
    return frozenset(rid for rid, b in zip(rids, bundles)
                     if counts[b] < _SINGLE_FETCH_MAX)


def _rgi_id_of(entity):
    """The RGI id of a single entity.

    `entity` is either a row of an RGI dataframe - RGI6 has the id in `RGIId`
    and RGI7 in `rgi_id` - or already the id itself.
    """

    if isinstance(entity, pd.Series):
        try:
            return entity.RGIId
        except AttributeError:
            # RGI7
            return entity.rgi_id
    return entity


def _rgi_ids_of(rgidf):
    """The RGI ids of a dataframe (RGI6 or RGI7) or of a list of ids."""

    if isinstance(rgidf, pd.DataFrame):
        try:
            return np.asarray(rgidf.RGIId)
        except AttributeError:
            # RGI7
            return np.asarray(rgidf.rgi_id)
    return np.asarray(utils.tolist(rgidf))


def _chunk_index_of(rgi_ids, chunk_size):
    """The chunk index of each glacier, out of its RGI id.

    Chunks are blocks of the RGI id space, not slices of the sorted list of
    glaciers: the index is the running number of the glacier (the last five
    digits of the id, for RGI6 and RGI7 alike) divided by the chunk size.
    """

    if int(chunk_size) != chunk_size or chunk_size < 1:
        raise InvalidParamsError('chunk_size must be a positive integer, got '
                                 '{}'.format(chunk_size))

    return np.array([int(rid[-5:]) // chunk_size for rid in rgi_ids],
                    dtype=int)


def count_rgi_chunks(rgidf, chunk_size=1000):
    """Number of chunks the given glaciers fall into.

    This is derived from the RGI ids, not chosen: it is the highest chunk
    index plus one. Note that chunks can therefore be uneven, and the last
    one is often small.

    Parameters
    ----------
    rgidf : geopandas.GeoDataFrame or list of str
        the glaciers to partition (an RGI dataframe or a list of RGI ids)
    chunk_size : int
        the number of RGI ids per chunk (default: 1000).
        See :py:func:`oggm.workflow.get_rgi_chunk`.

    Returns
    -------
    the number of chunks (int)
    """

    idx = _chunk_index_of(_rgi_ids_of(rgidf), chunk_size)
    if len(idx) == 0:
        return 0
    return int(idx.max()) + 1


def get_rgi_chunk(rgidf, chunk_idx, chunk_size=1000):
    """Select the glaciers belonging to one chunk.

    This is meant to split an RGI region into several independent jobs,
    typically the tasks of a SLURM array (see :ref:`chunked-runs`).

    A chunk is a block of the RGI id space: with ``chunk_size=1000``, chunk 3
    is made of the glaciers whose id ends in 03000 to 03999. Chunk indices
    start at 0. Because the RGI ids have gaps, chunks are not all the same
    size, and a chunk can even be empty - callers should handle that
    gracefully rather than error out.

    Why blocks of ids rather than slices of the list of glaciers? Because
    blocks of 100 or 1000 ids line up with the tar bundles written by
    :py:func:`oggm.utils.base_dir_to_tar`: several chunk jobs writing
    glacier directories into the same output folder then produce disjoint,
    complete bundle files. This is required for the preprocessing
    (``oggm_prepro`` only accepts 100 or 1000 for this reason). If your jobs
    do not write tar files (e.g. projection runs starting from preprocessed
    directories), any chunk size works.

    Parameters
    ----------
    rgidf : geopandas.GeoDataFrame or list of str
        the glaciers to partition (an RGI dataframe or a list of RGI ids)
    chunk_idx : int
        which chunk to select, from 0 to ``count_rgi_chunks() - 1``
    chunk_size : int
        the number of RGI ids per chunk (default: 1000). Use 100 or 1000 if
        your jobs write glacier directory tar files (see above).

    Returns
    -------
    the same type as `rgidf`, with only the glaciers of this chunk
    """

    if chunk_idx < 0:
        raise InvalidParamsError('chunk_idx should be positive, got '
                                 '{}'.format(chunk_idx))

    idx = _chunk_index_of(_rgi_ids_of(rgidf), chunk_size)
    sel = idx == chunk_idx

    if isinstance(rgidf, pd.DataFrame):
        return rgidf.loc[sel].copy()
    return [rid for rid, ok in zip(utils.tolist(rgidf), sel) if ok]


def _isdir(path):
    """os.path.isdir, returning False instead of an error on non-string/path-like objects
    """
    if isinstance(path, bool):
        return False
    if not isinstance(path, (str, bytes, os.PathLike)):
        return False
    try:
        return os.path.isdir(path)
    except TypeError:
        return False


def init_glacier_directories(rgidf=None, *, reset=False, force=False,
                             from_prepro_level=None, prepro_border=None,
                             prepro_rgi_version=None, prepro_base_url=None,
                             from_tar=False, delete_tar=False,
                             intersects=None):
    """Initializes the list of Glacier Directories for this run.

    This is the very first task to do (always). If the directories are already
    available in the working directory, use them. If not, create new ones.
    Existing directories are opened as they are: `rgidf` then only tells
    which ones to open, and their outlines and intersects are not written
    again. Use `reset=True` to create them anew, e.g. with other outlines.

    **Careful**: when starting from a pre-processed directory with
    `from_prepro_level` or `from_tar`, the existing directories will be overwritten!

    Parameters
    ----------
    rgidf : GeoDataFrame or list of ids, optional for pre-computed runs
        the RGI glacier outlines. If unavailable, OGGM will parse the
        information from the glacier directories found in the working
        directory. It is required for new runs.
    reset : bool
        delete the existing glacier directories if found.
    force : bool
        setting `reset=True` will trigger a yes/no question to the user. Set
        `force=True` to avoid this.
    from_prepro_level : int
        get the gdir data from the official pre-processed pool. If this
        argument is set, the existing directories will be overwritten!
    prepro_border : int
        for `from_prepro_level`: the map border of the preprocessed
        directories to start from (e.g. 80 or 160). It will be required in
        OGGM v1.8 (currently: `cfg.PARAMS['border']` with a warning if not
        set). It is independent of `cfg.PARAMS['border']`, which is the
        border of the directories you build yourself.
    prepro_rgi_version : str
        for `from_prepro_level`: the RGI version of the preprocessed
        directories to start from ('62', '70G', '70C'). Default: found
        from the glacier ids.
    prepro_base_url : str
        for `from_prepro_level`: the preprocessed directory url from
        which to download the directories (became mandatory in OGGM v1.6).
        With a `from_tar` level folder, where to download the levels it
        requires which are not in the sibling folders.
    from_tar : bool or str, default=False
        extract the gdir data from a tar file. If set to `True`,
        will check for a tar file at the expected location in `base_dir`.
        delete the original tar file after extraction. If this
        argument is set, the existing directories will be overwritten!
    intersects : str or geopandas.GeoDataFrame, optional
        the glacier intersects (a path or a table, which may contain more
        or fewer glaciers than `rgidf`). They are needed to create new
        directories from `rgidf`, and not used afterwards: existing
        directories are opened without them. Required for new directories
        if ``cfg.PARAMS['use_intersects']`` is True, except for RGI7
        glacier complexes. For the RGI, see
        :func:`oggm.utils.get_rgi_intersects_region_file` and
        :func:`oggm.utils.get_rgi_intersects_entities`.

    Returns
    -------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the initialised glacier directories
    """

    _check_rgi_input(rgidf, err_on_lvl2=from_prepro_level)

    if reset and not force:
        reset = utils.query_yes_no('Delete all glacier directories?')

    if from_prepro_level:
        prepro_border = _prepro_border_or_default(prepro_border)
        if prepro_rgi_version is None and rgidf is not None:
            prepro_rgi_version = _prepro_rgi_version_of(_rgi_ids_of(rgidf))
        url = utils.get_prepro_base_url(base_url=prepro_base_url,
                                        border=prepro_border,
                                        prepro_level=from_prepro_level,
                                        rgi_version=prepro_rgi_version)
        if cfg.PARAMS['has_internet'] and not utils.url_exists(url):
            raise InvalidParamsError("base url seems unreachable with these "
                                     "parameters: {}".format(url))
        # str() because the preprocessing also knows the half levels
        # '3a' and '4a', which do not compare against an int
        if ('oggm_v1.4' in url and
                str(from_prepro_level)[0] >= '3' and
                not cfg.PARAMS['prcp_fac_default']):
            log.warning('You seem to be using v1.4 directories with a more '
                        'recent version of OGGM. While this is possible, be '
                        'aware that some defaults parameters have changed. '
                        'See the documentation for details: '
                        'http://docs.oggm.org/en/stable/whats-new.html')

    # if reset delete also the log directory
    if reset:
        fpath = os.path.join(cfg.PATHS['working_dir'], 'log')
        if os.path.exists(fpath):
            shutil.rmtree(fpath)

    if rgidf is None:
        # Infer the glacier directories from folders available in working dir
        if reset:
            raise ValueError('Cannot use reset without setting rgidf')
        log.workflow('init_glacier_directories by parsing all available '
                     'folders (this takes time: if possible, provide rgidf '
                     'instead).')
        # The dirs should be there already
        gl_dir = os.path.join(cfg.PATHS['working_dir'], 'per_glacier')
        gdirs = []
        for root, _, files in os.walk(gl_dir):
            if files and ('outlines.parquet' in files or
                          'outlines.shp' in files or
                          'outlines.tar.gz' in files):
                gdirs.append(oggm.GlacierDirectory(os.path.basename(root)))
    else:
        # Create glacier directories from input
        # Check if dataframe or list of str
        try:
            entities = []
            for _, entity in rgidf.iterrows():
                entities.append(entity)
        except AttributeError:
            entities = utils.tolist(rgidf)

        if from_prepro_level is not None:
            log.workflow('init_glacier_directories from prepro level {} on '
                         '{} glaciers.'.format(from_prepro_level,
                                               len(entities)))
            gdirs = execute_entity_task(gdir_from_prepro, entities,
                                        from_prepro_level=from_prepro_level,
                                        prepro_border=prepro_border,
                                        prepro_rgi_version=prepro_rgi_version,
                                        base_url=prepro_base_url,
                                        single_ids=_single_fetch_ids(entities))
        else:
            # The intersects are only needed to create new directories from
            # RGI entities (existing directories are opened as they are)
            if (cfg.PARAMS['use_intersects'] and not from_tar and
                    len(entities) > 0 and not isinstance(entities[0], str)):
                if intersects is None:
                    # Deprecated global, set with cfg.set_intersects_db
                    intersects = cfg.INTERSECTS_GDF
                if intersects is not None:
                    rgi_ids = [_entity_rgi_id(e) for e in entities]
                    if isinstance(intersects, (str, os.PathLike)):
                        import geopandas as gpd
                        intersects = gpd.read_file(intersects)
                    # Each glacier only gets its own intersects: with
                    # multiprocessing, the whole table would otherwise
                    # be pickled with every task
                    entities = [(e, {'intersects': i}) for e, i in
                                zip(entities,
                                    _split_intersects(intersects, rgi_ids))]

            if _isdir(from_tar):
                gdirs = execute_entity_task(
                    gdir_from_tar,
                    entities,
                    from_tar=from_tar,
                    base_url=prepro_base_url,
                    prepro_border=prepro_border,
                    prepro_rgi_version=prepro_rgi_version,
                )
            else:
                gdirs = execute_entity_task(utils.GlacierDirectory, entities,
                                            reset=reset,
                                            from_tar=from_tar,
                                            delete_tar=delete_tar)

    return gdirs


@global_task(log)
def apply_addons(gdirs, addons, base_urls=None, bin=True):
    """Add optional gridded data (add-ons) to glacier directories.

    Add-ons (e.g. velocity or thickness products) can be added to glacier
    directories at any level from L1 to L4. Their variables are added to
    ``gridded_data.nc`` and, if ``bin``, binned onto the elevation band
    flowlines. See :py:func:`oggm.tasks.apply_addon`.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory`
        the glacier directories
    addons : str or list of str
        the add-on names, e.g. ``['itslive', 'millan_thickness']``
    base_urls : dict, optional
        the URL (or local path) of each add-on tree, for add-ons which are
        not in ``utils.ADDON_URLS``
    bin : bool, default True
        bin the variables onto the elevation band flowlines

    Notes
    -----
    As :py:func:`init_glacier_directories`, this fetches the glaciers alone
    out of their 100-glacier bundle when only a few glaciers of a bundle
    are asked for, and downloads the bundle otherwise.
    """
    base_urls = base_urls or {}
    single_ids = _single_fetch_ids([g.rgi_id for g in gdirs])
    for addon in utils.tolist(addons):
        # the same call for all, unless only some are fetched alone
        for single in (True, False):
            sel = [g for g in gdirs if (g.rgi_id in single_ids) == single]
            if sel:
                execute_entity_task(tasks.apply_addon, sel, addon=addon,
                                    base_url=base_urls.get(addon), bin=bin,
                                    single=single)


@global_task(log)
def gis_prepro_tasks(gdirs):
    """Run all flowline preprocessing tasks on a list of glaciers.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    """

    task_list = [
        tasks.define_glacier_region,
        tasks.glacier_masks,
        tasks.compute_centerlines,
        tasks.initialize_flowlines,
        tasks.compute_downstream_line,
        tasks.compute_downstream_bedshape,
        tasks.catchment_area,
        tasks.catchment_intersections,
        tasks.catchment_width_geom,
        tasks.catchment_width_correction
    ]
    for task in task_list:
        execute_entity_task(task, gdirs)


@global_task(log)
def climate_tasks(gdirs, settings_filesuffix='', input_filesuffix=None,
                  overwrite_gdir=False, override_missing=None):
    """Run all climate related entity tasks on a list of glaciers.
    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    input_filesuffix: str
        the filesuffix of the input inversion flowlines which should be used
        (useful for conducting multiple experiments in the same gdir)
    """

    # Process climate data
    execute_entity_task(tasks.process_climate_data, gdirs,
                        settings_filesuffix=settings_filesuffix)
    # mass balance and the apparent mass balance
    execute_entity_task(tasks.mb_calibration_from_geodetic_mb, gdirs,
                        settings_filesuffix=settings_filesuffix,
                        override_missing=override_missing,
                        overwrite_gdir=overwrite_gdir)
    execute_entity_task(tasks.apparent_mb_from_any_mb, gdirs,
                        settings_filesuffix=settings_filesuffix,
                        input_filesuffix=input_filesuffix,)


@global_task(log)
def inversion_tasks(gdirs, settings_filesuffix='', input_filesuffix=None,
                    output_filesuffix=None,
                    glen_a=None, fs=None, filter_inversion_output=True,
                    add_to_log_file=True):
    """Run all ice thickness inversion tasks on a list of glaciers.

    Quite useful to deal with calving glaciers as well.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    settings_filesuffix: str
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments.
    input_filesuffix: str
        The filesuffix of the input inversion flowlines. If None the
        settings_filesuffix will be used.
    output_filesuffix: str
        The filesuffix used for saving resulting inversion files to the gdir. If
        None the settings_filesuffix will be used.
    add_to_log_file : bool
        if the called entity tasks should write into log of gdir. Default True
    """

    if input_filesuffix is None:
        input_filesuffix = settings_filesuffix

    if output_filesuffix is None:
        output_filesuffix = settings_filesuffix

    # We use the settings of the first gdir for defining general parameters
    gdirs[0].settings_filesuffix = settings_filesuffix

    if gdirs[0].settings['use_kcalving_for_inversion']:
        # Differentiate between calving and non-calving glaciers
        gdirs_nc = []
        gdirs_c = []
        for gd in gdirs:
            if gd.is_tidewater:
                gdirs_c.append(gd)
            else:
                gdirs_nc.append(gd)

        log.workflow('Starting inversion tasks for {} tidewater and {} '
                     'non-tidewater glaciers.'.format(len(gdirs_c),
                                                      len(gdirs_nc)))

        if gdirs_nc:
            execute_entity_task(tasks.prepare_for_inversion, gdirs_nc,
                                settings_filesuffix=settings_filesuffix,
                                # only use input_filesuffix for first task as
                                # subsequent task use the results of previous
                                # tasks
                                input_filesuffix=input_filesuffix,
                                output_filesuffix=output_filesuffix,
                                add_to_log_file=add_to_log_file)
            execute_entity_task(tasks.mass_conservation_inversion, gdirs_nc,
                                settings_filesuffix=settings_filesuffix,
                                input_filesuffix=output_filesuffix,
                                output_filesuffix=output_filesuffix,
                                glen_a=glen_a, fs=fs,
                                add_to_log_file=add_to_log_file)
            if filter_inversion_output:
                execute_entity_task(tasks.filter_inversion_output, gdirs_nc,
                                    settings_filesuffix=settings_filesuffix,
                                    input_filesuffix=output_filesuffix,
                                    output_filesuffix=output_filesuffix,
                                    add_to_log_file=add_to_log_file)

        if gdirs_c:
            execute_entity_task(tasks.find_inversion_calving_from_any_mb,
                                gdirs_c,
                                settings_filesuffix=settings_filesuffix,
                                input_filesuffix=output_filesuffix,
                                output_filesuffix=output_filesuffix,
                                glen_a=glen_a, fs=fs,
                                add_to_log_file=add_to_log_file)
    else:
        execute_entity_task(tasks.prepare_for_inversion, gdirs,
                            settings_filesuffix=settings_filesuffix,
                            # only use input_filesuffix for first task as
                            # subsequent task use the results of previous
                            # tasks
                            input_filesuffix=input_filesuffix,
                            output_filesuffix=output_filesuffix,
                            add_to_log_file=add_to_log_file)
        execute_entity_task(tasks.mass_conservation_inversion, gdirs,
                            settings_filesuffix=settings_filesuffix,
                            input_filesuffix=output_filesuffix,
                            output_filesuffix=output_filesuffix,
                            glen_a=glen_a, fs=fs,
                            add_to_log_file=add_to_log_file)
        if filter_inversion_output:
            execute_entity_task(tasks.filter_inversion_output, gdirs,
                                settings_filesuffix=settings_filesuffix,
                                input_filesuffix=output_filesuffix,
                                output_filesuffix=output_filesuffix,
                                add_to_log_file=add_to_log_file)


def _read_ref_table_file(fpath):
    """Read a reference volume table from a parquet or hdf file."""
    if str(fpath).endswith('.parquet'):
        return pd.read_parquet(fpath)
    return pd.read_hdf(fpath)


def _resolve_ref_volume_table(gdirs, ref_table):
    """Load and normalise a reference volume table.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        used to pick the default table based on the RGI version
    ref_table : None or pd.DataFrame or str
        the reference table to use (see
        :py:func:`calibrate_inversion_from_ref_table`)

    Returns
    -------
    (df, ref_col) : the reference dataframe (indexed by RGI id) and the name
        of the column holding the reference volume, in m3.
    """
    if ref_table is None:
        ref_table = 'iceboost'

    if isinstance(ref_table, pd.DataFrame):
        df = ref_table.copy()
    elif ref_table == 'iceboost':
        # Pick the IceBoost v2 table matching the RGI version.
        # gdir.rgi_version is '6x' for RGI6 and '70G'/'70C' for RGI7.
        rgi_version = gdirs[0].rgi_version
        key = '6' if rgi_version[0] == '6' else rgi_version[0] + rgi_version[-1]
        try:
            fname = ICEBOOST_V2_FILES[key]
        except KeyError:
            raise InvalidParamsError(
                'No IceBoost reference volume table available for RGI version '
                '"{}". Provide one with the `ref_table` argument.'
                ''.format(rgi_version))
        fpath = utils.file_downloader(ICEBOOST_V2_BASE_URL + fname)
        df = _read_ref_table_file(fpath)
    elif ref_table == 'consensus':
        # Farinotti et al. (2019) consensus (ITMIX) estimate (RGI6 only)
        fpath = utils.file_downloader(CONSENSUS_REF_TABLE_URL)
        df = _read_ref_table_file(fpath)
    else:
        # A local path or a URL to a parquet or hdf file
        fpath = ref_table
        if '://' in str(ref_table):
            fpath = utils.file_downloader(ref_table)
        df = _read_ref_table_file(fpath)

    # Normalise the reference volume to a column in m3
    if 'vol_itmix_m3' in df.columns:
        # Legacy consensus (ITMIX) table, already in m3
        ref_col = 'vol_itmix_m3'
    elif 'vol_km3' in df.columns:
        # IceBoost tables store the volume in km3
        ref_col = 'vol_ref_m3'
        df[ref_col] = df['vol_km3'] * 1e9
    else:
        raise InvalidParamsError(
            'The reference volume table must contain either a `vol_km3` or a '
            '`vol_itmix_m3` column, but has: {}'.format(list(df.columns)))

    return df, ref_col


def _get_inversion_firn_volume(gdir, settings_filesuffix=''):
    """The snow/firn volume on top of the ice at the RGI date (m3).

    Stored by `apparent_mb_from_any_mb` for mass balance models with a
    snow/firn bucket system (e.g. SfcTypeTIModel), zero otherwise.
    """
    gdir.settings_filesuffix = settings_filesuffix
    try:
        return gdir.settings['inversion_firn_volume_m3']
    except KeyError:
        return 0.


@global_task(log)
def calibrate_inversion_from_ref_table(gdirs, settings_filesuffix='',
                                       observations_filesuffix='',
                                       overwrite_observations=True,
                                       ref_volume_m3=None,
                                       ref_volume_year=None,
                                       rgi_ids_in_ref_volume=None,
                                       input_filesuffix=None,
                                       output_filesuffix=None,
                                       ref_table=None,
                                       ignore_missing=True,
                                       fs=0, a_bounds=(0.1, 10),
                                       glen_a_factor=None,
                                       apply_fs_on_mismatch=False,
                                       error_on_mismatch=True,
                                       filter_inversion_output=True,
                                       add_to_log_file=True):
    """Fit the total volume of the glaciers to a reference volume table.

    This method finds the "best Glen A" to match all glaciers in gdirs with
    a valid inverted volume.

    The A factor it converged to (and the `fs` that goes with it) are
    available on the returned dataframe as ``df.attrs['glen_a_factor']`` and
    ``df.attrs['fs']``, so that they can be stored and given back with
    `glen_a_factor` later on.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    settings_filesuffix: str
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments.
    observations_filesuffix: str
        You can provide a filesuffix for the reference volume to use. If you
        provide ref_volume_m3, then this values will be stored in the
        observations file, if ref_volume_m3 is not already present. If you want
        to force to use the provided values and override the current ones, set
        overwrite_observations to True.
    overwrite_observations : bool
        If you want to overwrite already existing observation values in the
        provided observations file set this to True. If this is False the
        volumes saved in the observation file are used as the reference.
        Default is True.
    ref_volume_m3 : float
        Option to give an own total glacier volume to match to
    ref_volume_year : int or None
        The year when the reference volume is valid. If None the RGI date is
        used.
    rgi_ids_in_ref_volume : list or None
        If the reference volume is only valid for part of the provided gdirs,
        because some glaciers do not have a volume estimate available. But in
        the end the inversion will be performed on all gdirs. If None all gdirs
        are used. Default is None.
    input_filesuffix: str
        The filesuffix of the input inversion flowlines. If None the
        settings_filesuffix will be used.
    output_filesuffix: str
        The filesuffix used for saving resulting inversion files to the gdir. If
        None the settings_filesuffix will be used.
    ref_table : None or str or pd.DataFrame
        the reference volume table to calibrate against. One of:
        - ``'iceboost'`` (the default, also selected when None): the IceBoost
          v2 product matching the RGI version of the glaciers is downloaded
          and used.
        - ``'consensus'``: the Farinotti et al. (2019) consensus (ITMIX)
          estimate (RGI6 only).
        - a pandas DataFrame, or a path/URL to a parquet or hdf file: a custom
          table, indexed by RGI id. It must contain either a ``vol_km3``
          column (volume in km3, as in the IceBoost products, the recommended
          format) or a ``vol_itmix_m3`` column (volume in m3, as in the
          consensus estimate).
    ignore_missing : bool
        set this to true to silence the error if some glaciers could not be
        found in the reference table.
    fs : float
        invert with sliding (default: no)
    a_bounds: tuple
        factor to apply to default A
    glen_a_factor : float
        set this to skip the calibration altogether and invert all glaciers
        with the given A factor (relative to `inversion_glen_a_default`)
        and the given `fs`. This is useful to reproduce a previous
        calibration, for example when the glaciers of a region are processed
        in several independent jobs: calibrate once, then pass the resulting
        factor here. Everything else (including what is written to the
        observations file) is unchanged.
    apply_fs_on_mismatch: bool
        if the glaciers are still too thick at the highest A factor (and
        `fs` is 0), keep that A factor and calibrate the sliding parameter
        fs between 0 and 5.7e-20 (Oerlemans, 1997) instead. Sliding can only
        make the glaciers thinner, so it is not used when the glaciers are
        too thin.
    error_on_mismatch: bool
        sometimes the given bounds do not allow to find a zero mismatch:
        this will normally raise an error, but you can switch this off,
        use the closest value instead and move on.
    filter_inversion_output : bool
        whether or not to apply terminus thickness filtering on the inversion
        output (needs the downstream lines to work).
    add_to_log_file : bool
        if the called entity tasks should write into log of gdir. Default True

    Returns
    -------
    a dataframe with the individual glacier volumes
    """

    if input_filesuffix is None:
        input_filesuffix = settings_filesuffix

    if output_filesuffix is None:
        output_filesuffix = settings_filesuffix

    gdirs = utils.tolist(gdirs)
    rids = [gdir.rgi_id for gdir in gdirs]

    for gdir in gdirs:
        gdir.observations_filesuffix = observations_filesuffix

    # check if reference volume referes to all gdirs
    if rgi_ids_in_ref_volume is not None:
        gdirs_use = [gdir for gdir in gdirs
                     if gdir.rgi_id in rgi_ids_in_ref_volume]
        rids_use = [gdir.rgi_id for gdir in gdirs_use]
    else:
        gdirs_use = gdirs
        rids_use = rids

    if overwrite_observations:
        # A per-glacier reference table is only needed when matching individual
        # volumes. When matching a single total volume (ref_volume_m3) and
        # no table was explicitly provided, we skip loading/downloading it.
        if (glen_a_factor is not None and ref_volume_m3 is None and
                ref_table is None):
            # We are not calibrating anything, so no reference is needed
            df = pd.DataFrame(index=rids_use)
            ref_col = None
        elif ref_volume_m3 is not None and ref_table is None:
            df = pd.DataFrame(index=rids_use)
            ref_col = None
        elif ref_volume_m3 is None and ref_table is not None:
            # Get the ref data for the glaciers we have
            df, ref_col = _resolve_ref_volume_table(gdirs, ref_table)

            found_ids = df.index.intersection(rids)
            if not ignore_missing and (len(found_ids) != len(rids)):
                raise InvalidWorkflowError('Could not find matching indices in the '
                                           'reference table for all provided '
                                           'glaciers. Set ignore_missing=True to '
                                           'ignore this error.')

            df = df.reindex(rids)
        else:
            raise ValueError("You either need to provide a ref_volume_m3 or a "
                             "ref_table!")
    else:
        ref_volume_m3_file = sum([gdir.observations['ref_volume_m3']['value']
                                  for gdir in gdirs_use])
        if ref_volume_m3 is None:
            # if no reference volume is provided use the one from the obs-file
            ref_volume_m3 = ref_volume_m3_file
        elif np.isclose(ref_volume_m3_file, ref_volume_m3, rtol=1e-2):
            # ok the provided ref volume is the same as stored in the obs-file
            pass
        elif not overwrite_observations:
            raise InvalidWorkflowError(
                'You have provided an reference volume, but their is already '
                'one stored in the current observations file (filesuffix = '
                f'{observations_filesuffix})! If you want to overwrite set '
                f'overwrite_observations = True.')
        else:
            for gdir in gdirs:
                if 'ref_volume_m3' in gdir.observations:
                    gdir.observations['ref_volume_m3']['value'] = None

        df = pd.DataFrame(index=rids_use)
        ref_col = None

    # Mass balance models with a snow/firn bucket system (e.g.
    # SfcTypeTIModel) have a firn layer on top of the ice: the reference
    # volume (e.g. from GPR measurements) includes it, so we match ice + firn
    firn_vol = pd.Series([_get_inversion_firn_volume(gdir, settings_filesuffix)
                          for gdir in gdirs], index=rids)

    # Optimize the diff to ref, using the settings of the first gdir.
    gdirs_use[0].settings_filesuffix = settings_filesuffix
    def_a = gdirs_use[0].settings['inversion_glen_a_default']

    def compute_vol(x, fs_x):
        inversion_tasks(gdirs_use, settings_filesuffix=settings_filesuffix,
                        input_filesuffix=input_filesuffix,
                        output_filesuffix=output_filesuffix,
                        glen_a=x*def_a, fs=fs_x,
                        filter_inversion_output=filter_inversion_output,
                        add_to_log_file=add_to_log_file)
        odf = df.copy()
        odf['oggm'] = execute_entity_task(tasks.get_inversion_volume, gdirs_use,
                                          input_filesuffix=output_filesuffix,
                                          add_to_log_file=add_to_log_file)
        odf['oggm'] += firn_vol.loc[rids_use].values
        # if the user provides a glacier volume all glaciers are considered,
        # dropna() below excludes glaciers with no reference volume available
        if ref_volume_m3 is None:
            return odf.dropna(subset=[ref_col, 'oggm'])
        else:
            return odf

    if glen_a_factor is not None:
        # No calibration: the caller already knows which A to use
        log.workflow('calibrate_inversion_from_ref_table: skipping the '
                     'calibration, using the given Glen A factor {} with '
                     'fs={}.'.format(glen_a_factor, fs))
        out_fac = glen_a_factor
        return _apply_inversion_a_factor(
            gdirs, df, out_fac, def_a, fs, firn_vol,
            settings_filesuffix=settings_filesuffix,
            observations_filesuffix=observations_filesuffix,
            input_filesuffix=input_filesuffix,
            output_filesuffix=output_filesuffix,
            ref_volume_year=ref_volume_year,
            rids=rids, rids_use=rids_use,
            filter_inversion_output=filter_inversion_output,
            add_to_log_file=add_to_log_file)

    def to_minimize(x, fs_x):
        log.workflow('Reference volume optimisation with '
                     'A factor: {} and fs: {}'.format(x, fs_x))
        odf = compute_vol(x, fs_x)
        if ref_volume_m3 is None:
            return odf[ref_col].sum() - odf.oggm.sum()
        else:
            return ref_volume_m3 - odf.oggm.sum()

    try:
        out_fac, r = optimization.brentq(to_minimize, *a_bounds, args=(fs,),
                                         rtol=1e-2, full_output=True)
        if r.converged:
            log.workflow('calibrate_inversion_from_ref_table '
                         'converged after {} iterations and fs={}. The '
                         'resulting Glen A factor is {}.'
                         ''.format(r.iterations, fs, out_fac))
        else:
            raise ValueError('Unexpected error in optimization.brentq')
    except ValueError:
        # Ok can't find an A. Log for debug:
        odf1 = compute_vol(a_bounds[0], fs).sum() * 1e-9
        odf2 = compute_vol(a_bounds[1], fs).sum() * 1e-9
        if ref_volume_m3 is None:
            ref_vol_1 = odf1[ref_col]
            ref_vol_2 = odf2[ref_col]
        else:
            ref_vol_1 = ref_volume_m3 * 1e-9
            ref_vol_2 = ref_volume_m3 * 1e-9
        msg = ('calibration from reference table CAN\'T converge with fs={}.\n'
               'Bound values (km3):\nRef={:.3f} OGGM={:.3f} for A factor {}\n'
               'Ref={:.3f} OGGM={:.3f} for A factor {}'
               ''.format(fs,
                         ref_vol_1, odf1.oggm, a_bounds[0],
                         ref_vol_2, odf2.oggm, a_bounds[1]))
        log.workflow(msg)
        if apply_fs_on_mismatch and fs == 0 and odf2.oggm > ref_vol_2:
            # Too thick even at the highest A: only sliding can make the
            # glaciers thinner. Keep A there and calibrate fs instead.
            out_fac = a_bounds[1]
            fs = _calibrate_fs_at_a_factor(to_minimize, out_fac,
                                           error_on_mismatch=error_on_mismatch,
                                           log_func=log.workflow)
        else:
            if error_on_mismatch:
                raise ValueError(msg)
            out_fac = a_bounds[int(abs(ref_vol_1 - odf1.oggm) >
                                   abs(ref_vol_2 - odf2.oggm))]
            log.workflow('We use A factor = {} and fs = {} and move on.'
                         ''.format(out_fac, fs))

    return _apply_inversion_a_factor(
        gdirs, df, out_fac, def_a, fs, firn_vol,
        settings_filesuffix=settings_filesuffix,
        observations_filesuffix=observations_filesuffix,
        input_filesuffix=input_filesuffix,
        output_filesuffix=output_filesuffix,
        ref_volume_year=ref_volume_year,
        rids=rids, rids_use=rids_use,
        filter_inversion_output=filter_inversion_output,
        add_to_log_file=add_to_log_file)


def _calibrate_fs_at_a_factor(to_minimize, a_factor, *, error_on_mismatch,
                              log_func):
    """Calibrate the sliding parameter fs for a fixed Glen A factor.

    The fallback of the Glen A calibrations, when the volume without sliding
    is still larger than the reference at the highest A factor. Sliding can
    only make the glaciers thinner, so we keep this A factor and look for
    the fs in [0, FALLBACK_INVERSION_FS] which matches the reference.

    Parameters
    ----------
    to_minimize : callable
        ``to_minimize(a_factor, fs)`` returns the reference volume minus the
        modelled volume (negative when the glaciers are too thick).
    a_factor : float
        the A factor to keep (the upper bound of the A calibration)
    error_on_mismatch : bool
        raise an error if the glaciers are still too thick with
        ``fs=FALLBACK_INVERSION_FS``, instead of using that value and moving
        on.
    log_func : callable
        the logging function to use

    Returns
    -------
    the calibrated fs
    """

    fs_max = FALLBACK_INVERSION_FS
    mismatch = to_minimize(a_factor, fs_max)
    if mismatch < 0:
        msg = ('Glen A calibration: the volume is still larger than the '
               'reference with A factor {} and fs={} ({:.3g} m3 too much).'
               ''.format(a_factor, fs_max, -mismatch))
        if error_on_mismatch:
            raise ValueError(msg)
        log_func(msg)
        log_func('We use A factor = {} and fs = {} and move on.'
                 ''.format(a_factor, fs_max))
        return fs_max

    # Optimise the fraction of fs_max, not fs itself: fs (~1e-20) is far
    # below the absolute tolerance of brentq
    frac, r = optimization.brentq(lambda f: to_minimize(a_factor, f * fs_max),
                                  0, 1, rtol=1e-2, full_output=True)
    if not r.converged:
        raise RuntimeError('Unexpected error in optimization.brentq')
    fs = frac * fs_max
    log_func('Glen A calibration with sliding converged after {} iterations '
             'with A factor {}. The resulting fs is {}.'
             ''.format(r.iterations, a_factor, fs))
    return fs


def _apply_inversion_a_factor(gdirs, df, out_fac, def_a, fs, firn_vol, *,
                              settings_filesuffix, observations_filesuffix,
                              input_filesuffix, output_filesuffix,
                              ref_volume_year, rids, rids_use,
                              filter_inversion_output, add_to_log_file):
    """Compute the final volume with the chosen A for all gdirs.

    The last step of `calibrate_inversion_from_ref_table`, shared by the
    calibrated and the `glen_a_factor` code paths so that both write exactly
    the same thing to the glacier directories.
    """

    if len(rids_use) != len(rids):
        df = pd.DataFrame(index=rids)
    inversion_tasks(gdirs, settings_filesuffix=settings_filesuffix,
                    input_filesuffix=input_filesuffix,
                    output_filesuffix=output_filesuffix,
                    glen_a=out_fac*def_a, fs=fs,
                    filter_inversion_output=filter_inversion_output,
                    add_to_log_file=add_to_log_file)
    df['vol_oggm_m3'] = execute_entity_task(tasks.get_inversion_volume, gdirs,
                                            input_filesuffix=output_filesuffix,
                                            add_to_log_file=add_to_log_file)
    df['vol_firn_m3'] = firn_vol.loc[rids].values
    # add the actually derived volume (ice + firn) to the observations file
    for gdir in gdirs:
        # get_inversion_volume has no settings_filesuffix argument: as an
        # entity task it selects the default settings and observations files
        # again (without multiprocessing). Select the requested ones, so that
        # the observation is written into the correct file
        gdir.settings_filesuffix = settings_filesuffix
        gdir.observations_filesuffix = observations_filesuffix

        vol_single = (df.vol_oggm_m3.loc[gdir.rgi_id] +
                      df.vol_firn_m3.loc[gdir.rgi_id])
        if ref_volume_year is None:
            year_single = gdir.rgi_date + 1
        else:
            year_single = ref_volume_year
        if 'ref_volume_m3' in gdir.observations:
            current_vol = gdir.observations['ref_volume_m3']
            current_vol['value'] = vol_single
        else:
            current_vol = {'value': vol_single}
        current_vol['year'] = year_single
        gdir.observations['ref_volume_m3'] = current_vol

    # Tell the caller which A was used, so that it can be stored and given
    # back with `glen_a_factor` later on
    df.attrs['glen_a_factor'] = out_fac
    df.attrs['glen_a'] = out_fac * def_a
    df.attrs['fs'] = fs

    return df


@global_task(log)
def calibrate_inversion_from_consensus(gdirs, settings_filesuffix='',
                                       observations_filesuffix='',
                                       overwrite_observations=True,
                                       input_filesuffix=None,
                                       output_filesuffix=None,
                                       ignore_missing=True,
                                       fs=0, a_bounds=(0.1, 10),
                                       apply_fs_on_mismatch=False,
                                       error_on_mismatch=True,
                                       filter_inversion_output=True,
                                       ref_volume_m3=None,
                                       ref_volume_year=None,
                                       add_to_log_file=True):
    """Fit the total volume of the glaciers to the 2019 consensus estimate.

    .. deprecated::
        Use :py:func:`calibrate_inversion_from_ref_table` instead, which
        supports more recent reference volume products. This function is kept
        for backwards compatibility and keeps calibrating against the
        Farinotti et al. (2019) consensus estimate.

    This method finds the "best Glen A" to match all glaciers in gdirs with
    a valid inverted volume.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    settings_filesuffix: str
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments.
    observations_filesuffix: str
        You can provide a filesuffix for the reference volume to use. If you
        provide ref_volume_m3, then this values will be stored in the
        observations file, if ref_volume_m3 is not already present. If you want
        to force to use the provided values and override the current ones, set
        overwrite_observations to True.
    overwrite_observations : bool
        If you want to overwrite already existing observation values in the
        provided observations file set this to True. If this is False the
        volumes saved in the observation file are used as the reference.
        Default is True.
    input_filesuffix: str
        The filesuffix of the input inversion flowlines. If None the
        settings_filesuffix will be used.
    output_filesuffix: str
        The filesuffix used for saving resulting inversion files to the gdir. If
        None the settings_filesuffix will be used.
    ignore_missing : bool
        set this to true to silence the error if some glaciers could not be
        found in the consensus estimate.
    fs : float
        invert with sliding (default: no)
    a_bounds: tuple
        factor to apply to default A
    apply_fs_on_mismatch: bool
        if the glaciers are still too thick at the highest A factor (and
        `fs` is 0), keep that A factor and calibrate the sliding parameter
        fs between 0 and 5.7e-20 (Oerlemans, 1997) instead. Sliding can only
        make the glaciers thinner, so it is not used when the glaciers are
        too thin.
    error_on_mismatch: bool
        sometimes the given bounds do not allow to find a zero mismatch:
        this will normally raise an error, but you can switch this off,
        use the closest value instead and move on.
    filter_inversion_output : bool
        whether or not to apply terminus thickness filtering on the inversion
        output (needs the downstream lines to work).
    ref_volume_m3 : float
        Option to give an own total glacier volume to match to
    ref_volume_year : int or None
        The year when the reference volume is valid. If None the RGI date is
        used.
    add_to_log_file : bool
        if the called entity tasks should write into log of gdir. Default True

    Returns
    -------
    a dataframe with the individual glacier volumes
    """

    warnings.warn('`calibrate_inversion_from_consensus` is deprecated. Use '
                  '`calibrate_inversion_from_ref_table` instead, which '
                  'supports more recent reference volume products. To keep '
                  'calibrating against the Farinotti et al. (2019) consensus '
                  'estimate, pass that table explicitly via `ref_table`.',
                  FutureWarning)

    # Preserve the historical behaviour: calibrate against the Farinotti
    # et al. (2019) consensus (ITMIX) table.
    return calibrate_inversion_from_ref_table(
        gdirs,
        settings_filesuffix=settings_filesuffix,
        observations_filesuffix=observations_filesuffix,
        overwrite_observations=overwrite_observations,
        input_filesuffix=input_filesuffix,
        output_filesuffix=output_filesuffix,
        ref_table='consensus',
        ignore_missing=ignore_missing,
        fs=fs,
        a_bounds=a_bounds,
        apply_fs_on_mismatch=apply_fs_on_mismatch,
        error_on_mismatch=error_on_mismatch,
        filter_inversion_output=filter_inversion_output,
        ref_volume_m3=ref_volume_m3,
        ref_volume_year=ref_volume_year,
        add_to_log_file=add_to_log_file,
    )


@entity_task(log, writes=['inversion_output'])
def calibrate_inversion_from_volume(gdir,
                                    settings_filesuffix='',
                                    observations_filesuffix='',
                                    overwrite_observations=True,
                                    input_filesuffix=None,
                                    output_filesuffix=None,
                                    ref_volume_m3=None,
                                    ref_volume_year=None,
                                    fs=0, a_bounds=(0.1, 10),
                                    apply_fs_on_mismatch=False,
                                    error_on_mismatch=True,
                                    filter_inversion_output=True):
    """Fit the volume of a single glacier to a reference volume estimate.

    This is the entity task version of calibrate_inversion_from_ref_table.
    It finds the "best Glen A" to match the reference volume for a single glacier.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory to process
    settings_filesuffix: str
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments.
    observations_filesuffix: str
        You can provide a filesuffix for the reference volume to use. If you
        provide ref_volume_m3, then this values will be stored in the
        observations file, if ref_volume_m3 is not already present. If you want
        to force to use the provided values and override the current ones, set
        overwrite_observations to True.
    overwrite_observations : bool
        If you want to overwrite already existing observation values in the
        provided observations file set this to True. If this is False the
        volumes saved in the observation file are used as the reference.
        Default is True.
    input_filesuffix: str
        The filesuffix of the input inversion flowlines. If None the
        settings_filesuffix will be used.
    output_filesuffix: str
        The filesuffix used for saving resulting inversion files to the gdir. If
        None the settings_filesuffix will be used.
    ref_volume_m3 : float
        the reference volume in m3 to match. If float, take it,
        if pd.Series, select the glacier, if None, error.
    ref_volume_year : int or None
        The year when the reference volume is valid. If None the RGI date is
        used.
    fs : float
        invert with sliding (default: no)
    a_bounds: tuple
        factor to apply to default A
    apply_fs_on_mismatch: bool
        if the glaciers are still too thick at the highest A factor (and
        `fs` is 0), keep that A factor and calibrate the sliding parameter
        fs between 0 and 5.7e-20 (Oerlemans, 1997) instead. Sliding can only
        make the glaciers thinner, so it is not used when the glaciers are
        too thin.
    error_on_mismatch: bool
        sometimes the given bounds do not allow to find a zero mismatch:
        this will normally raise an error, but you can switch this off,
        use the closest value instead and move on.
    filter_inversion_output : bool
        whether or not to apply terminus thickness filtering on the inversion
        output (needs the downstream lines to work).

    Returns
    -------
    dict with the glacier volume and the calibrated parameters
    """

    if input_filesuffix is None:
        input_filesuffix = settings_filesuffix

    if output_filesuffix is None:
        output_filesuffix = settings_filesuffix

    if isinstance(ref_volume_m3, pd.Series):
        try:
            ref_volume_m3 = ref_volume_m3.loc[gdir.rgi_id]
        except KeyError:
            raise InvalidParamsError(f'vol_ref_m3 series has no entry '
                                     f'for {gdir.rgi_id}.')

    if not overwrite_observations:
        ref_volume_m3_file = gdir.observations['ref_volume_m3']['value']
        if ref_volume_m3 is None:
            # if no reference volume is provided use the one from the obs-file
            ref_volume_m3 = ref_volume_m3_file
        elif np.isclose(ref_volume_m3_file, ref_volume_m3, rtol=1e-2):
            # ok the provided ref volume is the same as stored in the obs-file
            pass
        else:
            raise InvalidWorkflowError(
                'You have provided an reference volume, but their is already '
                'one stored in the current observations file (filesuffix = '
                f'{observations_filesuffix})! If you want to overwrite set '
                f'overwrite_observations = True.')

    if ref_volume_m3 is None:
        raise InvalidParamsError('vol_ref_m3 must be provided (float or Series).')

    # Optimize the diff to ref
    def_a = gdir.settings['inversion_glen_a_default']

    if gdir.settings['use_kcalving_for_inversion']:
        raise NotImplementedError('Calving not implemented yet')

    def compute_vol(x, fs_x):
        # Run inversion tasks for this glacier
        tasks.prepare_for_inversion(gdir,
                                    settings_filesuffix=settings_filesuffix,
                                    # only use input_filesuffix for first task as
                                    # subsequent task use the results of previous
                                    # tasks
                                    input_filesuffix=input_filesuffix,
                                    output_filesuffix=output_filesuffix,
                                    add_to_log_file=False)
        tasks.mass_conservation_inversion(gdir,
                                          settings_filesuffix=settings_filesuffix,
                                          input_filesuffix=output_filesuffix,
                                          output_filesuffix=output_filesuffix,
                                          glen_a=x*def_a, fs=fs_x,
                                          add_to_log_file=False)
        if filter_inversion_output:
            tasks.filter_inversion_output(gdir,
                                          settings_filesuffix=settings_filesuffix,
                                          input_filesuffix=output_filesuffix,
                                          output_filesuffix=output_filesuffix,
                                          add_to_log_file=False)
        vol = tasks.get_inversion_volume(gdir,
                                         input_filesuffix=output_filesuffix,
                                         add_to_log_file=False)
        return vol

    # Mass balance models with a snow/firn bucket system (e.g.
    # SfcTypeTIModel) have a firn layer on top of the ice: the reference
    # volume (e.g. from GPR measurements) includes it, so we match ice + firn
    firn_vol = _get_inversion_firn_volume(gdir, settings_filesuffix)

    def to_minimize(x, fs_x):
        log.info(f'Volume calibration for {gdir.rgi_id} with '
                 f'A factor: {x} and fs: {fs_x}')
        vol = compute_vol(x, fs_x)
        return ref_volume_m3 - (vol + firn_vol)

    try:
        out_fac, r = optimization.brentq(to_minimize, *a_bounds,
                                         args=(fs,), rtol=1e-2,
                                         full_output=True)
        if r.converged:
            log.info(f'calibrate_inversion_from_volume for {gdir.rgi_id} '
                     f'converged after {r.iterations} iterations and fs={fs}. The '
                     f'resulting Glen A factor is {out_fac}.')
        else:
            raise ValueError('Unexpected error in optimization.brentq')
    except ValueError:
        # Ok can't find an A. Log for debug (ice + firn volumes):
        vol1 = compute_vol(a_bounds[0], fs) + firn_vol
        vol2 = compute_vol(a_bounds[1], fs) + firn_vol
        msg = (f'calibration from volume CAN\'T converge for {gdir.rgi_id} with fs={fs}.\n'
               f'Bound values (m3):\nRef={ref_volume_m3:.0f} OGGM={vol1:.0f} for A factor {a_bounds[0]}\n'
               f'Ref={ref_volume_m3:.0f} OGGM={vol2:.0f} for A factor {a_bounds[1]}')
        log.info(msg)
        if apply_fs_on_mismatch and fs == 0 and vol2 > ref_volume_m3:
            # Too thick even at the highest A: only sliding can make the
            # glacier thinner. Keep A there and calibrate fs instead.
            out_fac = a_bounds[1]
            fs = _calibrate_fs_at_a_factor(to_minimize, out_fac,
                                           error_on_mismatch=error_on_mismatch,
                                           log_func=log.info)
        else:
            if error_on_mismatch:
                raise ValueError(msg)
            out_fac = a_bounds[int(abs(ref_volume_m3 - vol1) >
                                   abs(ref_volume_m3 - vol2))]
            log.info(f'We use A factor = {out_fac} and fs = {fs} and move on.')

    # Compute the final volume with the correct A
    tasks.prepare_for_inversion(gdir,
                                settings_filesuffix=settings_filesuffix,
                                # only use input_filesuffix for first task as
                                # subsequent task use the results of previous
                                # tasks
                                input_filesuffix=input_filesuffix,
                                output_filesuffix=output_filesuffix,)
    tasks.mass_conservation_inversion(gdir,
                                      settings_filesuffix=settings_filesuffix,
                                      input_filesuffix=output_filesuffix,
                                      output_filesuffix=output_filesuffix,
                                      glen_a=out_fac*def_a, fs=fs)
    if filter_inversion_output:
        tasks.filter_inversion_output(gdir,
                                      settings_filesuffix=settings_filesuffix,
                                      input_filesuffix=output_filesuffix,
                                      output_filesuffix=output_filesuffix,
                                      )

    final_vol = tasks.get_inversion_volume(gdir,
                                           input_filesuffix=output_filesuffix,
                                           )

    # save in observation file (ice + firn). get_inversion_volume has no
    # settings_filesuffix argument: as an entity task it selects the default
    # settings and observations files again, so select the requested ones
    gdir.settings_filesuffix = settings_filesuffix
    gdir.observations_filesuffix = observations_filesuffix
    gdir.observations['ref_volume_m3'] = {
        'value': final_vol + firn_vol,
        'year': gdir.rgi_date + 1 if ref_volume_year is None else ref_volume_year,
    }

    return {
        'vol_oggm_m3': final_vol,
        'vol_firn_m3': firn_vol,
        'glen_a': out_fac * def_a,
        'fs': fs,
        'a_factor': out_fac
    }


@global_task(log)
def invert_from_params(gdirs,  settings_filesuffix='',
                       input_filesuffix=None,
                       output_filesuffix=None,
                       params_df=None,
                       fs=None, glen_a=None,
                       filter_inversion_output=True,
                       add_to_log_file=True):
    """instead of optimising the parameters, get them from a file.

    Useful e.g. for pre computed parameters for RGI7.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        the glacier directories to process
    settings_filesuffix: str
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments.
    input_filesuffix: str
        The filesuffix of the input inversion flowlines. If None the
        settings_filesuffix will be used.
    output_filesuffix: str
        The filesuffix used for saving resulting inversion files to the gdir. If
        None the settings_filesuffix will be used.
    params_df : str
        the dataframe to use (currently regional)
    glen_a : float
        if params file is not provided, use this value
        (defaults to cfg.params)
    fs : float
        if params file is not provided, use this value
    filter_inversion_output : bool
        whether or not to apply terminus thickness filtering on the inversion
        output (needs the downstream lines to work).

    Returns
    -------
    a dataframe with the individual glacier volumes
    """

    if input_filesuffix is None:
        input_filesuffix = settings_filesuffix

    if output_filesuffix is None:
        output_filesuffix = settings_filesuffix

    gdirs = utils.tolist(gdirs)

    df = pd.DataFrame({
        'rgi_region': [gd.rgi_region for gd in gdirs]
    }, index=[gd.rgi_id for gd in gdirs])
    df.index.name = 'rgi_id'

    if params_df is not None:
        rgi_regs = set(df.rgi_region)
        if len(rgi_regs) > 1:
            raise InvalidParamsError('Glaciers from multiple RGI regions '
                                     'are not supported.')
        rgi_reg = int(rgi_regs.pop())
        glen_a = params_df.loc[rgi_reg, 'inversion_glen_a']
        fs = params_df.loc[rgi_reg, 'inversion_fs']

    log.workflow(f"Applying A factor = {glen_a/gdirs[0].settings['glen_a']} "
                 f"and fs = {fs}")

    # Compute the final volume with the correct A
    inversion_tasks(gdirs, settings_filesuffix=settings_filesuffix,
                    input_filesuffix=input_filesuffix,
                    output_filesuffix=output_filesuffix,
                    glen_a=glen_a, fs=fs,
                    filter_inversion_output=filter_inversion_output,
                    add_to_log_file=add_to_log_file)
    df['vol_oggm_m3'] = execute_entity_task(tasks.get_inversion_volume, gdirs,
                                            input_filesuffix=output_filesuffix,
                                            add_to_log_file=add_to_log_file)
    # get_inversion_volume has no settings_filesuffix argument: as an entity
    # task it selects the default settings file again (without
    # multiprocessing), so select the requested one
    for gdir in gdirs:
        gdir.settings_filesuffix = settings_filesuffix
    return df


@global_task(log)
def merge_glacier_tasks(gdirs, settings_filesuffix='',
                        main_rgi_id=None, return_all=False, buffer=None,
                        **kwargs):
    """Shortcut function: run all tasks to merge tributaries to a main glacier

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory`
        all glaciers, main and tributary. Preprocessed and initialised
    main_rgi_id: str
        RGI ID of the main glacier of interest. If None is provided merging
        will start based upon the largest glacier
    return_all : bool
        if main_rgi_id is given and return_all = False: only the main glacier
        is returned
        if main_rgi_is given and return_all = True, the main glacier and every
        remaining glacier from the initial gdirs list is returned, possible
        merged as well.
    buffer : float
        buffer around a flowline to first better find an overlap with another
        flowline. And second assure some distance between the lines at a
        junction. Will default to `cfg.PARAMS['kbuffer']`.
    kwargs: keyword argument for the recursive merging

    Returns
    -------
    merged_gdirs: list of all merged :py:class:`oggm.GlacierDirectory`
    """

    if len(gdirs) > 100:
        raise InvalidParamsError('this could take time! I should include an '
                                 'optional parameter to ignore this.')

    # sort all glaciers descending by area
    gdirs.sort(key=lambda x: x.rgi_area_m2, reverse=True)

    # if main glacier is asked, put it in first position
    if main_rgi_id is not None:
        gdir_main = [gd for gd in gdirs if gd.rgi_id == main_rgi_id][0]
        gdirs.remove(gdir_main)
        gdirs = [gdir_main] + gdirs

    merged_gdirs = []
    while len(gdirs) > 1:
        # main glacier is always the first: either given or the largest one
        gdir_main = gdirs.pop(0)
        gdir_merged, gdirs = _recursive_merging(gdirs, gdir_main, **kwargs)
        merged_gdirs.append(gdir_merged)

    # now we have gdirs which contain all the necessary flowlines,
    # time to clean them up
    for gdir in merged_gdirs:
        flowline.clean_merged_flowlines(
            gdir, settings_filesuffix=settings_filesuffix, buffer=buffer)

    if main_rgi_id is not None and return_all is False:
        return [gd for gd in merged_gdirs if main_rgi_id in gd.rgi_id][0]

    # add the remaining glacier to the final list
    merged_gdirs = merged_gdirs + gdirs

    return merged_gdirs


def _recursive_merging(gdirs, gdir_main, glcdf=None, dem_source=None,
                       filename='climate_historical', input_filesuffix=''):
    """ Recursive function to merge all tributary glaciers.

    This function should start with the largest glacier and then be called
    upon all smaller glaciers.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory`
        all glaciers, main and tributary. Preprocessed and initialised
    gdir_main: :py:class:`oggm.GlacierDirectory`
        the current main glacier where the others are merge to
    glcdf: geopandas.GeoDataFrame
        which contains the main glaciers, will be downloaded if None
    filename: str
        Baseline climate file
    dem_source: str
        the DEM source to use
    input_filesuffix: str
        Filesuffix to the climate file

    Returns
    -------
    merged_gdir: :py:class:`oggm.GlacierDirectory`
        the mergeed current main glacier
    gdirs : list of :py:class:`oggm.GlacierDirectory`
        updated list of glaciers, removed the already merged ones
    """
    # find glaciers which intersect with the main
    tributaries = centerlines.intersect_downstream_lines(gdir_main,
                                                         candidates=gdirs)
    if len(tributaries) == 0:
        # if no tributaries: nothing to do
        return gdir_main, gdirs

    # separate those glaciers which are not already found to be a tributary
    gdirs = [gd for gd in gdirs if gd not in tributaries]

    gdirs_to_merge = []

    for trib in tributaries:
        # for each tributary: check if we can merge additional glaciers to it
        merged, gdirs = _recursive_merging(gdirs, trib, glcdf=glcdf,
                                           filename=filename,
                                           input_filesuffix=input_filesuffix,
                                           dem_source=dem_source)
        gdirs_to_merge.append(merged)

    # create merged glacier directory
    gdir_merged = utils.initialize_merged_gdir(
        gdir_main, tribs=gdirs_to_merge, glcdf=glcdf, filename=filename,
        input_filesuffix=input_filesuffix, dem_source=dem_source)

    flowline.merge_to_one_glacier(gdir_merged, gdirs_to_merge,
                                  filename=filename,
                                  input_filesuffix=input_filesuffix)

    return gdir_merged, gdirs


@global_task(log)
def merge_gridded_data(gdirs, output_folder=None,
                       output_filename='gridded_data_merged',
                       output_grid=None,
                       input_file='gridded_data',
                       input_filesuffix='',
                       included_variables='all',
                       preserve_totals=True,
                       smooth_radius=None,
                       use_glacier_mask=True,
                       add_topography=False,
                       keep_dem_file=False,
                       interp='nearest',
                       use_multiprocessing=True,
                       return_dataset=True,
                       reset=False):
    """ This function takes a list of glacier directories and combines their
    gridded_data into a new NetCDF file and saves it into the output_folder. It
    also could merge data from different source files if you provide a list
    of input_file(s) (together with a list of input_filesuffix and a list of
    included_variables).

    Attention: You always should check the first gdir from gdirs as this
    defines the projection of the resulting dataset and the data which is
    merged, if included_variables is set to 'all'.

    Parameters
    ----------
    gdirs : list of :py:class:`oggm.GlacierDirectory` objects
        The glacier directories which should be combined. If an additonal
        dimension than x or y is given (e.g. time) we assume it has the same
        length for all gdirs (we currently do not check). The first gdir in the
        list serves as the template for the merged gridded_data (it defines the
        used projection, if you want to merge all variables they are taken from
        the input data of the first gdir).
    output_folder : str
        Folder where the intermediate files and the final combined gridded data
        should be stored. Default is cfg.PATHS['working_dir']
    output_filename : str
        The name for the resulting file. Default is 'gridded_data_merged'.
    output_grid : salem.gis.Grid
        You can provide a custom grid on which the gridded data should be
        merged on. If None, a combined grid of all gdirs will be constructed.
        Default is None.
    input_file : str or list
        The file(s) which should be merged. If a list is provided the data of
        all files is merged into the same dataset. Default is 'gridded_data'.
    input_filesuffix : str or list
        Potential filesuffix for the input file(s). If input_file is a list,
        input_filesuffix should also be a list of the same length.
        Default is ''.
    included_variables : str or list or list of lists
        The variable(s) which should be merged from the input_file(s). For one
        variable it can be provided as str, otherwise as a list. If set to
        'all' we merge everything. If input_file is a list, include_variables
        should be a list of lists with the same length, where the lists define
        the variables for the individual input_files. Furthermore, if you only
        want to merge a subset of the variables you can define the variable as
        a tuple with the first element being the variable name and the second
        element being the selected coordinates as a dictionary (e.g.
        ('variable', {'time': [0, 1, 2]})). Default is 'all'.
    preserve_totals : bool
        If True we preserve the total value of all float-variables of the
        original file. The total value is defined as the sum of all grid cell
        values times the area of the grid cell (e.g. preserving ice volume).
        Default is True.
    smooth_radius : int
        pixel size of the gaussian smoothing, only used if preserve_totals is
        True. Default is to use cfg.PARAMS['smooth_window'] (i.e. a size in
        meters). Set to zero to suppress smoothing.
    use_glacier_mask : bool
        If True only the data cropped by the glacier mask is included in the
        merged file. You must make sure that the variable 'glacier_mask' exists
        in the input_file(s) (which is the oggm default). Default is True.
    add_topography : bool or str
        If True we try to add the default DEM source of the first glacier
        directory of gdirs. Alternatively you could define a DEM source
        directly as string. Default is False.
    keep_dem_file : bool
        If we add a topography to the merged gridded_data we save the DEM as
        a tiff in the output_folder as an intermediate step. If keep_dem_file
        is True we will keep this file, otherwise we delete it at the end.
        Default is False.
    interp : str
        The interpolation method used by salem.Grid.map_gridded_data. Currently
        available 'nearest' (default), 'linear', or 'spline'.
    use_multiprocessing : bool
        If True the merging is done in parallel using multiprocessing. This
        could require a lot of memory. Default is True.
    return_dataset : bool
        If True the merged dataset is returned. Default is True.
    reset : bool
        If the file defined in output_filename already exists and reset is
        False an error is raised. If reset is True and the file exists it is
        deleted before merging. Default is False.
    """

    # check if output_folder exists, otherwise creates it
    if output_folder is None:
        output_folder = cfg.PATHS['working_dir']
    utils.mkdir(output_folder)

    # for some data we want to set zero values outside of outline to nan
    # (e.g. for visualization purposes)
    vars_setting_zero_to_nan = ['distributed_thickness', 'simulated_thickness',
                                'consensus_ice_thickness',
                                'millan_ice_thickness']

    # check if file already exists
    fpath = os.path.join(output_folder, f'{output_filename}.nc')
    if os.path.exists(fpath):
        if reset:
            os.remove(fpath)
        else:
            raise InvalidWorkflowError(f'The file {output_filename}.nc already'
                                       f' exists in the output folder. If you '
                                       f'want to replace it set reset=True!')

    if not isinstance(input_file, list):
        input_file = [input_file]
    if not isinstance(input_filesuffix, list):
        input_filesuffix = [input_filesuffix]
    if not isinstance(included_variables, list):
        # special case if only one variable should be merged
        included_variables = [included_variables]
    if len(input_file) == 1:
        # in the case of one input file we still convert included_variables
        # into a list of lists
        included_variables = [included_variables]

    if output_grid is None:
        # create a combined salem.Grid object, which serves as canvas/boundaries of
        # the combined glacier region
        output_grid = utils.combine_grids(gdirs)

    if add_topography:
        # ok, lets get a DEM and add it to the final file
        if isinstance(add_topography, str):
            dem_source = add_topography
            dem_gdir = None
        else:
            dem_source = None
            dem_gdir = gdirs[0]
        gis.get_dem_for_grid(output_grid, output_folder,
                             source=dem_source, gdir=dem_gdir)
        # unwrapped is needed to execute process_dem without the entity_task
        # overhead (this would need a valid gdir)
        gis.process_dem.unwrapped(gdir=None, grid=output_grid,
                                  fpath=output_folder,
                                  output_filename=output_filename)
        if not keep_dem_file:
            fpath = os.path.join(output_folder, 'dem.tif')
            if os.path.exists(fpath):
                os.remove(fpath)

            # also delete diagnostics
            fpath = os.path.join(output_folder, 'dem_diagnostics.json')
            if os.path.exists(fpath):
                os.remove(fpath)

    with gis.GriddedNcdfFile(grid=output_grid, fpath=output_folder,
                             basename=output_filename) as nc:

        # adding the data of one file after another to the merged dataset
        for in_file, in_filesuffix, included_var in zip(input_file,
                                                        input_filesuffix,
                                                        included_variables):

            # if want to save all variables, take them from the first gdir
            if 'all' in included_var:
                with xr.open_dataset(
                        gdirs[0].get_filepath(in_file,
                                              filesuffix=in_filesuffix)) as ds:
                    included_var = list(ds.data_vars)

            # add one variable after another
            for var in included_var:
                # check if we only want to merge a subset of the variable
                if isinstance(var, tuple):
                    var, slice_of_var = var
                else:
                    slice_of_var = None

                # do not merge topo variables, for this we have add_topography
                if var in ['topo', 'topo_smoothed', 'topo_valid_mask']:
                    continue

                # check dimensions, if other than y or x it is added to file
                with xr.open_dataset(
                        gdirs[0].get_filepath(in_file,
                                              filesuffix=in_filesuffix)) as ds:
                    ds_templ = ds
                dims = ds_templ[var].dims

                dim_lengths = []
                for dim in dims:
                    if dim == 'y':
                        dim_lengths.append(output_grid.ny)
                    elif dim == 'x':
                        dim_lengths.append(output_grid.nx)
                    else:
                        if slice_of_var is not None:
                            # only keep selected part of the variable
                            if dim in slice_of_var:
                                dim_var = ds_templ[var][dim].sel(
                                    {dim: slice_of_var[dim]})
                            else:
                                dim_var = ds_templ[var][dim]
                        else:
                            dim_var = ds_templ[var][dim]
                        if dim not in nc.dimensions:
                            nc.createDimension(dim, len(dim_var))
                            v = nc.createVariable(dim, 'f4', (dim,), zlib=True)
                            # add attributes
                            for attr in dim_var.attrs:
                                setattr(v, attr, dim_var.attrs[attr])
                            if slice_of_var is not None:
                                if dim in slice_of_var:
                                    v[:] = slice_of_var[dim]
                                else:
                                    v[:] = dim_var.values
                            else:
                                v[:] = dim_var.values
                            # also add potential coords (e.g. calender_year)
                            for coord in dim_var.coords:
                                if coord != dim:
                                    if slice_of_var is not None:
                                        if dim in slice_of_var:
                                            coord_val = ds_templ[coord].sel(
                                                {dim: slice_of_var[dim]}).values
                                        else:
                                            coord_val = ds_templ[coord].values
                                    else:
                                        coord_val = ds_templ[coord].values
                                    tmp_coord = nc.createVariable(
                                        coord, 'f4', (dim,))
                                    tmp_coord[:] = coord_val
                                    for attr in ds_templ[coord].attrs:
                                        setattr(tmp_coord, attr,
                                                ds_templ[coord].attrs[attr])
                        dim_lengths.append(len(dim_var))

                # before merging add variable attributes to final file
                v = nc.createVariable(var, 'f4', dims, zlib=True)
                for attr in ds_templ[var].attrs:
                    setattr(v, attr, ds_templ[var].attrs[attr])

                kwargs_reproject = dict(
                    variable=var,
                    target_grid=output_grid,
                    filename=in_file,
                    filesuffix=in_filesuffix,
                    use_glacier_mask=use_glacier_mask,
                    interp=interp,
                    preserve_totals=preserve_totals,
                    smooth_radius=smooth_radius,
                    slice_of_variable=slice_of_var,
                )

                if use_multiprocessing:
                    r_data = execute_entity_task(
                        gis.reproject_gridded_data_variable_to_grid,
                        gdirs,
                        **kwargs_reproject
                    )

                    # if we continue_on_error and their was a file or a variable
                    # missing some entries could be None, here we filter them
                    r_data = list(filter(lambda e: e is not None, r_data))

                    r_data = np.sum(r_data, axis=0)
                    if var in vars_setting_zero_to_nan:
                        r_data = np.where(r_data == 0, np.nan, r_data)

                    v[:] = r_data
                else:
                    # if we do not use multiprocessing we have to loop over the
                    # gdirs and add the data one after another
                    r_data = np.zeros(dim_lengths)
                    for gdir in gdirs:
                        tmp_data = gis.reproject_gridded_data_variable_to_grid(
                            gdir, **kwargs_reproject)
                        if tmp_data is not None:
                            r_data += tmp_data

                    if var in vars_setting_zero_to_nan:
                        r_data = np.where(r_data == 0, np.nan, r_data)

                    v[:] = r_data

        # and some metadata to the merged dataset
        nc.nr_of_merged_glaciers = len(gdirs)
        nc.rgi_ids = [gdir.rgi_id for gdir in gdirs]

    # finally we set potential additional time coordinates correctly again
    fp = os.path.join(output_folder, output_filename + '.nc')
    ds_was_adapted = False

    with xr.open_dataset(fp) as ds:
        for time_var in ['calendar_year', 'calendar_month',
                         'hydro_year', 'hydro_month']:
            if time_var in ds.data_vars:
                ds = ds.set_coords(time_var)
                ds_was_adapted = True
        ds_adapted = ds.load()

    if ds_was_adapted:
        ds_adapted.to_netcdf(fp)

    if return_dataset:
        return ds_adapted
