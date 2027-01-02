import bz2
import datetime
import glob
import json
import logging
import io
import os
import warnings
import shutil
import subprocess
import sys
import time
import signal
import hashlib
import tarfile
import zipfile
import platform
import pytest
import itertools
from unittest import mock

import numpy as np
import pandas as pd
import xarray as xr
import cftime
from numpy.testing import assert_array_equal, assert_allclose

import oggm
from oggm import utils, workflow, tasks, global_tasks
from oggm.utils import _downloads
from oggm import cfg
from oggm.cfg import SEC_IN_YEAR
from oggm.utils._workflow import compile_to_netcdf
from oggm.tests import TEMP_BIAS_FILE_W5E5_RGI6, GEODETIC_MB_REGIONAL_AVG
from oggm.tests import funcs
from oggm.tests.funcs import (TempEnvironmentVariable,
                              characs_apply_func, init_columbia,
                              init_columbia_eb)
from oggm.utils import shape_factor_adhikari
from oggm.exceptions import (InvalidParamsError, InvalidDEMError,
                             InvalidWorkflowError,
                             DownloadVerificationFailedException,
                             DownloadOutageError, HttpDownloadError,
                             HttpContentTooShortError, FTPSDownloadError)
from oggm.core import flowline, gis

salem = pytest.importorskip('salem')
gpd = pytest.importorskip('geopandas')

# Python 3.12+ gives a deprecation warning if TarFile.extraction_filter is None.
# https://docs.python.org/3.12/library/tarfile.html#tarfile-extraction-filter
if hasattr(tarfile, "fully_trusted_filter"):
    tarfile.TarFile.extraction_filter = staticmethod(tarfile.fully_trusted_filter)  # type: ignore


pytestmark = pytest.mark.test_env("utils")

TEST_GDIR_URL_v11 = ('https://cluster.klima.uni-bremen.de/~oggm/'
                     'test_gdirs/oggm_v1.1/')

TEST_GDIR_URL_v14_L12 = ('https://cluster.klima.uni-bremen.de/~oggm/test_gdirs/'
                         'oggm_v1.4/L1-L2_files/elev_bands/')

TEST_GDIR_URL_v14_L35 = ('https://cluster.klima.uni-bremen.de/~oggm/test_gdirs/'
                         'oggm_v1.4/L3-L5_files/CRU/elev_bands/qc3/pcp2.5/'
                         'no_match/')


def clean_dir(testdir):
    shutil.rmtree(testdir)
    os.makedirs(testdir)


def _read_prcp_fac(gdir):
    # module-level so it can be pickled and sent to multiprocessing workers
    return gdir.settings['prcp_fac']


def _write_settings_keys(gdir, prefix='', n=10):
    # module-level so it can be pickled and sent to multiprocessing workers
    for i in range(n):
        gdir.settings[f'{prefix}_{i}'] = i


@utils.entity_task(logging.getLogger(__name__))
def _task_reading_settings(gdir, settings_filesuffix='', keys=None):
    """Dummy task which reads parameters from the settings."""
    return [gdir.settings[k] for k in keys]


@utils.entity_task(logging.getLogger(__name__))
def _other_task_reading_settings(gdir, settings_filesuffix='', keys=None):
    """A second dummy task which reads parameters from the settings."""
    return [gdir.settings[k] for k in keys]


@utils.entity_task(logging.getLogger(__name__))
def _task_sleeping(gdir, seconds=None):
    """Dummy task which sleeps, by default only for RGI60-11.00002."""
    if seconds is None:
        seconds = 30 if gdir.rgi_id == 'RGI60-11.00002' else 0
    time.sleep(seconds)
    return gdir.rgi_id


@utils.entity_task(logging.getLogger(__name__))
def _task_failing(gdir):
    """Dummy task which fails."""
    raise RuntimeError('This task fails')


@utils.entity_task(logging.getLogger(__name__))
def _task_calling_sleeping_tasks(gdir, n=1, seconds=0, **kwargs):
    """Dummy task which calls another task several times."""
    for _ in range(n):
        _task_sleeping(gdir, seconds=seconds, **kwargs)
    return n


def _download_lock_type(gdir):
    # module-level so it can be pickled and sent to multiprocessing workers
    return type(utils.get_lock()).__name__


@utils.entity_task(logging.getLogger(__name__))
def _task_logging(gdir):
    """Dummy task which logs, and returns the logging level of its process."""
    log = logging.getLogger(__name__)
    log.info('info message from a worker')
    log.workflow('workflow message from a worker')
    return logging.getLogger().level


# module-level so they can be pickled and sent to multiprocessing workers
@utils.entity_task(logging.getLogger(__name__), workflow_return_value=False)
def _task_with_costly_return(gdir):
    """Dummy task standing in for the run_* tasks."""
    return np.zeros(10)


@utils.entity_task(logging.getLogger(__name__))
def _task_with_cheap_return(gdir):
    """Dummy task whose return value is worth collecting."""
    return gdir.rgi_id


class TestFuncs(object):

    def test_show_versions(self):
        # just see that it runs
        out = utils.show_versions()
        assert len(out) > 30

    def test_signchange(self):
        ts = pd.Series([-2., -1., 1., 2., 3], index=np.arange(5))
        sc = utils.signchange(ts)
        assert_array_equal(sc, [0, 0, 1, 0, 0])
        ts = pd.Series([-2., -1., 1., 2., 3][::-1], index=np.arange(5))
        sc = utils.signchange(ts)
        assert_array_equal(sc, [0, 0, 0, 1, 0])

    def test_smooth(self):
        a = np.array([1., 4, 7, 7, 4, 1])
        b = utils.smooth1d(a, 3, kernel='mean')
        assert_allclose(b, [3, 4, 6, 6, 4, 3])
        kernel = [0.60653066, 1., 0.60653066]
        b = utils.smooth1d(a, 3, kernel=kernel)
        c = utils.smooth1d(a, 3)
        assert_allclose(b, c)

    def test_weighted_quantile_1d(self):

        data = np.array([1., 2., 3., 4., 5.])

        # With equal weights this is the plain median
        w = np.ones(5)
        assert_allclose(utils.weighted_quantile_1d(data, w, 0.5),
                        np.median(data))
        assert_allclose(utils.weighted_quantile_1d(data[:4], w[:4], 0.5),
                        np.median(data[:4]))

        # The extremes
        assert_allclose(utils.weighted_quantile_1d(data, w, 0), data.min())
        assert_allclose(utils.weighted_quantile_1d(data, w, 1), data.max())

        # Order does not matter
        assert_allclose(utils.weighted_quantile_1d(data[::-1], w, 0.5),
                        np.median(data))

        # Two values: the result is pulled towards the heavier one, and the
        # two mirrored cases are symmetric
        lo = utils.weighted_quantile_1d([0., 1.], [3., 1.], 0.5)
        hi = utils.weighted_quantile_1d([0., 1.], [1., 3.], 0.5)
        assert lo < 0.5 < hi
        assert_allclose(lo, 1 - hi)
        assert_allclose(utils.weighted_quantile_1d([0., 1.], [1., 1.], 0.5), 0.5)

        # Weighting one value out is like removing it
        assert_allclose(utils.weighted_quantile_1d(data, [1, 1, 1, 1, 0], 0.5),
                        utils.weighted_quantile_1d(data[:4], w[:4], 0.5))

        with pytest.raises(InvalidParamsError):
            utils.weighted_quantile_1d(data, w, 1.5)
        with pytest.raises(ZeroDivisionError):
            utils.weighted_quantile_1d(data, np.zeros(5), 0.5)

    def test_utm_proj4_from_lonlat(self):

        # A forced zone is returned as-is, without any lookup
        assert utils.utm_proj4_from_lonlat(0, 0, utm_zone=32) == \
            {'proj': 'utm', 'zone': 32}

        # Regular mid-latitude points resolve to their EPSG UTM code
        # (lon=10, lat=45 -> zone 32N -> EPSG:32632)
        assert utils.utm_proj4_from_lonlat(10, 45) == '32632'
        # Southern hemisphere -> 327xx
        assert utils.utm_proj4_from_lonlat(10, -45) == '32732'

        # Beyond UTM's validity band (>84N, <80S) there is no zone: we want a
        # clear InvalidParamsError, not a cryptic IndexError (see #1945).
        for lat in [85, 89, -81, -89]:
            with pytest.raises(InvalidParamsError):
                utils.utm_proj4_from_lonlat(10, lat)

    def test_filter_rgi_name(self):

        name = 'Tustumena Glacier                              \x9c'
        expected = 'Tustumena Glacier'
        assert utils.filter_rgi_name(name) == expected

        name = 'Hintereisferner                                À'
        expected = 'Hintereisferner'
        assert utils.filter_rgi_name(name) == expected

        name = 'SPECIAL GLACIER                                3'
        expected = 'Special Glacier'
        assert utils.filter_rgi_name(name) == expected

    def test_floatyear_to_date(self):

        r = utils.floatyear_to_date(0)
        assert r == (0, 1)

        y, m = utils.floatyear_to_date([0, 1])
        np.testing.assert_array_equal(y, [0, 1])
        np.testing.assert_array_equal(m, [1, 1])

        y, m = utils.floatyear_to_date([0.00001, 1.00001])
        np.testing.assert_array_equal(y, [0, 1])
        np.testing.assert_array_equal(m, [1, 1])

        y, m = utils.floatyear_to_date([0.99999, 1.99999])
        np.testing.assert_array_equal(y, [0, 1])
        np.testing.assert_array_equal(m, [12, 12])

        # test a leap year
        y, m, d = utils.floatyear_to_date(1980.1612021857923, return_day=True)
        assert y == 1980
        assert m == 2
        assert d == 29

        # test correct floor behaviour, this is very close to 1981.09.01
        y, m, d = utils.floatyear_to_date(1981.6657534246575, return_day=True)
        assert y == 1981
        assert m == 8
        assert d == 31
        y, m, d = utils.floatyear_to_date(1981.6657534246576, return_day=True)
        assert y == 1981
        assert m == 9
        assert d == 1

    def test_date_to_floatyear(self):

        r = utils.date_to_floatyear(0, 1)
        assert r == 0

        r = utils.date_to_floatyear(1, 1)
        assert r == 1

        r = utils.date_to_floatyear([0, 1], [1, 1])
        np.testing.assert_array_equal(r, [0, 1])

        yr = utils.date_to_floatyear([1998, 1998], [6, 7])
        y, m = utils.floatyear_to_date(yr)
        np.testing.assert_array_equal(y, [1998, 1998])
        np.testing.assert_array_equal(m, [6, 7])

        yr = utils.date_to_floatyear([1998, 1998], [2, 3])
        y, m = utils.floatyear_to_date(yr)
        np.testing.assert_array_equal(y, [1998, 1998])
        np.testing.assert_array_equal(m, [2, 3])

        time = pd.date_range('1/1/1800', periods=300*12-11, freq='MS')
        yr = utils.date_to_floatyear(time.year, time.month)
        y, m = utils.floatyear_to_date(yr)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)

        myr = utils.float_years_timeseries(1800, 2099)
        y, m = utils.floatyear_to_date(myr)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)

        myr = utils.float_years_timeseries(1800, ny=300)
        y, m = utils.floatyear_to_date(myr)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)

        time = pd.period_range('0001-01', '6000-1', freq='M')
        myr = utils.float_years_timeseries(1, 6000)
        y, m = utils.floatyear_to_date(myr)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)

        time = pd.period_range('0001-01', '6000-12', freq='M')
        myr = utils.float_years_timeseries(1, 6000, include_last_year=True)
        y, m = utils.floatyear_to_date(myr)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)

        with pytest.raises(ValueError):
            utils.float_years_timeseries(1)

        # test daily timeseries
        myr = utils.float_years_timeseries(1800, 2099, daily=True)
        time = pd.date_range('1/1/1800', periods=len(myr), freq='D')
        y, m, d = utils.floatyear_to_date(myr, return_day=True)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)
        np.testing.assert_array_equal(d, time.day)

        myr = utils.float_years_timeseries(1800, ny=300, daily=True)
        y, m, d = utils.floatyear_to_date(myr, return_day=True)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)
        np.testing.assert_array_equal(d, time.day)

        time = pd.period_range('0001-01', '6000-1', freq='D')
        myr = utils.float_years_timeseries(1, 6000, daily=True)
        y, m, d = utils.floatyear_to_date(myr, return_day=True)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)
        np.testing.assert_array_equal(d, time.day)

        time = pd.period_range('0001-01-01', '6000-12-31', freq='D')
        myr = utils.float_years_timeseries(1, 6000, daily=True,
                                           include_last_year=True)
        y, m, d = utils.floatyear_to_date(myr, return_day=True)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)
        np.testing.assert_array_equal(d, time.day)

    def test_round_trip_floating_point_year(self):
        # monthly round trip for all dates between 0000 and 3000
        months_arr = np.arange(np.datetime64('0000-01', 'M'),
                               np.datetime64('3001-01', 'M'),
                               dtype='datetime64[M]')
        years = months_arr.astype('datetime64[Y]').astype(int) + 1970
        months = (months_arr.astype('datetime64[M]').astype(int) % 12) + 1

        fy = utils.date_to_floatyear(years, months)
        y2, m2 = utils.floatyear_to_date(fy)

        ok = (years == y2) & (months == m2)
        assert sum(~ok) == 0

        y2, m2, d2 = utils.floatyear_to_date(fy, return_day=True)
        ok = (years == y2) & (months == m2) & ([d == 1 for d in d2])
        assert sum(~ok) == 0

        # daily roundtrip for all dates between 0000 and 3000
        start = np.datetime64('0000-01-01', 'D')
        end_exclusive = np.datetime64('3001-01-01', 'D')
        dates = np.arange(start, end_exclusive, dtype='datetime64[D]')

        years = dates.astype('datetime64[Y]').astype(int) + 1970
        months = (dates.astype('datetime64[M]').astype(int) % 12) + 1
        mstart = dates.astype('datetime64[M]').astype('datetime64[D]')
        days = (dates - mstart).astype(int) + 1

        fy = utils.date_to_floatyear(years, months, days)
        y2, m2, d2 = utils.floatyear_to_date(fy, return_day=True)

        ok = (years == y2) & (months == m2) & (days == d2)
        assert sum(~ok) == 0

    def test_floatyear_to_date_scalar(self):
        # the scalar fast path must give the same results as the vectorized one
        rng = np.random.default_rng(0)
        yrs = np.arange(1000, 2101)
        mm, yy = np.meshgrid(np.arange(1, 13), np.arange(1800, 2101))
        dates = [rng.uniform(1000, 2100, 20000),
                 # month starts
                 utils.date_to_floatyear(yy.ravel(), mm.ravel()),
                 # integer years and just below
                 yrs.astype(np.float64),
                 np.nextafter(yrs.astype(np.float64), 0)]
        # day starts in 365- and 366-day years
        for y in [1900, 1999, 2000, 2001, 2004]:
            n = utils.get_days_of_year(y, use_leap_years=True)
            dates.append(y + np.arange(n) / n)
        dates = np.concatenate(dates)

        for return_day in [False, True]:
            ref = utils.floatyear_to_date(dates, return_day=return_day)
            out = np.array([utils.floatyear_to_date(d, return_day=return_day)
                            for d in dates]).T
            for r, o in zip(ref, out):
                np.testing.assert_array_equal(r, o)

        # scalar types
        for yr in [2000.5, np.float64(2000.5), np.array(2000.5)]:
            y, m = utils.floatyear_to_date(yr)
            assert isinstance(y, np.int64) and isinstance(m, np.int64)
            assert (y, m) == (2000, 7)
        assert utils.floatyear_to_date(2000) == (2000, 1)

    # 1899-12-22 to 1900-03-11 (1900 is not a leap year) and 1999-12-22 to
    # 2000-03-10 (2000 is one), in days since 1801-01-01
    _days_1801 = np.append(np.arange(36149, 36229), np.arange(72673, 72753))

    @pytest.mark.parametrize('units, calendar, values, use_cftime', [
        # the files written by OGGM
        ('days since 1801-01-01 00:00:00', 'standard', _days_1801, False),
        ('days since 1801-01-01 00:00:00', 'gregorian', _days_1801, False),
        ('days since 1801-01-01 00:00:00', 'proleptic_gregorian', _days_1801,
         False),
        # no calendar attribute: standard
        ('days since 1801-01-01 00:00:00', None, _days_1801, False),
        # other ways to write midnight
        ('days since 1801-01-01', 'standard', _days_1801, False),
        ('days since 1801-1-1 00:00', 'standard', _days_1801, False),
        ('days since 1801-01-01T00:00:00.0', 'standard', _days_1801, False),
        # whole days as floats, and negative days
        ('days since 1801-01-01 00:00:00', 'standard',
         _days_1801.astype(np.float64), False),
        ('days since 2000-03-01 00:00:00', 'standard', np.arange(-70, 400),
         False),
        # the first day of the Gregorian calendar
        ('days since 1582-10-15 00:00:00', 'standard', np.arange(0, 100),
         False),
        # other calendars
        ('days since 1801-01-01 00:00:00', 'noleap', _days_1801, True),
        ('days since 1801-01-01 00:00:00', '360_day', _days_1801, True),
        ('days since 1801-01-01 00:00:00', 'julian', _days_1801, True),
        # parts of days
        ('days since 1801-01-01 00:00:00', 'standard', _days_1801 + 0.75,
         True),
        # reference which is not at midnight, or with a time zone
        ('days since 1801-01-01 12:00:00', 'standard', _days_1801, True),
        ('days since 1801-01-01 00:00:00 -06:00', 'standard', _days_1801,
         True),
        # other units
        ('hours since 1801-01-01 00:00:00', 'standard', _days_1801 * 24,
         True),
        # dates before the Gregorian reform
        ('days since 1500-01-01 00:00:00', 'standard', np.arange(0, 400),
         True),
        ('days since 1582-10-15 00:00:00', 'standard', np.arange(-10, 10),
         True),
        # reference before the reform, dates after: the calendars count the
        # days in between differently
        ('days since 0001-01-01 00:00:00', 'standard',
         np.arange(730000, 730400), True),
        ('days since 0001-01-01 00:00:00', 'proleptic_gregorian',
         np.arange(730000, 730400), True),
    ])
    def test_decode_time_axis(self, tmp_path, units, calendar, values,
                              use_cftime):
        fpath = tmp_path / 'time.nc'
        with utils.ncDataset(fpath, 'w') as nc:
            nc.createDimension('time', None)
            v = nc.createVariable('time', values.dtype, ('time',))
            v.units = units
            if calendar is not None:
                v.calendar = calendar
            v[:] = values

        with utils.ncDataset(fpath) as nc:
            time = nc.variables['time']
            # this is how it was done before
            ref = cftime.num2date(time[:], units,
                                  calendar=calendar or 'standard')
            with mock.patch('cftime.num2date',
                            wraps=cftime.num2date) as num2date:
                years, months, days = utils.decode_time_axis(time)
            assert num2date.called == use_cftime

        for out, attr in [(years, 'year'), (months, 'month'), (days, 'day')]:
            assert out.dtype == np.int64
            assert_array_equal(out, [getattr(t, attr) for t in ref])

        if calendar in (None, 'standard') and not use_cftime:
            # we know what to expect here
            y, m, d = units.split()[2].split('T')[0].split('-')
            d0 = datetime.date(int(y), int(m), int(d))
            dates = [d0 + datetime.timedelta(days=int(v)) for v in values]
            assert_array_equal(years, [t.year for t in dates])
            assert_array_equal(months, [t.month for t in dates])
            assert_array_equal(days, [t.day for t in dates])
            if values is self._days_1801:
                assert (years[0], months[0], days[0]) == (1899, 12, 22)
                # no 29th of February in 1900, one in 2000
                feb29 = (months == 2) & (days == 29)
                assert_array_equal(years[feb29], [2000])
                # year boundaries
                assert_array_equal(np.nonzero(np.diff(years))[0], [9, 79, 89])

    def test_date_to_floatyear_scalar(self):
        # the scalar fast path must give the same results as the vectorized one
        yy, mm, dd = np.meshgrid(np.arange(1800, 2101), np.arange(1, 13),
                                 np.arange(1, 33))  # incl. day overflows
        yy, mm, dd = yy.ravel(), mm.ravel(), dd.ravel()

        ref = utils.date_to_floatyear(yy, mm, dd)
        out = np.array([utils.date_to_floatyear(y, m, d)
                        for y, m, d in zip(yy, mm, dd)])
        np.testing.assert_array_equal(ref, out)

        ref = utils.date_to_floatyear(yy, mm)
        out = np.array([utils.date_to_floatyear(y, m) for y, m in zip(yy, mm)])
        np.testing.assert_array_equal(ref, out)

        # scalar types
        for y in [2000, np.int64(2000), np.array(2000), 2000.]:
            r = utils.date_to_floatyear(y, 7)
            assert isinstance(r, np.float64)
            assert r == utils.date_to_floatyear([2000], [7])[0]
        assert utils.date_to_floatyear(2000, 12, 32) == 2001

    def test_get_time_functions_scalar_path(self):
        """The scalar fast paths give the same result as the array paths."""
        from calendar import monthrange, isleap
        from oggm.utils._funcs import (get_days_of_year, get_seconds_of_year,
                                       get_days_of_month, get_seconds_of_month)

        # Every day of 1896-2104 (around the 1900 and 2100 non-leap years)
        dates = [(y, m, d) for y in range(1896, 2105) for m in range(1, 13)
                 for d in range(1, monthrange(y, m)[1] + 1)]
        y, m, d = np.array(dates).T
        fy = utils.date_to_floatyear(y, m, d)
        for leap in [False, True]:
            dm = np.array([monthrange(a, b)[1] for a, b in zip(y, m)])
            if not leap:
                dm = np.where(m == 2, 28, dm)
            dy = np.array([366 if (leap and isleap(a)) else 365 for a in y])
            for fn, ref in [(get_days_of_month, dm),
                            (get_seconds_of_month, dm * 86400),
                            (get_days_of_year, dy),
                            (get_seconds_of_year, dy * 86400)]:
                np.testing.assert_array_equal(fn(fy, use_leap_years=leap), ref)
                for cast in [float, np.float64]:
                    out = [fn(cast(f), use_leap_years=leap) for f in fy]
                    np.testing.assert_array_equal(out, ref)
                assert type(fn(fy[0], use_leap_years=leap)) is int
                assert type(fn(np.array(fy[0]), use_leap_years=leap)) is int
            # Integer years: January, or the whole year
            assert get_days_of_month(2000, use_leap_years=leap) == 31
            assert get_days_of_year(np.int64(2000), use_leap_years=leap) == (
                366 if leap else 365)

    def test_get_time_functions(self):
        """Test scalar and array behavior of get_{days,seconds}_of_{year,month}."""
        from oggm.utils._funcs import (get_days_of_year, get_seconds_of_year,
                                       get_days_of_month, get_seconds_of_month)

        # --- scalar input must return int ---
        # no-leap: always 365
        assert get_days_of_year(1980.0) == 365
        assert isinstance(get_days_of_year(1980.0), int)
        # leap-year aware: 1980 and 1984 are leap, 1981–1983 are not
        assert get_days_of_year(1980.0, use_leap_years=True) == 366
        assert isinstance(get_days_of_year(1980.0, use_leap_years=True), int)
        assert get_days_of_year(1981.0, use_leap_years=True) == 365
        assert get_days_of_year(1984.0, use_leap_years=True) == 366

        assert get_seconds_of_year(1980.0) == 365 * 86400
        assert get_seconds_of_year(1980.0, use_leap_years=True) == 366 * 86400
        assert get_seconds_of_year(1981.0, use_leap_years=True) == 365 * 86400

        # February: 29 days in a leap year, 28 otherwise
        feb_1980 = utils.date_to_floatyear(1980, 2)
        feb_1981 = utils.date_to_floatyear(1981, 2)
        assert get_days_of_month(feb_1980, use_leap_years=True) == 29
        assert get_days_of_month(feb_1981, use_leap_years=True) == 28
        assert get_days_of_month(feb_1980, use_leap_years=False) == 28
        assert isinstance(get_days_of_month(feb_1980, use_leap_years=True), int)

        assert get_seconds_of_month(feb_1980, use_leap_years=True) == 29 * 86400
        assert get_seconds_of_month(feb_1981, use_leap_years=True) == 28 * 86400

        # --- array input must return np.ndarray of int64 ---
        years = np.array([1980., 1981., 1982., 1983., 1984.])

        days = get_days_of_year(years, use_leap_years=True)
        assert isinstance(days, np.ndarray)
        np.testing.assert_array_equal(days, [366, 365, 365, 365, 366])

        secs = get_seconds_of_year(years, use_leap_years=True)
        assert isinstance(secs, np.ndarray)
        np.testing.assert_array_equal(secs, days * 86400)

        # no-leap array: all 365
        days_noleap = get_days_of_year(years, use_leap_years=False)
        assert isinstance(days_noleap, np.ndarray)
        np.testing.assert_array_equal(days_noleap, np.full(5, 365))

        # monthly array for 1980 (leap year): February must have 29 days
        monthly = utils.float_years_timeseries(1980., 1981.)
        days_per_month = get_days_of_month(monthly, use_leap_years=True)
        assert isinstance(days_per_month, np.ndarray)
        _, m = utils.floatyear_to_date(monthly)
        np.testing.assert_array_equal(days_per_month[m == 2], [29])

        secs_per_month = get_seconds_of_month(monthly, use_leap_years=True)
        np.testing.assert_array_equal(secs_per_month, days_per_month * 86400)

    @pytest.mark.parametrize("d,w", [
        (np.arange(10), np.arange(10)),
        (np.arange(10)-5, np.arange(10)-5),
        (np.random.random(1000), np.random.random(1000)),
        ([2], [1]),
        ([0], [1]),
    ])
    def test_weighted_avg(self, d, w):
        r1 = utils.weighted_average_1d(d, weights=w)
        r2 = np.average(d, weights=w)
        assert_allclose(r1, r2)

    def test_weighted_avg_fail(self):
        d, w = ([0], [0])
        with pytest.raises(ZeroDivisionError):
            utils.weighted_average_1d(d, weights=w)

    @pytest.mark.parametrize("d,w", [
        (np.arange(10), np.arange(10)),
        (np.arange(10)-5, np.arange(10)-5),
        (np.random.random(1000), np.random.random(1000)),
        ([[2, 1]], [1]),
        ([[0, 1]], [1]),
    ])
    def test_weighted_avg_2d(self, d, w):
        if not isinstance(d, list):
            d = d[:, None] + d
        r1 = utils.weighted_average_2d(d, weights=w)
        r2 = np.average(d, weights=w, axis=0)
        assert_allclose(r1, r2)

    def test_weighted_avg_2d_fail(self):
        d, w = ([0, 0], [0])
        with pytest.raises(ZeroDivisionError):
            utils.weighted_average_2d(d, weights=w)

    @pytest.mark.parametrize(
            "in_data,out_type",
            [
                (np.empty(1), float),
                (np.empty(5,), np.ndarray),
                ([1.0], float),
                ([1.0, 2.0], np.ndarray),
            ]
        )
    def test_set_array_type(self, in_data, out_type):
        out_data = utils.set_array_type(in_data)
        assert isinstance(out_data, out_type)

    def test_hydro_convertion(self):

        # October
        y, m = utils.hydrodate_to_calendardate(1, 1, start_month=10)
        assert (y, m) == (0, 10)
        y, m = utils.hydrodate_to_calendardate(1, 4, start_month=10)
        assert (y, m) == (1, 1)
        y, m = utils.hydrodate_to_calendardate(1, 12, start_month=10)
        assert (y, m) == (1, 9)

        y, m = utils.hydrodate_to_calendardate([1, 1, 1], [1, 4, 12],
                                               start_month=10)
        np.testing.assert_array_equal(y, [0, 1, 1])
        np.testing.assert_array_equal(m, [10, 1, 9])

        y, m = utils.calendardate_to_hydrodate(1, 1, start_month=10)
        assert (y, m) == (1, 4)
        y, m = utils.calendardate_to_hydrodate(1, 9, start_month=10)
        assert (y, m) == (1, 12)
        y, m = utils.calendardate_to_hydrodate(1, 10, start_month=10)
        assert (y, m) == (2, 1)

        y, m = utils.calendardate_to_hydrodate([1, 1, 1], [1, 9, 10],
                                               start_month=10)
        np.testing.assert_array_equal(y, [1, 1, 2])
        np.testing.assert_array_equal(m, [4, 12, 1])

        # Roundtrip
        time = pd.period_range('0001-01', '1000-12', freq='M')
        y, m = utils.calendardate_to_hydrodate(time.year, time.month,
                                               start_month=10)
        y, m = utils.hydrodate_to_calendardate(y, m, start_month=10)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)

        # April
        y, m = utils.hydrodate_to_calendardate(1, 1, start_month=4)
        assert (y, m) == (0, 4)
        y, m = utils.hydrodate_to_calendardate(1, 4, start_month=4)
        assert (y, m) == (0, 7)
        y, m = utils.hydrodate_to_calendardate(1, 9, start_month=4)
        assert (y, m) == (0, 12)
        y, m = utils.hydrodate_to_calendardate(1, 10, start_month=4)
        assert (y, m) == (1, 1)
        y, m = utils.hydrodate_to_calendardate(1, 12, start_month=4)
        assert (y, m) == (1, 3)

        y, m = utils.hydrodate_to_calendardate([1, 1, 1], [1, 4, 12],
                                               start_month=4)
        np.testing.assert_array_equal(y, [0, 0, 1])
        np.testing.assert_array_equal(m, [4, 7, 3])

        # Roundtrip
        time = pd.period_range('0001-01', '1000-12', freq='M')
        y, m = utils.calendardate_to_hydrodate(time.year, time.month,
                                               start_month=4)
        y, m = utils.hydrodate_to_calendardate(y, m, start_month=4)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)

        # January
        # hydro year/month corresponds to calendar year/month
        y, m = utils.hydrodate_to_calendardate(1, 1, start_month=1)
        assert (y, m) == (1, 1)
        y, m = utils.hydrodate_to_calendardate(1, 4, start_month=1)
        assert (y, m) == (1, 4)
        y, m = utils.hydrodate_to_calendardate(1, 12, start_month=1)
        assert (y, m) == (1, 12)

        y, m = utils.hydrodate_to_calendardate([1, 1, 1], [1, 4, 12],
                                               start_month=1)
        np.testing.assert_array_equal(y, [1, 1, 1])
        np.testing.assert_array_equal(m, [1, 4, 12])

        y, m = utils.calendardate_to_hydrodate(1, 1, start_month=1)
        assert (y, m) == (1, 1)
        y, m = utils.calendardate_to_hydrodate(1, 9, start_month=1)
        assert (y, m) == (1, 9)
        y, m = utils.calendardate_to_hydrodate(1, 10, start_month=1)
        assert (y, m) == (1, 10)

        y, m = utils.calendardate_to_hydrodate([1, 1, 1], [1, 9, 10],
                                               start_month=1)
        np.testing.assert_array_equal(y, [1, 1, 1])
        np.testing.assert_array_equal(m, [1, 9, 10])

        # Roundtrip
        time = pd.period_range('0001-01', '1000-12', freq='M')
        y, m = utils.calendardate_to_hydrodate(time.year, time.month,
                                               start_month=1)
        y, m = utils.hydrodate_to_calendardate(y, m, start_month=1)
        np.testing.assert_array_equal(y, time.year)
        np.testing.assert_array_equal(m, time.month)

    def get_cftime_index(
        self, start_day: int = 65286, years: int = 3
    ) -> np.ndarray:
        """Get a time index with cftime datetimes."""
        end_day = start_day + (365 * years) + 1
        days = np.arange(start_day, end_day)
        units = "days since 1801-01-01"
        time_index = cftime.num2date(days[:], units=units, calendar="standard")
        return time_index

    def test_get_cftime_index(self):
        test_time_index = cftime.num2date(
            np.arange(65286, 66382),
            units="days since 1801-01-01",
            calendar="standard",
        )
        compare_time_index = self.get_cftime_index(start_day=65286, years=3)
        assert len(compare_time_index) == len(test_time_index)
        assert (compare_time_index[:] == test_time_index[:]).all()

    def get_expected_hydrodate_matrix(self, julian_year=1979):
        """Get expected hydrological months and years.

        Generates expected hydrological months and years for all
        Julian months and possible hydrological start months.

        Parameters
        ----------
        julian_year : int, default 1979
            The reference calendar year.

        Returns
        -------
        tuple[np.ndarray]
            Two matrices M[i,j], Y[i,j] where i is a hydrological year's
            start month and j is the Julian calendar month.
            * Month matrix: the element at (i,j) is the expected
            hydrological month. Diagonal = 1.
            * Year matrix: the element at (i, j) is the expected
            hydrological year. Diagonal and above = julian_year,
            below the diagonal = julian_year - 1.

        """
        nx = 13
        months = np.diag(np.full(nx - 1, 1))
        for i in range(2, nx):
            months = (
                months
                + np.diag(np.full(nx - i, i), i - 1)
                + np.diag(np.full(nx - i, nx + 1 - i), -i + 1)
            )

        years = np.full(nx * nx, julian_year).reshape(nx, nx)
        years += np.tril(np.full(nx, -1), -1)

        return months, years

    @pytest.mark.parametrize("julian_year", [1979, 1980])  # leap year
    def test_get_expected_hydrodate_matrix(self, julian_year):

        months, years = self.get_expected_hydrodate_matrix(
            julian_year=julian_year
        )
        nx = 12
        for i in range(nx):
            np.all(np.diagonal(months, offset=i) == i + 1)
            np.testing.assert_array_equal(
                months[0, i:], np.arange(i + 1, nx + 1)
            )
            np.testing.assert_array_less(months, nx + 1)
            np.testing.assert_array_less(-months, 0)  # no array_greater

        np.testing.assert_array_less(years, julian_year + 1)
        np.testing.assert_array_equal(
            years[np.triu_indices_from(years, 0)], julian_year
        )
        np.testing.assert_array_equal(
            years[np.tril_indices_from(years, -1)], julian_year - 1
        )

    def get_expected_julian_matrix(self, hydro_year=1979) -> tuple:
        """Get expected hydrological months and years.

        Generates expected hydrological months and years for all
        Julian months and possible hydrological start months.

        Parameters
        ----------
        hydro_year : int, default 1979
            The reference hydrological year.

        Returns
        -------
        tuple[np.ndarray]
            Two matrices M[i,j], Y[i,j] where i is a hydrological year's
            start month and j is the hydrological calendar month.
            * Month matrix: the element at (i,j) is the expected
            Julian month. Diagonal = 1.
            * Year matrix: the element at (i, j) is the expected
            Julian year. Diagonal and below = hydrological_year + 1,
            above the diagonal = hydrological_year
        """
        nx = 12
        months = np.zeros((nx, nx), dtype=int)
        for i in range(nx):
            np.all(np.diagonal(months, offset=i) == i + 1)
            months[i, :] = np.arange(1 + i, nx + i + 1)
        mask = np.where(months > nx)
        months[mask] = months[mask] - nx

        years = np.full(nx * nx, hydro_year).reshape(nx, nx)
        years[mask] += 1

        return months, years

    @pytest.mark.parametrize("hydro_year", [1979, 1980])  # leap year
    def test_get_expected_julian_matrix(self, hydro_year):

        months, years = self.get_expected_julian_matrix(hydro_year=hydro_year)
        months = np.fliplr(months)  # all elements in a diag are equal
        years = np.fliplr(years)
        nx = 12
        for i in range(nx):
            np.all(np.diagonal(months, offset=i) == i + 1)
            np.testing.assert_array_less(months, nx + 1)
            np.testing.assert_array_less(-months, 0)  # no array_greater

        np.testing.assert_array_less(years, hydro_year + 2)
        np.testing.assert_array_less(-years, -hydro_year + 1)
        np.testing.assert_array_equal(
            years[np.triu_indices_from(years, 0)], hydro_year
        )
        np.testing.assert_array_equal(
            years[np.tril_indices_from(years, -1)], hydro_year + 1
        )

    @pytest.mark.parametrize("julian_year", [1979, 1980])  # leap year
    @pytest.mark.parametrize(
        "start_month", np.arange(1, 13), ids=[f"{i}" for i in np.arange(1, 13)]
    )
    def test_calendardate_to_hydrodate_cftime(self, start_month, julian_year):
        expected_months, _ = self.get_expected_hydrodate_matrix(
            julian_year=julian_year
        )
        for julian_start_month in range(1, 13):
            cf_date = cftime.datetime(
                julian_year, julian_start_month, 1, calendar="standard"
            )
            julian_start_day = cftime.date2num(
                cf_date, units="days since 1801-01-01"
            )
            time_index = self.get_cftime_index(start_day=julian_start_day)

            compare_index = utils.calendardate_to_hydrodate_cftime(
                dates=time_index, start_month=start_month
            )
            assert len(compare_index) == len(time_index)
            expected = expected_months[start_month - 1, julian_start_month - 1]
            if start_month <= julian_start_month:
                assert compare_index[0].year == julian_year
                assert compare_index[0].month == expected
            else:
                assert compare_index[0].year == julian_year - 1
                assert compare_index[0].month == expected
            assert compare_index[0].day == 1

    @pytest.mark.parametrize("hydro_year", [1979, 1980])  # leap year
    @pytest.mark.parametrize(
        "start_month", np.arange(1, 13), ids=[f"{i}" for i in np.arange(1, 13)]
    )
    def test_hydrodate_to_calendardate_cftime(self, start_month, hydro_year):
        expected_months, _ = self.get_expected_julian_matrix(
            hydro_year=hydro_year
        )
        for hydro_start_month in range(1, 13):
            cf_date = cftime.datetime(
                hydro_year, hydro_start_month, 1, calendar="standard"
            )
            hydro_start_day = cftime.date2num(
                cf_date, units="days since 1801-01-01"
            )
            time_index = self.get_cftime_index(start_day=hydro_start_day)

            compare_index = utils.hydrodate_to_calendardate_cftime(
                dates=time_index, start_month=start_month
            )
            assert len(compare_index) == len(time_index)
            expected = expected_months[start_month - 1, hydro_start_month - 1]
            if start_month + hydro_start_month > 13:
                assert compare_index[0].year == hydro_year + 1
                assert compare_index[0].month == expected
            else:
                assert compare_index[0].year == hydro_year
                assert compare_index[0].month == expected
            assert compare_index[0].day == 1

    def test_rgi_meta(self):
        cfg.initialize()
        reg_names, subreg_names = utils.parse_rgi_meta(version='6')
        assert len(reg_names) == 20
        assert reg_names.loc[3].values[0] == 'Arctic Canada North'

    def test_adhikari_shape_factors(self):
        factors_rectangular = np.array([0.2, 0.313, 0.558, 0.790,
                                        0.884, 0.929, 0.954, 0.990, 1.])
        factors_parabolic = np.array([0.2, 0.251, 0.448, 0.653,
                                      0.748, 0.803, 0.839, 0.917, 1.])
        w = np.array([0.1, 0.5, 1, 2, 3, 4, 5, 10, 50])
        h = 0.5 * np.ones(w.shape)
        is_rect = h.copy()
        np.testing.assert_equal(shape_factor_adhikari(w, h, is_rect),
                                factors_rectangular)
        np.testing.assert_equal(shape_factor_adhikari(w, h, is_rect*0.),
                                factors_parabolic)

    def test_clips(self):

        a = np.arange(50) - 5
        assert_array_equal(np.clip(a, None, 10), utils.clip_max(a, 10))
        assert_array_equal(np.clip(a, 0, None), utils.clip_min(a, 0))
        assert_array_equal(np.clip(a, 0, 10), utils.clip_array(a, 0, 10))

        for a in [-1, 2, 12]:
            assert_array_equal(np.clip(a, 0, 10), utils.clip_scalar(a, 0, 10))
            assert_array_equal(np.clip(a, None, 10), utils.clip_max(a, 10))
            assert_array_equal(np.clip(a, 0, None), utils.clip_min(a, 0))

    def test_clips_performance(self):
        import timeit

        n = int(1e5)

        # Scalar
        s1 = 'import numpy as np'
        s2 = 'from oggm import utils'

        t1 = timeit.timeit('np.clip(1, 0, 10)', number=n, setup=s1)
        t2 = timeit.timeit('utils.clip_scalar(1, 0, 10)', number=n, setup=s2)
        assert t2 < t1

        t1 = timeit.timeit('np.clip(12, None, 10)', number=n, setup=s1)
        t2 = timeit.timeit('utils.clip_max(12, 10)', number=n, setup=s2)
        assert t2 < t1

        t1 = timeit.timeit('np.clip(12, 15, None)', number=n, setup=s1)
        t2 = timeit.timeit('utils.clip_min(12, 15)', number=n, setup=s2)
        assert t2 < t1

        # Array
        s1 = 'import numpy as np; a = np.arange(50) - 5'
        s2 = 'from oggm import utils; import numpy as np; a = np.arange(50)-5'

        # t1 = timeit.timeit('np.clip(a, 0, 10)', number=n, setup=s1)
        # t2 = timeit.timeit('utils.clip_array(a, 0, 10)', number=n, setup=s2)
        # This usually fails as advertised by numpy
        # (although with np 1.17 not)
        # assert t2 < t1

        t1 = timeit.timeit('np.clip(a, None, 10)', number=n, setup=s1)
        t2 = timeit.timeit('utils.clip_max(a, 10)', number=n, setup=s2)
        assert t2 < t1

        t1 = timeit.timeit('np.clip(a, 15, None)', number=n, setup=s1)
        t2 = timeit.timeit('utils.clip_min(a, 15)', number=n, setup=s2)
        assert t2 < t1

    def test_cook_rgidf(self, tmp_path):
        from oggm import workflow
        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['working_dir'] = str(tmp_path)
        path = utils.get_demo_file('cgi2.shp')
        cgidf = gpd.read_file(path)
        rgidf = utils.cook_rgidf(cgidf, o1_region='13',
                                 assign_column_values={'Glc_Long': 'CenLon',
                                                       'Glc_Lati': 'CenLat'})
        rgidf['Area'] = cgidf.Glc_Area * 1e-6
        gdirs = workflow.init_glacier_directories(rgidf)
        df = utils.compile_glacier_statistics(gdirs)
        assert np.all(df.glacier_type == 'Glacier')
        assert np.all(df.rgi_region == '13')
        assert_allclose(df.cenlon, cgidf['Glc_Long'])
        assert_allclose(df.rgi_area_km2, cgidf['Glc_Area'] * 1e-6, rtol=1e-3)

    def test_strtobool(self):
        trues = {"yes", "true", "t", "y", "on", "1"}
        falses = {"no", "false", "f", "n", "off", "0"}
        for value in trues:
            assert isinstance(cfg.strtobool(value=value), bool)
            assert cfg.strtobool(value=value)
            assert cfg.strtobool(value=value.upper())

        for value in falses:
            assert isinstance(cfg.strtobool(value=value), bool)
            assert not cfg.strtobool(value=value)
            assert not cfg.strtobool(value=value.upper())

        for value in {"ft", None, 2, True, False}:
            with pytest.raises(ValueError):
                cfg.strtobool(value=value)


class TestExtendPastClimateRun:
    """Multi-glacier tests for `extend_past_climate_run`.

    The other test (test_models.py) runs the real workflow on a single
    glacier. Here we build the compiled files by hand so that we can cover
    several glaciers at once with the cases which occur in a real region:
    different RGI dates, glaciers which errored, and tidewater glaciers.
    """

    Y0_CLIM = 1901
    Y0_RUN = 1950
    Y1_RUN = 2020

    def _make_files(self, tmpdir, n_glaciers=20):
        rng = np.random.default_rng(42)
        rids = np.array([f'RGI60-11.{i:05d}' for i in range(n_glaciers)],
                        dtype=object)
        run_years = np.arange(self.Y0_RUN, self.Y1_RUN + 1)
        nt = len(run_years)

        # RGI dates differ from glacier to glacier
        starts = np.arange(n_glaciers) % 5
        # ... and one glacier is there from the very first year
        starts[1] = 0
        # ... while two of them errored during the run
        failed = [3, 11]

        base_vol = rng.uniform(1e7, 1e10, size=n_glaciers)
        trend = np.linspace(1.0, 0.7, nt)[:, None]

        ds = xr.Dataset(coords={'time': ('time', run_years),
                                'rgi_id': ('rgi_id', rids)})
        fields = {'volume': base_vol * 1.,
                  'volume_ice': base_vol * 0.95,
                  'volume_firn': base_vol * 0.05,
                  'volume_bsl': base_vol * 0.02,
                  'volume_bwl': base_vol * 0.01,
                  'area': base_vol ** 0.7,
                  'area_min_h': base_vol ** 0.7 * 0.9,
                  'length': base_vol ** 0.3,
                  'calving': base_vol * 0.001,
                  'calving_rate': np.full(n_glaciers, 10.)}
        for vn, ref in fields.items():
            data = (ref[None, :] * trend).astype(np.float32)
            for i, s in enumerate(starts):
                data[:s, i] = np.nan
            data[:, failed] = np.nan
            ds[vn] = (('time', 'rgi_id'), data)
            ds[vn].attrs['description'] = f'{vn} description'

        for vn, val in [('hydro_year', run_years), ('hydro_month', 4),
                        ('calendar_year', run_years), ('calendar_month', 1)]:
            ds[vn] = ('time', np.full(nt, val) if np.isscalar(val) else val)
            ds[vn].attrs['description'] = vn

        past_run_file = os.path.join(tmpdir, 'compiled.nc')
        ds.to_netcdf(past_run_file)

        clim_years = np.arange(self.Y0_CLIM, self.Y1_RUN)
        mb = pd.DataFrame(rng.uniform(-2000, 500,
                                      size=(len(clim_years), n_glaciers)),
                          index=clim_years, columns=rids)
        mb_file = os.path.join(tmpdir, 'fixed_geometry_mb.csv')
        mb.to_csv(mb_file)

        stats = pd.DataFrame(index=pd.Index(rids, name='rgi_id'))
        stats['calving_flux'] = 0.
        stats['calving_rate_myr'] = 0.
        tidewater = [2, 7]
        stats.loc[rids[tidewater], 'calving_flux'] = 0.1
        stats.loc[rids[tidewater], 'calving_rate_myr'] = 55.
        # a NaN here has to be treated as "no calving"
        stats.loc[rids[5], 'calving_flux'] = np.nan
        stats_file = os.path.join(tmpdir, 'stats.csv')
        stats.to_csv(stats_file)

        return past_run_file, mb_file, stats_file, ds, mb, stats

    def test_extend_multiple_glaciers(self, tmp_path):
        cfg.initialize_minimal()
        tmpdir = str(tmp_path)
        pf, mf, sf, ds_in, mb, stats = self._make_files(tmpdir)
        opath = os.path.join(tmpdir, 'extended.nc')

        utils.extend_past_climate_run(past_run_file=pf,
                                      fixed_geometry_mb_file=mf,
                                      glacier_statistics_file=sf,
                                      path=opath)

        rho = cfg.PARAMS['ice_density']
        # The first year is always NaN and is dropped on write
        years = np.arange(self.Y0_CLIM + 1, self.Y1_RUN + 1)

        with xr.open_dataset(opath) as ods:
            assert_array_equal(ods.time.data, years)
            assert_array_equal(ods.rgi_id.data, ds_in.rgi_id.data)
            # the `_ext` suffix is dropped again on write
            assert 'volume_ext' not in ods.data_vars
            assert 'volume_fixed_geom' in ods.data_vars

            for i, rid in enumerate(ods.rgi_id.data):
                vol_in = ds_in.volume.values[:, i]
                vol_out = ods.volume.values[:, i]
                n_new = len(years) - len(vol_in)

                if np.all(~np.isfinite(vol_in)):
                    # errored glaciers are left alone
                    assert np.all(~np.isfinite(vol_out))
                    assert np.all(~np.isfinite(
                        ods.volume_fixed_geom.values[:, i]))
                    continue

                # First year with a dynamical volume (everything before it
                # is what the task has to fill in)
                fid = n_new + np.argmax(np.isfinite(vol_in))
                assert fid > 1
                assert np.all(np.isfinite(vol_out[:fid]))

                # the dynamical part of the run is never touched
                assert_allclose(vol_out[fid:], vol_in[fid - n_new:], rtol=1e-6)

                # Recompute the extension independently
                calv_flux = stats.loc[rid, 'calving_flux']
                calv_flux = 0 if not np.isfinite(calv_flux) else calv_flux * 1e9
                area_fid = ods.area.values[fid, i]
                mb_ts = mb[rid].values
                mb_vol_ts = (mb_ts / rho * area_fid - calv_flux).cumsum()
                mb_vol_ts = mb_vol_ts + vol_out[fid] - mb_vol_ts[fid]

                assert_allclose(ods.volume_fixed_geom.values[:, i], mb_vol_ts,
                                rtol=1e-4)
                assert_allclose(vol_out[:fid], mb_vol_ts[:fid], rtol=1e-4)

                # Area and length are kept constant before the RGI date
                for vn in ['area', 'length']:
                    ts = ods[vn].values[:, i]
                    assert_allclose(ts[:fid], ts[fid], rtol=1e-6)

                # No ice/firn partitioning for the fixed geometry period
                for vn in ['volume_ice', 'volume_firn']:
                    assert np.all(~np.isfinite(ods[vn].values[:fid, i]))

                # bsl/bwl keep a constant fraction of the total volume
                for vn in ['volume_bsl', 'volume_bwl']:
                    frac = ods[vn].values[fid, i] / vol_out[fid]
                    assert_allclose(ods[vn].values[:fid, i],
                                    frac * vol_out[:fid], rtol=1e-4)

                # Calving rate is constant before (and at) the RGI date
                exp_rate = stats.loc[rid, 'calving_rate_myr']
                assert_allclose(ods.calving_rate.values[:fid + 1, i],
                                exp_rate, rtol=1e-6)

    def test_extend_is_linear_in_n_glaciers(self, tmp_path):
        # `DataFrame.values` on the (one block per column) frames returned by
        # `read_csv` is O(n_glaciers): calling it inside the per-glacier loop
        # made this task quadratic and cost hours on the large RGI regions.
        cfg.initialize_minimal()

        def time_it(n):
            d = os.path.join(str(tmp_path), f'n{n}')
            utils.mkdir(d, reset=True)
            pf, mf, sf, _, _, _ = self._make_files(d, n_glaciers=n)
            t0 = time.perf_counter()
            utils.extend_past_climate_run(past_run_file=pf,
                                          fixed_geometry_mb_file=mf,
                                          glacier_statistics_file=sf,
                                          path=os.path.join(d, 'ext.nc'))
            return time.perf_counter() - t0

        # Deliberately generous: quadratic scaling gives a factor of ~64 here
        t_small = time_it(250)
        t_large = time_it(2000)
        assert t_large < 12 * t_small


class TestMergeConsecutiveRunOutputs:
    """Unit tests for `merge_consecutive_run_outputs` on hand-made files."""

    class FakeGdir:
        """All `merge_consecutive_run_outputs` needs from a gdir."""

        def __init__(self, tmpdir):
            self.tmpdir = tmpdir
            self.rgi_id = 'RGI60-11.00897'
            self.settings = cfg.PARAMS

        def get_filepath(self, filename, filesuffix=''):
            return os.path.join(self.tmpdir, filename + filesuffix + '.nc')

        def get_task_status(self, task_name):
            return None

    def _write_diag(self, gdir, years, v0, v1, filesuffix, attrs):
        ds = xr.Dataset(coords={'time': ('time', np.asarray(years))})
        ds['volume_m3'] = ('time', np.linspace(v0, v1, len(years)))
        ds['area_m2'] = ('time', np.linspace(v0, v1, len(years)) * 10)
        ds.attrs = attrs
        ds.to_netcdf(gdir.get_filepath('model_diagnostics',
                                       filesuffix=filesuffix))

    def test_attrs_are_kept(self, tmp_path):

        cfg.initialize()
        gdir = self.FakeGdir(str(tmp_path))

        # The second file is the truncated one (as after a run with
        # PARAMS['store_output_on_error'] = True)
        self._write_diag(gdir, np.arange(2000, 2011), 100, 90, '_hist',
                         {'calendar': 'noleap',
                          'creation_date': 'first',
                          'only_in_1': 'yes'})
        self._write_diag(gdir, np.arange(2010, 2021), 90, 80, '_fut',
                         {'calendar': 'noleap',
                          'creation_date': 'second',
                          'partial_output': 'True',
                          'error_during_run': 'RuntimeError(boundaries)'})

        out_ds = utils.merge_consecutive_run_outputs(
            gdir,
            input_filesuffix_1='_hist',
            input_filesuffix_2='_fut',
            output_filesuffix='_merged',
            add_to_log_file=False)

        fp = gdir.get_filepath('model_diagnostics', filesuffix='_merged')
        with xr.open_dataset(fp) as ds:
            for check in [out_ds, ds]:
                # The data is merged as expected
                assert check['time'][0] == 2000
                assert check['time'][-1] == 2020
                assert check['time'].size == 21
                # The truncation flags of the second file are not lost
                assert check.attrs['partial_output'] == 'True'
                assert 'boundaries' in check.attrs['error_during_run']
                # ... and neither are the attrs of the first one
                assert check.attrs['calendar'] == 'noleap'
                assert check.attrs['only_in_1'] == 'yes'
                # On the keys both files have, the first one wins (as it did
                # before both sets of attrs were kept)
                assert check.attrs['creation_date'] == 'first'


class TestInitialize:

    @pytest.fixture(autouse=True)
    def _setup(self):
        cfg.initialize()
        self.homedir = os.path.expanduser('~')

    def test_env_var(self):
        with TempEnvironmentVariable(OGGM_USE_MULTIPROCESSING='1',
                                     OGGM_USE_MP_SPAWN=None):
            cfg.initialize()
            assert cfg.PARAMS['use_multiprocessing']
            assert cfg.PARAMS['mp_processes'] >= 1
            assert not cfg.PARAMS['use_mp_spawn']
        with TempEnvironmentVariable(OGGM_USE_MULTIPROCESSING='1',
                                     OGGM_USE_MP_SPAWN='1',
                                     SLURM_JOB_CPUS_PER_NODE='13'):
            cfg.initialize()
            assert cfg.PARAMS['use_multiprocessing']
            assert cfg.PARAMS['mp_processes'] == 13
            assert cfg.PARAMS['use_mp_spawn']
        with TempEnvironmentVariable(OGGM_USE_MULTIPROCESSING='0'):
            cfg.initialize()
            assert not cfg.PARAMS['use_multiprocessing']
            assert cfg.PARAMS['mp_processes'] >= 1

    def test_defaults(self):
        if os.environ.get('OGGM_WORKDIR'):
            assert cfg.PATHS['working_dir']
        else:
            assert not cfg.PATHS['working_dir']

    def test_pathsetter(self):
        cfg.PATHS['working_dir'] = os.path.join('~', 'my_OGGM_wd')
        expected = os.path.join(self.homedir, 'my_OGGM_wd')
        assert cfg.PATHS['working_dir'] == expected

    def test_renamed_params(self, tmp_path):
        # setting the old name must raise, in scripts and in parameter files
        with pytest.raises(InvalidParamsError,
                           match='calving_front_bed_slope'):
            cfg.PARAMS['calving_front_slope'] = 0.1
        with pytest.raises(InvalidParamsError,
                           match='calving_front_bed_slope'):
            cfg.PARAMS.update({'calving_front_slope': 0.1})
        assert 'calving_front_slope' not in cfg.PARAMS

        with open(os.path.join(os.path.dirname(cfg.__file__),
                               'params.cfg')) as f:
            content = f.read()
        assert 'calving_front_bed_slope' in content
        fp = tmp_path / 'params.cfg'
        fp.write_text(
            content.replace('calving_front_bed_slope', 'calving_front_slope')
        )
        try:
            with pytest.raises(
                InvalidParamsError, match='calving_front_bed_slope'
            ):
                cfg.initialize(file=str(fp))
        finally:
            cfg.initialize()

    def test_default_url(self):
        from oggm import DEFAULT_BASE_URL
        assert '2025.6' in DEFAULT_BASE_URL

    def test_intersects_db(self):
        # the intersects are a (potentially large, region wide) dataframe and
        # not a parameter: they must stay out of cfg.PARAMS, which is copied
        # and pickled all over the place as if it held scalars only
        import pickle
        import geopandas as gpd
        import shapely.geometry as shpg

        assert 'intersects_gdf' not in cfg.PARAMS
        assert cfg.INTERSECTS_GDF is None

        n = 500
        line = shpg.LineString([(0, 0), (1, 1)])
        gdf = gpd.GeoDataFrame({'RGIId_1': ['x'] * n, 'RGIId_2': ['y'] * n},
                               geometry=[line] * n)

        cfg.CONFIG_MODIFIED = False
        # deprecated (#1981), but still working
        with pytest.warns(DeprecationWarning, match='intersects'):
            cfg.set_intersects_db(gdf)
        assert len(cfg.INTERSECTS_GDF) == n
        assert 'intersects_gdf' not in cfg.PARAMS
        # the workers must be told about the new database
        assert cfg.CONFIG_MODIFIED

        # cfg.PARAMS is what gets shipped to the workers and stored in the
        # settings defaults: it should stay small
        assert len(pickle.dumps(dict(cfg.PARAMS))) < 50_000

        # ... but the intersects still travel to the workers
        packed = cfg.pack_config()
        cfg.INTERSECTS_GDF = None
        cfg.unpack_config(packed)
        assert len(cfg.INTERSECTS_GDF) == n

        # both ways of asking for no intersects at all
        cfg.set_intersects_db()
        assert cfg.INTERSECTS_GDF is None
        cfg.PARAMS['use_intersects'] = False
        with pytest.warns(DeprecationWarning, match='intersects'):
            cfg.set_intersects_db(gdf)
        assert cfg.INTERSECTS_GDF is None


def test_deepcopy_params_does_not_log(monkeypatch):
    # the dynamic spinup copies the model, and cfg.PARAMS with its settings
    import copy
    cfg.initialize()
    messages = []
    monkeypatch.setattr(logging.Logger, 'workflow',
                        lambda self, msg, *args: messages.append(msg))
    monkeypatch.setattr(cfg, 'CONFIG_MODIFIED', False)

    params = copy.deepcopy(cfg.PARAMS)
    assert messages == []
    assert not cfg.CONFIG_MODIFIED
    assert type(params) is type(cfg.PARAMS)
    assert dict(params) == dict(cfg.PARAMS)

    # the copy is independent, and still logs the changes
    params['by_bin_dx'].append(1)
    assert params['by_bin_dx'] != cfg.PARAMS['by_bin_dx']
    params['border'] = cfg.PARAMS['border'] + 1
    assert len(messages) == 1


def test_unpack_config_keeps_shared_dicts():
    # A new pool worker must not empty the dicts it shares with the workers
    # already running: they would fail on a key they just checked (seen as
    # KeyError: 'copdem_tilelist' with --dem-source ALL)
    import multiprocessing
    from oggm import workflow
    cfg.initialize()
    manager = multiprocessing.Manager()
    old_lock = utils.get_lock()
    try:
        cfg.set_manager(manager)
        packed = cfg.pack_config()
        # cached by a running worker after the pool was created
        cfg.DATA['cached_by_a_worker'] = 1
        # what a new worker runs when it starts
        workflow._init_pool_globals(packed, manager.Lock())
        assert cfg.DATA['cached_by_a_worker'] == 1
        # outside a pool, unpacking restores the packed state
        cfg.unpack_config(packed)
        assert 'cached_by_a_worker' not in cfg.DATA
    finally:
        utils.set_lock(old_lock)
        cfg.set_manager(None)
        manager.shutdown()


class TestWorkflowTools:

    @pytest.fixture(autouse=True)
    def _hef(self, hef_gdir, tmp_path):
        cfg.initialize()
        self.testdir = str(tmp_path)
        self.hef_gdir = hef_gdir

    def test_leclercq_data(self):

        hef_file = utils.get_demo_file('Hintereisferner_RGI6.shp')
        entity = gpd.read_file(hef_file).iloc[0]
        cfg.PARAMS['use_intersects'] = False
        gdir = oggm.GlacierDirectory(entity, base_dir=self.testdir)

        df = gdir.get_ref_length_data()
        assert df.name == 'Hintereis'
        assert len(df) == 105

    def test_glacier_statistics_and_climate(self):

        gdir = self.hef_gdir

        df = utils.compile_glacier_statistics([gdir],
                                              apply_func=characs_apply_func,
                                              path=False)
        assert len(df) == 1

        assert 'glc_ext_num_perc' in df.columns
        assert np.all(np.isfinite(df.glc_ext_num_perc.values))
        assert df['geometry_type'].iloc[0] == 'Polygon'
        assert df['geometry_is_valid'].iloc[0]
        np.testing.assert_allclose(df['geometry_area_km2'].iloc[0],
                                   gdir.rgi_area_km2,
                                   rtol=0.001)

        assert df['grid_dx'].iloc[0] >= 50
        assert df['grid_nx'].iloc[0] >= 50
        assert df['grid_ny'].iloc[0] >= 50

        df = df.iloc[0]
        np.testing.assert_allclose(df['dem_mean_elev'],
                                   df['flowline_mean_elev'], atol=5)

        df = utils.compile_climate_statistics([gdir], path=False,
                                              add_climate_period=1985)
        np.testing.assert_allclose(df['1970-2000_avg_prcpsol_max_elev'],
                                   2811, atol=200)

    def test_ref_data_manager(self):

        workflow.init_mp_pool()

        df = utils.get_geodetic_mb_dataframe(rgi_version='62')
        assert len(df.loc[df['dmdtda'].isnull()]) == 0

        base_url = 'https://cluster.klima.uni-bremen.de/~oggm/geodetic_ref_mb/'
        file_name = 'hugonnet_2021_ds_rgi60_pergla_rates_10_20_worldwide_filled.parquet'
        file_path = utils.file_downloader(base_url + file_name)

        assert file_path in cfg.DATA
        import multiprocessing
        assert type(cfg.DATA) is multiprocessing.managers.DictProxy

    def test_gdir_pickle_excludes_settings_and_observations(self):
        # settings/observations must not travel through pickle as-is:
        # GlacierDirectory.__getstate__ drops them and __setstate__
        # rebuilds them fresh from disk, so that a private copy of
        # cfg.PARAMS isn't re-shipped on every multiprocessing task
        import pickle

        gdir = self.hef_gdir

        state = gdir.__getstate__()
        assert 'settings' not in state
        assert 'observations' not in state

        gdir_unpickled = pickle.loads(pickle.dumps(gdir))
        assert gdir_unpickled.settings is not gdir.settings
        assert gdir_unpickled.observations is not gdir.observations
        assert (gdir_unpickled.settings['use_rgi_area'] ==
               gdir.settings['use_rgi_area'])

        # changes written to the settings file on disk must be visible
        # after unpickling, proving it is reloaded and not a stale copy
        orig_prcp_fac = gdir.settings['prcp_fac']
        gdir.settings['prcp_fac'] = 12345
        gdir_unpickled = pickle.loads(pickle.dumps(gdir))
        assert gdir_unpickled.settings['prcp_fac'] == 12345
        gdir.settings['prcp_fac'] = orig_prcp_fac

    def test_gdir_settings_survive_multiprocessing(self):
        # end-to-end check that gdirs sent through a real worker pool
        # can still read settings correctly after being rebuilt via
        # GlacierDirectory.__setstate__
        gdir = self.hef_gdir
        orig_prcp_fac = gdir.settings['prcp_fac']
        gdir.settings['prcp_fac'] = 42

        cfg.PARAMS['use_multiprocessing'] = True
        cfg.PARAMS['mp_processes'] = 2
        cfg.PARAMS['use_mp_spawn'] = False

        out = workflow.execute_entity_task(_read_prcp_fac, [gdir, gdir])
        assert out == [42, 42]

        # set prcp_fac back for other tests
        gdir.settings['prcp_fac'] = orig_prcp_fac

    def test_settings_setdefault(self):
        gdir = self.hef_gdir
        fp = gdir.get_filepath('settings')
        with open(fp) as f:
            orig = f.read()
        try:
            settings = utils.ModelSettings(gdir)
            # a new key is stored, an existing one is kept
            assert settings.setdefault('new_key', 1) == 1
            assert settings.setdefault('new_key', 2) == 1
            assert gdir.read_yml('settings')['new_key'] == 1
            # the value in the file wins, also if another object wrote it
            utils.ModelSettings(gdir)['other_key'] = 'a'
            assert settings.setdefault('other_key', 'b') == 'a'
            # no temporary files are left behind
            assert not [fn for fn in os.listdir(gdir.dir)
                        if fn.endswith('.tmp')]
        finally:
            with open(fp, 'w') as f:
                f.write(orig)

    def test_settings_update_and_write_yml(self):
        gdir = self.hef_gdir
        fp = gdir.get_filepath('settings')
        with open(fp) as f:
            orig = f.read()
        orig_data = gdir.read_yml('settings')
        try:
            settings = utils.ModelSettings(gdir)
            # a key which another object adds in the meantime is kept
            utils.ModelSettings(gdir)['other_key'] = 'a'
            settings.update({'key_1': 1, 'key_2': np.float64(2.5)})
            data = gdir.read_yml('settings')
            assert data['key_1'] == 1
            assert data['key_2'] == 2.5
            assert data['other_key'] == 'a'
            for k, v in orig_data.items():
                assert data[k] == v

            # without overwrite: all keys are written or none
            with pytest.raises(ValueError,
                               match='key_1 present in settings.yml'):
                gdir.write_to_settings({'key_3': 3, 'key_1': 0})
            data = gdir.read_yml('settings')
            assert 'key_3' not in data
            assert data['key_1'] == 1
            gdir.write_to_settings({'key_3': 3, 'key_1': 0}, overwrite=True)
            data = gdir.read_yml('settings')
            assert data['key_3'] == 3
            assert data['key_1'] == 0

            # write_yml replaces the whole file
            gdir.write_yml({'only_key': 1}, 'settings', filesuffix='_new')
            assert gdir.read_yml('settings', filesuffix='_new') == {
                'only_key': 1}
            gdir.write_yml({'other': 2}, 'settings', filesuffix='_new')
            assert gdir.read_yml('settings', filesuffix='_new') == {'other': 2}

            # no temporary files are left behind
            assert not [fn for fn in os.listdir(gdir.dir)
                        if fn.endswith('.tmp')]
        finally:
            fp_new = gdir.get_filepath('settings', filesuffix='_new')
            if os.path.exists(fp_new):
                os.remove(fp_new)
            with open(fp, 'w') as f:
                f.write(orig)

    def test_settings_parallel_writes(self):
        # several processes write different keys to the same settings file:
        # no process may read a half-written file, and no key may get lost
        gdir = self.hef_gdir
        fp = gdir.get_filepath('settings')
        with open(fp) as f:
            orig = f.read()
        orig_data = gdir.read_yml('settings')

        cfg.PARAMS['use_multiprocessing'] = True
        cfg.PARAMS['mp_processes'] = 4
        cfg.PARAMS['use_mp_spawn'] = False

        n_tasks, n_keys = 8, 10
        try:
            todo = [(gdir, dict(prefix=f'p{i}')) for i in range(n_tasks)]
            workflow.execute_entity_task(_write_settings_keys, todo,
                                         n=n_keys)
            data = gdir.read_yml('settings')
            for i in range(n_tasks):
                for j in range(n_keys):
                    assert data[f'p{i}_{j}'] == j
            # what was in the file before is still there
            for k, v in orig_data.items():
                assert data[k] == v
        finally:
            with open(fp, 'w') as f:
                f.write(orig)

    def test_settings_parallel_first_reads(self):
        # ensemble members in one gdir, each with its own settings file and
        # settings.yml as parent. The build parameters are recorded in
        # settings.yml at the first read: all members want to write them at
        # the same time
        hef_file = utils.get_demo_file('Hintereisferner_RGI6.shp')
        entity = gpd.read_file(hef_file).iloc[0]
        cfg.PARAMS['use_intersects'] = False
        gdir = oggm.GlacierDirectory(entity, base_dir=self.testdir)
        orig_data = gdir.read_yml('settings')

        cfg.PARAMS['use_multiprocessing'] = True
        cfg.PARAMS['mp_processes'] = 4
        cfg.PARAMS['use_mp_spawn'] = False

        build_keys = ['glen_n', 'ice_density', 'temp_melt', 'temp_all_liq',
                      'temp_all_solid', 'border', 'flowline_dx', 'by_bin_dx']
        free_keys = ['cfl_number', 'evolution_model', 'store_model_geometry']
        keys = build_keys + free_keys
        for k in keys:
            assert k not in orig_data
        expected = [cfg.PARAMS[k] for k in keys]
        suffixes = [f'_member{i}' for i in range(8)]
        for i, s in enumerate(suffixes):
            gdir.create_new_settings(filesuffix=s, data={'melt_f': float(i)})
        todo = [(gdir, dict(settings_filesuffix=s)) for s in suffixes]
        out = workflow.execute_entity_task(_task_reading_settings, todo,
                                           keys=keys)
        assert out == [expected] * len(suffixes)

        # the build parameters are recorded in settings.yml, the others are
        # not, and nothing else got lost
        data = gdir.read_yml('settings')
        for k in build_keys:
            assert data[k] == cfg.PARAMS[k]
            assert (data['build_params_first_read_by'][k] ==
                    '_task_reading_settings')
        for k in free_keys:
            assert k not in data
        for k, v in orig_data.items():
            if k != 'build_params_first_read_by':
                assert data[k] == v
        # the files of the members only contain what was put there
        for i, s in enumerate(suffixes):
            data = gdir.read_yml('settings', filesuffix=s)
            assert data == {'melt_f': float(i), 'parent_filesuffix': ''}

    def test_pool_workers_share_the_download_lock(self):
        # the workers must use the lock of the pool's manager, not one of
        # their own, or they download and extract the same file at once
        cfg.PARAMS['use_multiprocessing'] = True
        cfg.PARAMS['mp_processes'] = 2
        cfg.PARAMS['use_mp_spawn'] = False

        gdir = self.hef_gdir
        out = workflow.execute_entity_task(_download_lock_type, [gdir, gdir])
        assert out == ['AcquirerProxy', 'AcquirerProxy']

    @pytest.mark.parametrize('logging_level', ['WORKFLOW', 'INFO'])
    def test_logging_in_spawned_workers(self, logging_level, capfd):
        # spawned workers inherit nothing from the main process: log.workflow
        # was missing there, as well as the logging level and format. Same
        # for forkserver, the default on Linux since Python 3.14
        cfg.initialize(logging_level=logging_level)
        cfg.PARAMS['use_multiprocessing'] = True
        cfg.PARAMS['mp_processes'] = 2
        cfg.PARAMS['use_mp_spawn'] = True

        gdir = self.hef_gdir
        out = workflow.execute_entity_task(_task_logging, [gdir, gdir])
        assert out == [getattr(logging, logging_level)] * 2
        # wait for the workers to exit
        workflow.reset_multiprocessing()

        err = capfd.readouterr().err
        # with the name of the logger, i.e. in the OGGM format
        name = _task_logging.__module__
        assert err.count(f': {name}: workflow message from a worker') == 2
        n_info = 2 if logging_level == 'INFO' else 0
        assert err.count(f': {name}: info message from a worker') == n_info

    def test_workflow_return_value(self):
        # tasks flagged with workflow_return_value=False must not have their
        # return value collected by execute_entity_task - with
        # multiprocessing this is what gets pickled back to the main process
        # and kept, one per glacier, until the whole region is done
        gdir = self.hef_gdir

        assert _task_with_costly_return.workflow_return_value is False
        assert _task_with_cheap_return.workflow_return_value is True

        # a direct call is unaffected by the flag
        assert_array_equal(_task_with_costly_return(gdir), np.zeros(10))

        # the outcome must not depend on multiprocessing being used or not
        for use_mp in [False, True]:
            cfg.PARAMS['use_multiprocessing'] = use_mp
            cfg.PARAMS['mp_processes'] = 2
            cfg.PARAMS['use_mp_spawn'] = False

            # the flagged task returns nothing through the workflow...
            out = workflow.execute_entity_task(_task_with_costly_return,
                                               [gdir, gdir])
            assert out == [None, None]

            # ...but the caller can still ask for the values explicitly
            out = workflow.execute_entity_task(_task_with_costly_return,
                                               [gdir, gdir],
                                               return_value=True)
            assert len(out) == 2
            assert_array_equal(out[0], np.zeros(10))

            # unflagged tasks keep returning their values
            out = workflow.execute_entity_task(_task_with_cheap_return,
                                               [gdir, gdir])
            assert out == [gdir.rgi_id, gdir.rgi_id]

    def test_run_tasks_do_not_return_models_to_the_workflow(self):
        # the run_* tasks return the full model (flowlines and mass balance
        # model included). Collecting one per glacier is what made large
        # regions run out of memory, see
        # https://github.com/OGGM/oggm/issues/1976
        from oggm.core.dynamic_spinup import (run_dynamic_spinup,
                                              run_dynamic_melt_f_calibration)
        for task in [flowline.flowline_model_run,
                     flowline.run_random_climate,
                     flowline.run_constant_climate,
                     flowline.run_from_climate_data,
                     run_dynamic_spinup,
                     run_dynamic_melt_f_calibration]:
            assert task.workflow_return_value is False, task.__name__

        # the default is unchanged for everything else
        assert tasks.glacier_masks.workflow_return_value is True


def _same(a, b):
    from oggm.utils._workflow import _same_param_value
    return _same_param_value(a, b)


class TestSettingsBuildParams:
    """Recording of the build parameters in the settings of a gdir."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        self.testdir = str(tmp_path)
        hef_file = utils.get_demo_file('Hintereisferner_RGI6.shp')
        self.entity = gpd.read_file(hef_file).iloc[0]

    def _new_gdir(self):
        return oggm.GlacierDirectory(self.entity, base_dir=self.testdir)

    def test_lists(self):
        # each parameter is in exactly one of the three lists
        lists = [cfg.BUILD_PARAMS_GDIR, cfg.BUILD_PARAMS_SETTINGS,
                 cfg.FREE_PARAMS]
        msg = ("Each key of cfg.PARAMS must be in exactly one of "
               "cfg.BUILD_PARAMS_GDIR (the glacier directory is built with "
               "it, in tasks without settings_filesuffix), "
               "cfg.BUILD_PARAMS_SETTINGS (same, in tasks with a "
               "settings_filesuffix) and cfg.FREE_PARAMS (can be changed "
               "at any time). Wrong for: {}")
        # the keys of params.cfg (without the paths), and the parameters
        # which are not in this file
        from configobj import ConfigObj
        fp = os.path.join(os.path.dirname(cfg.__file__), 'params.cfg')
        keys = set(ConfigObj(fp, file_error=True)) - set(cfg.PATHS)
        keys |= {'has_internet', 'dl_cache_readonly'}
        in_lists = set().union(*lists)
        assert keys == in_lists, msg.format(keys ^ in_lists)
        assert in_lists <= set(cfg.PARAMS)
        assert sum(len(li) for li in lists) == len(in_lists), msg.format(
            [k for k in in_lists if sum(k in li for li in lists) > 1])
        assert cfg.BUILD_PARAMS == (cfg.BUILD_PARAMS_GDIR |
                                    cfg.BUILD_PARAMS_SETTINGS)
        # the parameters which tasks write under the same name cannot be
        # build parameters
        from oggm.core.massbalance import MB_GLOBAL_PARAMS
        assert set(MB_GLOBAL_PARAMS) <= cfg.BUILD_PARAMS_SETTINGS
        for k in ['melt_f', 'prcp_fac', 'temp_bias', 'bias',
                  'inversion_glen_a', 'inversion_fs',
                  'temp_lapserates_clim']:
            assert k not in cfg.BUILD_PARAMS

    def test_record_and_check(self):
        gdir = self._new_gdir()
        fr = utils.ModelSettings.first_read_key

        # creating the directory reads some parameters
        data = gdir.read_yml('settings')
        assert data['parent_filesuffix'] == 'cfg.PARAMS'
        assert data['use_intersects'] is False
        assert data[fr]['use_intersects'] == ''
        assert 'temp_melt' not in data

        # the first read records, outside of a task without task name
        assert gdir.settings['temp_melt'] == cfg.PARAMS['temp_melt']
        assert gdir.settings['by_bin_dx'] == cfg.PARAMS['by_bin_dx']
        # in a task with its name
        _task_reading_settings(gdir, keys=['glen_n', 'temp_melt'])
        data = gdir.read_yml('settings')
        assert data['temp_melt'] == cfg.PARAMS['temp_melt']
        assert data['by_bin_dx'] == cfg.PARAMS['by_bin_dx']
        assert data['glen_n'] == cfg.PARAMS['glen_n']
        assert data[fr]['temp_melt'] == ''
        assert data[fr]['glen_n'] == '_task_reading_settings'

        # free parameters are never recorded
        for k in ['cfl_number', 'evolution_model', 'melt_f_default', 'glen_a',
                  'continue_on_error']:
            assert gdir.settings[k] == cfg.PARAMS[k]
        cfg.PARAMS['cfl_number'] = 0.01
        # (a change of cfg.PARAMS is seen directly, without a task)
        assert gdir.settings['cfl_number'] == 0.01
        _task_reading_settings(gdir, keys=['cfl_number', 'melt_f_default'])
        assert gdir.settings['cfl_number'] == 0.01
        data2 = gdir.read_yml('settings')
        assert data2 == data

        # a second read with the same cfg.PARAMS is fine, in any task and
        # with a new object; the first task stays
        assert gdir.settings['temp_melt'] == cfg.PARAMS['temp_melt']
        _other_task_reading_settings(gdir, keys=['glen_n', 'temp_melt'])
        assert utils.ModelSettings(gdir)['glen_n'] == cfg.PARAMS['glen_n']
        assert gdir.read_yml('settings') == data
        # values which are the same once written
        cfg.PARAMS['by_bin_dx'] = tuple(cfg.PARAMS['by_bin_dx'])
        cfg.PARAMS['glen_n'] = np.float64(cfg.PARAMS['glen_n'])
        assert gdir.settings['glen_n'] == 3
        assert gdir.settings['by_bin_dx'] == cfg.PARAMS['by_bin_dx']

        # other values in cfg.PARAMS raise, also in the first task
        cfg.PARAMS['glen_n'] = 4
        cfg.PARAMS['temp_melt'] = 1
        with pytest.raises(InvalidWorkflowError) as excinfo:
            gdir.settings['glen_n']
        msg = str(excinfo.value)
        assert gdir.rgi_id in msg
        assert 'built with glen_n=3.0 ' in msg
        assert '(first used by the task _task_reading_settings)' in msg
        assert "cfg.PARAMS['glen_n'] is 4" in msg
        assert 'differ from cfg.PARAMS: temp_melt (-1.0, cfg.PARAMS: 1)' in msg
        for task in [_task_reading_settings, _other_task_reading_settings]:
            with pytest.raises(InvalidWorkflowError):
                task(gdir, keys=['glen_n'])
        with pytest.raises(InvalidWorkflowError) as excinfo:
            gdir.settings['temp_melt']
        assert 'first used' not in str(excinfo.value)
        # same when the directory is opened again
        with pytest.raises(InvalidWorkflowError):
            oggm.GlacierDirectory(gdir.rgi_id,
                                  base_dir=self.testdir).settings['glen_n']
        # parameters which are not read do not raise
        assert gdir.settings['ice_density'] == cfg.PARAMS['ice_density']
        # nothing was changed
        assert gdir.read_yml('settings')['glen_n'] == 3
        cfg.PARAMS['glen_n'] = 3
        assert gdir.settings['glen_n'] == 3

        # unknown keys
        with pytest.raises(KeyError):
            gdir.settings['not_a_key']

    def test_switch_off(self):
        cfg.PARAMS['check_settings_against_params'] = False
        gdir = self._new_gdir()
        assert gdir.read_yml('settings') == {'parent_filesuffix':
                                             'cfg.PARAMS'}
        assert gdir.settings['temp_melt'] == -1
        _task_reading_settings(gdir, keys=['glen_n', 'temp_melt'])
        assert gdir.read_yml('settings') == {'parent_filesuffix':
                                             'cfg.PARAMS'}
        # values in the file win, as before, and can be written
        gdir.settings['temp_melt'] = 0
        cfg.PARAMS['temp_melt'] = 1
        assert gdir.settings['temp_melt'] == 0
        # A directory created without the recording stays without it, also
        # with the switch on: a record started now could contain other
        # values than the ones the directory was built with
        cfg.PARAMS['check_settings_against_params'] = True
        cfg.PARAMS['border'] = 123
        gdir = oggm.GlacierDirectory(self.entity, base_dir=self.testdir)
        assert gdir.settings['temp_melt'] == 0
        assert gdir.settings['border'] == 123
        cfg.PARAMS['border'] = 80
        gdir = oggm.GlacierDirectory(self.entity, base_dir=self.testdir)
        assert gdir.settings['border'] == 80
        assert gdir.read_yml('settings') == {'parent_filesuffix':
                                             'cfg.PARAMS', 'temp_melt': 0}
        # same for a directory of an earlier OGGM version (no settings.yml)
        os.remove(gdir.get_filepath('settings'))
        gdir = oggm.GlacierDirectory(self.entity, base_dir=self.testdir)
        assert gdir.settings['border'] == 80
        assert gdir.read_yml('settings') == {'parent_filesuffix':
                                             'cfg.PARAMS'}

    def test_mismatch_raises_with_continue_on_error(self):
        from oggm.exceptions import BuildParamsMismatchError
        gdir = self._new_gdir()
        _task_reading_settings(gdir, keys=['temp_melt'])
        cfg.PARAMS['continue_on_error'] = True
        # errors of a glacier are caught
        assert _task_reading_settings(gdir, keys=['not_a_key']) is None
        # the wrong parameter for this directory is not
        cfg.PARAMS['temp_melt'] = 0
        with pytest.raises(BuildParamsMismatchError,
                           match='built with temp_melt'):
            _task_reading_settings(gdir, keys=['temp_melt'])

    def test_refused_writes(self):
        gdir = self._new_gdir()
        fr = utils.ModelSettings.first_read_key

        # settings.yml: no build parameter
        for k, v in [('temp_melt', 0.), ('border', 20)]:
            with pytest.raises(InvalidWorkflowError,
                               match=f'Cannot write `{k}` to settings.yml'):
                gdir.settings[k] = v
            with pytest.raises(InvalidWorkflowError):
                gdir.write_to_settings({'melt_f': 3, k: v})
            with pytest.raises(InvalidWorkflowError):
                gdir.settings.setdefault(k, v)
            with pytest.raises(InvalidWorkflowError):
                gdir.create_new_settings('', data={k: v},
                                         ignore_existing=True)
        assert 'melt_f' not in gdir.read_yml('settings')
        with pytest.raises(InvalidWorkflowError, match='managed by OGGM'):
            gdir.settings[fr] = {}
        # the recorded value can be written again (no change)
        assert gdir.settings['temp_melt'] == -1
        gdir.settings['temp_melt'] = -1
        gdir.write_to_settings({'temp_melt': -1.}, overwrite=True)
        # free parameters and results of tasks are written as before
        gdir.settings['melt_f'] = 3
        gdir.settings['glen_a'] = 1e-24
        assert gdir.settings['melt_f'] == 3

        # a settings file with a suffix: the parameters of the tasks with
        # a settings_filesuffix can be set
        with pytest.raises(InvalidWorkflowError,
                           match='Cannot write `border` to settings_exp.yml'):
            gdir.create_new_settings('_exp', data={'border': 20})
        with pytest.raises(InvalidWorkflowError):
            utils.create_new_settings([gdir], '_exp2', data={'q1': 1})
        for suffix in ['_exp', '_exp2']:
            # nothing is left of the refused files
            assert not os.path.exists(gdir.get_filepath('settings',
                                                        filesuffix=suffix))
        gdir.create_new_settings('_exp', data={'temp_melt': 0., 'melt_f': 4})
        out = _task_reading_settings(gdir, settings_filesuffix='_exp',
                                     keys=['temp_melt', 'melt_f', 'glen_n',
                                           'border'])
        assert out == [0, 4, 3, cfg.PARAMS['border']]
        # no check against cfg.PARAMS for the value set in the file
        cfg.PARAMS['temp_melt'] = 5
        assert gdir.settings['temp_melt'] == 0
        gdir.settings['temp_melt'] = 0.5
        assert gdir.settings['temp_melt'] == 0.5
        # but the other ones are still checked
        cfg.PARAMS['glen_n'] = 4
        with pytest.raises(InvalidWorkflowError, match='built with glen_n'):
            gdir.settings['glen_n']
        # and settings.yml did not change
        gdir.settings_filesuffix = ''
        data = gdir.read_yml('settings')
        assert data['temp_melt'] == -1
        assert data['glen_n'] == 3
        assert data[fr]['glen_n'] == '_task_reading_settings'
        with pytest.raises(InvalidWorkflowError):
            gdir.settings['temp_melt']

        # a file with a suffix which has such a key anyway
        gdir.write_yml({'parent_filesuffix': '', 'border': 20}, 'settings',
                       filesuffix='_bad')
        gdir.settings_filesuffix = '_bad'
        with pytest.raises(InvalidWorkflowError,
                           match='settings_bad.yml contains `border`'):
            gdir.settings['border']

        # all writes are possible without the check
        cfg.PARAMS['check_settings_against_params'] = False
        gdir.settings_filesuffix = ''
        gdir.settings['border'] = 20
        assert gdir.settings['border'] == 20

    def test_new_gdir_with_settings_filesuffix(self):
        # the settings file of a new directory can have a suffix:
        # settings.yml, its parent, is created with it
        gdir = oggm.GlacierDirectory(self.entity, base_dir=self.testdir,
                                     settings_filesuffix='_x')
        assert gdir.settings.filesuffix == '_x'
        assert gdir.settings.data['parent_filesuffix'] == ''
        assert os.path.exists(gdir.get_filepath('settings'))
        assert gdir.settings['border'] == cfg.PARAMS['border']
        # but a parent with a suffix has to exist
        with pytest.raises(FileNotFoundError):
            utils.ModelSettings(gdir, filesuffix='_y',
                                parent_filesuffix='_typo')

    def test_perturbate_mb_params_keeps_the_parent(self):
        from oggm.core.massbalance import perturbate_mb_params
        gdir = self._new_gdir()
        calib = {'bias': 0, 'melt_f': 5., 'prcp_fac': 2., 'temp_bias': 0.}
        gdir.create_new_settings('_b', data={'prcp_fac_min': 0.5})
        gdir.create_new_settings('_a', parent_filesuffix='_b', data=calib)

        perturbate_mb_params(gdir, input_filesuffix='_a',
                             output_filesuffix='_c',
                             perturbation={'melt_f': 1.})
        s = utils.ModelSettings(gdir, filesuffix='_c')
        assert s.data['parent_filesuffix'] == '_b'
        assert s['prcp_fac_min'] == 0.5
        assert s['melt_f'] == 6.
        # in place: nothing changes for the parent
        perturbate_mb_params(gdir, input_filesuffix='_a',
                             output_filesuffix='_a',
                             perturbation={'melt_f': 2.})
        s = utils.ModelSettings(gdir, filesuffix='_a')
        assert s.data['parent_filesuffix'] == '_b'
        assert s['melt_f'] == 7.

        # from settings.yml: the parent is settings.yml and the recorded
        # build parameters are not copied
        gdir.settings.update(calib)
        assert gdir.settings['temp_melt'] == cfg.PARAMS['temp_melt']
        perturbate_mb_params(gdir, output_filesuffix='_d',
                             perturbation={'melt_f': 1.})
        s = utils.ModelSettings(gdir, filesuffix='_d')
        assert s.data['parent_filesuffix'] == ''
        assert 'temp_melt' not in s.data
        assert s['melt_f'] == 6.

    def test_chain(self):
        gdir = self._new_gdir()

        # settings.yml is the only file with cfg.PARAMS as parent
        with pytest.raises(InvalidWorkflowError):
            utils.ModelSettings(gdir, parent_filesuffix='_a')
        with pytest.raises(InvalidWorkflowError):
            gdir.create_new_settings('_a', parent_filesuffix='cfg.PARAMS')
        with pytest.raises(InvalidWorkflowError):
            gdir.create_new_settings('_a', parent_filesuffix='_a')
        assert not os.path.exists(gdir.get_filepath('settings',
                                                    filesuffix='_a'))

        # the default parent of a file with a suffix is settings.yml, and
        # another file with a suffix is possible
        gdir.settings['melt_f'] = 3
        gdir.settings['prcp_fac'] = 2
        gdir.create_new_settings('_a', data={'melt_f': 4, 'temp_melt': 0.})
        gdir.create_new_settings('_b', parent_filesuffix='_a',
                                 data={'ice_density': 850.})
        assert gdir.read_yml('settings', filesuffix='_a') == {
            'parent_filesuffix': '', 'melt_f': 4, 'temp_melt': 0.}
        assert gdir.read_yml('settings', filesuffix='_b') == {
            'parent_filesuffix': '_a', 'ice_density': 850.}
        keys = ['melt_f', 'prcp_fac', 'temp_melt', 'ice_density', 'glen_n',
                'cfl_number']
        assert _task_reading_settings(gdir, keys=keys) == [
            3, 2, -1, 900, 3, cfg.PARAMS['cfl_number']]
        assert _task_reading_settings(
            gdir, settings_filesuffix='_a', keys=keys) == [
            4, 2, 0, 900, 3, cfg.PARAMS['cfl_number']]
        assert _task_reading_settings(
            gdir, settings_filesuffix='_b', keys=keys) == [
            4, 2, 0, 850, 3, cfg.PARAMS['cfl_number']]
        # the files with a suffix did not change, settings.yml records
        assert gdir.read_yml('settings', filesuffix='_b') == {
            'parent_filesuffix': '_a', 'ice_density': 850.}
        data = gdir.read_yml('settings')
        assert data['temp_melt'] == -1
        assert data['ice_density'] == 900
        # a build parameter which is not in the files is checked via
        # settings.yml
        cfg.PARAMS['glen_n'] = 4
        with pytest.raises(InvalidWorkflowError, match='built with glen_n'):
            utils.ModelSettings(gdir, filesuffix='_b')['glen_n']
        cfg.PARAMS['glen_n'] = 3

        # the parent must exist
        with pytest.raises(FileNotFoundError):
            gdir.create_new_settings('_c', parent_filesuffix='_nope')
        assert not os.path.exists(gdir.get_filepath('settings',
                                                    filesuffix='_c'))

        # files of development versions with cfg.PARAMS as parent now have
        # settings.yml as parent
        gdir.write_yml({'parent_filesuffix': 'cfg.PARAMS', 'fs': 1.},
                       'settings', filesuffix='_old')
        settings = utils.ModelSettings(gdir, filesuffix='_old')
        assert settings['fs'] == 1
        assert settings['melt_f'] == 3
        assert gdir.read_yml('settings', filesuffix='_old') == {
            'parent_filesuffix': '', 'fs': 1.}

        # a settings.yml with another parent is not valid
        data = gdir.read_yml('settings')
        data['parent_filesuffix'] = '_a'
        gdir.write_yml(data, 'settings')
        with pytest.raises(InvalidWorkflowError):
            utils.ModelSettings(gdir)

    def test_first_task_and_nested_tasks(self):
        gdir = self._new_gdir()
        fr = utils.ModelSettings.first_read_key
        # the name of the running task is removed when it ends or fails
        with pytest.raises(KeyError):
            _task_reading_settings(gdir, keys=['temp_melt', 'not_a_key'])
        assert gdir._running_tasks == []
        assert gdir.settings['glen_n'] == 3
        _other_task_reading_settings(gdir, keys=['temp_melt', 'ice_density'])
        assert gdir._running_tasks == []
        data = gdir.read_yml('settings')
        assert data[fr]['temp_melt'] == '_task_reading_settings'
        assert data[fr]['glen_n'] == ''
        assert data[fr]['ice_density'] == '_other_task_reading_settings'

    @pytest.mark.skipif(os.name == 'nt' or os.geteuid() == 0,
                        reason='needs file permissions')
    def test_read_only_directory(self):
        gdir = self._new_gdir()
        assert gdir.settings['temp_melt'] == -1
        data = gdir.read_yml('settings')
        os.chmod(gdir.dir, 0o555)
        try:
            # not recorded yet: the value of cfg.PARAMS, nothing is written
            assert gdir.settings['glen_n'] == 3
            assert gdir.settings['border'] == cfg.PARAMS['border']
            assert gdir.read_yml('settings') == data
            # recorded values are still checked
            cfg.PARAMS['temp_melt'] = 0
            with pytest.raises(InvalidWorkflowError):
                gdir.settings['temp_melt']
            cfg.PARAMS['temp_melt'] = -1
            # the directory can be opened
            gdir = oggm.GlacierDirectory(gdir.rgi_id, base_dir=self.testdir)
            assert gdir.settings['ice_density'] == 900
        finally:
            os.chmod(gdir.dir, 0o755)


class TestParamsFollowUps:
    """Parameters which are arguments, automatic defaults, error messages."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        self.testdir = str(tmp_path)
        hef_file = utils.get_demo_file('Hintereisferner_RGI6.shp')
        self.entity = gpd.read_file(hef_file).iloc[0]

    def _new_gdir(self):
        return oggm.GlacierDirectory(self.entity, base_dir=self.testdir)

    def test_rgi_version_is_not_a_parameter(self):
        from oggm.utils._downloads import _rgi_version_or_default
        assert 'rgi_version' not in cfg.PARAMS
        assert 'rgi_version' not in (cfg.BUILD_PARAMS | cfg.FREE_PARAMS)
        # reading it still works, with a warning
        with pytest.warns(FutureWarning, match='is deprecated'):
            assert cfg.PARAMS['rgi_version'] == '62'
        assert cfg.deprecated_param('rgi_version') is None
        # functions without a version: a warning and the former default
        with pytest.warns(FutureWarning, match='will be a required'):
            assert _rgi_version_or_default(None) == '62'
        assert _rgi_version_or_default('70G') == '70G'
        # a value set by the user is still used: one warning, when it is set
        with pytest.warns(FutureWarning, match='is deprecated'):
            cfg.PARAMS['rgi_version'] = '61'
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert _rgi_version_or_default(None) == '61'
            assert cfg.PARAMS['rgi_version'] == '61'
            # and it is forgotten by the next initialisation
            cfg.initialize()
        assert cfg.deprecated_param('rgi_version') is None
        with pytest.warns(FutureWarning, match='is deprecated'):
            cfg.initialize(params={'rgi_version': 61})
        assert cfg.deprecated_param('rgi_version') == '61'
        # the settings of a directory do not have it
        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        gdir = self._new_gdir()
        with pytest.raises(KeyError):
            gdir.settings['rgi_version']
        assert gdir.rgi_version == '60'

    def test_defaults_of_task_results(self):
        # melt_f & co are results of a task in the settings of a glacier
        # directory. The parameters are their defaults or first guesses.
        keys = ['melt_f', 'prcp_fac', 'inversion_glen_a', 'inversion_fs']
        for k in keys:
            assert k not in cfg.PARAMS.keys()
            assert k + '_default' in cfg.FREE_PARAMS
        # (temp_bias never was a global parameter: its default is new)
        assert cfg.PARAMS['temp_bias_default'] == 0
        assert 'temp_bias' not in cfg.PARAMS
        # the old names still work until v1.8, with a warning: they stand
        # for the new ones
        msg = '`melt_f` was renamed to `melt_f_default`'
        with pytest.warns(FutureWarning, match=msg):
            assert cfg.PARAMS['melt_f'] == cfg.PARAMS['melt_f_default']
        with pytest.warns(FutureWarning, match=msg):
            cfg.PARAMS['melt_f'] = 7
        assert cfg.PARAMS['melt_f_default'] == 7
        with pytest.warns(FutureWarning, match=msg):
            assert cfg.PARAMS.get('melt_f') == 7
        with pytest.warns(FutureWarning, match=msg):
            assert 'melt_f' in cfg.PARAMS
        assert 'melt_f' not in cfg.PARAMS.keys()
        with pytest.warns(FutureWarning, match='`prcp_fac` was renamed'):
            assert cfg.PARAMS.get('prcp_fac', 'unset') is None
        with pytest.warns(FutureWarning, match=msg):
            cfg.initialize(params={'melt_f': 8})
        assert cfg.PARAMS['melt_f_default'] == 8
        assert 'melt_f' not in cfg.PARAMS.keys()
        # both names at once is an error
        with pytest.raises(InvalidParamsError, match='also given with its'):
            cfg.initialize(params={'melt_f': 8, 'melt_f_default': 9})
        # also in a parameter file (prcp_fac has no default value)
        fp = os.path.join(self.testdir, 'params.cfg')
        with open(fp, 'w') as f:
            f.write('prcp_fac = 2.5\ninversion_glen_a = 1e-24\n')
        with pytest.warns(FutureWarning, match='was renamed to'):
            cfg.initialize(file=fp)
        assert cfg.PARAMS['prcp_fac_default'] == 2.5
        assert cfg.PARAMS['inversion_glen_a_default'] == 1e-24
        with pytest.raises(InvalidParamsError, match='also given with its'):
            cfg.initialize(file=fp, params={'prcp_fac_default': 3})
        # the new names give no warning
        with open(fp, 'w') as f:
            f.write('melt_f_default = 6\n')
        with warnings.catch_warnings():
            warnings.simplefilter('error', FutureWarning)
            cfg.initialize(file=fp)
            assert cfg.PARAMS['melt_f_default'] == 6
            assert cfg.PARAMS['prcp_fac_default'] is None

        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        gdir = self._new_gdir()
        for k in keys:
            # no task has run: there is no result, only a default
            with pytest.raises(KeyError):
                gdir.settings[k]
            assert gdir.settings[k + '_default'] == cfg.PARAMS[k + '_default']
        # the inversion functions use the result if there is one
        from oggm.core.inversion import _inversion_glen_a_and_fs
        def_a = cfg.PARAMS['inversion_glen_a_default']
        with warnings.catch_warnings():
            warnings.simplefilter('error', FutureWarning)
            assert _inversion_glen_a_and_fs(gdir.settings) == (def_a, 0)
            assert _inversion_glen_a_and_fs(cfg.PARAMS) == (def_a, 0)
        assert _inversion_glen_a_and_fs(gdir.settings, 1, 2) == (1, 2)
        gdir.settings['inversion_glen_a'] = def_a * 2
        assert _inversion_glen_a_and_fs(gdir.settings) == (def_a * 2, 0)
        assert _inversion_glen_a_and_fs(gdir.settings, fs=3) == (def_a * 2, 3)

    def test_ref_mb_valid_window_is_not_a_parameter(self):
        k = 'ref_mb_valid_window'
        assert k not in cfg.PARAMS
        assert k not in (cfg.BUILD_PARAMS | cfg.FREE_PARAMS)
        cfg.PARAMS['use_intersects'] = False
        gdir = self._new_gdir()
        # the period is given with arguments
        mbdf = gdir.get_ref_mb_data(y0=1980, y1=1989)
        assert list(mbdf.index) == list(range(1980, 1990))
        # a value set by the user is still used: one warning, when it is set
        with pytest.warns(FutureWarning, match='is deprecated'):
            cfg.PARAMS[k] = [1980, 1989]
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            mbdf = gdir.get_ref_mb_data()
            assert list(mbdf.index) == list(range(1980, 1990))
            # the arguments win
            mbdf = gdir.get_ref_mb_data(y0=1985)
            assert list(mbdf.index) == list(range(1985, 1990))
            # and it is forgotten by the next initialisation
            cfg.initialize()
        assert cfg.deprecated_param(k) is None
        # same with a value given to the initialisation
        with pytest.warns(FutureWarning, match='is deprecated'):
            cfg.initialize(params={k: [1980, 1989]})
        assert cfg.deprecated_param(k) == [1980, 1989]
        # or in a parameter file
        cfg.initialize()
        path = os.path.join(self.testdir, 'params.cfg')
        with open(path, 'w') as f:
            f.write(f'{k} = 1980, 1989\n')
        with pytest.warns(FutureWarning, match='is deprecated'):
            cfg.initialize(file=path)
        assert cfg.deprecated_param(k) == [1980, 1989]

    def test_prepro_version_and_border(self):
        from oggm.utils._downloads import _prepro_border_or_default
        from oggm.workflow import _prepro_rgi_version_of
        f = utils.prepro_rgi_version_from_id
        assert f('RGI60-11.00897') == '62'
        assert f('RGI2000-v7.0-G-11-00897') == '70G'
        assert f('RGI2000-v7.0-C-11-00897') == '70C'
        with pytest.raises(InvalidParamsError, match='RGI version'):
            f('RGI50-11.00897')
        assert _prepro_rgi_version_of(['RGI60-11.00897',
                                       'RGI60-11.00787']) == '62'
        with pytest.raises(InvalidParamsError, match='several RGI'):
            _prepro_rgi_version_of(['RGI60-11.00897',
                                    'RGI2000-v7.0-G-11-00897'])
        # the border of the preprocessed directories is not the parameter
        assert _prepro_border_or_default(160) == 160
        cfg.PARAMS['border'] = 40
        with pytest.warns(FutureWarning, match='prepro_border'):
            assert _prepro_border_or_default(None) == 40
        with pytest.warns(FutureWarning, match='prepro_border'):
            url = utils.get_prepro_base_url(base_url='http://x',
                                            rgi_version='62',
                                            prepro_level=3)
        assert url == 'http://x/RGI62/b_040/L3/'

    def test_dataset_keys(self):
        from oggm.utils._workflow import _dataset_keys
        gdir = self._new_gdir()
        assert _dataset_keys(gdir) == ('62', 80)
        # the recorded border, also if cfg.PARAMS has another value now
        assert gdir.settings['border'] == 80
        cfg.PARAMS['border'] = 40
        assert _dataset_keys(gdir) == ('62', 80)

    @pytest.mark.parametrize('key,value', [('tidewater_type', 4),
                                           ('use_rgi_area', False)])
    def test_params_of_the_creation(self, key, value):
        # read each time a directory is opened: the message does not send
        # the user to an earlier preprocessing level
        self._new_gdir()
        cfg.PARAMS[key] = value
        with pytest.raises(InvalidWorkflowError) as excinfo:
            oggm.GlacierDirectory(self.entity.RGIId, base_dir=self.testdir)
        msg = str(excinfo.value)
        assert f'was created with {key}=' in msg
        assert 'can only be chosen when a glacier directory is created' in msg
        assert 'start again from' not in msg
        # another build parameter keeps the usual message
        cfg.initialize()
        gdir = oggm.GlacierDirectory(self.entity.RGIId, base_dir=self.testdir)
        assert gdir.settings['flowline_dx'] == 2
        cfg.PARAMS['flowline_dx'] = 3
        with pytest.raises(InvalidWorkflowError, match='start again from'):
            gdir.settings['flowline_dx']

    def test_cycle_of_parents(self):
        gdir = self._new_gdir()
        gdir.create_new_settings('_a')
        gdir.create_new_settings('_b', parent_filesuffix='_a')
        gdir.create_new_settings('_c', parent_filesuffix='_b')
        for parent in ['_b', '_c']:
            with pytest.raises(InvalidWorkflowError,
                               match='is one of its own parents'):
                utils.ModelSettings(gdir, filesuffix='_a',
                                    parent_filesuffix=parent,
                                    reset_parent_filesuffix=True)
        # nothing changed, and the files can still be read
        gdir.settings_filesuffix = '_c'
        assert gdir.settings['glen_n'] == 3
        assert gdir.read_yml('settings', filesuffix='_a')[
            'parent_filesuffix'] == ''
        # a change without cycle is still possible
        utils.ModelSettings(gdir, filesuffix='_c', parent_filesuffix='_a',
                            reset_parent_filesuffix=True)
        assert gdir.settings['glen_n'] == 3

    def test_failed_creation_keeps_file_of_other_process(self, monkeypatch):
        gdir = self._new_gdir()
        path = gdir.get_filepath('settings', filesuffix='_new')

        # a failure leaves no new file behind
        with pytest.raises(InvalidWorkflowError):
            gdir.create_new_settings('_new', data={'flowline_dx': 3})
        assert not os.path.exists(path)

        # but if another process created and filled the same file in the
        # meantime, it is left alone
        orig = gdir.write_to_settings

        def other_process_first(data, filesuffix='', **kwargs):
            orig({'melt_f': 7.}, filesuffix=filesuffix)
            return orig(data, filesuffix=filesuffix, **kwargs)

        monkeypatch.setattr(gdir, 'write_to_settings', other_process_first)
        with pytest.raises(InvalidWorkflowError):
            gdir.create_new_settings('_new', data={'flowline_dx': 3},
                                     ignore_existing=True)
        assert gdir.read_yml('settings', filesuffix='_new')['melt_f'] == 7

    def test_defaults_are_the_ones_of_the_prepro(self):
        # oggm_prepro does not set them: the directories it builds work
        # with the default parameters
        assert cfg.PARAMS['calving_line_extension'] == 80
        assert cfg.PARAMS['downstream_line_shape'] == 'auto'
        assert cfg.PARAMS['evolution_model'] == 'auto'


@pytest.mark.skipif(not hasattr(signal, 'SIGALRM'),
                    reason='task_timeout needs signal.SIGALRM')
class TestTaskTimeout:
    """PARAMS['task_timeout'] ends the entity tasks which run too long."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        cfg.PARAMS['use_multiprocessing'] = False
        cfg.PARAMS['continue_on_error'] = True
        self.testdir = str(tmp_path)
        hef_file = utils.get_demo_file('Hintereisferner_RGI6.shp')
        self.entity = gpd.read_file(hef_file).iloc[0]
        yield
        # whatever happens in a test, no alarm is left for the next ones
        signal.alarm(0)

    def _new_gdir(self, rgi_id='RGI60-11.00897'):
        entity = self.entity.copy()
        entity['RGIId'] = rgi_id
        return oggm.GlacierDirectory(entity, base_dir=self.testdir)

    @staticmethod
    def _no_alarm_left():
        return signal.getitimer(signal.ITIMER_REAL)[0] == 0

    def test_parameter_is_an_integer(self, tmp_path):
        # signal.alarm only accepts integers
        assert cfg.PARAMS['task_timeout'] == 0
        assert isinstance(cfg.PARAMS['task_timeout'], int)
        # given as for oggm_prepro: --override-params or --params-file
        for value in [5, 5., '5']:
            cfg.initialize(params={'task_timeout': value})
            assert cfg.PARAMS['task_timeout'] == 5
            assert isinstance(cfg.PARAMS['task_timeout'], int)
        params_file = str(tmp_path / 'params.cfg')
        with open(params_file, 'w') as f:
            f.write('task_timeout = 7\n')
        cfg.initialize(file=params_file)
        assert cfg.PARAMS['task_timeout'] == 7
        assert isinstance(cfg.PARAMS['task_timeout'], int)

    @pytest.mark.parametrize('timeout', [1, 1., 0.2])
    def test_timeout(self, timeout):
        # also when the parameter is set as a float after the initialisation
        cfg.PARAMS['task_timeout'] = timeout
        gdirs = [self._new_gdir('RGI60-11.00001'),
                 self._new_gdir('RGI60-11.00002'),
                 self._new_gdir('RGI60-11.00003')]
        assert gdirs[1].settings['task_timeout'] == timeout
        t0 = time.time()
        out = workflow.execute_entity_task(_task_sleeping, gdirs)
        assert time.time() - t0 < 10
        # the slow glacier is an error, the other ones carry on
        assert out == ['RGI60-11.00001', None, 'RGI60-11.00003']
        assert gdirs[0].get_task_status('_task_sleeping') == 'SUCCESS'
        assert gdirs[2].get_task_status('_task_sleeping') == 'SUCCESS'
        status = gdirs[1].get_task_status('_task_sleeping')
        assert status == ('_TaskTimeoutError: This task was killed because '
                          'of timeout')
        assert self._no_alarm_left()

        # no timeout: the task is not stopped
        cfg.PARAMS['task_timeout'] = 0
        assert _task_sleeping(gdirs[1], seconds=1.5) == 'RGI60-11.00002'

    def test_alarm_is_cancelled_when_the_task_fails(self):
        cfg.PARAMS['task_timeout'] = 2
        gdir = self._new_gdir()
        assert _task_failing(gdir) is None
        assert self._no_alarm_left()
        # otherwise the alarm would end the process here
        time.sleep(2.5)
        with pytest.raises(RuntimeError, match='This task fails'):
            _task_failing(gdir, continue_on_error=False)
        assert self._no_alarm_left()

    def test_timeout_is_for_the_outermost_task(self):
        # Each nested task is shorter than the timeout, all of them together
        # are longer: nested tasks neither restart nor cancel the alarm
        cfg.PARAMS['task_timeout'] = 2
        gdir = self._new_gdir()
        t0 = time.time()
        out = _task_calling_sleeping_tasks(gdir, n=20, seconds=0.5)
        assert 1.5 < time.time() - t0 < 5
        assert out is None
        for task in ['_task_calling_sleeping_tasks', '_task_sleeping']:
            assert 'killed because of timeout' in gdir.get_task_status(task)
        assert self._no_alarm_left()

        # all of them together are shorter than the timeout
        assert _task_calling_sleeping_tasks(gdir, n=2, seconds=0.5) == 2
        assert gdir.get_task_status('_task_sleeping') == 'SUCCESS'
        assert self._no_alarm_left()

        # the timeout also ends the outermost task when the nested one is
        # called with continue_on_error=False and the outermost one is not
        # (as in the dynamic melt_f calibration)
        with pytest.raises(TimeoutError):
            _task_calling_sleeping_tasks(gdir, n=20, seconds=0.5,
                                         continue_on_error=False)
        assert self._no_alarm_left()


class TestAutoShapeAndModel:
    """The defaults which adapt to the flowline type."""

    # (no initialisation here: the fixtures set the parameters the
    # directories were built with)
    def test_auto_shape_and_model(self, hef_gdir, hef_elev_gdir):
        from oggm.core import flowline
        cfg.PARAMS['evolution_model'] = 'auto'
        expected = [(hef_gdir, 'parabola', flowline.FluxBasedModel),
                    (hef_elev_gdir, 'trapezoidal',
                     flowline.SemiImplicitModel)]
        for gdir, shape, model in expected:
            # (the test directories are built with 'parabola')
            gdir.create_new_settings(
                '_auto', data={'downstream_line_shape': 'auto'})
            gdir.settings_filesuffix = '_auto'
            assert flowline.decide_downstream_line_shape(gdir) == shape
            assert flowline.decide_evolution_model(gdir) is model
            # a model class which is given wins
            assert flowline.decide_evolution_model(
                gdir, evolution_model=flowline.FluxBasedModel
            ) is flowline.FluxBasedModel
            gdir.settings_filesuffix = ''

        # With the flowlines, they decide
        gdir = hef_elev_gdir
        fls = gdir.read_store('model_flowlines')
        can_run = flowline._semi_implicit_can_run(fls)
        # (parabolic downstream line in the test directory)
        assert not can_run
        assert flowline.decide_evolution_model(
            gdir, fls=fls) is flowline.FluxBasedModel
        tasks.init_present_time_glacier(gdir, settings_filesuffix='_auto',
                                        input_filesuffix='',
                                        output_filesuffix='_auto')
        fls = gdir.read_store('model_flowlines', filesuffix='_auto')
        assert flowline._semi_implicit_can_run(fls)
        assert flowline.decide_evolution_model(
            gdir, fls=fls) is flowline.SemiImplicitModel
        # several flowlines: never
        fls = hef_gdir.read_store('model_flowlines')
        assert len(fls) > 1
        assert flowline.decide_evolution_model(
            hef_gdir, fls=fls) is flowline.FluxBasedModel
        # explicit values are used as they are
        cfg.PARAMS['evolution_model'] = 'SemiImplicit'
        assert flowline.decide_evolution_model(
            hef_gdir, fls=fls) is flowline.SemiImplicitModel
        with pytest.raises(InvalidParamsError):
            cfg.PARAMS['evolution_model'] = 'nope'
            flowline.decide_evolution_model(hef_gdir)


class TestBuildParamsOfRealDirectory:
    """The build parameters of a directory built with the standard tasks."""

    def test_record_and_check(self, hef_gdir, tmp_path):
        # (the fixture sets the parameters the directory was built with)
        gdir = hef_gdir
        data = gdir.read_yml('settings')
        fr = data[utils.ModelSettings.first_read_key]

        # The tasks recorded what they used
        for k, task in [('map_proj', ''),
                        ('use_intersects', ''),
                        ('border', 'define_glacier_region'),
                        ('round_smoothed_dem', 'process_dem'),
                        ('flowline_dx', 'compute_centerlines'),
                        ('downstream_min_shape',
                         'compute_downstream_bedshape'),
                        ('baseline_climate', 'process_custom_climate_data'),
                        ('temp_melt', 'mb_calibration_from_scalar_mb'),
                        ('trapezoid_lambdas', 'mass_conservation_inversion'),
                        ('downstream_line_shape',
                         'init_present_time_glacier'),
                        ]:
            assert _same(data[k], cfg.PARAMS[k]), k
            assert fr[k] == task, k
        # non default values of the test directory
        assert data['trapezoid_lambdas'] == 1
        assert data['map_proj'] == 'tmerc'
        assert data['downstream_line_shape'] == 'parabola'
        # only build parameters are recorded
        assert set(fr) <= cfg.BUILD_PARAMS
        assert set(fr) <= set(data)
        for k in cfg.FREE_PARAMS:
            assert k not in data, k

        # Copies and tar files keep the record
        new_dir = str(tmp_path / 'copy')
        gdir = tasks.copy_to_basedir(gdir, base_dir=new_dir, setup='all')
        assert gdir.read_yml('settings') == data
        utils.gdir_to_tar(gdir)
        gdir = oggm.GlacierDirectory(gdir.rgi_id, base_dir=new_dir,
                                     from_tar=True)
        assert gdir.read_yml('settings') == data

        # Other values in cfg.PARAMS raise in the tasks which use them
        cfg.PARAMS['trapezoid_lambdas'] = 2
        cfg.PARAMS['border'] = 80
        with pytest.raises(InvalidWorkflowError) as excinfo:
            tasks.init_present_time_glacier(gdir)
        msg = str(excinfo.value)
        assert 'built with trapezoid_lambdas=1 ' in msg
        assert 'first used by the task mass_conservation_inversion' in msg
        assert 'border (40, cfg.PARAMS: 80)' in msg
        with pytest.raises(InvalidWorkflowError, match='built with border'):
            tasks.define_glacier_region(gdir)
        # but not in the others
        cfg.PARAMS['trapezoid_lambdas'] = 1
        tasks.init_present_time_glacier(gdir)
        tasks.run_constant_climate(gdir, nyears=2, y0=1985)
        # the free parameters can be changed
        cfg.PARAMS['cfl_number'] = 0.01
        cfg.PARAMS['store_model_geometry'] = True
        tasks.run_constant_climate(gdir, nyears=2, y0=1985)
        # and nothing changed
        assert gdir.read_yml('settings') == data


class TestWorkflowUtils:
    def test_compile_run_output(self, hef_gdir, hef_copy_gdir):

        # Here I test if compile_run_output works with different data variables
        gdirs = [hef_gdir, hef_copy_gdir]
        filesuffix = '_compile_run_output_test'
        cfg.PARAMS['store_model_geometry'] = True

        # all allowed data variables, for testing in compile_run_output
        allowed_data_vars = ['volume', 'volume_bsl', 'volume_bwl', 'area',
                             'area_min_h', 'length', 'calving', 'calving_rate',
                             'off_area', 'on_area',
                             'melt_off_glacier', 'melt_on_glacier',
                             'snow_melt_on_glacier', 'firn_melt_on_glacier',
                             'ice_melt_on_glacier',
                             'liq_prcp_off_glacier', 'liq_prcp_on_glacier',
                             'snowfall_off_glacier', 'snowfall_on_glacier',
                             'melt_residual_off_glacier',
                             'melt_residual_on_glacier', 'model_mb',
                             'residual_mb', 'snow_bucket', 'mass',
                             'temp_on_glacier', 'temp_ref_area']
        for gi in range(10):
            allowed_data_vars += [f'terminus_thick_{gi}']

        # we run the first gdir excluding the variables 'area_min_h' (2d) and
        # 'melt_on_glacier' (3d, with store_monthly_hydro=True)
        def remove_diag_var(variable):
            try:
                cfg.PARAMS['store_diagnostic_variables'].remove(variable)
            except ValueError as err:
                if str(err) == 'list.remove(x): x not in list':
                    pass
                else:
                    raise
        remove_diag_var('area_min_h')
        remove_diag_var('melt_on_glacier')
        flowline.run_with_hydro(gdirs[0],
                                run_task=flowline.run_constant_climate,
                                store_monthly_hydro=True,
                                y0=1980, halfsize=1, nyears=2,
                                output_filesuffix=filesuffix)

        # the second gdir run includes all allowed data variables
        cfg.PARAMS['store_diagnostic_variables'] = allowed_data_vars
        flowline.run_with_hydro(gdirs[1],
                                run_task=flowline.run_constant_climate,
                                store_monthly_hydro=True,
                                y0=1980, halfsize=1, nyears=2,
                                output_filesuffix=filesuffix)

        # We need to test two things:
        # First: If their is a variable in the first diagnostics file which is
        # not present in the second one no KeyError should be raised.
        ds_1 = utils.compile_run_output([gdirs[0], gdirs[1]],
                                        input_filesuffix=filesuffix)

        def check_result(ds):
            assert 'area_min_h' in ds.data_vars
            assert 'melt_on_glacier' in ds.data_vars
            assert 'melt_on_glacier_monthly' in ds.data_vars
            assert ds_1['melt_on_glacier'].unit == 'kg yr-1'
            assert ds_1['melt_on_glacier_monthly'].unit == 'kg month-1'
            assert np.all(np.isnan(
                ds.loc[{'rgi_id': gdirs[0].rgi_id}]['area_min_h'].values))
            assert np.all(np.isnan(
                ds.loc[{'rgi_id': gdirs[0].rgi_id}]['melt_on_glacier'].values))
            assert np.all(np.isnan(
                ds.loc[{'rgi_id': gdirs[0].rgi_id}]['melt_on_glacier_monthly'].values))
            assert 'mass_kg' in ds.data_vars
            # the melt split components are only computed for mb models with
            # surface type tracking, here they should be present but NaN
            assert 'snow_melt_on_glacier' in ds.data_vars
            assert 'firn_melt_on_glacier' in ds.data_vars
            assert 'ice_melt_on_glacier' in ds.data_vars
            assert np.all(np.isnan(
                ds.loc[{'rgi_id': gdirs[1].rgi_id}]['snow_melt_on_glacier'].values))

        check_result(ds_1)

        # Second: If a variable in the second diagnostics file which is not
        # present in the first one it should still be included in the result.
        ds_2 = utils.compile_run_output([gdirs[1], gdirs[0]],
                                        input_filesuffix=filesuffix)
        check_result(ds_2)

    def test_compile_to_netcdf_allows_failing_chunks(self, tmpdir):

        logger = mock.Mock()
        cfg.PATHS['working_dir'] = str(tmpdir)

        @compile_to_netcdf(logger)
        def _compile_dummy(gdirs, path=True, **kwargs):
            gid = gdirs[0]
            if gid.startswith('bad'):
                raise RuntimeError('Found no valid glaciers!')
            ds = xr.Dataset(coords={'rgi_id': [gid]})
            ds['value'] = ('rgi_id', [1.])
            ds.to_netcdf(path)

        out = os.path.join(tmpdir, 'compiled.nc')
        _compile_dummy(['bad_1', 'bad_2', 'good_1'], path=out, tmp_file_size=2)
        with xr.open_dataset(out) as ds:
            assert ds.rgi_id.values.tolist() == ['good_1']
        # The temporary files are deleted after merging
        assert not glob.glob(os.path.join(tmpdir, 'compile_tmp_*.nc'))
        with pytest.raises(RuntimeError, match='Found no valid glaciers!'):
            _compile_dummy(['bad_1', 'bad_2'], path=out, tmp_file_size=1)


class TestStartFromTar:

    @pytest.fixture(autouse=True)
    def setup(self, tmpdir_factory):

        working_dir = tmpdir_factory.mktemp("tmp_tar_tools")
        # Init
        cfg.initialize()
        cfg.PATHS["working_dir"] = working_dir
        self.intersects = utils.get_demo_file("rgi_intersect_oetztal.shp")

        # Read in the RGI file
        rgi_file = utils.get_demo_file("rgi_oetztal.shp")
        rgidf = gpd.read_file(rgi_file)
        rgidf = rgidf.loc[["_d0" not in d for d in rgidf.RGIId]].copy()
        self.rgidf = rgidf.sample(4)
        cfg.PATHS["dem_file"] = utils.get_demo_file("srtm_oetztal.tif")
        utils.mkdir(working_dir, reset=True)

    def test_setup(self):
        assert hasattr(self, "rgidf")
        assert len(self.rgidf) == 4
        assert os.path.exists(cfg.PATHS["dem_file"])
        assert os.path.exists(cfg.PATHS["working_dir"])

    @pytest.mark.slow
    def test_to_and_from_tar(self):

        # Go - initialize working directories
        gdirs = workflow.init_glacier_directories(
            self.rgidf, intersects=self.intersects)
        workflow.execute_entity_task(
            [tasks.define_glacier_region, utils.gdir_to_tar], gdirs
        )

        # Test - reopen form tar
        gdirs = workflow.init_glacier_directories(
            self.rgidf, from_tar=True, delete_tar=True
        )
        for gdir in gdirs:
            assert gdir.has_file("dem")
            assert not os.path.exists(gdir.dir + ".tar.gz")
        workflow.execute_entity_task(
            [tasks.glacier_masks, utils.gdir_to_tar], gdirs
        )

        gdirs = workflow.init_glacier_directories(self.rgidf, from_tar=True)
        for gdir in gdirs:
            assert gdir.has_file("gridded_data")
            assert os.path.exists(gdir.dir + ".tar.gz")

    @pytest.mark.slow
    @pytest.mark.parametrize("arg_bundle_size", [1000, 100])
    def test_to_and_from_basedir_tar(self, arg_bundle_size):

        test_dir = cfg.PATHS["working_dir"]

        # Go - initialize working directories
        gdirs = workflow.init_glacier_directories(
            self.rgidf, intersects=self.intersects)
        workflow.execute_entity_task(
            [tasks.define_glacier_region, utils.gdir_to_tar], gdirs
        )
        # End - compress all
        utils.base_dir_to_tar(bundle_size=arg_bundle_size)

        # Test - reopen from tar
        gdirs = workflow.init_glacier_directories(self.rgidf, from_tar=True)

        for gdir in gdirs:
            assert gdir.has_file("dem")
            assert not os.path.exists(gdir.dir + ".tar.gz")
        workflow.execute_entity_task(
            [tasks.glacier_masks, utils.gdir_to_tar], gdirs
        )
        utils.base_dir_to_tar(bundle_size=arg_bundle_size)

        tar_dir = os.path.join(test_dir, "new_dir")
        shutil.copytree(
            os.path.join(cfg.PATHS["working_dir"], "per_glacier"), tar_dir
        )

        gdirs = workflow.init_glacier_directories(self.rgidf, from_tar=tar_dir)
        for gdir in gdirs:
            assert gdir.has_file("gridded_data")

    @pytest.mark.parametrize("bundle_size", [100, 1000])
    @pytest.mark.parametrize("rgi_ids", [
        ["RGI60-11.00001", "RGI60-11.00099", "RGI60-11.00100"],
        ["RGI2000-v7.0-G-01-00001", "RGI2000-v7.0-G-01-00099",
         "RGI2000-v7.0-G-01-00100"],
    ], ids=["RGI6", "RGI7"])
    def test_bundle_tar_roundtrip(self, bundle_size, rgi_ids):
        # Path-level round-trip of base_dir_to_tar + robust_tar_extract for
        # both RGI6 and RGI7 IDs and both bundle sizes. Uses synthetic glacier
        # tars so it needs no glacier data and runs fast.
        base_dir = os.path.join(cfg.PATHS["working_dir"], "per_glacier")

        def make_fake_gdir_tar(rgi_id):
            # mirror gdir_to_tar: <region>/<subregion>/<rgi_id>.tar.gz holding
            # <rgi_id>/dummy.txt
            gdir_dir = os.path.join(base_dir, rgi_id[:-6], rgi_id[:-3], rgi_id)
            utils.mkdir(gdir_dir)
            with open(os.path.join(gdir_dir, "dummy.txt"), "w") as f:
                f.write(rgi_id)
            with tarfile.open(gdir_dir + ".tar.gz", "w:gz") as tar:
                tar.add(gdir_dir, arcname=rgi_id)
            shutil.rmtree(gdir_dir)

        for rid in rgi_ids:
            make_fake_gdir_tar(rid)

        utils.base_dir_to_tar(base_dir, bundle_size=bundle_size)

        for rid in rgi_ids:
            # the path GlacierDirectory(from_tar=True) constructs
            from_tar = os.path.join(base_dir, rid[:-6], rid[:-3],
                                    rid + ".tar.gz")
            to_dir = os.path.join(cfg.PATHS["working_dir"], "extracted", rid)
            utils.mkdir(os.path.dirname(to_dir))
            utils.robust_tar_extract(from_tar, to_dir)
            assert os.path.exists(os.path.join(to_dir, "dummy.txt"))

    def test_base_dir_to_tar_bad_bundle_size(self):
        with pytest.raises(utils.InvalidParamsError):
            utils.base_dir_to_tar(cfg.PATHS["working_dir"], bundle_size=10)

    @pytest.mark.slow
    def test_to_and_from_tar_new_dir(self):

        test_dir = cfg.PATHS["working_dir"]
        base_dir = os.path.join(test_dir, "new_base_dir")

        # Go - initialize working directories
        gdirs = workflow.init_glacier_directories(
            self.rgidf, intersects=self.intersects)
        paths = workflow.execute_entity_task([
            tasks.define_glacier_region,
            (utils.gdir_to_tar, {"base_dir": base_dir})], gdirs)

        # Test - reopen form tar after copy
        for p, gdir in zip(paths, gdirs):
            assert base_dir in p
            shutil.copyfile(p, os.path.normpath(gdir.dir) + '.tar.gz')

        gdirs = workflow.init_glacier_directories(self.rgidf,
                                                  from_tar=True,
                                                  delete_tar=True)
        for gdir in gdirs:
            assert gdir.has_file('dem')
            assert not os.path.exists(gdir.dir + '.tar.gz')
            assert gdir.rgi_area_km2 > 0
        workflow.execute_entity_task(tasks.glacier_masks, gdirs)

    def _entity_gdir_tar(self):
        entity = self.rgidf.iloc[0]
        gdir = oggm.GlacierDirectory(entity, intersects=self.intersects)
        return entity, utils.gdir_to_tar(gdir)

    def test_from_entity_from_tar_delete_tar(self):
        entity, tarf = self._entity_gdir_tar()

        gdir = oggm.GlacierDirectory(entity, from_tar=True, delete_tar=True)
        assert gdir.rgi_area_km2 > 0
        assert not os.path.exists(tarf)

    def test_from_entity_from_tar_list(self):
        entity, tarf = self._entity_gdir_tar()

        gdir = oggm.GlacierDirectory(entity, from_tar=[tarf])
        assert gdir.rgi_area_km2 > 0

    def test_to_and_from_tar_string(self):

        test_dir = cfg.PATHS["working_dir"]
        base_dir = os.path.join(test_dir, "new_base_dir")
        utils.mkdir(base_dir, reset=True)

        # Go - initialize working directories
        gdirs = workflow.init_glacier_directories(
            self.rgidf, intersects=self.intersects)
        paths = workflow.execute_entity_task([
            tasks.define_glacier_region,
            (utils.gdir_to_tar, {"base_dir": base_dir, "delete": False})],
            gdirs)

        # Test - reopen from tar after copy
        new_base_dir = os.path.join(test_dir, "newer_base_dir")
        utils.mkdir(new_base_dir, reset=True)
        for p, gdir in zip(paths, gdirs):
            assert base_dir in p
            new_gdir = utils.GlacierDirectory(gdir.rgi_id,
                                              base_dir=new_base_dir,
                                              from_tar=p)
            assert new_gdir.rgi_area_km2 == gdir.rgi_area_km2
            assert new_base_dir in new_gdir.base_dir


class TestStartFromV14:

    @pytest.fixture(autouse=True)
    def setup(self, tmpdir_factory):

        # test directory
        working_dir = tmpdir_factory.mktemp("tmp_prepro_tools")
        self.test_dir = working_dir
        self.dl_dir = working_dir / "dl_cache"

        # Init
        cfg.initialize()
        cfg.PATHS["dl_cache_dir"] = self.dl_dir
        cfg.PATHS["working_dir"] = self.test_dir
        self.clean_dir()

    def clean_dir(self):
        utils.mkdir(self.test_dir, reset=True)
        utils.mkdir(self.dl_dir, reset=True)

    def test_start_from_level_1(self):

        # Go - initialize working directories
        gdirs = workflow.init_glacier_directories(['RGI60-15.13005'],
                                                  prepro_base_url=TEST_GDIR_URL_v14_L12,
                                                  from_prepro_level=1,
                                                  prepro_rgi_version='62',
                                                  prepro_border=40)
        n_intersects = 0
        for gdir in gdirs:
            assert gdir.has_file('dem')
            n_intersects += gdir.has_file('intersects')
        assert n_intersects > 0
        workflow.execute_entity_task(tasks.glacier_masks, gdirs)

    def test_start_from_level_2(self):

        # Go - initialize working directories
        gdirs = workflow.init_glacier_directories(['RGI60-15.13005'],
                                                  prepro_base_url=TEST_GDIR_URL_v14_L12,
                                                  from_prepro_level=2,
                                                  prepro_border=40)
        n_intersects = 0
        for gdir in gdirs:
            assert gdir.has_file('dem')
            n_intersects += gdir.has_file('intersects')
        assert n_intersects > 0
        workflow.execute_entity_task(tasks.glacier_masks, gdirs)

    def test_start_from_level_3(self):

        # Go - initialize working directories
        gdirs = workflow.init_glacier_directories(['RGI60-15.13005'],
                                                  prepro_base_url=TEST_GDIR_URL_v14_L35,
                                                  from_prepro_level=3,
                                                  prepro_rgi_version='62',
                                                  prepro_border=40)

        cfg.PARAMS['prcp_fac_default'] = 2.5

        n_intersects = 0
        for gdir in gdirs:
            assert gdir.has_file('dem')
            assert gdir.has_file('gridded_data')
            n_intersects += gdir.has_file('intersects')
        assert n_intersects > 0

        assert gdir.get_climate_info()
        # This we can read
        gdir.read_store('inversion_flowlines')

        df = utils.compile_glacier_statistics(gdirs)
        assert 'dem_med_elev' in df

        df = utils.compile_climate_statistics(gdirs, add_climate_period=[1920,
                                                                         1960,
                                                                         2000],
                                              add_raw_climate_statistics=True)
        # This doesnt work cause not calibrated
        assert '1905-1935_avg_temp_mean_elev' not in df
        # This should work
        assert '1905-1935_uncorrected_winter_daily_mean_prcp' in df


def _read_shp():
    # Read in the RGI file
    inter = gpd.read_file(utils.get_demo_file('rgi_intersect_oetztal.shp'))
    rgidf = gpd.read_file(utils.get_demo_file('rgi_oetztal.shp'))

    # Some changes for changes in OGGM
    inter['RGIId_1'] = [rid.replace('RGI50', 'RGI60')
                        for rid in inter.RGIId_1]
    inter['RGIId_2'] = [rid.replace('RGI50', 'RGI60')
                        for rid in inter.RGIId_2]

    # Here as well - we don't do the custom RGI IDs anymore
    rgidf['RGIId'] = [rid.replace('RGI50', 'RGI60') for rid in rgidf.RGIId]
    rgidf = rgidf.loc[['_d0' not in d for d in rgidf.RGIId]].copy()

    return inter, rgidf


def test_get_prepro_gdir_bundle_cache(monkeypatch):
    # On a legacy (1000-bundle) base_url, the first glacier probes the new
    # 100-bundle url (404) then the old one; every subsequent glacier for the
    # same url must skip the new-format probe.
    from oggm.utils import _downloads

    calls = []

    def fake_file_downloader(www_path, **kwargs):
        calls.append(www_path)
        # legacy server: only the old 1000-glacier bundle exists
        if www_path.endswith(".00.tar"):
            return "/fake/RGI60-11.00.tar"
        return None  # new-format url -> 404

    monkeypatch.setattr(_downloads, "file_downloader", fake_file_downloader)
    monkeypatch.setattr(_downloads, "_prepro_bundle_format", {})

    base_url = "https://example.com/gdirs/"
    kw = {"rgi_version": "62", "border": 80, "prepro_level": 2, "base_url": base_url}
    prefix = f"{base_url}RGI62/b_080/L2/RGI60-11/"

    p1 = _downloads._get_prepro_gdir_unlocked(rgi_id="RGI60-11.00001", **kw)
    p2 = _downloads._get_prepro_gdir_unlocked(rgi_id="RGI60-11.00002", **kw)

    assert p1 == "/fake/RGI60-11.00.tar"
    assert p2 == "/fake/RGI60-11.00.tar"
    assert calls == [
        f"{prefix}RGI60-11.000.zip",  # 1st glacier: v2 zip probe (404)
        f"{prefix}RGI60-11.000.tar",  # 1st glacier: new probe (404)
        f"{prefix}RGI60-11.00.tar",   # 1st glacier: old fallback (hit)
        f"{prefix}RGI60-11.00.tar",   # 2nd glacier: straight to old, no probe
    ]
    assert _downloads._prepro_bundle_format[f"{base_url}RGI62/b_080/L2/"] == "old"


@pytest.mark.parametrize("bundle", ["RGI60-11.008.zip", "RGI60-11.008.tar",
                                    "RGI60-11.00.tar"])
def test_get_prepro_gdir_cached_bundle_offline(bundle, tmp_path, monkeypatch):
    # A bundle in the download cache is found without any request, whatever
    # the layout of the dataset: cached datasets work offline
    from oggm.utils import _downloads

    cfg.initialize()
    base_url = "https://example.com/gdirs/"
    url = f"{base_url}RGI62/b_080/L2/RGI60-11/{bundle}"
    cache = tmp_path / "dl_cache"
    fp = cache / _downloads._get_url_cache_name(url)
    fp.parent.mkdir(parents=True)
    if bundle.endswith(".zip"):
        with zipfile.ZipFile(fp, "w") as zf:
            zf.writestr("a.txt", "a")
    else:
        with tarfile.open(fp, "w") as tf:
            ti = tarfile.TarInfo("a.txt")
            ti.size = 1
            tf.addfile(ti, io.BytesIO(b"a"))

    def no_request(*args, **kwargs):
        raise AssertionError("no request expected")

    monkeypatch.setitem(cfg.PATHS, "dl_cache_dir", str(cache))
    monkeypatch.setitem(cfg.PATHS, "working_dir", str(tmp_path / "wd"))
    monkeypatch.setitem(cfg.PARAMS, "dl_cache_readonly", True)
    monkeypatch.setitem(cfg.PARAMS, "has_internet", False)
    monkeypatch.setitem(cfg.PARAMS, "download_url_allowlist", [base_url])
    monkeypatch.setattr(_downloads, "_prepro_bundle_format", {})
    monkeypatch.setattr(_downloads, "file_downloader", no_request)
    monkeypatch.setattr(_downloads, "_HTTPRangeFile", no_request)

    for single in (False, True):
        out = _downloads._get_prepro_gdir_unlocked(
            "62", "RGI60-11.00897", 80, 2, base_url=base_url, single=single)
        assert out == str(fp)
    # nothing was written to the caches
    assert [p.name for p in cache.rglob("*") if p.is_file()] == [bundle]
    assert not (tmp_path / "wd").exists()


class TestPreproCLI:

    on_mac = platform.system() == "Darwin"

    @pytest.fixture(autouse=True)
    def setup(self, tmpdir_factory):
        self.testdir = tmpdir_factory.mktemp("tmp_prepro_levs")
        utils.mkdir(self.testdir, reset=True)

    def test_parse_args(self):

        from oggm.cli import prepro_levels

        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160'])

        assert 'working_dir' in kwargs
        assert 'output_folder' in kwargs
        assert kwargs['rgi_version'] is None
        assert kwargs['params_file'] is None
        assert kwargs['rgi_reg'] == '01'
        assert kwargs['border'] == 160
        assert not kwargs['dynamic_spinup']
        assert kwargs['dynamic_spinup_start_year'] == 1979
        assert kwargs['dynamic_spinup_extra_years_to_try'] == [10, 20, 30, 40,
                                                               50, 60, 70, 80,
                                                               90, 100]
        assert kwargs['dynamic_spinup_allow_shorter']
        assert kwargs['mb_calibration_strategy'] == 'informed_threestep'
        assert not kwargs['compute_hypsometry']
        assert not kwargs['store_hydro_output']
        assert not kwargs['store_monthly_hydro']
        assert kwargs['ref_area_yr'] is None

        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--start-level', '2',
                                           '--mb-calibration-strategy', 'temp_melt',
                                           '--start-base-url', 'http://foo',
                                           '--ref-area-yr', '2000',
                                           ])

        assert 'working_dir' in kwargs
        assert 'output_folder' in kwargs
        assert kwargs['rgi_version'] is None
        assert kwargs['params_file'] is None
        assert kwargs['rgi_reg'] == '01'
        assert kwargs['border'] == 160
        assert kwargs['start_level'] == '2'
        assert kwargs['start_base_url'] == 'http://foo'
        assert kwargs['mb_calibration_strategy'] == 'temp_melt'
        assert kwargs['ref_area_yr'] == 2000

        with pytest.raises(InvalidParamsError):
            prepro_levels.parse_args([])

        with pytest.raises(InvalidParamsError):
            prepro_levels.parse_args(['--rgi-reg', '1'])

        with pytest.raises(InvalidParamsError):
            prepro_levels.parse_args(['--map-border', '160'])

        with TempEnvironmentVariable(OGGM_RGI_REG='1', OGGM_MAP_BORDER='160'):

            kwargs = prepro_levels.parse_args([])

            assert 'working_dir' in kwargs
            assert 'output_folder' in kwargs
            assert kwargs['rgi_version'] is None
            assert kwargs['rgi_reg'] == '01'
            assert kwargs['border'] == 160
            assert not kwargs['is_test']

        with pytest.raises(InvalidParamsError):
            prepro_levels.parse_args([])

        # The chunking and half level arguments
        kwargs = prepro_levels.parse_args(['--rgi-reg', '13',
                                           '--map-border', '160',
                                           '--start-level', '2',
                                           '--start-base-url', 'http://foo',
                                           '--max-level', '3a',
                                           '--chunk-idx', '7',
                                           '--chunk-size', '100',
                                           ])
        assert kwargs['start_level'] == '2'
        assert kwargs['max_level'] == '3a'
        assert kwargs['chunk_idx'] == 7
        assert kwargs['chunk_size'] == 100
        assert kwargs['start_from_dir'] is None
        assert kwargs['glen_a_factor'] is None
        assert kwargs['inversion_fs'] == 0

        kwargs = prepro_levels.parse_args(['--rgi-reg', '13',
                                           '--map-border', '160',
                                           '--start-level', '4a',
                                           '--start-from-dir', 'some/dir',
                                           '--inversion-glen-a-factor', '1.37',
                                           '--inversion-fs', '5.7e-20',
                                           ])
        assert kwargs['start_level'] == '4a'
        assert kwargs['max_level'] == '5'
        assert kwargs['start_from_dir'] == 'some/dir'
        assert kwargs['chunk_idx'] is None
        assert kwargs['chunk_size'] == 1000
        assert kwargs['glen_a_factor'] == 1.37
        assert kwargs['inversion_fs'] == 5.7e-20

        # Levels and chunk sizes are validated by argparse
        for bad in [['--max-level', '6'], ['--max-level', '3b'],
                    ['--start-level', '5'], ['--chunk-size', '250']]:
            with pytest.raises(SystemExit):
                prepro_levels.parse_args(['--rgi-reg', '1',
                                          '--map-border', '160'] + bad)

        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--output', 'local/out',
                                           '--working-dir', 'local/work',
                                           '--params-file', 'dir/params.cfg',
                                           ])

        assert 'working_dir' in kwargs
        assert 'output_folder' in kwargs
        assert 'local' in kwargs['working_dir']
        assert 'local' in kwargs['output_folder']
        assert 'dir/params.cfg' in kwargs['params_file']
        assert kwargs['rgi_version'] is None
        assert kwargs['rgi_reg'] == '01'
        assert kwargs['dem_source'] == ''
        assert kwargs['border'] == 160
        assert not kwargs['is_test']
        assert not kwargs['disable_mp']
        assert not kwargs['skip_inversion']
        assert kwargs['max_level'] == '5'

        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--output', 'local/out',
                                           '--working-dir', 'local/work',
                                           '--select-source-from-dir', 'BY_RES',
                                           '--dem-source', 'ALL',
                                           '--skip-inversion',
                                           '--compute-hypsometry',
                                           '--override-params', '{"map_proj": "tmerc"}',
                                           ])

        assert 'working_dir' in kwargs
        assert 'output_folder' in kwargs
        assert 'local' in kwargs['working_dir']
        assert 'local' in kwargs['output_folder']
        assert kwargs['dem_source'] == 'ALL'
        assert kwargs['rgi_version'] is None
        assert kwargs['rgi_reg'] == '01'
        assert kwargs['border'] == 160
        assert not kwargs['is_test']
        assert not kwargs['elev_bands']
        assert not kwargs['centerlines']
        assert kwargs['select_source_from_dir'] == 'BY_RES'
        assert kwargs['keep_dem_folders'] is False
        assert kwargs['compute_hypsometry']
        assert kwargs['skip_inversion']

        # The shop products are add-ons now
        for flag in ['--add-consensus-thickness', '--add-itslive-velocity',
                     '--add-millan-thickness', '--add-millan-velocity',
                     '--add-hugonnet-dhdt', '--add-bedmachine',
                     '--add-glathida']:
            with pytest.raises(SystemExit):
                prepro_levels.parse_args(['--rgi-reg', '1',
                                          '--map-border', '160', flag])
        for kw in ['add_itslive_velocity', 'add_glathida']:
            with pytest.raises(InvalidParamsError, match='add-ons'):
                prepro_levels.run_prepro_levels(rgi_reg='11', border=80,
                                                **{kw: True})
        assert kwargs['override_params']['map_proj'] == 'tmerc'

        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--output', 'local/out',
                                           '--working-dir', 'local/work',
                                           '--select-source-from-dir', 'BY_RES',
                                           '--keep-dem-folders',
                                           '--test',
                                           '--test-ids', 'RGI60-19.00134',
                                                         'RGI60-19.00156',
                                           ])

        assert 'local' in kwargs['working_dir']
        assert 'local' in kwargs['output_folder']
        assert kwargs['rgi_version'] is None
        assert kwargs['rgi_reg'] == '01'
        assert kwargs['border'] == 160
        assert kwargs['select_source_from_dir'] == 'BY_RES'
        assert kwargs['keep_dem_folders'] is True
        assert kwargs['is_test']
        assert kwargs['test_ids']
        assert len(kwargs['test_ids']) == 2
        assert kwargs['test_ids'][0] == 'RGI60-19.00134'

        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--output', '/local/out',
                                           '--elev-bands',
                                           '--centerlines',
                                           '--working-dir', '/local/work',
                                           ])

        assert 'tests' not in kwargs['working_dir']
        assert 'tests' not in kwargs['output_folder']
        assert 'local' in kwargs['working_dir']
        assert 'local' in kwargs['output_folder']
        assert kwargs['rgi_version'] is None
        assert kwargs['rgi_reg'] == '01'
        assert kwargs['border'] == 160
        assert kwargs['elev_bands']
        assert kwargs['centerlines']

        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--output', '/local/out',
                                           '--elev-bands',
                                           '--working-dir', '/local/work',
                                           '--dynamic-spinup', 'area/dmdtda',
                                           '--ref-mb-err-scaling-factor', '0.5',
                                           ])

        assert kwargs['dynamic_spinup'] == 'area/dmdtda'
        assert kwargs['ref_mb_err_scaling_factor'] == 0.5

        # The extra years to try are years, and 'none' is the documented way
        # to ask for no additional start year at all
        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--dynamic-spinup-extra-years-to-try',
                                           '30',
                                           ])
        assert kwargs['dynamic_spinup_extra_years_to_try'] == [30]
        assert kwargs['dynamic_spinup_allow_shorter']

        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--dynamic-spinup-extra-years-to-try',
                                           '10', '20',
                                           '--dynamic-spinup-no-shorter-periods',
                                           ])
        assert kwargs['dynamic_spinup_extra_years_to_try'] == [10, 20]
        assert not kwargs['dynamic_spinup_allow_shorter']

        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--dynamic-spinup-extra-years-to-try',
                                           'none',
                                           ])
        assert kwargs['dynamic_spinup_extra_years_to_try'] is None
        assert kwargs['temp_bias_run'] is False

        with pytest.raises(InvalidParamsError):
            prepro_levels.parse_args(['--rgi-reg', '1',
                                      '--map-border', '160',
                                      '--dynamic-spinup-extra-years-to-try',
                                      '30', 'abc',
                                      ])

        # they are counted backwards from the start year, so must be positive
        with pytest.raises(InvalidParamsError):
            prepro_levels.parse_args(['--rgi-reg', '1',
                                      '--map-border', '160',
                                      '--dynamic-spinup-extra-years-to-try',
                                      '0',
                                      ])

        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--temp-bias-run',
                                           ])
        assert kwargs['temp_bias_run'] is True

        # passed values should be treated as errors
        for flag in ['--elev-bands', '--centerlines', '--skip-inversion',
                     '--keep-dem-folders',
                     '--add-distributed-thickness',
                     '--add-export-thickness-geotiff', '--compute-hypsometry',
                     '--test', '--disable-mp', '--store-fl-diagnostics',
                     '--store-hydro-output', '--store-monthly-hydro',
                     '--temp-bias-run',
                     ]:
            with pytest.raises(SystemExit):
                prepro_levels.parse_args(['--rgi-reg', '1',
                                          '--map-border', '160',
                                          flag, 'whatever',
                                          ])

        # Monthly hydro output is opt-in, like in flowline.run_with_hydro
        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--store-hydro-output',
                                           ])
        assert kwargs['store_hydro_output'] is True
        assert kwargs['store_monthly_hydro'] is False

        kwargs = prepro_levels.parse_args(['--rgi-reg', '1',
                                           '--map-border', '160',
                                           '--store-hydro-output',
                                           '--store-monthly-hydro',
                                           ])
        assert kwargs['store_monthly_hydro'] is True

        with TempEnvironmentVariable(OGGM_RGI_REG='12',
                                     OGGM_MAP_BORDER='120',
                                     OGGM_OUTDIR='local/out',
                                     OGGM_WORKDIR='local/work',
                                     ):

            kwargs = prepro_levels.parse_args([])

            assert 'local' in kwargs['working_dir']
            assert 'local' in kwargs['output_folder']
            assert kwargs['rgi_version'] is None
            assert kwargs['rgi_reg'] == '12'
            assert kwargs['border'] == 120

        with TempEnvironmentVariable(OGGM_RGI_REG='12',
                                     OGGM_MAP_BORDER='120',
                                     OGGM_OUTDIR='/local/out',
                                     OGGM_WORKDIR='/local/work',
                                     ):

            kwargs = prepro_levels.parse_args([])

            assert 'local' in kwargs['working_dir']
            assert 'local' in kwargs['output_folder']
            assert kwargs['rgi_version'] is None
            assert kwargs['rgi_reg'] == '12'
            assert kwargs['border'] == 120

    def test_chunk_selection(self):

        _, rgidf = _read_shp()

        # Chunks are blocks of the RGI id space, not slices of the sorted
        # list of glaciers, so that they line up with the tar bundles
        for chunk_size in [100, 1000]:
            n_chunks = workflow.count_rgi_chunks(rgidf, chunk_size=chunk_size)
            seen = []
            for i in range(n_chunks):
                sub = workflow.get_rgi_chunk(rgidf, i, chunk_size=chunk_size)
                # A chunk is exactly one block of ids
                for rid in sub.RGIId:
                    assert int(rid[-5:]) // chunk_size == i
                seen.extend(sub.RGIId)
            # Disjoint and complete
            assert sorted(seen) == sorted(rgidf.RGIId)
            # And nothing beyond the last one
            assert len(workflow.get_rgi_chunk(rgidf, n_chunks,
                                              chunk_size=chunk_size)) == 0

        # Some chunks are empty (the RGI ids have gaps) - this is normal
        n_chunks = workflow.count_rgi_chunks(rgidf, chunk_size=100)
        sizes = [len(workflow.get_rgi_chunk(rgidf, i, chunk_size=100))
                 for i in range(n_chunks)]
        assert 0 in sizes
        assert sum(sizes) == len(rgidf)

        # Lists of ids work as well as dataframes
        ids = list(rgidf.RGIId)
        assert (workflow.get_rgi_chunk(ids, 6, chunk_size=100) ==
                list(workflow.get_rgi_chunk(rgidf, 6, chunk_size=100).RGIId))

        # RGI7 ids are sliced the same way
        df7 = pd.DataFrame({'rgi_id': ['RGI2000-v7.0-G-13-01234',
                                       'RGI2000-v7.0-G-13-00001']})
        assert workflow.count_rgi_chunks(df7, chunk_size=1000) == 2
        assert list(workflow.get_rgi_chunk(df7, 1, chunk_size=1000).rgi_id) == \
            ['RGI2000-v7.0-G-13-01234']

        # Any chunk size works for the selection (the 100 / 1000 rule is
        # about the prepro tar files, and enforced by run_prepro_levels)
        n_chunks = workflow.count_rgi_chunks(rgidf, chunk_size=250)
        seen = []
        for i in range(n_chunks):
            seen.extend(workflow.get_rgi_chunk(rgidf, i, chunk_size=250).RGIId)
        assert sorted(seen) == sorted(rgidf.RGIId)
        for bad in [0, -10, 2.5]:
            with pytest.raises(InvalidParamsError):
                workflow.count_rgi_chunks(rgidf, chunk_size=bad)
        with pytest.raises(InvalidParamsError):
            workflow.get_rgi_chunk(rgidf, -1, chunk_size=100)

    def test_chunkable_stages(self):
        # A chunk job must not write region-wide summary files, or the chunks
        # would silently overwrite each other's: only the per-glacier stages
        # are allowed. These checks happen before anything is read.
        from oggm.cli.prepro_levels import run_prepro_levels

        common = {
            "rgi_version": "61",
            "rgi_reg": "11",
            "border": 20,
            "output_folder": self.testdir,
            "working_dir": self.testdir,
            "start_base_url": "http://foo",
            "temp_bias_file_path": "foo.csv",
        }

        for start, end in [('2', '3'), ('2', '4a'), ('2', '5'),
                           (None, '3a'), ('3a', '3'), ('3', '4'), ('4a', '5')]:
            with pytest.raises(InvalidParamsError, match='whole RGI region'):
                run_prepro_levels(start_level=start, max_level=end,
                                  chunk_idx=0, **common)

        # And the chunks have to line up with the tar bundles
        with pytest.raises(InvalidParamsError, match='100 or 1000'):
            run_prepro_levels(start_level='2', max_level='3a', chunk_idx=0,
                              chunk_size=250, **common)

    def test_half_level_addressing(self):
        # A half level is decomposed into an integer plus a flag so that the
        # existing `start_level <= n` logic keeps working, but the glacier
        # directories still have to be read from the level they were *stored*
        # under. Getting this wrong silently reads the wrong level.
        from oggm.cli.prepro_levels import _level_dir_name, _parse_start_level

        # '4a' holds the L4 directories, '3a' holds its own
        assert _level_dir_name('4a') == 'L4'
        assert _level_dir_name('3a') == 'L3a'
        assert _level_dir_name('3') == 'L3'

        # the logic integer is one below, and is NOT what to read from
        assert _parse_start_level('4a') == (3, False, True)
        assert _parse_start_level('3a') == (2, True, False)
        assert _level_dir_name('4a')[1:] == '4'
        assert _level_dir_name('3a')[1:] == '3a'

        # and the url builder has to take the half levels, not just ints
        for lev, end in [(3, '/L3/'), (4, '/L4/'),
                         ('3a', '/L3a/'), ('4a', '/L4a/')]:
            url = utils.get_prepro_base_url(base_url='http://foo',
                                            rgi_version='62', border=160,
                                            prepro_level=lev)
            assert url.endswith(end), (lev, url)

    def test_gdir_from_tar_rgi_ids(self):
        # gdir_from_tar used to fall back to `rgi_id = entity` when the row
        # had no RGIId, i.e. for every RGI7 dataframe, which then blew up in
        # os.path.join with a Series. --start-from-dir routes the prepro CLI
        # through here, so RGI7 chunked runs hit it immediately.
        from oggm.workflow import _rgi_id_of, gdir_from_tar

        rgi6 = pd.Series({'RGIId': 'RGI60-06.00123', 'Area': 1.0})
        rgi7 = pd.Series({'rgi_id': 'RGI2000-v7.0-G-06-00123', 'area_km2': 1.0})
        assert _rgi_id_of(rgi6) == 'RGI60-06.00123'
        assert _rgi_id_of(rgi7) == 'RGI2000-v7.0-G-06-00123'
        assert _rgi_id_of('RGI60-06.00123') == 'RGI60-06.00123'

        # and the id has to survive all the way into the bundle lookup: with
        # no tars on disk that is a FileNotFoundError naming the glacier, not
        # a TypeError from slicing a Series
        for entity, rid in [(rgi6, 'RGI60-06.00123'),
                            (rgi7, 'RGI2000-v7.0-G-06-00123')]:
            with pytest.raises(FileNotFoundError) as err:
                gdir_from_tar(entity, from_tar=str(self.testdir))
            assert rid in str(err.value)

    def test_rgi_chunks_table(self):

        from oggm.cli import prepro_chunks

        df = prepro_chunks.get_rgi_chunks_table()

        # All versions, all regions, both chunk sizes
        assert set(df.rgi_version) == set(prepro_chunks.RGI_VERSIONS)
        assert set(df.chunk_size) == set(prepro_chunks.CHUNK_SIZES)
        for v in prepro_chunks.RGI_VERSIONS:
            for cs in prepro_chunks.CHUNK_SIZES:
                sel = df.loc[(df.rgi_version == v) & (df.chunk_size == cs)]
                assert len(sel) == 19
        # A chunk can hold at most chunk_size glaciers
        assert np.all(df.n_chunks * df.chunk_size >= df.n_glaciers)
        assert np.all(df.n_chunks > 0)

        # The lookup CLI reads it
        assert prepro_chunks.run_prepro_chunks('13', chunk_size=1000) == int(
            df.loc[(df.rgi_version == '62') & (df.rgi_reg == '13') &
                   (df.chunk_size == 1000)].n_chunks.iloc[0])

    def test_addons_parse_args(self):

        from oggm.cli import prepro_addons

        kwargs = prepro_addons.parse_args(['--rgi-reg', '11',
                                           '--map-border', '80',
                                           '--products', 'all',
                                           '--start-base-url', 'http://foo'])
        assert kwargs['products'] == ['all']
        assert kwargs['rgi_reg'] == '11'
        assert kwargs['border'] == 80
        assert prepro_addons._check_products(['all']) == list(
            prepro_addons.ADDON_PRODUCTS)
        assert prepro_addons._check_products('glathida') == ['glathida']

        kwargs = prepro_addons.parse_args(['--rgi-reg', '1',
                                           '--map-border', '80',
                                           '--products', 'itslive',
                                           'iceboost'])
        assert kwargs['products'] == ['itslive', 'iceboost']

        with pytest.raises(SystemExit):
            prepro_addons.parse_args(['--rgi-reg', '1', '--map-border', '80',
                                      '--products', 'foo'])
        for bad in [None, [], ['foo']]:
            with pytest.raises(InvalidParamsError, match='products'):
                prepro_addons._check_products(bad)

    @pytest.mark.slow
    def test_addons_stage(self, tmpdir, monkeypatch):
        """Add-ons made from the L1 tree, applied to L1 and L2 and binned."""

        from oggm.cli import prepro_addons
        from oggm.cli.prepro_levels import run_prepro_levels

        @utils.entity_task(logging.getLogger(__name__),
                           writes=['gridded_data'])
        def fake_to_gdir(gdir):
            """A shop task writing a constant `fake_v`."""
            with utils.ncDataset(gdir.get_filepath('gridded_data'), 'a') as nc:
                v = nc.createVariable('fake_v', 'f4', ('y', 'x'), zlib=True,
                                      fill_value=np.nan)
                v[:] = 2.

        pts_rids = []  # the glaciers with point data, set below

        @utils.entity_task(logging.getLogger(__name__))
        def points_to_gdir(gdir):
            """A shop task writing a csv file, for a few glaciers only."""
            if gdir.rgi_id in pts_rids:
                pd.DataFrame({'thick': [10., 20.]}).to_csv(
                    os.path.join(gdir.dir, 'points.csv'))

        def compile_fake_statistics(gdirs, path=None):
            pd.DataFrame({'n': [len(gdirs)]}).to_csv(path)

        funcs = {'fake:task': fake_to_gdir, 'fake:stats': compile_fake_statistics,
                 'points:task': points_to_gdir}
        monkeypatch.setitem(prepro_addons.ADDON_PRODUCTS, 'fake', dict(
            task='fake:task', variables=['fake_v', 'fake_err'],
            statistics='fake:stats', source='test', preserve_totals=False))
        monkeypatch.setitem(prepro_addons.ADDON_PRODUCTS, 'points', dict(
            task='points:task', files=['points.csv'],
            statistics='fake:stats', source='test'))
        import_product = prepro_addons._import
        monkeypatch.setattr(prepro_addons, '_import',
                            lambda p: funcs.get(p) or import_product(p))

        inter, rgidf = _read_shp()
        odir = str(tmpdir.mkdir('my_levs'))
        adir = str(tmpdir.mkdir('my_addons'))
        topof = utils.get_demo_file('srtm_oetztal.tif')
        run_prepro_levels(rgi_version='61', rgi_reg='11', border=20,
                          output_folder=odir,
                          working_dir=str(tmpdir.mkdir('wd')),
                          is_test=True, rgi_file=rgidf, disable_mp=True,
                          intersects_file=inter, test_topofile=topof,
                          elev_bands=True, max_level=2,
                          temp_bias_file_path=TEMP_BIAS_FILE_W5E5_RGI6,
                          continue_on_error=False)
        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L2', 'summary',
                                      'glacier_statistics_11.csv'),
                         index_col=0)
        rids = sorted(df.index)
        rid = rids[0]
        entity = rgidf.loc[rgidf.RGIId == rid].iloc[0]
        pts_rids.append(rid)

        prepro_addons.run_prepro_addons(
            rgi_version='61', rgi_reg='11', border=20,
            products=['fake', 'points', 'iceboost'],
            output_folder=adir, working_dir=str(tmpdir.mkdir('wd_addons')),
            start_from_dir=odir, version='v0', is_test=True, rgi_file=rgidf,
            disable_mp=True, continue_on_error=False)

        tree = os.path.join(adir, 'fake', 'RGI61', 'b_020')
        df = pd.read_csv(os.path.join(tree, 'summary',
                                      'fake_statistics_11.csv'))
        assert df['n'].iloc[0] == 4
        assert glob.glob(os.path.join(tree, 'RGI60-11', 'RGI60-11.*.zip'))
        index = pd.read_csv(os.path.join(tree, 'index', 'RGI60-11.csv'),
                            keep_default_na=False)
        assert sorted(index.rgi_id) == rids
        assert (index.variables == 'fake_v').all()
        assert (index.files == '').all()

        # The point data: one glacier only
        ptree = os.path.join(adir, 'points', 'RGI61', 'b_020')
        index = pd.read_csv(os.path.join(ptree, 'index', 'RGI60-11.csv'),
                            keep_default_na=False)
        assert list(index.rgi_id) == [rid]
        assert index.files.iloc[0] == 'points.csv'
        assert index.variables.iloc[0] == ''

        def lev_tars(*levels, rgi_id=rid):
            # v2 levels: the member of the 100-glacier zip bundle
            bundle = f'{rgi_id[:8]}.{rgi_id[-5:-2]}'
            return [os.path.join(odir, 'RGI61', 'b_020', f'L{lev}',
                                 rgi_id[:8], bundle, rgi_id + '.zip')
                    for lev in levels]

        # The elevation band L2 ships no gridded data
        gdir = oggm.GlacierDirectory(entity, from_tar=lev_tars(1, 2))
        with open(os.path.join(gdir.dir, 'L2.manifest.json')) as f:
            files = json.load(f)['files']
        assert 'variables' not in files
        assert 'gridded_data.nc' not in files['updated']

        # Add-on on L2, binned
        workflow.apply_addons([gdir], addons='fake',
                              base_urls={'fake': os.path.join(adir, 'fake')})
        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            assert (ds.fake_v == 2).all()
            assert 'fake_err' not in ds  # not written by the task
        df = pd.read_csv(gdir.get_filepath('elevation_band_flowline'),
                         index_col=0)
        assert 'fake_v' in df
        with open(os.path.join(gdir.dir, 'fake.manifest.json')) as f:
            m = json.load(f)
        assert m['addon'] == {'variables': ['fake_v'], 'source': 'test',
                              'version': 'v0',
                              'preserve_totals': {'fake_v': False}}
        # a velocity-like product: binned values are not rescaled
        fp = gdir.get_filepath('elevation_band_flowline',
                               filesuffix='_fixed_dx')
        assert_allclose(pd.read_csv(fp, index_col=0)['fake_v'], 2.)

        # A real product, without statistics: IceBoost. The binned volume
        # is the IceBoost one (matched to the glacier mask)
        workflow.apply_addons([gdir], addons='iceboost',
                              base_urls={'iceboost': os.path.join(
                                  adir, 'iceboost')})
        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            ref_vol = ds.iceboost_ice_thickness.attrs['iceboost_volume_km3']
        df = pd.read_csv(gdir.get_filepath('elevation_band_flowline'),
                         index_col=0)
        vn = 'iceboost_ice_thickness'
        assert_allclose((df[vn] * df['area']).sum() * 1e-9, ref_vol,
                        rtol=1e-4)
        fdf = pd.read_csv(fp, index_col=0)
        assert_allclose((fdf[vn] * fdf['area_m2']).sum() * 1e-9, ref_vol,
                        rtol=1e-4)
        assert not os.path.exists(os.path.join(adir, 'iceboost', 'RGI61',
                                               'b_020', 'summary',
                                               'iceboost_statistics_11.csv'))

        # Add-on on L1: no flowline to bin onto
        gdir = oggm.GlacierDirectory(entity, from_tar=lev_tars(1))
        tasks.apply_addon(gdir, addon='fake',
                          base_url=os.path.join(adir, 'fake'))
        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            assert 'fake_v' in ds

        # The point data: a file, for the glaciers which have some
        workflow.apply_addons([gdir], addons='points',
                              base_urls={'points': os.path.join(adir,
                                                                'points')})
        df = pd.read_csv(os.path.join(gdir.dir, 'points.csv'), index_col=0)
        assert_allclose(df.thick, [10, 20])
        other = rgidf.loc[rgidf.RGIId == rids[1]].iloc[0]
        gdir = oggm.GlacierDirectory(other,
                                     from_tar=lev_tars(1, rgi_id=rids[1]))
        tasks.apply_addon(gdir, addon='points',
                          base_url=os.path.join(adir, 'points'))
        assert not os.path.exists(os.path.join(gdir.dir, 'points.csv'))
        assert not os.path.exists(os.path.join(gdir.dir,
                                               'points.manifest.json'))

    @pytest.mark.slow
    @pytest.mark.parametrize('mb_model_class', ['MonthlyTIModel',
                                                'SfcTypeTIModel'])
    def test_full_run_defaults(self, mb_model_class, tmpdir):

        from oggm.cli.prepro_levels import run_prepro_levels

        inter, rgidf = _read_shp()

        wdir = tmpdir.mkdir("wd")
        utils.mkdir(wdir, reset=True)
        odir = tmpdir.mkdir("my_levs")
        topof = utils.get_demo_file("srtm_oetztal.tif")
        np.random.seed(0)
        run_prepro_levels(rgi_version='61', rgi_reg='11', border=20,
                          output_folder=odir, working_dir=wdir, is_test=True,
                          rgi_file=rgidf, disable_mp=True,  # increase cov for now
                          intersects_file=inter,
                          test_topofile=topof,
                          elev_bands=True,
                          mb_model_class=mb_model_class,
                          inversion_volume_dataset='consensus',
                          temp_bias_file_path=TEMP_BIAS_FILE_W5E5_RGI6,
                          continue_on_error=False,
                          override_params={}
                          )

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L3', 'summary',
                                      'climate_statistics_11.csv'))
        assert '1980-2010_avg_prcp' in df
        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L1', 'summary',
                                      'glacier_statistics_11.csv'))
        assert 'glacier_type' in df

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L1', 'summary',
                                      'glacier_statistics_11.csv'))
        assert 'dem_source' in df

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L2', 'summary',
                                      'glacier_statistics_11.csv'))
        assert 'main_flowline_length' in df

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L3', 'summary',
                                      'glacier_statistics_11.csv'), index_col=0)
        assert 'inv_volume_km3' in df
        assert 'melt_f' in df
        assert 'flowline_min_elev' in df
        assert df['inv_volume_km3'].sum() > 0

        dfm = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L3', 'summary',
                                       'fixed_geometry_mass_balance_11.csv'),
                          index_col=0)
        dfm = dfm.dropna(axis=0, how='all').dropna(axis=1, how='all')

        odf = pd.DataFrame(dfm.loc[2000:2019].mean(), columns=['SMB'])
        odf['AREA'] = df.rgi_area_km2
        smb_oggm = np.average(odf['SMB'], weights=odf['AREA'])

        dfh = pd.read_csv(utils.file_downloader(GEODETIC_MB_REGIONAL_AVG))
        dfh = dfh.loc[dfh.period == '2000-01-01_2020-01-01'].set_index('reg')
        smb_ref = dfh.loc[11, 'dmdtda'] * 1000
        np.testing.assert_allclose(smb_oggm, smb_ref, atol=200)  # Whole Alps

        odf = pd.DataFrame(dfm.loc[2000:2019].mean(), columns=['SMB'])
        ref_mb = utils.get_geodetic_mb_dataframe(rgi_version='62').loc[odf.index]
        ref_mb = ref_mb.loc[ref_mb['period'] == '2000-01-01_2020-01-01']['dmdtda']
        odf['ref'] = ref_mb * 1000  # kg m-2 yr-1
        np.testing.assert_allclose(odf['SMB'], odf['ref'])

        assert os.path.isfile(os.path.join(odir, 'RGI61', 'b_020',
                                           'package_versions.txt'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L1'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L2'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L3'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L4'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L5'))

        # See if we can start from all levs
        from oggm import tasks
        from oggm.core.flowline import FlowlineModel, FileModel
        cfg.PARAMS['continue_on_error'] = False
        rid = df.index[0]
        entity = rgidf.loc[rgidf.RGIId == rid].iloc[0]

        # L1 is the root and the levels above are deltas: layering the
        # level tars up to N reproduces a full L{N} dir
        def _lev_tars(*levels):
            return [
                os.path.join(
                    odir,
                    "RGI61",
                    "b_020",
                    f"L{lev}",
                    rid[:8],
                    f"{rid[:-6]}.{rid[-5:-2]}",  # zip bundle
                    rid + ".zip",
                )
                for lev in levels
            ]

        # L1
        tarf = _lev_tars(1)
        assert not os.path.isfile(tarf[-1])
        gdir = oggm.GlacierDirectory(entity, from_tar=tarf)
        # each level has the build parameters recorded up to this level
        recorded = gdir.read_yml('settings')
        assert recorded['border'] == 20
        assert recorded['build_params_first_read_by']['border'] == \
            'define_glacier_region'
        for k in ['elevation_band_flowline_binsize', 'temp_melt',
                  'trapezoid_lambdas']:
            assert k not in recorded
        tasks.glacier_masks(gdir)
        with pytest.raises(FileNotFoundError):
            tasks.init_present_time_glacier(gdir)

        # L2
        gdir = oggm.GlacierDirectory(entity, from_tar=_lev_tars(1, 2))
        recorded = gdir.read_yml('settings')
        for k in ['border', 'elevation_band_flowline_binsize']:
            assert recorded[k] == cfg.PARAMS[k]
        for k in ['temp_melt', 'trapezoid_lambdas']:
            assert k not in recorded
        assert gdir.has_file('inversion_flowlines')
        with pytest.raises(FileNotFoundError):
            tasks.init_present_time_glacier(gdir)

        # L3
        gdir = oggm.GlacierDirectory(entity, from_tar=_lev_tars(1, 2, 3))
        recorded = gdir.read_yml('settings')
        for k in ['border', 'elevation_band_flowline_binsize', 'temp_melt',
                  'baseline_climate', 'trapezoid_lambdas',
                  'downstream_line_shape']:
            assert recorded[k] == cfg.PARAMS[k], k
        # and other values raise
        cfg.PARAMS['trapezoid_lambdas'] = 4
        with pytest.raises(InvalidWorkflowError,
                           match='built with trapezoid_lambdas'):
            tasks.init_present_time_glacier(gdir)
        cfg.PARAMS['trapezoid_lambdas'] = recorded['trapezoid_lambdas']
        model = tasks.run_random_climate(gdir, nyears=10, y0=1985)
        assert isinstance(model, FlowlineModel)

        # L4
        gdir = oggm.GlacierDirectory(entity, from_tar=_lev_tars(1, 2, 3, 4))
        model = tasks.run_random_climate(gdir, nyears=10, y0=1985)
        assert isinstance(model, FlowlineModel)
        with xr.open_dataset(gdir.get_filepath('model_diagnostics')) as ds:
            # cannot be the same after tuning
            assert ds.glen_a != cfg.PARAMS['glen_a']

        # Layered dir documents its levels, L4 delta only ships what L4 produced
        with open(os.path.join(gdir.dir, "L4.manifest.json")) as f:
            m4 = json.load(f)
        with open(os.path.join(gdir.dir, "L3.manifest.json")) as f:
            m3 = json.load(f)
        assert m4["kind"] == "delta"
        assert m4["label"] == "L4"
        # Whole-region run: the parent sits in the same tree
        assert m4["parent"] == {"base_url": None, "label": "L3", "id": m3["id"]}
        assert not any("gridded_data" in fn for fn in m4["files"]["added"])
        for lev in range(1, 4):
            assert os.path.isfile(
                os.path.join(gdir.dir, f"L{lev}.manifest.json")
            )

        # The grids are made at L1, so the elevation band L2 delta does
        # not ship gridded_data.nc again
        with open(os.path.join(gdir.dir, "L1.manifest.json")) as f:
            m1 = json.load(f)
        with open(os.path.join(gdir.dir, "L2.manifest.json")) as f:
            m2 = json.load(f)
        assert 'gridded_data.nc' in m1["files"]["added"]
        assert 'gridded_data.nc' not in m2["files"]["added"]
        assert 'gridded_data.nc' not in m2["files"]["updated"]

        # L5 is standalone: a single tar suffices
        tarf = _lev_tars(5)[0]
        assert not os.path.isfile(tarf)
        gdir = oggm.GlacierDirectory(entity, from_tar=tarf)
        with open(os.path.join(gdir.dir, "L5.manifest.json")) as f:
            assert json.load(f)["kind"] == "standalone"
        model = FileModel(gdir.get_filepath('model_geometry',
                                            filesuffix='_historical'))
        assert model.y0 == 1979
        assert model.last_yr == 2020

        assert gdir.has_file('model_geometry', filesuffix='_historical')
        with pytest.raises(FileNotFoundError):
            # We can't create this because the glacier dir is mini
            tasks.init_present_time_glacier(gdir)

        # Statistics
        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L5', 'summary',
                                      'glacier_statistics_11.csv'))
        assert np.all(df['baseline_climate_source'] == 'GSWP3_W5E5')
        assert np.all(df['reference_mb'] < 0)
        assert np.all(df['reference_mb_err'] > 0)
        # this is from ref file
        assert np.all(df['temp_bias'] > 0)
        np.testing.assert_allclose(df['temp_bias'], df['temp_bias'].iloc[0])
        # Not far from default
        np.testing.assert_allclose(df['melt_f'], 5, atol=2)

        # Extended file
        fp = os.path.join(odir, 'RGI61', 'b_020', 'L5', 'summary',
                          'historical_run_output_extended_11.nc')
        with xr.open_dataset(fp) as ods:
            ref = ods.volume
            new = ods.volume_fixed_geom
            # SfcTypeTIModel's snow tracking makes the fixed-geometry
            # approximation less accurate than for MonthlyTIModel (and the
            # glaciers are thinner, since the firn is part of the volume)
            rtol = 0.05 if mb_model_class == 'MonthlyTIModel' else 0.2
            np.testing.assert_allclose(new.isel(time=-1),
                                       ref.isel(time=-1),
                                       rtol=rtol)

            for vn in ['calving', 'volume_bsl', 'volume_bwl']:
                np.testing.assert_allclose(ods[vn].sel(time=1990), 0)

    @pytest.mark.slow
    def test_full_run_chunked(self, monkeypatch):
        # The point of chunking: running the four stages of a chunked run
        # has to give exactly what a single whole-region run gives.

        from oggm.cli.prepro_levels import run_prepro_levels

        inter, rgidf = _read_shp()
        topof = utils.get_demo_file('srtm_oetztal.tif')

        # Four glaciers spread over two id blocks: enough to have real chunks
        # (and an empty one below them), few enough to keep this at the same
        # cost as the other full-run tests. Hef (00897) is in there so the
        # inversion has something well behaved to calibrate on.
        test_ids = ['RGI60-11.00887', 'RGI60-11.00897',   # block 008
                    'RGI60-11.00929', 'RGI60-11.00945']   # block 009
        rgidf = rgidf.loc[rgidf.RGIId.isin(test_ids)]
        assert len(rgidf) == 4

        chunk_size = 100
        n_chunks = workflow.count_rgi_chunks(rgidf, chunk_size=chunk_size)
        # Only run the blocks which hold glaciers: the empty ones below them
        # would just be no-op prepro calls, and the empty-chunk behaviour is
        # asserted explicitly further down.
        chunks = [i for i in range(n_chunks)
                  if len(workflow.get_rgi_chunk(rgidf, i,
                                                chunk_size=chunk_size))]
        # two chunks is the minimum that actually splits and rejoins
        assert chunks == [8, 9]

        common = {
            "rgi_version": "61",
            "rgi_reg": "11",
            "border": 20,
            "rgi_file": rgidf,
            "intersects_file": inter,
            "test_topofile": topof,
            "disable_mp": True,
            "elev_bands": True,
            "inversion_volume_dataset": "consensus",
            "temp_bias_file_path": TEMP_BIAS_FILE_W5E5_RGI6,
            "continue_on_error": False,
            "override_params": {},
        }

        def wd(name):
            out = os.path.join(self.testdir, name)
            utils.mkdir(out)
            return out

        # The reference: one job for the whole region, as before
        ref_dir = os.path.join(self.testdir, 'ref_out')
        np.random.seed(0)
        run_prepro_levels(output_folder=ref_dir, working_dir=wd('ref_wd'),
                          max_level='5', **common)

        # And now the four stages. L2 comes from the reference run here; on a
        # cluster it comes from the published L2 base url.
        out_dir = os.path.join(self.testdir, 'chunked_out')

        # L1 and L2 aren't in out_dir, so must come from the base url
        # served by ref_dir.
        base_url = 'https://fake.oggm/chunked/'
        real_downloader = _downloads.file_downloader

        def fake_downloader(www_path, **kwargs):
            if not www_path.startswith(base_url):
                return real_downloader(www_path, **kwargs)
            local = os.path.join(ref_dir, www_path[len(base_url) :])
            return local if os.path.isfile(local) else None

        monkeypatch.setattr(_downloads, 'file_downloader', fake_downloader)
        monkeypatch.setattr(_downloads, '_prepro_bundle_format', {})
        # The fake urls exist, for the check before fetching a prepro level
        real_url_exists = utils.url_exists
        monkeypatch.setattr(utils, 'url_exists', lambda url: (
            url.startswith('https://fake.oggm/') or real_url_exists(url)))
        scratch = os.path.join(self.testdir, 'scratch')

        # 1 - the chunkable part of L3
        for i in chunks:
            run_prepro_levels(output_folder=scratch,
                              working_dir=wd(f'wd_s1_{i}'),
                              start_level='2', start_base_url=base_url,
                              max_level='3a',
                              chunk_idx=i, chunk_size=chunk_size, **common)

        # 2 - Glen A and the L3 summaries, whole region
        run_prepro_levels(output_folder=out_dir, working_dir=wd('wd_s2'),
                          start_level='3a', start_from_dir=scratch,
                          max_level='3', **common)

        # 3 - the runs
        for i in chunks:
            run_prepro_levels(output_folder=out_dir,
                              working_dir=wd(f'wd_s3_{i}'),
                              start_level='3', start_from_dir=out_dir,
                              start_base_url=base_url, max_level='4a',
                              chunk_idx=i, chunk_size=chunk_size, **common)

        # 4 - the L4 summaries and L5, whole region
        run_prepro_levels(output_folder=out_dir, working_dir=wd('wd_s4'),
                          start_level='4a', start_from_dir=out_dir,
                          start_base_url=base_url, max_level='5',
                          **common)

        def summary(root, lev, name):
            return os.path.join(root, 'RGI61', 'b_020', lev, 'summary', name)

        for lev, name in [('L3', 'glacier_statistics_11.csv'),
                          ('L3', 'climate_statistics_11.csv'),
                          ('L3', 'fixed_geometry_mass_balance_11.csv'),
                          ('L4', 'glacier_statistics_11.csv'),
                          ('L5', 'glacier_statistics_11.csv')]:
            ref = pd.read_csv(summary(ref_dir, lev, name), index_col=0)
            new = pd.read_csv(summary(out_dir, lev, name), index_col=0)
            pd.testing.assert_frame_equal(ref.sort_index(), new.sort_index())

        for lev, name in [('L4', 'historical_run_output_11.nc'),
                          ('L4', 'historical_run_output_extended_11.nc'),
                          ('L5', 'historical_run_output_11.nc')]:
            with xr.open_dataset(summary(ref_dir, lev, name)) as ref, \
                    xr.open_dataset(summary(out_dir, lev, name)) as new:
                ref = ref.sortby('rgi_id')
                new = new.sortby('rgi_id')
                assert_array_equal(ref.rgi_id, new.rgi_id)
                assert_allclose(ref.volume, new.volume)

        # The bundles of the chunks add up to what one job would write
        for lev in ['L3', 'L4', 'L5']:
            ref = sorted(os.listdir(os.path.join(ref_dir, 'RGI61', 'b_020',
                                                 lev, 'RGI60-11')))
            new = sorted(os.listdir(os.path.join(out_dir, 'RGI61', 'b_020',
                                                 lev, 'RGI60-11')))
            assert ref == new
            assert len(new) > 1

        # Both runs write the same deltas
        def manifest(root, lev, rgi_id):
            bundle = glob.glob(
                os.path.join(
                    root, 'RGI61', 'b_020', f'L{lev}', 'RGI60-11', '*.zip'
                )
            )
            for tar_base in bundle:
                m = workflow._peek_level_manifest(tar_base, rgi_id, f'L{lev}')
                if m is not None:
                    return m
            raise AssertionError(f'No L{lev} manifest for {rgi_id} in {root}')

        for lev in [3, 4]:
            for rgi_id in test_ids:
                ref = manifest(ref_dir, lev, rgi_id)
                new = manifest(out_dir, lev, rgi_id)
                assert ref['kind'] == new['kind'] == 'delta'
                # The ids differ (log files). The links point to the same
                # labels, but the chunked L3 sits on the published L2
                assert ref['parent']['label'] == new['parent']['label']
                assert ref['parent']['label'] == f'L{lev - 1}'
                assert ref['parent']['base_url'] is None
                assert new['parent']['base_url'] == (
                    base_url if lev == 3 else None), (lev, rgi_id)
                for key in ['added', 'updated', 'removed']:
                    assert sorted(ref['files'][key]) == sorted(
                        new['files'][key]
                    ), (lev, rgi_id, key)

        # An empty chunk is a normal thing (the RGI ids have gaps) and has
        # to return quietly: on a cluster it is one task of an array job, and
        # an error would take the dependent jobs down with it.
        empty = [i for i in range(n_chunks) if i not in chunks][0]
        run_prepro_levels(output_folder=os.path.join(self.testdir, 'empty'),
                          working_dir=wd('wd_empty'),
                          start_level='3', start_from_dir=out_dir,
                          max_level='4a',
                          chunk_idx=empty, chunk_size=chunk_size, **common)
        assert not os.path.exists(os.path.join(self.testdir, 'empty', 'RGI61',
                                               'b_020', 'L4'))

        # The whole-region stage wrote down which Glen A it converged to
        with open(summary(out_dir, 'L3',
                          'inversion_glen_a_11.json')) as f:
            glen_a = json.load(f)
        assert glen_a['rgi_reg'] == '11'
        assert glen_a['ref_table'] == 'consensus'
        assert glen_a['n_glaciers'] == len(rgidf)
        assert glen_a['glen_a_factor'] > 0
        np.testing.assert_allclose(glen_a['glen_a'],
                                   glen_a['glen_a_factor'] *
                                   cfg.PARAMS['inversion_glen_a_default'])

        # Given back, it reproduces the inversion without calibrating again
        redo_dir = os.path.join(self.testdir, 'redo_out')
        run_prepro_levels(output_folder=redo_dir, working_dir=wd('wd_redo'),
                          start_level='3a', start_from_dir=scratch,
                          max_level='3',
                          glen_a_factor=glen_a['glen_a_factor'],
                          inversion_fs=glen_a['fs'], **common)
        ref = pd.read_csv(summary(ref_dir, 'L3', 'glacier_statistics_11.csv'),
                          index_col=0).sort_index()
        new = pd.read_csv(summary(redo_dir, 'L3', 'glacier_statistics_11.csv'),
                          index_col=0).sort_index()
        assert_allclose(ref['inv_volume_km3'], new['inv_volume_km3'])

        # The same stages as the cluster script runs them: each job writes
        # to its own output folder, which is then copied into one shared
        # tree, and every stage after the first also gets the L2 url.
        shared = os.path.join(self.testdir, 'shared_out')

        def job(name, **kwargs):
            job_out = os.path.join(self.testdir, name)
            run_prepro_levels(output_folder=job_out, working_dir=wd(f'wd_{name}'),
                              start_base_url=base_url, **kwargs, **common)
            shutil.copytree(job_out, shared, dirs_exist_ok=True)

        job('job_s2', start_level='3a', start_from_dir=scratch, max_level='3')
        for i in chunks:
            job(f'job_s3_{i}', start_level='3', start_from_dir=shared,
                max_level='4a', chunk_idx=i, chunk_size=chunk_size)
        job('job_s4', start_level='4a', start_from_dir=shared, max_level='5')

        # Both trees, once published, load like any prepro url: L3 and L4
        # find L2 at the L1-L2 url, and L5 is standalone
        for name, tree in [('docs', out_dir), ('script', shared)]:
            tree_url = 'https://fake.oggm/experiment/'

            def tree_downloader(www_path, **kwargs):
                if not www_path.startswith(tree_url):
                    return fake_downloader(www_path, **kwargs)
                local = os.path.join(tree, www_path[len(tree_url):])
                return local if os.path.isfile(local) else None

            monkeypatch.setattr(_downloads, 'file_downloader', tree_downloader)
            for lev in [3, 4, 5]:
                monkeypatch.setattr(_downloads, '_prepro_bundle_format', {})
                cfg.PATHS['working_dir'] = wd(f'wd_user_{name}_{lev}')
                gdirs = workflow.init_glacier_directories(
                    test_ids, from_prepro_level=lev, prepro_border=20,
                    prepro_rgi_version='61', prepro_base_url=tree_url)
                assert len(gdirs) == len(test_ids)
                for gdir in gdirs:
                    if lev < 5:
                        assert gdir.has_file('climate_historical')
                        assert gdir.has_file('inversion_flowlines')
                    if lev > 3:
                        assert gdir.has_file('model_geometry',
                                             filesuffix='_historical')

    @pytest.mark.slow
    def test_distributed_thickness_and_geotiff_export(self, tmpdir):

        from oggm.cli.prepro_levels import run_prepro_levels
        import rioxarray as rioxr

        inter, rgidf = _read_shp()

        wdir = tmpdir.mkdir("wd")
        odir = tmpdir.mkdir("my_levs")
        topof = utils.get_demo_file('srtm_oetztal.tif')
        np.random.seed(0)

        # Test with distributed thickness enabled and geotiff export
        run_prepro_levels(rgi_version='61', rgi_reg='11', border=20,
                          output_folder=odir, working_dir=wdir, is_test=True,
                          rgi_file=rgidf, disable_mp=True,
                          intersects_file=inter,
                          test_topofile=topof,
                          elev_bands=True,
                          max_level=3,
                          inversion_volume_dataset='consensus',
                          temp_bias_file_path=TEMP_BIAS_FILE_W5E5_RGI6,
                          add_distributed_thickness=True,
                          add_export_thickness_geotiff=True,
                          continue_on_error=False,
                          override_params={}
                          )

        # Check that GeoTIFF files were created
        thickness_dir = os.path.join(odir, 'RGI61', 'b_020', 'L3', 'summary',
                                     'distributed_thickness')
        assert os.path.isdir(thickness_dir)

        # Check that files are organized in subfolders by RGI ID pattern
        # Get first RGI ID to check structure
        rid = rgidf.iloc[0].RGIId
        # Files should be in thickness_dir/RGI61-11/RGI61-11.00/ for RGI6
        # Note: base_dir_to_tar will tar the RGI61-11.00 subdirectories
        subfolder_path = os.path.join(thickness_dir, rid[:8], rid[:11])
        subfolder_tar = subfolder_path + '.tar'

        # Either the directory or the tar should exist
        assert os.path.isdir(subfolder_path) or os.path.isfile(subfolder_tar)

        # If it's a tar file, we need to extract it first to check the contents
        if os.path.isfile(subfolder_tar) and not os.path.isdir(subfolder_path):
            import tarfile
            with tarfile.open(subfolder_tar, 'r') as tar:
                tar.extractall(path=os.path.dirname(subfolder_path))

        # Check that at least one GeoTIFF file exists in the subfolder
        geotiff_files = [f for f in os.listdir(subfolder_path) if f.endswith('.tif')]
        assert len(geotiff_files) > 0

        # Verify the GeoTIFF file has correct naming pattern (RGI_ID_distributed_thickness.tif)
        for fname in geotiff_files:
            assert fname.endswith('_distributed_thickness.tif')
            assert fname.startswith('RGI')

        # Check that we can read one of the GeoTIFF files and it has data
        gtiff_path = os.path.join(subfolder_path, geotiff_files[0])
        gtiff_ds = rioxr.open_rasterio(gtiff_path)
        assert gtiff_ds.isel(band=0).sum() > 0

    @pytest.mark.slow
    def test_store_hydro_output(self):

        from oggm.cli.prepro_levels import run_prepro_levels

        inter, rgidf = _read_shp()

        wdir = os.path.join(self.testdir, 'wd')
        utils.mkdir(wdir)
        odir = os.path.join(self.testdir, 'my_levs')
        topof = utils.get_demo_file('srtm_oetztal.tif')
        np.random.seed(0)

        run_prepro_levels(rgi_version='61', rgi_reg='11', border=20,
                          output_folder=odir, working_dir=wdir, is_test=True,
                          rgi_file=rgidf, disable_mp=True,
                          intersects_file=inter,
                          test_topofile=topof,
                          elev_bands=True,
                          max_level=4,
                          inversion_volume_dataset='consensus',
                          temp_bias_file_path=TEMP_BIAS_FILE_W5E5_RGI6,
                          store_hydro_output=True,
                          store_monthly_hydro=True,
                          ref_area_yr=2000,
                          continue_on_error=False,
                          override_params={}
                          )

        opath = os.path.join(odir, 'RGI61', 'b_020', 'L4', 'summary',
                             'historical_run_output_11.nc')
        with xr.open_dataset(opath) as ds:
            assert 'melt_on_glacier' in ds
            assert 'liq_prcp_off_glacier' in ds
            assert 'melt_on_glacier_monthly' in ds
            assert 'month_2d' in ds.coords
            assert np.all(np.isfinite(ds['on_area'].sel(time=2000)))
            # The temperature diagnostics come with the hydro output
            assert 'temp_ref_area' in ds
            assert 'temp_on_glacier_monthly' in ds
            assert ds['temp_ref_area'].attrs['unit'] == 'degC'
            assert np.all(np.isfinite(ds['temp_ref_area'].sel(time=2000)))

    @pytest.mark.slow
    def test_full_run_cru_centerlines(self, tmpdir):

        from oggm.cli.prepro_levels import run_prepro_levels

        inter, rgidf = _read_shp()

        wdir = tmpdir.mkdir("wd")
        odir = tmpdir.mkdir("my_levs")
        topof = utils.get_demo_file("srtm_oetztal.tif")
        np.random.seed(0)
        ref_mb_period = '2000-01-01_2010-01-01'
        run_prepro_levels(rgi_version='61', rgi_reg='11', border=20,
                          output_folder=odir, working_dir=wdir, is_test=True,
                          rgi_file=rgidf,
                          mb_calibration_strategy='melt_temp',
                          intersects_file=inter,
                          test_topofile=topof,
                          disable_mp=False,
                          centerlines=True,
                          inversion_volume_dataset='consensus',
                          continue_on_error=False,
                          override_params={'geodetic_mb_period': ref_mb_period,
                                           'baseline_climate': 'CRU',
                                           'prcp_fac_default': 2.5,
                                           'use_mp_spawn': True,
                                           }
                          )

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L3', 'summary',
                                      'climate_statistics_11.csv'))
        assert '1980-2010_avg_prcp' in df
        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L1', 'summary',
                                      'glacier_statistics_11.csv'))
        assert 'glacier_type' in df

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L1', 'summary',
                                      'glacier_statistics_11.csv'))
        assert 'dem_source' in df

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L2', 'summary',
                                      'glacier_statistics_11.csv'))
        assert 'main_flowline_length' in df
        assert os.path.isfile(os.path.join(odir, 'RGI61', 'b_020', 'L2',
                                           'summary', 'centerlines_11.tar.gz'))
        assert os.path.isfile(os.path.join(odir, 'RGI61', 'b_020', 'L2',
                                           'summary', 'centerlines_smoothed_11.tar.gz'))
        assert os.path.isfile(os.path.join(odir, 'RGI61', 'b_020', 'L2',
                                           'summary', 'widths_11.tar.gz'))

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L3', 'summary',
                                      'glacier_statistics_11.csv'), index_col=0)
        assert 'inv_volume_km3' in df
        assert 'melt_f' in df
        assert 'flowline_min_elev' in df
        assert 'n_centerlines' in df
        assert df['inv_volume_km3'].sum() > 0

        dfm = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L3', 'summary',
                                       'fixed_geometry_mass_balance_11.csv'),
                          index_col=0)
        dfm = dfm.dropna(axis=0, how='all').dropna(axis=1, how='all')

        odf = pd.DataFrame(dfm.loc[2000:2019].mean(), columns=['SMB'])
        odf['AREA'] = df.rgi_area_km2
        smb_oggm = np.average(odf['SMB'], weights=odf['AREA'])

        dfh = pd.read_csv(utils.file_downloader(GEODETIC_MB_REGIONAL_AVG))
        dfh = dfh.loc[dfh.period == '2000-01-01_2020-01-01'].set_index('reg')
        smb_ref = dfh.loc[11, 'dmdtda'] * 1000
        np.testing.assert_allclose(smb_oggm, smb_ref, atol=150)  # Whole Alps

        odf = pd.DataFrame(dfm.loc[2000:2009].mean(), columns=['SMB'])
        ref_mb = utils.get_geodetic_mb_dataframe(rgi_version='62').loc[odf.index]
        ref_mb = ref_mb.loc[ref_mb['period'] == ref_mb_period]['dmdtda']
        odf['ref'] = ref_mb * 1000  # kg m-2 yr-1
        np.testing.assert_allclose(odf['SMB'], odf['ref'])

        assert os.path.isfile(os.path.join(odir, 'RGI61', 'b_020',
                                           'package_versions.txt'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L1'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L2'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L3'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L4'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L5'))

        # See if we can start from all levs
        from oggm import tasks
        from oggm.core.flowline import FlowlineModel, FileModel
        cfg.PARAMS['continue_on_error'] = False
        rid = df.index[0]
        entity = rgidf.loc[rgidf.RGIId == rid].iloc[0]

        # L1 is the root and the levels above are deltas: layering the
        # level tars up to N reproduces a full L{N} dir
        def _lev_tars(*levels):
            return [
                os.path.join(
                    odir,
                    "RGI61",
                    "b_020",
                    f"L{lev}",
                    rid[:8],
                    f"{rid[:-6]}.{rid[-5:-2]}",  # zip bundle
                    rid + ".zip",
                )
                for lev in levels
            ]

        # L1
        tarf = _lev_tars(1)
        assert not os.path.isfile(tarf[-1])
        gdir = oggm.GlacierDirectory(entity, from_tar=tarf)
        tasks.glacier_masks(gdir)
        with pytest.raises(FileNotFoundError):
            tasks.init_present_time_glacier(gdir)

        # L2
        gdir = oggm.GlacierDirectory(entity, from_tar=_lev_tars(1, 2))
        assert gdir.has_file('inversion_flowlines')
        with pytest.raises(FileNotFoundError):
            tasks.init_present_time_glacier(gdir)

        # L3
        gdir = oggm.GlacierDirectory(entity, from_tar=_lev_tars(1, 2, 3))
        model = tasks.run_random_climate(gdir, nyears=10, y0=1985)
        assert isinstance(model, FlowlineModel)

        # L4
        gdir = oggm.GlacierDirectory(entity, from_tar=_lev_tars(1, 2, 3, 4))
        model = tasks.run_random_climate(gdir, nyears=10, y0=1985)
        assert isinstance(model, FlowlineModel)
        with xr.open_dataset(gdir.get_filepath('model_diagnostics')) as ds:
            # cannot be the same after tuning
            assert ds.glen_a != cfg.PARAMS['glen_a']

        # Layered dir documents its levels, L4 delta only ships what L4 produced
        with open(os.path.join(gdir.dir, "L4.manifest.json")) as f:
            m4 = json.load(f)
        with open(os.path.join(gdir.dir, "L3.manifest.json")) as f:
            m3 = json.load(f)
        assert m4["kind"] == "delta"
        assert m4["label"] == "L4"
        # Whole-region run with parent in the same tree
        assert m4["parent"] == {"base_url": None, "label": "L3", "id": m3["id"]}
        assert not any("gridded_data" in fn for fn in m4["files"]["added"])
        for lev in range(1, 4):
            assert os.path.isfile(
                os.path.join(gdir.dir, f"L{lev}.manifest.json")
            )

        # The grids are made at L1, but the centerline masks replace the
        # elevation band ones: the L2 delta ships them, not the whole file
        with open(os.path.join(gdir.dir, "L1.manifest.json")) as f:
            m1 = json.load(f)
        with open(os.path.join(gdir.dir, "L2.manifest.json")) as f:
            m2 = json.load(f)
        assert 'gridded_data.nc' in m1["files"]["added"]
        assert 'gridded_data.nc' not in m2["files"]["updated"]
        sec = m2["files"]["variables"]["gridded_data.nc"]
        assert 'glacier_mask' in sec["updated"]
        assert 'topo' not in sec["updated"]
        assert m1["grid_id"] == m2["grid_id"]

        # L5 is standalone: a single tar suffices
        tarf = _lev_tars(5)[0]
        assert not os.path.isfile(tarf)
        gdir = oggm.GlacierDirectory(entity, from_tar=tarf)
        with open(os.path.join(gdir.dir, "L5.manifest.json")) as f:
            assert json.load(f)["kind"] == "standalone"
        model = FileModel(gdir.get_filepath('model_geometry',
                                            filesuffix='_historical'))
        assert model.y0 == 1979
        assert model.last_yr == 2015
        with pytest.raises(FileNotFoundError):
            # We can't create this because the glacier dir is mini
            tasks.init_present_time_glacier(gdir)

        # Extended file
        fp = os.path.join(odir, 'RGI61', 'b_020', 'L5', 'summary',
                          'historical_run_output_extended_11.nc')
        with xr.open_dataset(fp) as ods:
            ref = ods.volume
            new = ods.volume_fixed_geom
            np.testing.assert_allclose(new.isel(time=-1),
                                       ref.isel(time=-1),
                                       rtol=0.05)

            for vn in ['calving', 'volume_bsl', 'volume_bwl']:
                np.testing.assert_allclose(ods[vn].sel(time=1990), 0)

    @pytest.mark.slow
    @pytest.mark.parametrize('mb_model_class', ['MonthlyTIModel',
                                                'SfcTypeTIModel'])
    def test_elev_bands_and_spinup_run_with_different_evolution_models(
            self, mb_model_class, tmpdir):

        from oggm.cli.prepro_levels import run_prepro_levels

        for evolution_model, downstream_line_shape in [('FluxBased', 'parabola'),
                                                       ('SemiImplicit', 'trapezoidal')]:

            # Read in the RGI file
            inter, rgidf = _read_shp()

            wdir = tmpdir.mkdir(f"wd_{evolution_model}")
            odir = tmpdir.mkdir(f"my_levs_{evolution_model}")
            topof = utils.get_demo_file("srtm_oetztal.tif")
            np.random.seed(0)
            border = 80
            bstr = 'b_080'

            # change the reference geodetic mb period, because the climate data of
            # the test glaciers only go up to 2015
            ref_mb_period = '2000-01-01_2010-01-01'
            run_prepro_levels(rgi_version='61', rgi_reg='11', border=border,
                              output_folder=odir, working_dir=wdir, is_test=True,
                              test_ids=['RGI60-11.00929'],
                              dynamic_spinup='area/dmdtda', rgi_file=rgidf,
                              intersects_file=inter,
                              inversion_volume_dataset='consensus',
                              store_fl_diagnostics=True,
                              continue_on_error=False,
                              mb_model_class=mb_model_class,
                              mb_calibration_strategy='melt_temp',
                              test_topofile=topof, elev_bands=True,
                              override_params={'geodetic_mb_period': ref_mb_period,
                                               'baseline_climate': 'CRU',
                                               'evolution_model': evolution_model,
                                               'downstream_line_shape': downstream_line_shape,
                                               'prcp_fac_default': 2.5,
                                               'use_mp_spawn': True,
                                               })

            df = pd.read_csv(os.path.join(odir, 'RGI61', bstr, 'L1', 'summary',
                                          'glacier_statistics_11.csv'))
            assert 'glacier_type' in df

            df = pd.read_csv(os.path.join(odir, 'RGI61', bstr, 'L1', 'summary',
                                          'glacier_statistics_11.csv'))
            assert 'dem_source' in df

            df = pd.read_csv(os.path.join(odir, 'RGI61', bstr, 'L2', 'summary',
                                          'glacier_statistics_11.csv'))
            assert 'main_flowline_length' in df

            df = pd.read_csv(os.path.join(odir, 'RGI61', bstr, 'L3', 'summary',
                                          'glacier_statistics_11.csv'))
            assert 'inv_volume_km3' in df
            df = pd.read_csv(os.path.join(odir, 'RGI61', bstr, 'L3', 'summary',
                                          'climate_statistics_11.csv'))
            assert '1980-2010_avg_prcp' in df

            assert os.path.isfile(os.path.join(odir, 'RGI61', bstr,
                                               'package_versions.txt'))
            assert os.path.isdir(os.path.join(odir, 'RGI61', bstr, 'L1'))
            assert os.path.isdir(os.path.join(odir, 'RGI61', bstr, 'L2'))
            assert os.path.isdir(os.path.join(odir, 'RGI61', bstr, 'L3'))
            assert os.path.isdir(os.path.join(odir, 'RGI61', bstr, 'L4'))
            assert os.path.isdir(os.path.join(odir, 'RGI61', bstr, 'L5'))

            # See if we can start from L3 and L4
            from oggm.core.flowline import FlowlineModel, FileModel
            cfg.PARAMS['continue_on_error'] = False
            rid = df.rgi_id.iloc[0]
            entity = rgidf.loc[rgidf.RGIId == rid].iloc[0]

            def _lev_tars(*levels):
                return [
                    os.path.join(
                        odir,
                        "RGI61",
                        bstr,
                        f"L{lev}",
                        rid[:8],
                        f"{rid[:-6]}.{rid[-5:-2]}",  # zip bundle
                        rid + ".zip",
                    )
                    for lev in levels
                ]

            # L3 (delta levels are layered on top of the ones below)
            tarf = _lev_tars(1, 2, 3)
            assert not os.path.isfile(tarf[-1])
            gdir = oggm.GlacierDirectory(entity, from_tar=tarf)
            model = tasks.run_random_climate(gdir, nyears=10, y0=1985)
            assert isinstance(model, FlowlineModel)

            # L4
            gdir = oggm.GlacierDirectory(
                entity, from_tar=_lev_tars(1, 2, 3, 4)
            )

            fp = gdir.get_filepath('fl_diagnostics', filesuffix='_spinup_historical')
            with xr.open_dataset(fp, group='fl_0') as ds:
                assert ds.time[0] == 1979
                assert ds.time[-1] == 2015

            model = tasks.run_random_climate(gdir, nyears=10, y0=1985)
            assert isinstance(model, FlowlineModel)
            model = FileModel(gdir.get_filepath('model_geometry',
                                                filesuffix='_historical'))
            assert model.y0 == 1979
            assert model.last_yr == 2015
            model = FileModel(gdir.get_filepath('model_geometry',
                                                filesuffix='_spinup_historical'))
            assert model.y0 == 1979
            assert model.last_yr == 2015

            # L5 is standalone
            tarf = _lev_tars(5)[0]
            assert not os.path.isfile(tarf)
            gdir = oggm.GlacierDirectory(entity, from_tar=tarf)
            with pytest.raises(FileNotFoundError):
                # We can't create this because the glacier dir is mini
                tasks.init_present_time_glacier(gdir)

            # Summary
            ef = os.path.join(odir, 'RGI61', bstr, 'L5', 'summary',
                              'historical_run_output_extended_11.nc')
            sf = os.path.join(odir, 'RGI61', bstr, 'L5', 'summary',
                              'spinup_historical_run_output_11.nc')

            with xr.open_dataset(ef) as dse:
                dse = dse.load()
            with xr.open_dataset(sf) as dss:
                dss = dss.load()

            assert dss.time[0] == 1979
            # comparison with fixed geometry spinup
            dse = dse.sel(time=slice(dss.time[0], dss.time[-1]))

            # Around RGI date they are close
            assert_allclose(dss.sel(time=2004).area,
                            dse.sel(time=2004).area,
                            rtol=2e-2)
            assert_allclose(dss.sel(time=2004).length,
                            dse.sel(time=2004).length,
                            atol=390)
            assert_allclose(dss.sel(time=2004).volume,
                            dse.sel(time=2004).volume,
                            rtol=0.2)

            # Over the period they are... close enough
            assert_allclose(dss.volume,
                            dse.volume,
                            rtol=0.25)
            assert_allclose(dss.area,
                            dse.area,
                            rtol=0.1)

            if evolution_model == 'FluxBased':
                dss_flux = dss
            else:
                dss_implicit = dss

        # compare FluxBased/parabola with Implicit/trapezoidal
        assert_allclose(dss_flux.volume,
                        dss_implicit.volume,
                        rtol=0.04)
        assert_allclose(dss_flux.area,
                        dss_implicit.area,
                        rtol=0.02)

    @pytest.mark.slow
    def test_geodetic_per_glacier_and_massredis_run(self, tmpdir):

        from oggm.cli.prepro_levels import run_prepro_levels

        # Read in the RGI file
        inter, rgidf = _read_shp()

        wdir = tmpdir.mkdir("wd")
        odir = tmpdir.mkdir("my_levs")
        topof = utils.get_demo_file("srtm_oetztal.tif")
        np.random.seed(0)

        params = {'geodetic_mb_period': '2000-01-01_2010-01-01',
                  'baseline_climate': 'CRU',
                  'prcp_fac_default': 2.5,
                  'evolution_model': 'MassRedistributionCurve',
                  'downstream_line_shape': 'parabola',
                  }
        # Remove bad actors
        rgidf = rgidf.loc[~rgidf.RGIId.str.contains('_d0')]

        run_prepro_levels(rgi_version='61', rgi_reg='11', border=20,
                          output_folder=odir, working_dir=wdir, is_test=True,
                          rgi_file=rgidf, intersects_file=inter,
                          # task_timeout: a wrong type would fail all tasks
                          override_params={**params, 'use_mp_spawn': True,
                                           'task_timeout': 3600},
                          disable_mp=False,
                          mb_calibration_strategy='melt_temp',
                          inversion_volume_dataset='consensus',
                          test_topofile=topof, elev_bands=True)

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L1', 'summary',
                                      'glacier_statistics_11.csv'))
        assert 'glacier_type' in df

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L1', 'summary',
                                      'glacier_statistics_11.csv'))
        assert 'dem_source' in df

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L2', 'summary',
                                      'glacier_statistics_11.csv'))
        assert 'main_flowline_length' in df

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L3', 'summary',
                                      'glacier_statistics_11.csv'))
        assert 'inv_volume_km3' in df
        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L3', 'summary',
                                      'climate_statistics_11.csv'))
        assert '1980-2010_avg_prcp' in df

        assert os.path.isfile(os.path.join(odir, 'RGI61', 'b_020',
                                           'package_versions.txt'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L1'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L2'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L3'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L4'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L5'))

        # See if we can start from L3 and L4
        from oggm import tasks
        from oggm.core.flowline import FlowlineModel, FileModel
        cfg.PARAMS['continue_on_error'] = False
        rid = df.rgi_id.iloc[0]
        entity = rgidf.loc[rgidf.RGIId == rid].iloc[0]

        def _lev_tars(*levels):
            return [
                os.path.join(
                    odir,
                    "RGI61",
                    "b_020",
                    f"L{lev}",
                    rid[:8],
                    f"{rid[:-6]}.{rid[-5:-2]}",  # zip bundle
                    rid + ".zip",
                )
                for lev in levels
            ]

        # L3 (delta levels are layered on top of the ones below)
        tarf = _lev_tars(1, 2, 3)
        assert not os.path.isfile(tarf[-1])
        gdir = oggm.GlacierDirectory(entity, from_tar=tarf)
        model = tasks.run_random_climate(gdir, y0=1990, nyears=10)
        assert isinstance(model, FlowlineModel)

        # L4
        gdir = oggm.GlacierDirectory(entity, from_tar=_lev_tars(1, 2, 3, 4))
        model = tasks.run_random_climate(gdir, y0=1990, nyears=10)
        assert isinstance(model, FlowlineModel)

        # L5 is standalone
        tarf = _lev_tars(5)[0]
        assert not os.path.isfile(tarf)
        gdir = oggm.GlacierDirectory(entity, from_tar=tarf)
        model = FileModel(gdir.get_filepath('model_geometry',
                                            filesuffix='_historical'))
        assert model.y0 == 1979
        assert model.last_yr == 2015
        with pytest.raises(FileNotFoundError):
            # We can't create this because the glacier dir is mini
            tasks.init_present_time_glacier(gdir)

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_historical')) as ds:
            ds = ds.load()

        # Some time stuff
        np.testing.assert_allclose(ds.hydro_year, ds.calendar_year)
        np.testing.assert_allclose(ds.hydro_month, 4)
        np.testing.assert_allclose(ds.calendar_month, 1)

    def test_start_from_prepro(self, tmpdir):

        from oggm.cli.prepro_levels import run_prepro_levels

        # Read in the RGI file
        inter, rgidf = _read_shp()
        common = dict(rgi_version='61', rgi_reg='11', border=20,
                      is_test=True, rgi_file=rgidf, intersects_file=inter)

        # Legacy (cumulative) directories can still be read, but new levels
        # can not be built on them
        legacy_url = ('https://cluster.klima.uni-bremen.de/~oggm/test_gdirs/'
                      'oggm_v1.1/')
        with pytest.raises(InvalidWorkflowError, match='legacy'):
            run_prepro_levels(output_folder=tmpdir.mkdir("legacy_levs"),
                              working_dir=tmpdir.mkdir("legacy_wd"),
                              start_level=1, start_base_url=legacy_url,
                              max_level=2, disable_mp=True, **common)

        # The L1 to start from, made here. It is read from disk, since the
        # spawned workers below could not use a fake download url.
        l1_dir = tmpdir.mkdir("l1_levs")
        run_prepro_levels(output_folder=l1_dir, working_dir=tmpdir.mkdir("l1_wd"),
                          test_topofile=utils.get_demo_file('srtm_oetztal.tif'),
                          max_level=1, disable_mp=True, **common)

        wdir = tmpdir.mkdir("wd")
        odir = tmpdir.mkdir("my_levs")
        np.random.seed(0)
        ref_mb_period = '2000-01-01_2010-01-01'
        run_prepro_levels(output_folder=odir, working_dir=wdir,
                          start_level=1, start_from_dir=str(l1_dir), **common,
                          mb_calibration_strategy='melt_temp',
                          disable_mp=False,
                          inversion_volume_dataset='consensus',
                          logging_level='INFO', max_level=5, elev_bands=True,
                          override_params={'geodetic_mb_period': ref_mb_period,
                                           'baseline_climate': 'CRU',
                                           'prcp_fac_default': 2.5,
                                           'use_mp_spawn': True,
                                           }
                          )

        assert not os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L1'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L2'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L3'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L4'))
        assert os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L5'))

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L2', 'summary',
                                      'glacier_statistics_11.csv'))
        assert 'main_flowline_length' in df

        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L3', 'summary',
                                      'glacier_statistics_11.csv'), index_col=0)
        assert 'inv_volume_km3' in df

        with pytest.raises(InvalidParamsError):
            run_prepro_levels(rgi_version=None, rgi_reg='11', border=20,
                              output_folder=odir, working_dir=wdir, is_test=True,
                              rgi_file=rgidf, intersects_file=inter,
                              start_level=2, max_level=4)

    def test_source_run(self, tmpdir, monkeypatch):

        monkeypatch.setattr(oggm.utils, 'DEM_SOURCES', ['USER'])

        from oggm.cli.prepro_levels import run_prepro_levels

        # Read in the RGI file
        inter, rgidf = _read_shp()
        rgidf = rgidf.iloc[:4]

        wdir = tmpdir.mkdir("wd")
        odir = tmpdir.mkdir("my_levs")
        topof = utils.get_demo_file('srtm_oetztal.tif')
        np.random.seed(0)
        run_prepro_levels(rgi_version='61', rgi_reg='11', border=20,
                          output_folder=odir, working_dir=wdir, is_test=True,
                          rgi_file=rgidf, intersects_file=inter,
                          logging_level='INFO',
                          inversion_volume_dataset='consensus',
                          temp_bias_file_path=TEMP_BIAS_FILE_W5E5_RGI6,
                          test_topofile=topof, dem_source='ALL')

        rid = rgidf.iloc[0].RGIId
        tarf = os.path.join(
            odir,
            "RGI61",
            "b_020",
            "L1",
            rid[:8],
            rid[:8] + f".{rid[-5:-2]}.zip",  # bundle_size=100
        )
        assert os.path.isfile(tarf)

        # L1 is the root, like with a single DEM
        tarf = os.path.join(odir, 'RGI61', 'b_020', 'L1',
                            rid[:8], rid[:11], rid + '.zip')
        assert not os.path.isfile(tarf)

        entity = rgidf.iloc[0]
        gdir = oggm.GlacierDirectory(entity, from_tar=tarf)
        assert os.path.isfile(os.path.join(gdir.dir, 'USER', 'dem.tif'))
        with open(os.path.join(gdir.dir, 'L1.manifest.json')) as f:
            m1 = json.load(f)
        assert m1['kind'] == 'standalone'
        assert m1['parent'] is None
        assert 'USER/dem.tif' in m1['files']['added']

    def test_dem_table_run(self, tmpdir, monkeypatch):

        from oggm.cli import prepro_levels
        from oggm.cli.prepro_levels import run_prepro_levels

        inter, rgidf = _read_shp()
        rgidf = rgidf.iloc[:4]
        ids = list(rgidf.RGIId)

        # A table as written by the RGITOPO decision step
        table = tmpdir.join('chosen_dem.csv')
        pd.DataFrame({'dem_source': ['USER'] * 4},
                     index=pd.Index(ids[::-1], name='rgi_id')).to_csv(table)

        # The table only goes through the glacier directories: record what
        # each glacier asks for
        seen = {}
        orig = gis.get_dem_for_grid

        def get_dem_for_grid(grid, fpath, source=None, gdir=None):
            seen[gdir.rgi_id] = gdir.rgi_dem_source
            return orig(grid, fpath, source=source, gdir=gdir)
        monkeypatch.setattr(gis, 'get_dem_for_grid', get_dem_for_grid)

        kwargs = dict(rgi_version='61', rgi_reg='11', border=20,
                      is_test=True, test_ids=ids, rgi_file=rgidf,
                      intersects_file=inter, disable_mp=True,
                      test_topofile=utils.get_demo_file('srtm_oetztal.tif'),
                      max_level=1, continue_on_error=False)
        odir = tmpdir.mkdir('my_levs')
        run_prepro_levels(output_folder=odir, working_dir=tmpdir.mkdir('wd'),
                          dem_source=str(table), **kwargs)
        assert seen == {rid: 'USER' for rid in ids}
        df = pd.read_csv(os.path.join(odir, 'RGI61', 'b_020', 'L1', 'summary',
                                      'glacier_statistics_11.csv'))
        assert len(df) == 4
        assert (df.dem_source == 'USER').all()

        # Every glacier must be in the table
        pd.DataFrame({'dem_source': ['USER'] * 3},
                     index=pd.Index(ids[:3], name='rgi_id')).to_csv(table)
        with pytest.raises(InvalidParamsError, match='1 glaciers are not'):
            run_prepro_levels(output_folder=tmpdir.mkdir('my_levs2'),
                              working_dir=tmpdir.mkdir('wd2'),
                              dem_source=str(table), **kwargs)

        # The default tables are known for the RGI versions OGGM ships
        assert set(prepro_levels.DEFAULT_DEM_TABLES) == {'62', '70G', '70C'}
        default_62 = prepro_levels.DEFAULT_DEM_TABLES['62']
        assert prepro_levels._is_dem_table(default_62)
        assert not prepro_levels._is_dem_table('COPDEM30')


def _fake_glacier_statistics(grid_points, reg='11', dlon=0.5, dlat=0.5,
                             seed=0):
    """A synthetic `glacier_statistics` file of a `temp_melt` run.

    `grid_points` is a list of (lon, lat, n_glaciers) tuples. The temp bias of
    a glacier is its grid point longitude plus some noise, so that the
    aggregated values are easy to check.
    """
    rng = np.random.RandomState(seed)
    rows = []
    for lon, lat, n in grid_points:
        for _ in range(n):
            rows.append({'rgi_id': 'RGI60-{}.{:05d}'.format(reg, len(rows)),
                         'rgi_region': reg,
                         'rgi_subregion': f'{reg}-01',
                         'cenlon': lon + rng.uniform(-dlon / 2, dlon / 2),
                         'cenlat': lat + rng.uniform(-dlat / 2, dlat / 2),
                         'rgi_area_km2': rng.uniform(0.1, 10),
                         'temp_bias': lon + rng.normal(scale=0.1),
                         'reference_mb_err': rng.uniform(100, 300),
                         'baseline_climate_ref_pix_lon': lon,
                         'baseline_climate_ref_pix_lat': lat,
                         })
    return pd.DataFrame(rows)


class TestTempBiasCLI:

    @pytest.fixture(autouse=True)
    def setup(self, tmpdir_factory):
        self.testdir = str(tmpdir_factory.mktemp("tmp_temp_bias"))
        utils.mkdir(self.testdir, reset=True)
        cfg.initialize()

    def test_parse_args(self):

        from oggm.cli import temp_bias

        kwargs = temp_bias.parse_args(['--input', 'in_dir'])
        assert kwargs['input_files'] == ['in_dir']
        assert kwargs['output_file'] == 'temp_bias.csv'
        assert kwargs['make_plots']
        assert kwargs['min_glaciers'] == 12
        assert kwargs['max_radius'] == 10
        assert kwargs['err_fill_quantile'] == 0.9
        assert kwargs['rgi_region'] is None
        assert kwargs['rgi_subregion'] is None

        kwargs = temp_bias.parse_args(['--input', 'd1', 'd2',
                                       '--output-file', 'out/tb.csv',
                                       '--no-plots',
                                       '--min-glaciers', '5',
                                       '--max-radius', '3',
                                       '--err-fill-quantile', '0.5',
                                       '--rgi-subregion', '11-01',
                                       ])
        assert kwargs['input_files'] == ['d1', 'd2']
        assert kwargs['output_file'] == 'out/tb.csv'
        assert not kwargs['make_plots']
        assert kwargs['min_glaciers'] == 5
        assert kwargs['max_radius'] == 3
        assert kwargs['err_fill_quantile'] == 0.5
        assert kwargs['rgi_subregion'] == ['11-01']

        with pytest.raises(SystemExit):
            temp_bias.parse_args(['--input', 'in_dir', '--no-plots', 'whatever'])

        with pytest.raises(InvalidParamsError):
            temp_bias.parse_args([])

        with TempEnvironmentVariable(OGGM_TEMP_BIAS_INPUT='d1 d2'):
            kwargs = temp_bias.parse_args([])
            assert kwargs['input_files'] == ['d1', 'd2']

    def test_temp_bias_run_preset_before_initialize(self):

        # `log.workflow` is added to the Logger class by cfg.initialize(), so
        # the --temp-bias-run preset must not log before that or it crashes on
        # a fresh interpreter. A test session cannot catch this (cfg is
        # already initialized), hence the subprocess.
        code = (
            'import logging\n'
            'from oggm.cli.prepro_levels import run_prepro_levels\n'
            'from oggm.exceptions import InvalidParamsError\n'
            'assert not hasattr(logging.Logger, "workflow")\n'
            'try:\n'
            '    run_prepro_levels(rgi_reg="11", border=80,\n'
            '                      temp_bias_run=True, start_level=2,\n'
            '                      mb_calibration_strategy="temp_melt")\n'
            'except InvalidParamsError:\n'
            '    pass  # raised after the preset block, before cfg.initialize\n'
        )
        out = subprocess.run([sys.executable, '-c', code], capture_output=True)
        assert out.returncode == 0, out.stderr.decode()

    def test_compute_temp_bias_dataframe(self):

        # Three grid points: two well populated, one with too few glaciers
        df = _fake_glacier_statistics([(10.25, 46.25, 20),
                                       (10.75, 46.25, 15),
                                       (11.25, 46.25, 3)])
        # A failed glacier and a missing MB error should not be a problem
        df.loc[0, 'temp_bias'] = np.nan
        df.loc[1, 'reference_mb_err'] = np.nan

        out = utils.compute_temp_bias_dataframe(df, min_glaciers=12)

        # The file format is set in stone - this is what OGGM reads back
        assert list(out.columns) == utils.TEMP_BIAS_FILE_COLUMNS
        assert out.index.name == 'unique_id'
        # The RGI version is read from the IDs: the calibration checks it
        assert (out['rgi_version'] == '60').all()
        # Grid points always have a value - the file never holds NaNs
        vals = [c for c in out.columns if 'temp_bias' in c]
        assert np.isfinite(out[vals].values).all()
        assert len(out) == 3
        assert out['n_glaciers'].sum() == len(df) - 1  # the failed one is out

        # The grid was correctly inferred from the ref pix coordinates
        assert_allclose(sorted(out['lon_val']), [10.25, 10.75, 11.25])
        assert_array_equal(sorted(out['lon_id']), [0, 1, 2])
        assert_array_equal(out['lat_id'], 0)

        # The values are dominated by the grid point longitude
        for _, s in out.iterrows():
            assert_allclose(s['median_temp_bias'], s['lon_val'], atol=0.1)

        # Populated grid points are used as is
        big = out.loc[out['n_glaciers'] >= 12]
        assert len(big) == 2
        assert_array_equal(big['search_radius'], 0)
        assert_array_equal(big['n_glaciers_grouped'], big['n_glaciers'])
        for c in ['median_temp_bias', 'median_temp_bias_w_area',
                  'median_temp_bias_w_err']:
            assert_allclose(big[c], big[c + '_grouped'])

        # The lonely one is grouped with its neighbours
        small = out.loc[out['n_glaciers'] < 12]
        assert len(small) == 1
        assert small['search_radius'].iloc[0] == 1
        # radius 1 around 11.25 reaches 10.75 but not 10.25
        assert small['n_glaciers_grouped'].iloc[0] == 3 + 15
        assert (small['median_temp_bias_grouped'].iloc[0] <
                small['median_temp_bias'].iloc[0])

        # Check one weighted median by hand
        sel = df.loc[df['baseline_climate_ref_pix_lon'] == 10.75]
        assert_allclose(out.loc['001_000', 'median_temp_bias_w_area'],
                        utils.weighted_quantile_1d(sel['temp_bias'].values,
                                                   sel['rgi_area_km2'].values,
                                                   0.5))
        assert_allclose(out.loc['001_000', 'median_temp_bias_w_err'],
                        utils.weighted_quantile_1d(
                            sel['temp_bias'].values,
                            1 / sel['reference_mb_err'].values, 0.5))

        # Without grouping, all grid points are on their own
        out = utils.compute_temp_bias_dataframe(df, min_glaciers=1)
        assert_array_equal(out['search_radius'], 0)
        assert_array_equal(out['n_glaciers_grouped'], out['n_glaciers'])

        # Subregion selection
        df['rgi_subregion'] = ['11-01'] * 20 + ['11-02'] * 18
        out = utils.compute_temp_bias_dataframe(df, min_glaciers=1,
                                                rgi_subregion='11-02')
        assert len(out) == 2
        out = utils.compute_temp_bias_dataframe(df, min_glaciers=1,
                                                rgi_region=11)
        assert len(out) == 3

        # Garbage in
        with pytest.raises(InvalidWorkflowError):
            utils.compute_temp_bias_dataframe(df.drop(columns=['temp_bias']))
        with pytest.raises(InvalidWorkflowError):
            # All the glaciers in the same grid point
            utils.compute_temp_bias_dataframe(
                _fake_glacier_statistics([(10.25, 46.25, 20)]))

    def test_compute_temp_bias_dataframe_failed_run(self):

        # When the calibration fails for all the glaciers, `glacier_statistics`
        # silently drops the columns it could not fill. The error message has
        # to point at the calibration and not at the file itself (this is what
        # a run of a version without RGI7 geodetic MB data looked like).
        df = _fake_glacier_statistics([(10.25, 46.25, 20),
                                       (10.75, 46.25, 15)])
        df['error_task'] = 'mb_calibration_from_geodetic_mb'
        df['error_msg'] = "KeyError: 'RGI2000-v7.0-G-06-00001'"
        failed = df.drop(columns=['temp_bias', 'reference_mb_err'])

        with pytest.raises(InvalidWorkflowError) as exc:
            utils.compute_temp_bias_dataframe(failed)
        msg = str(exc.value)
        assert 'mb_calibration_from_geodetic_mb' in msg
        assert 'failed for 35 of the 35 glaciers' in msg
        assert "KeyError: 'RGI2000-v7.0-G-06-00001'" in msg

        # Same story when the columns are there but empty
        df['temp_bias'] = np.nan
        with pytest.raises(InvalidWorkflowError) as exc:
            utils.compute_temp_bias_dataframe(df)
        assert 'mb_calibration_from_geodetic_mb' in str(exc.value)

        # But we don't blame a task when none of them failed
        df = _fake_glacier_statistics([(10.25, 46.25, 20)])
        df['error_task'] = np.nan
        with pytest.raises(InvalidWorkflowError) as exc:
            utils.compute_temp_bias_dataframe(df.drop(columns=['temp_bias']))
        assert 'failed for' not in str(exc.value)

    def test_compute_temp_bias_dataframe_wrap(self):

        # Grid points on both sides of the dateline should see each other
        df = _fake_glacier_statistics([(-179.75, 60.25, 2),
                                       (-179.25, 60.25, 2),
                                       (179.25, 60.25, 2),
                                       (179.75, 60.25, 2)])
        out = utils.compute_temp_bias_dataframe(df, min_glaciers=6)

        # 720 longitudes at 0.5 deg - the grid is anchored on the westernmost
        assert_array_equal(sorted(out['lon_id']), [0, 1, 718, 719])

        # The two grid points either side of the dateline are neighbours: at
        # radius 1 they see each other and reach the 6 glaciers they need
        for uid in ['000_000', '719_000']:
            assert out.loc[uid, 'search_radius'] == 1
            assert out.loc[uid, 'n_glaciers_grouped'] == 6

        # Without the wrap-around they would never find enough glaciers
        assert (out['n_glaciers_grouped'] >= 6).all()

    def test_temp_bias_cli(self):

        from oggm.cli.temp_bias import run_temp_bias

        # Two "regions", written as two files, as prepro_levels would
        sum_dir = os.path.join(self.testdir, 'summary')
        utils.mkdir(sum_dir)
        for reg, lon0 in [('11', 10.25), ('12', 20.25)]:
            df = _fake_glacier_statistics([(lon0, 46.25, 20),
                                           (lon0 + 0.5, 46.25, 20),
                                           (lon0 + 1, 46.75, 3)], reg=reg)
            df.to_csv(os.path.join(sum_dir,
                                   f'glacier_statistics_{reg}.csv'),
                      index=False)

        opath = os.path.join(self.testdir, 'out', 'temp_bias_v42.csv')
        run_temp_bias(input_files=[sum_dir], output_file=opath,
                      min_glaciers=12)

        out = pd.read_csv(opath, index_col=0)
        assert len(out) == 6
        assert list(out.columns) == utils.TEMP_BIAS_FILE_COLUMNS
        assert os.path.isfile(os.path.join(self.testdir, 'out',
                                           'temp_bias_v42_map.png'))
        assert os.path.isfile(os.path.join(self.testdir, 'out',
                                           'temp_bias_v42_hist.png'))

        # The summary is written next to the file - it is what is left after
        # the run, especially when there is no job log to go back to
        with open(os.path.join(self.testdir, 'out',
                               'temp_bias_v42_summary.txt')) as f:
            summary = f.read()
        for expected in ['Input glaciers', 'MISSING from this file',
                         'Per RGI region', 'Climate grid', 'Grouping of the',
                         'Final bias values', 'median_temp_bias_w_err_grouped',
                         'min_glaciers      : 12',
                         'glacier_statistics_11.csv']:
            assert expected in summary, expected
        # the headline numbers are the real ones
        assert '{}'.format(int(out.n_glaciers.sum())) in summary
        assert '{}'.format(len(out)) in summary

        # This is what OGGM does with the file: it must be readable and the
        # nearest grid point lookup must work (see mb_calibration_from_
        # geodetic_mb)
        bias_df = utils.get_temp_bias_dataframe(file_path=opath)
        assert_array_equal(bias_df.index, out.index)
        dis = ((bias_df.lon_val - 20.75) ** 2 +
               (bias_df.lat_val - 46.25) ** 2) ** 0.5
        assert dis.min() < 1
        sel = bias_df.iloc[np.argmin(dis)]
        assert_allclose(sel['median_temp_bias_w_err_grouped'], 20.75, atol=0.1)
        assert np.isfinite(bias_df['median_temp_bias_w_err_grouped']).all()

        # No plots if asked
        opath = os.path.join(self.testdir, 'out2', 'temp_bias_v42.csv')
        run_temp_bias(input_files=[sum_dir], output_file=opath,
                      make_plots=False)
        assert os.path.isfile(opath)
        assert not os.path.isfile(os.path.join(self.testdir, 'out2',
                                               'temp_bias_v42_map.png'))

    @pytest.mark.slow
    def test_prepro_temp_bias_run(self):

        from oggm.cli.prepro_levels import run_prepro_levels
        from oggm.cli.temp_bias import run_temp_bias

        inter, rgidf = _read_shp()

        # Two glaciers in one W5E5 grid point, one in the next
        test_ids = ['RGI60-11.00897', 'RGI60-11.00746', 'RGI60-11.00929']

        wdir = os.path.join(self.testdir, 'wd')
        utils.mkdir(wdir)
        odir = os.path.join(self.testdir, 'levs')
        topof = utils.get_demo_file('srtm_oetztal.tif')
        run_prepro_levels(rgi_version='61', rgi_reg='11', border=20,
                          output_folder=odir, working_dir=wdir,
                          is_test=True, test_ids=test_ids,
                          rgi_file=rgidf, disable_mp=True,
                          intersects_file=inter,
                          test_topofile=topof,
                          elev_bands=True,
                          continue_on_error=False,
                          temp_bias_run=True,
                          mb_calibration_strategy='temp_melt',
                          override_params={},
                          )

        # The strategy has to be explicit
        with pytest.raises(InvalidParamsError):
            run_prepro_levels(rgi_version='61', rgi_reg='11', border=20,
                              output_folder=odir, working_dir=wdir,
                              temp_bias_run=True,
                              mb_calibration_strategy='informed_threestep')

        # And informed_threestep needs the file we are about to create
        with pytest.raises(InvalidParamsError):
            run_prepro_levels(rgi_version='61', rgi_reg='11', border=20,
                              output_folder=odir, working_dir=wdir,
                              mb_calibration_strategy='informed_threestep')

        # The statistics file is the only thing this run is good for
        sum_dir = os.path.join(odir, 'RGI61', 'b_020', 'L3', 'summary')
        assert os.path.isfile(os.path.join(sum_dir,
                                           'glacier_statistics_11.csv'))
        assert not os.path.isfile(os.path.join(sum_dir,
                                               'climate_statistics_11.csv'))

        # The gdirs are not copied back, and we stopped at L3
        for lev in ['L1', 'L2', 'L3']:
            base = os.path.join(odir, 'RGI61', 'b_020', lev)
            assert len(glob.glob(os.path.join(base, '*.tar*'))) == 0
            assert len(glob.glob(os.path.join(base, 'RGI*'))) == 0
        assert not os.path.isdir(os.path.join(odir, 'RGI61', 'b_020', 'L4'))

        # Second command: the temperature bias file itself
        opath = os.path.join(self.testdir, 'temp_bias_test.csv')
        run_temp_bias(input_files=[sum_dir], output_file=opath, min_glaciers=2)

        # The two grid points are there, one of them had to be grouped
        out = pd.read_csv(opath, index_col=0)
        assert len(out) == 2
        assert list(out.columns) == utils.TEMP_BIAS_FILE_COLUMNS
        assert out['n_glaciers'].sum() == 3
        assert (out['search_radius'] == [0, 1]).all()
        assert np.isfinite(out['median_temp_bias_w_err_grouped']).all()

        # And now the real test: the file we just made must work as a prior
        wdir2 = os.path.join(self.testdir, 'wd2')
        utils.mkdir(wdir2)
        odir2 = os.path.join(self.testdir, 'levs2')
        run_prepro_levels(rgi_version='61', rgi_reg='11', border=20,
                          output_folder=odir2, working_dir=wdir2,
                          is_test=True, test_ids=test_ids,
                          rgi_file=rgidf, disable_mp=True,
                          intersects_file=inter,
                          test_topofile=topof,
                          elev_bands=True,
                          continue_on_error=False,
                          max_level=3, skip_inversion=True,
                          mb_calibration_strategy='informed_threestep',
                          temp_bias_file_path=opath,
                          override_params={},
                          )

        df = pd.read_csv(os.path.join(odir2, 'RGI61', 'b_020', 'L3', 'summary',
                                      'glacier_statistics_11.csv'),
                         index_col=0)
        assert len(df) == 3
        assert np.isfinite(df['temp_bias']).all()
        # The prior was used: the calibrated bias is close to the file value
        # (informed_threestep only moves it as a last resort)
        for rid, s in df.iterrows():
            dis = ((out.lon_val - s['baseline_climate_ref_pix_lon']) ** 2 +
                   (out.lat_val - s['baseline_climate_ref_pix_lat']) ** 2) ** 0.5
            prior = out.iloc[np.argmin(dis)]['median_temp_bias_w_err_grouped']
            assert_allclose(s['temp_bias'], prior, atol=1e-3)


class TestBenchmarkCLI:

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.testdir = str(tmp_path)

    def test_parse_args(self):

        from oggm.cli import benchmark

        kwargs = benchmark.parse_args(['--rgi-reg', '1',
                                       '--map-border', '160'])

        assert 'working_dir' in kwargs
        assert 'output_folder' in kwargs
        assert kwargs['rgi_version'] is None
        assert kwargs['rgi_reg'] == '01'
        assert kwargs['border'] == 160

        with pytest.raises(InvalidParamsError):
            benchmark.parse_args([])

        with pytest.raises(InvalidParamsError):
            benchmark.parse_args(['--rgi-reg', '1'])

        with pytest.raises(InvalidParamsError):
            benchmark.parse_args(['--map-border', '160'])

        with TempEnvironmentVariable(OGGM_RGI_REG='1', OGGM_MAP_BORDER='160'):

            kwargs = benchmark.parse_args([])

            assert 'working_dir' in kwargs
            assert 'output_folder' in kwargs
            assert kwargs['rgi_version'] is None
            assert kwargs['rgi_reg'] == '01'
            assert kwargs['border'] == 160
            assert not kwargs['is_test']

        with pytest.raises(InvalidParamsError):
            benchmark.parse_args([])

        kwargs = benchmark.parse_args(['--rgi-reg', '1',
                                       '--map-border', '160',
                                       '--output', 'local/out',
                                       '--working-dir', 'local/work',
                                       ])

        assert 'working_dir' in kwargs
        assert 'output_folder' in kwargs
        assert 'local' in kwargs['working_dir']
        assert 'local' in kwargs['output_folder']
        assert kwargs['rgi_version'] is None
        assert kwargs['rgi_reg'] == '01'
        assert kwargs['border'] == 160
        assert not kwargs['is_test']

        kwargs = benchmark.parse_args(['--rgi-reg', '1',
                                       '--map-border', '160',
                                       '--output', 'local/out',
                                       '--working-dir', 'local/work',
                                       '--test',
                                       ])

        assert 'local' in kwargs['working_dir']
        assert 'local' in kwargs['output_folder']
        assert kwargs['rgi_version'] is None
        assert kwargs['rgi_reg'] == '01'
        assert kwargs['border'] == 160
        assert kwargs['is_test']

        with pytest.raises(SystemExit):
            benchmark.parse_args(['--rgi-reg', '1',
                                  '--map-border', '160',
                                  '--test', 'whatever',
                                  ])

        kwargs = benchmark.parse_args(['--rgi-reg', '1',
                                       '--map-border', '160',
                                       '--output', '/local/out',
                                       '--working-dir', '/local/work',
                                       ])

        assert 'tests' not in kwargs['working_dir']
        assert 'tests' not in kwargs['output_folder']
        assert 'local' in kwargs['working_dir']
        assert 'local' in kwargs['output_folder']
        assert kwargs['rgi_version'] is None
        assert kwargs['rgi_reg'] == '01'
        assert kwargs['border'] == 160

        with TempEnvironmentVariable(OGGM_RGI_REG='12',
                                     OGGM_MAP_BORDER='120',
                                     OGGM_OUTDIR='local/out',
                                     OGGM_WORKDIR='local/work',
                                     ):

            kwargs = benchmark.parse_args([])

            assert 'local' in kwargs['working_dir']
            assert 'local' in kwargs['output_folder']
            assert kwargs['rgi_version'] is None
            assert kwargs['rgi_reg'] == '12'
            assert kwargs['border'] == 120

        with TempEnvironmentVariable(OGGM_RGI_REG='12',
                                     OGGM_MAP_BORDER='120',
                                     OGGM_OUTDIR='/local/out',
                                     OGGM_WORKDIR='/local/work',
                                     ):

            kwargs = benchmark.parse_args([])

            assert 'local' in kwargs['working_dir']
            assert 'local' in kwargs['output_folder']
            assert kwargs['rgi_version'] is None
            assert kwargs['rgi_reg'] == '12'
            assert kwargs['border'] == 120

    @pytest.mark.slow
    def test_full_benchmark_run(self):

        from oggm.cli.benchmark import run_benchmark

        # Read in the RGI file
        inter, rgidf = _read_shp()
        utils.get_demo_file('cru_ts3.23.1901.2014.tmp.dat.nc')
        wdir = os.path.join(self.testdir, 'wd')
        utils.mkdir(wdir)
        odir = os.path.join(self.testdir, 'my_levs')
        topof = utils.get_demo_file('srtm_oetztal.tif')
        np.random.seed(0)
        run_benchmark(rgi_version=None, rgi_reg='11', border=80,
                      output_folder=odir, working_dir=wdir, is_test=True,
                      test_rgidf=rgidf, test_intersects_file=inter,
                      test_topofile=topof, logging_level='INFO',
                      override_params={'continue_on_error': False,
                                       'use_multiprocessing': False,
                                       'geodetic_mb_period': '2000-01-01_2010-01-01',
                                       'baseline_climate': 'CRU',
                                       'prcp_fac': 2.5,
                                       })

        df = pd.read_csv(os.path.join(odir, 'benchmarks_b080.csv'),
                         index_col=0)
        assert len(df) > 15


def touch(path):
    """Equivalent to linux's touch"""
    with open(path, 'a'):
        os.utime(path, None)
    return path


def make_fake_zipdir(dir_path, fakefile=None, base_dir=None,
                     archive='zip', extension='.zip'):
    """Creates a directory with a file in it if asked to, then compresses it"""
    utils.mkdir(dir_path)
    if fakefile:
        touch(os.path.join(dir_path, fakefile))
    shutil.make_archive(dir_path, archive, dir_path, base_dir)
    return dir_path + extension


class TestDownloadCacheAtomicity:
    """`_cached_download_helper` writes to a temp file and never caches a
    truncated or partial download."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        cfg.initialize()
        cfg.PATHS["dl_cache_dir"] = str(tmp_path / "dl_cache")
        # the user's config may set a read-only cache
        cfg.PARAMS["dl_cache_readonly"] = False
        cfg.PATHS["working_dir"] = str(tmp_path / "wd")
        utils.mkdir(cfg.PATHS["dl_cache_dir"])
        utils.mkdir(cfg.PATHS["working_dir"])
        self.name = "example.com/atomic_test.txt"
        self.final = os.path.join(cfg.PATHS["dl_cache_dir"], self.name)

    def test_dl_func_never_sees_the_final_path(self):
        seen = {}

        def dl(path):
            seen["path"] = path
            assert not os.path.exists(self.final)
            with open(path, "w") as f:
                f.write("complete")
            return path

        out = _downloads._cached_download_helper(self.name, dl)
        assert out == self.final
        assert seen["path"] != self.final
        with open(out) as f:
            assert f.read() == "complete"
        # nothing but the finished file may remain in the cache dir
        assert os.listdir(os.path.dirname(self.final)) == [
            os.path.basename(self.final)
        ]

    def test_failed_download_leaves_no_cache_entry(self):

        def bad(path):
            with open(path, "w") as f:
                f.write("parti")
            raise OSError("connection lost")

        with pytest.raises(OSError):
            _downloads._cached_download_helper(self.name, bad)
        assert not os.path.exists(self.final)

        # the next attempt self-heals
        def good(path):
            with open(path, "w") as f:
                f.write("complete")
            return path

        out = _downloads._cached_download_helper(self.name, good)
        assert out == self.final
        with open(out) as f:
            assert f.read() == "complete"

    def test_stale_tmp_from_hard_kill_is_never_served(self):
        # a hard-killed process left a partial tmp behind
        utils.mkdir(os.path.dirname(self.final))
        with open(f"{self.final}.tmp{os.getpid() + 1}", "w") as f:
            f.write("garbage")

        def good(path):
            with open(path, "w") as f:
                f.write("complete")
            return path

        out = _downloads._cached_download_helper(self.name, good)
        assert out == self.final
        with open(out) as f:
            assert f.read() == "complete"

    def _orphan(self, path, age_h):
        """Write a temp file with the given path and age."""
        utils.mkdir(os.path.dirname(path))
        with open(path, "w") as f:
            f.write("rubbish")
        old = time.time() - age_h * 3600
        os.utime(path, (old, old))
        return path

    @staticmethod
    def _successful_write(path):
        with open(path, "w") as f:
            f.write("complete")
        return path

    def test_sweeping_of_old_orphans(self):
        orphan = self._orphan(f"{self.final}.tmp{os.getpid() + 1}", 25)
        _downloads._cached_download_helper(self.name, self._successful_write)
        assert not os.path.exists(orphan)

        # # cache hit
        self._successful_write(self._orphan(self.final, 0))
        orphan = self._orphan(f"{self.final}.tmp{os.getpid() + 1}", 25)

        def never(path):
            raise AssertionError("cache hit must not download")

        assert _downloads._cached_download_helper(self.name, never) == (
            self.final
        )
        assert not os.path.exists(orphan)

    @pytest.mark.parametrize("cached", [False, True])
    def test_live_download_is_never_swept(self, cached):
        # a slow download in another process, written to 23 h ago
        if cached:
            self._successful_write(self._orphan(self.final, 0))
        live = self._orphan(f"{self.final}.tmp{os.getpid() + 1}", 23)
        _downloads._cached_download_helper(self.name, self._successful_write)
        assert os.path.exists(live)

    def test_sweep_only_touches_its_own_entry(self):
        other = self._orphan(
            os.path.join(os.path.dirname(self.final), "other.txt.tmp1"), 25
        )
        _downloads._cached_download_helper(self.name, self._successful_write)
        assert os.path.exists(other)

    def test_readonly_cache_is_never_swept(self):
        self._successful_write(self._orphan(self.final, 0))
        orphan = self._orphan(f"{self.final}.tmp{os.getpid() + 1}", 25)
        cfg.PARAMS["dl_cache_readonly"] = True
        _downloads._cached_download_helper(self.name, self._successful_write)
        assert os.path.exists(orphan)

    def test_two_writers_one_entry(self, monkeypatch):
        """Check concurrent downloads don't write to the same file."""
        pid = os.getpid()

        def second(path):
            with open(path, "w") as f:
                f.write("complete")
            return path

        def first(path):
            with open(path, "w") as f:
                f.write("comp")
                f.flush()
                monkeypatch.setattr(os, "getpid", lambda: pid + 1)
                _downloads._cached_download_helper(
                    self.name, second, reset=True
                )
                monkeypatch.setattr(os, "getpid", lambda: pid)
                f.write("lete")
            return path

        out = _downloads._cached_download_helper(self.name, first)
        assert out == self.final
        with open(out) as f:
            assert f.read() == "complete"
        assert os.listdir(os.path.dirname(self.final)) == [
            os.path.basename(self.final)
        ]

    @staticmethod
    def _archive_bytes(ext, tmp_path):
        """Return the bytes of a complete ``ext`` archive (zip or tar)."""
        src = tmp_path / "member.bin"
        src.write_bytes(os.urandom(20000))
        out = tmp_path / f"src.{ext}"
        if ext == "zip":
            import zipfile

            with zipfile.ZipFile(out, "w") as zf:
                zf.write(src, "member.bin")
        else:
            with tarfile.open(out, "w") as tf:
                tf.add(src, "member.bin")
        return out.read_bytes()

    @pytest.mark.parametrize("ext", ["zip", "tar"])
    def test_truncated_archive_hit_is_downloaded_again(self, ext, tmp_path):
        name = f"example.com/bundle.{ext}"
        final = os.path.join(cfg.PATHS["dl_cache_dir"], name)
        data = self._archive_bytes(ext, tmp_path)
        calls = []

        def dl(path):
            calls.append(path)
            with open(path, "wb") as f:
                f.write(data)
            return path

        # a truncated file left by an older OGGM
        utils.mkdir(os.path.dirname(final))
        with open(final, "wb") as f:
            f.write(data[: len(data) * 2 // 3])

        assert _downloads._cached_download_helper(name, dl) == final
        assert len(calls) == 1
        with open(final, "rb") as f:
            assert f.read() == data

        # a complete file is served from cache
        assert _downloads._cached_download_helper(name, dl) == final
        assert len(calls) == 1

    def test_truncated_readonly_cache_hit_uses_fallback(self, tmp_path):
        """A truncated file in the read-only global cache is downloaded
        again into the fallback, i.e. the working directory's cache."""
        name = "example.com/bundle.tar"
        data = self._archive_bytes("tar", tmp_path)
        ro = os.path.join(cfg.PATHS["dl_cache_dir"], name)
        utils.mkdir(os.path.dirname(ro))
        with open(ro, "wb") as f:
            f.write(data[: len(data) // 2])
        cfg.PARAMS["dl_cache_readonly"] = True

        def dl(path):
            with open(path, "wb") as f:
                f.write(data)
            return path

        out = _downloads._cached_download_helper(name, dl)
        assert out == os.path.join(cfg.PATHS["working_dir"], "cache", name)
        with open(out, "rb") as f:
            assert f.read() == data
        # the read-only cache is left as it was
        assert os.path.getsize(ro) == len(data) // 2

    def test_truncated_transfer_is_retried_and_not_cached(self, monkeypatch):
        import http.server
        import threading

        requests_seen = []

        class ShortBody(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                requests_seen.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", "1000000")
                self.end_headers()
                self.wfile.write(bytes(300000))
                self.close_connection = True

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ShortBody)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cfg.PARAMS["has_internet"] = True
        cfg.PARAMS["download_url_allowlist"] = []
        monkeypatch.setattr(_downloads.time, "sleep", lambda s: None)
        monkeypatch.setattr(_downloads, "_DEAD_HOSTS", {})
        monkeypatch.setattr(_downloads, "_DEAD_URLS", {}, raising=False)
        url = f"http://127.0.0.1:{server.server_port}/short.bin"
        try:
            with pytest.raises(DownloadOutageError):
                utils.file_downloader(url, retry_max=3)
        finally:
            server.shutdown()
            server.server_close()

        assert len(requests_seen) == 3
        cached = os.path.join(cfg.PATHS["dl_cache_dir"], "127.0.0.1")
        assert not os.path.exists(cached) or os.listdir(cached) == []

    def test_probe_dl_func_returning_none(self):
        """A probe, i.e. a `dl_func` that finds nothing and returns
        None, gets None back and leaves nothing in the cache."""
        out = _downloads._cached_download_helper(self.name, lambda p: None)
        assert out is None
        assert not os.path.exists(self.final)


class TestDownloadRetries:
    """`file_downloader` retries transient errors, then raises
    `DownloadOutageError` and fails fast for the dead host or URL."""

    URL = "https://example.com/dir/file.txt"

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path, monkeypatch):
        cfg.initialize()
        cfg.PATHS["dl_cache_dir"] = str(tmp_path / "dl_cache")
        cfg.PATHS["working_dir"] = str(tmp_path / "wd")
        utils.mkdir(cfg.PATHS["dl_cache_dir"])
        utils.mkdir(cfg.PATHS["working_dir"])
        monkeypatch.setattr(_downloads, "_DEAD_HOSTS", {})
        monkeypatch.setattr(_downloads, "_DEAD_URLS", {}, raising=False)
        self.sleeps = []
        monkeypatch.setattr(_downloads.time, "sleep", self.sleeps.append)

    def test_outage_error_survives_pickling(self):
        import pickle

        err = DownloadOutageError(self.URL, 3, OSError("refused"))
        back = pickle.loads(pickle.dumps(err))
        assert isinstance(back, RuntimeError)
        assert back.url == self.URL
        assert back.attempts == 3
        assert "refused" in str(back)
        assert back.last_error == "OSError('refused')"
        # args must not gain a layer of quotes per round trip
        assert back.args == err.args
        assert pickle.loads(pickle.dumps(back)).args == err.args

    def test_outage_error_keeps_message_unquoted(self):
        err = DownloadOutageError(self.URL, 0, "h failed recently")
        assert err.last_error == "h failed recently"

    def fake_dl(self, monkeypatch, *outcomes):
        """Each call to the network pops an outcome: raise it or return it."""
        outcomes = list(outcomes)
        calls = []

        def fake(url, **kwargs):
            calls.append(url)
            out = outcomes.pop(0) if len(outcomes) > 1 else outcomes[0]
            if isinstance(out, BaseException):
                raise out
            return out

        monkeypatch.setattr(_downloads, "_progress_urlretrieve", fake)
        return calls

    def test_connection_outage_is_retried_then_raises(self, monkeypatch):
        import requests
        from urllib3.exceptions import MaxRetryError, NewConnectionError

        err = requests.ConnectionError(
            MaxRetryError(None, self.URL, NewConnectionError(None, "refused"))
        )
        calls = self.fake_dl(monkeypatch, err)
        with pytest.raises(DownloadOutageError) as exc:
            utils.file_downloader(self.URL)
        assert len(calls) == 3
        assert self.sleeps == [5, 15]
        assert exc.value.url == self.URL
        assert exc.value.attempts == 3
        assert exc.value.__cause__ is err

    def test_recovers_after_two_failures(self, monkeypatch):
        import requests

        calls = self.fake_dl(
            monkeypatch,
            requests.ConnectionError("a"),
            requests.ConnectionError("b"),
            "/tmp/ok",
        )
        assert utils.file_downloader(self.URL) == "/tmp/ok"
        assert len(calls) == 3
        assert self.sleeps == [5, 15]

    def test_404_is_a_miss_and_403_is_permanent(self, monkeypatch):
        calls = self.fake_dl(monkeypatch, HttpDownloadError(404, self.URL))
        assert utils.file_downloader(self.URL) is None
        assert len(calls) == 1

        calls = self.fake_dl(monkeypatch, HttpDownloadError(403, self.URL))
        with pytest.raises(HttpDownloadError):
            utils.file_downloader(self.URL)
        assert len(calls) == 1
        assert self.sleeps == []

    @pytest.mark.parametrize(
        "make_err",
        [
            lambda url: __import__("requests").ReadTimeout("slow"),
            lambda url: HttpContentTooShortError(url),
            lambda url: HttpDownloadError(503, url),
            # a certificate failure is a ConnectionError too, so it ends up
            # labelled an outage (accepted misclassification)
            lambda url: __import__("requests").exceptions.SSLError("cert"),
        ],
    )
    def test_transient_errors_are_retried(self, monkeypatch, make_err):
        calls = self.fake_dl(monkeypatch, make_err(self.URL))
        with pytest.raises(DownloadOutageError):
            utils.file_downloader(self.URL)
        assert len(calls) == 3

    @pytest.mark.parametrize(
        "make_err",
        [
            lambda: __import__("requests").ConnectionError("down"),
            lambda: __import__("requests").ConnectTimeout("no answer"),
            lambda: FTPSDownloadError("refused"),
        ],
    )
    def test_dead_host_fails_fast_but_serves_cache(self, monkeypatch, make_err):
        cfg.PARAMS["has_internet"] = True
        cfg.PARAMS["download_url_allowlist"] = []
        calls = []

        def net(url, *args):
            calls.append(url)
            raise make_err()

        monkeypatch.setattr(_downloads, "_requests_urlretrieve", net)
        with pytest.raises(DownloadOutageError):
            utils.file_downloader(self.URL)
        assert len(calls) == 3

        other = "https://example.com/dir/other.txt"
        with pytest.raises(DownloadOutageError):
            utils.file_downloader(other)
        assert len(calls) == 3

        cached = os.path.join(
            cfg.PATHS["dl_cache_dir"], "example.com/dir/cached.txt"
        )
        utils.mkdir(os.path.dirname(cached))
        with open(cached, "w") as f:
            f.write("cached")
        url = "https://example.com/dir/cached.txt"
        assert utils.file_downloader(url) == cached
        assert len(calls) == 3

    @pytest.mark.parametrize(
        "make_err",
        [
            lambda url: HttpDownloadError(503, url),
            lambda url: HttpContentTooShortError(url),
            lambda url: __import__("requests").ReadTimeout("stalled"),
        ],
    )
    def test_url_level_failure_blocks_only_that_url(
        self, monkeypatch, make_err
    ):
        """Check fast failures for URLs."""
        cfg.PARAMS["has_internet"] = True
        cfg.PARAMS["download_url_allowlist"] = []
        calls = []

        def net(url, *args):
            calls.append(url)
            raise make_err(url)

        monkeypatch.setattr(_downloads, "_requests_urlretrieve", net)
        with pytest.raises(DownloadOutageError):
            utils.file_downloader(self.URL)
        assert len(calls) == 3

        # same URL, fails fast, no network call
        with pytest.raises(DownloadOutageError) as exc:
            utils.file_downloader(self.URL)
        assert exc.value.attempts == 0
        assert self.URL in str(exc.value)
        assert len(calls) == 3

        # another file on the same host still reaches the network
        other = "https://example.com/dir/other.txt"
        with pytest.raises(DownloadOutageError):
            utils.file_downloader(other)
        assert calls[3:] == [other] * 3

    def test_stalled_body_blocks_only_that_url(self):
        """A body that stalls past the read timeout reaches requests as
        a plain ConnectionError, but it must block the URL, not the
        host, and be reported as a read timeout."""
        import http.server
        import threading

        import requests

        release = threading.Event()

        class StalledBody(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "1000000")
                self.end_headers()
                self.wfile.write(bytes(1000))
                self.wfile.flush()
                release.wait(10)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StalledBody)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cfg.PARAMS["has_internet"] = True
        cfg.PARAMS["download_url_allowlist"] = []
        host = f"127.0.0.1:{server.server_port}"
        url = f"http://{host}/stalled.bin"
        try:
            with pytest.raises(DownloadOutageError) as exc:
                utils.file_downloader(url, retry_max=2, timeout=0.5)
        finally:
            release.set()
            server.shutdown()
            server.server_close()

        assert isinstance(exc.value.__cause__, requests.ReadTimeout)
        assert "Read timed out" in exc.value.last_error
        assert url in _downloads._DEAD_URLS
        assert host not in _downloads._DEAD_HOSTS

    def test_midbody_ssl_error_blocks_the_host(self, monkeypatch):
        """An SSLError mid-body is a ConnectionError subclass, but
        unlike a stall it must still block the host."""
        import requests

        class Response:
            status_code = 200

            def __init__(self):
                # so we don't set a mutable default value!
                self.headers = {"content-length": "1000000"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                yield bytes(1000)
                raise requests.exceptions.SSLError("bad record mac")

        monkeypatch.setattr(
            _downloads.requests, "get", lambda *args, **kwargs: Response()
        )
        cfg.PARAMS["has_internet"] = True
        cfg.PARAMS["download_url_allowlist"] = []
        with pytest.raises(DownloadOutageError) as exc:
            utils.file_downloader(self.URL)

        assert isinstance(exc.value.__cause__, requests.exceptions.SSLError)
        assert "example.com" in _downloads._DEAD_HOSTS
        assert self.URL not in _downloads._DEAD_URLS

    @pytest.mark.parametrize(
        "make_err",
        [
            lambda url: HttpDownloadError(503, url),
            lambda url: __import__("requests").ConnectionError("down"),
        ],
    )
    def test_dead_url_and_host_expire_after_120_s(self, monkeypatch, make_err):
        cfg.PARAMS["has_internet"] = True
        cfg.PARAMS["download_url_allowlist"] = []
        clock = [1000.0]
        monkeypatch.setattr(_downloads.time, "monotonic", lambda: clock[0])
        calls = []

        def net(url, *args):
            calls.append(url)
            raise make_err(url)

        monkeypatch.setattr(_downloads, "_requests_urlretrieve", net)
        with pytest.raises(DownloadOutageError):
            utils.file_downloader(self.URL)
        assert len(calls) == 3

        clock[0] += 119
        with pytest.raises(DownloadOutageError) as exc:
            utils.file_downloader(self.URL)
        assert exc.value.attempts == 0

        clock[0] += 2
        with pytest.raises(DownloadOutageError) as exc:
            utils.file_downloader(self.URL)
        assert exc.value.attempts == 3
        assert len(calls) == 6

    def test_classic_urlretrieve_takes_the_default_timeout(
        self, tmp_path, monkeypatch
    ):
        import inspect

        timeout = (
            inspect.signature(utils.file_downloader)
            .parameters["timeout"]
            .default
        )
        seen = []
        monkeypatch.setattr(
            _downloads.urllib.request,
            "urlretrieve",
            lambda *a: seen.append(_downloads.socket.getdefaulttimeout()),
        )
        _downloads._classic_urlretrieve(
            self.URL, str(tmp_path / "f"), None, timeout=timeout
        )
        assert seen == [60]


class FakeDownloadManager():
    """We mess around with oggm internals, so the last we can do is to try
    to keep things clean after the tests."""

    def __init__(self, func_name, new_func):
        self.func_name = func_name
        self.new_func = new_func
        self._store = getattr(_downloads, func_name)

    def __enter__(self):
        self._store = getattr(_downloads, self.func_name)
        setattr(_downloads, self.func_name, self.new_func)

    def __exit__(self, *args):
        setattr(_downloads, self.func_name, self._store)


@pytest.mark.parametrize('version', ['62', '70G'])
def test_rgi_glacier_entities_order(tmp_path, monkeypatch, version):
    # The entities are returned in the order of the input list (#1005)
    gpd = pytest.importorskip('geopandas')
    shpg = pytest.importorskip('shapely.geometry')

    if version == '62':
        col = 'RGIId'
        ids = {'11': ['RGI60-11.00001', 'RGI60-11.00002', 'RGI60-11.00003'],
               '01': ['RGI60-01.00001', 'RGI60-01.00002']}
    else:
        col = 'rgi_id'
        ids = {'11': [f'RGI2000-v7.0-G-11-0000{i}' for i in range(1, 4)],
               '01': [f'RGI2000-v7.0-G-01-0000{i}' for i in range(1, 3)]}

    files = {}
    for reg, reg_ids in ids.items():
        geoms = [shpg.Point(i, i).buffer(0.1) for i in range(len(reg_ids))]
        df = gpd.GeoDataFrame({col: reg_ids}, geometry=geoms, crs='EPSG:4326')
        files[reg] = str(tmp_path / f'{reg}_region.shp')
        df.to_file(files[reg])

    def fake_region_file(region, version=None, reset=False):
        return files[region]

    monkeypatch.setattr(_downloads, 'get_rgi_region_file', fake_region_file)

    # Across regions and not sorted within a region
    rgi_ids = [ids['11'][2], ids['01'][1], ids['11'][0], ids['01'][0]]
    out = utils.get_rgi_glacier_entities(rgi_ids, version=version)
    assert out[col].tolist() == rgi_ids
    assert out.crs == 'EPSG:4326'

    with pytest.raises(RuntimeError):
        utils.get_rgi_glacier_entities(rgi_ids + [ids['11'][1][:-1] + '9'],
                                       version=version)


class TestFakeDownloads:

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.dldir = str(tmp_path)

        # Get the path to the file before we mess around
        self.dem3_testfile = utils.get_demo_file('T10.zip')

        cfg.initialize()
        cfg.PATHS['dl_cache_dir'] = os.path.join(self.dldir, 'dl_cache')
        cfg.PATHS['working_dir'] = os.path.join(self.dldir, 'wd')
        cfg.PATHS['tmp_dir'] = os.path.join(self.dldir, 'extract')
        cfg.PATHS['rgi_dir'] = os.path.join(self.dldir, 'rgi_test')
        self.reset_dir()

    def reset_dir(self):
        if os.path.exists(self.dldir):
            shutil.rmtree(self.dldir)
        utils.mkdir(self.dldir)
        utils.mkdir(cfg.PATHS['dl_cache_dir'])
        utils.mkdir(cfg.PATHS['working_dir'])
        utils.mkdir(cfg.PATHS['tmp_dir'])
        utils.mkdir(cfg.PATHS['rgi_dir'])

    def test_github_no_internet(self):
        self.reset_dir()
        cache_dir = cfg.CACHE_DIR
        try:
            cfg.CACHE_DIR = os.path.join(self.dldir, 'cache')

            def fake_down(dl_func, cache_path):
                # This should never be called, if it still is assert
                assert False
            with FakeDownloadManager('_call_dl_func', fake_down):
                with pytest.raises(utils.NoInternetException):
                    tmp = cfg.PARAMS['has_internet']
                    cfg.PARAMS['has_internet'] = False
                    try:
                        utils.download_oggm_files()
                    finally:
                        cfg.PARAMS['has_internet'] = tmp
        finally:
            cfg.CACHE_DIR = cache_dir

    def test_rgi(self):

        # Make a fake RGI file
        rgi_dir = os.path.join(self.dldir, 'rgi50')
        utils.mkdir(rgi_dir)
        make_fake_zipdir(os.path.join(rgi_dir, '01_rgi50_Region'),
                         fakefile='test.txt')
        rgi_f = make_fake_zipdir(rgi_dir, fakefile='000_rgi50_manifest.txt')

        def down_check(url, *args, **kwargs):
            expected = ('https://cluster.klima.uni-bremen.de/~oggm/'
                        'rgi/www.glims.org/RGI/rgi50_files/rgi50.zip')
            assert url == expected
            return rgi_f

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            rgi = utils.get_rgi_dir(version='5')

        assert os.path.isdir(rgi)
        assert os.path.exists(os.path.join(rgi, '000_rgi50_manifest.txt'))
        assert os.path.exists(os.path.join(rgi, '01_rgi50_Region', 'test.txt'))

        # Make a fake RGI file
        rgi_dir = os.path.join(self.dldir, 'rgi60')
        utils.mkdir(rgi_dir)
        make_fake_zipdir(os.path.join(rgi_dir, '01_rgi60_Region'),
                         fakefile='01_rgi60_Region.shp')
        rgi_f = make_fake_zipdir(rgi_dir, fakefile='000_rgi60_manifest.txt')

        def down_check(url, *args, **kwargs):
            expected = ('https://cluster.klima.uni-bremen.de/~oggm/'
                        'rgi/www.glims.org/RGI/rgi60_files/rgi60.zip')
            assert url == expected
            return rgi_f

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            rgi = utils.get_rgi_dir(version='6')

        assert os.path.isdir(rgi)
        assert os.path.exists(os.path.join(rgi, '000_rgi60_manifest.txt'))
        assert os.path.exists(os.path.join(rgi, '01_rgi60_Region',
                                           '01_rgi60_Region.shp'))

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            rgi_f = utils.get_rgi_region_file('01', version='6')

        assert os.path.exists(rgi_f)
        assert '01_rgi60_Region.shp' in rgi_f

    def test_rgi_intersects(self):

        # Make a fake RGI file
        rgi_dir = os.path.join(self.dldir, 'RGI_V50_Intersects')
        utils.mkdir(rgi_dir)
        make_fake_zipdir(os.path.join(rgi_dir),
                         fakefile='Intersects_OGGM_Manifest.txt')
        make_fake_zipdir(os.path.join(rgi_dir, '11_rgi50_CentralEurope'),
                         fakefile='intersects_11_rgi50_CentralEurope.shp')
        make_fake_zipdir(os.path.join(rgi_dir, '00_rgi50_AllRegs'),
                         fakefile='intersects_rgi50_AllRegs.shp')
        rgi_f = make_fake_zipdir(rgi_dir)

        def down_check(url, *args, **kwargs):
            expected = (
                "https://cluster.klima.uni-bremen.de/data/rgi/"
                 "RGI_V50_Intersects.zip"
            )
            assert url == expected
            return rgi_f

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            rgi = utils.get_rgi_intersects_dir(version='5')
            utils.get_rgi_intersects_region_file('11', version='5')
            utils.get_rgi_intersects_region_file('00', version='5')

        assert os.path.isdir(rgi)
        assert os.path.exists(os.path.join(rgi,
                                           'Intersects_OGGM_Manifest.txt'))

        # Make a fake RGI file
        rgi_dir = os.path.join(self.dldir, 'RGI_V60_Intersects')
        utils.mkdir(rgi_dir)
        make_fake_zipdir(os.path.join(rgi_dir),
                         fakefile='Intersects_OGGM_Manifest.txt')
        rgi_f = make_fake_zipdir(rgi_dir)

        def down_check(url, *args, **kwargs):
            expected = ('https://cluster.klima.uni-bremen.de/data/rgi/'
                        'RGI_V60_Intersects.zip')
            assert url == expected
            return rgi_f

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            rgi = utils.get_rgi_intersects_dir(version='6')

        assert os.path.isdir(rgi)
        assert os.path.exists(os.path.join(rgi,
                                           'Intersects_OGGM_Manifest.txt'))

    @pytest.mark.parametrize(
        "source, patched, zip_name, fakefile, lon, lat, expected_url",
        [
            (
                "SRTM",
                "_progress_urlretrieve",
                "srtm_39_03",
                "srtm_39_03.tif",
                [11.3, 11.3],
                [47.1, 47.1],
                "http://srtm.csi.cgiar.org/wp-content/uploads/files/"
                "srtm_5x5/TIFF/srtm_39_03.zip",
            ),
            (
                "NASADEM",
                "_progress_urlretrieve",
                "NASADEM_HGT_n47e011",
                "n47e011.hgt",
                [11.3, 11.3],
                [47.1, 47.1],
                "https://e4ftl01.cr.usgs.gov/MEASURES/NASADEM_HGT.001/"
                "2000.02.11/NASADEM_HGT_n47e011.zip",
            ),
            (
                "ASTER",
                "download_with_authentication",
                "ASTGTMV003_S88W121",
                "ASTGTMV003_S89W121_dem.tif",
                [-120.2, -120.2],
                [-88.1, -88.9],
                "https://e4ftl01.cr.usgs.gov/ASTT/ASTGTM.003/"
                "2000.03.01/ASTGTMV003_S89W121.zip",
            ),
            (
                "TANDEM",
                "download_with_authentication",
                "TDM1_DEM__30_N60W146",
                "TDM1_DEM__30_N60W146.tif",
                [-145.2, -145.3],
                [60.1, 60.9],
                "https://download.geoservice.dlr.de/TDM90/files/DEM/"
                "N60/W140/TDM1_DEM__30_N60W146.zip",
            ),
        ],
        ids=["srtm", "nasadem", "aster", "tandem"],
    )
    def test_fake_zip_topo(
        self, monkeypatch, source, patched, zip_name, fakefile, lon, lat, expected_url
    ):
        tf = make_fake_zipdir(os.path.join(self.dldir, zip_name), fakefile=fakefile)

        def down_check(url, *args, **kwargs):
            assert url == expected_url
            return tf

        monkeypatch.setattr(_downloads, patched, down_check)
        of, out_source = utils.get_topo_file(lon, lat, source=source)

        assert os.path.exists(of[0])
        assert out_source == source

    @pytest.mark.parametrize(
        "source, lon, lat, kwargs, expected_url",
        [
            (
                "MAPZEN",
                [-120.2, -120.2],
                [76.8, 76.8],
                {"dx_meter": 100},
                "http://s3.amazonaws.com/elevation-tiles-prod/geotiff/10/170/160.tif",
            ),
            (
                "ALASKA",
                [-140.428, -140.428],
                [60.177, 60.177],
                {},
                "https://cluster.klima.uni-bremen.de/~oggm/dem/"
                "Alaska_albers_V3/008_004_Alaska_albers_V3/"
                "008_004_Alaska_albers_V3.tif",
            ),
        ],
        ids=["mapzen", "alaska"],
    )
    def test_fake_tif_topo(self, monkeypatch, source, lon, lat, kwargs, expected_url):
        tf = touch(os.path.join(self.dldir, "file.tif"))

        def down_check(url, *args, **kwargs):
            assert url == expected_url
            return tf

        monkeypatch.setattr(_downloads, "_progress_urlretrieve", down_check)
        of, out_source = utils.get_topo_file(lon, lat, source=source, **kwargs)

        assert os.path.exists(of[0])
        assert out_source == source

    @pytest.mark.parametrize(
        "source, expected_name",
        [
            ("RAMP", "AntarcticDEM_wgs84.tif"),
            ("GIMP", "gimpdem_90m_v01.1.tif"),
        ],
        ids=["ramp", "gimp"],
    )
    def test_fake_cluster_topo(self, monkeypatch, source, expected_name):

        def down_check(url, *args, **kwargs):
            assert url == expected_name
            return "yo"

        monkeypatch.setattr(_downloads, "_download_topo_file_from_cluster", down_check)
        of, out_source = utils.get_topo_file(
            [-120.2, -120.2], [-88, -88], source=source
        )

        assert of[0] == "yo"
        assert out_source == source

    def test_dem3(self):

        def down_check(url, *args, **kwargs):
            expected = 'http://viewfinderpanoramas.org/dem3/T10.zip'
            assert url == expected
            return self.dem3_testfile

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            of, source = utils.get_topo_file([-120.2, -120.2], [76.8, 76.8],
                                             source='DEM3')

        assert os.path.exists(of[0])
        assert source == 'DEM3'

        def down_check(url, *args, **kwargs):
            expected = ('https://cluster.klima.uni-bremen.de/~oggm/dem/'
                        'DEM3_MERGED/ISL.tif')
            assert url == expected
            return self.dem3_testfile

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            of, source = utils.get_topo_file(-22.26, 66.16, source='DEM3')

        assert os.path.exists(of[0])
        assert source == 'DEM3'

    def test_aw3d30(self):

        # Make a fake topo file
        deep_path = os.path.join(self.dldir, 'N049W006', 'N049W006')
        utils.mkdir(deep_path)
        upper_path = os.path.dirname(deep_path)
        fakefile = os.path.join(deep_path, 'N049W006_AVE_DSM.tif')
        tf = make_fake_zipdir(upper_path, fakefile=fakefile,
                              archive='gztar', extension='.tar.gz')

        def down_check(url, *args, **kwargs):
            expected = ('ftp://ftp.eorc.jaxa.jp/pub/ALOS/ext1/AW3D30/'
                        'release_v1804/N045W010/N049W006.tar.gz')
            assert expected == url
            return tf

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            of, source = utils.get_topo_file([-5.3, -5.2], [49.5, 49.6],
                                             source='AW3D30')

        assert os.path.exists(of[0])
        assert source == 'AW3D30'

    def test_rema(self):

        # Make a fake topo file
        tf = touch(os.path.join(self.dldir, 'file.tif'))

        def down_check(url, *args, **kwargs):
            expected = ('https://cluster.klima.uni-bremen.de/~oggm/dem/'
                        'REMA_100m_v1.1/'
                        '40_10_100m_v1.1/40_10_100m_v1.1_reg_dem.tif')
            assert expected == url
            return tf

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            of, source = utils.get_topo_file(-65., -69., source='REMA')

        assert os.path.exists(of[0])
        assert source == 'REMA'

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            of, source = utils.get_topo_file([-65.1, -65.],
                                             [-69.1, -69.],
                                             source='REMA')

        assert os.path.exists(of[0])
        assert source == 'REMA'

    def test_arcticdem(self):

        # Make a fake topo file
        tf = touch(os.path.join(self.dldir, 'file.tif'))

        def down_check(url, *args, **kwargs):
            expected = ('https://cluster.klima.uni-bremen.de/~oggm/dem/'
                        'ArcticDEM_100m_v3.0/'
                        '14_52_100m_v3.0/14_52_100m_v3.0_reg_dem.tif')
            assert expected == url
            return tf

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            of, source = utils.get_topo_file(-21.93, 64.13, source='ARCTICDEM')

        assert os.path.exists(of[0])
        assert source == 'ARCTICDEM'

        with FakeDownloadManager('_progress_urlretrieve', down_check):
            of, source = utils.get_topo_file([-21.93, -21.92],
                                             [64.13, 64.14],
                                             source='ARCTICDEM')

        assert os.path.exists(of[0])
        assert source == 'ARCTICDEM'

    def test_tandem_invalid(self):
        # If the TanDEM-X tile does not exist, a invalid file is created.
        # See https://github.com/OGGM/oggm/issues/893 for more details

        # Make a fake topo file
        tf = {'TDM1_DEM__30_N60W144.zip':
              make_fake_zipdir(os.path.join(self.dldir,
                                            'TDM1_DEM__30_N60W144'),
                               fakefile='TDM1_DEM__30_N60W146.tif'),
              'TDM1_DEM__30_N60W145.zip':
              touch(os.path.join(self.dldir, 'TDM1_DEM__30_N60W145.zip')),
              'TDM1_DEM__30_N60W146.zip':
              make_fake_zipdir(os.path.join(self.dldir,
                                            'TDM1_DEM__30_N60W146'),
                               fakefile='TDM1_DEM__30_N60W146.tif')
              }

        def down_check(url, *args, **kwargs):
            file = tf.get(url.split('/')[-1])
            assert file is not None

            expect = 'https://download.geoservice.dlr.de/TDM90/files/DEM/N60/W140/'
            expect += file.split('/')[-1].replace('tif', '.zip')
            assert url == expect

            return file

        with FakeDownloadManager('download_with_authentication', down_check):
            of, source = utils.get_topo_file([-144.1, -143.9], [60.5, 60.6],
                                             source='TANDEM')

        assert len(of) == 2
        assert os.path.exists(of[0])
        assert os.path.exists(of[1])
        assert source == 'TANDEM'

        # check files
        files = [os.path.basename(f) for f in of]
        assert 'TDM1_DEM__30_N60W144_DEM.tif' in files
        assert 'TDM1_DEM__30_N60W146_DEM.tif' in files
        assert 'TDM1_DEM__30_N60W145_DEM.tif' not in files


class TestDataFiles:

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.dldir = str(tmp_path)
        cfg.initialize()
        cfg.PATHS['dl_cache_dir'] = os.path.join(self.dldir, 'dl_cache')
        cfg.PATHS['working_dir'] = os.path.join(self.dldir, 'wd')
        cfg.PATHS['tmp_dir'] = os.path.join(self.dldir, 'extract')
        self.reset_dir()

    def reset_dir(self):
        if os.path.exists(self.dldir):
            shutil.rmtree(self.dldir)
        utils.mkdir(cfg.PATHS['dl_cache_dir'])
        utils.mkdir(cfg.PATHS['working_dir'])
        utils.mkdir(cfg.PATHS['tmp_dir'])

    def test_download_demo_files(self):

        f = utils.get_demo_file('Hintereisferner_RGI5.shp')
        assert os.path.exists(f)

        sh = salem.read_shapefile(f)
        assert hasattr(sh, 'geometry')

        # Data files
        cfg.initialize()

        lf, df = utils.get_wgms_files()
        assert os.path.exists(df)

        lf = utils.get_glathida_file()
        assert os.path.exists(lf)

    def test_file_extractor(self):

        tmp_file = os.path.join(cfg.PATHS['working_dir'], 'f.nc')
        touch(tmp_file)

        # writing file to a zipfile
        tmp_comp = os.path.join(cfg.PATHS['working_dir'], 'f.nc.zip')
        import zipfile
        with zipfile.ZipFile(tmp_comp, 'w') as zip:
            zip.write(tmp_file, arcname='f.nc')
        of = utils.file_extractor(tmp_comp)
        assert 'f.nc' in of
        assert os.path.isfile(of)
        os.remove(of)

        # writing file to a gzip
        tmp_comp = os.path.join(cfg.PATHS['working_dir'], 'f.nc.gz')
        import gzip
        with gzip.GzipFile(tmp_comp, 'w') as zip:
            with open(tmp_file, 'rb') as f_in:
                shutil.copyfileobj(f_in, zip)
        of = utils.file_extractor(tmp_comp)
        assert 'f.nc' in of
        assert os.path.isfile(of)
        os.remove(of)

        # writing file to a tar.gz
        tmp_comp = os.path.join(cfg.PATHS['working_dir'], 'f.nc.tar.gz')
        with tarfile.open(tmp_comp, 'w:gz') as zip:
            zip.add(tmp_file, arcname='f.nc')
        of = utils.file_extractor(tmp_comp)
        assert 'f.nc' in of
        assert os.path.isfile(of)
        os.remove(of)

        # Raise error if nothing to extract
        with pytest.raises(InvalidParamsError):
            utils.file_extractor(tmp_file)

    def test_file_extractor_leaves_no_partial_file(self):
        # a truncated archive fails half way through the extraction: no
        # partial file may be left, or the next call would return it
        tmp_file = os.path.join(cfg.PATHS['working_dir'], 'ftrunc.nc')
        with open(tmp_file, 'wb') as f:
            f.write(np.random.default_rng(0).bytes(2**20))
        tmp_comp = tmp_file + '.bz2'
        with open(tmp_file, 'rb') as f_in, bz2.open(tmp_comp, 'wb') as f:
            shutil.copyfileobj(f_in, f)
        with open(tmp_comp, 'r+b') as f:
            f.truncate(os.path.getsize(tmp_comp) // 2)

        with pytest.raises(EOFError):
            utils.file_extractor(tmp_comp)
        tmpdir = cfg.PATHS['tmp_dir']
        assert not glob.glob(os.path.join(tmpdir, '*ftrunc.nc*'))

    def test_get_dataframe_from_file(self):
        wd = cfg.PATHS["working_dir"]
        df_orig = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})

        csv_path = os.path.join(wd, "test.csv")
        df_orig.to_csv(csv_path, index=False)
        df = _downloads.get_dataframe_from_file(csv_path)
        pd.testing.assert_frame_equal(df, df_orig)

        parquet_path = os.path.join(wd, "test.parquet")
        df_orig.to_parquet(parquet_path, engine="pyarrow", index=False)
        df = _downloads.get_dataframe_from_file(parquet_path)
        pd.testing.assert_frame_equal(df, df_orig)

        with pytest.raises(NotImplementedError):
            _downloads.get_dataframe_from_file(os.path.join(wd, "test.nc"))

        # TODO: Remove once HDF files are no longer available on oggm-sample-data
        # Kept last as importorskip aborts the rest of the test when pytables
        # (an optional dependency) is not installed.
        pytest.importorskip("tables")
        hdf_path = os.path.join(wd, "test.hdf")
        df_orig.to_hdf(hdf_path, key="df")
        with pytest.warns(DeprecationWarning, match="hdf"):
            df = _downloads.get_dataframe_from_file(hdf_path)
        pd.testing.assert_frame_equal(df, df_orig)

    @pytest.mark.slow
    def test_get_geodetic_mb_dataframe(self):

        df = utils.get_geodetic_mb_dataframe(rgi_version='62')
        assert df.index[0].startswith('RGI60-')
        # RGI6 is used without a version, which will be required
        with pytest.warns(FutureWarning, match='RGI version'):
            df = utils.get_geodetic_mb_dataframe()
        assert df.index[0].startswith('RGI60-')

        df = utils.get_geodetic_mb_dataframe(rgi_version='70G')
        assert df.index[0].startswith('RGI2000-v7.0-G-')

        with pytest.raises(NotImplementedError):
            utils.get_geodetic_mb_dataframe(rgi_version='70C')

    @pytest.mark.parametrize(
        "lon_ex, lat_ex, expected",
        [
            ([-112, -112], [57, 57], ["14_01"]),
            ([-72, -73], [-52, -53], ["22_23"]),
            ([6, 14], [41, 48], sorted(["39_04", "38_03", "38_04", "39_03"])),
        ],
        ids=["canada", "patagonia", "alps"],
    )
    def test_srtm_zone(self, lon_ex, lat_ex, expected):
        assert utils.srtm_zone(lon_ex=lon_ex, lat_ex=lat_ex) == expected

    @pytest.mark.parametrize(
        "lon_ex, lat_ex, expected",
        [
            (
                [-112.1, -112.1],
                [-57.1, -57.1],
                ["S58/W110/TDM1_DEM__30_S58W113"],
            ),
            ([71, 71], [52, 52], ["N52/E070/TDM1_DEM__30_N52E071"]),
            ([71, 71], [62, 62], ["N62/E070/TDM1_DEM__30_N62E070"]),
            ([71, 71], [-82.1, -82.1], ["S83/E060/TDM1_DEM__30_S83E068"]),
            (
                [-1.3, 1.4],
                [-1.3, 1.4],
                sorted(
                    [
                        "N00/E000/TDM1_DEM__30_N00E000",
                        "N00/E000/TDM1_DEM__30_N00E001",
                        "N00/W000/TDM1_DEM__30_N00W001",
                        "N00/W000/TDM1_DEM__30_N00W002",
                        "N01/E000/TDM1_DEM__30_N01E000",
                        "N01/E000/TDM1_DEM__30_N01E001",
                        "N01/W000/TDM1_DEM__30_N01W001",
                        "N01/W000/TDM1_DEM__30_N01W002",
                        "S01/E000/TDM1_DEM__30_S01E000",
                        "S01/E000/TDM1_DEM__30_S01E001",
                        "S01/W000/TDM1_DEM__30_S01W001",
                        "S01/W000/TDM1_DEM__30_S01W002",
                        "S02/E000/TDM1_DEM__30_S02E000",
                        "S02/E000/TDM1_DEM__30_S02E001",
                        "S02/W000/TDM1_DEM__30_S02W001",
                        "S02/W000/TDM1_DEM__30_S02W002",
                    ]
                ),
            ),
            # Tile widths change with latitude: three tiles, W145 in the middle
            (
                [-144.1, -143.9],
                [60.5, 60.6],
                [
                    "N60/W140/TDM1_DEM__30_N60W144",
                    "N60/W140/TDM1_DEM__30_N60W145",
                    "N60/W140/TDM1_DEM__30_N60W146",
                ],
            ),
        ],
        ids=["s58", "n52", "n62-wide", "s83-wide", "equator-16", "alaska-3"],
    )
    def test_tandem_zone(self, lon_ex, lat_ex, expected):
        assert utils.tandem_zone(lon_ex=lon_ex, lat_ex=lat_ex) == expected

    @pytest.mark.parametrize(
        "lon_ex, lat_ex, expected",
        [
            ([137.5, 137.5], [-72.5, -72.5], ["ASTGTMV003_S73E137"]),
            ([-95.5, -95.5], [30.5, 30.5], ["ASTGTMV003_N30W096"]),
            (
                [-96.5, -94.5],
                [30.5, 30.5],
                [
                    "ASTGTMV003_N30W095",
                    "ASTGTMV003_N30W096",
                    "ASTGTMV003_N30W097",
                ],
            ),
        ],
        ids=["antarctica", "texas", "texas-3"],
    )
    def test_aster_zone(self, lon_ex, lat_ex, expected):
        assert utils.aster_zone(lon_ex=lon_ex, lat_ex=lat_ex) == expected

    @pytest.mark.parametrize(
        "lon_ex, lat_ex, expected",
        [
            ([137.5, 137.5], [-72.5, -72.5], ["s73e137"]),
            ([-95.5, -95.5], [30.5, 30.5], ["n30w096"]),
            ([-96.5, -94.5], [30.5, 30.5], ["n30w095", "n30w096", "n30w097"]),
        ],
        ids=["antarctica", "texas", "texas-3"],
    )
    def test_nasadem_zone(self, lon_ex, lat_ex, expected):
        assert utils.nasadem_zone(lon_ex=lon_ex, lat_ex=lat_ex) == expected

    @pytest.mark.parametrize(
        "lon_ex, lat_ex, kwargs, expected",
        [
            ([137.5, 137.5], [45, 45], {"zoom": 10}, ["10/903/368.tif"]),
            ([137.5, 137.5], [45, 45], {"dx_meter": 110}, ["10/903/368.tif"]),
            ([137.5, 137.5], [-45, -45], {"zoom": 10}, ["10/903/655.tif"]),
            ([137.5, 137.5], [-45, -45], {"dx_meter": 110}, ["10/903/655.tif"]),
        ],
        ids=["north-zoom", "north-dx", "south-zoom", "south-dx"],
    )
    def test_mapzen_zone(self, lon_ex, lat_ex, kwargs, expected):
        assert (
            utils.mapzen_zone(lon_ex=lon_ex, lat_ex=lat_ex, **kwargs)
            == expected
        )

    def test_mapzen_zone_min_zoom(self):
        dx = 200
        for lat in np.arange(10) * 10:
            z = utils.mapzen_zone(lon_ex=[137.5, 137.5], lat_ex=[lat, lat],
                                  dx_meter=dx)
            assert int(z[0].split('/')[0]) > 9
            z = utils.mapzen_zone(lon_ex=[181, 181], lat_ex=[-lat, -lat],
                                  dx_meter=dx)
            assert int(z[0].split('/')[0]) > 9

    @pytest.mark.parametrize(
        "lon_ex, lat_ex, expected",
        [
            (-22.26, 66.16, ["ISL"]),
            (17, 80, ["SVALBARD"]),
            (-8, 71, ["JANMAYEN"]),
            (60, 80, ["FJ"]),
            (-7, 62, ["FAR"]),
            (19, 74.5, ["BEAR"]),
            (-1, 60.5, ["SHL"]),
            (-30.733021, 82.930238, ["GL-North"]),
            (-52, 70, ["GL-West"]),
            (-43, 60, ["GL-South"]),
            (-24.7, 69.8, ["GL-East"]),
            (-127.592802, -74.479523, ["01-15"]),
            (-60.648126, -72.383226, ["16-30"]),
            (65.482151, -67.993527, ["31-45"]),
            (166.878916, -71.670896, ["46-60"]),
            ([-179.0, -178.0], [65.0, 65.0], ["Q01"]),
            ([107, 107], [69, 69], ["R48"]),
            (
                [6, 14],
                [41, 48],
                sorted(
                    [
                        "K31",
                        "K32",
                        "K33",
                        "L31",
                        "L32",
                        "L33",
                        "M31",
                        "M32",
                        "M33",
                    ]
                ),
            ),
        ],
        ids=[
            "isl",
            "svalbard",
            "janmayen",
            "fj",
            "far",
            "bear",
            "shl",
            "gl-north",
            "gl-west",
            "gl-south",
            "gl-east",
            "ant-01-15",
            "ant-16-30",
            "ant-31-45",
            "ant-46-60",
            "tile-q01",
            "tile-r48",
            "alps",
        ],
    )
    def test_dem3_viewpano_zone(self, lon_ex, lat_ex, expected):
        assert utils.dem3_viewpano_zone(lon_ex, lat_ex) == expected

    @pytest.mark.parametrize(
        "lon_ex, lat_ex, source, expected",
        [
            (
                [-77.6, -77.3],
                [-9.8, -9.5],
                "COPDEM90",
                [
                    (
                        "https://opentopography.s3.sdsc.edu/raster/COP90/COP90_hh/"
                        "Copernicus_DSM_30_S10_00_W078_00_DEM.tif",
                        "Copernicus_DSM_30_S10_00_W078_00_DEM",
                    )
                ],
            ),
            (
                [-77.6, -77.3],
                [-9.8, -9.5],
                "COPDEM30",
                [
                    (
                        "https://opentopography.s3.sdsc.edu/raster/COP30/COP30_hh/"
                        "Copernicus_DSM_10_S10_00_W078_00_DEM.tif",
                        "Copernicus_DSM_10_S10_00_W078_00_DEM",
                    )
                ],
            ),
            (
                [7.89, 8.12],
                [46.37, 46.59],
                "COPDEM90",
                [
                    (
                        "https://opentopography.s3.sdsc.edu/raster/COP90/COP90_hh/"
                        "Copernicus_DSM_30_N46_00_E007_00_DEM.tif",
                        "Copernicus_DSM_30_N46_00_E007_00_DEM",
                    ),
                    (
                        "https://opentopography.s3.sdsc.edu/raster/COP90/COP90_hh/"
                        "Copernicus_DSM_30_N46_00_E008_00_DEM.tif",
                        "Copernicus_DSM_30_N46_00_E008_00_DEM",
                    ),
                ],
            ),
            (
                [7.89, 8.12],
                [46.37, 46.59],
                "COPDEM30",
                [
                    (
                        "https://opentopography.s3.sdsc.edu/raster/COP30/COP30_hh/"
                        "Copernicus_DSM_10_N46_00_E007_00_DEM.tif",
                        "Copernicus_DSM_10_N46_00_E007_00_DEM",
                    ),
                    (
                        "https://opentopography.s3.sdsc.edu/raster/COP30/COP30_hh/"
                        "Copernicus_DSM_10_N46_00_E008_00_DEM.tif",
                        "Copernicus_DSM_10_N46_00_E008_00_DEM",
                    ),
                ],
            ),
        ],
        ids=["cop90-1tile", "cop30-1tile", "cop90-2tiles", "cop30-2tiles"],
    )
    def test_copdem_zone(self, lon_ex, lat_ex, source, expected):
        assert utils.copdem_zone(lon_ex, lat_ex, source) == expected

    def test_is_dem_source_available(self):
        assert utils.is_dem_source_available('SRTM', [11, 11], [47, 47])
        assert utils.is_dem_source_available('GIMP', [-25, -25], [71, 71])
        assert not utils.is_dem_source_available('GIMP', [11, 11], [47, 47])
        assert utils.is_dem_source_available('ARCTICDEM', [-25, -25], [71, 71])
        assert utils.is_dem_source_available('RAMP', [-25, -25], [-71, -71])
        assert utils.is_dem_source_available('REMA', [-25, -25], [-71, -71])
        assert not utils.is_dem_source_available('AW3D30', [5, 5], [-60, -60])

        for s in ['TANDEM', 'AW3D30', 'MAPZEN', 'DEM3', 'ASTER', 'AW3D30']:
            assert utils.is_dem_source_available(s, [11, 11], [47, 47])

    def test_lrufilecache(self):

        f1 = os.path.join(self.dldir, 'f1.txt')
        f2 = os.path.join(self.dldir, 'f2.txt')
        f3 = os.path.join(self.dldir, 'f3.txt')
        open(f1, 'a').close()
        open(f2, 'a').close()
        open(f3, 'a').close()

        assert os.path.exists(f1)
        lru = utils.LRUFileCache(maxsize=2)
        lru.append(f1)
        assert os.path.exists(f1)
        lru.append(f2)
        assert os.path.exists(f1)
        lru.append(f3)
        assert not os.path.exists(f1)
        assert os.path.exists(f2)
        lru.append(f2)
        assert os.path.exists(f2)

        open(f1, 'a').close()
        lru = utils.LRUFileCache(l0=[f2, f3], maxsize=2)
        assert os.path.exists(f1)
        assert os.path.exists(f2)
        assert os.path.exists(f3)
        lru.append(f1)
        assert os.path.exists(f1)
        assert not os.path.exists(f2)
        assert os.path.exists(f3)

    def test_lruhandler(self):

        # initiate some files in empty directory
        self.reset_dir()

        foo = []
        bar = []
        for i, e in itertools.product(range(1, 4), ['foo', 'bar']):
            f = os.path.join(self.dldir, 'f{}.{}'.format(i, e))
            open(f, 'a').close()
            (foo.append(f) if e == 'foo' else bar.append(f))
            time.sleep(0.1)

        # init handler for dldir and ending 'foo'
        lru_foo1 = cfg.get_lru_handler(self.dldir, ending='.foo')
        # no maxsize specified: use default
        assert lru_foo1.maxsize == cfg.PARAMS['lru_maxsize']
        # all files should exist
        assert all([os.path.exists(f) for f in foo])

        # init handler for dldir and ending bar
        cfg.get_lru_handler(self.dldir, maxsize=3, ending='.bar')
        # all files should exist
        assert all([os.path.exists(b) for b in bar])

        # update foo handler, decreasing maxsize should delete first file
        lru_foo2 = cfg.get_lru_handler(self.dldir, maxsize=2, ending='.foo')
        assert not os.path.exists(foo[0])
        assert os.path.exists(foo[1])
        assert os.path.exists(foo[2])
        # but this should be the same handler instance as above
        assert lru_foo1 is lru_foo2
        lru_foo2.append('tessst')

        lru_foo3 = cfg.get_lru_handler(self.dldir, ending='.foo')
        assert 'tessst' in lru_foo1.files
        assert 'tessst' in lru_foo2.files
        assert 'tessst' in lru_foo3.files

        assert lru_foo1.maxsize == 2

        # And bar files should not be affected by decreased cache size of foo
        assert all([os.path.exists(b) for b in bar])

    # Zones that exist and are small enough to download
    @pytest.mark.parametrize(
        "dl_func, zone",
        [
            pytest.param(
                "_download_srtm_file",
                "68_11",
                marks=pytest.mark.download,
                id="srtm",
            ),
            pytest.param(
                "_download_nasadem_file",
                "n01e119",
                marks=pytest.mark.download,
                id="nasadem",
            ),
            pytest.param(
                "_download_tandem_file",
                "N47/E010/TDM1_DEM__30_N47E011",
                marks=[pytest.mark.download, pytest.mark.creds],
                id="tandem",
            ),
            pytest.param(
                "_download_copdem_file",
                "https://opentopography.s3.sdsc.edu/raster/COP90/"
                "COP90_hh/Copernicus_DSM_30_S10_00_W078_00_DEM.tif",
                marks=pytest.mark.download,
                id="copdem",
            ),
            pytest.param(
                "_download_aster_file",
                "ASTGTMV003_S73E137",
                marks=pytest.mark.creds,
                id="aster",
            ),
            pytest.param(
                "_download_mapzen_file",
                "10/903/368.tif",
                marks=pytest.mark.download,
                id="mapzen",
            ),
            pytest.param(
                "_download_dem3_viewpano",
                "L32",
                marks=pytest.mark.download,
                id="dem3-L32",
            ),
            pytest.param(
                "_download_dem3_viewpano",
                "U44",
                marks=pytest.mark.download,
                id="dem3-U44",
            ),
            pytest.param(
                "_download_aw3d30_file",
                "N000E105/N002E107",
                marks=pytest.mark.download,
                id="aw3d30-N000E105",
            ),
            pytest.param(
                "_download_aw3d30_file",
                "S085W050/S081W048",
                marks=pytest.mark.download,
                id="aw3d30-S085W050",
            ),
        ],
    )
    def test_dem_download(self, dl_func, zone):
        dl_func = getattr(_downloads, dl_func)
        assert os.path.exists(dl_func(zone))
        assert os.path.exists(dl_func(zone))

    # Zones that don't exist
    @pytest.mark.parametrize(
        "dl_func, zone",
        [
            pytest.param(
                "_download_srtm_file",
                "41_20",
                marks=pytest.mark.download,
                id="srtm",
            ),
            pytest.param(
                "_download_nasadem_file",
                "n80w100",
                marks=pytest.mark.download,
                id="nasadem",
            ),
            pytest.param(
                "_download_tandem_file",
                "N47/E010/TDM1_DEM__30_NxxExxx",
                marks=[pytest.mark.download, pytest.mark.creds],
                id="tandem",
            ),
            pytest.param(
                "_download_aster_file",
                "ASTGTMV003_S99E010",
                marks=pytest.mark.creds,
                id="aster",
            ),
            pytest.param(
                "_download_dem3_viewpano",
                "dummy",
                marks=pytest.mark.download,
                id="dem3",
            ),
        ],
    )
    def test_dem_download_fails(self, dl_func, zone):
        assert getattr(_downloads, dl_func)(zone) is None

    @pytest.mark.download
    def test_gimp(self):
        fp, z = utils.get_topo_file([-25], [72], source='GIMP')
        assert os.path.exists(fp[0])
        assert z == 'GIMP'

    @pytest.mark.download
    def test_iceland(self):
        fp, z = utils.get_topo_file([-20, -20], [65, 65], source='DEM3')
        assert os.path.exists(fp[0])

    @pytest.mark.download
    def test_download_histalp(self):

        from oggm.shop.histalp import get_histalp_file
        of = get_histalp_file('tmp')
        assert os.path.exists(of)
        of = get_histalp_file('pre')
        assert os.path.exists(of)

    @pytest.mark.download
    @pytest.mark.parametrize(
        "version, rel_shp",
        [
            ("5", "01_rgi50_Alaska/01_rgi50_Alaska.shp"),
            ("6", "01_rgi60_Alaska/01_rgi60_Alaska.shp"),
            ("61", "01_rgi61_Alaska/01_rgi61_Alaska.shp"),
        ],
        ids=["rgi5", "rgi6", "rgi61"],
    )
    def test_download_rgi(self, version, rel_shp, monkeypatch):
        monkeypatch.setitem(
            cfg.PATHS, "rgi_dir", os.path.join(self.dldir, "rgi_extract")
        )
        of = utils.get_rgi_dir(version=version)
        assert os.path.exists(os.path.join(of, rel_shp))

    @pytest.mark.download
    @pytest.mark.parametrize(
        "version, rel_shp",
        [
            ("6", "01_rgi60_Alaska/intersects_01_rgi60_Alaska.shp"),
            ("61", "01_rgi61_Alaska/intersects_01_rgi61_Alaska.shp"),
        ],
        ids=["rgi60", "rgi61"],
    )
    def test_download_rgi_intersects(self, version, rel_shp, monkeypatch):
        monkeypatch.setitem(
            cfg.PATHS, "rgi_dir", os.path.join(self.dldir, "rgi_extract")
        )
        of = utils.get_rgi_intersects_dir(version=version)
        assert os.path.exists(os.path.join(of, rel_shp))

    @pytest.mark.download
    def test_download_aw3d30_fails(self):
        from oggm.utils._downloads import _download_aw3d30_file
        from urllib.error import URLError

        # this zone does not exist
        zone = 'N000E005/N000E005'
        with pytest.raises(URLError):
            _download_aw3d30_file(zone)

    @pytest.mark.download
    def test_from_prepro(self):

        # Read in the RGI file
        rgi_file = utils.get_demo_file('rgi_oetztal.shp')
        rgidf = gpd.read_file(rgi_file)
        rgidf['RGIId'] = [rid.replace('RGI50', 'RGI60')
                          for rid in rgidf.RGIId]

        # Go - initialize working directories
        gdirs = workflow.init_glacier_directories(rgidf.iloc[:2],
                                                  from_prepro_level=1,
                                                  prepro_rgi_version='61',
                                                  prepro_border=20)
        n_intersects = 0
        for gdir in gdirs:
            assert gdir.has_file('dem')
            n_intersects += gdir.has_file('intersects')
        assert n_intersects > 0
        workflow.execute_entity_task(tasks.glacier_masks, gdirs)


class TestSkyIsFalling:

    def test_projplot(self):

        # this caused many problems on Linux Mint distributions
        # this is just to be sure that on your system, everything is fine
        import pyproj
        import matplotlib.pyplot as plt

        pyproj.Proj(proj='latlong', datum='WGS84')
        plt.figure()
        plt.close()

        srs = ('+units=m +proj=lcc +lat_1=29.0 +lat_2=29.0 '
               '+lat_0=29.0 +lon_0=89.8')

        proj_out = pyproj.Proj("EPSG:4326", preserve_units=True)
        proj_in = pyproj.Proj(srs, preserve_units=True)

        from salem.gis import transform_proj
        lon, lat = transform_proj(proj_in, proj_out, -2235000, -2235000)
        np.testing.assert_allclose(lon, 70.75731, atol=1e-5)


class TestELAComputation:

    @pytest.fixture(autouse=True)
    def _hef(self, hef_gdir, class_case_dir):
        self.hef_gdir = hef_gdir
        # compile_ela writes into working_dir, which init_hef points to
        # at the shared base
        cfg.PATHS['working_dir'] = class_case_dir

    def test_computing_ela(self):
        from oggm.core.massbalance import MonthlyTIModel, compute_ela

        gdir = self.hef_gdir

        ys = 1990
        ye = 2000
        ELA1 = compute_ela(gdir, ys=ys, ye=ye)
        ELA2 = compute_ela(gdir, ys=ys, ye=ye, temperature_bias=0.5)

        mbmod = MonthlyTIModel(gdir)

        mb = []
        for yr in np.arange(ys, ye):
            height = ELA1[yr]
            mb = np.append(mb, mbmod.get_annual_mb([height], year=yr))

        assert (np.all(np.isfinite(ELA1)))
        assert ([ELA1 < ELA2])
        assert_allclose(np.mean(mb * SEC_IN_YEAR), 0, atol=1e-3)

        for ela in (ELA1, ELA2):
            assert isinstance(ela, pd.Series)
            assert ela.shape == (1 + (ye - ys),)

    def test_compile(self):
        gdir = self.hef_gdir

        ys = 1990
        ye = 2000
        global_tasks.compile_ela(gdir, csv=False, ys=ys, ye=ye)
        global_tasks.compile_ela(gdir, csv=True, ys=ys, ye=ye)

        fpath = os.path.join(cfg.PATHS['working_dir'], 'ELA.csv')
        ela1 = pd.read_csv(fpath, index_col=0)
        ela2 = pd.read_parquet(fpath.replace('.csv', '.parquet'))

        assert_allclose(ela1, ela2, rtol=1e-3)


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    """Points ``cfg.oggm_static_paths`` at a config file in ``tmp_path``.

    ``oggm_static_paths`` writes to the user's home and fills the global
    ``cfg.PATHS``, so redirect the first and restore the second.
    """
    paths = dict(cfg.PATHS)
    params = {k: cfg.PARAMS[k] for k in ("has_internet", "dl_cache_readonly")}
    monkeypatch.setattr(cfg, "CONFIG_FILE", str(tmp_path / ".oggm_config"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for var in (
        "OGGM_DOWNLOAD_CACHE",
        "OGGM_DOWNLOAD_CACHE_RO",
        "OGGM_EXTRACT_DIR",
        "OGGM_RGI_DIR",
    ):
        monkeypatch.delenv(var, raising=False)
    yield tmp_path
    cfg.PATHS.clear()
    cfg.PATHS.update(paths)
    cfg.PARAMS.do_log = False
    cfg.PARAMS.update(params)
    cfg.PARAMS.do_log = True


def _write_config(tmp_path, **extra):
    lines = [f"{k} = {tmp_path / k}" for k in ("dl_cache_dir", "tmp_dir", "rgi_dir")]
    lines += ["dl_cache_readonly = False", "has_internet = True"]
    lines += [f"{k} = {v}" for k, v in extra.items()]
    (tmp_path / ".oggm_config").write_text("\n".join(lines) + "\n")


class TestStaticPaths:
    def test_config_without_test_dir_loads(self, isolated_config):
        _write_config(isolated_config)
        cfg.oggm_static_paths()
        assert cfg.PATHS["tmp_dir"] == str(isolated_config / "tmp_dir")

    def test_config_with_test_dir_loads(self, isolated_config):
        # Configs written before test_dir was dropped still have this key
        _write_config(isolated_config, test_dir=isolated_config / "tests")
        cfg.oggm_static_paths()
        assert cfg.PATHS["tmp_dir"] == str(isolated_config / "tmp_dir")

    def test_new_config_omits_test_dir(self, isolated_config):
        from configobj import ConfigObj

        cfg.oggm_static_paths()
        written = ConfigObj(str(isolated_config / ".oggm_config"))
        assert "tmp_dir" in written
        assert "test_dir" not in written


class TestHefBase:
    def test_non_persistent_hef_gdir_base(self, hef_gdir_base, tmp_path_factory):
        # check that base dirs are not persistent across sessions
        basetemp = str(tmp_path_factory.getbasetemp())
        assert hef_gdir_base.dir.startswith(basetemp)


class TestColumbiaHelpers:

    @pytest.mark.parametrize(
        "init",
        [
            pytest.param(
                lambda **kw: init_columbia_eb("eb", **kw), id="init_columbia_eb"
            ),
            pytest.param(
                init_columbia, id="init_columbia", marks=pytest.mark.slow
            ),
        ],
    )
    def test_builds_in_base_dir(self, init, tmp_path):
        # Builds in a persistent dir are reused by later tests and sessions
        gdir = init(base_dir=str(tmp_path))
        assert gdir.dir.startswith(str(tmp_path))


class TestBuildHelpersRequireBaseDir:

    @pytest.mark.parametrize(
        "init",
        [
            pytest.param(funcs.init_hef, id="init_hef"),
            pytest.param(funcs.init_columbia, id="init_columbia"),
            pytest.param(
                lambda: funcs.init_columbia_eb("eb"), id="init_columbia_eb"
            ),
        ],
    )
    def test_missing_base_dir_raises(self, init):
        # A default would send builds to a dir that outlives the session
        with pytest.raises(TypeError, match="base_dir"):
            init()


class TestCaseDirs:
    """Tests that the case directories are temporary."""

    # Files left in a persistent dir leak into later tests and sessions.
    def test_case_dir_is_temporary(self, case_dir, tmp_path_factory):
        assert case_dir.startswith(str(tmp_path_factory.getbasetemp()))

    def test_class_case_dir_is_temporary(
        self, class_case_dir, tmp_path_factory
    ):
        assert class_case_dir.startswith(str(tmp_path_factory.getbasetemp()))


class TestShapefileTar:

    def test_keeps_siblings(self, tmp_path, hef_gdir):
        """Tarring a shapefile leaves same-stem files of other types alone."""
        rid = hef_gdir.rgi_id
        shutil.copytree(hef_gdir.dir, tmp_path / rid[:-6] / rid[:-3] / rid)
        gdir = oggm.GlacierDirectory(rid, base_dir=str(tmp_path))
        outlines = gdir.read_shapefile('outlines')
        for ext in ('.npz', '.parquet'):
            with open(os.path.join(gdir.dir, 'outlines' + ext), 'w') as f:
                f.write('sibling')

        # write_shapefile writes geoparquet, the v1.6 tar is written by
        # the converter's helper
        from oggm.utils._workflow import _write_shape_to_disk
        _write_shape_to_disk(outlines, gdir.get_filepath('outlines'),
                             to_tar=True)

        for ext in ('.npz', '.parquet'):
            assert os.path.isfile(os.path.join(gdir.dir, 'outlines' + ext))
        tpath = gdir.get_filepath('outlines').replace('.shp', '.tar')
        if cfg.PARAMS['use_compression']:
            tpath += '.gz'
        with tarfile.open(tpath) as tf:
            exts = {os.path.splitext(n)[1] for n in tf.getnames()}
        assert exts <= {'.shp', '.shx', '.dbf', '.prj', '.cpg', '.properties'}
        assert '.shp' in exts
