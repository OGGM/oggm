"""Mass balance models - next generation"""

# Built ins
import bisect
import logging
import os
import inspect
from datetime import date, timedelta
import calendar
from functools import partial
# External libs
import numpy as np
import xarray as xr
import pandas as pd
from numpy.typing import ArrayLike
from scipy.interpolate import interp1d
from scipy import optimize
# Locals
import oggm.cfg as cfg
from oggm.cfg import SEC_IN_YEAR, SEC_IN_DAY
from oggm.utils import (SuperclassMeta, get_geodetic_mb_dataframe,
                        floatyear_to_date, date_to_floatyear, get_demo_file,
                        float_years_timeseries, ncDataset, get_temp_bias_dataframe,
                        hydrodate_to_calendardate, decode_time_axis,
                        clip_min, clip_max, clip_array, clip_scalar,
                        weighted_average_1d, lazy_property, set_array_type, rmsd,
                        get_days_of_year, get_seconds_of_year, get_days_of_month,
                        get_seconds_of_month, ModelSettings, )
from oggm.exceptions import (InvalidWorkflowError, InvalidParamsError,
                             MassBalanceCalibrationError)
from oggm import entity_task, __version__
from oggm.core.centerlines import LOCAL_FACTOR_NAMES

# Module logger
log = logging.getLogger(__name__)

# Maximum number of values (heights x time steps) of the temporary arrays in
# the vectorised get_*_mb_series methods
_MB_SERIES_CHUNK_SIZE = 2_000_000

# Climate relevant global params - not optimised
MB_GLOBAL_PARAMS = ['temp_default_gradient',
                    'temp_use_lapserates_clim',
                    'temp_all_solid',
                    'temp_all_liq',
                    'temp_melt',
                    'prcp_default_gradient',
                    'prcp_gradient_min_fac',
                    'prcp_top_reduction_zfrac',
                    'prcp_top_reduction_fac',
                    'prcp_top_reduction_min_zrange',
                    ]

# The switches of the local factors (see params.cfg), with the name of the
# flowline attribute holding the factors: `use_local_prcp_factors` for
# `local_prcp_factors`, `use_local_melt_f_factors` for
# `local_melt_f_factors`. A calibration done before they existed was done
# without local factors.
LOCAL_FACTOR_SWITCHES = {'use_' + name: name for name in LOCAL_FACTOR_NAMES}
MB_GLOBAL_PARAMS += list(LOCAL_FACTOR_SWITCHES)


def _get_local_factors(heights, fl_id=None, fls=None,
                       use_local_prcp_factors=False,
                       use_local_melt_f_factors=False):
    """The local factors of a mass balance call.

    The factors belong to the grid points of a flowline. They are therefore
    used only if the call says which flowline the heights are for (``fls``
    and ``fl_id``), and if this flowline has them.

    Parameters
    ----------
    heights : array_like
        the heights of the call: the grid points of the flowline
    fl_id : int, optional
        the index of the flowline in ``fls``
    fls : list of flowlines, optional
        the flowlines
    use_local_prcp_factors, use_local_melt_f_factors : bool
        the switches (see params.cfg)

    Returns
    -------
    (local_prcp_factors, local_melt_f_factors): arrays of the length of
    ``heights``, or None for the factors which are not used.
    """
    use = (use_local_prcp_factors, use_local_melt_f_factors)
    if fls is None or fl_id is None or not any(use):
        return None, None
    fl = fls[fl_id]
    out = []
    for do_use, name in zip(use, LOCAL_FACTOR_SWITCHES.values()):
        # getattr: flowlines stored before the factors existed
        fac = getattr(fl, name, None) if do_use else None
        if fac is not None:
            fac = np.asarray(fac, dtype=np.float64)
            if fac.shape != np.shape(heights):
                raise InvalidParamsError(
                    f'The flowline has {fac.size} `{name}` but the mass '
                    f'balance is asked for {np.size(heights)} heights: with '
                    '`fls` and `fl_id`, the heights have to be the grid '
                    'points of the flowline.')
        out.append(fac)
    return tuple(out)


class MassBalanceModel(object, metaclass=SuperclassMeta):
    """Interface and common logic for all mass balance models used in OGGM.

    All mass balance models should implement this interface.

    Attributes
    ----------
    valid_bounds : [float, float]
        The altitudinal bounds where the MassBalanceModel is valid. This is
        necessary for automated ELA search.
    hemisphere : str, {'nh', 'sh'}
        Used for certain methods - if the hydrological year is requested.
    ice_density : float, default: ``cfg.PARAMS['ice_density']``
        Density of ice
    use_leap_years : bool, default: False
        If the calendar should use leap years
    uses_geometry : bool, default: True
        Class attribute. Set it to False in models which compute the glacier
        wide mass balance from their own geometry and ignore the heights,
        widths or flowlines given to them. The calibration tasks then do not
        read any glacier geometry and call
        ``get_specific_mb(year=..., time_resolution=...)`` without it, so
        these models must implement ``get_specific_mb`` accordingly.
    """

    # Class attribute: the calibration tasks read it before instantiation
    uses_geometry = True

    def __init__(self, gdir=None, use_leap_years=False):
        """ Initialize."""
        self.valid_bounds = None
        self.hemisphere = None
        if gdir is None:
            self.ice_density = cfg.PARAMS['ice_density']
        else:
            self.ice_density = gdir.settings['ice_density']
            self.gdir = gdir
        self.use_leap_years = use_leap_years

    def __repr__(self):
        """String Representation of the mass balance model"""
        summary = ['<oggm.MassBalanceModel>']
        summary += ['  Class: ' + self.__class__.__name__]
        summary += ['  Attributes:']
        # Add all scalar attributes
        for k, v in self.__dict__.items():
            if np.isscalar(v) and not k.startswith('_'):
                nbform = '    - {}: {}'
                summary += [nbform.format(k, v)]
        return '\n'.join(summary) + '\n'

    def reset_state(self):
        """Reset any internal state of the model.

        This might not be needed by most models, but some models have an
        internal state (e.g. a snow cover history) which can be reset
        this way.
        """
        pass

    def days_in_month(self, year):
        """Get the number of days of a month, with or without leap years,
        depending on self.use_leap_years.

        Parameters
        ----------
        year: float
            The year (in the "floating year" convention).

        Returns
        -------
        int
            The number of days of the month
        """
        return get_days_of_month(year, use_leap_years=self.use_leap_years)

    def sec_in_month(self, year):
        """Get the seconds of the month, with or without leap years, depending
        on self.use_leap_years.

        Parameters
        ----------
        year: float
            The year (in the "floating year" convention).

        Returns
        -------
        int
            The seconds of the month
        """
        return get_seconds_of_month(year, use_leap_years=self.use_leap_years)

    def days_in_year(self, year):
        """Get the number of days of a year, with or without leap years,
        depending on self.use_leap_years.

        Parameters
        ----------
        year: float
            The year (in the "floating year" convention).

        Returns
        -------
        int
            The number of days of the year
        """
        return get_days_of_year(year, use_leap_years=self.use_leap_years)

    def sec_in_year(self, year):
        """Get the seconds of the year, with or without leap years, depending
        on self.use_leap_years.

        Parameters
        ----------
        year: float
            The year (in the "floating year" convention).

        Returns
        -------
        int
            The seconds of the year
        """
        return get_seconds_of_year(year, use_leap_years=self.use_leap_years)

    def get_daily_mb(self, heights, year=None, fl_id=None, fls=None):
        """Daily mass balance at given altitude(s) for a moment in time.

        Units: [m s-1], or meters of ice per second

        Note: `year` is optional because some simpler models have no time
        component.

        Parameters
        ----------
        heights: ndarray
            the altitudes at which the mass balance will be computed
        year: float, optional
            the time (in the "floating year" convention)
        fl_id: float, optional
            the index of the flowline in the fls array (might be ignored
            by some MB models)
        fls: list of flowline instances, optional
            the flowlines array, in case the MB model implementation needs
            to know details about the glacier geometry at the moment the
            MB model is called

        Returns
        -------
        the mass balance (same dim as `heights`) (units: [m s-1])
        """
        raise NotImplementedError()

    def get_monthly_mb(self, heights, year=None, fl_id=None, fls=None):
        """Monthly mass balance at given altitude(s) for a moment in time.

        Units: [m s-1], or meters of ice per second

        Note: `year` is optional because some simpler models have no time
        component.

        Parameters
        ----------
        heights: ndarray
            the altitudes at which the mass balance will be computed
        year: float, optional
            the time (in the "floating year" convention)
        fl_id: float, optional
            the index of the flowline in the fls array (might be ignored
            by some MB models)
        fls: list of flowline instances, optional
            the flowlines array, in case the MB model implementation needs
            to know details about the glacier geometry at the moment the
            MB model is called

        Returns
        -------
        the mass balance (same dim as `heights`) (units: [m s-1])
        """
        raise NotImplementedError()

    def get_annual_mb(self, heights, year=None, fl_id=None, fls=None):
        """Like `self.get_monthly_mb()`, but for annual MB.

        For some simpler mass balance models ``get_monthly_mb()` and
        `get_annual_mb()`` can be equivalent.

        Units: [m s-1], or meters of ice per second

        Note: `year` is optional because some simpler models have no time
        component.

        Parameters
        ----------
        heights: ndarray
            the altitudes at which the mass balance will be computed
        year: float, optional
            the time (in the "floating year" convention)
        fl_id: float, optional
            the index of the flowline in the fls array (might be ignored
            by some MB models)
        fls: list of flowline instances, optional
            the flowlines array, in case the MB model implementation needs
            to know details about the glacier geometry at the moment the
            MB model is called

        Returns
        -------
        the mass balance (same dim as `heights`) (units: [m s-1])
        """
        raise NotImplementedError()

    def _mb_series(self, mb_function, heights, years, fl_id=None, fls=None):
        # Generic implementation of the get_*_mb_series methods: one call
        # per time step
        kwargs = {}
        if fl_id is not None:
            kwargs['fl_id'] = fl_id
        if fls is not None:
            kwargs['fls'] = fls
        years = np.atleast_1d(years)
        out = [mb_function(heights, year=yr, **kwargs) for yr in years]
        return np.stack([np.asarray(o, dtype=float) for o in out], axis=-1)

    def get_monthly_mb_series(self, heights, years, fl_id=None, fls=None):
        """Monthly mass balance at given altitude(s), for several months.

        Same as calling ``get_monthly_mb`` for each month, but some models
        (e.g. :py:class:`MonthlyTIModel`) compute all the months at once,
        which is much faster. Useful for a fixed geometry (for example for
        calibration, or to average the MB over a period).

        Units: [m s-1], or meters of ice per second

        Parameters
        ----------
        heights: ndarray
            the altitudes at which the mass balance will be computed
        years: array_like
            the months (in the "floating year" convention)
        fl_id: float, optional
            the index of the flowline in the fls array (might be ignored
            by some MB models)
        fls: list of flowline instances, optional
            the flowlines array (might be ignored by some MB models)

        Returns
        -------
        the mass balance, of shape (len(heights), len(years)) (units: [m s-1])
        """
        return self._mb_series(self.get_monthly_mb, heights, years,
                               fl_id=fl_id, fls=fls)

    def get_annual_mb_series(self, heights, years, fl_id=None, fls=None):
        """Annual mass balance at given altitude(s), for several years.

        Same as calling ``get_annual_mb`` for each year, but some models
        (e.g. :py:class:`MonthlyTIModel`) compute all the years at once,
        which is much faster. Useful for a fixed geometry (for example for
        calibration, or to average the MB over a period).

        Units: [m s-1], or meters of ice per second

        Parameters
        ----------
        heights: ndarray
            the altitudes at which the mass balance will be computed
        years: array_like
            the years (in the "floating year" convention)
        fl_id: float, optional
            the index of the flowline in the fls array (might be ignored
            by some MB models)
        fls: list of flowline instances, optional
            the flowlines array (might be ignored by some MB models)

        Returns
        -------
        the mass balance, of shape (len(heights), len(years)) (units: [m s-1])
        """
        return self._mb_series(self.get_annual_mb, heights, years,
                               fl_id=fl_id, fls=fls)

    def has_fast_mb_series(self, time_resolution='annual'):
        """Whether ``get_*_mb_series`` is faster than the loop over time.

        If True, ``get_specific_mb`` uses it. Models with a state (which
        depends on the order of the calls) must return False.

        Parameters
        ----------
        time_resolution : str
            'annual' or 'monthly'
        """
        return False

    def _get_specific_mb_from_series(self, heights, widths, fls, year,
                                     time_resolution):
        # get_specific_mb with get_*_mb_series: all time steps at once
        if time_resolution == 'annual':
            series = self.get_annual_mb_series
            unit_conversion = self.sec_in_year
        else:
            series = self.get_monthly_mb_series
            unit_conversion = self.sec_in_month

        if fls is not None:
            mbs = []
            widths = []
            for i, fl in enumerate(fls):
                _widths = fl.widths
                try:
                    # For rect and parabola don't compute spec mb
                    _widths = np.where(fl.thick > 0, _widths, 0)
                except AttributeError:
                    pass
                widths.append(_widths)
                mbs.append(series(fl.surface_h, year, fls=fls, fl_id=i))
            widths = np.concatenate(widths, axis=0)
            mbs = np.concatenate(mbs, axis=0)
        else:
            mbs = series(heights, year)
            widths = np.asarray(widths, dtype=float)

        scl = np.sum(widths)
        if scl == 0:
            raise ZeroDivisionError("Weights sum to zero, can't be normalized")
        # Weighted average over the heights, one contiguous row per time
        # step: the same summation as weighted_average_1d in the loop, so
        # that the result does not depend on the number of time steps
        out = np.multiply(np.ascontiguousarray(mbs.T), widths).sum(axis=1)
        out = out / scl * unit_conversion(year)
        return set_array_type(out) * self.ice_density

    def get_specific_mb(self, heights=None, widths=None, fls=None, year=None,
                        time_resolution='annual'):
        """Specific mass balance for a given glacier geometry.

        Units depends on time_resolution:
        - 'annual': [mm w.e. yr-1], or millimeter water equivalent per year.
        - 'monthly': [mm w.e. month-1], or millimeter water equivalent per month.
        - 'daily': [mm w.e. day-1], or millimeter water equivalent per day.

        Parameters
        ----------
        heights : array_like, default None
            Altitudes at which the mass balance will be computed.
            Overridden by ``fls`` if provided.
        widths : array_like, default None
            Widths of the flowline (necessary for the weighted average).
            Overridden by ``fls`` if provided.
        fls : list[oggm.Flowline], default None
            List of flowline instances. Alternative to heights and
            widths, and overrides them if provided.
        year : array_like[float] or float, default None
            Year, or a range of years in "floating year" convention.
        time_resolution : str
            The resolution of the provided "floating year". Options are
            'annual', 'monthly' or 'daily'. Default is 'annual'.

        Returns
        -------
        np.ndarray
            Specific mass balance (units: mm w.e. yr-1).
        """
        stack = []
        year = np.atleast_1d(year)

        # The series are slower than the loop for a single time step
        if (len(year) > 1 and time_resolution in ['annual', 'monthly'] and
                self.has_fast_mb_series(time_resolution)):
            return self._get_specific_mb_from_series(heights, widths, fls,
                                                     year, time_resolution)

        if time_resolution == 'annual':
            mb_function = self.get_annual_mb
            # mm w.e. yr-1

            unit_conversion = self.sec_in_year
        elif time_resolution == 'monthly':
            mb_function = self.get_monthly_mb

            # mm w.e. month-1
            unit_conversion = self.sec_in_month
        elif time_resolution == 'daily':
            mb_function = self.get_daily_mb

            # mm w.e. day-1
            def unit_conversion(x):
                return SEC_IN_DAY
        else:
            raise ValueError(f"time_resolution {time_resolution} not supported. "
                             "Options are 'annual', 'monthly' or 'daily'.")

        for mb_yr in year:
            if fls is not None:
                mbs = []
                widths = []
                for i, fl in enumerate(fls):
                    _widths = fl.widths
                    try:
                        # For rect and parabola don't compute spec mb
                        _widths = np.where(fl.thick > 0, _widths, 0)
                    except AttributeError:
                        pass
                    widths.append(_widths)
                    mbs.append(
                        mb_function(fl.surface_h, fls=fls, fl_id=i, year=mb_yr)
                    )
                # 2x faster than np.append
                widths = np.concatenate(widths, axis=0)
                mbs = np.concatenate(mbs, axis=0)
                mbs = weighted_average_1d(mbs, widths)
            else:
                mbs = mb_function(heights, year=mb_yr)
                mbs = weighted_average_1d(mbs, widths)
            mbs *= unit_conversion(mb_yr)
            stack.append(mbs)

        return set_array_type(stack) * self.ice_density

    def get_ela(self, year=None, **kwargs):
        """Get the equilibrium line altitude for a given year.

        Parameters
        ----------
        year : array_like[float] or float, default None
            Year, or a range of years in "floating year" convention.
        **kwargs
            Any other keyword argument accepted by ``self.get_annual_mb``.
            The flowlines (``fls``) are not passed on: the mass balance is
            computed at arbitrary heights, which are not their grid points
            (the ELA is the one of the climatic mass balance, without the
            local factors of the flowlines).

        Returns
        -------
        float or np.ndarray:
            The equilibrium line altitude (ELA) in m.
        """
        kwargs.pop('fls', None)
        stack = []
        year = np.atleast_1d(year)
        for mb_year in year:
            if self.valid_bounds is None:
                raise ValueError('attribute `valid_bounds` needs to be '
                                 'set for the ELA computation.')

            # Check for invalid ELAs
            b0, b1 = self.valid_bounds
            if (np.any(~np.isfinite(
                    self.get_annual_mb([b0, b1], year=mb_year, **kwargs))) or
                    (self.get_annual_mb([b0], year=mb_year, **kwargs)[0] > 0) or
                    (self.get_annual_mb([b1], year=mb_year, **kwargs)[0] < 0)):
                stack.append(np.nan)
            else:
                year_length = self.sec_in_year(year=mb_year)

                def to_minimize(x):
                    return (self.get_annual_mb([x], year=mb_year, **kwargs)[0] *
                            year_length * self.ice_density)
                stack.append(optimize.brentq(to_minimize, *self.valid_bounds,
                                             xtol=0.1))

        return set_array_type(stack)

    def is_year_valid(self, year):
        """Checks if a given date year be simulated by this model.

        Parameters
        ----------
        year : float, optional
            the time (in the "floating year" convention)

        Returns
        -------
        True if this year can be simulated by the model
        """
        raise NotImplementedError()


class ScalarMassBalance(MassBalanceModel):
    """Constant mass balance, everywhere."""

    def __init__(self, mb=0., use_leap_years=False):
        """ Initialize.

        Parameters
        ----------
        mb : float
            Fix the mass balance to a certain value (unit: [mm w.e. yr-1])
        use_leap_years : bool
            If the calendar should use leap years
        """
        super(ScalarMassBalance, self).__init__(use_leap_years=use_leap_years)
        self.hemisphere = 'nh'
        self.valid_bounds = [-2e4, 2e4]  # in m
        self._mb = mb

    def get_monthly_mb(self, heights, **kwargs):
        mb = np.asarray(heights) * 0 + self._mb
        return mb / SEC_IN_YEAR / self.ice_density

    def get_annual_mb(self, heights, **kwargs):
        mb = np.asarray(heights) * 0 + self._mb
        return mb / SEC_IN_YEAR / self.ice_density

    def is_year_valid(self, year):
        return True


class LinearMassBalance(MassBalanceModel):
    """Constant mass balance as a linear function of altitude.

    Attributes
    ----------
    ela_h: float
        the equilibrium line altitude (units: [m])
    grad: float
        the mass balance gradient (unit: [mm w.e. yr-1 m-1])
    max_mb: float
        Cap the mass balance to a certain value (unit: [mm w.e. yr-1])
    temp_bias
    """

    def __init__(self, ela_h, grad=3., max_mb=None, use_leap_years=False):
        """ Initialize.

        Parameters
        ----------
        ela_h: float
            Equilibrium line altitude (units: [m])
        grad: float
            Mass balance gradient (unit: [mm w.e. yr-1 m-1])
        max_mb: float
            Cap the mass balance to a certain value (unit: [mm w.e. yr-1])
        use_leap_years : bool
            If the calendar should use leap years
        """
        super(LinearMassBalance, self).__init__(use_leap_years=use_leap_years)
        self.hemisphere = 'nh'
        self.valid_bounds = [-1e4, 2e4]  # in m
        self.orig_ela_h = ela_h
        self.ela_h = ela_h
        self.grad = grad
        self.max_mb = max_mb
        self._temp_bias = 0

    @property
    def temp_bias(self):
        """Change the ELA following a simple rule: + 1K -> ELA + 150 m

        A "temperature bias" doesn't makes much sense in the linear MB
        context, but we implemented a simple empirical rule:
        + 1K -> ELA + 150 m
        """
        return self._temp_bias

    @temp_bias.setter
    def temp_bias(self, value):
        self.ela_h = self.orig_ela_h + value * 150
        self._temp_bias = value

    def get_monthly_mb(self, heights, **kwargs):
        mb = (np.asarray(heights) - self.ela_h) * self.grad
        if self.max_mb is not None:
            clip_max(mb, self.max_mb, out=mb)
        return mb / SEC_IN_YEAR / self.ice_density

    def get_annual_mb(self, heights, **kwargs):
        return self.get_monthly_mb(heights, **kwargs)

    def is_year_valid(self, year):
        return True


def _nodes_from_slope_changes(period, x, dslope, y_left):
    """Nodes of piecewise linear functions, from their changes of slope.

    There is one function per period. Each event changes the slope of the
    function of its period by ``dslope`` at the coordinate ``x``. Left of all
    its events, the function of period ``p`` is constant (``y_left[p]``).

    The nodes of all periods are computed at once: the events are sorted by
    (period, x), a first cumulative sum of the slope changes gives the slope
    right of each node, and a second one (of slope times distance) the value
    at each node.

    Parameters
    ----------
    period : array of int
        the period (0 to ``len(y_left) - 1``) of each event.
    x : array
        the coordinate of each event.
    dslope : array
        the change of slope at each event.
    y_left : array
        the value of the function of each period left of its events.

    Returns
    -------
    (x, y, start) : the flat node arrays, as used by ``_ProfileNodes``
    """
    n_periods = len(y_left)

    # every period needs at least one node
    empty = np.setdiff1d(np.arange(n_periods), period)
    period = np.concatenate([period, empty])
    x = np.concatenate([x, np.zeros(len(empty))])
    dslope = np.concatenate([dslope, np.zeros(len(empty))])

    order = np.lexsort((x, period))
    period, x, dslope = period[order], x[order], dslope[order]
    # first node of its period
    first = np.ones(len(x), dtype=bool)
    first[1:] = period[1:] != period[:-1]
    # events at the same coordinate become one node
    new = first.copy()
    new[1:] |= x[1:] != x[:-1]
    dslope = np.bincount(np.cumsum(new) - 1, weights=dslope)
    period, x, first = period[new], x[new], first[new]

    start = np.append(np.flatnonzero(first), len(x))
    counts = np.diff(start)
    # slope right of each node: cumulative sum, restarted for each period
    slope = np.cumsum(dslope)
    slope -= np.repeat((slope - dslope)[start[:-1]], counts)
    # value at each node: add up slope * distance, restarted for each period
    inc = np.zeros(len(x))
    inc[1:] = slope[:-1] * np.diff(x)
    inc[first] = 0
    y = np.cumsum(inc)
    y_first = y_left[period[start[:-1]]]
    y += np.repeat(y_first - y[start[:-1]], counts)
    # exactly, not only up to round-off
    y[start[:-1]] = y_first
    return x, y, start


class _ProfileNodes:
    """Piecewise linear functions of many periods, in flat arrays.

    The number of nodes differs between the periods, so the nodes of all
    periods are stored one after another: the nodes of period ``i`` are
    ``x[start[i]:start[i + 1]]`` (increasing) and ``y[start[i]:start[i + 1]]``.

    Outside of its nodes the function of a period is constant. If ``slope``
    is given, it instead continues linearly right of its last node, with the
    slope ``slope[i]``.
    """

    def __init__(self, x, y, start, slope=None):
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.start = np.asarray(start, dtype=np.int64)
        self.slope = None
        if slope is not None:
            self.slope = np.asarray(slope, dtype=np.float64)
        self._search = None

    def __len__(self):
        """Number of periods."""
        return len(self.start) - 1

    def __getitem__(self, i):
        """The nodes (x, y) of period i."""
        if not -len(self) <= i < len(self):
            raise IndexError(i)
        i = i % len(self)
        sl = slice(self.start[i], self.start[i + 1])
        return self.x[sl], self.y[sl]

    def interp(self, i, x):
        """Values of period ``i`` at the coordinates ``x`` (1D array)."""
        x = np.asarray(x, dtype=np.float64)
        xn, yn = self[i]
        # np.interp is constant outside the nodes
        out = np.interp(x, xn, yn)
        if self.slope is not None:
            out += self.slope[i] * np.maximum(x - xn[-1], 0)
        return out

    def _search_key(self):
        """All nodes as one increasing array, for ``interp_many``.

        The nodes of each period are shifted by a multiple of a constant
        "stride" which is larger than the range of all coordinates. One
        search in this array then finds the segments of all periods at once.
        """
        if self._search is None:
            stride = 2 * (self.x.max() - self.x.min()) + 1
            period = np.repeat(np.arange(len(self)), np.diff(self.start))
            self._search = self.x + period * stride, stride
        return self._search

    def interp_many(self, idx, x):
        """Values of several periods at once.

        Parameters
        ----------
        idx : array of int, shape (n_periods,)
            the indices of the periods.
        x : array, shape (n_x,)
            the coordinates, the same for all periods.

        Returns
        -------
        array of shape (n_periods, n_x)
        """
        idx = np.atleast_1d(np.asarray(idx, dtype=np.int64))[:, None]
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        if x.ndim != 1:
            raise ValueError('The coordinates have to be one-dimensional.')
        if len(x) > 1 and np.any(x[1:] < x[:-1]):
            # the search is faster for increasing coordinates: sort, compute
            # and restore the order
            order = np.argsort(x)
            out = np.empty((len(idx), len(x)))
            out[:, order] = self.interp_many(idx[:, 0], x[order])
            return out
        x = x[None, :]
        lo = self.start[idx]  # first node of each period
        last = self.start[idx + 1] - 1  # last node of each period
        # one search for all periods in the shifted nodes. j is the node at
        # the right end of the segment, limited to the nodes of the period
        key, stride = self._search_key()
        j = np.searchsorted(key, (x + idx * stride).ravel())
        j = np.minimum(np.maximum(j.reshape(len(idx), -1), lo + 1), last)
        j0 = np.maximum(j - 1, lo)
        x0, y0 = self.x[j0], self.y[j0]
        dx = self.x[j] - x0
        dx[dx == 0] = 1  # periods with a single node
        # t is outside of [0, 1] only outside of the nodes: constant there
        t = np.clip((x - x0) / dx, 0, 1)
        out = y0 + t * (self.y[j] - y0)
        if self.slope is not None:
            out += self.slope[idx] * np.maximum(x - self.x[last], 0)
        return out


class _ProfilePeriods:
    """The profiles of all periods of one kind (all months or all years).

    Attributes
    ----------
    key : array of int
        identifies each period (increasing): the year for annual profiles,
        ``year * 12 + month - 1`` for monthly ones.
    n_days : array
        number of days of each period.
    temp_mean : array
        mean temperature of each period (degC).
    prcp_sum : array
        precipitation sum of each period.
    melt, sol : _ProfileNodes
        the nodes of ``tempformelt`` and of the solid precipitation.
    """

    def __init__(self, key, n_days, temp_mean, prcp_sum, melt, sol):
        self.key = np.asarray(key, dtype=np.int64)
        self.n_days = np.asarray(n_days, dtype=np.float64)
        self.temp_mean = np.asarray(temp_mean, dtype=np.float64)
        self.prcp_sum = np.asarray(prcp_sum, dtype=np.float64)
        self.melt = melt
        self.sol = sol

    def index(self, key):
        """Indices of the periods with the given keys (scalar or array)."""
        key = np.asarray(key, dtype=np.int64)
        i = np.clip(np.searchsorted(self.key, key), 0, len(self.key) - 1)
        if np.any(self.key[i] != key):
            raise ValueError('Some of the requested periods are not available '
                             'in the profiles.')
        return i


class MBProfiles:
    """Monthly and annual sums of the daily climate of a temperature index
    model, as a function of the temperature offset to the reference height.

    A daily temperature index model needs, for each month or year, the sum
    over all days of the temperature above the melt threshold
    (``tempformelt``) and of the solid precipitation (``prcpsol``), at each
    height of the glacier. For one day, both are piecewise linear functions
    of the temperature offset ``tau`` to the temperature at the reference
    height of the climate data::

        tau = temp_bias + temp_gradient * (height - ref_hgt)

    With ``T`` and ``P`` the temperature and precipitation of the day at the
    reference height:

    - ``tempformelt`` is ``max(T + tau - temp_melt, 0)``: its slope changes
      by one at ``tau = temp_melt - T``.
    - ``prcpsol`` is ``P`` for ``tau <= temp_all_solid - T``, zero for
      ``tau >= temp_all_liq - T`` and linear in between: its slope changes at
      these two values of ``tau``.

    The sum over a period is therefore piecewise linear too, and it can only
    change its slope where one of its days does. This class computes the
    value of the sums at these "nodes", once. The climate of a period at any
    height is then a linear interpolation between its nodes, instead of a
    computation with all its days. The result is the same, up to round-off.

    All values are for the uncorrected climate (``temp_bias = 0``,
    ``prcp_fac = 1``). The temperature bias is part of ``tau``, and
    precipitation is proportional to the precipitation factor, so they are
    applied when the profiles are used. The profiles depend on the three
    temperature thresholds, and require a temperature gradient which is
    constant over a period.

    Attributes
    ----------
    annual : _ProfilePeriods
        the profiles of each calendar year.
    monthly : _ProfilePeriods
        the profiles of each month. If the profiles were read from a file
        with ``lazy=True``, they are read at the first access.
    temp_melt, temp_all_solid, temp_all_liq : float
        the temperature thresholds the profiles were built with.
    """

    # is changed when the layout of the file changes
    _file_version = 1

    def __init__(self, temp, prcp, years, months, temp_melt, temp_all_solid,
                 temp_all_liq):
        """Build the profiles from the daily climate time series.

        Parameters
        ----------
        temp : array
            temperature of each day at the reference height (degC), without
            temperature bias.
        prcp : array
            precipitation of each day, without precipitation factor.
        years, months : array of int
            calendar year and month of each day.
        temp_melt : float
            temperature threshold above which melt occurs (degC).
        temp_all_solid : float
            temperature below which all precipitation is solid (degC).
        temp_all_liq : float
            temperature above which all precipitation is liquid (degC).
        """
        self.temp_melt = float(temp_melt)
        self.temp_all_solid = float(temp_all_solid)
        self.temp_all_liq = float(temp_all_liq)
        if not self.temp_all_liq > self.temp_all_solid:
            raise InvalidParamsError('temp_all_liq has to be larger than '
                                     'temp_all_solid.')

        temp = np.asarray(temp, dtype=np.float64)
        prcp = np.asarray(prcp, dtype=np.float64)
        years = np.asarray(years, dtype=np.int64)
        months = np.asarray(months, dtype=np.int64)
        if (not len(temp) == len(prcp) == len(years) == len(months) or
                len(temp) == 0):
            raise InvalidParamsError('temp, prcp, years and months need the '
                                     'same (non-zero) length.')
        # The nodes are computed with cumulative sums over the whole record:
        # one invalid day would make all following periods invalid
        if not (np.all(np.isfinite(temp)) and np.all(np.isfinite(prcp))):
            raise InvalidParamsError('temp and prcp must not contain invalid '
                                     '(NaN or infinite) values.')
        if prcp.min() < 0:
            raise InvalidParamsError('prcp must not contain negative values.')

        self.attrs = dict()
        self._path = None
        self._monthly = self._build(temp, prcp, self.month_key(years, months))
        self.annual = self._build(temp, prcp, years)

    def _build(self, temp, prcp, step_key):
        """Profiles of all periods (the days with the same key)."""
        key, period = np.unique(step_key, return_inverse=True)
        n = len(key)
        n_days = np.bincount(period, minlength=n)
        temp_mean = np.bincount(period, weights=temp, minlength=n) / n_days
        prcp_sum = np.bincount(period, weights=prcp, minlength=n)

        # tempformelt: zero left of all nodes, and the slope increases by
        # one at the node of each day
        melt = _nodes_from_slope_changes(period, self.temp_melt - temp,
                                         np.ones(len(temp)), np.zeros(n))
        # Right of all nodes, all days melt: linear continuation
        melt = _ProfileNodes(*melt, slope=n_days)

        # prcpsol: the precipitation sum left of all nodes, then each day
        # decreases to zero between its two nodes. Days without
        # precipitation need no nodes.
        wet = prcp > 0
        dslope = prcp[wet] / (self.temp_all_liq - self.temp_all_solid)
        x, y, start = _nodes_from_slope_changes(
            np.concatenate([period[wet], period[wet]]),
            np.concatenate([self.temp_all_solid - temp[wet],
                            self.temp_all_liq - temp[wet]]),
            np.concatenate([-dslope, dslope]), prcp_sum)
        # it ends at zero, but only up to round-off: no negative values
        sol = _ProfileNodes(x, clip_min(y, 0), start)
        return _ProfilePeriods(key, n_days, temp_mean, prcp_sum, melt, sol)

    @property
    def monthly(self):
        if self._monthly is None:
            # read from a file with lazy=True
            with ncDataset(self._path) as nc:
                nc.set_auto_mask(False)
                self._monthly = self._read_periods(nc, 'monthly')
        return self._monthly

    @staticmethod
    def month_key(years, months):
        """The key of the monthly periods: ``year * 12 + month - 1``."""
        return (np.asarray(years, dtype=np.int64) * 12 +
                np.asarray(months, dtype=np.int64) - 1)

    @staticmethod
    def _climate(periods, i, tau):
        tau = np.atleast_1d(np.asarray(tau, dtype=np.float64))
        return (periods.temp_mean[i] + tau,
                periods.melt.interp(i, tau),
                np.full(len(tau), periods.prcp_sum[i]),
                periods.sol.interp(i, tau))

    def get_monthly_climate(self, tau, year, month):
        """Climate of one month.

        Parameters
        ----------
        tau : array
            temperature offsets to the reference height (K):
            ``temp_bias + temp_gradient * (heights - ref_hgt)``.
        year, month : int
            the month.

        Returns
        -------
        (temp, tempformelt, prcp, prcpsol) : the mean temperature (degC), and
        the monthly sums of the temperature above the melt threshold (K day),
        of the precipitation and of the solid precipitation.
        Precipitation is for a precipitation factor of one.
        """
        periods = self.monthly
        return self._climate(periods,
                             periods.index(self.month_key(year, month)), tau)

    def get_annual_climate(self, tau, year):
        """Climate of one calendar year.

        Parameters
        ----------
        tau : array
            temperature offsets to the reference height (K):
            ``temp_bias + temp_gradient * (heights - ref_hgt)``. The
            temperature bias has to be the same for the whole year.
        year : int
            the calendar year.

        Returns
        -------
        (temp, tempformelt, prcp, prcpsol) : the mean temperature (degC), and
        the annual sums of the temperature above the melt threshold (K day),
        of the precipitation and of the solid precipitation.
        Precipitation is for a precipitation factor of one.
        """
        return self._climate(self.annual, self.annual.index(year), tau)

    def get_monthly_series(self, tau, years, months):
        """``tempformelt`` and solid precipitation of several months.

        Parameters
        ----------
        tau : array, shape (n_tau,)
            temperature offsets to the reference height (K), the same for
            all months.
        years, months : array of int, shape (n_months,)
            the months.

        Returns
        -------
        (tempformelt, prcpsol) : two arrays of shape (n_months, n_tau).
        Precipitation is for a precipitation factor of one.
        """
        periods = self.monthly
        idx = periods.index(self.month_key(years, months))
        return (periods.melt.interp_many(idx, tau),
                periods.sol.interp_many(idx, tau))

    def get_annual_series(self, tau, years):
        """``tempformelt`` and solid precipitation of several calendar years.

        Parameters
        ----------
        tau : array, shape (n_tau,)
            temperature offsets to the reference height (K), the same for
            all years.
        years : array of int, shape (n_years,)
            the calendar years.

        Returns
        -------
        (tempformelt, prcpsol) : two arrays of shape (n_years, n_tau).
        Precipitation is for a precipitation factor of one.
        """
        idx = self.annual.index(years)
        return (self.annual.melt.interp_many(idx, tau),
                self.annual.sol.interp_many(idx, tau))

    def to_netcdf(self, path, attrs=None):
        """Write the profiles to a netCDF file.

        For each kind of period ('annual', 'monthly') the file contains the
        variables ``*_key``, ``*_n_days``, ``*_temp_mean`` and ``*_prcp_sum``
        (one value per period). For each quantity ('melt', 'sol'), ``*_x``
        and ``*_y`` contain the nodes of all periods one after another, and
        ``*_start`` (one more value than periods) the index of the first
        node of each period.

        Parameters
        ----------
        path : str
            the path of the file.
        attrs : dict, optional
            global attributes to add to the file. They are available as
            ``attrs`` after reading.
        """
        kinds = [('annual', self.annual), ('monthly', self.monthly)]
        with ncDataset(path, 'w', format='NETCDF4') as nc:
            nc.setncatts(attrs or {})
            nc.mb_profiles_version = self._file_version
            nc.temp_melt = self.temp_melt
            nc.temp_all_solid = self.temp_all_solid
            nc.temp_all_liq = self.temp_all_liq

            def write(name, dim, values):
                if dim not in nc.dimensions:
                    nc.createDimension(dim, len(values))
                v = nc.createVariable(name, values.dtype, (dim,), zlib=True,
                                      complevel=4)
                v[:] = values

            for p, periods in kinds:
                write(f'{p}_key', p, periods.key)
                write(f'{p}_n_days', p, periods.n_days)
                write(f'{p}_temp_mean', p, periods.temp_mean)
                write(f'{p}_prcp_sum', p, periods.prcp_sum)
                for q, nodes in [('melt', periods.melt), ('sol', periods.sol)]:
                    write(f'{p}_{q}_x', f'{p}_{q}_node', nodes.x)
                    write(f'{p}_{q}_y', f'{p}_{q}_node', nodes.y)
                    write(f'{p}_{q}_start', f'{p}_bound', nodes.start)

    @classmethod
    def from_netcdf(cls, path, lazy=True):
        """Read the profiles from a file written by ``to_netcdf``.

        Parameters
        ----------
        path : str
            the path of the file.
        lazy : bool
            read the monthly profiles only when they are used for the first
            time (default). The annual profiles are always read.
        """
        self = cls.__new__(cls)
        self._path = path
        self._monthly = None
        with ncDataset(path) as nc:
            nc.set_auto_mask(False)
            attrs = {k: nc.getncattr(k) for k in nc.ncattrs()}
            version = attrs.pop('mb_profiles_version', None)
            if version != cls._file_version:
                raise InvalidWorkflowError(
                    f'The mass balance profiles in {path} were not written '
                    'by this version of OGGM. Please compute them again.')
            self.temp_melt = float(attrs.pop('temp_melt'))
            self.temp_all_solid = float(attrs.pop('temp_all_solid'))
            self.temp_all_liq = float(attrs.pop('temp_all_liq'))
            self.attrs = attrs
            self.annual = cls._read_periods(nc, 'annual')
            if not lazy:
                self._monthly = cls._read_periods(nc, 'monthly')
        return self

    @staticmethod
    def _read_periods(nc, p):
        v = {k[len(p) + 1:]: nc.variables[k][:]
             for k in nc.variables if k.startswith(p + '_')}
        melt = _ProfileNodes(v['melt_x'], v['melt_y'], v['melt_start'],
                             slope=v['n_days'])
        sol = _ProfileNodes(v['sol_x'], v['sol_y'], v['sol_start'])
        return _ProfilePeriods(v['key'], v['n_days'], v['temp_mean'],
                               v['prcp_sum'], melt, sol)


class MonthlyTIModel(MassBalanceModel):
    """Monthly temperature index model.

    If switched on (settings ``use_local_prcp_factors`` and
    ``use_local_melt_f_factors``), the local factors of the flowlines are
    used by ``get_annual_mb``, ``get_monthly_mb`` and their series when
    these are called with the flowlines (``fls`` and ``fl_id``): the
    heights are then the grid points of ``fls[fl_id]``, and its
    ``local_prcp_factors`` multiply the solid precipitation, its
    ``local_melt_f_factors`` the melt (flowlines without them: no factor).
    Calls with heights only, the ``get_*_climate`` methods and ``get_ela``
    never use them.
    """

    def __init__(
        self,
        gdir,
        filename: str = 'climate_historical',
        input_filesuffix: str = '',
        settings_filesuffix: str = '',
        fl_id: int = None,
        melt_f: float = None,
        temp_bias: float = None,
        prcp_fac: float = None,
        bias: float = 0.0,
        temp_melt: float = None,
        ys: int = None,
        ye: int = None,
        repeat: bool = False,
        check_calib_params: bool = True,
        check_climate_data: bool = True,
        use_leap_years: bool = False,
        temp_default_gradient: float = None,
        temp_use_lapserates_clim: bool = None,
        prcp_default_gradient: float = None,
        prcp_gradient_min_fac: float = None,
        prcp_top_reduction_zrange: tuple = None,
    ):
        """Monthly temperature index model.

        Parameters
        ----------
        gdir : GlacierDirectory
            The glacier directory.
        filename : str, default 'climate_historical'
            Set to a different BASENAME if you want to use alternative
            climate data.
        input_filesuffix : str, optional
            Append a suffix to the climate input filename (useful for
            GCM runs).
        settings_filesuffix : str, optional
            Append a suffix to the settings file (useful for sensitivity
            runs).
        fl_id : int, optional
            If this flowline has been calibrated alone and has specific
            model parameters.
        melt_f : float, optional
            The value of the melt factor you want to use, here the unit
            is kg m-2 day-1 K-1. Defaults to the calibrated value.
        temp_bias : float, optional
            The value of the temperature bias. Defaults to the
            calibrated value.
        prcp_fac : float, optional
            The value of the precipitation factor. Defaults to the
            calibrated value.
        bias : float, default 0.0
            The value of the calibration bias [mm we yr-1]. Defaults to
            the calibrated value. Note that this bias is *subtracted*
            from the computed MB. Indeed:
            BIAS = MODEL_MB - REFERENCE_MB.
        temp_melt : float or None, default None
            The threshold for the air temperature above which ice melt is
            assumed to occur (-1°C the default for monthly mb models). If None
            settings['temp_melt'] is used.
        ys : int, optional
            The start of the climate period where the MB model is valid.
            Defaults to the period with available data.
        ye : int, optional
            The end of the climate period where the MB model is valid.
            Defaults to the period with available data.
        repeat : bool, default False
            Whether the climate period given by [ys, ye] should be repeated
            indefinitely in a circular way
        check_calib_params : bool, default True
            OGGM will try hard not to use wrongly calibrated parameters
            by checking the global parameters used during calibration
            and the ones you are using at run time. If they don't
            match, it will raise an error. The baseline climate source
            is compared as well, but only when running with the
            baseline climate itself (``filename='climate_historical'``):
            runs forced with other data such as GCMs are expected to use
            a different climate source. Set to ``False`` to suppress
            this check.
        check_climate_data : bool, default True
            If True the climate input data is checked if it is provided in total
            years and that the length matches.
        use_leap_years : bool, default False
            If the calendar should use leap years
        temp_default_gradient : float, optional
            The temperature lapse rate (K m-1). If None,
            settings['temp_default_gradient'] is used. Cannot be given
            together with the monthly lapse rates (see below).
        temp_use_lapserates_clim : bool, optional
            Use the 12 monthly lapse rates in
            settings['temp_lapserates_clim'] (the same for all years, see
            :py:func:`oggm.shop.ecmwf.process_lapserates_clim`) instead of
            ``temp_default_gradient``. If None,
            settings['temp_use_lapserates_clim'] is used.
        prcp_default_gradient : float, optional
            The precipitation gradient with elevation, relative to the
            precipitation at the reference height of the climate data
            (m-1, e.g. 1.5e-4 for 1.5% per 100 m). 0 switches off all
            elevation dependence of the precipitation (including
            ``prcp_gradient_min_fac`` and the top reduction). If None,
            settings['prcp_default_gradient'] is used (default: 0). See
            ``params.cfg`` for the details.
        prcp_gradient_min_fac : float, optional
            Lower bound of the precipitation elevation factor: the
            precipitation never goes below this fraction of the
            (``prcp_fac`` corrected) precipitation at the reference
            height. If None, settings['prcp_gradient_min_fac'] is used.
        prcp_top_reduction_zrange : tuple of float, optional
            The (min, max) elevation of the glacier used for the reduction
            of the precipitation at the top of the glacier (see the
            ``prcp_top_reduction_*`` parameters in ``params.cfg``). If
            None, these are read from the inversion flowlines (or from the
            DEM in the glacier outline if these are not available) when
            first needed. They do not change during a run.
        """

        self.settings_filesuffix = settings_filesuffix
        gdir.settings_filesuffix = settings_filesuffix

        super(MonthlyTIModel, self).__init__(gdir=gdir,
                                             use_leap_years=use_leap_years)
        self.valid_bounds = [-1e4, 2e4]  # in m
        self.fl_id = fl_id  # which flowline are we the model of?
        self.filename = filename
        self.input_filesuffix = input_filesuffix

        if melt_f is None:  # This prevents class methods
            melt_f = self.calib_params['melt_f']

        if temp_bias is None:
            temp_bias = self.calib_params['temp_bias']

        if prcp_fac is None:
            prcp_fac = self.calib_params['prcp_fac']

        # Global parameters
        self.temp_all_solid = gdir.settings['temp_all_solid']
        self.temp_all_liq = gdir.settings['temp_all_liq']
        if temp_melt is None:
            temp_melt = gdir.settings['temp_melt']
        self.temp_melt = temp_melt
        if temp_use_lapserates_clim is None:
            temp_use_lapserates_clim = gdir.settings['temp_use_lapserates_clim']
        if temp_use_lapserates_clim and temp_default_gradient is not None:
            raise InvalidParamsError('`temp_default_gradient` is not used '
                                     'with the monthly lapse rates: set '
                                     '`temp_use_lapserates_clim=False` to '
                                     'use it.')
        if temp_default_gradient is None:
            temp_default_gradient = gdir.settings['temp_default_gradient']
        self.temp_default_gradient = temp_default_gradient
        self.temp_use_lapserates_clim = bool(temp_use_lapserates_clim)
        if prcp_default_gradient is None:
            prcp_default_gradient = gdir.settings['prcp_default_gradient']
        self.prcp_default_gradient = prcp_default_gradient
        if prcp_gradient_min_fac is None:
            prcp_gradient_min_fac = gdir.settings['prcp_gradient_min_fac']
        self.prcp_gradient_min_fac = prcp_gradient_min_fac
        for k in ['prcp_top_reduction_zfrac', 'prcp_top_reduction_fac',
                  'prcp_top_reduction_min_zrange']:
            setattr(self, k, gdir.settings[k])
        self._prcp_top_reduction_zrange = prcp_top_reduction_zrange
        # Local factors: used for the calls with flowlines which have them
        for k in LOCAL_FACTOR_SWITCHES:
            setattr(self, k, bool(gdir.settings[k]))

        # Check the climate related params to the GlacierDir to make sure
        if check_calib_params:
            mb_calib = self.calib_params['mb_global_params']
            # calibrations from before the local factors: without them
            mb_calib = {**{k: False for k in LOCAL_FACTOR_SWITCHES},
                        **mb_calib}
            for k, v in mb_calib.items():
                if v != getattr(self, k):
                    msg = ('You seem to use different mass balance parameters '
                           'than used for the calibration: '
                           f'you use {k}={getattr(self, k)} while '
                           f'it was calibrated with {k}={v}. '
                           'Set `check_calib_params=False` to ignore this '
                           'warning.')
                    raise InvalidWorkflowError(msg)
            # The climate source check only makes sense when running with
            # the baseline climate: runs forced with other data (e.g. GCMs)
            # differ from the calibration climate by construction.
            if self.filename == 'climate_historical':
                src_calib = self.calib_params['baseline_climate_source']
                src_run = gdir.get_climate_info(
                    filename=self.filename,
                    input_filesuffix=self.input_filesuffix,
                )['baseline_climate_source']
                if src_calib != src_run:
                    msg = (f'You seem to have calibrated with the '
                           f'{src_calib} climate data while you are now '
                           f'running with {src_run}. Set '
                           f'`check_calib_params=False` to ignore this '
                           f'warning.')
                    raise InvalidWorkflowError(msg)

        self.melt_f = melt_f
        self.bias = bias

        # check if valid prcp_fac is used
        if prcp_fac <= 0:
            raise InvalidParamsError('prcp_fac has to be above zero!')

        # Public attrs
        self.hemisphere = gdir.hemisphere
        self.repeat = repeat

        # Private attrs
        # to allow prcp_fac to be changed after instantiation
        # prescribe the prcp_fac as it is instantiated
        self._prcp_fac = prcp_fac
        # same for temp bias
        self._temp_bias = temp_bias
        # The monthly lapse rates of the settings of this model: read now,
        # the settings file of the gdir can be another one later
        self._temp_lapserates_clim = None
        if self.temp_use_lapserates_clim:
            self._temp_lapserates_clim = self._read_temp_lapserates_clim()

        # Read climate file
        self._init_climate(ys, ye, check_climate_data)

    def _init_climate(self, ys, ye, check_climate_data):
        # Where the climate comes from. Subclasses can do it differently
        # (the DailyTIModel reads the climate file only when needed)
        self._read_climate_file(ys, ye, check_climate_data)

    def _read_climate_file(self, ys, ye, check_climate_data):
        """Reads the climate file and sets the attributes which depend on it.

        The time series are corrected with the current temperature bias and
        precipitation factor.
        """
        fpath = self.gdir.get_filepath(self.filename,
                                       filesuffix=self.input_filesuffix)
        with ncDataset(fpath, mode='r') as nc:
            years, months, days = decode_time_axis(nc.variables["time"])

            # only use defined years
            pok = slice(None)  # take all is default (optim)
            if ys is not None:
                pok = years >= ys
            if ye is not None:
                try:
                    pok = pok & (years <= ye)
                except TypeError:
                    pok = years <= ye

            self.years = years[pok]
            self.months = months[pok]
            self.days = days[pok]

            if check_climate_data:
                # check for full years, this is overwritten for daily
                self._check_for_full_years()

            # Read timeseries and correct it
            self.temp = nc.variables["temp"][pok].astype(np.float64) + self._temp_bias
            self.prcp = nc.variables["prcp"][pok].astype(np.float64) * self._prcp_fac

            if self.temp_use_lapserates_clim:
                # Monthly climatology, the same for all years
                grad = self._temp_lapserates_clim[self.months - 1]
            else:
                grad = self.prcp * 0 + self.temp_default_gradient
            self.grad = grad
            self.ref_hgt = nc.ref_hgt
            self.climate_source = nc.climate_source
            self.ys = self.years[0]
            self.ye = self.years[-1]
            self.ys_float = date_to_floatyear(self.years[0], self.months[0],
                                              self.days[0])
            self.ye_float = date_to_floatyear(self.years[-1], self.months[-1],
                                              self.days[-1])

    def _read_temp_lapserates_clim(self):
        """The 12 monthly lapse rates of the settings (K m-1)."""
        try:
            clim = self.gdir.settings['temp_lapserates_clim']
        except KeyError:
            clim = None
        if clim is None or len(clim) != 12:
            raise InvalidWorkflowError(
                'temp_use_lapserates_clim is set but there are no '
                'monthly lapse rates in the settings: run '
                '`process_lapserates_clim` first.')
        return np.asarray(clim, dtype=np.float64)

    def __repr__(self):
        """String Representation of the mass balance model"""
        summary = ['<oggm.MassBalanceModel>']
        summary += ['  Class: ' + self.__class__.__name__]
        summary += ['  Attributes:']
        # Add all scalar attributes
        done = []
        for k in ['hemisphere', 'climate_source', 'melt_f', 'prcp_fac', 'temp_bias', 'bias']:
            done.append(k)
            v = self.__getattribute__(k)
            if k == 'climate_source':
                if v.endswith('.nc'):
                    v = os.path.basename(v)
            nofloat = ['hemisphere', 'climate_source']
            nbform = '    - {}: {}' if k in nofloat else '    - {}: {:.02f}'
            summary += [nbform.format(k, v)]
        for k, v in self.__dict__.items():
            if np.isscalar(v) and not k.startswith('_') and k not in done:
                nbform = '    - {}: {}'
                summary += [nbform.format(k, v)]
        return '\n'.join(summary) + '\n'

    # adds the possibility of changing prcp_fac
    # after instantiation with properly changing the prcp time series
    @property
    def prcp_fac(self):
        """Precipitation factor (default: gdir.settings['prcp_fac'])

        Called factor to make clear that it is a multiplicative factor in
        contrast to the additive temperature bias
        """
        return self._prcp_fac

    @prcp_fac.setter
    def prcp_fac(self, new_prcp_fac):
        # just to check that no invalid prcp_factors are used
        if np.any(np.asarray(new_prcp_fac) <= 0):
            raise InvalidParamsError('prcp_fac has to be above zero!')

        if len(np.atleast_1d(new_prcp_fac)) == 12:
            # OK so that's monthly stuff: the value of the month of each
            # time step (also for the days of the DailyTIModel)
            new_prcp_fac = np.asarray(new_prcp_fac)[self.months - 1]

        self.prcp *= new_prcp_fac / self._prcp_fac
        self._prcp_fac = new_prcp_fac

    @property
    def temp_bias(self):
        """Add a temperature bias to the time series"""
        return self._temp_bias

    @temp_bias.setter
    def temp_bias(self, new_temp_bias):

        if len(np.atleast_1d(new_temp_bias)) == 12:
            # OK so that's monthly stuff: the value of the month of each
            # time step (also for the days of the DailyTIModel)
            new_temp_bias = np.asarray(new_temp_bias)[self.months - 1]

        self.temp += new_temp_bias - self._temp_bias
        self._temp_bias = new_temp_bias

    @lazy_property
    def calib_params(self):
        if self.fl_id is None:
            return self.gdir.settings
        else:
            fp_fl_settings = self.gdir.get_filepath('settings',
                                                    filesuffix=f'_fl{self.fl_id}')
            if os.path.exists(fp_fl_settings):
                self.gdir.settings_filesuffix = f'_fl{self.fl_id}'
                out = self.gdir.settings
                if self.settings_filesuffix:
                    raise InvalidWorkflowError('settings_filesuffix cannot be '
                                               'used with multiple flowlines')
                return out
            else:
                return self.gdir.settings

    def _check_for_full_years(self):
        # We check for full calendar years
        if self.years[0] != self.years[-1]:
            nr_of_months = (self.years[-1] - self.years[0] + 1) * 12
        else:
            nr_of_months = 12
        len_data_ok = len(self.years) == nr_of_months
        months_ok = (self.months[0] == 1) or (self.months[-1] == 12)
        if not months_ok or not len_data_ok:
            raise InvalidWorkflowError(
                "We now work exclusively with full calendar years. Check "
                "provided climate data! \n Your current selection: "
                f"{self.months[0]:02d}.{self.years[0]:04d} - "
                f"{self.months[-1]:02d}.{self.years[-1]:04d}\n"
                f"Your data has {len(self.years)} timestamps, but we expect "
                f"{nr_of_months}."
            )

    def is_year_valid(self, year: int) -> bool:
        """Check if a year is within the climate period.

        Returns
        -------
        bool
            True if the year is within the climate period.
        """
        return self.ys_float <= year <= self.ye_float

    def validate_year(self, year: int) -> int:
        """Get and validate if a year is outside the data's time range.

        Raises
        ------
        ValueError
            If the year is outside of the data's climate period.
        """
        if self.repeat:
            year = self.ys + (year - self.ys) % (self.ye - self.ys + 1)
        if not self.is_year_valid(year):  # this is overloaded by subclasses
            raise ValueError(
                f'year {year} out of the valid time bounds: '
                f'[{self.ys_float}, {self.ye_float}]'
            )
        return year

    def _get_tempformelt(self, temp):
        tempformelt = temp - self.temp_melt
        clip_min(tempformelt, 0, out=tempformelt)
        return tempformelt

    def _get_prcpsol(self, prcp, temp):
        fac = 1 - (temp - self.temp_all_solid) / (self.temp_all_liq - self.temp_all_solid)
        return prcp * clip_array(fac, 0, 1)

    def _get_mb_terms(self, tmelt, prcp, prcpsol, heights, fl_id=None,
                      fls=None, **kwargs):
        """The two terms of the temperature index equation.

        This is where the local factors of the flowline are applied (see
        ``use_local_prcp_factors`` and ``use_local_melt_f_factors`` in
        params.cfg), if the call says which flowline the heights are for
        (``fls`` and ``fl_id``). Without them the heights are just heights.

        Parameters
        ----------
        tmelt, prcp, prcpsol : ndarray
            the climate at the heights: 1D, or 2D (heights, time)
        heights : array_like
            the heights of the call
        fl_id : int, optional
            the index of the flowline in ``fls``
        fls : list of flowlines, optional
            the flowlines
        **kwargs
            ignored (other arguments of the mass balance call)

        Returns
        -------
        (melt, prcp, prcpsol): the melt (``melt_f * tmelt``) and the solid
        precipitation, both with their local factor, and the total
        precipitation: the snow added or removed by the local factor is
        added to it, the liquid precipitation does not change.
        """
        f_prcp, f_melt = _get_local_factors(
            heights, fl_id=fl_id, fls=fls,
            use_local_prcp_factors=self.use_local_prcp_factors,
            use_local_melt_f_factors=self.use_local_melt_f_factors)
        melt = self.melt_f * tmelt
        if f_melt is not None:
            melt = melt * (f_melt if melt.ndim == 1 else f_melt[:, np.newaxis])
        if f_prcp is not None:
            if prcpsol.ndim > 1:
                f_prcp = f_prcp[:, np.newaxis]
            prcp = prcp + (f_prcp - 1) * prcpsol
            prcpsol = prcpsol * f_prcp
        return melt, prcp, prcpsol

    @property
    def prcp_top_reduction_zrange(self):
        """(min, max) glacier elevation used for the top prcp reduction.

        Read from the inversion flowlines (all of them, i.e. the whole
        glacier) or, if not available, from the DEM in the glacier outline,
        when first needed.
        """
        if self._prcp_top_reduction_zrange is None:
            gdir = self.gdir
            if gdir.has_file('inversion_flowlines'):
                fls = gdir.read_store('inversion_flowlines')
                z = np.concatenate([fl.surface_h for fl in fls])
            elif gdir.has_file('gridded_data'):
                with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
                    z = ds.topo_smoothed.data[ds.glacier_mask.data == 1]
            else:
                raise InvalidWorkflowError(
                    'The precipitation reduction at the top of the glacier '
                    'needs the glacier elevation range, but there are no '
                    'inversion flowlines or gridded data in the glacier '
                    'directory. Provide `prcp_top_reduction_zrange` or set '
                    '`prcp_top_reduction_fac=1`.')
            self._prcp_top_reduction_zrange = (float(np.min(z)),
                                               float(np.max(z)))
        return self._prcp_top_reduction_zrange

    @prcp_top_reduction_zrange.setter
    def prcp_top_reduction_zrange(self, value):
        self._prcp_top_reduction_zrange = value

    def _get_prcp_height_factor(self, heights):
        """Precipitation elevation factor at the given heights.

        The precipitation at height z is the climate precipitation (corrected
        with prcp_fac) times this factor. Returns None if the precipitation
        gradient is off (prcp_default_gradient == 0).
        """
        grad = self.prcp_default_gradient
        if grad == 0:
            return None
        min_fac = max(self.prcp_gradient_min_fac, 0)

        def _fac(z):
            return clip_min(1 + grad * (z - self.ref_hgt), min_fac)

        fac = _fac(heights)

        top_fac = self.prcp_top_reduction_fac
        if top_fac != 1:
            zmin, zmax = self.prcp_top_reduction_zrange
            if (zmax - zmin) > self.prcp_top_reduction_min_zrange:
                z_thr = zmin + self.prcp_top_reduction_zfrac * (zmax - zmin)
                x = clip_array((heights - z_thr) / (zmax - z_thr), 0, 1)
                top = _fac(z_thr) * (1 - (1 - top_fac) * x ** 2)
                fac = np.where(heights > z_thr, clip_min(top, min_fac), fac)
        return fac

    def _get_climate_for_index(self, heights: ArrayLike, pok: ArrayLike
                               ) -> tuple:
        """Returns climate information at provided heights and time indexes.

        If only one time index is provided also the climate information is
        returned in 1D, otherwise in 2D.

        Parameters
        ----------
        heights : array_like
            the heights of interest in meters
        pok : np.ndarray
            the time indexes of interest

        Returns
        -------
        tuple[np.ndarray]
            Temperature, melt temperatures, total precipitation, and
            solid precipitation for each height pixel.
        """
        # Read already (temperature bias and precipitation factor corrected!)
        itemp = self.temp[pok]
        iprcp = self.prcp[pok]
        igrad = self.grad[pok]

        # For each height pixel:
        heights = np.asarray(heights)  # sometimes heights are passed as lists
        npix = len(heights)
        prcp_fac_z = self._get_prcp_height_factor(heights)

        if np.size(pok) == 1:
            # fast path for 1D data (one time index)
            # Compute temp and tempformelt (temperature above melting threshold)
            temp = itemp + igrad * (heights - self.ref_hgt)
            tempformelt = self._get_tempformelt(temp)

            # Compute solid precipitation from total precipitation
            prcp = np.ones(npix) * iprcp
            if prcp_fac_z is not None:
                prcp *= prcp_fac_z
            prcpsol = self._get_prcpsol(prcp, temp)

            return temp, tempformelt, prcp, prcpsol

        # otherwise we need to handle 2D data
        # Compute temp and tempformelt (temperature above melting threshold)
        grad_temp = np.atleast_2d(igrad).repeat(npix, 0)
        grad_temp *= (heights.repeat(len(pok)).reshape(grad_temp.shape) -
                      self.ref_hgt)
        temp2d = np.atleast_2d(itemp).repeat(npix, 0) + grad_temp
        temp2dformelt = self._get_tempformelt(temp2d)

        # Compute solid precipitation from total precipitation
        prcp = np.atleast_2d(iprcp).repeat(npix, 0)
        if prcp_fac_z is not None:
            prcp *= prcp_fac_z[:, np.newaxis]
        prcpsol = self._get_prcpsol(prcp, temp2d)

        return temp2d, temp2dformelt, prcp, prcpsol

    def get_monthly_climate(
        self, heights: np.ndarray, year: float = None
    ) -> tuple:
        """Monthly climate information at given heights.

        Note that prcp is corrected with the precipitation factor and that
        all other model biases (temp and prcp) are applied.

        Parameters
        ----------
        heights : np.ndarray[np.float64]
            Heights in m.
        year : float, optional
            The year (in the "floating year" convention). Default None.

        Returns
        -------
        tuple[np.ndarray]
            Temperatures, melt temperatures, total precipitation, and
            solid precipitation.
        """
        y, m = floatyear_to_date(year)
        y = self.validate_year(year=y)
        pok = np.where((self.years == y) & (self.months == m))[0][0]

        t, tmelt, prcp, prcpsol = self._get_climate_for_index(
            heights=heights, pok=pok,)

        # get tmelt for the entire month
        tmelt *= self.days_in_month(year=year)

        return t, tmelt, prcp, prcpsol

    def _get_2d_annual_climate(self, heights, year=None):
        # Avoid code duplication with a getter routine
        year = np.floor(year)
        year = self.validate_year(year=year)
        pok = np.where(self.years == year)[0]
        if len(pok) < 1:
            raise ValueError('Year {} not in record'.format(int(year)))

        t, tmelt, prcp, prcpsol = self._get_climate_for_index(
            heights=heights, pok=pok)

        return t, tmelt, prcp, prcpsol

    def get_annual_climate(self, heights, year=None):
        """Annual climate information at given heights.

        Note that prcp is corrected with the precipitation factor and that
        all other model biases (temp and prcp) are applied.

        Returns
        -------
        tuple
            Mean temperature, and sums of melt temperature,
            precipitation, and solid precipitation.
        """
        t, tmelt, prcp, prcpsol = self._get_2d_annual_climate(
            heights=heights, year=year)
        myr = date_to_floatyear(np.repeat(int(np.floor(year)), 12),
                                np.arange(1, 13))
        days_of_month = [self.days_in_month(year=yr) for yr in myr]
        # get tmelt for the entire month
        tmelt *= days_of_month

        return (t.mean(axis=1), tmelt.sum(axis=1),
                prcp.sum(axis=1), prcpsol.sum(axis=1))

    def get_monthly_mb(self,
                       heights: np.ndarray,
                       year: float = None,
                       add_climate: bool = False,
                       **kwargs,
                       ) -> np.float64 or tuple:
        """Get monthly mass balance.

        Parameters
        ----------
        heights : array_like
            Heights in m.
        year : float, optional
            The year (in the "floating year" convention). Default None.
        add_climate : bool, default False
            Additionally returns mean temperature and the sums of melt
            temperature, total precipitation, and solid precipitation.
            Avoids recalculating climatology later in some workflows,
            e.g. ``run_with_hydro``.
        **kwargs
            Extra arguments passed to subclasses of this method.

        Returns
        -------
        np.ndarray[np.float64] or tuple[np.ndarray]
            Monthly mass balance in metres of ice per second. If
            ``add_climate`` is True, also returns mean temperature and
            the sums of melt temperature, total precipitation, and
            solid precipitation.
        """
        t, tmelt, prcp, prcpsol = self.get_monthly_climate(heights, year=year)

        # length of the month in days already considered in tmelt in get_monthly_climate
        melt, prcp, prcpsol = self._get_mb_terms(tmelt, prcp, prcpsol,
                                                 heights, **kwargs)
        mb_month = prcpsol - melt
        sec_in_month = self.sec_in_month(year=year)
        mb_month -= (self.bias * sec_in_month / self.sec_in_year(year=year))
        if add_climate:
            return mb_month / sec_in_month / self.ice_density, t, tmelt, prcp, prcpsol
        return mb_month / sec_in_month / self.ice_density

    def get_annual_mb(self, heights, year=None, add_climate=False, **kwargs):
        """Get annual mass balance.

        Parameters
        ----------
        heights : array_like
            Heights in m.
        year : float, optional
            The year (in the "floating year" convention). Default None.
        add_climate : bool, default False
            Additionally returns mean temperature and the sums of melt
            temperature, total precipitation, and solid precipitation.
            Avoids recalculating climatology later in some workflows,
            e.g. ``run_with_hydro``.
        **kwargs
            Extra arguments passed to subclasses of this method.

        Returns
        -------
        np.ndarray[np.float64] or tuple[np.ndarray]
            Annual mass balance in metres of ice per second. If
            ``add_climate`` is True, also returns mean temperature and
            the sums of melt temperature, total precipitation, and
            solid precipitation.
        """
        t, tmelt, prcp, prcpsol = self._get_2d_annual_climate(heights, year)
        myr = date_to_floatyear(np.repeat(int(np.floor(year)), 12),
                                np.arange(1, 13))
        days_of_month = [self.days_in_month(year=yr) for yr in myr]
        # get tmelt for the entire month
        tmelt *= days_of_month

        melt, prcp, prcpsol = self._get_mb_terms(tmelt, prcp, prcpsol,
                                                 heights, **kwargs)
        mb_annual = np.sum(prcpsol - melt, axis=1)
        mb_annual = ((mb_annual - self.bias) / self.sec_in_year(year=year) /
                     self.ice_density)
        if add_climate:
            return (mb_annual, t.mean(axis=1), tmelt.sum(axis=1),
                    prcp.sum(axis=1), prcpsol.sum(axis=1))
        return mb_annual

    # Vectorised versions of get_monthly_mb and get_annual_mb: all the time
    # steps at once

    def has_fast_mb_series(self, time_resolution='annual'):
        # The fast series reproduce the methods of this class. A subclass
        # overriding them (e.g. DailyTIModel) gets the generic loop instead,
        # so that its own methods are used.
        if time_resolution == 'annual':
            names = ['get_annual_mb', '_get_2d_annual_climate']
        elif time_resolution == 'monthly':
            names = ['get_monthly_mb', 'get_monthly_climate']
        else:
            return False
        cls = type(self)
        return all(getattr(cls, n) is getattr(MonthlyTIModel, n) for n in names)

    def _validated_years(self, years):
        # validate_year for each year (checks the bounds, handles repeat)
        years = np.asarray(years, dtype=np.int64)
        uy, inv = np.unique(years, return_inverse=True)
        vy = np.array([self.validate_year(y) for y in uy], dtype=np.int64)
        return vy[inv].reshape(years.shape)

    def _climate_index(self, years, months):
        # Index of (year, month) pairs in the climate time series
        key = self.years.astype(np.int64) * 12 + self.months - 1
        target = (np.asarray(years, dtype=np.int64) * 12 +
                  np.asarray(months, dtype=np.int64) - 1)
        pok = np.clip(np.searchsorted(key, target), 0, len(key) - 1)
        if np.any(key[pok] != target):
            raise ValueError('Some months are not in the climate record.')
        return pok

    def _get_2d_climate_for_index(self, heights, pok):
        # _get_climate_for_index, always 2D (heights x time)
        out = self._get_climate_for_index(heights, pok)
        if np.size(pok) == 1:
            out = tuple(np.reshape(o, (-1, 1)) for o in out)
        return out

    def get_monthly_mb_series(self, heights, years, fl_id=None, fls=None):
        if not self.has_fast_mb_series('monthly'):
            return super().get_monthly_mb_series(heights, years,
                                                 fl_id=fl_id, fls=fls)
        years = np.atleast_1d(np.asarray(years, dtype=np.float64))
        heights = np.atleast_1d(np.asarray(heights, dtype=np.float64))
        y, m = floatyear_to_date(years)
        pok = self._climate_index(self._validated_years(y), m)
        days = np.asarray(self.days_in_month(years))
        sec_in_month = np.asarray(self.sec_in_month(years))
        sec_in_year = np.asarray(self.sec_in_year(years))

        # Same computations as get_monthly_climate and get_monthly_mb, in
        # chunks of time to limit the memory used by the temporaries
        out = np.empty((len(heights), len(years)))
        step = max(1, _MB_SERIES_CHUNK_SIZE // len(heights))
        for i0 in range(0, len(years), step):
            sl = slice(i0, i0 + step)
            _, tmelt, _, prcpsol = self._get_2d_climate_for_index(heights,
                                                                  pok[sl])
            tmelt = tmelt * days[sl]
            melt, _, prcpsol = self._get_mb_terms(tmelt, prcpsol, prcpsol,
                                                  heights, fl_id=fl_id,
                                                  fls=fls)
            mb = prcpsol - melt
            mb -= self.bias * sec_in_month[sl] / sec_in_year[sl]
            out[:, sl] = mb / sec_in_month[sl] / self.ice_density
        return out

    def get_annual_mb_series(self, heights, years, fl_id=None, fls=None):
        if not self.has_fast_mb_series('annual'):
            return super().get_annual_mb_series(heights, years,
                                                fl_id=fl_id, fls=fls)
        years = np.atleast_1d(np.asarray(years, dtype=np.float64))
        heights = np.atleast_1d(np.asarray(heights, dtype=np.float64))
        ny = len(years)
        iyears = np.floor(years).astype(np.int64)
        months = np.tile(np.arange(1, 13), ny)
        pok = self._climate_index(np.repeat(self._validated_years(iyears), 12),
                                  months).reshape(ny, 12)
        # As in get_annual_mb: the length of the months and years of the
        # requested years (not the repeated ones)
        myr = date_to_floatyear(np.repeat(iyears, 12), months)
        days = np.asarray(self.days_in_month(myr)).reshape(ny, 12)
        sec_in_year = np.asarray(self.sec_in_year(years))

        # Same computations as get_annual_mb, in chunks of years
        out = np.empty((len(heights), ny))
        step = max(1, _MB_SERIES_CHUNK_SIZE // (12 * len(heights)))
        for i0 in range(0, ny, step):
            sl = slice(i0, i0 + step)
            n = len(years[sl])
            _, tmelt, _, prcpsol = self._get_2d_climate_for_index(
                heights, pok[sl].ravel())
            tmelt = tmelt * days[sl].ravel()
            melt, _, prcpsol = self._get_mb_terms(tmelt, prcpsol, prcpsol,
                                                  heights, fl_id=fl_id,
                                                  fls=fls)
            mb = prcpsol - melt
            mb = mb.reshape(len(heights), n, 12).sum(axis=2)
            out[:, sl] = (mb - self.bias) / sec_in_year[sl] / self.ice_density
        return out


def _check_for_full_daily_years(years, months, days, use_leap_years=True):
    """Checks that daily data covers full calendar years (01.01. - 31.12.)."""
    nr_of_days = 0
    for yr in np.arange(years[0], years[-1] + 1):
        nr_of_days += get_days_of_year(yr, use_leap_years=use_leap_years)
    len_data_ok = len(years) == nr_of_days
    months_ok = (months[0] == 1) and (months[-1] == 12)
    days_ok = (days[0] == 1) and (days[-1] == 31)
    if not months_ok or not days_ok or not len_data_ok:
        raise InvalidWorkflowError(
            "We now work exclusively with full calendar years (01.01. - "
            "31.12.). Check provided climate data!\nYour current selection: "
            f"{days[0]:02d}.{months[0]:02d}.{years[0]:04d} - "
            f"{days[-1]:02d}.{months[-1]:02d}.{years[-1]:04d}"
            f"\nYour data has {len(years)} timestamps, but we expect "
            f"{nr_of_days}."
        )


def _lazy_climate_series(name):
    """A time series of the climate file, read when it is first needed.

    For the ``DailyTIModel``, which does not read the daily climate file as
    long as the mass balance profiles are enough.
    """

    def fget(self):
        try:
            return self.__dict__['_climate_series'][name]
        except KeyError:
            self._load_climate_series()
            return self.__dict__['_climate_series'][name]

    def fset(self, value):
        self.__dict__.setdefault('_climate_series', {})[name] = value

    return property(fget, fset)


class DailyTIModel(MonthlyTIModel):
    """Daily temperature index model.

    The monthly and annual mass balance are the sums of the daily mass
    balance. With ``use_mb_profiles=True`` they are not computed from all
    the days at each call, but interpolated from the mass balance profiles
    (:py:class:`MBProfiles`) which the task
    :py:func:`oggm.tasks.process_mb_profiles` has computed from the daily
    climate file before the model is created. The result is the same (up to
    round-off), but much faster. The daily climate file is then only read
    when daily values are needed (``get_daily_mb``, ``get_daily_climate``,
    or the attributes ``temp``, ``prcp``, ``grad``, ``years``, ``months``
    and ``days``).

    The profiles need a temperature bias and a precipitation factor which
    are single values: with 12 monthly values, the mass balance is computed
    from all the days. The temperature gradient, the monthly lapse rates
    (``temp_use_lapserates_clim``: the monthly profiles are then used with
    the lapse rate of each month, also for the annual values), the
    precipitation gradient and the local factors of the flowlines are
    applied when the profiles are used: the profiles do not depend on them.

    Attributes
    ----------
    profiles : MBProfiles or None
        the mass balance profiles (None with ``use_mb_profiles=False``).
    """

    temp = _lazy_climate_series('temp')
    prcp = _lazy_climate_series('prcp')
    grad = _lazy_climate_series('grad')
    years = _lazy_climate_series('years')
    months = _lazy_climate_series('months')
    days = _lazy_climate_series('days')

    def __init__(
        self,
        gdir,
        filename: str = 'climate_historical',
        input_filesuffix: str = '_daily',
        settings_filesuffix: str = '',
        fl_id: int = None,
        melt_f: float = None,
        temp_bias: float = None,
        prcp_fac: float = None,
        bias: float = 0.0,
        temp_melt: float = 0.0,
        ys: int = None,
        ye: int = None,
        repeat: bool = False,
        check_calib_params: bool = True,
        check_climate_data: bool = True,
        use_leap_years: bool = True,
        temp_default_gradient: float = None,
        temp_use_lapserates_clim: bool = None,
        prcp_default_gradient: float = None,
        prcp_gradient_min_fac: float = None,
        prcp_top_reduction_zrange: tuple = None,
        use_mb_profiles: bool = None,
        mb_series_cache_size: int = None,
    ):
        """Inherits from MonthlyTIModel.

        Parameters
        ----------
        gdir : GlacierDirectory
            The glacier directory.
        filename : str, default 'climate_historical'
            Set to a different BASENAME if you want to use alternative
            climate data.
        input_filesuffix : str, default '_daily'
            Append a suffix to the climate input filename (useful for
            GCM runs).
        settings_filesuffix : str, optional
            Append a suffix to the settings file (useful for sensitivity
            runs).
        fl_id : int, optional
            If this flowline has been calibrated alone and has specific
            model parameters.
        melt_f : float, optional
            The value of the melt factor you want to use, here the unit
            is kg m-2 day-1 K-1. Defaults to the calibrated value.
        temp_bias : float, optional
            The value of the temperature bias. Defaults to the
            calibrated value.
        prcp_fac : float, optional
            The value of the precipitation factor. Defaults to the
            calibrated value.
        bias : float, default 0.0
            The value of the calibration bias [mm we yr-1]. Defaults to
            the calibrated value. Note that this bias is *subtracted*
            from the computed MB. Indeed:
            BIAS = MODEL_MB - REFERENCE_MB.
        temp_melt : float, default 0.0
            The threshold for the air temperature above which ice melt is
            assumed to occur (0°C the default for daily mb models).
        ys : int, optional
            The end of the climate period where the MB model is valid.
            Defaults to the period with available data.
        ye : int, optional
            The end of the climate period where the MB model is valid.
            Defaults to the period with available data.
        repeat : bool, default False
            Whether the climate period given by [ys, ye] should be
            repeated indefinitely in a circular way.
        check_calib_params : bool, default True
            OGGM will try hard not to use wrongly calibrated parameters
            by checking the global parameters used during calibration
            and the ones you are using at run time. If they don't
            match, it will raise an error. The baseline climate source
            is compared as well, but only when running with the
            baseline climate itself (``filename='climate_historical'``):
            runs forced with other data such as GCMs are expected to use
            a different climate source. Set to ``False`` to suppress
            this check.
        check_climate_data : bool, default True
            If True, check the climate input data is provided in total
            years and that the length matches.
        use_leap_years : bool, default True
            If the calendar should use leap years.
        temp_default_gradient, temp_use_lapserates_clim,
        prcp_default_gradient, prcp_gradient_min_fac,
        prcp_top_reduction_zrange : optional
            See :py:class:`MonthlyTIModel`.
        use_mb_profiles : bool, optional
            Whether to use the mass balance profiles for the monthly and
            annual mass balance. The profiles are precomputed sums of the
            daily climate, so the model does not have to go through every
            day at each call. This is much faster and gives the same
            result (up to round-off).

            The profiles must exist before the model is created: run
            :py:func:`oggm.tasks.process_mb_profiles` for this climate
            file, with the same ``temp_melt``, ``temp_all_solid`` and
            ``temp_all_liq`` as this model. An error is raised if they
            are missing or do not fit.

            If ``False``, the mass balance is computed from all the days
            at each call. If ``None`` (default),
            ``gdir.settings['use_mb_profiles']`` is used.
        mb_series_cache_size : int, optional
            With the mass balance profiles, ``get_annual_mb_series`` and
            ``get_monthly_mb_series`` (and ``get_specific_mb`` for several
            time steps) remember the climate of their last calls: this
            many of them. A call with the same heights, time steps and
            temperature bias as a remembered one is then much faster,
            which helps when only ``melt_f`` or ``prcp_fac`` change between
            the calls (e.g. in a calibration). The results are the same.

            Set to 0 to switch it off. If ``None`` (default),
            ``gdir.settings['mb_series_cache_size']`` is used. The memory
            used for it is limited by
            ``gdir.settings['mb_series_cache_max_mb']``: the oldest calls
            are forgotten first, and a series which is larger than this
            limit is not remembered at all.
        """

        self.settings_filesuffix = settings_filesuffix
        gdir.settings_filesuffix = settings_filesuffix
        if use_mb_profiles is None:
            use_mb_profiles = gdir.settings['use_mb_profiles']
        self.use_mb_profiles = bool(use_mb_profiles)
        self.profiles = None
        if mb_series_cache_size is None:
            mb_series_cache_size = gdir.settings['mb_series_cache_size']
        self.mb_series_cache_size = int(mb_series_cache_size)
        self._mb_series_cache_max_bytes = (
            gdir.settings['mb_series_cache_max_mb'] * 1e6)
        self._mb_series_cache = {}

        super(DailyTIModel, self).__init__(
            gdir=gdir,
            filename=filename,
            input_filesuffix=input_filesuffix,
            settings_filesuffix=settings_filesuffix,
            fl_id=fl_id,
            melt_f=melt_f,
            temp_bias=temp_bias,
            prcp_fac=prcp_fac,
            bias=bias,
            temp_melt=temp_melt,
            ys=ys,
            ye=ye,
            repeat=repeat,
            check_calib_params=check_calib_params,
            check_climate_data=check_climate_data,
            use_leap_years=use_leap_years,
            temp_default_gradient=temp_default_gradient,
            temp_use_lapserates_clim=temp_use_lapserates_clim,
            prcp_default_gradient=prcp_default_gradient,
            prcp_gradient_min_fac=prcp_gradient_min_fac,
            prcp_top_reduction_zrange=prcp_top_reduction_zrange,
        )

    def _check_for_full_years(self):
        _check_for_full_daily_years(self.years, self.months, self.days,
                                    use_leap_years=self.use_leap_years)

    # The climate: from the mass balance profiles, and from the daily
    # climate file only if needed

    def _init_climate(self, ys, ye, check_climate_data):
        self._climate_file_args = (ys, ye, check_climate_data)
        self._climate_series = {}
        if not self.use_mb_profiles:
            self._read_climate_file(ys, ye, check_climate_data)
            return

        self.profiles = self._read_mb_profiles()
        self.ref_hgt = self.profiles.attrs['ref_hgt']
        self.climate_source = self.profiles.attrs['climate_source']

        # The period of the model, from the years of the profiles
        years = self.profiles.annual.key
        n_days = self.profiles.annual.n_days
        pok = np.ones(len(years), dtype=bool)
        if ys is not None:
            pok &= years >= ys
        if ye is not None:
            pok &= years <= ye
        years, n_days = years[pok], n_days[pok]
        full_years = len(years) > 0 and np.all(np.diff(years) == 1) and all(
            n == self.days_in_year(yr) for yr, n in zip(years, n_days))
        if not full_years:
            # Incomplete years (profiles computed without the check of the
            # climate data), or no year at all: the climate file tells, as
            # without profiles
            self._load_climate_series()
            return
        self.ys = years[0]
        self.ye = years[-1]
        self.ys_float = date_to_floatyear(self.ys, 1, 1)
        self.ye_float = date_to_floatyear(self.ye, 12, 31)

    def _read_mb_profiles(self):
        """Reads the mass balance profiles and checks that they fit."""
        fp_clim = self.gdir.get_filepath(self.filename,
                                         filesuffix=self.input_filesuffix)
        fp = _mb_profiles_filepath(self.gdir, filename=self.filename,
                                   input_filesuffix=self.input_filesuffix)
        what = (f'({self.gdir.rgi_id}) The mass balance profiles of the '
                f'climate file {os.path.basename(fp_clim)}')
        hint = (' Run `tasks.process_mb_profiles(gdir, '
                f"filename='{self.filename}', "
                f"input_filesuffix='{self.input_filesuffix}', "
                f'temp_melt={self.temp_melt}, '
                f'use_leap_years={bool(self.use_leap_years)})` with the '
                'settings of this model first, or set '
                '`use_mb_profiles=False` to compute the mass balance without '
                'the profiles (slower).')
        if not os.path.exists(fp):
            raise InvalidWorkflowError(f'{what} are needed by the '
                                       'DailyTIModel, but they do not exist.'
                                       + hint)
        profiles = MBProfiles.from_netcdf(fp)
        attrs = profiles.attrs
        # Without climate file there is nothing the profiles could not fit
        # to (only daily values are not available then)
        if (os.path.exists(fp_clim) and
                not _mb_profiles_fit_climate_file(attrs, fp_clim)):
            raise InvalidWorkflowError(f'{what} were not computed from the '
                                       'climate file as it is now.' + hint)
        for k in ['temp_melt', 'temp_all_solid', 'temp_all_liq']:
            if getattr(profiles, k) != float(getattr(self, k)):
                raise InvalidWorkflowError(
                    f'{what} were computed with {k}={getattr(profiles, k)}, '
                    f'but the model uses {k}={getattr(self, k)}.' + hint)
        if bool(attrs.get('use_leap_years', True)) != bool(self.use_leap_years):
            raise InvalidWorkflowError(
                f'{what} were computed with use_leap_years='
                f"{bool(attrs.get('use_leap_years', True))}, but the model "
                f'uses use_leap_years={bool(self.use_leap_years)}.' + hint)
        return profiles

    def _load_climate_series(self):
        """Reads the time series of the daily climate file."""
        fp = self.gdir.get_filepath(self.filename,
                                    filesuffix=self.input_filesuffix)
        if not os.path.exists(fp):
            raise InvalidWorkflowError(
                f'({self.gdir.rgi_id}) The daily climate file {fp} does not '
                'exist: without it only the monthly and annual values from '
                'the mass balance profiles are available.')
        # The period of the model stays what it is (it may have been
        # changed since the model was created)
        period = {k: self.__dict__[k]
                  for k in ['ys', 'ye', 'ys_float', 'ye_float']
                  if self.__dict__.get(k) is not None}
        self._read_climate_file(*self._climate_file_args)
        self.__dict__.update(period)

    @property
    def _climate_series_loaded(self):
        return 'temp' in self.__dict__.get('_climate_series', {})

    @property
    def _use_profiles(self):
        # The profiles are for one temperature bias and one precipitation
        # factor per period
        return (self.profiles is not None and
                np.ndim(self._temp_bias) == 0 and
                np.ndim(self._prcp_fac) == 0)

    def _temp_offset(self, heights, month=None):
        # The coordinate of the profiles: temperature offset to the
        # temperature of the climate file. With the monthly lapse rates it
        # is the one of a month.
        heights = np.asarray(heights, dtype=np.float64)
        if self._temp_lapserates_clim is None:
            grad = self.temp_default_gradient
        else:
            grad = self._temp_lapserates_clim[month - 1]
        return self._temp_bias + grad * (heights - self.ref_hgt)

    def _profiles_prcp_fac(self, heights):
        # What the precipitation of the profiles is multiplied with: the
        # precipitation factor and the precipitation gradient with height
        fac_z = self._get_prcp_height_factor(
            np.asarray(heights, dtype=np.float64))
        if fac_z is None:
            return self._prcp_fac
        return self._prcp_fac * fac_z

    def _profiles_climate(self, heights, year, month=None):
        """Climate of one month or one calendar year from the profiles.

        With the temperature bias, the precipitation factor and the
        temperature and precipitation gradients of the model.
        """
        if month is not None:
            out = self.profiles.get_monthly_climate(
                self._temp_offset(heights, month), year, month)
        elif self._temp_lapserates_clim is None:
            out = self.profiles.get_annual_climate(
                self._temp_offset(heights), year)
        else:
            # the months of the year, each one with its lapse rate
            periods = self.profiles.monthly
            first = MBProfiles.month_key(year, 1)
            sel = np.nonzero((periods.key >= first) &
                             (periods.key < first + 12))[0]
            if len(sel) == 0:
                raise ValueError(f'Year {year} is not available in the '
                                 'profiles.')
            out = [0., 0., 0., 0.]
            for i in sel:
                m = int(periods.key[i] - first) + 1
                clim = self.profiles.get_monthly_climate(
                    self._temp_offset(heights, m), year, m)
                out[0] += clim[0] * periods.n_days[i]
                for j in (1, 2, 3):
                    out[j] += clim[j]
            out[0] /= periods.n_days[sel].sum()
        t, tmelt, prcp, prcpsol = out
        fac = self._profiles_prcp_fac(heights)
        return t, tmelt, prcp * fac, prcpsol * fac

    # As long as the time series are not read, a new (single) temperature
    # bias or precipitation factor is only stored: it is applied when the
    # profiles are used, and when the time series are read.

    @property
    def prcp_fac(self):
        """Precipitation factor (default: gdir.settings['prcp_fac'])

        Called factor to make clear that it is a multiplicative factor in
        contrast to the additive temperature bias
        """
        return self._prcp_fac

    @prcp_fac.setter
    def prcp_fac(self, new_prcp_fac):
        if self._climate_series_loaded or np.ndim(new_prcp_fac) != 0:
            MonthlyTIModel.prcp_fac.fset(self, new_prcp_fac)
            return
        if new_prcp_fac <= 0:
            raise InvalidParamsError('prcp_fac has to be above zero!')
        self._prcp_fac = new_prcp_fac

    @property
    def temp_bias(self):
        """Add a temperature bias to the time series"""
        return self._temp_bias

    @temp_bias.setter
    def temp_bias(self, new_temp_bias):
        if self._climate_series_loaded or np.ndim(new_temp_bias) != 0:
            MonthlyTIModel.temp_bias.fset(self, new_temp_bias)
            return
        self._temp_bias = new_temp_bias

    def get_annual_climate(self, heights, year=None):
        if self._use_profiles:
            year = self.validate_year(year=np.floor(year))
            return self._profiles_climate(heights, int(year))

        t, tmelt, prcp, prcpsol = self._get_2d_annual_climate(heights, year)

        return (t.mean(axis=1), tmelt.sum(axis=1),
                prcp.sum(axis=1), prcpsol.sum(axis=1))

    def _get_2d_monthly_climate(
        self, heights: np.ndarray, year: float = None
    ) -> tuple:
        y, m = floatyear_to_date(year)
        y = self.validate_year(year=y)
        pok = np.where((self.years == y) & (self.months == m))[0]

        t, tmelt, prcp, prcpsol = self._get_climate_for_index(
            heights=heights, pok=pok)

        return t, tmelt, prcp, prcpsol

    def get_monthly_climate(
        self, heights: np.ndarray, year: float = None
    ) -> tuple:
        """Monthly climate information at given heights.

        Note that prcp is corrected with the precipitation factor and that
        all other model biases (temp and prcp) are applied.

        Parameters
        ----------
        heights : np.ndarray[np.float64]
            Heights in m.
        year : float, optional
            The year (in the "floating year" convention). Default None.

        Returns
        -------
        tuple[np.ndarray]
            Temperatures, melt temperatures, total precipitation, and
            solid precipitation.
        """
        if self._use_profiles:
            y, m = floatyear_to_date(year)
            y = self.validate_year(year=y)
            return self._profiles_climate(heights, y, m)

        t, tmelt, prcp, prcpsol = self._get_2d_monthly_climate(heights, year)

        return (t.mean(axis=1), tmelt.sum(axis=1),
                prcp.sum(axis=1), prcpsol.sum(axis=1))

    def get_daily_climate(self,
                          heights: np.ndarray,
                          year: float = None,
                          ) -> tuple:
        """Daily climate information at given heights.

        Note that prcp is corrected with the precipitation factor and that
        all other model biases (temp and prcp) are applied.

        Parameters
        ----------
        heights : np.ndarray[np.float64]
            Heights in m.
        year : float, optional
            The year (in the "floating year" convention). Default None.

        Returns
        -------
        tuple[np.ndarray]
            Temperatures, melt temperatures, total precipitation, and
            solid precipitation.
        """
        y, m, d = floatyear_to_date(year, return_day=True)
        y = self.validate_year(year=y)
        pok = np.where((self.years == y) &
                       (self.months == m) &
                       (self.days == d))[0][0]

        t, tmelt, prcp, prcpsol = self._get_climate_for_index(
            heights=heights, pok=pok, )

        return t, tmelt, prcp, prcpsol

    def get_daily_mb(self,
                     heights: np.ndarray,
                     year: int = None,
                     add_climate: bool = False,
                     **kwargs,
                     ) -> np.float64 or tuple:
        """Get daily mass balance.

        Accounts for leap years by default.

        Parameters
        ----------
        heights : array_like
            Heights in m.
        year : int, optional
            The year (in the "floating year" convention). Default None.
        add_climate : bool, default False
            Additionally returns mean temperature and the sums of melt
            temperature, total precipitation, and solid precipitation.
            Avoids recalculating climatology later in some workflows,
            e.g. ``run_with_hydro``.
        **kwargs
            Extra arguments passed to subclasses of this method.

        Returns
        -------
        np.ndarray[np.float64] or tuple[np.ndarray]
            Daily mass balance in metres of ice per second. If
            ``add_climate`` is True, also returns mean temperature and
            the sums of melt temperature, total precipitation, and
            solid precipitation.
        """
        t, tmelt, prcp, prcpsol = self.get_daily_climate(heights, year=year)

        melt, prcp, prcpsol = self._get_mb_terms(tmelt, prcp, prcpsol,
                                                 heights, **kwargs)
        mb_daily = prcpsol - melt
        mb_daily -= (self.bias * SEC_IN_DAY / self.sec_in_year(year=year))

        if add_climate:
            return (mb_daily / SEC_IN_DAY / self.ice_density,
                    t, tmelt, prcp, prcpsol)
        return mb_daily / SEC_IN_DAY / self.ice_density

    def get_monthly_mb(self,
                       heights: np.ndarray,
                       year: float = None,
                       add_climate: bool = False,
                       **kwargs,
                       ) -> np.float64 or tuple:
        """Get monthly mass balance.

        Parameters
        ----------
        heights : np.ndarray
            Heights in m.
        year : float, optional
            The year (in the "floating year" convention). Default None.
        add_climate : bool, default False
            Additionally returns mean temperature and the sums of melt
            temperature, total precipitation, and solid precipitation.
            Avoids recalculating climatology later in some workflows,
            e.g. ``run_with_hydro``.
        **kwargs
            Extra arguments passed to subclass implementations of this
            method.


        Returns
        -------
        np.float64 or tuple[np.ndarray]
            Monthly mass balance in metres of ice per second. If
            ``add_climate`` is True, also returns mean temperature and
            the sums of melt temperature, total precipitation, and
            solid precipitation.
        """
        if self._use_profiles:
            # the monthly sums, from the profiles
            t, tmelt, prcp, prcpsol = self.get_monthly_climate(heights,
                                                               year=year)
            melt, prcp, prcpsol = self._get_mb_terms(tmelt, prcp, prcpsol,
                                                     heights, **kwargs)
            mb_month = prcpsol - melt
        else:
            # the sum of all days of the month
            t, tmelt, prcp, prcpsol = self._get_2d_monthly_climate(heights,
                                                                   year)
            melt, prcp, prcpsol = self._get_mb_terms(tmelt, prcp, prcpsol,
                                                     heights, **kwargs)
            mb_month = np.sum(prcpsol - melt, axis=1)
            if add_climate:
                t, tmelt, prcp, prcpsol = (t.mean(axis=1), tmelt.sum(axis=1),
                                           prcp.sum(axis=1),
                                           prcpsol.sum(axis=1))
        sec_in_month = self.sec_in_month(year=year)
        mb_month -= (self.bias * sec_in_month / self.sec_in_year(year=year))

        if add_climate:
            return (mb_month / sec_in_month / self.ice_density,
                    t, tmelt, prcp, prcpsol)

        return mb_month / sec_in_month / self.ice_density

    def get_annual_mb(self,
                      heights: np.ndarray,
                      year: float = None,
                      add_climate: bool = False,
                      **kwargs,
                      ) -> np.float64 or tuple:
        """Get annual mass balance.

        This is equivalent to taking the sum of ``get_daily_mb``.

        Parameters
        ----------
        heights : array_like
            Heights in m.
        year : float, optional
            The year (in the "floating year" convention). Default None.
        add_climate : bool, default False
            Additionally returns mean temperature and the sums of melt
            temperature, total precipitation, and solid precipitation.
            Avoids recalculating climatology later in some workflows,
            e.g. ``run_with_hydro``.
        **kwargs
            Extra arguments passed to ``get_2d_temperature``.

        Returns
        -------
        np.ndarray[np.float64] or tuple[np.ndarray]
            Annual mass balance in metres of ice per second. If
            ``add_climate`` is True, also returns mean temperature and
            the sums of melt temperature, total precipitation, and
            solid precipitation.
        """
        if self._use_profiles:
            # the annual sums, from the profiles
            t, tmelt, prcp, prcpsol = self.get_annual_climate(heights,
                                                              year=year)
            melt, prcp, prcpsol = self._get_mb_terms(tmelt, prcp, prcpsol,
                                                     heights, **kwargs)
            mb_annual = prcpsol - melt
        else:
            # the sum of all days of the year
            t, tmelt, prcp, prcpsol = self._get_2d_annual_climate(heights,
                                                                  year)
            melt, prcp, prcpsol = self._get_mb_terms(tmelt, prcp, prcpsol,
                                                     heights, **kwargs)
            mb_annual = np.sum(prcpsol - melt, axis=1)
            if add_climate:
                t, tmelt, prcp, prcpsol = (t.mean(axis=1), tmelt.sum(axis=1),
                                           prcp.sum(axis=1),
                                           prcpsol.sum(axis=1))
        mb_annual = ((mb_annual - self.bias) / self.sec_in_year(year=year) /
                     self.ice_density)

        if add_climate:
            return mb_annual, t, tmelt, prcp, prcpsol
        return mb_annual

    # All the time steps at once, from the profiles

    def has_fast_mb_series(self, time_resolution='annual'):
        if self._use_profiles and time_resolution in ('annual', 'monthly'):
            return True
        return super().has_fast_mb_series(time_resolution)

    def _profiles_series_climate(self, time_resolution, heights, years,
                                 months=None):
        """``tempformelt`` and solid precipitation of several periods.

        Parameters
        ----------
        time_resolution : str
            'annual' or 'monthly'
        heights : array
            the heights (1D)
        years : array of int
            the (validated) calendar years of the periods
        months : array of int
            the months of the periods ('monthly' only)

        Returns
        -------
        (tempformelt, prcpsol) : two arrays of shape (len(years),
        len(heights)). They include the temperature bias, but the solid
        precipitation is for a precipitation factor of one and without the
        precipitation gradient: they do not depend on ``melt_f`` and
        ``prcp_fac``. The arrays may come from the cache and are read-only.
        """
        heights = np.asarray(heights, dtype=np.float64)
        years = np.asarray(years, dtype=np.int64)
        if months is not None:
            months = np.asarray(months, dtype=np.int64)

        # A routine which changes melt_f or prcp_fac only (a calibration)
        # asks for the same series again and again: the last ones are kept.
        # Another temperature bias, other heights or time steps are another
        # entry, so that nothing has to be reset when they change. A series
        # which alone needs more memory than the cache may use is not kept.
        nbytes = 2 * 8 * years.size * heights.size
        use_cache = (self.mb_series_cache_size > 0 and
                     nbytes <= self._mb_series_cache_max_bytes)
        if use_cache:
            key = (time_resolution, float(self._temp_bias),
                   float(self.temp_default_gradient),
                   heights.tobytes(), years.tobytes(),
                   None if months is None else months.tobytes())
            try:
                return self._mb_series_cache[key]
            except KeyError:
                pass

        if self._temp_lapserates_clim is None:
            tau = self._temp_offset(heights)
            if time_resolution == 'annual':
                out = self.profiles.get_annual_series(tau, years)
            else:
                out = self.profiles.get_monthly_series(tau, years, months)
        else:
            # Monthly lapse rates: the monthly profiles, for all the periods
            # of one calendar month at once
            out = (np.zeros((years.size, heights.size)),
                   np.zeros((years.size, heights.size)))
            found = np.zeros(years.size, dtype=bool)
            for m in range(1, 13):
                tau = self._temp_offset(heights, m)
                if time_resolution == 'annual':
                    # the sum of the months of each year (those which are
                    # there, see _profiles_climate)
                    sel = np.nonzero(np.isin(
                        MBProfiles.month_key(years, m),
                        self.profiles.monthly.key))[0]
                    found[sel] = True
                    if len(sel) == 0:
                        continue
                    clim = self.profiles.get_monthly_series(
                        tau, years[sel], np.full(len(sel), m))
                    for o, c in zip(out, clim):
                        o[sel] += c
                    continue
                sel = np.nonzero(months == m)[0]
                if len(sel) == 0:
                    continue
                clim = self.profiles.get_monthly_series(tau, years[sel],
                                                        months[sel])
                for o, c in zip(out, clim):
                    o[sel] = c
            if time_resolution == 'annual' and not np.all(found):
                raise ValueError('Some of the requested periods are not '
                                 'available in the profiles.')

        if use_cache:
            for a in out:
                # they are shared by all the calls with this key
                a.flags.writeable = False
            cache = self._mb_series_cache
            cache[key] = out
            # forget the oldest entries if there are too many, or if they
            # need too much memory together
            while (len(cache) > self.mb_series_cache_size or
                   sum(a.nbytes for v in cache.values() for a in v) >
                   self._mb_series_cache_max_bytes):
                del cache[next(iter(cache))]
        return out

    def __getstate__(self):
        # The cache is not copied or pickled with the model
        state = self.__dict__.copy()
        state['_mb_series_cache'] = {}
        return state

    def get_monthly_mb_series(self, heights, years, fl_id=None, fls=None):
        if not self._use_profiles:
            return super().get_monthly_mb_series(heights, years,
                                                 fl_id=fl_id, fls=fls)
        years = np.atleast_1d(np.asarray(years, dtype=np.float64))
        heights = np.atleast_1d(np.asarray(heights, dtype=np.float64))
        y, m = floatyear_to_date(years)
        y = self._validated_years(y)
        sec_in_month = np.asarray(self.sec_in_month(years))
        sec_in_year = np.asarray(self.sec_in_year(years))

        # Same computations as get_monthly_mb, in chunks of time to limit
        # the memory used by the temporaries
        out = np.empty((len(heights), len(years)))
        prcp_fac = np.reshape(self._profiles_prcp_fac(heights), (-1, 1))
        step = max(1, _MB_SERIES_CHUNK_SIZE // len(heights))
        for i0 in range(0, len(years), step):
            sl = slice(i0, i0 + step)
            tmelt, prcpsol = self._profiles_series_climate(
                'monthly', heights, y[sl], m[sl])
            prcpsol = prcpsol.T * prcp_fac
            melt, _, prcpsol = self._get_mb_terms(tmelt.T, prcpsol, prcpsol,
                                                  heights, fl_id=fl_id,
                                                  fls=fls)
            mb = prcpsol - melt
            mb -= self.bias * sec_in_month[sl] / sec_in_year[sl]
            out[:, sl] = mb / sec_in_month[sl] / self.ice_density
        return out

    def get_annual_mb_series(self, heights, years, fl_id=None, fls=None):
        if not self._use_profiles:
            return super().get_annual_mb_series(heights, years,
                                                fl_id=fl_id, fls=fls)
        years = np.atleast_1d(np.asarray(years, dtype=np.float64))
        heights = np.atleast_1d(np.asarray(heights, dtype=np.float64))
        y = self._validated_years(np.floor(years).astype(np.int64))
        sec_in_year = np.asarray(self.sec_in_year(years))

        # Same computations as get_annual_mb, in chunks of years
        out = np.empty((len(heights), len(years)))
        prcp_fac = np.reshape(self._profiles_prcp_fac(heights), (-1, 1))
        step = max(1, _MB_SERIES_CHUNK_SIZE // len(heights))
        for i0 in range(0, len(years), step):
            sl = slice(i0, i0 + step)
            tmelt, prcpsol = self._profiles_series_climate(
                'annual', heights, y[sl])
            prcpsol = prcpsol.T * prcp_fac
            melt, _, prcpsol = self._get_mb_terms(tmelt.T, prcpsol, prcpsol,
                                                  heights, fl_id=fl_id,
                                                  fls=fls)
            mb = prcpsol - melt
            out[:, sl] = (mb - self.bias) / sec_in_year[sl] / self.ice_density
        return out


class SfcTypeTIModel(MassBalanceModel):
    """Temperature-Index model with surface type distinction using a bucket
    system.

    Adapted from OGGM/massbalance-sandbox and explained in Schuster et al. 2023.

    Each grid point has buckets of snow and firn of different age. A climate
    step adds the solid precipitation to the youngest bucket and melts the
    buckets from the youngest to the oldest, each one with its own melt
    factor, and then the ice. At the aging dates (each month or each year)
    all buckets get one step older, and the oldest one becomes ice.

    Between two aging dates nothing moves between the buckets. The climate
    steps of a mass balance call are therefore not computed one after the
    other, but all steps between two aging dates at once (the days of a
    month, or the days or months of a year), and their climate is read with
    one call. The results are the same as with single steps up to round-off
    (which stay available as ``_apply_climate_step_and_aging_to_buckets``,
    and are used for calls of one climate step and for annual climate), but
    with daily climate the model is more than ten times faster. The mass
    balance and the melt of each climate step, the buckets (``store_buckets``,
    ``store_buckets_dates``) and the snowline (``store_snowline``,
    ``store_snowline_dates``) are stored as with single steps.
    """

    def __init__(
        self,
        gdir,
        settings_filesuffix: str = "",
        use_leap_years: bool = True,
        mb_model_class=MonthlyTIModel,
        climate_resolution: str = "monthly",
        aging_frequency: str = "monthly",
        melt_f_ratio: float = 0.5,
        melt_f_change: str = "neg_exp",
        tau_e: float = 1.0,
        ys: int = None,
        spinup_years: int = 6,
        save_spinup_mbs: bool = True,
        spinup_buckets: np.ndarray = None,
        fl = None,
        use_main_fl_from: str = 'inversion_flowlines',
        hbins: ArrayLike = None,
        store_buckets: bool or str = False,
        store_buckets_dates: ArrayLike = None,
        use_previous_mbs: bool = False,
        store_snowline: bool = False,
        snow_density: float = 300,
        density_change: str = "neg_exp",
        store_snowline_dates: ArrayLike = None,
        snowline_interpolation: bool = True,
        **kwargs,
    ):
        """Surface type temperature index model.

        Parameters
        ----------
        gdir : GlacierDirectory
            The glacier directory.
        settings_filesuffix : str, optional
            append a suffix to the settings file (useful for
            sensitivity runs).
        use_leap_years : bool, default True
            If the calendar should use leap years.
        mb_model_class : MassBalanceModel, default ``DailyTIModel``
            The MassBalanceModel to use together with surface type tracking.
            Options are DailyTIModel and MonthlyTIModel.
        climate_resolution : str, default 'annual'
            Temporal mass balance resolution. Options are 'annaul', 'monthly'
            and 'daily', but the mb_model_class need to be able to provide this
            resolution.
        aging_frequency : str, default "annual"
            Frequency at which the buckets are moved to the next one (= getting
            older). Options are "annual" or "monthly".
            If annual, the model uses one snow and (spinup_years-1) firn buckets.
            If monthly, the snow ages over the number of months * spinup_years.
        melt_f_ratio : float, default 0.5
            Ratio of snow melt factor to ice melt factor.
            Between 0 and 1, where 1 is no surface type distinction.
            Default 0.5 to match GloGEM.
        melt_f_change : str, default "neg_exp"
            How the snow melt factor changes relative to the ice melt
            factor, either "linear" or "neg_exp" (see `tau_e` for the equation).
        tau_e : float, default 1
            Only used if melt_f_change is 'neg_exp'. It describes how fast the
            snow melt factor approximates to the ice melt factor via
            melt_f=melt_f_ice+(melt_f_snow-melt_f_ice)*np.exp(-time_yr/tau_e_fold_yr)
            Must be larger than zero to prevent ``melt_f`` being set to NaN in
            the first bucket.
        ys : int, default None
            The initial year from where we want to get mb values. This means the
            bucket system is spun up so that at ys for the first time ice
            can form. For spinup the years ys - spinup_years up to ys are used.
            If None (the default), ys is not fixed at initialisation. Instead
            it is set the first time get_annual_mb, get_monthly_mb or
            get_daily_mb is called, using the first requested year (rounded
            down to the next integer year via np.floor), and the buckets are
            initialised at that point. Every call to reset_state resets ys
            back to None again, so it is re-derived on the next call. If ys
            is explicitly provided here, it is fixed and unaffected by
            reset_state.
        spinup_years : int, default 6
            Number of spinup years. This defines the number of buckets we use
            (see aging_frequency for explanation). The minimum allowed value is
            1 (corresponds to only having a snow bucket for
            aging_frequency='annual'). The spinup ensures every bucket has the
            opportunity to be filled and ice can form at ys.
        save_spinup_mbs : bool, default False
            If we want to safe the climatic mb and ice mb during the spinup
            period. This is mainly useful for testing.
        spinup_buckets : np.ndarray, default None
            Instead of conducting a spinup of the buckets you can provide the
            initial buckets. It is assumed that these buckets are valid at the
            time ys.
        fl: Flowline, default None
            The flowline for defining the grid-points. If None, the flowline
            defined in `use_main_fl_from` is used. During all consecutive calls
            it is always checked the length of provided heights equals the
            length of the grid-points of the flowline. If the flowline has
            local factors (``local_prcp_factors``, ``local_melt_f_factors``)
            and they are switched on in the settings, they are used for all
            climate steps of the model: ``local_prcp_factors`` for the solid
            precipitation added to the buckets, ``local_melt_f_factors`` for
            the melt of ice only (it is meant for the ice surface, e.g. a
            debris cover: snow and firn melt without it). With ``hbins``,
            the flowline is only used for these factors, which are mapped
            to the height bins with the surface heights of the flowline.
        use_main_fl_from: str, default 'inversion_flowlines'
            If the main flowline of 'inversion_flowlines' or 'model_flowlines'
            should be used. If fl is provided this is ignored.
        hbins: ArrayLike, default None
            Height bins for classifying surface types. Only needed for
            ``ConstantMBModel``. Currently untested!
        store_buckets: bool or str, default False
            If buckets should be stored along the way. Options are 'annual',
            'monthly', 'daily' or False.
        store_buckets_dates: ArrayLike, default []
            In addition to the frequency of when the buckets should be stored
            defined in `store_buckets` you can also provide a few selected dates
            where the buckets should be stored.
        use_previous_mbs: bool, default False
            If True, and you call get_annual_mb, get_monthly_mb or get_daily_mb
            it is checked if the desired year was already computed and return
            this values. In this case the provided heights will be ignored. This
            can be needed for some tasks (e.g. run_with_hydro), but the user
            should be aware that this behaviour is different than other
            mb_models work, because with surface tracking we have included a
            memory of the past. If False and you try to revisit a past year and
            error is raised.
        store_snowline: bool, default False
            Save the snowline in the climate_resolution. The
            snowline is the lowest elevation with snow (interpolated between
            two grid points, see ``snowline_interpolation``). Snow is what is in
            the snow buckets, the same ones as for the melt factor of snow
            and for ``snow_melt``. Older buckets are firn.

            - ``aging_frequency='monthly'``: the snow of the current and of
              the last 11 calendar months (at most 12 months old: on the
              first of a month the snow of the same month of the year
              before is firn already). No start date of a mass balance year
              is used.
            - ``aging_frequency='annual'``: the snow of the current calendar
              year. On the 1st of January there is no snow at all, and
              until it has snowed everywhere the snowline is the edge of
              the snow of this year. Take this into account where the 1st
              of January is in the ablation season (southern hemisphere).
            - ``climate_resolution='annual'``: not useful. All dates are a
              1st of January right after the aging, the stored snowline is
              always ``inf`` (no snow).
        snow_density: float, default 300
            The assumed density of fresh snow.
        density_change: str, default "neg_exp"
            How the density from snow to firn to ice changes over time. The
            options "linear" or "neg_exp" (see `tau_e` for the equation) just
            mimik the implementations for melt_f (assuming a one to one relation
            between melt_f and density). This is currently experimental and
            needs further research.
        store_snowline_dates: ArrayLike, default None
            Float years for which the snowline is stored. If
            given, ``store_snowline`` is switched on and the snowline is
            stored for these dates only, and not for every climate step.
            As for ``store_buckets_dates``, the dates are the dates of the
            buckets, which is one climate step after the applied climate
            (e.g. after the climate of the 31st of January the date is the
            1st of February).
        snowline_interpolation: bool, default True
            If True, the stored snowline is not the height of the lowest
            grid point with snow, but a height between this grid point and
            the next one below (which is snow free). It is where
            the "snow margin" is zero on a line between the two grid points.
            The snow margin is the melt temperature (the sum of the positive
            temperatures the model melts with) which is still needed to melt
            the snow of a grid point (positive), or the melt temperature
            which a snow free grid point got since it last had snow
            (negative). Without it the snowline only takes the heights of
            the grid points and is on average too high by half the distance
            between them. A model which starts from ``spinup_buckets`` does
            not know the second part: its snow free grid points count as
            just snow free, until they had snow once (a model loaded from a
            file knows it).
        **kwargs:
            keyword arguments to pass to the mb_model_class
        """

        self.settings_filesuffix = settings_filesuffix
        gdir.settings_filesuffix = settings_filesuffix

        super(SfcTypeTIModel, self).__init__(gdir=gdir,
                                             use_leap_years=use_leap_years)

        if 'store_snowline_start_month' in kwargs:
            raise InvalidParamsError(
                '`store_snowline_start_month` was removed: the snowline now '
                'uses the snow buckets of the model, the snow of the last 12 '
                'months (see `store_snowline`).')

        # the mass balance model we use to get the climate data, as well as
        # melt_f, prcp_fac and temp_bias
        if mb_model_class not in [MonthlyTIModel, DailyTIModel]:
            raise NotImplementedError(f"mb_model_class: {mb_model_class}")
        self.mb_model_class = mb_model_class.__name__
        self.mbmod = mb_model_class(gdir=gdir,
                                    settings_filesuffix=settings_filesuffix,
                                    **kwargs)
        self.filename = self.mbmod.filename
        self.input_filesuffix = self.mbmod.input_filesuffix
        self.hemisphere = self.mbmod.hemisphere
        self.bias = self.mbmod.bias
        self.ye = self.mbmod.ye

        # if ys is not provided we leave self.ys as None and set it lazily to
        # the first year requested via get_annual_mb, get_monthly_mb or
        # get_daily_mb (see _ensure_buckets_initialized). reset_state also
        # resets self.ys back to None in that case, so it is again derived
        # from the next requested year.
        self._ys_is_dynamic = ys is None
        self.ys = ys

        # cache for the timeseries of float years, see _float_years
        self._float_years_cache = {}
        # caches for the climate steps of a call (see _plan_steps and
        # _get_climate_of_steps). They only depend on the calendar, the
        # climate file and the storage options, not on the parameters of the
        # model: they are kept after a reset_state
        self._plan_cache = {}
        self._time_index_cache = {}
        self._days_in_month_cache = {}

        # check compatibility of aging_frequency and climate_resolution: aging
        # can not happen at higher temporal resolution than the climate steps
        if aging_frequency not in ["annual", "monthly"]:
            raise NotImplementedError(f"aging_frequency. {aging_frequency}")
        climate_and_aging_compatible = True
        if climate_resolution == 'annual':
            if aging_frequency != 'annual':
                climate_and_aging_compatible = False
        elif climate_resolution in ['monthly', 'daily']:
            # currently the fastest aging supported is monthly
            pass
        else:
            raise NotImplementedError(
                f"climate_resolution: {climate_resolution}")
        if not climate_and_aging_compatible:
            raise InvalidParamsError(
                f"The selected climate_resolution '{climate_resolution}' is "
                f"not compatible with an aging_frequency '{aging_frequency}'. "
                "The climate resolution must be the same or shorter than "
                "aging (e.g. you can not age monthly while the climate is "
                "only applied annual).")
        self.aging_frequency = aging_frequency
        self.climate_resolution = climate_resolution

        # stuff related to spinup, only used if spinup_buckets is None
        if spinup_years < 1:
            raise InvalidParamsError("spinup_years needed to be at least 1, you "
                                     f"provided {spinup_years}.")
        self.spinup_years = spinup_years
        self.save_spinup_mbs = save_spinup_mbs
        self.spinup_buckets = spinup_buckets
        if isinstance(self.spinup_buckets, pd.core.frame.DataFrame):
            self.spinup_buckets = self.spinup_buckets.values
        # for models loaded from a file (see load_from_file): the full state
        # (buckets incl. ice, date) to which reset_state has to go back
        self._restart_state = None

        if self.ys is not None:
            self._validate_spinup_climate_data()

        # defining the number of grid points and the spinup heights, either with
        # fl or hbins
        self.hbins = hbins

        # resolve the flowline into grid labels and spinup heights; the fl
        # object itself is not stored — only the derived arrays are needed
        if self.hbins is not None:
            # the grid points are the height bins. A flowline given with
            # them is only used for its local factors (see below)
            _fl = None
        elif fl is not None:
            _fl = fl
        else:
            if use_main_fl_from == 'inversion_flowlines':
                _fl = self.gdir.read_store("inversion_flowlines")[-1]
            elif use_main_fl_from == 'model_flowlines':
                _fl = self.gdir.read_store("model_flowlines")[-1]
            else:
                raise InvalidParamsError("We need a flowline or height bins "
                                         "(hbins) for defining the number of "
                                         "buckets we want to compute!")

        # The local factors (see params.cfg). The buckets belong to the grid
        # points of the flowline, and so do the factors: they are taken from
        # the flowline here and used for all climate steps (also the spinup),
        # whatever the mass balance is called with afterwards. None without
        # a flowline, without factors or when switched off.
        # On height bins (hbins, e.g. in a ConstantMassBalance) there are no
        # grid points: the factors of the flowline given with the bins are
        # mapped to the heights of its surface, as an approximation (exact
        # for this geometry if the heights do not repeat along the
        # flowline; afterwards the factors follow the heights and not the
        # grid points). Outside of the heights of the flowline, the factor
        # of its lowest or highest point is used.
        factors_fl = _fl if _fl is not None else fl
        for k, name in LOCAL_FACTOR_SWITCHES.items():
            fac = None
            if factors_fl is not None and getattr(self.mbmod, k, False):
                fac = getattr(factors_fl, name, None)
            if fac is not None:
                fac = np.array(fac, dtype=np.float64)
                if fac.shape != (factors_fl.nx,):
                    raise InvalidParamsError(
                        f'The flowline has {factors_fl.nx} grid points but '
                        f'{fac.size} `{name}`.')
                if _fl is None:
                    order = np.argsort(factors_fl.surface_h, kind='stable')
                    fac = np.interp(self.hbins,
                                    factors_fl.surface_h[order], fac[order])
            setattr(self, name, fac)

        # create labels for the grid_points and define heights used during spinup
        if _fl is not None:
            # for the flowline we use the distance along the flowline
            self.buckets_grid_point_label = _fl.dx_meter * np.arange(_fl.nx)
            self.spinup_heights = _fl.surface_h
        else:
            # for hbins we just use numbers for the labels
            self.buckets_grid_point_label = np.arange(len(self.hbins))
            self.spinup_heights = self.hbins

        # here we set the names of the buckets, this depends on the
        # aging_frequency and spinup_years
        if self.aging_frequency == "annual":
            firn_buckets = [f"firn_{i}" for i in range(1, self.spinup_years, 1)]
        elif self.aging_frequency == "monthly":
            firn_buckets = [f"firn_{i}" for i in
                            range(1, 12 * self.spinup_years, 1)]
        else:
            raise InvalidParamsError("aging_frequency must be 'annual' or "
                                     "'monthly'")

        # we also add a snow and an ice bucket
        self.buckets = ["snow"] + firn_buckets + ["ice"]

        # number of buckets considered as "snow" (age < 1 year) when splitting
        # the melt by surface type; all older (non-ice) buckets are firn. Note
        # that with annual aging last summer's snow already becomes "firn" at
        # the January aging step, even if it is younger than one year (an
        # inherent discretisation artefact of annual aging).
        if self.aging_frequency == "annual":
            self._nr_snow_buckets = 1
        else:
            self._nr_snow_buckets = min(12, len(self.buckets) - 1)

        # set a template for an empty bucket and mb containers
        self._empty_mb_buckets_np = np.zeros((len(self.buckets_grid_point_label),
                                              len(self.buckets)))

        # stuff related to varying melt_f for each bucket
        if melt_f_ratio <= 0:
            # the melt of the buckets divides by their melt factors
            raise InvalidParamsError('`melt_f_ratio` must be above zero, '
                                     f'you provided {melt_f_ratio}.')
        self.tau_e = tau_e
        self.melt_f_ratio = melt_f_ratio
        self.melt_f_change = melt_f_change
        self.melt_f_buckets = None
        self._melt_f_buckets_np = None
        self.set_melt_f_buckets()

        # stuff related to varying density for each bucket
        self.snow_density = snow_density
        self.density_change = density_change
        self.density_buckets = None
        self._density_buckets_np = None
        self.set_density_buckets()

        # define if some additonal outputs should be saved along the way
        if ((store_buckets == 'monthly' and
             self.climate_resolution == 'annual') or
                (store_buckets == 'daily' and
                 self.climate_resolution != 'daily')):
            raise InvalidParamsError(
                "It is not possible to save the buckets in a higher resolution "
                "than the applied climate! Your selection: store_buckets = "
                f"{store_buckets}, climate_resolution = "
                f"{self.climate_resolution}")
        self.store_buckets = store_buckets
        if store_buckets_dates is not None:
            # if specific dates are provided this overrules store_buckets
            self.store_buckets = True
        self.store_buckets_dates = store_buckets_dates

        # if the user wants to return previously calculated mb values
        self.use_previous_mbs = use_previous_mbs

        # snowline stuff
        self.store_snowline = store_snowline
        self.store_snowline_dates = store_snowline_dates
        self._snowline_dates = None
        if store_snowline_dates is not None:
            # specific dates switch the snowline on, only they are stored
            self.store_snowline = True
            self._snowline_dates = set(
                np.asarray(store_snowline_dates, dtype=float).tolist())
        # the dates which are stored already, see _append_snowlines
        self._snowline_stored_dates = set()
        self.snowline_interpolation = bool(snowline_interpolation)
        # the melt temperature each grid point got since it last had snow,
        # see _get_snowline_excess
        self._snowline_excess = None
        if self.store_snowline:
            self._snowline = []
            self._snowline_year = []
            # this are the height values for the special cases fully snow
            # covered or fully snow free
            self.snowline_inf_values = {}

        # Initialise buckets and conduct a potential spinup. If ys was not
        # provided this is deferred to the first call of get_annual_mb,
        # get_monthly_mb or get_daily_mb (see _ensure_buckets_initialized).
        if self.ys is not None:
            self._init_buckets()

    def reset_state(self):
        if self._ys_is_dynamic:
            # ys will be re-derived from the first year requested at the
            # next call to get_annual_mb, get_monthly_mb or get_daily_mb
            self.ys = None
        else:
            self._init_buckets()

    def _validate_spinup_climate_data(self):
        if self.spinup_buckets is None:
            # check if climate data for spinup is available
            spinup_start = self.ys - self.spinup_years
            try:
                self.mbmod.validate_year(spinup_start)
                self.mbmod.validate_year(self.ys)
            except ValueError as e:
                raise ValueError(
                    "Climate data for spinup not available. We need data for "
                    f"the period {spinup_start} (ys - spinup_years) to "
                    f"{self.ys}, but we get the following error: {e}")

    def _ensure_buckets_initialized(self, year):
        # if ys was not provided at initialisation, derive it from the
        # first requested year and (re-)initialise the buckets
        if self.ys is None:
            self.ys = int(np.floor(year))
            self._validate_spinup_climate_data()
            self._init_buckets()

    def _init_buckets(self):
        # reset some containers for a fresh start
        self.mb_buckets_np = self._empty_mb_buckets_np.copy()  # kg m-2
        # define length of needed timesteps
        first_year = self.ys
        if self.save_spinup_mbs:
            first_year -= self.spinup_years
        if self.climate_resolution == 'annual':
            self.nr_timesteps = len(range(first_year, self.ye + 1))
        elif self.climate_resolution == 'monthly':
            self.nr_timesteps = len(float_years_timeseries(
                y0=first_year, y1=self.ye, include_last_year=True, ))
        elif self.climate_resolution == 'daily':
            self.nr_timesteps = len(float_years_timeseries(
                y0=first_year, y1=self.ye, include_last_year=True,
                daily=True))
        else:
            raise NotImplementedError(
                f"climate_resolution {self.climate_resolution}")

        output_shape = (self.nr_timesteps,  # total nr of timesteps
                        len(self.buckets_grid_point_label))  # nr of grid points
        self._climatic_mb = np.empty(output_shape)  # kg m-2
        self._ice_mb = np.empty(output_shape)  # kg m-2
        self._mb_heights = np.empty(output_shape)  # m
        # melt split by surface type, see
        # _apply_climate_step_and_aging_to_buckets
        self._snow_melt = np.empty(output_shape)  # kg m-2
        self._firn_melt = np.empty(output_shape)  # kg m-2
        self._ice_melt = np.empty(output_shape)  # kg m-2
        self._year_to_index = {}  # saving the array positions of years
        self._current_index = 0  # keep track of last added position

        if self.store_buckets:
            # the mb_buckets are stored in a dict, with key corresponding to the
            # date and the buckets saved as pandas dataframes
            self.mb_buckets_stored = {}

        if self.store_snowline:
            # the snowlines stored so far belong to the old state of the
            # buckets (e.g. to other parameters)
            self._snowline = []
            self._snowline_year = []
            self._snowline_stored_dates = set()
            self.snowline_inf_values = {}
            self._snowline_excess = None

        # now define the initial buckets
        if self.spinup_buckets is not None:
            # ok user provided the initial buckets, check shape and use
            provided_shape = self.spinup_buckets.shape
            needed_shape = self._empty_mb_buckets_np.shape
            if (provided_shape[0] != needed_shape[0] or
                    provided_shape[1] != needed_shape[1] - 1):  # exclude ice
                raise InvalidParamsError(
                    "The provided spinup_buckets have the shape "
                    f"{provided_shape}, but we expect the shape "
                    f"({needed_shape[0]}, {needed_shape[1] - 1}).")

            self.mb_buckets_np = self._empty_mb_buckets_np.copy()
            self.mb_buckets_np[:, :-1] = self.spinup_buckets.copy()
            self.mb_buckets_year = self.ys

            if self._restart_state is not None:
                # the model was loaded from a file: the state also has an
                # ice bucket (ice formed by the last aging step, which is
                # only accounted for in the next climate step) and a date
                # which is not necessarily the start of a year
                (saved_mb_buckets, saved_mb_buckets_year,
                 saved_snowline_excess) = self._restart_state
                self.mb_buckets_np[:] = saved_mb_buckets
                self.mb_buckets_year = saved_mb_buckets_year
                if saved_snowline_excess is not None:
                    # (for snowline_interpolation)
                    self._snowline_excess = saved_snowline_excess.copy()

        else:
            # we need to make a spinup
            # define the spinup timesteps depending on the climate resolution
            spinup_start_year = self.ys - self.spinup_years
            if self.climate_resolution == 'annual':
                spinup_steps = range(spinup_start_year, self.ys)
            elif self.climate_resolution == 'monthly':
                spinup_steps = float_years_timeseries(
                    y0=spinup_start_year, y1=self.ys)[:-1]
            elif self.climate_resolution == 'daily':
                spinup_steps = float_years_timeseries(
                    y0=spinup_start_year, y1=self.ys, daily=True)[:-1]
            else:
                raise NotImplementedError(
                    f"climate_resolution {self.climate_resolution}")

            # do the actual spinup
            self._apply_climate_steps(heights=self.spinup_heights,
                                      years=spinup_steps,
                                      save_mbs=self.save_spinup_mbs)

            assert self.mb_buckets_year == self.ys

    @property
    def mb_buckets(self):
        # returns current snow and firn buckets, but not the ice bucket,
        # for ice look at ice_mb
        return pd.DataFrame(self.mb_buckets_np[:, :-1],
                            index=self.buckets_grid_point_label,
                            columns=self.buckets[:-1],)

    def _stored_array_as_dataframe(self, arr):
        # returns one of the per-timestep storage arrays as a DataFrame with
        # the timesteps as columns and the grid points as index
        pd_dict = {}
        for year in self._year_to_index:
            pd_dict[year] = arr[[self._year_to_index[year]]][0]
        return pd.DataFrame(pd_dict,
                            index=self.buckets_grid_point_label)

    @property
    def climatic_mb(self):
        return self._stored_array_as_dataframe(self._climatic_mb)

    @property
    def ice_mb(self):
        return self._stored_array_as_dataframe(self._ice_mb)

    @property
    def mb_heights(self):
        return self._stored_array_as_dataframe(self._mb_heights)

    def _stored_heights(self, year):
        # heights used at the stored timestep `year`. Same as
        # self.mb_heights[year], without building the full DataFrame (which
        # becomes slow for long runs)
        return self._mb_heights[self._year_to_index[year]]

    @property
    def snow_melt(self):
        # melt of buckets younger than one year, in kg m-2 per climate step
        return self._stored_array_as_dataframe(self._snow_melt)

    @property
    def firn_melt(self):
        # melt of buckets older than one year, in kg m-2 per climate step
        return self._stored_array_as_dataframe(self._firn_melt)

    @property
    def ice_melt(self):
        # gross ice melt in kg m-2 per climate step (in contrast to ice_mb,
        # which also includes newly formed ice from aging)
        return self._stored_array_as_dataframe(self._ice_melt)

    @property
    def columns_thickness_m(self):
        # total thickness of all snow and firn buckets, ignoring ice bucket
        return np.sum(self.buckets_thickness_m, axis=1)

    @property
    def buckets_thickness_m(self):
        # individual thickness of each bucket, ignoring ice bucket
        return self.mb_buckets_np[:, :-1] / self._density_buckets_np[:, :-1]

    @property
    def columns_mass_kg_per_sqm(self):
        return np.sum(self.mb_buckets_np, axis=1)

    @property
    def snowline(self):
        return np.array(self._snowline)

    @property
    def snowline_year(self):
        return np.array(self._snowline_year)

    @property
    def melt_f(self):
        return self.mbmod.melt_f

    @melt_f.setter
    def melt_f(self, value):
        """Set new melt_f and reset the buckets."""
        self.mbmod.melt_f = value
        self.set_melt_f_buckets()
        # Reset state, we do not want to change parameters midway
        self.reset_state()

    @property
    def prcp_fac(self):
        """Precipitation factor"""
        return self.mbmod.prcp_fac

    @prcp_fac.setter
    def prcp_fac(self, value):
        """Set new precipitation factor and reset buckets."""
        self.mbmod.prcp_fac = value
        # Reset state, we do not want to change parameters midway
        self.reset_state()

    @property
    def temp_bias(self):
        return self.mbmod.temp_bias

    @temp_bias.setter
    def temp_bias(self, value):
        """Set new temperature bias and reset buckets."""
        self.mbmod.temp_bias = value
        # Reset state, we do not want to change parameters midway
        self.reset_state()

    def get_monthly_climate(self, heights, year=None):
        """The climate is the one of the underlying mb model."""
        return self.mbmod.get_monthly_climate(heights, year=year)

    def get_annual_climate(self, heights, year=None):
        """The climate is the one of the underlying mb model."""
        return self.mbmod.get_annual_climate(heights, year=year)

    def _add_local_climate(self, t, tmelt, prcp, prcpsol):
        # The climate returned with the mass balance (add_climate): as for
        # the TI models, the snow is the one the mass balance gets (with the
        # local factor), the liquid precipitation does not change
        f_prcp = self.local_prcp_factors
        if f_prcp is not None:
            prcp = prcp + (f_prcp - 1) * prcpsol
            prcpsol = prcpsol * f_prcp
        return t, tmelt, prcp, prcpsol

    def set_melt_f_buckets(self):
        """Set the melt factor for each bucket."""
        if self.melt_f_change == "linear":
            self.melt_f_buckets = dict(
                zip(self.buckets,
                    np.linspace(self.melt_f * self.melt_f_ratio, self.melt_f,
                                len(self.buckets),),
                    )
            )
        elif self.melt_f_change == "neg_exp":
            if self.tau_e <= 0:
                raise InvalidParamsError("`tau_e` must be above zero for"
                                         "`melt_f_change` = 'neg_exp'.")
            buckets_linspace = np.linspace(0, self.spinup_years,
                                           len(self.buckets))
            melt_f_snow = self.melt_f_ratio * self.melt_f
            self.melt_f_buckets = dict(
                zip(self.buckets,
                    self.melt_f + (melt_f_snow - self.melt_f) *
                    np.exp(-buckets_linspace / self.tau_e),
                    )
            )
            # ice bucket should be exactly melt_f (neg_exp only asymptotes)
            self.melt_f_buckets[self.buckets[-1]] = self.melt_f
        else:
            raise NotImplementedError(f"melt_f_change: {self.melt_f_change}")

        # save the melt_f values as pure numpy array
        self._melt_f_buckets_np = np.asarray(
            list(self.melt_f_buckets.values()), dtype=float)[None, :]

    def set_density_buckets(self):
        """Set the density for each bucket."""
        if self.density_change == "linear":
            self.density_buckets = dict(
                zip(self.buckets,
                    np.linspace(self.snow_density, self.ice_density,
                                len(self.buckets),),
                    )
            )
        elif self.density_change == "neg_exp":
            if self.tau_e <= 0:
                raise InvalidParamsError("`tau_e` must be above zero for"
                                         "`density_change` = 'neg_exp'.")
            buckets_linspace = np.linspace(0, self.spinup_years,
                                           len(self.buckets))
            self.density_buckets = dict(
                zip(self.buckets,
                    self.ice_density + (self.snow_density - self.ice_density) *
                    np.exp(-buckets_linspace / self.tau_e),
                    )
            )
            # ice bucket should be exactly ice_density (neg_exp only asymptotes)
            self.density_buckets[self.buckets[-1]] = self.ice_density
        else:
            raise NotImplementedError(f"density_change: {self.density_change}")

        # save the density values as pure numpy array
        self._density_buckets_np = np.asarray(
            list(self.density_buckets.values()), dtype=float)[None, :]

    def _apply_climate_step_and_aging_to_buckets(
        self,
        heights: ArrayLike,
        year: float = None,
        save_mbs: bool = True,
    ):
        """ This is the central method where the magic is happening.

        It gets the climate input data for the provided year, adds fresh snow to
        the snow bucket, and melts the buckets in the correct order. At the end
        it checks if aging is needed, which moves everything into the next older
        bucket.

        Parameters
        ----------

        heights: array_like
           heights used to get the climate input data, need to be the same
           length as the number of defined grid points and in the same order.
           The number of grid points was defined either through fl or hbins at
           initialisation.
        year: float
           year in calendar float year
        save_mbs: bool, default True
            If True, the climatic_mb and the ice_mb are saved. This is set to
            False during spinup

        """

        # Need to provide heights for the same grid points as the bucket was
        # initialized. They also need to be in the same order, but this we can
        # not check
        if len(heights) != len(self.buckets_grid_point_label):
            raise InvalidParamsError(f'Number of heights ({len(heights)}) does '
                                     'not match number of grid points provided '
                                     'on initialization '
                                     f'({len(self.buckets_grid_point_label)}).')

        # get the current buckets, first is snow, last is ice, inbetween firn
        mb_buckets_np = self.mb_buckets_np

        # get the climate data in the defined resolution
        if self.climate_resolution == "annual":
            t, tmelt, prcp, prcpsol = self.mbmod.get_annual_climate(heights, year)
        elif self.climate_resolution == "monthly":
            t, tmelt, prcp, prcpsol = self.mbmod.get_monthly_climate(heights, year)
        elif self.climate_resolution == "daily":
            t, tmelt, prcp, prcpsol = self.mbmod.get_daily_climate(heights, year)
        else:
            raise NotImplementedError(
                f"climate_resolution: {self.climate_resolution}")

        # the local factor of the snow at the grid points. The one of the
        # melt is for the ice only (see below)
        if self.local_prcp_factors is not None:
            prcpsol = prcpsol * self.local_prcp_factors

        # now we use tmelt for melting the buckets in order, the following
        # algorithm is optimized for np arrays smaller to shape (1000, 72),
        # which corresponds to 1000 flowline grid points and 72 buckets (= 6
        # years with monthly aging). We do this only for the snow and firn
        # buckets and deal with ice afterwards. For checking the code I add the
        # shape of variables as comments.

        # here we will save the results, use view to modify in-place
        snow_buckets_new = mb_buckets_np[:, :-1]
        nr_grid_points, nr_buckets = snow_buckets_new.shape
        # we need the sum of the old buckets later for calculating delta kg m-2
        snow_buckets_old_sum = snow_buckets_new.sum(axis=1)
        # melt_f per bucket without ice, (1, nr_buckets)
        melt_f_buckets_firn = self._melt_f_buckets_np[0, : -1]
        # add one axis to tmelt for correct shape, (nr_grid_points, 1)
        tmelt = tmelt[:, None]

        # all solid precip. goes into fresh snow bucket before we start melting
        snow_buckets_new[:, 0] += prcpsol

        if save_mbs:
            # remember the pre-melt state (incl. fresh snow) so we can split
            # the melt by surface type after melting
            buckets_before_melt = snow_buckets_new.copy()

        # now calculate cumulative tfm needed to melt each bucket and subtract
        # available tmelt, finally we convert back to mass in each bucket
        # (nr_grid_points, nr_buckets)
        buckets_kg_m2_cumsum_left = (((snow_buckets_new / melt_f_buckets_firn
                                       ).cumsum(axis=1) - tmelt) *
                                     melt_f_buckets_firn)

        if self.store_snowline and self.snowline_interpolation:
            # The melt temperature which is left after melting the snow
            # buckets is added to the excess, which starts again at zero
            # where snow is left (see _get_snowline_excess)
            last_snow = min(self._nr_snow_buckets, nr_buckets) - 1
            tmelt_left = (-buckets_kg_m2_cumsum_left[:, last_snow] /
                          melt_f_buckets_firn[last_snow])
            excess = self._get_snowline_excess()
            excess += clip_min(tmelt_left, 0)
            excess[tmelt_left < 0] = 0.

        # when the cumsum is negative this bucket and all above have melted
        # completely, (nr_grid_points, nr_buckets)
        melted_buckets = buckets_kg_m2_cumsum_left < 0

        # number of fully melted buckets per grid point, (nr_grid_points,)
        nr_melted_buckets = melted_buckets.sum(axis=1)

        # set melted buckets to zero
        snow_buckets_new[melted_buckets] = 0.0

        # set buckets which have only partially melted
        some_left_buckets = np.where(nr_melted_buckets < nr_buckets)[0]
        if some_left_buckets.size:
            partly_melted_bucket = nr_melted_buckets[some_left_buckets]
            # Set the partially melted bucket to the leftover mass
            snow_buckets_new[some_left_buckets, partly_melted_bucket] = (
                buckets_kg_m2_cumsum_left[some_left_buckets, partly_melted_bucket])

        # Now deal with ice, ice melts where some tmelt is still left after
        # melting all buckets
        all_melted_grid_points = (nr_melted_buckets == nr_buckets)
        if np.any(all_melted_grid_points):
            # convert to tfm using melt_f of last firn bucket
            remaining_tfm = -(buckets_kg_m2_cumsum_left[all_melted_grid_points, -1] /
                              melt_f_buckets_firn[-1])
            # _melt_f_buckets_np[0, -1] is ice melt_f
            ice_melt_kg_m2 = remaining_tfm * self._melt_f_buckets_np[0, -1]
            # the local factor of the melt is the one of the ice surface
            # (e.g. debris cover): snow and firn melt as everywhere
            if self.local_melt_f_factors is not None:
                ice_melt_kg_m2 = (ice_melt_kg_m2 * self.local_melt_f_factors[
                    all_melted_grid_points])
            # we use -= here because there could be some newly formed ice
            # already in the ice bucket after aging
            self.mb_buckets_np[all_melted_grid_points, -1] -= ice_melt_kg_m2
        else:
            ice_melt_kg_m2 = None

        if save_mbs:
            # Calculate the climatic mb as delta of buckets and minus potential
            # ice melt, all in kg m-2
            delta_kg_m2 = (snow_buckets_new.sum(axis=1)  # sum of buckets at the end
                           - snow_buckets_old_sum)  # sum of buckets at the start
            if ice_melt_kg_m2 is not None:
                delta_kg_m2[all_melted_grid_points] -= ice_melt_kg_m2  # ice melt

            # save the climatic mb of this timestep
            self._climatic_mb[self._current_index] = delta_kg_m2

            # Split the melt by surface type: everything that left the snow
            # and firn buckets within this climate step is melt (the aging
            # below only moves mass between buckets and is therefore never
            # counted as melt). "Snow" are the buckets younger than one year.
            # Note that snow_melt + firn_melt + ice_melt = prcpsol -
            # climatic_mb for each timestep. The clip removes tiny negative
            # values caused by floating point errors of the cumsum above.
            per_bucket_melt = np.clip(buckets_before_melt - snow_buckets_new,
                                      0., None)
            nr_snow = self._nr_snow_buckets
            self._snow_melt[self._current_index] = \
                per_bucket_melt[:, :nr_snow].sum(axis=1)
            self._firn_melt[self._current_index] = \
                per_bucket_melt[:, nr_snow:].sum(axis=1)
            # ice melt is the gross melt of ice where all snow and firn
            # buckets have melted completely (in contrast to _ice_mb, which
            # also includes newly formed ice from aging)
            self._ice_melt[self._current_index] = 0.
            if ice_melt_kg_m2 is not None:
                self._ice_melt[self._current_index][all_melted_grid_points] = \
                    ice_melt_kg_m2

        # save the mb of ice, this includes potential ice gain from aging after
        # the call of _bucket_aging and melt where all snow/firn buckets are
        # empty
        if save_mbs:
            self._ice_mb[self._current_index] = self.mb_buckets_np[:, -1].copy()
        # we empty the ice bucket after saving to avoid any double counting
        self.mb_buckets_np[:, -1] = 0.0

        if save_mbs:
            self._mb_heights[self._current_index] = heights

        # at the end we save the year of current index and increase it
        if save_mbs:
            self._year_to_index[year] = self._current_index
            self._current_index += 1

        # update the current year of the buckets, this is set one timestep later
        # to the currently applied climate step (e.g. after applying the climate
        # of January the bucket refers to the first of February)
        if self.climate_resolution == 'annual':
            buckets_yr = int(year) + 1
            buckets_month = 1
            buckets_day = 1
            self.mb_buckets_year = buckets_yr
        elif self.climate_resolution == 'monthly':
            buckets_yr, buckets_month = floatyear_to_date(float(year))
            buckets_day = 1
            # special case when a new year starts
            if buckets_month == 12:
                buckets_yr += 1
                buckets_month = 1
            else:
                buckets_month += 1
            self.mb_buckets_year = date_to_floatyear(buckets_yr, buckets_month)
        elif self.climate_resolution == 'daily':
            buckets_yr, buckets_month, buckets_day = floatyear_to_date(
                float(year), return_day=True)
            # date_to_floatyear can deal with monthly and yearly overflows
            # (e.g. 32.01. == 01.02., and 32.12.2000 == 01.01.2001)
            self.mb_buckets_year = date_to_floatyear(
                buckets_yr, buckets_month, buckets_day + 1)
            # finally we get the values without the overflow for aging below
            buckets_yr, buckets_month, buckets_day = floatyear_to_date(
                self.mb_buckets_year, return_day=True
            )
        else:
            raise NotImplementedError(
                f"climate_resolution: {self.climate_resolution} ")

        # Finally the bucket aging, potentially new formed ice is considered in
        # the next climate step
        if self.aging_frequency == 'annual':
            if self.climate_resolution == 'annual':
                # we need to age each step
                self._bucket_aging()
            elif self.climate_resolution == 'monthly':
                # we age if the bucket month is January (bucket year is always
                # one timestep ahead of current climate year, see above)
                if buckets_month == 1:
                    self._bucket_aging()
            elif self.climate_resolution == 'daily':
                if buckets_month == 1 and buckets_day == 1:
                    self._bucket_aging()
            else:
                raise NotImplementedError(
                    f"climate_resolution: {self.climate_resolution} ")
        elif self.aging_frequency == 'monthly':
            if self.climate_resolution == 'monthly':
                # we need to age each step
                self._bucket_aging()
            elif self.climate_resolution == 'daily':
                if buckets_day == 1:
                    self._bucket_aging()
            else:
                # it is already checked at initialisation that
                # climate_resolution is <= aging_frequency, but if we have
                # overseen something, this should raise
                raise NotImplementedError(
                    f"climate_resolution: {self.climate_resolution} ")
        else:
            raise NotImplementedError(
                f"aging_frequency: {self.aging_frequency} ")

        # check if the resulting bucket should be stored for later
        if self.store_buckets:
            store_current_bucket = False
            if self.store_buckets_dates is not None:
                if self.mb_buckets_year in self.store_buckets_dates:
                    store_current_bucket = True
            elif self.store_buckets == 'annual':
                if buckets_month == 1 and buckets_day == 1:
                    store_current_bucket = True
            elif self.store_buckets == 'monthly':
                if buckets_day == 1:
                    store_current_bucket = True
            elif self.store_buckets == 'daily':
                store_current_bucket = True
            else:
                raise NotImplementedError(f"store_buckets: {self.store_buckets}")

            if store_current_bucket:
                self.mb_buckets_stored[self.mb_buckets_year] = pd.DataFrame(
                    self.mb_buckets_np[:, :-1].copy(),
                    index=self.buckets_grid_point_label,
                    columns=self.buckets[:-1],)

        # store snowline
        if self.store_snowline:
            self._append_snowline_of_buckets(heights)

        # nothing to return as every thing is stored is some variables
        return None

    def _append_snowline_of_buckets(self, heights):
        """Stores the snowline of the current buckets (see _append_snowlines).

        Parameters
        ----------
        heights : array_like
            the heights of the grid points
        """
        if (self._snowline_dates is not None and
                self.mb_buckets_year not in self._snowline_dates):
            # not a date which is wanted
            return
        # snow is what is in the snow buckets (younger than 12 months)
        snow_buckets = self.mb_buckets_np[:, :self._nr_snow_buckets]
        not_melted_layers = np.any(snow_buckets > 0, axis=1)
        margin = None
        if self.snowline_interpolation:
            # the melt temperature needed to melt the snow, or minus the
            # one the grid point got since it last had snow
            melt_f = self._melt_f_buckets_np[0, :snow_buckets.shape[1]]
            margin = np.where(not_melted_layers,
                              (snow_buckets / melt_f).sum(axis=1),
                              -self._get_snowline_excess())[:, None]
        self._append_snowlines(heights, not_melted_layers[:, None],
                               [self.mb_buckets_year], margin=margin)

    def _get_snowline_excess(self):
        """The melt temperature each grid point got since it last had snow.

        Only used with ``snowline_interpolation``. It is the sum over the
        climate steps of the melt temperature which was left after melting
        the snow buckets, since the last step after which the grid point
        had snow. For a grid point with snow it is zero. It tells how far
        below the snowline a snow free grid point is, and no date is needed
        for it.
        """
        if self._snowline_excess is None:
            self._snowline_excess = np.zeros(self.mb_buckets_np.shape[0])
        return self._snowline_excess

    def _append_snowlines(self, heights, snow_covered, dates, margin=None):
        """Stores the snowlines of one or several dates.

        The snowline is the height of the lowest grid point with snow, in
        whatever order the heights are given (from the top to the terminus
        as on a flowline, from the bottom to the top, or not monotonic).
        With ``snowline_interpolation`` it is between this grid point and
        the next one below. Special cases are no snow at all (inf) and snow
        everywhere (-inf). A date is only stored once, and with
        ``store_snowline_dates`` only the given dates are stored.

        Parameters
        ----------
        heights : array_like
            the heights of the grid points
        snow_covered : ndarray of bool
            (grid points, dates), True where a grid point has snow
        dates : array_like
            the dates of the buckets as float years
        margin : ndarray, optional
            (grid points, dates), the snow margin for
            ``snowline_interpolation``: above zero where a grid point has
            snow (the melt temperature needed to melt it), zero or below
            where it has none (minus the excess, see _get_snowline_excess)
        """
        heights = np.asarray(heights)
        if np.any(heights[1:] > heights[:-1]):
            # not from the top to the bottom: sort, so that the last grid
            # point with snow is the lowest one
            order = np.argsort(-heights, kind='stable')
            heights = heights[order]
            snow_covered = snow_covered[order]
            if margin is not None:
                margin = margin[order]
        nr_grid_points = snow_covered.shape[0]
        some_snow = snow_covered.any(axis=0)
        all_snow = snow_covered.all(axis=0)
        # the last grid point with snow
        last_snow = (nr_grid_points - 1 -
                     np.argmax(snow_covered[::-1], axis=0))
        snowlines = np.where(all_snow, -np.inf, heights[last_snow])
        snowlines[~some_snow] = np.inf
        if margin is not None:
            # between the last grid point with snow and the next one: where
            # the margin is zero on a line between the two
            cols = np.nonzero(some_snow & (last_snow < nr_grid_points - 1))[0]
            if cols.size:
                k = last_snow[cols]
                m_snow, m_free = margin[k, cols], margin[k + 1, cols]
                snowlines[cols] = heights[k] + (
                    m_snow / (m_snow - m_free) * (heights[k + 1] - heights[k]))

        stored = self._snowline_stored_dates
        wanted = self._snowline_dates
        for yr, snowline in zip(dates, snowlines):
            if yr in stored or (wanted is not None and yr not in wanted):
                continue
            stored.add(yr)
            self._snowline.append(snowline)
            self._snowline_year.append(yr)
            # store a height value for the special cases
            if snowline == np.inf:
                # snow free
                if np.inf not in self.snowline_inf_values:
                    self.snowline_inf_values[np.inf] = np.max(heights) + 50
            elif snowline == -np.inf:
                # fully snow covered
                if -np.inf not in self.snowline_inf_values:
                    self.snowline_inf_values[-np.inf] = np.min(heights) - 50

    def _apply_climate_steps(self, heights, years, save_mbs=True):
        """Applies several climate steps (with the aging) to the buckets.

        The result is the same as calling
        _apply_climate_step_and_aging_to_buckets for each step (up to
        round-off), but faster: the climate of all steps is read at once,
        and the steps between two aging dates are computed together (see
        _apply_block_to_buckets).

        Parameters
        ----------
        heights : array_like
            heights used to get the climate input data, the same for all
            steps (see _apply_climate_step_and_aging_to_buckets).
        years : sequence of float
            the climate steps as float years, sorted and following each
            other
        save_mbs : bool, default True
            If True, the mass balance of each step is saved.
        """
        nr_steps = len(years)
        if nr_steps == 0:
            return

        if nr_steps == 1 or self.climate_resolution == 'annual':
            # each step is aged on its own: nothing to gain here, the single
            # step is faster
            for yr in years:
                self._apply_climate_step_and_aging_to_buckets(
                    heights=heights, year=yr, save_mbs=save_mbs)
            return

        if len(heights) != len(self.buckets_grid_point_label):
            raise InvalidParamsError(f'Number of heights ({len(heights)}) does '
                                     'not match number of grid points provided '
                                     'on initialization '
                                     f'({len(self.buckets_grid_point_label)}).')

        # A call far ahead of the buckets (many years at once) is done in
        # parts, to limit the memory of the arrays (grid points, steps)
        max_steps = 1000
        if nr_steps > max_steps:
            for i in range(0, nr_steps, max_steps):
                self._apply_climate_steps(heights, years[i:i + max_steps],
                                          save_mbs=save_mbs)
            return

        heights = np.asarray(heights)
        # (years outside of the climate period raise here, as with single
        # steps)
        tmelt, prcpsol = self._get_climate_of_steps(heights, years)
        if save_mbs and self._current_index + nr_steps > self.nr_timesteps:
            # only possible with a repeated climate
            raise IndexError(
                f'The climate steps {years[0]} to {years[-1]} are outside of '
                'the period for which the mass balance can be stored (it '
                f'ends with the year {self.ye}).')
        # the local factor of the snow at the grid points. The one of the
        # melt is for the ice only (see _apply_block_to_buckets)
        if self.local_prcp_factors is not None:
            prcpsol = prcpsol * self.local_prcp_factors[:, None]

        for first, end, block in self._plan_steps(years):
            index = self._current_index
            self._apply_block_to_buckets(heights, tmelt[:, first:end],
                                         prcpsol[:, first:end], block,
                                         save_mbs=save_mbs)
            if save_mbs:
                self._mb_heights[index:self._current_index] = heights
                self._year_to_index.update(
                    zip(years[first:end], range(index, self._current_index)))

    def _get_climate_of_steps(self, heights, years):
        """Melt temperature and solid precipitation of several climate steps.

        With one call of the climate where this is possible: the steps must
        follow each other in the climate file. Otherwise step by step.

        Returns
        -------
        (tmelt, prcpsol): arrays of shape (grid points, steps)
        """
        mbmod = self.mbmod
        nr_steps = len(years)
        daily = (self.climate_resolution == 'daily' and
                 isinstance(mbmod, DailyTIModel))
        # a DailyTIModel has its own monthly climate (the sum of the days)
        monthly = (self.climate_resolution == 'monthly' and
                   type(mbmod) is MonthlyTIModel)

        if daily or monthly:
            # the position of the first step in the climate file, or -1 if
            # the steps do not follow each other there
            key = (years[0], nr_steps)
            first = self._time_index_cache.get(key)
            if first is None:
                y, m, d = floatyear_to_date(np.asarray(years, dtype=float),
                                            return_day=True)
                pok = mbmod.years == mbmod.validate_year(year=int(y[0]))
                pok &= mbmod.months == m[0]
                if daily:
                    pok &= mbmod.days == d[0]
                first = int(np.nonzero(pok)[0][0])
                # The dates of all steps have to be the ones of the file
                # (not only the first and the last one: with `repeat` a
                # period can be mapped to years with the leap day at
                # another place). The years only relative to the first one,
                # which `repeat` may have mapped to another year
                sel = slice(first, first + nr_steps)
                if not (first + nr_steps <= len(mbmod.years) and
                        np.array_equal(mbmod.years[sel] - mbmod.years[first],
                                       y - y[0]) and
                        np.array_equal(mbmod.months[sel], m) and
                        (not daily or np.array_equal(mbmod.days[sel], d))):
                    first = -1
                self._time_index_cache[key] = first
            if first >= 0:
                # the steps follow each other
                _, tmelt, _, prcpsol = mbmod._get_climate_for_index(
                    heights=heights, pok=np.arange(first, first + nr_steps))
                if monthly:
                    # tmelt for the entire months
                    days = self._days_in_month_cache.get(key)
                    if days is None:
                        days = np.array([mbmod.days_in_month(year=yr)
                                         for yr in years])
                        self._days_in_month_cache[key] = days
                    tmelt = tmelt * days
                return tmelt, prcpsol

        if self.climate_resolution == 'monthly':
            get_climate = mbmod.get_monthly_climate
        elif self.climate_resolution == 'daily':
            get_climate = mbmod.get_daily_climate
        else:
            raise NotImplementedError(
                f"climate_resolution: {self.climate_resolution}")
        tmelt = np.empty((len(heights), nr_steps))
        prcpsol = np.empty((len(heights), nr_steps))
        for i, yr in enumerate(years):
            _, tmelt[:, i], _, prcpsol[:, i] = get_climate(heights, yr)
        return tmelt, prcpsol

    def _plan_steps(self, years):
        """Splits climate steps into blocks without aging in between.

        A block ends where the buckets age or where they are stored. The
        dates of all steps are computed at once.

        Returns
        -------
        a list with one tuple (first, end, block) per block: the steps of
        the block are ``years[first:end]``, and ``block`` is what
        _apply_block_to_buckets needs to know: (the date of the buckets
        after the last step, if the buckets age then, if they are stored
        then, the snowline information or None).
        The snowline information is for the steps before the last one whose
        snowline is stored (with ``store_snowline_dates`` only the ones of
        these dates; None if the block has none): (the dates of the buckets
        after these steps, the position of the steps in the block).
        """
        # with dates given by the user the dict could grow without limits
        use_cache = self.store_buckets_dates is None
        key = (years[0], len(years))
        if use_cache and key in self._plan_cache:
            return self._plan_cache[key]

        # the dates of the buckets after each step: one timestep later than
        # the applied climate step (see
        # _apply_climate_step_and_aging_to_buckets)
        years_np = np.asarray(years, dtype=float)
        if self.climate_resolution == 'monthly':
            buckets_yr, buckets_month = floatyear_to_date(years_np)
            new_year = buckets_month == 12
            buckets_yr = buckets_yr + new_year
            buckets_month = np.where(new_year, 1, buckets_month + 1)
            buckets_day = np.ones(len(years), dtype=int)
            buckets_years = date_to_floatyear(buckets_yr, buckets_month)
        elif self.climate_resolution == 'daily':
            buckets_yr, buckets_month, buckets_day = floatyear_to_date(
                years_np, return_day=True)
            # date_to_floatyear can deal with monthly and yearly overflows
            buckets_years = date_to_floatyear(buckets_yr, buckets_month,
                                              buckets_day + 1)
            buckets_yr, buckets_month, buckets_day = floatyear_to_date(
                buckets_years, return_day=True)
        else:
            raise NotImplementedError(
                f"climate_resolution: {self.climate_resolution}")

        if self.aging_frequency == 'annual':
            aging = (buckets_month == 1) & (buckets_day == 1)
        elif self.aging_frequency == 'monthly':
            aging = buckets_day == 1
        else:
            raise NotImplementedError(
                f"aging_frequency: {self.aging_frequency} ")

        store = np.zeros(len(years), dtype=bool)
        if self.store_buckets:
            if self.store_buckets_dates is not None:
                store = np.array([yr in self.store_buckets_dates
                                  for yr in buckets_years])
            elif self.store_buckets == 'annual':
                store = (buckets_month == 1) & (buckets_day == 1)
            elif self.store_buckets == 'monthly':
                store = buckets_day == 1
            elif self.store_buckets == 'daily':
                store[:] = True
            else:
                raise NotImplementedError(f"store_buckets: {self.store_buckets}")

        wanted = None
        if self.store_snowline and self._snowline_dates is not None:
            # With store_snowline_dates the snow cover is only computed for
            # these dates. (The dates are compared exactly, as in
            # _append_snowlines; the loop is done once, the plan is cached)
            wanted = np.array([yr in self._snowline_dates
                               for yr in np.asarray(buckets_years).tolist()])

        last_steps = np.nonzero(aging | store)[0]
        if last_steps.size == 0 or last_steps[-1] != len(years) - 1:
            last_steps = np.append(last_steps, len(years) - 1)
        plan = []
        first = 0
        for last in last_steps.tolist():
            snowline = None
            if self.store_snowline and last > first:
                # for the steps before the last one. The snowline after the
                # last step is taken from the buckets after the aging
                if wanted is None:
                    # all of them
                    steps = slice(0, last - first)
                    in_years = slice(first, last)
                else:
                    steps = np.nonzero(wanted[first:last])[0]
                    in_years = first + steps
                if wanted is None or steps.size > 0:
                    snowline = (buckets_years[in_years], steps)
            plan.append((first, last + 1,
                         (buckets_years[last], bool(aging[last]),
                          bool(store[last]), snowline)))
            first = last + 1

        if use_cache:
            self._plan_cache[key] = plan
        return plan

    def _apply_block_to_buckets(self, heights, tmelt, prcpsol, block,
                                save_mbs=True):
        """Applies the climate steps of one block to the buckets.

        Within a block nothing moves between the buckets (the aging is done
        after the last step), which allows to compute all steps at once:

        - The fresh snow bucket gets the solid precipitation and looses
          ``melt_f_snow * tmelt`` at each step, but can not be negative: its
          value after each step is a cumulative sum minus its running
          minimum.
        - What the fresh snow can not deliver (the "deficit") goes, as melt
          temperature, to the older buckets from the youngest to the oldest
          and then to the ice. The older buckets get nothing new within a
          block, so their state after each step only depends on the
          cumulative melt temperature which reached them so far.

        Parameters
        ----------
        heights : ndarray
            the heights of the grid points
        tmelt, prcpsol : ndarray
            the climate of the steps, (grid points, steps)
        block : tuple
            see _plan_steps
        save_mbs : bool, default True
            If True, the mass balance of each step is saved.
        """
        buckets_year, aging, store, snowline = block
        nr_grid_points, nr_steps = tmelt.shape

        mb_buckets_np = self.mb_buckets_np
        # number of snow and firn buckets (without ice)
        nr_buckets = mb_buckets_np.shape[1] - 1
        melt_f_buckets = self._melt_f_buckets_np[0]
        melt_f_snow = melt_f_buckets[0]
        melt_f_ice = melt_f_buckets[-1]

        # The fresh snow bucket after each step, (nr_grid_points, nr_steps)
        snow_start = mb_buckets_np[:, 0].copy()
        snow = prcpsol - tmelt * melt_f_snow
        if nr_steps > 1:
            np.cumsum(snow, axis=1, out=snow)
        snow += snow_start[:, None]
        # the melt the fresh snow could not deliver so far, in kg m-2 of snow
        if nr_steps > 1:
            deficit = np.minimum.accumulate(snow, axis=1)
            np.negative(deficit, out=deficit)
        else:
            deficit = -snow
        clip_min(deficit, 0, out=deficit)
        snow += deficit
        # the clip removes tiny negative values caused by round-off
        clip_min(snow, 0, out=snow)

        interpolation = self.store_snowline and self.snowline_interpolation
        if snowline is not None or interpolation:
            nr_snow = min(self._nr_snow_buckets, nr_buckets)
            # the melt temperature needed to melt the older snow buckets
            tmelt_to_melt = (mb_buckets_np[:, 1:nr_snow] /
                             melt_f_buckets[1:nr_snow]).sum(axis=1)
        if interpolation:
            # The excess after each step (see _get_snowline_excess). Only
            # for the grid points which lose their older snow in this block:
            # the others have snow after each step, their excess is zero
            excess = self._get_snowline_excess()
            excess_steps = None
            rows = np.nonzero(deficit[:, -1] / melt_f_snow >=
                              tmelt_to_melt)[0]
            if rows.size == 0:
                excess[:] = 0.
            else:
                # the melt temperature which was left so far in this block
                # after melting the snow buckets (it never goes down) ...
                tmelt_left = deficit[rows] / melt_f_snow
                tmelt_left -= tmelt_to_melt[rows, None]
                has_snow = (snow[rows] > 0) | (tmelt_left < 0)
                clip_min(tmelt_left, 0, out=tmelt_left)
                # ... and its value at the last step with snow: a running
                # maximum (-1: no snow so far in this block)
                at_snow = np.where(has_snow, tmelt_left, -1.)
                np.maximum.accumulate(at_snow, axis=1, out=at_snow)
                # without snow so far the excess goes on from the one
                # before the block
                excess_rows = np.where(at_snow < 0,
                                       tmelt_left + excess[rows, None],
                                       tmelt_left - at_snow)
                excess[:] = 0.
                excess[rows] = excess_rows[:, -1]
                if snowline is not None:
                    excess_steps = excess_rows[:, snowline[1]]
        if snowline is not None:
            # The snowline after each step but the last one: there is snow
            # in the fresh snow bucket, or the melt temperature which went to
            # the older buckets has not melted all the ones which count as
            # snow (younger than 12 months)
            # (only for the steps whose snowline is stored, see _plan_steps)
            snowline_dates, steps = snowline
            snow_steps = snow[:, steps]
            # what is left of the melt temperature the older snow needs
            margin = tmelt_to_melt[:, None] - deficit[:, steps] / melt_f_snow
            snow_covered = (snow_steps > 0) | (margin > 0)
            if interpolation:
                # the snow margin, see _append_snowlines
                clip_min(margin, 0, out=margin)
                margin += snow_steps / melt_f_snow
                if excess_steps is not None:
                    margin[rows] = np.where(snow_covered[rows], margin[rows],
                                            -excess_steps)
            else:
                margin = None
            self._append_snowlines(heights, snow_covered, snowline_dates,
                                   margin=margin)

        if save_mbs:
            # change of the fresh snow bucket at each step
            delta_snow = np.empty_like(snow)
            delta_snow[:, 0] = snow[:, 0] - snow_start
            if nr_steps > 1:
                delta_snow[:, 1:] = snow[:, 1:] - snow[:, :-1]
            snow_melt = prcpsol - delta_snow
            clip_min(snow_melt, 0, out=snow_melt)
            climatic_mb = delta_snow
            firn_melt = np.zeros((nr_grid_points, nr_steps))
            ice_melt = np.zeros((nr_grid_points, nr_steps))

        # The older buckets and the ice, only where the fresh snow has
        # melted completely at some step
        rows = np.nonzero(deficit[:, -1] > 0)[0]
        if rows.size:
            # cumulative melt temperature left for the older buckets
            tmelt_left = deficit[rows] / melt_f_snow  # (nr_rows, nr_steps)
            old_buckets = mb_buckets_np[rows, 1:nr_buckets]  # a copy
            has_old_buckets = old_buckets.any(axis=1)

            if save_mbs:
                # cumulative melt after each step: of everything older than
                # the fresh snow, of the ice only and of the older buckets
                # which count as snow
                melt_cum = np.empty_like(tmelt_left)
                ice_melt_cum = np.empty_like(tmelt_left)
                old_snow_melt_cum = np.zeros_like(tmelt_left)
                if not has_old_buckets.all():
                    # no snow and firn left: everything melts ice
                    bare = ~has_old_buckets
                    ice_melt_cum[bare] = tmelt_left[bare] * melt_f_ice
                    melt_cum[bare] = ice_melt_cum[bare]

            if has_old_buckets.any():
                sub = np.nonzero(has_old_buckets)[0]
                # only the buckets which are not empty everywhere
                cols = np.nonzero(old_buckets[sub].any(axis=0))[0]
                nr_cols = cols.size
                mass = old_buckets[np.ix_(sub, cols)]  # (nr_sub, nr_cols)
                tmelt_sub = tmelt_left[sub]  # (nr_sub, nr_steps)
                # melt_f of these buckets, and the one of ice at the end
                melt_f = np.append(melt_f_buckets[1 + cols], melt_f_ice)
                # melt temperature needed and mass down to the bottom of
                # each bucket, starting with zero, (nr_sub, nr_cols + 1)
                tmelt_cum = np.zeros((sub.size, nr_cols + 1))
                mass_cum = np.zeros((sub.size, nr_cols + 1))
                np.cumsum(mass / melt_f[:-1], axis=1, out=tmelt_cum[:, 1:])
                np.cumsum(mass, axis=1, out=mass_cum[:, 1:])
                # number of completely melted buckets after each step,
                # (nr_sub, nr_steps)
                nr_melted = (tmelt_cum[:, None, 1:] <
                             tmelt_sub[:, :, None]).sum(axis=2)

                if save_mbs:
                    i_sub = np.arange(sub.size)[:, None]
                    # the completely melted buckets, and a part of the next
                    # one (which is ice if all buckets have melted)
                    melt_sub = (mass_cum[i_sub, nr_melted] +
                                (tmelt_sub - tmelt_cum[i_sub, nr_melted]) *
                                melt_f[nr_melted])
                    melt_cum[sub] = melt_sub
                    ice_melt_cum[sub] = np.where(
                        nr_melted == nr_cols,
                        (tmelt_sub - tmelt_cum[:, -1:]) * melt_f_ice, 0.)
                    # "snow" are the buckets younger than one year
                    nr_snow = np.searchsorted(cols, self._nr_snow_buckets - 1)
                    old_snow_melt_cum[sub] = np.where(
                        nr_melted >= nr_snow,
                        mass_cum[:, nr_snow:nr_snow + 1], melt_sub)

                # the buckets after the last step
                nr_melted_end = nr_melted[:, -1]
                mass[np.arange(nr_cols)[None, :] < nr_melted_end[:, None]] = 0.
                some_left = np.nonzero(nr_melted_end < nr_cols)[0]
                if some_left.size:
                    partly_melted = nr_melted_end[some_left]
                    mass[some_left, partly_melted] = clip_min(
                        (tmelt_cum[some_left, partly_melted + 1] -
                         tmelt_sub[some_left, -1]) * melt_f[partly_melted], 0)
                old_buckets[np.ix_(sub, cols)] = mass
                mb_buckets_np[rows, 1:nr_buckets] = old_buckets

            if save_mbs:
                firn_melt_cum = melt_cum - ice_melt_cum
                firn_melt_cum -= old_snow_melt_cum
                if self.local_melt_f_factors is not None:
                    # the local factor of the melt is the one of the ice
                    # surface (e.g. debris cover): snow and firn melt as
                    # everywhere
                    local_ice_melt = ice_melt_cum * (
                        self.local_melt_f_factors[rows, None] - 1)
                    ice_melt_cum += local_ice_melt
                    melt_cum += local_ice_melt
                # from the cumulative values to the ones of each step. The
                # clips remove tiny negative values caused by round-off
                for cum in [melt_cum, old_snow_melt_cum, firn_melt_cum,
                            ice_melt_cum]:
                    if nr_steps > 1:
                        cum[:, 1:] -= cum[:, :-1].copy()
                climatic_mb[rows] -= melt_cum
                snow_melt[rows] += old_snow_melt_cum
                firn_melt[rows] = clip_min(firn_melt_cum, 0)
                ice_melt[rows] = clip_min(ice_melt_cum, 0)

        if save_mbs:
            steps = slice(self._current_index, self._current_index + nr_steps)
            self._climatic_mb[steps] = climatic_mb.T
            self._snow_melt[steps] = snow_melt.T
            self._firn_melt[steps] = firn_melt.T
            self._ice_melt[steps] = ice_melt.T
            # the mb of ice: the melt, and in the first step the ice which
            # was formed by the last aging
            np.negative(ice_melt.T, out=self._ice_mb[steps])
            self._ice_mb[self._current_index] += mb_buckets_np[:, -1]
            self._current_index += nr_steps

        mb_buckets_np[:, 0] = snow[:, -1]
        # we empty the ice bucket after saving to avoid any double counting
        mb_buckets_np[:, -1] = 0.

        # the date of the buckets, the aging and what should be stored: as
        # in _apply_climate_step_and_aging_to_buckets
        self.mb_buckets_year = buckets_year
        if aging:
            self._bucket_aging()

        if store:
            self.mb_buckets_stored[self.mb_buckets_year] = pd.DataFrame(
                self.mb_buckets_np[:, :-1].copy(),
                index=self.buckets_grid_point_label,
                columns=self.buckets[:-1],)

        if self.store_snowline:
            self._append_snowline_of_buckets(heights)

    def _bucket_aging(self):
        """In this function the aging of buckets happens.

        This means all buckets are moved one step and an empty fresh snow bucket
        is added at the top. The last bucket is the ice bucket and it is always
        set to zero before calling the aging in
        _apply_climate_step_and_aging_to_buckets (but we also check for this).
        """

        mb_buckets_np = self.mb_buckets_np

        # check that all snow and firn buckets are positive
        if mb_buckets_np[:, :-1].min() < 0:
            raise ValueError("Bucket values must all be positive.")

        # check ice bucket is empty and we do not loose any mass
        if np.any(mb_buckets_np[:, -1]):
            raise ValueError("Ice bucket not empty, need to check!")

        # move everything to the next older bucket (in place) and add a new
        # empty fresh snow bucket, the last firn bucket is transferred to ice
        # here
        mb_buckets_np[:, 1:] = mb_buckets_np[:, :-1]
        mb_buckets_np[:, 0] = 0.

    def _run_until(self, heights, year, mb_resolution):

        # check the current year of the bucket has not exceeded the current year
        if self.mb_buckets_year > year and not self.use_previous_mbs:
            raise InvalidWorkflowError(
                "The current buckets are valid for the float year "
                f"{self.mb_buckets_year}, and you want to have values for "
                f"{year}. If you want to get previously calculated mass "
                "balance values set use_previous_mbs to True. Be aware that "
                "in case that previously calculated mb values are available "
                "your provided heights here will be ignored!")

        # calculate all needed time steps with the same heights
        if self.climate_resolution == 'annual':
            if mb_resolution == 'annual':
                missing_float_years = range(int(self.mb_buckets_year), int(year) + 1)
            else:
                # mb_resolution can not be shorter than climate_resolution
                raise NotImplementedError(f"mb_resolution: {mb_resolution}")
        else:
            # the timesteps are sorted: we select the ones we need with
            # bisect, from the current bucket date up to the requested date
            daily = self.climate_resolution == 'daily'
            if self.climate_resolution not in ['monthly', 'daily']:
                raise NotImplementedError(
                    f"'climate_resolution': {self.climate_resolution}")
            if mb_resolution == 'annual':
                steps = self._float_years(np.floor(self.mb_buckets_year), year,
                                          include_last_year=True, daily=daily)
                end = len(steps)
            elif mb_resolution == 'monthly':
                steps = self._float_years(np.floor(self.mb_buckets_year),
                                          np.ceil(year) + 1, daily=daily)
                if daily:
                    # all days before the start of the next month
                    y, m = floatyear_to_date(year)
                    y_end = y if m != 12 else y + 1
                    m_end = m + 1 if m != 12 else 1
                    end = bisect.bisect_left(steps,
                                             date_to_floatyear(y_end, m_end))
                else:
                    # all months up to the requested one
                    end = bisect.bisect_right(steps, year)
            elif mb_resolution == 'daily' and daily:
                steps = self._float_years(np.floor(self.mb_buckets_year),
                                          np.ceil(year) + 1, daily=True)
                # all days up to the requested one, date_to_floatyear can
                # handle overflows e.g. 32.12.2000 == 01.01.2001
                y, m, d = floatyear_to_date(year, return_day=True)
                end = bisect.bisect_left(steps, date_to_floatyear(y, m, d + 1))
            else:
                # mb_resolution can not be shorter than climate_resolution
                raise NotImplementedError(f"mb_resolution: {mb_resolution}")
            start = bisect.bisect_left(steps, self.mb_buckets_year)
            missing_float_years = steps[start:end]

        # if use_previous_mbs=True it could be there are no missing_float_years
        if len(missing_float_years) and (missing_float_years[0] <
                                         self.mb_buckets_year):
            missing_float_years = [yr for yr in missing_float_years
                                   if yr >= self.mb_buckets_year]

        self._apply_climate_steps(heights=heights, years=missing_float_years)

    def _float_years(self, y0, y1, include_last_year=False, daily=False):
        """float_years_timeseries as a tuple, cached per instance.

        The model asks for the same short timeseries at every mass balance
        request, building them each time is slow.
        """
        key = (int(np.floor(y0)), int(np.floor(y1)), include_last_year, daily)
        out = self._float_years_cache.get(key)
        if out is None:
            out = tuple(float_years_timeseries(
                y0=key[0], y1=key[1], include_last_year=include_last_year,
                daily=daily))
            self._float_years_cache[key] = out
        return out

    def _stored_timestep_indices(self, year, mb_resolution):
        """Indices into the stored timestep arrays contributing to the given
        year (mb_resolution='annual') or month (mb_resolution='monthly')."""
        if mb_resolution == 'annual':
            if self.climate_resolution == 'annual':
                keys = [year]
            elif self.climate_resolution == 'monthly':
                keys = self._float_years(year, year + 1, daily=False)[:-1]
            elif self.climate_resolution == 'daily':
                keys = self._float_years(year, year + 1, daily=True)[:-1]
            else:
                raise NotImplementedError(
                    f"'climate_resolution': {self.climate_resolution}")
        elif mb_resolution == 'monthly':
            if self.climate_resolution == 'annual':
                raise NotImplementedError('You can not get monthly values '
                                          'with an annual climate resolution!')
            elif self.climate_resolution == 'monthly':
                keys = [year]
            elif self.climate_resolution == 'daily':
                y_start, m_start, d_start = floatyear_to_date(year,
                                                              return_day=True)
                float_days = self._float_years(year, year + 1,
                                               daily=True)[:-1]
                # only keep the days from the start of the month to the
                # start of the next month (the days are sorted)
                m_end = m_start + 1 if m_start != 12 else 1
                y_end = y_start if m_start != 12 else y_start + 1
                keys = float_days[
                    bisect.bisect_left(float_days,
                                       date_to_floatyear(y_start, m_start, 1)):
                    bisect.bisect_left(float_days,
                                       date_to_floatyear(y_end, m_end, 1))]
            else:
                raise NotImplementedError(
                    f"'climate_resolution': {self.climate_resolution}")
        else:
            raise NotImplementedError(f"mb_resolution: {mb_resolution}")

        try:
            return [self._year_to_index[key] for key in keys]
        except KeyError as e:
            raise InvalidWorkflowError(
                f'No stored mass balance available for the timestep '
                f'{e.args[0]}. This model only stores values for timesteps '
                'which were computed before (e.g. through get_annual_mb or '
                'during a dynamical model run).')

    def get_annual_mb(self,
                      heights: ArrayLike,
                      year: int or float,
                      add_climate: bool = False,
                      climatic_mb_or_ice_mb: str = 'climatic_mb',
                      include_mb_model_heights: bool = False,
                      **kwargs,
                      ) -> np.float64 or tuple:
        """Get annual climatic mass balance or the ice mass balance.

        The ice mass balance is important for ice dynamics.

        Parameters
        ----------
        heights : ArrayLike
            The heights of each grid point for the provided year. They need to
            have the same length as the number of defined grid points and in
            the same order. The number of grid points at its order were defined
            either through fl or hbins at initialisation.
        year : int or float
            Year in calendar float year or as int
        add_climate : bool, default False
            Additionally returns mean temperature and the sums of melt
            temperature, total precipitation, and solid precipitation.
            Avoids recalculating climatology later in some workflows,
            e.g. ``run_with_hydro``.
        climatic_mb_or_ice_mb : str, default 'climatic_mb'
            Defines if you want to retrive the climatic mass balance or the mass
            balance only for ice. The later one is meant to be used together
            with ice dynamics
        include_mb_model_heights : bool, default False
            If True we add the current bucket heights to the provided heights
            to account for elevation feedback due to the bucket heights.
        **kwargs
            Extra arguments passed to subclasses of this method.

        Returns
        -------
        np.ndarray[np.float64] or tuple[np.ndarray]
            Annual climatic mass balance or ice mass balance in metres of ice
            per second. If ``add_climate`` is True, also returns mean
            temperature, the sums of melt temperature, total precipitation, and
            solid precipitation.
        """

        # if ys was not provided at initialisation, this sets it from year
        # and (re-)initialises the buckets on the first call
        self._ensure_buckets_initialized(year)

        # check if we should add the current bucket heights
        if include_mb_model_heights:
            heights = heights + self.columns_thickness_m

        # compute all steps up to the desired target year using constant heights
        self._run_until(heights=heights, year=year,
                        mb_resolution='annual')

        if climatic_mb_or_ice_mb == 'climatic_mb':
            mbs = self._climatic_mb
        elif climatic_mb_or_ice_mb == 'ice_mb':
            mbs = self._ice_mb
        else:
            raise NotImplementedError(
                f"'climatic_mb_or_ice_mb': {climatic_mb_or_ice_mb}")

        # ok now everything should be available, and we can sum up annual values
        # as needed
        idx = self._stored_timestep_indices(year, mb_resolution='annual')
        annual_mb = np.sum(mbs[idx], axis=0)

        # convert from kg m-2 to m s-1
        annual_mb = ((annual_mb - self.mbmod.bias) / self.sec_in_year(year) /
                     self.mbmod.ice_density)

        if add_climate:
            # because of the use of different climate resolutions we always need
            # to make a distinct call here, even it is potentially already
            # called in _apply_climate_step_and_aging_to_buckets
            t, tmelt, prcp, prcpsol = self._add_local_climate(
                *self.mbmod.get_annual_climate(
                    heights=self._stored_heights(year), year=year))
            return annual_mb, t, tmelt, prcp, prcpsol
        else:
            return annual_mb

    def get_monthly_mb(self,
                       heights: ArrayLike,
                       year: float,
                       add_climate: bool = False,
                       climatic_mb_or_ice_mb: str = 'climatic_mb',
                       include_mb_model_heights: bool = False,
                       **kwargs,
                       ) -> np.float64 or tuple:
        """Get monthly climatic mass balance or the ice mass balance.

        The ice mass balance is important for ice dynamics.

        Parameters
        ----------
        heights : ArrayLike
            The heights of each grid point for the provided year. They need to
            have the same length as the number of defined grid points and in
            the same order. The number of grid points at its order were defined
            either through fl or hbins at initialisation.
        year : float
            Year in calendar float year
        add_climate : bool, default False
            Additionally returns mean temperature and the sums of melt
            temperature, total precipitation, and solid precipitation.
            Avoids recalculating climatology later in some workflows,
            e.g. ``run_with_hydro``.
        climatic_mb_or_ice_mb : str, default 'climatic_mb'
            Defines if you want to retrive the climatic mass balance or the mass
            balance only for ice. The later one is meant to be used together
            with ice dynamics
        include_mb_model_heights : bool, default False
            If True we add the current bucket heights to the provided heights
            to account for elevation feedback due to the bucket heights.
        **kwargs
            Extra arguments passed to subclasses of this method.

        Returns
        -------
        np.ndarray[np.float64] or tuple[np.ndarray]
            Monthly climatic mass balance or ice mass balance in metres of ice
            per second. If ``add_climate`` is True, also returns mean
            temperature, the sums of melt temperature, total precipitation, and
            solid precipitation.
        """

        # if ys was not provided at initialisation, this sets it from year
        # and (re-)initialises the buckets on the first call
        self._ensure_buckets_initialized(year)

        # check if we should add the current bucket heights
        if include_mb_model_heights:
            heights = heights + self.columns_thickness_m

        # compute all steps up to the desired target year using constant heights
        self._run_until(heights=heights, year=year,
                        mb_resolution='monthly')

        if climatic_mb_or_ice_mb == 'climatic_mb':
            mbs = self._climatic_mb
        elif climatic_mb_or_ice_mb == 'ice_mb':
            mbs = self._ice_mb
        else:
            raise NotImplementedError(
                f"'climatic_mb_or_ice_mb': {climatic_mb_or_ice_mb}")

        # ok now everything should be available, and we can sum up monthly
        # values as needed
        idx = self._stored_timestep_indices(year, mb_resolution='monthly')
        monthly_mb = np.sum(mbs[idx], axis=0)

        # convert from kg m-2 to m s-1
        monthly_mb = ((monthly_mb / self.sec_in_month(year=year) -
                       self.mbmod.bias / self.sec_in_year(year)) /
                      self.mbmod.ice_density)

        if add_climate:
            # because of the use of different climate resolutions we always need
            # to make a distinct call here, even it is potentially already
            # called in _apply_climate_step_and_aging_to_buckets
            t, tmelt, prcp, prcpsol = self._add_local_climate(
                *self.mbmod.get_monthly_climate(
                    heights=self._stored_heights(year), year=year))
            return monthly_mb, t, tmelt, prcp, prcpsol
        else:
            return monthly_mb

    def get_daily_mb(self,
                     heights: ArrayLike,
                     year: float,
                     add_climate: bool = False,
                     climatic_mb_or_ice_mb: str = 'climatic_mb',
                     include_mb_model_heights: bool = False,
                     **kwargs,
                     ) -> np.float64 or tuple:
        """Get daily climatic mass balance or the ice mass balance.

        The ice mass balance is important for ice dynamics.

        Parameters
        ----------
        heights : ArrayLike
            The heights of each grid point for the provided year. They need to
            have the same length as the number of defined grid points and in
            the same order. The number of grid points at its order were defined
            either through fl or hbins at initialisation.
        year : float
            Year in calendar float year
        add_climate : bool, default False
            Additionally returns mean temperature and the sums of melt
            temperature, total precipitation, and solid precipitation.
            Avoids recalculating climatology later in some workflows,
            e.g. ``run_with_hydro``.
        climatic_mb_or_ice_mb : str, default 'climatic_mb'
            Defines if you want to retrive the climatic mass balance or the mass
            balance only for ice. The later one is meant to be used together
            with ice dynamics
        include_mb_model_heights : bool, default False
            If True we add the current bucket heights to the provided heights
            to account for elevation feedback due to the bucket heights.
        **kwargs
            Extra arguments passed to subclasses of this method.

        Returns
        -------
        np.ndarray[np.float64] or tuple[np.ndarray]
            Daily climatic mass balance or ice mass balance in metres of ice
            per second. If ``add_climate`` is True, also returns mean
            temperature, the sums of melt temperature, total precipitation, and
            solid precipitation.
        """

        # if ys was not provided at initialisation, this sets it from year
        # and (re-)initialises the buckets on the first call
        self._ensure_buckets_initialized(year)

        # check if we should add the current bucket heights
        if include_mb_model_heights:
            heights = heights + self.columns_thickness_m

        # compute all steps up to the desired target year using constant heights
        self._run_until(heights=heights, year=year,
                        mb_resolution='daily')

        if climatic_mb_or_ice_mb == 'climatic_mb':
            mbs = self._climatic_mb
        elif climatic_mb_or_ice_mb == 'ice_mb':
            mbs = self._ice_mb
        else:
            raise NotImplementedError(
                f"'climatic_mb_or_ice_mb': {climatic_mb_or_ice_mb}")

        # ok now everything should be available
        if self.climate_resolution in ['annual', 'monthly']:
            raise NotImplementedError(
                'You can not get a daily mb with an annual or monthly climate '
                f'resolution! Your climate resolution: {self.climate_resolution}')
        elif self.climate_resolution == 'daily':
            daily_mb = mbs[self._year_to_index[year]]
        else:
            raise NotImplementedError(
                f"'climate_resolution': {self.climate_resolution}")

        # convert from kg m-2 to m s-1
        daily_mb = ((daily_mb / SEC_IN_DAY -
                     self.mbmod.bias / self.sec_in_year(year)) /
                    self.mbmod.ice_density)

        if add_climate:
            # because of the use of different climate resolutions we always need
            # to make a distinct call here, even it is potentially already
            # called in _apply_climate_step_and_aging_to_buckets
            t, tmelt, prcp, prcpsol = self._add_local_climate(
                *self.mbmod.get_daily_climate(
                    heights=self._stored_heights(year), year=year))
            return daily_mb, t, tmelt, prcp, prcpsol
        else:
            return daily_mb

    def get_annual_melt(self, year):
        """Get the annual melt mass split by surface type (snow, firn, ice).

        The values are taken from the stored timesteps of this model
        instance, i.e. the requested year must already have been computed
        (e.g. through get_annual_mb or during a dynamical model run). Snow
        is defined as the buckets younger than one year (with
        aging_frequency='annual' this is only the freshest bucket), firn are
        all older buckets and ice melt is the gross melt of the ice below
        the buckets. Aging of the buckets (e.g. snow becoming firn or firn
        becoming ice) is no melt and not included. In contrast to
        get_annual_mb, a potential mass balance bias (mbmod.bias) is not
        included here.

        Parameters
        ----------
        year : int or float
            Year in calendar float year or as int.

        Returns
        -------
        tuple of np.ndarray
            (snow_melt, firn_melt, ice_melt), each in kg m-2 yr-1 on the grid
            points defined at initialisation. The sum of the three equals the
            solid precipitation minus the climatic mass balance.
        """
        idx = self._stored_timestep_indices(year, mb_resolution='annual')
        return (np.sum(self._snow_melt[idx], axis=0),
                np.sum(self._firn_melt[idx], axis=0),
                np.sum(self._ice_melt[idx], axis=0))

    def get_monthly_melt(self, year):
        """Get the monthly melt mass split by surface type (snow, firn, ice).

        Same as get_annual_melt, but for a single month.

        Parameters
        ----------
        year : float
            Year in calendar float year.

        Returns
        -------
        tuple of np.ndarray
            (snow_melt, firn_melt, ice_melt), each in kg m-2 month-1 on the
            grid points defined at initialisation. The sum of the three
            equals the solid precipitation minus the climatic mass balance.
        """
        idx = self._stored_timestep_indices(year, mb_resolution='monthly')
        return (np.sum(self._snow_melt[idx], axis=0),
                np.sum(self._firn_melt[idx], axis=0),
                np.sum(self._ice_melt[idx], axis=0))

    def is_year_valid(self, year):
        return self.mbmod.is_year_valid(year)

    def get_ela(self, year=None, **kwargs):
        # an idea to implement get_ela could be to use the previously computed
        # climatic_mb values together with the used heights and do an
        # interpolation to find the height where climatic_mb = 0, see spline_fit
        # in dynamic spinup
        raise NotImplementedError("Getting the ela for SfcTypeTIModel is"
                                  "currently not supported.")

    def _to_dataset(self):
        """Build and return the xr.Dataset representing the model state.

        Only what is needed to continue from the current bucket date is
        included: the bucket state and the model parameters. The history of
        the run (the mass balance and melt of each timestep, the snowline) is
        not included.

        Used by :meth:`save_to_file` and by
        :meth:`MultipleFlowlineMassBalance.save_to_file` (which writes each
        flowline as a separate nc group in one shared file).
        """
        n_pts = self.mb_buckets_np.shape[0]
        n_buckets = self.mb_buckets_np.shape[1]  # snow + firn + ice

        # coordinates
        coords = {
            'grid_point': xr.DataArray(
                np.arange(n_pts),
                dims=['grid_point'],
                attrs={'description': 'grid points along the flowline'},
            ),
            'bucket': xr.DataArray(
                np.arange(n_buckets),
                dims=['bucket'],
                attrs={'description': 'buckets per grid point '
                                      '(snow, firn_1 … firn_N, ice)'},
            ),
        }

        # data variables
        data_vars = {
            # full bucket state including ice
            'mb_buckets': xr.DataArray(
                self.mb_buckets_np.copy(),
                dims=['grid_point', 'bucket'],
                attrs={'units': 'kg m-2',
                       'long_name': 'bucket mass per grid point '
                                    '(snow, firn_1 … firn_N, ice)'},
            ),
            # per-bucket arrays including ice
            'melt_f_buckets': xr.DataArray(
                np.array(list(self.melt_f_buckets.values())),
                dims=['bucket'],
                attrs={'units': 'kg m-2 day-1 K-1',
                       'long_name': 'melt factor per bucket '
                                    '(snow, firn_1 … firn_N, ice)'},
            ),
            'density_buckets': xr.DataArray(
                np.array(list(self.density_buckets.values())),
                dims=['bucket'],
                attrs={'units': 'kg m-3',
                       'long_name': 'density per bucket '
                                    '(snow, firn_1 … firn_N, ice)'},
            ),
            # grid geometry
            'buckets_grid_point_label': xr.DataArray(
                self.buckets_grid_point_label,
                dims=['grid_point'],
                attrs={'long_name': 'grid point label '
                                    '(distance along flowline or bin index)'},
            ),
            'spinup_heights': xr.DataArray(
                self.spinup_heights,
                dims=['grid_point'],
                attrs={'units': 'm', 'long_name': 'heights used during spinup'},
            ),
        }

        if self.store_buckets_dates is not None:
            data_vars['store_buckets_dates_arr'] = xr.DataArray(
                np.array(self.store_buckets_dates, dtype=float),
                dims=['bucket_date'],
                attrs={'long_name': 'float years for which buckets are stored'},
            )

        if self.store_snowline_dates is not None:
            data_vars['store_snowline_dates_arr'] = xr.DataArray(
                np.array(self.store_snowline_dates, dtype=float),
                dims=['snowline_date'],
                attrs={'long_name': 'float years for which the snowline is '
                                    'stored'},
            )

        if self.snowline_interpolation and self._snowline_excess is not None:
            data_vars['snowline_excess'] = xr.DataArray(
                self._snowline_excess, dims=['grid_point'],
                attrs={'units': 'K d',
                       'long_name': 'melt temperature since the grid point '
                                    'last had snow'})

        # the local factors the buckets were computed with
        for name in LOCAL_FACTOR_SWITCHES.values():
            fac = getattr(self, name, None)
            if fac is not None:
                data_vars[name] = xr.DataArray(
                    fac, dims=['grid_point'],
                    attrs={'long_name': f'{name} of the grid points'})

        if self.hbins is not None:
            data_vars['hbins'] = xr.DataArray(
                np.array(self.hbins),
                dims=['grid_point'],
                attrs={'units': 'm', 'long_name': 'height bins'},
            )

        # attributes (scalars / strings)
        attrs = {
            # model class
            'mb_model_class': self.mb_model_class,
            # construction parameters
            'settings_filesuffix': self.settings_filesuffix,
            'use_leap_years': int(self.use_leap_years),
            'climate_resolution': self.climate_resolution,
            'aging_frequency': self.aging_frequency,
            'melt_f_ratio': float(self.melt_f_ratio),
            'melt_f_change': self.melt_f_change,
            'tau_e': float(self.tau_e),
            'ys': int(self.ys),
            'spinup_years': int(self.spinup_years),
            'save_spinup_mbs': int(self.save_spinup_mbs),
            'use_previous_mbs': int(self.use_previous_mbs),
            'store_snowline': int(self.store_snowline),
            'snowline_interpolation': int(self.snowline_interpolation),
            'store_buckets': str(self.store_buckets),
            'snow_density': float(self.snow_density),
            'ice_density': float(self.ice_density),
            'density_change': self.density_change,
            'bucket_names': ','.join(self.buckets),
            # mbmod calibrated parameters
            'melt_f': float(self.mbmod.melt_f),
            'temp_bias': float(self.mbmod.temp_bias),
            'prcp_fac': float(self.mbmod.prcp_fac),
            'bias': float(self.mbmod.bias),
            'mb_filename': self.mbmod.filename,
            'mb_input_filesuffix': self.mbmod.input_filesuffix,
            'mb_ys': int(self.mbmod.ys),
            'mb_ye': int(self.mbmod.ye),
            'temp_melt': float(self.mbmod.temp_melt),
            'repeat': int(self.mbmod.repeat),
            'fl_id': (int(self.mbmod.fl_id)
                      if self.mbmod.fl_id is not None else -1),
            # current runtime state
            'mb_buckets_year': float(self.mb_buckets_year),
        }

        return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)

    def save_to_file(self, filesuffix=""):
        """Save the current state of this model to a NetCDF file.

        The file is written to the glacier directory as
        ``mb_model_state{filesuffix}.nc``. It contains what is needed to
        continue from the current bucket date with :meth:`load_from_file`
        (the bucket state and the model parameters), but not the history of
        the run (the mass balance and melt of each timestep, the snowline).

        Parameters
        ----------
        filesuffix : str, optional
            Appended to the output filename, e.g. ``'_v2'`` gives
            ``mb_model_state_v2.nc``.
        """
        fp = self.gdir.get_filepath('mb_model_state', filesuffix=filesuffix)
        self._to_dataset().to_netcdf(fp)

    @classmethod
    def load_from_file(cls, gdir, filesuffix="", group=None,
                       climate_filename=None, climate_input_filesuffix=None,
                       settings_filesuffix=None):
        """Load a previously saved :class:`SfcTypeTIModel` from a NetCDF file.

        Reads ``mb_model_state{filesuffix}.nc`` from the glacier directory and
        re-constructs the model.

        The bucket state is restored, and the model continues from the date
        of the saved buckets (``mb_buckets_year``), either with the same
        climate input or with a new one (scenario branching, if
        ``climate_filename`` or ``climate_input_filesuffix`` are given).

        The history of the run which was saved is not stored in the file: the
        MB output arrays of the loaded model are empty and cover the period
        from ``int(mb_buckets_year)`` to the last year of the climate data,
        ``ys`` is set to ``int(mb_buckets_year)``, and the mass balance of
        timesteps before the saved state is not available (also not with
        ``use_previous_mbs``).

        Per default the model is rebuilt with the parameters stored in the
        file. With ``settings_filesuffix`` the bucket state is combined with
        the mass balance parameters of other settings instead (e.g. for
        sensitivity experiments which all start from the same state).

        Parameters
        ----------
        gdir : GlacierDirectory
            The glacier directory containing the saved file.
        filesuffix : str, optional
            Suffix appended to ``mb_model_state`` when the file was saved.
        group : str, optional
            nc group to read from (used internally by
            :meth:`MultipleFlowlineMassBalance.load_from_file`).
        climate_filename : str, optional
            Override the stored climate filename (e.g. ``'gcm_data'``).
            If ``None``, the filename from the saved file is used.
        climate_input_filesuffix : str, optional
            Override the stored climate input filesuffix (e.g. ``'_ssp585'``).
            If ``None``, the filesuffix from the saved file is used.
        settings_filesuffix : str, optional
            If ``None`` (default), the model uses the settings and the mass
            balance parameters with which the file was saved (``melt_f``,
            ``temp_bias``, ``prcp_fac`` and ``temp_melt`` as stored in the
            file, i.e. including changes made to the model after it was
            created). If provided (``''`` for the default settings), these
            parameters are read from the settings with this filesuffix
            instead. The bucket state and all other model options (e.g. the
            number of buckets, ``melt_f_ratio``, ``bias``) always come from
            the file.

        Returns
        -------
        SfcTypeTIModel
        """
        fp = gdir.get_filepath('mb_model_state', filesuffix=filesuffix)

        open_kw = {'group': group} if group is not None else {}
        with xr.open_dataset(fp, **open_kw) as ds:
            attrs = ds.attrs

            # mb_model_class
            mb_model_class_str = attrs['mb_model_class']
            if mb_model_class_str == 'DailyTIModel':
                mb_model_class = DailyTIModel
            elif mb_model_class_str == 'MonthlyTIModel':
                mb_model_class = MonthlyTIModel
            else:
                raise NotImplementedError(
                    f"mb_model_class: {mb_model_class_str}")

            # store_buckets
            store_buckets_str = attrs['store_buckets']
            if store_buckets_str == 'False':
                store_buckets_val = False
            elif store_buckets_str == 'True':
                # store_buckets was overridden to True by store_buckets_dates;
                # pass False here and let the dates re-trigger the override
                store_buckets_val = False
            else:
                store_buckets_val = store_buckets_str  # 'annual'/'monthly'/'daily'

            # store_buckets_dates
            store_buckets_dates = None
            if 'store_buckets_dates_arr' in ds:
                store_buckets_dates = list(
                    ds['store_buckets_dates_arr'].values.tolist())

            # store_snowline_dates
            store_snowline_dates = None
            if 'store_snowline_dates_arr' in ds:
                store_snowline_dates = list(
                    ds['store_snowline_dates_arr'].values.tolist())

            # saved arrays
            saved_mb_buckets = ds['mb_buckets'].values      # (n_pts, n_buckets)
            saved_spinup_heights = ds['spinup_heights'].values  # (n_pts,)
            saved_grid_label = ds['buckets_grid_point_label'].values  # (n_pts,)
            saved_snowline_excess = None
            if 'snowline_excess' in ds:
                saved_snowline_excess = ds['snowline_excess'].values.copy()

            # fl_id
            fl_id = int(attrs['fl_id'])
            fl_id = None if fl_id == -1 else fl_id

            # construct the model
            # We always pass hbins=saved_spinup_heights so that the constructor
            # builds the correct grid size without needing the original flowline.
            # buckets_grid_point_label is overridden below to restore the exact
            # saved labels (which may differ from np.arange(n_pts) when a
            # flowline was originally used).
            # spinup_buckets skips the actual spinup computation.
            # The model starts at the date of the saved buckets: no spinup
            # is done, and the MB output arrays only cover what comes after.
            saved_mb_buckets_year = float(attrs['mb_buckets_year'])
            ys_for_model = int(saved_mb_buckets_year)

            if settings_filesuffix is None:
                # rebuild the model as it was saved
                settings_for_model = attrs['settings_filesuffix']
                mb_params = dict(melt_f=float(attrs['melt_f']),
                                 temp_bias=float(attrs['temp_bias']),
                                 prcp_fac=float(attrs['prcp_fac']),
                                 temp_melt=float(attrs['temp_melt']))
            else:
                # the mb_model_class reads the parameters from the settings
                settings_for_model = settings_filesuffix
                mb_params = {}

            fn_for_model = (climate_filename
                            if climate_filename is not None
                            else attrs['mb_filename'])
            isuf_for_model = (climate_input_filesuffix
                              if climate_input_filesuffix is not None
                              else attrs['mb_input_filesuffix'])

            model = cls(
                gdir=gdir,
                settings_filesuffix=settings_for_model,
                use_leap_years=bool(attrs['use_leap_years']),
                mb_model_class=mb_model_class,
                climate_resolution=attrs['climate_resolution'],
                aging_frequency=attrs['aging_frequency'],
                melt_f_ratio=float(attrs['melt_f_ratio']),
                melt_f_change=attrs['melt_f_change'],
                tau_e=float(attrs['tau_e']),
                ys=ys_for_model,
                spinup_years=int(attrs['spinup_years']),
                save_spinup_mbs=False,
                spinup_buckets=saved_mb_buckets[:, :-1],
                hbins=saved_spinup_heights,
                store_buckets=store_buckets_val,
                store_buckets_dates=store_buckets_dates,
                use_previous_mbs=bool(attrs['use_previous_mbs']),
                store_snowline=bool(attrs['store_snowline']),
                # (files written before the option existed: without)
                snowline_interpolation=bool(
                    attrs.get('snowline_interpolation', 0)),
                store_snowline_dates=store_snowline_dates,
                snow_density=float(attrs['snow_density']),
                density_change=attrs['density_change'],
                # mbmod kwargs (passed through **kwargs to mb_model_class)
                bias=float(attrs['bias']),
                filename=fn_for_model,
                input_filesuffix=isuf_for_model,
                repeat=bool(attrs['repeat']),
                **mb_params,
                fl_id=fl_id,
                check_calib_params=False,
            )

            # Restore exact grid labels
            model.buckets_grid_point_label = saved_grid_label

            # The local factors of the grid points: the model is built
            # without the flowline, they come from the file (also when
            # other settings are given: they belong to the saved state)
            for name in LOCAL_FACTOR_SWITCHES.values():
                if name in ds:
                    setattr(model, name,
                            ds[name].values.astype(np.float64))

            # _init_buckets already placed saved_mb_buckets[:,:-1] into
            # mb_buckets_np via spinup_buckets and set mb_buckets_year = ys.
            # Override with the full saved array (ice column included).
            # Also after a reset_state, e.g. when a parameter is changed.
            model._restart_state = (saved_mb_buckets.copy(),
                                    saved_mb_buckets_year,
                                    saved_snowline_excess)
            model.mb_buckets_np[:] = saved_mb_buckets
            model.mb_buckets_year = saved_mb_buckets_year
            if saved_snowline_excess is not None:
                model._snowline_excess = saved_snowline_excess.copy()

        return model


class ConstantMassBalance(MassBalanceModel):
    """Constant mass balance during a chosen period.

    This is useful for equilibrium experiments.

    IMPORTANT: the "naive" implementation requires to compute the massbalance
    N times for each simulation year, where N is the number of years over the
    climate period to average. This is very expensive, and therefore we use
    interpolation. This makes it *unusable* with MB models relying on the
    computational domain being always the same.

    If your model requires constant domain size, conisder using RandomMassBalance
    instead.

    Note that it uses the "correct" way to represent the average mass balance
    over a given period. See: https://oggm.org/2021/08/05/mean-forcing/

    Attributes
    ----------
    y0 : int
        the center year of the period
    halfsize : int
        the halfsize of the period
    years : ndarray
        the years of the period
    """

    def __init__(self, gdir, mb_model_class=MonthlyTIModel,
                 y0=None, halfsize=15, fl=None,
                 **kwargs):
        """Initialize

        Parameters
        ----------
        gdir : GlacierDirectory
            the glacier directory
        mb_model_class : MassBalanceModel, default ``MonthlyTIModel``
            the MassBalanceModel to use for the constant climate
        y0 : int, required
            the year at the center of the period of interest.
        halfsize : int, optional
            the half-size of the time window (window size = 2 * halfsize + 1)
        fl : Flowline, optional
            the flowline of this model (given by
            ``MultipleFlowlineMassBalance``). Only used with a
            ``SfcTypeTIModel`` and local factors switched on: its buckets
            are computed on height bins here, and the local factors of the
            flowline are mapped to these heights with the surface heights
            of the flowline. This is an approximation: during the run the
            factors follow the heights and not the grid points. The other
            models get the factors from the flowlines of each call.
        **kwargs:
            keyword arguments to pass to the mb_model_class
        """

        super().__init__()

        if y0 is None:
            raise InvalidParamsError('Please set `y0` explicitly')

        # This is a quick'n dirty optimisation
        try:
            fls = gdir.read_store('model_flowlines')
            h = []
            for _fl in fls:
                # We use bed because of overdeepenings
                h = np.append(h, _fl.bed_h)
                h = np.append(h, _fl.surface_h)
            zminmax = np.round([np.min(h)-50, np.max(h)+2000])
        except FileNotFoundError:
            # in case we don't have them
            with ncDataset(gdir.get_filepath('gridded_data')) as nc:
                if np.isfinite(nc.min_h_dem):
                    # a bug sometimes led to non-finite
                    zminmax = [nc.min_h_dem-250, nc.max_h_dem+1500]
                else:
                    zminmax = [nc.min_h_glacier-1250, nc.max_h_glacier+1500]
        self.hbins = np.arange(*zminmax, step=10)
        self.valid_bounds = self.hbins[[0, -1]]
        self.y0 = y0
        self.halfsize = halfsize
        self.years = np.arange(y0-halfsize, y0+halfsize+1)
        self.hemisphere = gdir.hemisphere

        # (also subclasses of the SfcTypeTIModel)
        _class = (mb_model_class.func if isinstance(mb_model_class, partial)
                  else mb_model_class)
        if isinstance(_class, type) and issubclass(_class, SfcTypeTIModel):
            # on height bins the buckets have no grid points of a flowline:
            # the local factors of the flowline are mapped to the heights
            self.mbmod = mb_model_class(gdir=gdir, hbins=self.hbins, fl=fl,
                                        **kwargs)
            on = [k for k in LOCAL_FACTOR_SWITCHES
                  if getattr(self.mbmod.mbmod, k, False)]
            if on and fl is None:
                log.warning(f'({gdir.rgi_id}) {on} switched on, but a '
                            'ConstantMassBalance with a SfcTypeTIModel needs '
                            'the flowline (`fl`) to use its local factors: '
                            'they are not used.')
        else:
            self.mbmod = mb_model_class(gdir=gdir, **kwargs)

    @property
    def temp_bias(self):
        """Temperature bias to add to the original series."""
        return self.mbmod.temp_bias

    @temp_bias.setter
    def temp_bias(self, value):
        self._reset_interp()
        self.mbmod.temp_bias = value

    @property
    def prcp_fac(self):
        """Precipitation factor to apply to the original series."""
        return self.mbmod.prcp_fac

    @prcp_fac.setter
    def prcp_fac(self, value):
        self._reset_interp()
        self.mbmod.prcp_fac = value

    def _reset_interp(self):
        # The interpolators are computed again when needed
        for attr_name in ['_lazy_interp_yr', '_lazy_interp_m',
                          '_lazy_interp_terms_yr', '_lazy_interp_terms_m']:
            if hasattr(self, attr_name):
                delattr(self, attr_name)

    @property
    def bias(self):
        """Residual bias to apply to the original series."""
        return self.mbmod.bias

    @bias.setter
    def bias(self, value):
        self.mbmod.bias = value

    @lazy_property
    def interp_yr(self):
        # annual MB, averaged over the years (summed year after year, as
        # before the series existed, for identical results)
        mb_on_h = self.hbins * 0.
        for mb in self.mbmod.get_annual_mb_series(self.hbins, self.years).T:
            mb_on_h += mb
        return interp1d(self.hbins, mb_on_h / len(self.years))

    @lazy_property
    def interp_m(self):
        # monthly MB
        months = np.arange(12)+1
        interp_m = []
        for m in months:
            yrs = date_to_floatyear(self.years, m)
            mb_on_h = self.hbins * 0.
            for mb in self.mbmod.get_monthly_mb_series(self.hbins, yrs).T:
                mb_on_h += mb
            interp_m.append(interp1d(self.hbins, mb_on_h / len(self.years)))
        return interp_m

    # The local factors of the flowlines belong to grid points and not to
    # heights: they cannot be part of the interpolated mass balance. They
    # are applied after the interpolation, to the two terms of the
    # temperature index equation (accumulation and melt), which are
    # interpolated as well when needed.

    def _terms_on_hbins(self, yrs, climate_function, seconds_function):
        # (accumulation, melt) averaged over the period (m of ice s-1)
        acc = self.hbins * 0.
        melt = self.hbins * 0.
        for yr in yrs:
            _, tmelt, _, prcpsol = climate_function(self.hbins, year=yr)
            fac = seconds_function(yr) * self.mbmod.ice_density
            acc += prcpsol / fac
            melt += self.mbmod.melt_f * tmelt / fac
        return (interp1d(self.hbins, acc / len(yrs)),
                interp1d(self.hbins, melt / len(yrs)))

    @lazy_property
    def interp_terms_yr(self):
        return self._terms_on_hbins(self.years, self.mbmod.get_annual_climate,
                                    self.mbmod.sec_in_year)

    @lazy_property
    def interp_terms_m(self):
        return [self._terms_on_hbins(date_to_floatyear(self.years, m),
                                     self.mbmod.get_monthly_climate,
                                     self.mbmod.sec_in_month)
                for m in np.arange(12) + 1]

    def _get_local_factors(self, heights, fl_id=None, fls=None, **kwargs):
        # see _get_local_factors: None without flowlines and their factors
        mbmod = self.mbmod
        return _get_local_factors(
            heights, fl_id=fl_id, fls=fls,
            **{k: getattr(mbmod, k, False) for k in LOCAL_FACTOR_SWITCHES})

    @staticmethod
    def _add_local_terms(mb, heights, factors, interp_terms):
        f_prcp, f_melt = factors
        if f_prcp is not None:
            mb = mb + (f_prcp - 1) * interp_terms[0](heights)
        if f_melt is not None:
            mb = mb - (f_melt - 1) * interp_terms[1](heights)
        return mb

    @staticmethod
    def _add_local_climate(prcp, prcpsol, factors):
        # as in MonthlyTIModel._get_mb_terms
        f_prcp = factors[0]
        if f_prcp is not None:
            prcp = prcp + (f_prcp - 1) * prcpsol
            prcpsol = prcpsol * f_prcp
        return prcp, prcpsol

    def is_year_valid(self, year):
        return True

    def get_monthly_climate(self, heights, year=None):
        """Average climate information at given heights.

        Note that prcp is corrected with the precipitation factor and that
        all other biases (precipitation, temp) are applied

        Returns
        -------
        (temp, tempformelt, prcp, prcpsol)
        """
        _, m = floatyear_to_date(year)
        yrs = [date_to_floatyear(y, m) for y in self.years]
        heights = np.atleast_1d(heights)
        nh = len(heights)
        shape = (len(yrs), nh)
        temp = np.zeros(shape)
        tempformelt = np.zeros(shape)
        prcp = np.zeros(shape)
        prcpsol = np.zeros(shape)
        for i, yr in enumerate(yrs):
            t, tm, p, ps = self.mbmod.get_monthly_climate(heights, year=yr)
            temp[i, :] = t
            tempformelt[i, :] = tm
            prcp[i, :] = p
            prcpsol[i, :] = ps
        return (np.mean(temp, axis=0),
                np.mean(tempformelt, axis=0),
                np.mean(prcp, axis=0),
                np.mean(prcpsol, axis=0))

    def get_annual_climate(self, heights, year=None):
        """Average climate information at given heights.

        Note that prcp is corrected with the precipitation factor and that
        all other biases (precipitation, temp) are applied

        Returns
        -------
        (temp, tempformelt, prcp, prcpsol)
        """
        yrs = float_years_timeseries(self.years[0], self.years[-1],
                                     include_last_year=True)
        heights = np.atleast_1d(heights)
        nh = len(heights)
        shape = (len(yrs), nh)
        temp = np.zeros(shape)
        tempformelt = np.zeros(shape)
        prcp = np.zeros(shape)
        prcpsol = np.zeros(shape)
        for i, yr in enumerate(yrs):
            t, tm, p, ps = self.mbmod.get_monthly_climate(heights, year=yr)
            temp[i, :] = t
            tempformelt[i, :] = tm
            prcp[i, :] = p
            prcpsol[i, :] = ps
        # Note that we do not weight for number of days per month:
        # this is consistent with OGGM's calendar
        return (np.mean(temp, axis=0),
                np.mean(tempformelt, axis=0) * 12,
                np.mean(prcp, axis=0) * 12,
                np.mean(prcpsol, axis=0) * 12)

    def get_monthly_mb(self, heights, year=None, add_climate=False, **kwargs):
        yr, m = floatyear_to_date(year)
        mb = self.interp_m[m-1](heights)
        factors = self._get_local_factors(heights, **kwargs)
        if any(f is not None for f in factors):
            mb = self._add_local_terms(mb, heights, factors,
                                       self.interp_terms_m[m-1])
        if add_climate:
            t, tmelt, prcp, prcpsol = self.get_monthly_climate(heights, year=year)
            prcp, prcpsol = self._add_local_climate(prcp, prcpsol, factors)
            return mb, t, tmelt, prcp, prcpsol
        return mb

    def get_annual_mb(self, heights, year=None, add_climate=False, **kwargs):
        mb = self.interp_yr(heights)
        factors = self._get_local_factors(heights, **kwargs)
        if any(f is not None for f in factors):
            mb = self._add_local_terms(mb, heights, factors,
                                       self.interp_terms_yr)
        if add_climate:
            t, tmelt, prcp, prcpsol = self.get_annual_climate(heights)
            prcp, prcpsol = self._add_local_climate(prcp, prcpsol, factors)
            return mb, t, tmelt, prcp, prcpsol
        return mb


class RandomMassBalance(MassBalanceModel):
    """Random shuffle of all MB years within a given time period.

    This is useful for finding a possible past glacier state or for sensitivity
    experiments.

    Note that this is going to be sensitive to extreme years in certain
    periods, but it is by far more physically reasonable than other
    approaches based on gaussian assumptions.
    """

    def __init__(self, gdir, mb_model_class=MonthlyTIModel,
                 y0=None, halfsize=15, seed=None,
                 all_years=False, unique_samples=False,
                 prescribe_years=None,
                 **kwargs):
        """Initialize.

        Parameters
        ----------
        gdir : GlacierDirectory
            the glacier directory
        mb_model_class : MassBalanceModel, default ``MonthlyTIModel``
            the MassBalanceModel to use for the random shuffle
        y0 : int, required
            the year at the center of the period of interest.
        halfsize : int, optional
            the half-size of the time window (window size = 2 * halfsize + 1)
        seed : int, optional
            Random seed used to initialize the pseudo-random number generator.
        all_years : bool
            if True, overwrites ``y0`` and ``halfsize`` to use all available
            years.
        unique_samples: bool
            if true, chosen random mass balance years will only be available
            once per random climate period-length
            if false, every model year will be chosen from the random climate
            period with the same probability
        prescribe_years : pandas Series
            instead of random samples, take a series of (i, y) pairs where
            (i) is the simulation year index and (y) is the year to pick in the
            original timeseries. Overrides `y0`, `halfsize`, `all_years`,
            `unique_samples` and `seed`.
        **kwargs:
            keyword arguments to pass to the mb_model_class
        """

        super().__init__()
        self.valid_bounds = [-1e4, 2e4]  # in m
        self.mbmod = mb_model_class(gdir=gdir, **kwargs)

        # Climate period
        self.prescribe_years = prescribe_years

        if self.prescribe_years is None:
            # Normal stuff
            self.rng = np.random.RandomState(seed)
            if all_years:
                self.years = self.mbmod.years
            else:
                if y0 is None:
                    raise InvalidParamsError('Please set `y0` explicitly')
                self.years = np.arange(y0 - halfsize, y0 + halfsize + 1)
        else:
            self.rng = None
            self.years = self.prescribe_years.index

        self.yr_range = (self.years[0], self.years[-1] + 1)
        self.ny = len(self.years)
        self.hemisphere = gdir.hemisphere

        self._state_yr = dict()

        # Sampling without replacement
        self.unique_samples = unique_samples
        if self.unique_samples:
            self.sampling_years = self.years

    @property
    def temp_bias(self):
        """Temperature bias to add to the original series."""
        return self.mbmod.temp_bias

    @temp_bias.setter
    def temp_bias(self, value):
        """Temperature bias to add to the original series."""
        self.mbmod.temp_bias = value

    @property
    def prcp_fac(self):
        """Precipitation factor to apply to the original series."""
        return self.mbmod.prcp_fac

    @prcp_fac.setter
    def prcp_fac(self, value):
        """Precipitation factor to apply to the original series."""
        self.mbmod.prcp_fac = value

    @property
    def bias(self):
        """Residual bias to apply to the original series."""
        return self.mbmod.bias

    @bias.setter
    def bias(self, value):
        """Residual bias to apply to the original series."""
        self.mbmod.bias = value

    def is_year_valid(self, year):
        return True

    def get_state_yr(self, year=None):
        """For a given year, get the random year associated to it."""
        year = int(year)
        if year not in self._state_yr:
            if self.prescribe_years is not None:
                self._state_yr[year] = self.prescribe_years.loc[year]
            else:
                if self.unique_samples:
                    # --- Sampling without replacement ---
                    if self.sampling_years.size == 0:
                        # refill sample pool when all years were picked once
                        self.sampling_years = self.years
                    # choose one year which was not used in the current period
                    _sample = self.rng.choice(self.sampling_years)
                    # write chosen year to dictionary
                    self._state_yr[year] = _sample
                    # update sample pool: remove the chosen year from it
                    self.sampling_years = np.delete(
                        self.sampling_years,
                        np.where(self.sampling_years == _sample))
                else:
                    # --- Sampling with replacement ---
                    self._state_yr[year] = self.rng.randint(*self.yr_range)
        return self._state_yr[year]

    def get_monthly_mb(self, heights, year=None, **kwargs):
        ryr, m = floatyear_to_date(year)
        ryr = date_to_floatyear(self.get_state_yr(ryr), m)
        return self.mbmod.get_monthly_mb(heights, year=ryr, **kwargs)

    def get_annual_mb(self, heights, year=None, **kwargs):
        ryr = self.get_state_yr(int(year))
        return self.mbmod.get_annual_mb(heights, year=ryr, **kwargs)

    def get_monthly_climate(self, heights, year=None):
        ryr, m = floatyear_to_date(year)
        ryr = date_to_floatyear(self.get_state_yr(ryr), m)
        return self.mbmod.get_monthly_climate(heights, year=ryr)

    def get_annual_climate(self, heights, year=None):
        ryr = self.get_state_yr(int(year))
        return self.mbmod.get_annual_climate(heights, year=ryr)


class UncertainMassBalance(MassBalanceModel):
    """Adding uncertainty to a mass balance model.

    There are three variables for which you can add uncertainty:
    - temperature (additive bias)
    - precipitation (multiplicative factor)
    - residual (a bias in units of MB)
    """

    def __init__(self, basis_model,
                 rdn_temp_bias_seed=None, rdn_temp_bias_sigma=0.1,
                 rdn_prcp_fac_seed=None, rdn_prcp_fac_sigma=0.1,
                 rdn_bias_seed=None, rdn_bias_sigma=100):
        """Initialize.

        Parameters
        ----------
        basis_model : MassBalanceModel
            the model to which you want to add the uncertainty to
        rdn_temp_bias_seed : int
            the seed of the random number generator
        rdn_temp_bias_sigma : float
            the standard deviation of the random temperature error
        rdn_prcp_fac_seed : int
            the seed of the random number generator
        rdn_prcp_fac_sigma : float
            the standard deviation of the random precipitation error
            (to be consistent this should be renamed prcp_fac as well)
        rdn_bias_seed : int
            the seed of the random number generator
        rdn_bias_sigma : float
            the standard deviation of the random MB error
        """
        super(UncertainMassBalance, self).__init__()
        # the aim here is to change temp_bias and prcp_fac so
        self.mbmod = basis_model
        self.hemisphere = basis_model.hemisphere
        self.valid_bounds = self.mbmod.valid_bounds
        self.is_year_valid = self.mbmod.is_year_valid
        self.rng_temp = np.random.RandomState(rdn_temp_bias_seed)
        self.rng_prcp = np.random.RandomState(rdn_prcp_fac_seed)
        self.rng_bias = np.random.RandomState(rdn_bias_seed)
        self._temp_sigma = rdn_temp_bias_sigma
        self._prcp_sigma = rdn_prcp_fac_sigma
        self._bias_sigma = rdn_bias_sigma
        self._state_temp = dict()
        self._state_prcp = dict()
        self._state_bias = dict()

    def is_year_valid(self, year):
        return self.mbmod.is_year_valid(year)

    @property
    def temp_bias(self):
        """Temperature bias to add to the original series."""
        return self.mbmod.temp_bias

    @temp_bias.setter
    def temp_bias(self, value):
        """Temperature bias to add to the original series."""
        self.mbmod.temp_bias = value

    @property
    def prcp_fac(self):
        """Precipitation factor to apply to the original series."""
        return self.mbmod.prcp_fac

    @prcp_fac.setter
    def prcp_fac(self, value):
        """Precipitation factor to apply to the original series."""
        self.mbmod.prcp_fac = value

    def _get_state_temp(self, year):
        year = int(year)
        if year not in self._state_temp:
            self._state_temp[year] = self.rng_temp.randn() * self._temp_sigma
        return self._state_temp[year]

    def _get_state_prcp(self, year):
        year = int(year)
        if year not in self._state_prcp:
            self._state_prcp[year] = self.rng_prcp.randn() * self._prcp_sigma
        return self._state_prcp[year]

    def _get_state_bias(self, year):
        year = int(year)
        if year not in self._state_bias:
            self._state_bias[year] = self.rng_bias.randn() * self._bias_sigma
        return self._state_bias[year]

    def get_monthly_mb(self, heights, year=None, **kwargs):
        raise NotImplementedError()

    def get_annual_mb(self, heights, year=None, fl_id=None, **kwargs):

        # Keep the original biases and add a random error
        _t = self.mbmod.temp_bias
        _p = self.mbmod.prcp_fac
        _b = self.mbmod.bias
        self.mbmod.temp_bias = self._get_state_temp(year) + _t
        self.mbmod.prcp_fac = self._get_state_prcp(year) + _p
        self.mbmod.bias = self._get_state_bias(year) + _b
        try:
            out = self.mbmod.get_annual_mb(heights, year=year, fl_id=fl_id,
                                           fls=kwargs.get('fls'))
        except BaseException:
            self.mbmod.temp_bias = _t
            self.mbmod.prcp_fac = _p
            self.mbmod.bias = _b
            raise
        # Back to normal
        self.mbmod.temp_bias = _t
        self.mbmod.prcp_fac = _p
        self.mbmod.bias = _b
        return out


class MultipleFlowlineMassBalance(MassBalanceModel):
    """Handle mass balance at the glacier level instead of flowline level.

    Convenience class doing not much more than wrapping a list of mass balance
    models, one for each flowline.

    This is useful for real-case studies, where each flowline might have
    different model parameters.

    Attributes
    ----------
    fls : list
        list of flowline objects

    """

    def __init__(self, gdir, settings_filesuffix='',
                 fls=None, mb_model_class=MonthlyTIModel,
                 use_inversion_flowlines=False,
                 flowlines_filesuffix='',
                 input_filesuffix=None,
                 **kwargs):
        """Initialize.

        Parameters
        ----------
        gdir : GlacierDirectory
            the glacier directory
        settings_filesuffix : str, optional
            You can use a different set of settings by providing a
            filesuffix. This is useful for sensitivity experiments.
        fls : list, optional
            list of flowline objects to use (defaults to 'model_flowlines')
        mb_model_class : MassBalanceModel, default ``MonthlyTIModel``
            the MassBalanceModel to use e.g. ``DailyTIModel``,
            ``ConstantMassBalance``.
        use_inversion_flowlines: bool, optional
            use 'inversion_flowlines' instead of 'model_flowlines'
        flowlines_filesuffix : str
            suffix to the flowlines filename to use (could be
            'inversion_flowlines' or 'model_flowlines', depending on
            'use_inversion_flowlines').
            Default is ''
        kwargs : kwargs to pass to mb_model_class
        """

        gdir.settings_filesuffix = settings_filesuffix
        self.gdir = gdir

        # Read in the flowlines
        if use_inversion_flowlines:
            fls = gdir.read_store('inversion_flowlines',
                                   filesuffix=flowlines_filesuffix)

        if fls is None:
            try:
                fls = gdir.read_store('model_flowlines',
                                       filesuffix=flowlines_filesuffix)
            except FileNotFoundError:
                raise InvalidWorkflowError('Need a valid `model_flowlines` '
                                           'file. If you explicitly want to '
                                           'use `inversion_flowlines`, set '
                                           'use_inversion_flowlines=True.')

        self.fls = fls

        # Initialise the mb models
        self.flowline_mb_models = []
        for fl in self.fls:
            # Merged glaciers will need different climate files, use filesuffix
            if (fl.rgi_id is not None) and (fl.rgi_id != gdir.rgi_id):
                input_filesuffix = '' if input_filesuffix is None else None
                rgi_filesuffix = '_' + fl.rgi_id + input_filesuffix
            else:
                rgi_filesuffix = input_filesuffix

            # some mb_models need the actual flowlines (e.g. SfcTypeTIModel)
            if 'fl' in inspect.signature(mb_model_class).parameters:
                kwargs['fl'] = fl

            if rgi_filesuffix is not None:
                kwargs['input_filesuffix'] = rgi_filesuffix

            self.flowline_mb_models.append(
                mb_model_class(
                    gdir=gdir,
                    settings_filesuffix=settings_filesuffix,
                    **kwargs,
                )
            )

        self.valid_bounds = self.flowline_mb_models[-1].valid_bounds
        self.hemisphere = gdir.hemisphere
        self.ice_density = self.flowline_mb_models[-1].ice_density
        self.use_leap_years = self.flowline_mb_models[-1].use_leap_years

    @property
    def temp_bias(self):
        """Temperature bias to add to the original series."""
        return self.flowline_mb_models[0].temp_bias

    @temp_bias.setter
    def temp_bias(self, value):
        """Temperature bias to add to the original series."""
        for mbmod in self.flowline_mb_models:
            mbmod.temp_bias = value

    @property
    def prcp_fac(self):
        """Precipitation factor to apply to the original series."""
        return self.flowline_mb_models[0].prcp_fac

    @prcp_fac.setter
    def prcp_fac(self, value):
        """Precipitation factor to apply to the original series."""
        for mbmod in self.flowline_mb_models:
            mbmod.prcp_fac = value

    @property
    def bias(self):
        """Residual bias to apply to the original series."""
        return self.flowline_mb_models[0].bias

    @bias.setter
    def bias(self, value):
        """Residual bias to apply to the original series."""
        for mbmod in self.flowline_mb_models:
            mbmod.bias = value

    @property
    def melt_f(self):
        """Melt factor."""
        return self.flowline_mb_models[0].melt_f

    @melt_f.setter
    def melt_f(self, value):
        """Melt factor."""
        for mbmod in self.flowline_mb_models:
            mbmod.melt_f = value

    @property
    def filename(self):
        return self.flowline_mb_models[0].filename

    @property
    def input_filesuffix(self):
        return self.flowline_mb_models[0].input_filesuffix

    @property
    def ys_float(self):
        return self.flowline_mb_models[0].ys_float

    @property
    def ye_float(self):
        return self.flowline_mb_models[0].ye_float

    def is_year_valid(self, year):
        return self.flowline_mb_models[0].is_year_valid(year)

    def sec_in_month(self, year):
        return self.flowline_mb_models[0].sec_in_month(year)

    def sec_in_year(self, year):
        return self.flowline_mb_models[0].sec_in_year(year)

    def reset_state(self):
        for fl_mb_mod in self.flowline_mb_models:
            fl_mb_mod.reset_state()

    def get_daily_mb(self, heights, year=None, fl_id=None, **kwargs):
        if fl_id is None:
            raise ValueError("`fl_id` is required for"
                             "MultipleFlowlineMassBalance.")

        return self.flowline_mb_models[fl_id].get_daily_mb(heights,
                                                           year=year,
                                                           fl_id=fl_id,
                                                           **kwargs)

    def get_monthly_mb(self, heights, year=None, fl_id=None, **kwargs):

        if fl_id is None:
            raise ValueError('`fl_id` is required for '
                             'MultipleFlowlineMassBalance!')

        return self.flowline_mb_models[fl_id].get_monthly_mb(heights,
                                                             year=year,
                                                             fl_id=fl_id,
                                                             **kwargs)

    def get_annual_mb(self, heights, year=None, fl_id=None, **kwargs):

        if fl_id is None:
            raise ValueError('`fl_id` is required for '
                             'MultipleFlowlineMassBalance!')

        return self.flowline_mb_models[fl_id].get_annual_mb(heights,
                                                            year=year,
                                                            fl_id=fl_id,
                                                            **kwargs)

    def has_fast_mb_series(self, time_resolution='annual'):
        return all(mbmod.has_fast_mb_series(time_resolution)
                   for mbmod in self.flowline_mb_models)

    def get_monthly_mb_series(self, heights, years, fl_id=None, fls=None):
        if fl_id is None:
            raise ValueError('`fl_id` is required for '
                             'MultipleFlowlineMassBalance!')
        return self.flowline_mb_models[fl_id].get_monthly_mb_series(
            heights, years, fl_id=fl_id, fls=fls)

    def get_annual_mb_series(self, heights, years, fl_id=None, fls=None):
        if fl_id is None:
            raise ValueError('`fl_id` is required for '
                             'MultipleFlowlineMassBalance!')
        return self.flowline_mb_models[fl_id].get_annual_mb_series(
            heights, years, fl_id=fl_id, fls=fls)

    def _get_mb_on_flowlines(self, fls=None, year=None, mb_call=None):
        if fls is None:
            fls = self.fls

        heights = []
        widths = []
        mbs = []
        for i, fl in enumerate(fls):
            h = fl.surface_h
            heights = np.append(heights, h)
            widths = np.append(widths, fl.widths)
            mbs = np.append(mbs, mb_call(h, year=year, fl_id=i, fls=fls))

        return heights, widths, mbs

    def get_daily_mb_on_flowlines(self, fls=None, year=None):
        """Get the MB on all points of the glacier at once.

        Parameters
        ----------
        fls: list, optional
            the list of flowlines to get the mass balance from. Defaults
            to self.fls
        year: float, optional
            the time (in the "floating year" convention)
        Returns
        -------
        Tuple of (heights, widths, mass_balance) 1D arrays
        """
        return self._get_mb_on_flowlines(fls=fls, year=year,
                                         mb_call=self.get_daily_mb)

    def get_monthly_mb_on_flowlines(self, fls=None, year=None):
        """Get the MB on all points of the glacier at once.

        Parameters
        ----------
        fls: list, optional
            the list of flowlines to get the mass balance from. Defaults
            to self.fls
        year: float, optional
            the time (in the "floating year" convention)
        Returns
        -------
        Tuple of (heights, widths, mass_balance) 1D arrays
        """
        return self._get_mb_on_flowlines(fls=fls, year=year,
                                         mb_call=self.get_monthly_mb)

    def get_annual_mb_on_flowlines(self, fls=None, year=None):
        """Get the MB on all points of the glacier at once.

        Parameters
        ----------
        fls: list, optional
            the list of flowlines to get the mass balance from. Defaults
            to self.fls
        year: float, optional
            the time (in the "floating year" convention)
        Returns
        -------
        Tuple of (heights, widths, mass_balance) 1D arrays
        """
        return self._get_mb_on_flowlines(fls=fls, year=year,
                                         mb_call=self.get_annual_mb)

    def get_specific_mb(self, heights=None, widths=None, fls=None, year=None,
                        time_resolution='annual',):
        """Specific mass balance for a given glacier geometry.

        Units depends on time_resolution:
        - 'annual': [mm w.e. yr-1], or millimeter water equivalent per year.
        - 'monthly': [mm w.e. month-1], or millimeter water equivalent per month.
        - 'daily': [mm w.e. day-1], or millimeter water equivalent per day.

        Parameters
        ----------
        heights : array_like, default None
            Altitudes at which the mass balance will be computed.
            Overridden by ``fls`` if provided.
        widths : array_like, default None
            Widths of the flowline (necessary for the weighted average).
            Overridden by ``fls`` if provided.
        fls : list[oggm.Flowline], default None
            List of flowline instances. Alternative to heights and
            widths, and overrides them if provided.
        year : array_like[float] or float, default None
            Year, or a range of years in "floating year" convention.
        time_resolution : str
            The resolution of the provided "floating year". Options are
            'annual', 'monthly' or 'daily'. Default is 'annual'.

        Returns
        -------
        np.ndarray
            Specific mass balance (units: mm w.e. yr-1).
        """
        if heights is not None or widths is not None:
            raise ValueError(
                "`heights` and `widths` kwargs do not work with "
                "MultipleFlowlineMassBalance!"
            )

        if fls is None:
            fls = self.fls

        # we can use the function from MassBalanceModel as the correct mb models
        # are selected by the fl_id in get_annual_mb, get_monthly_mb and
        # get_daily_mb as defined in MultipleFlowlineMassBalance
        return super().get_specific_mb(fls=fls, year=year,
                                       time_resolution=time_resolution,)

    def get_ela(self, year=None, **kwargs):
        """Get the equilibrium line altitude for a given year.

        The ELA here is not without ambiguity: it computes a mean
        weighted by area.

        Parameters
        ----------
        year : array_like[float] or float, default None
            Year, or a range of years in "floating year" convention.

        Returns
        -------
        float or np.ndarray
            The equilibrium line altitude (ELA) in m.
        """
        stack = []
        year = np.atleast_1d(year)
        for mb_yr in year:
            elas = []
            areas = []
            for fl_id, (fl, mb_mod) in enumerate(
                zip(self.fls, self.flowline_mb_models)
            ):
                # no fls: the ELA is the one of the climatic mass balance,
                # at arbitrary heights (no local factors of the flowlines)
                elas.append(mb_mod.get_ela(year=mb_yr, fl_id=fl_id))
                areas.append(np.sum(fl.widths))
            stack.append(weighted_average_1d(elas, areas))

        return set_array_type(stack)

    def save_to_file(self, filesuffix=""):
        """Save the state of all flowline MB models to a single NetCDF file.

        Writes ``mb_model_state{filesuffix}.nc`` to the glacier directory.
        Each :class:`SfcTypeTIModel` is stored as a separate nc group named
        (``fl_0``, ``fl_1``, ...) matching the flowline index. The root of the
        file carries a ``n_flowlines`` attribute so that :meth:`load_from_file`
        knows how many groups to expect.

        The file contains what is needed to continue from the current bucket
        date (the bucket state and the model parameters), but not the history
        of the run (the mass balance and melt of each timestep, the snowline).

        Only supported when all ``flowline_mb_models`` are instances of
        :class:`SfcTypeTIModel`.

        Parameters
        ----------
        filesuffix : str, optional
            Appended to the output filename.
        """
        fp = self.gdir.get_filepath('mb_model_state', filesuffix=filesuffix)

        # Welcome ds
        ds = xr.Dataset()
        ds.attrs['description'] = ('OGGM SfcTypeTIModel state on flowlines. '
                                   'Check groups for data.')
        ds.attrs['oggm_version'] = __version__
        ds.attrs['n_flowlines'] = len(self.flowline_mb_models)
        ds.to_netcdf(fp, 'w')
        # append each state as a group
        for i, mb_mod in enumerate(self.flowline_mb_models):
            mb_mod._to_dataset().to_netcdf(fp, group=f'fl_{i}', mode='a')

    @classmethod
    def load_from_file(cls, gdir, filesuffix="", climate_filename=None,
                       climate_input_filesuffix=None,
                       settings_filesuffix=None):
        """Load a :class:`MultipleFlowlineMassBalance` from a saved nc file.

        Reads ``mb_model_state{filesuffix}.nc``, reconstructs one
        :class:`SfcTypeTIModel` per flowline from the corresponding nc group,
        and returns a fully initialised :class:`MultipleFlowlineMassBalance`.

        To continue with same climate input leave ``climate_filename`` and
        ``climate_input_filesuffix`` as ``None``. For scenario branching
        (switch to a new climate file while keeping the bucket state), supply
        the new climate parameters. In both cases the models continue from
        the date of the saved buckets: the MB history of the run which was
        saved is not stored in the file (see
        :meth:`SfcTypeTIModel.load_from_file`).

        Parameters
        ----------
        gdir : GlacierDirectory
        filesuffix : str, optional
        climate_filename : str, optional
            Override the stored climate filename (e.g. ``'gcm_data'``).
        climate_input_filesuffix : str, optional
            Override the stored climate input filesuffix (e.g. ``'_ssp585'``).
        settings_filesuffix : str, optional
            If ``None`` (default), the models use the settings and the mass
            balance parameters with which the file was saved. If provided,
            the bucket state is combined with the mass balance parameters of
            the settings with this filesuffix instead (see
            :meth:`SfcTypeTIModel.load_from_file`).

        Returns
        -------
        MultipleFlowlineMassBalance
        """
        fp = gdir.get_filepath('mb_model_state', filesuffix=filesuffix)

        with xr.open_dataset(fp) as ds_root:
            n_fls = int(ds_root.attrs['n_flowlines'])

        flowline_mb_models = [
            SfcTypeTIModel.load_from_file(
                gdir,
                filesuffix=filesuffix,
                group=f'fl_{i}',
                climate_filename=climate_filename,
                climate_input_filesuffix=climate_input_filesuffix,
                settings_filesuffix=settings_filesuffix,
            )
            for i in range(n_fls)
        ]

        # Build without triggering __init__ (which would re-run spinup and
        # re-read flowlines from disk).
        obj = object.__new__(cls)
        try:
            obj.fls = gdir.read_store('model_flowlines')
        except FileNotFoundError:
            obj.fls = None
        obj.gdir = gdir
        obj.flowline_mb_models = flowline_mb_models
        obj.valid_bounds = flowline_mb_models[-1].valid_bounds
        obj.hemisphere = gdir.hemisphere
        obj.ice_density = flowline_mb_models[-1].ice_density
        obj.use_leap_years = flowline_mb_models[-1].use_leap_years
        return obj


def calving_mb(gdir):
    """Calving mass-loss in specific MB equivalent.

    This is necessary to calibrate the mass balance.
    """

    if not gdir.is_tidewater:
        return 0.

    # Ok. Just take the calving rate from cfg and change its units
    # Original units: km3 a-1, to change to mm a-1 (units of specific MB)
    rho = gdir.settings['ice_density']
    return gdir.inversion_calving_rate * 1e9 * rho / gdir.rgi_area_m2


def decide_winter_precip_factor(gdir):
    """Utility function to decide on a precip factor based on winter precip.

    The values here are hardcoded as OGGM evolves - there should be an
    easy way to change it if people need more flexibility one day.
    """

    # get non-corrected winter daily mean prcp (kg m-2 day-1)
    # it is easier to get this directly from the raw climate files
    fp = gdir.get_filepath('climate_historical')
    with xr.open_dataset(fp).prcp as ds_pr:
        # just select winter months
        if gdir.hemisphere == 'nh':
            m_winter = [10, 11, 12, 1, 2, 3, 4]
        else:
            m_winter = [4, 5, 6, 7, 8, 9, 10]

        ds_pr_winter = ds_pr.where(ds_pr['time.month'].isin(m_winter), drop=True)

        # select the correct 41 year time period
        ds_pr_winter = ds_pr_winter.sel(time=slice('1979-01-01', '2019-12-01'))

        # check if we have the full time period: 41 years * 7 months
        text = ('the climate period has to go from 1979-01 to 2019-12,',
                'use W5E5 or GSWP3_W5E5 as baseline climate and',
                'repeat the climate processing')
        assert len(ds_pr_winter.time) == 41 * 7, text
        w_prcp = float((ds_pr_winter / ds_pr_winter.time.dt.daysinmonth).mean())

    climsource = gdir.get_climate_info()['baseline_climate_source']
    if 'w5e5' in climsource.lower():
        # from OGGM calibration to winter MB, LOG
        # repeated by Lily in November 2025 with newest gdirs
        # using t_melt=-1, cte lapse rate, monthly resolution
        a, b = -1.0614, 3.9200
        prcp_fac = a * np.log(w_prcp) + b
    elif 'era5' in climsource.lower():
        # from OGGM calibration to winter MB, LINEAR
        # repeated by Lily in November 2025 with newest gdirs
        # using t_melt=-1, cte lapse rate, monthly resolution
        a, b = -0.09078476, 2.43505368
        prcp_fac = a * w_prcp + b
    else:
        msg = (f'Baseline climate {climsource} not suitable for'
               'decide_winter_precip_factor(). Set prcp_fac.')
        raise InvalidWorkflowError(msg)

    # don't allow extremely low/high prcp. factors!!!
    return clip_scalar(prcp_fac,
                       gdir.settings['prcp_fac_min'],
                       gdir.settings['prcp_fac_max'])


def _mb_global_params_from_model(mb_mod):
    """Effective MB_GLOBAL_PARAMS of a (possibly wrapped) TI model.

    These can differ from the gdir settings, e.g. DailyTIModel defaults
    to temp_melt=0.0 regardless of settings['temp_melt'].
    """
    mod = getattr(mb_mod, "flowline_mb_models", [mb_mod])[0]
    mod = getattr(mod, "mbmod", mod)  # e.g. SfcTypeTIModel
    return {k: getattr(mod, k) for k in MB_GLOBAL_PARAMS}


@entity_task(log, writes=['mb_calib'])
def mb_calibration_from_wgms_mb(gdir, settings_filesuffix='',
                                observations_filesuffix='',
                                **kwargs):
    """Calibrate for in-situ, annual MB.

    This only works for glaciers which have WGMS data!

    For now this just calls mb_calibration_from_scalar_mb internally,
    but could be cleverer than that if someone wishes to implement it.

    Parameters
    ----------
    gdir : GlacierDirectory
        the glacier directory to process
    settings_filesuffix: str
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments. Code-wise the settings_filesuffix
        is set in the @entity-task decorater.
    observations_filesuffix: str
        The observations filesuffix, where the used calibration data will be
        stored. Code-wise the observations_filesuffix is set in the @entity-task
        decorater.
    **kwargs : any kwarg accepted by mb_calibration_from_scalar_mb
    except `ref_mb` and `ref_mb_years`
    """

    # Note that this currently does not work for hydro years (WGMS uses hydro)
    # A way to go would be to teach the mb models to use calendar years
    # internally but still output annual MB in hydro convention.
    mbdf = gdir.get_ref_mb_data()
    # Keep only valid values
    mbdf = mbdf.loc[~mbdf['ANNUAL_BALANCE'].isnull()]

    gdir.observations['ref_mb'] = {
        'value': mbdf['ANNUAL_BALANCE'].mean(),
        'unit': 'kg m-2 yr-1',
        'years': mbdf.index.values,
    }

    return mb_calibration_from_scalar_mb(gdir,
                                         settings_filesuffix=settings_filesuffix,
                                         observations_filesuffix=observations_filesuffix,
                                         **kwargs)


def _hydro_year_monthly_floatyears(years, start_month):
    """The float years of the 12 months of hydrological years.

    The hydrological year Y starts in ``start_month`` of the calendar year
    Y - 1 (if start_month > 1) and ends with the month before
    ``start_month`` of the year Y. With start_month = 1, it is the calendar
    year.

    Parameters
    ----------
    years : array_like of int
        the hydrological years
    start_month : int
        the first month of the hydrological year

    Returns
    -------
    an array of shape (len(years), 12), the months of each year in order
    """
    years = np.atleast_1d(np.asarray(years, dtype=int))
    hy = np.repeat(years, 12)
    hm = np.tile(np.arange(1, 13), len(years))
    cy, cm = hydrodate_to_calendardate(hy, hm, start_month=start_month)
    return date_to_floatyear(cy, cm).reshape(len(years), 12)


def _calibration_geometry(gdir, mb_model_class, use_2d_mb):
    """The geometry kwargs to give to get_specific_mb during calibration."""
    while isinstance(mb_model_class, partial):
        mb_model_class = mb_model_class.func
    if not mb_model_class.uses_geometry:
        if use_2d_mb:
            raise InvalidParamsError(f'{mb_model_class.__name__} does not use '
                                     'the glacier geometry: use_2d_mb=True '
                                     'makes no sense.')
        return {}
    if use_2d_mb:
        # 2D data, the flowlines are not needed. The local factors belong
        # to the flowlines: the calibration would be done without them and
        # the runs with them
        on = [k for k in LOCAL_FACTOR_SWITCHES if gdir.settings[k]]
        if on:
            raise InvalidWorkflowError(
                f'({gdir.rgi_id}) use_2d_mb=True calibrates the mass balance '
                'on the gridded heights, without the local factors of the '
                f'flowlines, but {on} is switched on. Calibrate with the '
                'flowlines (use_2d_mb=False) or switch the local factors '
                'off.')
        fp = gdir.get_filepath('gridded_data')
        with xr.open_dataset(fp) as ds:
            # 'topo' instead of 'topo_smoothed'?
            heights = ds.topo_smoothed.data[ds.glacier_mask.data == 1]
        return dict(heights=heights, widths=np.ones(len(heights)))
    return dict(fls=gdir.read_store('inversion_flowlines'))


@entity_task(log, writes=['mb_calib'])
def mb_calibration_to_rmsd(gdir, *,
                           settings_filesuffix='',
                           ref_df=None,
                           write_to_gdir=True,
                           overwrite_gdir=False,
                           use_2d_mb=False,
                           calibrate_params=('melt_f',),
                           melt_f=None,
                           melt_f_min=None,
                           melt_f_max=None,
                           prcp_fac=None,
                           prcp_fac_min=None,
                           prcp_fac_max=None,
                           temp_bias=None,
                           temp_bias_min=None,
                           temp_bias_max=None,
                           mb_model_class=MonthlyTIModel,
                           filesuffix='',
                           optimisation_kwargs=None,):
    """Determine the MB parameters by minimising RMSD to a reference timeseries

    This calibrates the mass balance parameters using interannual
    MB data from the WGMS data over a given period. This calibration uses
    differential evolution to calibrate all given parameters to minimize
    the RMSD as much as possible.

    This function is useful to calibrate all three parameters at once,
    on glaciers where WGMS or other in-situ observations are available.
    This is achieved by minimising the RMSD between the reference MB
    timeseries and the modelled MB timeseries over the period of available
    observations. The minimisiation technique chosen here is differential
    evolution, which is a global optimization technique that does not
    require the function to be differentiable. This makes it
    suitable for our problem, where the relationship between the parameters
    and the MB timeseries can be complex and non-linear, and we are able
    to calibrate all three parameters at once.

    The reference MB is compared to the modelled MB of hydrological years,
    as in the WGMS data: the year Y starts in the month
    ``hydro_month_nh`` (October) of the year Y - 1 in the northern
    hemisphere, and ``hydro_month_sh`` (April) in the southern hemisphere
    (see ``gdir.hemisphere``). The modelled MB of a hydrological year is the
    sum of its monthly MB.

    Note that this does not compute the apparent mass balance at
    the same time - users need to run `apparent_mb_from_any_mb after`
    calibration.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory to calibrate
    settings_filesuffix: str
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments. Code-wise the settings_filesuffix
        is set in the @entity-task decorater.
    ref_df : pandas dataframe, required
        the dataframe of annual mass balance values from the wgms data
        (units: kg m-2 yr-1), indexed by hydrological year.
        It is required here - if you want to use available observations,
    write_to_gdir : bool
        whether to write the results of the calibration to the glacier
        directory. If True (the default), this will be saved as `mb_calib.json`
        and be used by the MassBalanceModel class as parameters in subsequent
        tasks.
    overwrite_gdir : bool
        if a `mb_calib.json` exists, this task won't overwrite it per default.
        Set this to True to enforce overwriting (i.e. with consequences for the
        future workflow).
    use_2d_mb : bool
        Set to True if the mass balance calibration has to be done of the 2D mask
        of the glacier (for fully distributed runs only).
    mb_model_class : MassBalanceModel class
        the MassBalanceModel to use for the calibration. Needs to use the
        same parameters as MonthlyTIModel (the default): melt_f,
        temp_bias, prcp_fac.
    calibrate_params : tuple
        the parameter(s) that will be used in the calibration, it must be at least one of:
            'melt_f', 'temp_bias', 'prcp_fac'. Defaults to ('melt_f',)
    melt_f: float
        the default value to use as melt factor (or the starting value when
        optimizing MB). Defaults to gdir.settings['melt_f'].
    melt_f_min: float
        the minimum accepted value for the melt factor during optimisation.
        Defaults to gdir.settings['melt_f_min'].
    melt_f_max: float
        the maximum accepted value for the melt factor during optimisation.
        Defaults to gdir.settings['melt_f_max'].
    prcp_fac: float
        the default value to use as precipitation scaling factor
        (or the starting value when optimizing MB). Defaults to the method
        chosen in `params.cfg` (winter prcp or global factor).
    prcp_fac_min: float
        the minimum accepted value for the precipitation scaling factor during
        optimisation. Defaults to gdir.settings['prcp_fac_min'].
    prcp_fac_max: float
        the maximum accepted value for the precipitation scaling factor during
        optimisation. Defaults to gdir.settings['prcp_fac_max'].
    temp_bias: float
        the default value to use as temperature bias (or the starting value when
        optimizing MB). Defaults to 0.
    temp_bias_min: float
        the minimum accepted value for the temperature bias during optimisation.
        Defaults to cfg.PARAMS['temp_bias_min'].
    temp_bias_max: float
        the maximum accepted value for the temperature bias during optimisation.
        Defaults to cfg.PARAMS['temp_bias_max'].
    filesuffix: str
        add a filesuffix to mb_calib.json. This could be useful for sensitivity
        analyses with MB models, if they need to fetch other sets of params for
        example.
    optimisation_kwargs: dict
        optional keyword arguments forwarded to
        `scipy.optimize.differential_evolution`, overriding the defaults
        (``tol=1e-2``, ``maxiter=5000``). Useful to set a ``seed`` for
        reproducibility or to tighten ``tol`` for a more precise optimum.
    """

    # Param constraints
    if melt_f_min is None:
        melt_f_min = gdir.settings['melt_f_min']
    if melt_f_max is None:
        melt_f_max = gdir.settings['melt_f_max']
    if prcp_fac_min is None:
        prcp_fac_min = gdir.settings['prcp_fac_min']
    if prcp_fac_max is None:
        prcp_fac_max = gdir.settings['prcp_fac_max']
    if temp_bias_min is None:
        temp_bias_min = gdir.settings['temp_bias_min']
    if temp_bias_max is None:
        temp_bias_max = gdir.settings['temp_bias_max']

    geom = _calibration_geometry(gdir, mb_model_class, use_2d_mb)

    # Climate period: hydrological years, as in the WGMS data
    ref_mb_years = ref_df.index.values
    years = ref_mb_years
    start_month = gdir.settings['hydro_month_' + gdir.hemisphere]
    monthly_years = _hydro_year_monthly_floatyears(years, start_month)

    # Do we have a calving glacier?
    cmb = calving_mb(gdir)
    if cmb != 0:
        raise NotImplementedError('Calving with geodetic MB is not implemented '
                                  'yet, but it should actually work. Well keep '
                                  'you posted!')

    # Ok, regardless on how we want to calibrate, we start with defaults
    if melt_f is None:
        melt_f = gdir.settings['melt_f']

    if prcp_fac is None:
        if gdir.settings['prcp_fac'] is None:
            prcp_fac = decide_winter_precip_factor(gdir)
        else:
            prcp_fac = gdir.settings['prcp_fac']

    if temp_bias is None:
        temp_bias = 0

    # Create the MB model we will calibrate
    mb_mod = mb_model_class(gdir,
                            settings_filesuffix=settings_filesuffix,
                            melt_f=melt_f,
                            temp_bias=temp_bias,
                            prcp_fac=prcp_fac,
                            check_calib_params=False)

    # The first hydrological year starts before the first calendar year of
    # the climate data (e.g. 1979 with W5E5, which gdir.get_ref_mb_data
    # returns by default): drop it
    if (len(years) > 1 and not mb_mod.is_year_valid(monthly_years[0, 0])
            and mb_mod.is_year_valid(monthly_years[0, -1])):
        log.warning(f'({gdir.rgi_id}) mb_calibration_to_rmsd: hydrological '
                    f'year {years[0]} starts before the climate data '
                    f'({mb_mod.ys_float}), it is not used for the '
                    f'calibration.')
        ref_df = ref_df.iloc[1:]
        ref_mb_years = ref_df.index.values
        years = ref_mb_years
        monthly_years = monthly_years[1:]

    # Check that all the months of the hydrological years are available
    for y, months in zip(years, monthly_years):
        if not (mb_mod.is_year_valid(months[0]) and
                mb_mod.is_year_valid(months[-1])):
            raise ValueError(f'hydrological year {y} (months {start_month} '
                             f'of {y - 1 if start_month > 1 else y} to '
                             f'{(start_month - 2) % 12 + 1} of {y}) out of '
                             f'the valid time bounds of the climate data: '
                             f'[{mb_mod.ys_float}, {mb_mod.ye_float}]')

    # Check that the calibrate params are valid
    _param_bounds = {
        "melt_f": (melt_f_min, melt_f_max),
        "prcp_fac": (prcp_fac_min, prcp_fac_max),
        "temp_bias": (temp_bias_min, temp_bias_max),
    }
    bounds = []
    for param in calibrate_params:
        if param not in _param_bounds:
            raise InvalidParamsError(
                "calibrate_params must be a tuple with any of "
                "'melt_f', 'prcp_fac', 'temp_bias'"
            )
        bounds.append(_param_bounds[param])

    ref_values = ref_df.values

    def rmsd_cost_function(x, *model_attrs):
        for model_attr, val in zip(model_attrs, x):
            setattr(mb_mod, model_attr, val)

        sim_out = mb_mod.get_specific_mb(**geom, year=monthly_years.ravel(),
                                         time_resolution='monthly')
        # Monthly to hydrological years
        sim_out = np.reshape(sim_out, monthly_years.shape).sum(axis=1)

        return rmsd(ref_values, sim_out)

    # Default optimiser settings, can be overridden by the caller (e.g. to
    # set a seed for reproducibility). tol=1e-2 is the scipy default; tighter
    # values cost many more cost-function evaluations for negligible gain here.
    de_kwargs = dict(tol=1e-2, maxiter=5000)
    if optimisation_kwargs:
        de_kwargs.update(optimisation_kwargs)

    # Store the settings which define the hydrological years and optimiser
    # search. Convert tuples and NumPy values to ordinary YAML data.
    def _to_settings_value(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return [_to_settings_value(v) for v in value.tolist()]
        if isinstance(value, dict):
            return {str(k): _to_settings_value(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_to_settings_value(v) for v in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if callable(value):
            return getattr(value, '__name__', value.__class__.__name__)
        return str(value)

    calibration_params = {
        'hydro_month_nh': int(gdir.settings['hydro_month_nh']),
        'hydro_month_sh': int(gdir.settings['hydro_month_sh']),
        'calibrate_params': list(calibrate_params),
        'bounds': _to_settings_value(bounds),
        'optimisation_kwargs': _to_settings_value(de_kwargs),
    }

    try:
        res = optimize.differential_evolution(
            rmsd_cost_function,
            bounds=bounds,
            args=calibrate_params,
            **de_kwargs,
        )

        for param, val in zip(calibrate_params, res.x):
            if param == "prcp_fac":
                prcp_fac = val
            elif param == "melt_f":
                melt_f = val
            elif param == "temp_bias":
                temp_bias = val

    except ValueError:
        raise RuntimeError(f'{gdir.rgi_id}: could not minimise the rmsd. '
                           f'Try another technique.')

    # Store parameters
    df = {}
    df['rgi_id'] = gdir.rgi_id
    df['bias'] = 0
    df['melt_f'] = melt_f
    df['prcp_fac'] = prcp_fac
    df['temp_bias'] = temp_bias
    # What did we try to match?
    df['reference_mb'] = ref_df.values.mean()
    df['reference_period'] = str(ref_mb_years)
    df['rmsd'] = res.fun

    # Add the climate related params to the GlacierDir to make sure
    # other tools cannot fool around without re-calibration
    df['mb_global_params'] = _mb_global_params_from_model(mb_mod)
    df['mb_calibration_to_rmsd_params'] = calibration_params
    df['baseline_climate_source'] = gdir.get_climate_info(
        filename=mb_mod.filename, input_filesuffix=mb_mod.input_filesuffix
    )['baseline_climate_source']
    # Write
    if write_to_gdir:
        if any(key in gdir.get_stored_settings(filesuffix=settings_filesuffix)
               for key in ['melt_f', 'prcp_fac', 'temp_bias']) and not overwrite_gdir:
            raise InvalidWorkflowError('Their are already mass balance parameters '
                                       'stored in the settings file. Set '
                                       '`overwrite_gdir` to True if you want to '
                                       'overwrite a previous calibration.')
        keys = ['rgi_id', 'bias', 'melt_f', 'prcp_fac', 'temp_bias',
                'reference_mb', 'reference_period',
                'mb_global_params', 'baseline_climate_source',
                'mb_calibration_to_rmsd_params']
        gdir.settings.update({key: df[key] for key in keys})
    return df


@entity_task(log, writes=['mb_calib'])
def mb_calibration_from_geodetic_mb(gdir, *,
                                    settings_filesuffix='',
                                    observations_filesuffix='',
                                    use_observations_file=False,
                                    ref_mb_period=None,
                                    file_path=None,
                                    temp_bias_file_path=None,
                                    write_to_gdir=True,
                                    overwrite_gdir=False,
                                    override_missing=None,
                                    use_2d_mb=False,
                                    informed_threestep=False,
                                    calibrate_param1='melt_f',
                                    calibrate_param2=None,
                                    calibrate_param3=None,
                                    mb_model_class=MonthlyTIModel,
                                    **kwargs: dict,
                                    ):
    """Calibrate for geodetic MB data (from Hugonnet et al., 2021 or other).

    The data table can be obtained with utils.get_geodetic_mb_dataframe(rgi_version=...).
    It is equivalent to the original data from Hugonnet, but has some outlier
    values filtered. See this notebook* for more details.

    https://nbviewer.org/urls/cluster.klima.uni-bremen.de/~oggm/geodetic_ref_mb/convert_vold1.ipynb

    The problem of calibrating many unknown parameters on geodetic data is
    currently unsolved. This is OGGM's current take, based on trial and
    error and based on ideas from the literature.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory to calibrate
    settings_filesuffix: str
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments. Code-wise the settings_filesuffix
        is set in the @entity-task decorater.
    observations_filesuffix: str
        The observations filesuffix, where the used calibration data will be
        stored. Code-wise the observations_filesuffix is set in the @entity-task
        decorater.
    use_observations_file : bool
        By default this function reads the data from Hugonnet and adds it to the
        observations file. If you want to use different observations within this
        function you can set this to True. This can be useful for sensitivity
        tests. Default is False.
    ref_mb_period : str, default: PARAMS['geodetic_mb_period']
        one of '2000-01-01_2010-01-01', '2010-01-01_2020-01-01',
        '2000-01-01_2020-01-01'. If `ref_mb` is set, this should still match
        the same format but can be any date.
    file_path : str, optional
        path or URL to a custom geodetic mass-balance file, passed to
        utils.get_geodetic_mb_dataframe. Per default, the file matching the
        glacier's RGI version is used.
    temp_bias_file_path : str, optional
        path or URL to the temperature-bias prior file, passed to
        utils.get_temp_bias_dataframe. Required by `informed_threestep`
        (and unused otherwise): there is no default, the file has to match
        the setup it is used with (climate dataset, RGI version, ...).
    write_to_gdir : bool
        whether to write the results of the calibration to the glacier
        directory. If True (the default), this will be saved as `mb_calib.json`
        and be used by the MassBalanceModel class as parameters in subsequent
        tasks.
    overwrite_gdir : bool
        if a `mb_calib.json` exists, this task won't overwrite it per default.
        Set this to True to enforce overwriting (i.e. with consequences for the
        future workflow).
    override_missing : scalar
        if the reference geodetic data is not available, use this value instead
        (mostly for testing with exotic datasets, but could be used to open
        the door to using other datasets).
    use_2d_mb : bool
        Set to True if the mass balance calibration has to be done of the 2D mask
        of the glacier (for fully distributed runs only).
    informed_threestep : bool
        the magic method Fabi found out one day before release.
        Overrides the calibrate_param order below.
    calibrate_param1 : str
        in the three-step calibration, the name of the first parameter
        to calibrate (one of 'melt_f', 'temp_bias', 'prcp_fac').
    calibrate_param2 : str
        in the three-step calibration, the name of the second parameter
        to calibrate (one of 'melt_f', 'temp_bias', 'prcp_fac'). If not
        set and the algorithm cannot match observations, it will raise an
        error.
    calibrate_param3 : str
        in the three-step calibration, the name of the third parameter
        to calibrate (one of 'melt_f', 'temp_bias', 'prcp_fac'). If not
        set and the algorithm cannot match observations, it will raise an
        error.
    mb_model_class : MassBalanceModel, default ``MonthlyTIModel``
        the MassBalanceModel to use for the calibration. Needs to use the
        same parameters as MonthlyTIModel (the default): melt_f,
        temp_bias, prcp_fac.
    kwargs : dict
        kwargs to pass to the mb_model_class instance

    Returns
    -------
    the calibrated parameters as dict
    """

    # instead of the given values by hugonnet use the once from the provided
    # observations file
    if use_observations_file:
        ref_mb_use = gdir.observations['ref_mb']
    else:
        if not ref_mb_period:
            ref_mb_period = gdir.settings['geodetic_mb_period']

        # Get the reference data
        ref_mb_err = np.nan
        try:
            # Double brackets: a DataFrame even with one period per glacier
            ref_mb_df = get_geodetic_mb_dataframe(
                file_path=file_path,
                rgi_version=gdir.rgi_version).loc[[gdir.rgi_id]]
            ref_mb_df = ref_mb_df.loc[ref_mb_df['period'] == ref_mb_period]
            # dmdtda: in meters water-equivalent per year -> we convert to kg m-2 yr-1
            ref_mb = ref_mb_df['dmdtda'].iloc[0] * 1000
            ref_mb_err = ref_mb_df['err_dmdtda'].iloc[0] * 1000
        except KeyError:
            if override_missing is None:
                raise
            ref_mb = override_missing

        ref_mb_use = {
            'value': ref_mb,
            'unit': 'kg m-2 yr-1',
            'period': ref_mb_period,
            'err': ref_mb_err,
        }

    gdir.observations['ref_mb'] = ref_mb_use

    temp_bias = 0
    if informed_threestep:
        if temp_bias_file_path is None:
            raise InvalidParamsError('`informed_threestep` needs a temperature '
                                     'bias prior file: set `temp_bias_file_path` '
                                     'to the file matching your setup (see '
                                     'utils.get_temp_bias_dataframe).')
        bias_df = get_temp_bias_dataframe(temp_bias_file_path)
        climinfo = gdir.get_climate_info()

        # Is this file made for this run? RGI versions are not
        # interchangeable: a file made for another one has no data where the
        # two disagree on where the glaciers are. Recent files say what they
        # were made for, older ones don't: for those the file name is all we
        # have to go by, hence a warning only.
        file_version = None
        if 'rgi_version' in bias_df:
            file_version = bias_df['rgi_version'].iloc[0]
        if file_version is not None and not pd.isnull(file_version):
            if str(file_version) != gdir.rgi_version:
                raise InvalidWorkflowError(
                    f'The temperature bias file was made for RGI version '
                    f'{file_version}, but this run uses {gdir.rgi_version}: '
                    f'set `temp_bias_file_path` to the file matching your '
                    f'setup. File: {temp_bias_file_path}')
            file_source = bias_df.get('baseline_climate_source')
            file_source = None if file_source is None else file_source.iloc[0]
            source = climinfo['baseline_climate_source']
            if file_source is not None and not pd.isnull(file_source):
                if str(file_source) != str(source):
                    log.warning(f'The temperature bias file was made with '
                                f'the {file_source} climate data, but this '
                                f'run uses {source}: the prior is unlikely '
                                f'to be a good one. '
                                f'File: {temp_bias_file_path}')
        else:
            name = os.path.basename(str(temp_bias_file_path)).lower()
            guess = {'rgi70g': '70G', 'rgi70c': '70C', 'rgi6': '60'}
            guess = next((v for k, v in guess.items() if k in name), None)
            if guess is not None and guess != gdir.rgi_version:
                log.warning(f'The name of the temperature bias file suggests '
                            f'that it was made for RGI{guess}, but this run '
                            f'uses RGI version {gdir.rgi_version}. Is it the '
                            f'right file? File: {temp_bias_file_path}')

        # The file is made of climate grid points, and this glacier sits on
        # one of them: its own grid point is either in the file or it is not.
        # So we measure the distance in grid cells (spacing taken from the
        # file itself) and accept one at most - anything further means that
        # the glacier was not part of the run which made this file.
        ref_lon = climinfo['baseline_climate_ref_pix_lon']
        ref_lat = climinfo['baseline_climate_ref_pix_lat']
        lon_val = bias_df.lon_val.values
        lat_val = bias_df.lat_val.values
        nx = np.ptp(bias_df.lon_id.values)
        ny = np.ptp(bias_df.lat_id.values)
        dlon = np.ptp(lon_val) / nx if nx else None
        dlat = np.ptp(lat_val) / ny if ny else None
        dlon = dlat if dlon is None else dlon
        dlat = dlon if dlat is None else dlat

        d_lon = np.abs(lon_val - ref_lon)
        d_lon = np.minimum(d_lon, 360 - d_lon)  # wrap-around at the dateline
        dis = np.maximum(d_lon / dlon, np.abs(lat_val - ref_lat) / dlat)
        imin = np.argmin(dis)
        if dis[imin] > 1:
            raise InvalidWorkflowError(
                f'The climate grid point of this glacier ({ref_lon:.2f}°E '
                f'{ref_lat:.2f}°N) is not in the temperature bias file: the '
                f'nearest one is {dis[imin]:.1f} grid cells away. This '
                f'glacier was not part of the run which made this file - is '
                f'it the right file for this run? '
                f'File: {temp_bias_file_path}')
        sel_df = bias_df.iloc[imin]
        temp_bias = sel_df['median_temp_bias_w_err_grouped']
        assert np.isfinite(temp_bias), 'Temp bias not finite?'

        if gdir.settings['prcp_fac'] is not None:
            # A preset prcp_fac replaces the winter precipitation heuristic
            prcp_fac = gdir.settings['prcp_fac']
        else:
            prcp_fac = decide_winter_precip_factor(gdir)

        # Some magic heuristics - we just decide to calibrate
        # precip -> melt_f -> temp but informed by previous data.

        # Temp bias was decided anyway, we keep as previous value and
        # allow it to vary as last resort

        # We use the precip factor but allow it to vary between 0.8, 1.2 of
        # the previous value (uncertainty).
        mi, ma = gdir.settings['prcp_fac_min'], gdir.settings['prcp_fac_max']
        prcp_fac_min = clip_scalar(prcp_fac * 0.8, mi, ma)
        prcp_fac_max = clip_scalar(prcp_fac * 1.2, mi, ma)

        return mb_calibration_from_scalar_mb(gdir=gdir,
                                             settings_filesuffix=settings_filesuffix,
                                             observations_filesuffix=observations_filesuffix,
                                             write_to_gdir=write_to_gdir,
                                             overwrite_gdir=overwrite_gdir,
                                             use_2d_mb=use_2d_mb,
                                             calibrate_param1='prcp_fac',
                                             calibrate_param2='melt_f',
                                             calibrate_param3='temp_bias',
                                             prcp_fac=prcp_fac,
                                             prcp_fac_min=prcp_fac_min,
                                             prcp_fac_max=prcp_fac_max,
                                             temp_bias=temp_bias,
                                             mb_model_class=mb_model_class,
                                             **kwargs
                                             )

    else:
        return mb_calibration_from_scalar_mb(gdir=gdir,
                                             settings_filesuffix=settings_filesuffix,
                                             observations_filesuffix=observations_filesuffix,
                                             write_to_gdir=write_to_gdir,
                                             overwrite_gdir=overwrite_gdir,
                                             use_2d_mb=use_2d_mb,
                                             calibrate_param1=calibrate_param1,
                                             calibrate_param2=calibrate_param2,
                                             calibrate_param3=calibrate_param3,
                                             temp_bias=temp_bias,
                                             mb_model_class=mb_model_class,
                                             **kwargs
                                             )


def _floatyears_from_ref_mb_period(ref_mb_period):
    """Helper function to detect the time resolution required by the `mb_model`
    and to provide all necessary dates in the floatyear convention.

    - If the period starts on January 1st and ends on January 1st or December
      31st, an annual mass balance and a yearly timeseries can be used.
    - If the period starts on the first day of a month and ends on the first day
      of another month or the last day of a month, a monthly mass balance and a
      monthly timeseries can be used.
    - If the period starts or ends on an arbitrary day, a daily mass balance and
      a daily timeseries are used.
    """

    date0, date1 = ref_mb_period.split('_')
    y0, m0, d0 = [int(i) for i in date0.split('-')]
    y1, m1, d1 = [int(i) for i in date1.split('-')]

    start_date = date(y0, m0, d0)
    end_date = date(y1, m1, d1)

    # Check which resolution we need to use within the mb_model:
    # annual: period starts 01.01.y0 and ends with 01.01.y1 (exclude y1) or
    #         31.12.y1 (include y1)
    if (start_date == date(y0, 1, 1) and
            (end_date == date(y1, 1, 1) or end_date == date(y1, 12, 31))):
        time_resolution = 'annual'
        if end_date == date(y1, 1, 1):
            floatyears = np.arange(y0, y1)
        else:
            floatyears = np.arange(y0, y1 + 1)

    # monthly: period starts with 01.m0.y0 and ends with 01.m1.y1 (exclude
    #          m1) or with the last day of m1 (include m1)
    elif (start_date.day == 1 and
          (end_date.day == 1 or
           end_date.day == calendar.monthrange(y1, m1)[1])):
        time_resolution = 'monthly'
        if end_date.day == 1:
            dates = np.arange(
                np.datetime64(start_date, 'M'),
                np.datetime64(end_date, 'M'),
                dtype='datetime64[M]'
            )
        else:
            dates = np.arange(
                np.datetime64(start_date, 'M'),
                np.datetime64(end_date + timedelta(days=1), 'M'),
                dtype='datetime64[M]'
            )
        floatyears = date_to_floatyear(
            y=dates.astype('datetime64[Y]').astype(int) + 1970,
            m=(dates.astype('datetime64[M]').astype(int) % 12) + 1)

    # daily: all the rest, the end day is always included
    else:
        time_resolution = 'daily'
        dates = np.arange(
            np.datetime64(start_date, 'D'),
            np.datetime64(end_date + timedelta(days=1), 'D'),
            dtype='datetime64[D]'
        )

        floatyears = date_to_floatyear(
            y=dates.astype('datetime64[Y]').astype(int) + 1970,
            m=(dates.astype('datetime64[M]').astype(int) % 12) + 1,
            d=(dates - dates.astype('datetime64[M]').astype('datetime64[D]')
               ).astype(int) + 1
        )

    return time_resolution, floatyears


@entity_task(log, writes=['mb_calib'])
def mb_calibration_from_scalar_mb(gdir, *,
                                  settings_filesuffix='',
                                  observations_filesuffix='',
                                  overwrite_observations=False,
                                  ref_mb=None,
                                  ref_mb_unit='kg m-2 yr-1',
                                  ref_mb_err=None,
                                  ref_mb_period=None,
                                  ref_mb_years=None,
                                  write_to_gdir=True,
                                  overwrite_gdir=False,
                                  use_2d_mb=False,
                                  calibrate_param1='melt_f',
                                  calibrate_param2=None,
                                  calibrate_param3=None,
                                  melt_f=None,
                                  melt_f_min=None,
                                  melt_f_max=None,
                                  prcp_fac=None,
                                  prcp_fac_min=None,
                                  prcp_fac_max=None,
                                  temp_bias=None,
                                  temp_bias_min=None,
                                  temp_bias_max=None,
                                  mb_model_class=MonthlyTIModel,
                                  return_mb_model=False,
                                  **kwargs: dict,
                                  ):
    """Determine the mass balance parameters from a scalar mass-balance value.

    This calibrates the mass balance parameters using reference MB data over a
    given period (annual average or cumulative in-situ SMB or geodetic MB).
    This flexible calibration allows to calibrate three parameters one after
    another. The first parameter is varied between two chosen values (a range)
    until the ref MB value is matched. If this fails, the second parameter
    can be changed, etc.

    This can be used for example to apply the "three-step calibration"
    introduced by Huss & Hock 2015, but you can choose any order of
    calibration.

    This task can be called by other, "higher level" tasks, for example
    :py:func:`oggm.core.massbalance.mb_calibration_from_geodetic_mb` or
    :py:func:`oggm.core.massbalance.mb_calibration_from_wgms_mb`.

    Note that this does not compute the apparent mass balance at
    the same time - users need to run `apparent_mb_from_any_mb after`
    calibration.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory to calibrate
    settings_filesuffix: str
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments. Code-wise the settings_filesuffix
        is set in the @entity-task decorater.
    observations_filesuffix: str
        You can provide a filesuffix for the mb observations to use. If you
        provide ref_mb, ref_mb_err, ref_mb_period and/or ref_mb_years, then this
        values will be stored in the observations file, if ref_mb is not already
        present. If you want to force to use the provided values and override
        the current ones, set overwrite_observations to True. Code-wise the
        observations_filesuffix is set in the @entity-task decorater.
    overwrite_observations : bool
        If you want to overwrite already existing observation values in the
        provided observations file set this to True. Default is False.
    ref_mb : float, required
        The reference mass balance to match, either provided as an annual
        average (kg m-2 yr-1) or as a cumulative value (kg m-2) over the
        provided ref_mb_period. The correct unit must be set in ref_mb_unit.
        To use available observations, see
        :py:func:`oggm.core.massbalance.mb_calibration_from_geodetic_mb` or
        :py:func:`oggm.core.massbalance.mb_calibration_from_wgms_mb`.
    ref_mb_unit : str, optional
        The unit of ref_mb`. Options are:
        - 'kg m-2 yr-1': annual average MB over a full-year ref_mb_period.
        - 'kg m-2': cumulative MB over any ref_mb_period.
    ref_mb_err : float, optional
        currently only used for logging - it is not used in the calibration.
    ref_mb_period : str, optional
        date format - for example '2000-01-01_2010-01-01'. If this is not
        set, ref_mb_years needs to be set.
    ref_mb_years : tuple of length 2 (range) or list of years.
        convenience kwarg to override ref_mb_period. If a tuple of length 2 is
        given, all years between this range (excluding the last one) are used.
        If a list  of years is given, all these will be used (useful for
        data with gaps)
    write_to_gdir : bool
        whether to write the results of the calibration to the glacier
        directory. If True (the default), this will be saved as `mb_calib.json`
        and be used by the MassBalanceModel class as parameters in subsequent
        tasks.
    overwrite_gdir : bool
        if mass balance parameters exists, this task won't overwrite it per
        default. Set this to True to enforce overwriting (i.e. with consequences
        for the future workflow).
    use_2d_mb : bool
        Set to True if the mass balance calibration has to be done of the 2D mask
        of the glacier (for fully distributed runs only).
    mb_model_class : MassBalanceModel, default ``MonthlyTIModel``
        the MassBalanceModel to use for the calibration. Needs to use the
        same parameters as MonthlyTIModel (the default): melt_f,
        temp_bias, prcp_fac.
    calibrate_param1 : str
        in the three-step calibration, the name of the first parameter
        to calibrate (one of 'melt_f', 'temp_bias', 'prcp_fac').
    calibrate_param2 : str
        in the three-step calibration, the name of the second parameter
        to calibrate (one of 'melt_f', 'temp_bias', 'prcp_fac'). If not
        set and the algorithm cannot match observations, it will raise an
        error.
    calibrate_param3 : str
        in the three-step calibration, the name of the third parameter
        to calibrate (one of 'melt_f', 'temp_bias', 'prcp_fac'). If not
        set and the algorithm cannot match observations, it will raise an
        error.
    melt_f: float
        the default value to use as melt factor (or the starting value when
        optimizing MB). Defaults to gdir.settings['melt_f'].
    melt_f_min: float
        the minimum accepted value for the melt factor during optimisation.
        Defaults to gdir.settings['melt_f_min'].
    melt_f_max: float
        the maximum accepted value for the melt factor during optimisation.
        Defaults to gdir.settings['melt_f_max'].
    prcp_fac: float
        the default value to use as precipitation scaling factor
        (or the starting value when optimizing MB). Defaults to the method
        chosen in `params.cfg` (winter prcp or global factor).
    prcp_fac_min: float
        the minimum accepted value for the precipitation scaling factor during
        optimisation. Defaults to gdir.settings['prcp_fac_min'].
    prcp_fac_max: float
        the maximum accepted value for the precipitation scaling factor during
        optimisation. Defaults to gdir.settings['prcp_fac_max'].
    temp_bias: float
        the default value to use as temperature bias (or the starting value when
        optimizing MB). Defaults to 0.
    temp_bias_min: float
        the minimum accepted value for the temperature bias during optimisation.
        Defaults to gdir.settings['temp_bias_min'].
    temp_bias_max: float
        the maximum accepted value for the temperature bias during optimisation.
        Defaults to gdir.settings['temp_bias_max'].
    return_mb_model: bool
        if the finally calibrated mb_model should be returned. Useful for
        testing mb_models with a memory (e.g. SfcTypeTIModel). Default is False.
    kwargs: dict
        kwargs to pass to the mb_model_class instance
    """

    # Param constraints
    if melt_f_min is None:
        melt_f_min = gdir.settings['melt_f_min']
    if melt_f_max is None:
        melt_f_max = gdir.settings['melt_f_max']
    if prcp_fac_min is None:
        prcp_fac_min = gdir.settings['prcp_fac_min']
    if prcp_fac_max is None:
        prcp_fac_max = gdir.settings['prcp_fac_max']
    if temp_bias_min is None:
        temp_bias_min = gdir.settings['temp_bias_min']
    if temp_bias_max is None:
        temp_bias_max = gdir.settings['temp_bias_max']
    if ref_mb_years is not None and ref_mb_period is not None:
        raise InvalidParamsError('Cannot set `ref_mb_years` and `ref_mb_period` '
                                 'at the same time.')

    geom = _calibration_geometry(gdir, mb_model_class, use_2d_mb)

    # handle which ref mb to use (provided or in observations file)
    ref_mb_provided = {}
    if ref_mb is not None:
        ref_mb_provided['value'] = ref_mb
    if ref_mb_unit is not None:
        ref_mb_provided['unit'] = ref_mb_unit
    if ref_mb_err is not None:
        ref_mb_provided['err'] = ref_mb_err
    if ref_mb_period is not None:
        ref_mb_provided['period'] = ref_mb_period
    if ref_mb_years is not None:
        ref_mb_provided['years'] = ref_mb_years

    if 'ref_mb' in gdir.observations:
        ref_mb_in_file = gdir.observations['ref_mb']
    else:
        ref_mb_in_file = None

    # if nothing is provided raise an error, 'unit' has a default value
    if (set(ref_mb_provided.keys()) == {"unit"}) and (ref_mb_in_file is None):
        raise InvalidWorkflowError(
            'You have not provided an reference mass balance! Either add it to '
            'the observations file '
            f'({os.path.basename(gdir.observations.path)}), or pass it through '
            f'kwargs (ref_mb, ref_mb_err, ref_mb_period/ref_mb_years.')

    # here handle different cases of provided values for the ref mb
    if (ref_mb_in_file is None) or (ref_mb_in_file is not None and
                                    overwrite_observations):
        gdir.observations['ref_mb'] = ref_mb_provided
        ref_mb_use = ref_mb_provided
    elif ref_mb_in_file is not None and set(ref_mb_provided.keys()) == {"unit"}:
        # only provided in file, this is ok so continue
        ref_mb_use = ref_mb_in_file
    else:
        # if the provided is the same as the one stored in the file it is fine
        if ref_mb_in_file != ref_mb_provided:
            raise InvalidWorkflowError(
                'You provided a reference mass balance, but their is already '
                'one stored in the current observation file '
                f'({os.path.basename(gdir.observations.path)}). If you want to '
                'overwrite set overwrite_observations = True.')
        else:
            ref_mb_use = ref_mb_in_file

    # now we can extract the actual values we want to use
    ref_mb = ref_mb_use['value']
    if 'unit' in ref_mb_use:
        ref_mb_unit = ref_mb_use['unit']
    if 'err' in ref_mb_use:
        ref_mb_err = ref_mb_use['err']
    if 'period' in ref_mb_use:
        ref_mb_period = ref_mb_use['period']
    if 'years' in ref_mb_use:
        ref_mb_years = ref_mb_use['years']

    # Let's go
    # Climate period
    if ref_mb_years is not None:
        time_resolution = 'annual'
        if len(ref_mb_years) > 2:
            years = np.asarray(ref_mb_years)
            ref_mb_period = 'custom'
        else:
            years = np.arange(*ref_mb_years)
            ref_mb_period = f'{ref_mb_years[0]}-01-01_{ref_mb_years[1]}-01-01'
        gdir.observations['ref_mb']['period'] = ref_mb_period
    elif ref_mb_period is not None:
        time_resolution, years = _floatyears_from_ref_mb_period(ref_mb_period)
    else:
        raise InvalidParamsError('One of `ref_mb_years` or `ref_mb_period` '
                                 'is required for calibration.')

    # check that ref_mb_unit fits to time_resolution
    if time_resolution != 'annual' and ref_mb_unit == 'kg m-2 yr-1':
        raise InvalidParamsError(
            "When the reference mass balance period does not correspond to full "
            f"calendar years (your provided `ref_mb_period` is {ref_mb_period}), "
            "the mass balance must be provided in 'kg m-2' instead of"
            "'kg m-2 yr-1'. Please set the correct unit using the `ref_mb_unit` "
            "parameter and make sure `ref_mb` is provided correctly.")

    # Do we have a calving glacier?
    cmb = calving_mb(gdir)
    if cmb != 0:
        raise NotImplementedError('Calving with geodetic MB is not implemented '
                                  'yet, but it should actually work. Well keep '
                                  'you posted!')

    # Ok, regardless on how we want to calibrate, we start with defaults
    if melt_f is None:
        melt_f = gdir.settings['melt_f']

    if prcp_fac is None:
        if gdir.settings['prcp_fac'] is None:
            prcp_fac = decide_winter_precip_factor(gdir)
        else:
            prcp_fac = gdir.settings['prcp_fac']

    if temp_bias is None:
        try:
            # see if a default temp bias is available
            temp_bias = gdir.settings['temp_bias']
        except KeyError:
            # if no default available set to 0
            temp_bias = 0

    # Create the MB model we will calibrate
    fls = geom.get('fls')
    if fls is not None and len(fls) > 1:
        # one mb model instance per flowline, needed for mb_model_class
        # models that need to know the flowline length at initialisation
        # (e.g. SfcTypeTIModel) whenever the glacier has more than one
        # flowline
        mb_mod = MultipleFlowlineMassBalance(
            gdir=gdir,
            fls=fls,
            mb_model_class=mb_model_class,
            melt_f=melt_f,
            temp_bias=temp_bias,
            prcp_fac=prcp_fac,
            check_calib_params=False,
            settings_filesuffix=settings_filesuffix,
            **kwargs
        )
    else:
        mb_mod = mb_model_class(
            gdir=gdir,
            melt_f=melt_f,
            temp_bias=temp_bias,
            prcp_fac=prcp_fac,
            check_calib_params=False,
            settings_filesuffix=settings_filesuffix,
            **kwargs
        )

    # Check that the years are available
    for y in years:
        if not mb_mod.is_year_valid(y):
            raise ValueError(f'year {y} out of the valid time bounds: '
                             f'[{mb_mod.ys_float}, {mb_mod.ye_float}]')

    if calibrate_param1 == 'melt_f':
        min_range, max_range = melt_f_min, melt_f_max
    elif calibrate_param1 == 'prcp_fac':
        min_range, max_range = prcp_fac_min, prcp_fac_max
    elif calibrate_param1 == 'temp_bias':
        min_range, max_range = temp_bias_min, temp_bias_max
    else:
        raise InvalidParamsError("calibrate_param1 must be one of "
                                 "['melt_f', 'prcp_fac', 'temp_bias']")

    def to_minimize(x, model_attr):
        # Set the new attr value
        setattr(mb_mod, model_attr, x)
        out = mb_mod.get_specific_mb(**geom, year=years,
                                     time_resolution=time_resolution)

        if ref_mb_unit == 'kg m-2 yr-1':
            out = out.mean()
        elif ref_mb_unit == 'kg m-2':
            out = out.sum()
        else:
            raise NotImplementedError(
                f"ref_mb_unit '{ref_mb_unit}' not implemented. Options are "
                f"'kg m-2 yr-1' or 'kg m-2'.")

        return np.mean(out - ref_mb)

    try:
        optim_param1 = optimize.brentq(to_minimize,
                                       min_range, max_range,
                                       args=(calibrate_param1,)
                                       )
    except ValueError:
        if not calibrate_param2:
            raise RuntimeError(f'{gdir.rgi_id}: ref mb not matched. '
                               f'Try to set calibrate_param2.')

        # Check which direction we need to go
        diff_1 = to_minimize(min_range, calibrate_param1)
        diff_2 = to_minimize(max_range, calibrate_param1)
        optim_param1 = min_range if abs(diff_1) < abs(diff_2) else max_range
        setattr(mb_mod, calibrate_param1, optim_param1)

        # Second step
        if calibrate_param2 == 'melt_f':
            min_range, max_range = melt_f_min, melt_f_max
        elif calibrate_param2 == 'prcp_fac':
            min_range, max_range = prcp_fac_min, prcp_fac_max
        elif calibrate_param2 == 'temp_bias':
            min_range, max_range = temp_bias_min, temp_bias_max
        else:
            raise InvalidParamsError("calibrate_param2 must be one of "
                                     "['melt_f', 'prcp_fac', 'temp_bias']")
        try:
            optim_param2 = optimize.brentq(to_minimize,
                                           min_range, max_range,
                                           args=(calibrate_param2,)
                                           )
        except ValueError:
            # Third step
            if not calibrate_param3:
                raise RuntimeError(f'{gdir.rgi_id}: ref mb not matched. '
                                   f'Try to set calibrate_param3.')

            # Check which direction we need to go
            diff_1 = to_minimize(min_range, calibrate_param2)
            diff_2 = to_minimize(max_range, calibrate_param2)
            optim_param2 = min_range if abs(diff_1) < abs(diff_2) else max_range
            setattr(mb_mod, calibrate_param2, optim_param2)

            # Third step
            if calibrate_param3 == 'melt_f':
                min_range, max_range = melt_f_min, melt_f_max
            elif calibrate_param3 == 'prcp_fac':
                min_range, max_range = prcp_fac_min, prcp_fac_max
            elif calibrate_param3 == 'temp_bias':
                min_range, max_range = temp_bias_min, temp_bias_max
            else:
                raise InvalidParamsError("calibrate_param3 must be one of "
                                         "['melt_f', 'prcp_fac', 'temp_bias']")
            try:
                optim_param3 = optimize.brentq(to_minimize,
                                               min_range, max_range,
                                               args=(calibrate_param3,)
                                               )
            except ValueError:
                raise RuntimeError(f'{gdir.rgi_id}: we tried very hard but we '
                                   f'could not find a combination of '
                                   f'parameters that works for this ref mb.')

            if calibrate_param3 == 'melt_f':
                melt_f = optim_param3
            elif calibrate_param3 == 'prcp_fac':
                prcp_fac = optim_param3
            elif calibrate_param3 == 'temp_bias':
                temp_bias = optim_param3

        if calibrate_param2 == 'melt_f':
            melt_f = optim_param2
        elif calibrate_param2 == 'prcp_fac':
            prcp_fac = optim_param2
        elif calibrate_param2 == 'temp_bias':
            temp_bias = optim_param2

    if calibrate_param1 == 'melt_f':
        melt_f = optim_param1
    elif calibrate_param1 == 'prcp_fac':
        prcp_fac = optim_param1
    elif calibrate_param1 == 'temp_bias':
        temp_bias = optim_param1

    # Store parameters
    df = {}
    df['rgi_id'] = gdir.rgi_id
    df['bias'] = 0
    df['melt_f'] = melt_f
    df['prcp_fac'] = prcp_fac
    df['temp_bias'] = temp_bias
    # What did we try to match?
    df['reference_mb'] = ref_mb
    df['reference_mb_err'] = ref_mb_err
    df['reference_period'] = ref_mb_period

    # Add the climate related params to the GlacierDir to make sure
    # other tools cannot fool around without re-calibration
    df['mb_global_params'] = _mb_global_params_from_model(mb_mod)
    df['baseline_climate_source'] = gdir.get_climate_info(
        filename=mb_mod.filename, input_filesuffix=mb_mod.input_filesuffix
    )['baseline_climate_source']

    # Write
    if write_to_gdir:
        if any(key in gdir.get_stored_settings(filesuffix=settings_filesuffix)
               for key in ['melt_f', 'prcp_fac', 'temp_bias']) and not overwrite_gdir:
            raise InvalidWorkflowError('Their are already mass balance parameters '
                                       'stored in the settings file. Set '
                                       '`overwrite_gdir` to True if you want to '
                                       'overwrite a previous calibration.')
        keys = ['rgi_id', 'bias', 'melt_f', 'prcp_fac', 'temp_bias',
                'reference_mb', 'reference_mb_err', 'reference_period',
                'mb_global_params', 'baseline_climate_source']
        gdir.settings.update({key: df[key] for key in keys})

    if return_mb_model:
        return df, mb_mod
    return df


@entity_task(log, writes=['mb_calib'])
def perturbate_mb_params(gdir, input_filesuffix='', perturbation=None,
                         reset_default=False, output_filesuffix=''):
    """Replaces pre-calibrated MB params with perturbed ones for this glacier.

    It simply replaces the existing `mb_calib.json` file with an
    updated one with perturbed parameters. The original ones
    are stored in the file for re-use after perturbation.

    Users can change the following 4 parameters:
        - **melt_f': unit [kg m-2 day-1 K-1], the melt factor.
        - **prcp_fac': unit [-], the precipitation factor.
        - **temp_bias': unit [K], the temperature correction applied to the timeseries.
        - **bias': unit [mm we yr-1], *subtracted* from the computed MB. Rarely used.

    All parameter perturbations are additive, i.e. the value
    provided by the user is added to the *precalibrated* value.
    For example, `temp_bias=1` means that the temp_bias used by the
    model will be the precalibrated one, plus 1 Kelvin.

    The only exception is prpc_fac, which is multiplicative.
    For example prcp_fac=1 will leave the precalibrated prcp_fac unchanged,
    while 2 will double it.

    Parameters
    ----------
    gdir : GlacierDirectory
        The glacier directory.
    perturbation : dict
        The parameters to change and the associated value (see doc above)
    reset_default : bool, default False
        Reset the parameters to their original value. This might be
        unnecessary if using the filesuffix mechanism.
    filesuffix : str, optional
        Write the modified parameters in a separate mb_calib.json file
        with the filesuffix appended. This can then be read by the
        MassBalanceModel for example instead of the default one.
        Note that it's always the default, precalibrated params
        file which is read to start with.
    """
    df = gdir.read_yml('settings', filesuffix=input_filesuffix)

    def _write(data):
        """Copy ``data`` (the content of the input file) to the output file."""
        # Keys which are not copied: the two which OGGM manages itself and,
        # when the input is settings.yml, the recorded build parameters.
        # The output file reads those from settings.yml (its parent), and a
        # copy would make them values set for the output file.
        skip = ['parent_filesuffix', ModelSettings.first_read_key]
        if input_filesuffix == '':
            skip += list(cfg.BUILD_PARAMS)
        to_copy = {k: v for k, v in data.items() if k not in skip}

        # When both files have a suffix, the output file gets the same
        # parent as the input file, so that the keys which are not copied
        # have the same values for both.
        parent = None
        if '' not in [input_filesuffix, output_filesuffix]:
            parent = data.get('parent_filesuffix')
            if parent in ['cfg.PARAMS', output_filesuffix]:
                parent = None

        # `update` adds the keys to the existing file under the file lock
        # (instead of replacing the file), so that keys written by another
        # process in the meantime are kept.
        ModelSettings(gdir, filesuffix=output_filesuffix,
                      parent_filesuffix=parent,
                      reset_parent_filesuffix=True).update(to_copy)

    # Save original params if not there
    if 'bias_orig' not in df:
        for k in ['bias', 'melt_f', 'prcp_fac', 'temp_bias']:
            df[k + '_orig'] = df[k]

    if reset_default:
        for k in ['bias', 'melt_f', 'prcp_fac', 'temp_bias']:
            df[k] = df[k + '_orig']
        _write(df)
        return df

    for k, v in perturbation.items():
        if k == 'prcp_fac':
            df[k] = df[k + '_orig'] * v
        elif k in ['bias', 'melt_f', 'temp_bias']:
            df[k] = df[k + '_orig'] + v
        else:
            raise InvalidParamsError(f'Perturbation not valid: {k}')

    _write(df)
    return df


def _check_terminus_mass_flux(gdir, fls):
    # Check that we have done this correctly
    rho = gdir.settings['ice_density']
    cmb = calving_mb(gdir)

    # This variable is in "sensible" units normalized by width
    flux = fls[-1].flux_out
    aflux = flux * (gdir.grid.dx ** 2) / rho * 1e-9  # km3 ice per year

    # If not marine and a bit far from zero, warning
    if cmb == 0 and not np.allclose(flux, 0, atol=0.01):
        log.info('(%s) flux should be zero, but is: '
                 '%.4f km3 ice yr-1', gdir.rgi_id, aflux)

    # If not marine and quite far from zero, error
    if cmb == 0 and not np.allclose(flux, 0, atol=1):
        msg = ('({}) flux should be zero, but is: {:.4f} km3 ice yr-1'
               .format(gdir.rgi_id, aflux))
        raise MassBalanceCalibrationError(msg)


@entity_task(log, writes=['inversion_flowlines', 'linear_mb_params'])
def apparent_mb_from_linear_mb(gdir, settings_filesuffix:str='',
                               mb_gradient=3., ela_h=None):
    """Compute apparent mb from a linear mass balance assumption (for testing).

    This is for testing currently, but could be used as alternative method
    for the inversion quite easily.

    Parameters
    ----------
    gdir : GlacierDirectory
        The glacier directory to process.
    settings_filesuffix : str, optional
        You can use a different set of settings by providing a
        filesuffix. This is useful for sensitivity experiments.
        If not given, ``settings_filesuffix`` is set by the
        ``@entity-task`` decorator.
    """

    # Do we have a calving glacier?
    cmb = calving_mb(gdir)
    is_calving = cmb != 0.

    # Get the height and widths along the fls
    h, w = gdir.get_inversion_flowline_hw()

    # Now find the ELA till the integrated mb is zero
    from oggm.core.massbalance import LinearMassBalance

    def to_minimize(ela_h):
        mbmod = LinearMassBalance(ela_h, grad=mb_gradient)
        smb = mbmod.get_specific_mb(heights=h, widths=w)
        return smb - cmb

    if ela_h is None:
        ela_h = optimize.brentq(to_minimize, -1e5, 1e5)

    # For each flowline compute the apparent MB
    rho = gdir.settings['ice_density']
    fls = gdir.read_store('inversion_flowlines')
    # Reset flux
    for fl in fls:
        fl.flux = np.zeros(len(fl.surface_h))
    # Flowlines in order to be sure
    mbmod = LinearMassBalance(ela_h, grad=mb_gradient)
    for fl in fls:
        mbz = mbmod.get_annual_mb(fl.surface_h) * cfg.SEC_IN_YEAR * rho
        fl.set_apparent_mb(mbz, is_calving=is_calving)

    # Check and write
    _check_terminus_mass_flux(gdir, fls)
    gdir.write_store(fls, 'inversion_flowlines')
    gdir.write_store({'ela_h': ela_h, 'grad': mb_gradient},
                     'linear_mb_params')
    # no snow/firn layer with this mb (see apparent_mb_from_any_mb)
    gdir.settings['inversion_firn_volume_m3'] = 0.


@entity_task(log, writes=['inversion_flowlines'])
def apparent_mb_from_any_mb(gdir, settings_filesuffix='',
                            input_filesuffix='',
                            output_filesuffix=None,
                            mb_model=None,
                            mb_model_class=None,
                            mb_years=None,
                            include_mb_model_heights=True,
                            ):
    """Compute apparent mb from an arbitrary mass balance profile.

    This searches for a mass balance residual to add to the mass balance
    profile so that the average specific MB is zero.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        The glacier directory to process.
    settings_filesuffix : str, optional
        You can use a different set of settings by providing a
        filesuffix. This is useful for sensitivity experiments.
        If not given, ``settings_filesuffix`` is set by the
        ``@entity-task`` decorator.
    input_filesuffix: str
        the filesuffix of the inversion flowlines which should be used (useful
        for conducting multiple experiments in the same gdir). By default we use
        '', to start the workflow after geometrically constructing the inversion
        flowlines.
    output_filesuffix: str
        the filesuffix of the final inversion flowlines which are saved back
        into the gdir (useful for conducting multiple experiments in the same
        gdir)
    mb_model : :py:class:`oggm.core.massbalance.MassBalanceModel`
        the mass balance model to use - if None, will use the
        one given by mb_model_class.
    mb_model_class : MassBalanceModel, default ``MonthlyTIModel``
        The MassBalanceModel class to use.
    mb_years : array_like or tuple, default None
        The array of years over which you want to average the mass
        balance. This argument has little effect on the final result,
        but it should be a period long enough to have a representative
        mass balance gradient.
        If an array of length 2 is given, the method uses all years
        between this range, excluding the last one.
        If None, the method will use all the years from the reference
        geodetic mass balance period ``gdir.settings['geodetic_mb_period']``.
    include_mb_model_heights : bool, default True
        If True we add the snow/firn height of the current mb_model (if
        available) to include this in the elevation feedback of the mb
        calculation.

    Notes
    -----
    For mass balance models with a snow/firn bucket system (e.g.
    ``SfcTypeTIModel``), the volume of the snow and firn layer at the RGI
    date (computed on the inversion flowlines) is stored in the settings as
    ``inversion_firn_volume_m3`` (zero for all other models). The volume
    calibration of the inversion uses it to match ice + firn to the
    reference volume.
    """

    if input_filesuffix is None:
        input_filesuffix = settings_filesuffix

    if output_filesuffix is None:
        output_filesuffix = settings_filesuffix

    if mb_model_class is None:
        mb_model_class = MonthlyTIModel

    # Do we have a calving glacier?
    cmb = calving_mb(gdir)
    is_calving = cmb != 0

    # For each flowline compute the apparent MB
    fls = gdir.read_store('inversion_flowlines', filesuffix=input_filesuffix)

    if mb_model is None:
        mb_model = MultipleFlowlineMassBalance(
            gdir, settings_filesuffix=settings_filesuffix,
            fls=fls, mb_model_class=mb_model_class,
        )

    if mb_years is None:
        mb_years = gdir.settings['geodetic_mb_period']
        y0, y1 = mb_years.split('_')
        y0 = int(y0.split('-')[0])
        y1 = int(y1.split('-')[0])
        mb_years = np.arange(y0, y1, 1)

    if len(mb_years) == 2:
        # Range
        mb_years = np.arange(*mb_years, 1)

    # Models with a snow/firn bucket system (e.g. SfcTypeTIModel) carry a
    # firn volume on top of the ice. We store an estimate of it at the
    # default reference year of the inversion volume (rgi_date + 1, i.e.
    # the state after computing the year rgi_date), so that the inversion
    # can calibrate ice + firn to the reference volume. If the RGI date is
    # outside the mb period, we use the closest year.
    firn_yr = mb_years[np.argmin(np.abs(np.asarray(mb_years) - gdir.rgi_date))]
    firn_volume_m3 = 0.

    # Unchanged SMB
    rho = gdir.settings['ice_density']
    mb_on_fl = []
    spec_mb = []
    area_smb = []
    for fl_id, fl in enumerate(fls):
        widths = fl.widths
        try:
            # For rect and parabola don't compute spec mb
            widths = np.where(fl.thick > 0, widths, 0)
        except AttributeError:
            pass
        if isinstance(mb_model, MultipleFlowlineMassBalance):
            fl_mb_model = mb_model.flowline_mb_models[fl_id]
        else:
            fl_mb_model = mb_model
        mbz = 0
        smb = 0
        for yr in mb_years:
            # some models have a climatic and ice mb (e.g. SfcTIModel), for
            # inversion we use climatic; if not available it is ignored;
            # Similarly some models include a bucket height, and we can add this
            # height on top to the ice surface height
            amb = mb_model.get_annual_mb(fl.surface_h, fls=fls, fl_id=fl_id, year=yr,
                                         climatic_mb_or_ice_mb='climatic_mb',
                                         include_mb_model_heights=include_mb_model_heights
                                         )
            if yr == firn_yr and hasattr(fl_mb_model, 'columns_thickness_m'):
                firn_volume_m3 += np.sum(fl_mb_model.columns_thickness_m *
                                         np.where(widths > 0, fl.bin_area_m2, 0))
            amb *= mb_model.sec_in_year(year=yr) * rho
            mbz += amb
            smb += weighted_average_1d(amb, widths)
        mb_on_fl.append(mbz / len(mb_years))
        spec_mb.append(smb / len(mb_years))
        area_smb.append(np.sum(widths))

    if len(mb_on_fl) == 1:
        o_smb = spec_mb[0]
    else:
        o_smb = weighted_average_1d(spec_mb, area_smb)

    def to_minimize(residual_to_opt):
        return o_smb + residual_to_opt - cmb

    residual = optimize.brentq(to_minimize, -1e5, 1e5)

    # Reset flux
    for fl in fls:
        fl.reset_flux()

    # Flowlines in order to be sure
    for fl_id, (fl, mbz) in enumerate(zip(fls, mb_on_fl)):
        fl.set_apparent_mb(mbz + residual, is_calving=is_calving)
        if fl_id < len(fls) and fl.flux_out < -1e3:
            log.warning('({}) a tributary has a strongly negative flux. '
                        'Inversion works but is physically quite '
                        'questionable.'.format(gdir.rgi_id))

    # Check and write
    _check_terminus_mass_flux(gdir, fls)
    gdir.settings.update({
        'apparent_mb_from_any_mb_residual': residual,
        'inversion_firn_volume_m3': float(firn_volume_m3)})

    # this is only for backwards compatibility
    if settings_filesuffix == '':
        gdir.add_to_diagnostics('apparent_mb_from_any_mb_residual', residual)
        gdir.add_to_diagnostics('inversion_firn_volume_m3',
                                float(firn_volume_m3))

    gdir.write_store(fls, 'inversion_flowlines', filesuffix=output_filesuffix)


def _mb_profiles_filepath(gdir, filename='climate_historical',
                          input_filesuffix='_daily'):
    """Path of the mass balance profiles of a climate file.

    Each climate file has its own profiles file, named after it: e.g.
    ``mb_profiles_climate_historical_daily.nc``.
    """
    return gdir.get_filepath('mb_profiles',
                             filesuffix=f'_{filename}{input_filesuffix}')


def _climate_file_stamp(fpath):
    """Size (bytes) and modification time (s) of a climate file.

    Stored in the mass balance profiles, to recognize later if the climate
    file they were computed from is still the same.
    """
    st = os.stat(fpath)
    return st.st_size, st.st_mtime


def _mb_profiles_fit_climate_file(attrs, fpath):
    """If mass balance profiles were computed from this climate file.

    Parameters
    ----------
    attrs : dict
        the attributes of the profiles (``MBProfiles.attrs``).
    fpath : str
        the path to the climate file.

    Returns
    -------
    True if the climate file has the size and the modification time it had
    when the profiles were computed. The time has to agree within two
    seconds only: copies and archives do not always keep it exactly.
    """
    try:
        size, mtime = _climate_file_stamp(fpath)
        return (int(attrs['climate_file_size']) == size and
                abs(float(attrs['climate_file_mtime']) - mtime) <= 2)
    except (OSError, KeyError):
        # no climate file, or no information about it
        return False


@entity_task(log, writes=['mb_profiles'])
def process_mb_profiles(gdir, settings_filesuffix='',
                        filename='climate_historical',
                        input_filesuffix='_daily', temp_melt=0.,
                        use_leap_years=True, check_climate_data=True):
    """Computes the mass balance profiles of a daily climate file.

    The profiles (:py:class:`oggm.core.massbalance.MBProfiles`) contain the
    monthly and annual sums of the daily climate needed by the
    :py:class:`oggm.core.massbalance.DailyTIModel`, so that monthly and annual
    mass balance can be computed without going through all the days. They
    are written to the glacier directory, in a file named after the climate
    file (e.g. ``mb_profiles_climate_historical_daily.nc``).

    The profiles depend on the temperature thresholds ``temp_melt`` (given
    here), ``temp_all_solid`` and ``temp_all_liq`` (from the settings), and
    on the climate file. If one of them changes, run this task again.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory to process
    settings_filesuffix : str
        You can use a different set of settings by providing a filesuffix.
        This is useful for sensitivity experiments. Code-wise the
        settings_filesuffix is set in the @entity-task decorater.
    filename : str, default 'climate_historical'
        the BASENAME of the daily climate file.
    input_filesuffix : str, default '_daily'
        the filesuffix of the daily climate file.
    temp_melt : float, default 0.0
        the threshold for the air temperature above which melt is assumed to
        occur (the default is the one of the ``DailyTIModel``).
    use_leap_years : bool, default True
        if the calendar of the climate file uses leap years (the default is
        the one of the ``DailyTIModel``). Only used to check the climate
        data.
    check_climate_data : bool, default True
        if True, check that the climate file covers full calendar years
        (01.01. - 31.12.) without missing days. If False, the profiles of
        the first and last year (or month) only contain the days which are
        in the file.
    """
    fpath = gdir.get_filepath(filename, filesuffix=input_filesuffix)
    if not os.path.exists(fpath):
        raise InvalidWorkflowError(f'The climate file {fpath} does not '
                                   'exist: the mass balance profiles cannot '
                                   'be computed.')
    size, mtime = _climate_file_stamp(fpath)
    with ncDataset(fpath, mode='r') as nc:
        years, months, days = decode_time_axis(nc.variables['time'])
        # missing values must not be used as numbers
        temp = np.ma.filled(nc.variables['temp'][:].astype(np.float64), np.nan)
        prcp = np.ma.filled(nc.variables['prcp'][:].astype(np.float64), np.nan)
        ref_hgt = nc.ref_hgt
        climate_source = nc.climate_source
    if check_climate_data:
        _check_for_full_daily_years(years, months, days,
                                    use_leap_years=use_leap_years)

    profiles = MBProfiles(temp, prcp, years, months,
                          temp_melt=temp_melt,
                          temp_all_solid=gdir.settings['temp_all_solid'],
                          temp_all_liq=gdir.settings['temp_all_liq'])
    attrs = {
        'description': 'Monthly and annual profiles of the daily climate, '
                       'for the DailyTIModel',
        'oggm_version': __version__,
        'climate_filename': filename,
        'climate_input_filesuffix': input_filesuffix,
        'climate_source': climate_source,
        'climate_file_size': np.int64(size),
        'climate_file_mtime': np.float64(mtime),
        'ref_hgt': ref_hgt,
        # netCDF has no boolean attributes
        'use_leap_years': int(use_leap_years),
    }
    fp = _mb_profiles_filepath(gdir, filename=filename,
                               input_filesuffix=input_filesuffix)
    profiles.to_netcdf(fp, attrs=attrs)


@entity_task(log)
def fixed_geometry_mass_balance(gdir, settings_filesuffix='',
                                ys=None, ye=None, years=None,
                                monthly_step=False,
                                use_inversion_flowlines=True,
                                climate_filename='climate_historical',
                                climate_input_filesuffix='',
                                temperature_bias=None,
                                precipitation_factor=None,
                                mb_model_class=None):
    """Computes the mass balance with climate input from e.g. CRU or a GCM.

    Parameters
    ----------
    gdir : GlacierDirectory
        The glacier directory to process.
    settings_filesuffix : str, optional
        You can use a different set of settings by providing a filesuffix. This
        is useful for sensitivity experiments. Code-wise the settings_filesuffix
        is set in the @entity-task decorator.
    ys : int, optional
        Start year of the model run (default: from the climate file).
        date)
    ye : int, optional
        End year of the model run (default: from the climate file).
    years : array_like[int], optional
        Override ``ys`` and ``ye`` with the years of your choice.
    monthly_step : bool, default False
        Store the diagnostic data at a monthly time resolution.
        If False, stores it at an annual resolution.
    use_inversion_flowlines : bool, default True
        Use the inversion flowlines instead of the model flowlines.
    climate_filename : str, default 'climate_historical'
        Name of the climate file, e.g. 'climate_historical', 'gcm_data'.
    climate_input_filesuffix: str, optional
        Filesuffix for the input climate file.
    temperature_bias : float, optional
        Add a bias to the temperature timeseries.
    precipitation_factor: float, optional
        Multiplicative factor applied to the precipitation time series.
        If None, uses the precipitation factor from the calibration in
        ``gdir.settings['prcp_fac']``.
    mb_model_class : MassBalanceModel, defaults to ``MonthlyTIModel``
        The MassBalanceModel class to use.
    """

    if monthly_step:
        raise NotImplementedError('monthly_step not implemented yet')

    if mb_model_class is None:
        mb_model_class = MonthlyTIModel

    mbmod = MultipleFlowlineMassBalance(
        gdir=gdir,
        mb_model_class=mb_model_class,
        filename=climate_filename,
        use_inversion_flowlines=use_inversion_flowlines,
        input_filesuffix=climate_input_filesuffix,
        settings_filesuffix=settings_filesuffix,
    )

    if temperature_bias is not None:
        mbmod.temp_bias = temperature_bias
    if precipitation_factor is not None:
        mbmod.prcp_fac = precipitation_factor

    if years is None:
        if ys is None:
            ys = mbmod.flowline_mb_models[0].ys
            if ys is None:
                if isinstance(mbmod.flowline_mb_models[0], SfcTypeTIModel):
                    # for SfcTypeTIModel we need go one layer deeper
                    sfc_mbod = mbmod.flowline_mb_models[0]
                    ys = sfc_mbod.mbmod.ys + sfc_mbod.spinup_years
        if ye is None:
            ye = mbmod.flowline_mb_models[0].ye
        years = np.arange(ys, ye + 1)

    odf = pd.Series(data=mbmod.get_specific_mb(year=years), index=years)
    return odf


@entity_task(log)
def compute_ela(gdir, settings_filesuffix: str='',
                ys=None, ye=None, years=None, climate_filename='climate_historical',
                temperature_bias=None, precipitation_factor=None, climate_input_filesuffix='',
                mb_model_class=MonthlyTIModel):

    """Computes the ELA of a glacier for specific years and climate.

    Parameters
    ----------
    gdir : GlacierDirectory
        The glacier directory to process
    settings_filesuffix : str, optional
        You can use a different set of settings by providing a
        filesuffix. This is useful for sensitivity experiments.
        If not given, ``settings_filesuffix`` is set by the
        ``@entity-task`` decorator.
    ys : int, optional
        Start year.
    ye : int, optional
        End year.
    years : array_like[int], optional
        Override ``ys`` and ``ye`` with the years of your choice.
    climate_filename : str, default 'climate_historical'
        Name of the climate file, e.g. 'climate_historical', 'gcm_data'.
    climate_input_filesuffix: str, optional
        Filesuffix for the input climate file.
    temperature_bias : float, optional
        Add a bias to the temperature timeseries.
    precipitation_factor: float, optional
        Multiplicative factor applied to the precipitation time series.
        If None, uses the precipitation factor from the calibration in
        ``gdir.settings['prcp_fac']``.
    mb_model_class : MassBalanceModel, default ``MonthlyTIModel``
        The MassBalanceModel class to use.
    """

    mbmod = mb_model_class(
        gdir=gdir,
        settings_filesuffix=settings_filesuffix,
        filename=climate_filename,
        input_filesuffix=climate_input_filesuffix,
    )

    if temperature_bias is not None:
        mbmod.temp_bias = temperature_bias
    if precipitation_factor is not None:
        mbmod.prcp_fac = precipitation_factor

    mbmod.valid_bounds = [-10000, 20000]

    if years is None:
        years = np.arange(ys, ye+1)

    ela = []
    for yr in years:
        ela.append(mbmod.get_ela(year=yr))

    odf = pd.Series(data=ela, index=years)
    return odf
