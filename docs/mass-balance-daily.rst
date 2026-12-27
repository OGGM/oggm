.. currentmodule:: oggm

Daily temperature index model and mass balance profiles
=======================================================

The :py:class:`~oggm.core.massbalance.DailyTIModel` is the daily version of
the :doc:`mass-balance-monthly`. It uses the same equation, with daily
temperature and precipitation: the mass balance :math:`B_d` of a day at
elevation :math:`z` is

.. math::

    B_d(z) = P_f \, P_d^{Solid}(z) - d_f \, max \left( T_d(z) - T_{Melt}, 0 \right)

and the mass balance of a month or a year is the sum over its days. The
default melt threshold :math:`T_{Melt}` of the daily model is 0°C (-1°C for
the monthly model). The model therefore needs its own calibration, and
usually its own settings file:

.. code-block:: python

    from oggm import tasks
    from oggm.core.massbalance import DailyTIModel

    # daily climate data, written to climate_historical_daily.nc
    tasks.process_gswp3_w5e5_data(gdir, daily=True)
    # a settings file for the daily model, and its calibration
    gdir.create_new_settings('_daily', parent_filesuffix='')
    tasks.mb_calibration_from_geodetic_mb(gdir, settings_filesuffix='_daily',
                                          observations_filesuffix='_daily',
                                          mb_model_class=DailyTIModel,
                                          overwrite_gdir=True)
    mb_model = DailyTIModel(gdir, settings_filesuffix='_daily')

.. _mb-profiles:

Mass balance profiles
---------------------

Most applications only need monthly or annual values of the daily model:
the calibration, and the dynamical runs, which update the mass balance once
per year or month. Going through all the days at each call makes this slow.
The model can use "mass balance profiles" instead, which are computed once
from the daily climate file.

The temperature at any height of the glacier is the temperature of the
climate file plus an offset :math:`\tau`, which is the same for all days:

.. math::

    T_d(z) = T_d + \tau, \qquad \tau = T_{bias} + \gamma \, (z - z_{ref})

with the temperature bias :math:`T_{bias}`, the temperature gradient
:math:`\gamma` and the reference height :math:`z_{ref}` of the climate
data. For one day, the temperature above the melt threshold and the solid
precipitation are piecewise linear functions of :math:`\tau`. Their sums
over a month or a year are therefore piecewise linear too, and can only
change their slope where one of the days does. The profiles
(:py:class:`~oggm.core.massbalance.MBProfiles`) contain the values of
these sums at these points, for each month and each year. The climate of a
month or year at any height is then a linear interpolation, with the same
result (up to round-off) as the computation with all the days. The
temperature bias is part of :math:`\tau`, and the precipitation factor and
the melt factor are applied afterwards: the profiles stay valid when these
parameters change, e.g. during a calibration.

The profiles are optional and **not used by default**. To use them:

1. compute them with the task :py:func:`tasks.process_mb_profiles`, after
   the daily climate data is processed. They are written to the glacier
   directory (``mb_profiles_climate_historical_daily.nc``).
2. create the model with ``use_mb_profiles=True``, or set
   ``cfg.PARAMS['use_mb_profiles']`` to ``True`` (for all glaciers, before
   the first model is created), or write it to the settings file of the
   model (for one glacier:
   ``gdir.create_new_settings('_daily', data={'use_mb_profiles': True})``).

.. code-block:: python

    tasks.process_mb_profiles(
        gdir,
        settings_filesuffix='_daily',  # default: ''
        filename='climate_historical',  # default, basename of the climate file
        input_filesuffix='_daily',  # default, filesuffix of the climate file
        temp_melt=0.,  # default, the melt threshold of the DailyTIModel
        use_leap_years=True,  # default, the calendar of the climate file
        check_climate_data=True,  # default, check for full calendar years
    )
    mb_model = DailyTIModel(gdir, settings_filesuffix='_daily',
                            use_mb_profiles=True)

Good to know:

- The profiles depend on the daily climate file and on the three
  temperature thresholds (``temp_melt``, ``temp_all_solid`` and
  ``temp_all_liq``), and on nothing else. The model raises an error if they
  are missing, or if they do not fit the climate file or the thresholds:
  run the task again in this case.
- With the profiles, the daily climate file is only read when daily values
  are requested (e.g. ``get_daily_mb``).
- The profiles need single values for the temperature bias and the
  precipitation factor. With 12 monthly values, the mass balance is
  computed from all the days.
- The other options of the temperature index models work with the profiles
  and give the same result as the computation with all the days. They are
  applied when the profiles are used, so the profiles do not have to be
  computed again when they change:

  - the temperature gradient (``temp_default_gradient``) is part of
    :math:`\tau`. With the monthly lapse rates
    (``temp_use_lapserates_clim``) the gradient is not the same for all days
    of a year: the monthly profiles are used with the lapse rate of each
    month, and an annual value is the sum of its 12 months (a bit slower
    than with a single gradient).
  - the precipitation gradient (``prcp_default_gradient``, with its
    reduction at the top of the glacier) is a factor which depends on the
    height only: the precipitation of the profiles is multiplied with it.
  - the :ref:`local factors <mb-local-factors>` of the flowlines multiply
    the solid precipitation and the melt at each grid point, as without
    profiles: for the calls which say which flowline the heights are for
    (``fls`` and ``fl_id``).
- Dynamical runs with and without profiles agree up to the round-off noise
  which the dynamical model amplifies, not bit for bit.

The series cache
----------------

Calibration and sampling routines often evaluate the mass balance of the
same geometry and period many times, changing only the parameters. With the
profiles, the ``DailyTIModel`` remembers the interpolated climate of its last calls of ``get_annual_mb_series`` and
``get_monthly_mb_series`` (which ``get_specific_mb`` uses for several time
steps). A call with the same heights, time steps and temperature bias only
applies ``melt_f`` and ``prcp_fac`` (and the precipitation gradient and
local factors, if used) again. Nothing has to be done to use
it, and the results do not depend on it. For your own routines, the rule
is to change the temperature bias in the outermost loop: each new value
needs a new interpolation. Two parameters control the cache:

- ``mb_series_cache_size`` (default 32): the number of calls a model
  remembers. Zero switches the cache off. Also a keyword of the model.
- ``mb_series_cache_max_mb`` (default 10): the memory in MB which all
  remembered calls of one model together may use. The oldest calls are
  forgotten first, and a series which alone is larger than the limit is not
  remembered at all (e.g. 2D heights for many months).

Both are read from ``gdir.settings`` or ``cfg.PARAMS`` when the model is
created.
