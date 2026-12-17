.. currentmodule:: oggm

Monthly temperature index model calibrated on geodetic MB data
==============================================================

As of OGGM v1.6, the simplest and standard mass balance model available
in OGGM is a monthly temperature index model that can be calibrated on
any mass balance product (the default is `Hugonnet et al., 2021`_,
see :ref:`shop-geod`).

.. _Hugonnet et al., 2021: https://www.nature.com/articles/s41586-021-03436-z

The monthly mass balance :math:`B_i` at elevation :math:`z` is computed as:

.. math::

    B_i(z) = P_i^{Solid}(z) - d_f \, max \left( T_i(z) - T_{Melt}, 0 \right)

where :math:`P_i^{Solid}` is the monthly solid precipitation, :math:`T_i`
the monthly temperature and :math:`T_{Melt}` is the monthly mean air
temperature above which ice melt is assumed to occur (-1°C per default).
Solid precipitation is computed out of the total precipitation. The fraction of
solid precipitation is based on the monthly mean temperature: all solid below
``temp_all_solid`` (default: 0°C) and all liquid above ``temp_all_liq``
(default: 2°C), linear change in between. Total precipitation is obtained from
the climate dataset, multiplied by a precipitation correction factor :math:`P_f`.
The parameter :math:`d_f` indicates the temperature sensitivity of the
glacier, and it needs to be calibrated. :math:`d_f` is called ``melt_f`` (melt factor) in the OGGM code.
The model needs to compute the temperature and precipitation at the altitude :math:`z` of the glacier
grid points. The default is to use a fixed lapse rate of
-6.5K km :math:`^{-1}` (``temp_default_gradient``) and no gradient for
precipitation.

Temperature lapse rate
~~~~~~~~~~~~~~~~~~~~~~

Optionally, the temperature can be computed with 12 monthly lapse rates
:math:`\gamma_m` instead of the fixed one (``temp_use_lapserates_clim``,
switched off by default):

.. math::

    T_i(z) = T_i^{clim} + \gamma_{m(i)} (z - z_{ref})

where :math:`m(i)` is the calendar month of :math:`T_i` and :math:`z_{ref}`
the reference height of the climate data. The same 12 values are used for
every year. They are stored in the glacier settings
(``temp_lapserates_clim``, January to December) by
:py:func:`tasks.process_lapserates_clim`, which takes them from a monthly
climatology of the ERA5 lapse rates (computed from the pressure levels,
1979-2018 average, 0.25° grid). As they don't depend on the climate data,
they can be used with any baseline climate (e.g. W5E5) and with the GCM
data. You can also set your own values in the settings.

.. note::

    Changing the temperature or precipitation gradients requires a new
    calibration. For the informed three-step calibration, use a temperature
    bias file made with the same gradients. The relation used to decide on
    the winter precipitation factor was derived with the default gradients.

Precipitation gradient
~~~~~~~~~~~~~~~~~~~~~~

Optionally, precipitation can increase with elevation (switched off by
default). The approach follows `Huss and Hock, 2015`_ (GloGEM): the gradient
is relative to the precipitation at the reference height :math:`z_{ref}` of
the climate data, with a lower bound :math:`f_{min}`:

.. math::

    P_i(z) = P_f \, P_i^{clim} \, max \left( 1 + \gamma_P (z - z_{ref}), f_{min} \right)

with :math:`\gamma_P` = ``prcp_default_gradient`` (m :math:`^{-1}`, e.g.
1.5 10 :math:`^{-4}` for 1.5% per 100 m, the GloGEM default) and
:math:`f_{min}` = ``prcp_gradient_min_fac`` (default: 0.8). For glaciers
with an elevation range larger than 1000 m, the precipitation decreases again
over the uppermost 25% of the elevation range (reduced air moisture and wind
erosion at high elevations, down to 87.5% of the value at the threshold
elevation with the default parameters, as in GloGEM). This elevation range
is the one of the reference geometry (the inversion flowlines): it does not
change during a run. See the ``prcp_*`` parameters in ``params.cfg`` for the
details.

.. _Huss and Hock, 2015: https://doi.org/10.3389/feart.2015.00054

.. _mb-local-factors:

Local factors
~~~~~~~~~~~~~

Optionally, two factors per grid point :math:`x` of a flowline can be used
(switched off by default). They are constant in time:

.. math::

    B_i(x) = f_P(x) \, P_i^{Solid}(z) - f_M(x) \, d_f \, max \left( T_i(z) - T_{Melt}, 0 \right)

- :math:`f_P` = ``local_prcp_factors`` multiplies the solid precipitation,
  e.g. for the snow added or removed by avalanches,
- :math:`f_M` = ``local_melt_f_factors`` multiplies the melt factor, e.g.
  for a debris cover.

Unlike the gradients above, the factors belong to a *location* and not to
an *elevation*: they are attributes of the flowlines (``None`` when there
is no data) and stay at their grid points when the surface changes. They
are used if they are switched on (``use_local_prcp_factors`` and
``use_local_melt_f_factors`` in ``params.cfg``) **and** if the flowlines
given to the mass balance model have them:

- calls with flowlines (``fls`` and ``fl_id``, as done by the dynamical
  models, the calibration, the inversion or ``get_specific_mb(fls=fls)``)
  use the factors,
- calls with heights only never use them. The same holds for the ELA
  (``get_ela``), which is the one of the climatic mass balance.

The factors are read from the elevation band flowline: if the table of the
bands has the columns ``local_prcp_factors`` and / or
``local_melt_f_factors`` (gridded variables of this name, binned with
``bin_variables`` in :py:func:`tasks.elevation_band_flowline`),
:py:func:`tasks.fixed_dx_elevation_band_flowline` stores them in the
inversion flowline. The factor of a band is the mean of its pixels, with a
factor of 1 where the gridded data has no value ("nothing known"). As all
pixels of a band have the same climate, the band gets the same snow (or
melt) as its pixels would. The totals of the two factors are never
preserved, whatever ``preserve_totals``: a factor is not an amount. On the
inversion flowline, the area weighted mean of the factors is the one of
the bands. For data added to an existing glacier directory (binned with
:py:func:`tasks.bin_gridded_variables`, which does not touch the
flowlines), :py:func:`tasks.local_factors_to_flowlines` does the same.
:py:func:`tasks.init_present_time_glacier` hands them over to the model
flowlines, with a factor of 1 on the downstream line. Both factors work
together with the temperature and precipitation gradients. The two
switches are checked against the calibration like the other global
parameters of the mass balance. The calibration has to be done with the
flowlines: the one on the gridded heights (``use_2d_mb=True``) raises an
error when the factors are switched on. Flowlines from centerlines have
the two attributes, but there is no task to fill them yet.

.. note::

    The ``SfcTypeTIModel`` keeps snow and firn buckets per grid point of
    its flowline. It therefore takes the factors from this flowline when
    it is created and uses them for all its calls (also for the spinup of
    the buckets, and whatever the mass balance is called with afterwards):
    :math:`f_P` for the snow added to the buckets, :math:`f_M` for the melt
    of ice only (it stands for the ice surface, e.g. a debris cover: snow
    and firn melt without it). The other models do not know the surface
    type and use :math:`f_M` for all melt. Within a
    ``ConstantMassBalance`` the buckets are computed on height bins: the
    factors of the flowline are then mapped to the heights of its surface,
    as an approximation (they follow the heights and not the grid points
    when the geometry changes). In ``run_with_hydro``, the snow
    added by a factor larger than 1 is added to the precipitation on the
    glacier: it is not taken from somewhere else.

.. _mb-calib:

Calibration
-----------

.. admonition:: **New in version 1.6!**

   A major change from previous OGGM versions, the calibration is now much
   more flexible, explicit, and adaptable. We recommend all users to
   spend some time in getting familiar with the calibration procedure in
   order to adapt it for their own purposes.

Visit the new `mass balance calibration tutorial <https://tutorials.oggm.org/master/notebooks/tutorials/massbalance_calibration.html>`_
for a complete overview.

Notes
-----

Although the 1.6 mass balance model is a clear improvement to previous OGGM versions
(mostly, for better using observations and for getting rid of the
residual parameter :math:`\epsilon`), more physical approaches are possible.

More exigent users might have a look at
`PyGEM <https://github.com/PyGEM-Community/PyGEM>`_
or the `OGGM dev branch <https://github.com/OGGM/oggm/tree/dev>`_
(which includes features from the `OGGM massbalance-sanbox <https://github.com/OGGM/massbalance-sandbox>`_)
which are offering clever ways to deal with daily data, snow cover processes, etc.

Avalanche maps have recently been added to the new OGGM glacier directories, to be able to account for the contribution
of avalanches to glacier mass balance - check out the `new OGGM tutorial <https://github.com/OGGM/tutorials/tree/master/notebooks/tutorials>`_
or directly the `OGGM avalanche repo <https://github.com/OGGM/Snowslide>`_ to get more insights on this!
