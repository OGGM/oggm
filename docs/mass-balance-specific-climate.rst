.. currentmodule:: oggm

.. _specific-mb-climate:

Glacier wide climate series: fast specific mass balance and its gradient
========================================================================

Calibration, sampling and optimisation routines evaluate the specific
(glacier wide) mass balance of the same glacier geometry and period many
times, changing only the mass balance parameters. For the temperature index
models (:doc:`mass-balance-monthly`, :doc:`mass-balance-daily`) this can be
done without calling the model each time.

On a fixed geometry, the specific mass balance of a time step is linear in
the melt factor :math:`d_f` and the precipitation factor :math:`P_f`:

.. math::

    B(t) = P_f \, S(t) - d_f \, M(t) - b(t)

- :math:`S(t)` (``prcpsol``): the width-weighted average over the glacier of
  the solid precipitation, for a precipitation factor of one,
- :math:`M(t)` (``tempformelt``): the width-weighted average of the
  temperature above the melt threshold,
- :math:`b(t)` (``bias``): the residual bias of the model for a year, and
  its share of it for a month.

The two series :math:`S` and :math:`M` depend on the geometry, the time
steps and the temperature bias, but not on :math:`d_f` and :math:`P_f`.

Getting the series
------------------

``get_specific_mb_climate`` of the
:py:class:`~oggm.core.massbalance.MonthlyTIModel`, the
:py:class:`~oggm.core.massbalance.DailyTIModel` (with or without
:ref:`mass balance profiles <mb-profiles>`) and the
:py:class:`~oggm.core.massbalance.MultipleFlowlineMassBalance` computes the
two series once. It takes the same arguments as ``get_specific_mb``, and
returns a :py:class:`~oggm.core.massbalance.SpecificMBClimate` object, which
also applies the equation:

.. code-block:: python

    import numpy as np
    from oggm.core.massbalance import MonthlyTIModel

    mb_model = MonthlyTIModel(gdir)
    heights, widths = gdir.get_inversion_flowline_hw()
    clim = mb_model.get_specific_mb_climate(heights, widths,
                                            year=np.arange(2000, 2020))

    # the same as mb_model.get_specific_mb with these parameters,
    # without calling the model
    smb = clim.get_specific_mb(melt_f=6., prcp_fac=2.5)

    # many parameter sets at once: shape (3, 20)
    smb = clim.get_specific_mb(melt_f=[5., 6., 7.], prcp_fac=2.5)

Without arguments, ``get_specific_mb`` uses the parameters the model had
when the series were computed. The series themselves are the attributes
``clim.prcpsol``, ``clim.tempformelt`` and ``clim.bias``, with one value per
time step. Monthly values are available with ``time_resolution='monthly'``.

The gradient
------------

``get_specific_mb_gradient`` returns the exact derivatives of the specific
mass balance with respect to the three calibration parameters (no finite
differences):

.. code-block:: python

    d_melt_f, d_prcp_fac, d_temp_bias = clim.get_specific_mb_gradient(
        melt_f=6., prcp_fac=2.5)

Each has the shape of the result of ``get_specific_mb``. The first two are
``-tempformelt`` and ``prcpsol``. The third one is

.. math::

    \frac{\partial B}{\partial T_{bias}} =
    P_f \, \frac{\partial S}{\partial T_{bias}}
    - d_f \, \frac{\partial M}{\partial T_{bias}}

and needs the derivatives of the two series with respect to the temperature
bias (``clim.d_prcpsol`` and ``clim.d_tempformelt``). They are computed by
the mass balance model together with the series if
``get_specific_mb_climate`` is called with ``derivatives=True``, and
otherwise at the first call of ``get_specific_mb_gradient``.

Another temperature bias
------------------------

The series are valid for one temperature bias (``clim.temp_bias``), and
the specific mass balance is not linear in it. Both methods accept another
one:

.. code-block:: python

    smb = clim.get_specific_mb(melt_f=6., prcp_fac=2.5, temp_bias=1.)
    grad = clim.get_specific_mb_gradient(melt_f=6., prcp_fac=2.5,
                                         temp_bias=1.)

The object then asks the mass balance model for the series of this
temperature bias. Such a call costs about as much as a call of
``get_specific_mb`` of the model, where calls with the temperature bias of
the object only apply the equation. The object remembers the series of the
last other temperature bias, so the value and the gradient for the same
parameters need one computation. The mass balance model itself is not
changed.

This allows to give the three parameters, the cost and its gradient to a
gradient-based optimiser, e.g. ``scipy.optimize.minimize`` with
``jac=True``.

Good to know
------------

- The series are valid for **one geometry**. When the geometry changes,
  call ``get_specific_mb_climate`` again.
- The mass balance model has to have single values for its ``temp_bias``
  and ``prcp_fac``: ``get_specific_mb_climate`` does not work with 12
  monthly values for them.
- ``get_specific_mb`` and ``get_specific_mb_gradient`` accept arrays for
  ``melt_f`` and ``prcp_fac`` (many parameter sets at once). ``temp_bias``
  has to be a single value in each call, because each temperature bias
  needs its own series.
- With several flowlines (``MultipleFlowlineMassBalance``), ``melt_f``,
  ``prcp_fac`` and ``bias`` have to be the same for all of them.
- Where the derivative with respect to the temperature bias changes (a time
  step of a grid point is exactly at a temperature threshold), it is the
  one towards lower temperatures.
- Only the temperature index models have the method. Models built on them
  which compute the mass balance their own way do not provide the
  derivatives and other temperature biases.
- The series have one value per time step, whatever the number of grid
  points: they also work for 2D geometries with many glacier pixels.
