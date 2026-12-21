.. _parameters:

.. currentmodule:: oggm

Parameters and settings
=======================

OGGM is configured with the parameters in ``cfg.PARAMS``. They are read from
the default parameter file (``oggm/params.cfg``, which documents each of
them) by ``cfg.initialize()``, and you change them at the top of your
script:

.. code-block:: python

    from oggm import cfg
    cfg.initialize()
    cfg.PARAMS['border'] = 80
    cfg.PARAMS['use_multiprocessing'] = True

The glacier directory remembers what it was built with
------------------------------------------------------

The data in a glacier directory depends on the parameters which were used to
compute it: the grid, the flowlines, the climate data, the mass balance
calibration, the ice thickness. OGGM calls them the **build parameters**.
Continuing to work on a directory with other values than the ones it was
built with gives wrong results without any error (for example model
flowlines created with other bed shape parameters than the inversion they
are based on). To avoid this:

- the first time a task reads a build parameter, its value is recorded in
  the ``settings.yml`` file of the glacier directory, together with the name
  of the task (under ``build_params_first_read_by``);
- from then on, reading the parameter raises an error if ``cfg.PARAMS`` has
  another value than the recorded one:

  .. code-block:: none

      InvalidWorkflowError: RGI60-11.00897: this glacier directory was built
      with trapezoid_lambdas=1 (first used by the task
      mass_conservation_inversion), but cfg.PARAMS['trapezoid_lambdas'] is
      2.0. Set cfg.PARAMS['trapezoid_lambdas'] = 1 to work with this
      directory, or start again from a directory built before this task.

  The check is done when a parameter is read: a parameter which differs
  but is not used by your workflow does not raise.

All other parameters (the **free parameters**: the parameters of the model
runs such as ``cfl_number`` or ``store_model_geometry``, and the workflow
options such as ``use_multiprocessing``) are not recorded and can be changed
at any time.

The lists are in ``oggm/cfg.py``:

- ``cfg.BUILD_PARAMS_GDIR``: the build parameters of the tasks which create
  the directory, the grid, the flowlines and their widths. One value per
  glacier directory.
- ``cfg.BUILD_PARAMS_SETTINGS``: the build parameters of the tasks which
  accept a ``settings_filesuffix`` (climate, mass balance, inversion,
  ``init_present_time_glacier``).
- ``cfg.FREE_PARAMS``: all other parameters.

To use another value of a build parameter, start again from a glacier
directory built before the task which uses it (for example from an earlier
preprocessing level). For the parameters of ``cfg.BUILD_PARAMS_SETTINGS``
you can also use a settings file with a suffix in the same directory (next
section).

Glacier directories built with earlier OGGM versions have nothing
recorded: for them, the first read records the value of ``cfg.PARAMS``.

``cfg.PARAMS['check_settings_against_params'] = False`` switches the
recording and the checks off.

Settings files
--------------

``gdir.settings`` gives access to the parameters of one glacier directory:
``gdir.settings['temp_melt']`` is the value to use for this glacier. The
values are looked up in ``settings.yml`` first and then in ``cfg.PARAMS``.
Beside the recorded build parameters, ``settings.yml`` contains what the
tasks computed for this glacier (e.g. the calibrated ``melt_f`` or
``inversion_glen_a``), and free parameters you want to set for this glacier
only (``gdir.settings['glen_a'] = 1e-24``). Build parameters cannot be
written to ``settings.yml``: they are recorded by OGGM.

For sensitivity experiments or ensembles in one glacier directory, you can
create more settings files, each with a suffix:

.. code-block:: python

    # another melt threshold and its own calibration, in the same directory
    gdir.create_new_settings('_tm0', data={'temp_melt': 0.})
    tasks.mb_calibration_from_geodetic_mb(gdir, settings_filesuffix='_tm0',
                                          overwrite_gdir=True)

A settings file with a suffix contains only what you (or the tasks called
with this suffix) wrote to it. Everything else is read from its parent,
which is ``settings.yml`` by default (or another settings file with a
suffix, see the ``parent_filesuffix`` argument of
``gdir.create_new_settings``), and finally from
``cfg.PARAMS``. The chain is therefore always: ``cfg.PARAMS``, then
``settings.yml``, then the settings files with a suffix.

A settings file with a suffix can set its own value for the parameters of
``cfg.BUILD_PARAMS_SETTINGS``, and this value is then used without check.
The parameters of ``cfg.BUILD_PARAMS_GDIR`` cannot be set this way: there
is one grid and one set of flowlines per glacier directory.
