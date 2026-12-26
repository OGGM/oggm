.. _parameters:

.. currentmodule:: oggm

Parameters and settings
=======================

.. admonition:: **New in version 1.7!**

  ``cfg.PARAMS`` has been around since always. ``gdir.settings``
  and the experiment settings are new in 1.7 and changed OGGM
  behaviour somewhat (in fully backwards compatible ways).

Almost everything OGGM does can be customised with parameters: the size of
the maps, the shape of the glacier beds, the climate data, the mass balance
model, the numerics of the runs, what is written to disk. You can set them
at three levels:

- for your whole script, in ``cfg.PARAMS``;
- for one glacier, in the settings of its glacier directory
  (``gdir.settings``);
- for one experiment on one glacier, in a settings file with a suffix. This
  is how you run several calibrations or model setups next to each other in
  the same glacier directory.

When OGGM needs a parameter for a glacier, the most specific level wins: the
settings file of the experiment, then the settings of the glacier, then
``cfg.PARAMS``.

For the whole script: ``cfg.PARAMS``
------------------------------------

``cfg.initialize()`` reads the default values from ``oggm/params.cfg``. This
file documents each parameter and is the place to look for what can be
changed. You change the values at the top of your script:

.. code-block:: python

    from oggm import cfg
    cfg.initialize()
    cfg.PARAMS['use_multiprocessing'] = True
    cfg.PARAMS['store_model_geometry'] = True
    cfg.PARAMS['baseline_climate'] = 'ERA5'

For one glacier: ``gdir.settings``
----------------------------------

Each glacier directory has a file ``settings.yml``, which you read and write
with ``gdir.settings``. It contains:

- what the tasks computed for this glacier, e.g. the calibrated ``melt_f``,
  ``prcp_fac`` and ``temp_bias``, or the ``inversion_glen_a`` of the ice
  thickness inversion;
- the values you set for this glacier only;
- the parameters the directory was built with (see
  :ref:`parameters.build` below).

Reading works for any parameter. If the glacier has no value of its own,
you get the one of ``cfg.PARAMS``:

.. code-block:: python

    gdir.settings['melt_f']   # calibrated for this glacier
    gdir.settings['glen_a']   # not set for this glacier: from cfg.PARAMS

    # use another creep parameter for the runs of this glacier only
    gdir.settings['glen_a'] = 1e-24

The file is part of the glacier directory: it is copied and compressed with
it, and the preprocessed directories you download come with theirs.

For one experiment: settings files with a suffix
------------------------------------------------

To compare several setups for the same glacier (sensitivity experiments,
ensembles of parameters, several climate datasets), you do not need one
glacier directory per setup. Create one settings file per experiment, and
tell the tasks which one to use with ``settings_filesuffix``:

.. code-block:: python

    # another melt threshold, with its own mass balance calibration
    gdir.create_new_settings('_tm0', data={'temp_melt': 0.})
    tasks.mb_calibration_from_geodetic_mb(gdir, settings_filesuffix='_tm0')

    # the result is in the new file, the original calibration is untouched
    gdir.settings_filesuffix = ''
    gdir.settings['melt_f']   # the original calibration
    gdir.settings_filesuffix = '_tm0'
    gdir.settings['melt_f']   # the calibration with temp_melt = 0

``gdir.settings`` reads and writes one settings file at a time: the one
named by ``gdir.settings_filesuffix``, which is ``settings.yml`` by default.

Calling a task changes this selection. A task called with
``settings_filesuffix='_tm0'`` leaves ``gdir.settings`` on the file of this
experiment, and a task called without it puts it back on ``settings.yml``.
With multiprocessing the tasks run on copies of the glacier directory in
other processes, and the selection in your script does not change at all.
In your own code, do not rely on what the last task selected: set
``gdir.settings_filesuffix`` before you read or write settings, as in the
example above.

``utils.create_new_settings(gdirs, ...)`` creates the file for a list of
glacier directories.

A settings file with a suffix contains only what you, or the tasks called
with this suffix, wrote to it. Everything else comes from its parent, which
is ``settings.yml`` by default. With ``parent_filesuffix`` you can also
build on another experiment (for example several runs which share one
calibration).

The tasks also have arguments to choose the suffix of the files they read
and write (``input_filesuffix``, ``output_filesuffix``): check them when you
use ``settings_filesuffix``, so that the experiments do not overwrite each
other's files.

.. _parameters.build:

The parameters a directory was built with
-----------------------------------------

Some parameters cannot be changed halfway. The flowlines of a directory
were computed on a map of a given size, the model geometry was created from
an inversion with given bed shapes, the calibration was done with a given
climate dataset. Continuing with other values would mix data which do not
belong together, and OGGM would compute a result without complaining.

OGGM therefore keeps track of these **build parameters**:

- the first time a task uses one, its value is written to ``settings.yml``,
  with the name of the task (under ``build_params_first_read_by``). You can
  look there to see what a directory was built with, also for the
  preprocessed directories you download;
- when a task uses one later and ``cfg.PARAMS`` has another value, it
  raises an error which tells you what to do:

  .. code-block:: none

      BuildParamsMismatchError: RGI60-11.00897: this glacier directory was
      built with trapezoid_lambdas=1 (first used by the task
      mass_conservation_inversion), but cfg.PARAMS['trapezoid_lambdas'] is
      2.0. Set cfg.PARAMS['trapezoid_lambdas'] = 1 to work with this
      directory, or start again from a directory built before this task.

This does not take the flexibility away. To use another value of a build
parameter:

- for everything computed from the climate data onwards (climate, mass
  balance calibration, inversion, model geometry: the parameters of
  ``cfg.BUILD_PARAMS_SETTINGS``), use a settings file with a suffix as
  above. The value you write there is yours, and is not checked;
- for the map and the flowlines (the parameters of
  ``cfg.BUILD_PARAMS_GDIR``), there is one of each per glacier directory:
  start from a directory built before the task which uses the parameter,
  for example from an earlier preprocessing level.

All other parameters (``cfg.FREE_PARAMS``: the numerics and the outputs of
the runs, the workflow options...) are not tracked, and you can change them
at any time. The three lists are in ``oggm/cfg.py``.

Good to know:

- a parameter is checked when a task uses it. If ``cfg.PARAMS`` differs
  from the directory for a parameter your workflow does not use again, you
  get no message. A common case: directories downloaded with
  ``prepro_border=160`` while ``cfg.PARAMS['border']`` is still 80. Nothing
  is computed with the wrong value, but ``cfg.PARAMS`` is not a description
  of your directories: ``settings.yml`` is;
- the parameters are recorded in the glacier directories created with
  this mechanism, from the start. In directories built with earlier OGGM
  versions (or with the recording switched off) nothing is recorded and
  nothing is checked, as before: OGGM cannot know what they were built
  with;
- the error is raised also with ``cfg.PARAMS['continue_on_error']``: a
  wrong parameter is an error of the script, not of a glacier;
- some parameters are read each time a glacier directory is opened
  (``use_rgi_area``, ``tidewater_type``): with another value in
  ``cfg.PARAMS``, opening the directory raises;
- the preprocessed directories are built with a few values which are not
  the defaults, e.g. ``border``, ``calving_line_extension`` (which follows
  the border) and, for the centerlines, ``downstream_line_shape``. If you
  run a task which uses them again (e.g. ``init_present_time_glacier``
  after your own inversion), the error message tells you which value to
  set in ``cfg.PARAMS``;
- ``cfg.PARAMS['check_settings_against_params'] = False`` switches the
  recording and the checks off. The values which are in ``settings.yml``
  already are still used, and not the ones of ``cfg.PARAMS``: as for any
  other parameter, the settings of the glacier win. If you really need
  another value in an existing directory (at your own risk: the record is
  then no longer what the directory was built with), switch the check off
  and write the value to the settings of the glacier
  (``gdir.settings['tidewater_type'] = 4``).
