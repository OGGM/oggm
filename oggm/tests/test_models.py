import os
from functools import partial
import shutil
import warnings
import copy
import time
import glob
import numpy as np
import pandas as pd
import shapely.geometry as shpg
from numpy.testing import assert_allclose
import pytest
import calendar

# Local imports
import oggm
from oggm.core import massbalance
from oggm.core.massbalance import LinearMassBalance
import xarray as xr
from oggm import utils, workflow, tasks, cfg
from oggm.core import climate, inversion, centerlines
from oggm.shop.w5e5 import process_gswp3_w5e5_data
from oggm.shop import gcm_climate, bedtopo
from oggm.cfg import SEC_IN_YEAR, SEC_IN_MONTH
from oggm.utils import (get_demo_file, file_downloader, ModelSettings,
                        floatyear_to_date, date_to_floatyear)
from oggm.exceptions import InvalidParamsError, InvalidWorkflowError

from oggm.tests.funcs import (dummy_bumpy_bed, dummy_constant_bed,
                              dummy_constant_bed_cliff,
                              dummy_mixed_bed, bu_tidewater_bed,
                              dummy_noisy_bed, dummy_parabolic_bed,
                              dummy_trapezoidal_bed, dummy_width_bed,
                              dummy_width_bed_tributary)

import matplotlib.pyplot as plt
from oggm.core.flowline import (FluxBasedModel, FlowlineModel, MassRedistributionCurveModel,
                                init_present_time_glacier, glacier_from_netcdf,
                                RectangularBedFlowline, TrapezoidalBedFlowline,
                                ParabolicBedFlowline, MixedBedFlowline,
                                flowline_from_dataset, FileModel,
                                run_constant_climate, run_random_climate,
                                run_from_climate_data, equilibrium_stop_criterion,
                                run_with_hydro, SemiImplicitModel,
                                stabilize_trapezoid_section)
from oggm.core.dynamic_spinup import (
    run_dynamic_spinup, run_dynamic_melt_f_calibration,
    dynamic_melt_f_run_with_dynamic_spinup,
    dynamic_melt_f_run_with_dynamic_spinup_fallback,
    dynamic_melt_f_run,
    dynamic_melt_f_run_fallback,
    define_new_melt_f_in_gdir,
    _get_spinup_periods_to_run)

FluxBasedModel = partial(FluxBasedModel, inplace=True)
FlowlineModel = partial(FlowlineModel, inplace=True)

pytest.importorskip('geopandas')
pytest.importorskip('rasterio')
pytest.importorskip('salem')

do_plot = False

DOM_BORDER = 80

# Tolerance for comparisons with variables stored as float32 on disk
# (e.g. the flowline diagnostics)
F32_TOL = dict(rtol=1e-6, atol=1e-6)

ALL_DIAGS = ['volume', 'volume_bsl', 'volume_bwl', 'area', 'area_min_h',
             'length', 'mass',
             'calving', 'calving_rate', 'off_area', 'on_area', 'melt_off_glacier',
             'melt_on_glacier', 'snow_melt_on_glacier', 'firn_melt_on_glacier',
             'ice_melt_on_glacier', 'liq_prcp_off_glacier', 'liq_prcp_on_glacier',
             'snowfall_off_glacier', 'snowfall_on_glacier', 'model_mb',
             'residual_mb', 'snow_bucket', 'temp_on_glacier', 'temp_ref_area']

has_shapely2 = False
try:
    import shapely.io
    has_shapely2 = True
except ImportError:
    pass


def is_daily_model(model):
    # isinstance silently fails
    return issubclass(
        model, massbalance.DailyTIModel
    )


class SfcTypeStepByStep(massbalance.SfcTypeTIModel):
    """The reference for the ``SfcTypeTIModel``, which computes the climate
    steps between two aging dates at once: one climate step after the other.
    """

    def _apply_climate_steps(self, heights, years, save_mbs=True):
        for yr in years:
            self._apply_climate_step_and_aging_to_buckets(
                heights=heights, year=yr, save_mbs=save_mbs)


class SfcTypeChecked(massbalance.SfcTypeTIModel):
    """A ``SfcTypeTIModel`` which checks each of its mass balance calls
    against a twin model with one climate step after the other
    (``SfcTypeStepByStep``), which gets the same calls.

    To check the model within runs with changing surface heights.
    """

    # number of checked calls, and the largest mass balance seen
    nr_checked = 0
    max_mb = 0

    def __init__(self, gdir, fl=None, spinup_years=6, **kwargs):
        # (`fl` and `spinup_years` in the signature:
        # MultipleFlowlineMassBalance and run_dynamic_spinup look for them)
        kwargs['spinup_years'] = spinup_years
        super().__init__(gdir, fl=fl, **kwargs)
        self._steps = SfcTypeStepByStep(gdir, fl=fl, **kwargs)

    def reset_state(self):
        # (also called when a parameter is set, e.g. the temperature bias
        # of a dynamic spinup: the twin gets the same parameters)
        super().reset_state()
        steps = getattr(self, '_steps', None)
        if steps is not None:
            for name in ['melt_f', 'prcp_fac', 'temp_bias']:
                value = getattr(self, name)
                if not np.array_equal(getattr(steps, name), value):
                    setattr(steps, name, value)
            steps.reset_state()

    def _checked(self, name, heights, *args, **kwargs):
        out = getattr(super(), name)(heights, *args, **kwargs)
        # (a run can change this attribute, e.g. run_with_hydro)
        self._steps.use_previous_mbs = self.use_previous_mbs
        ref = getattr(self._steps, name)(heights, *args, **kwargs)
        assert self._steps.mb_buckets_year == self.mb_buckets_year
        if not isinstance(ref, tuple):
            out_all, ref_all = (out,), (ref,)
        else:
            out_all, ref_all = out, ref
        assert len(out_all) == len(ref_all)
        for o, r in zip(out_all, ref_all):
            # the mass balance in m of ice per second: 1e-18 is less than
            # 1e-9 kg m-2 in a day
            assert_allclose(o, r, rtol=1e-9, atol=1e-18,
                            err_msg=f'{name}, {kwargs.get("year", args)}')
        cls = type(self)
        cls.nr_checked += 1
        cls.max_mb = max(cls.max_mb, np.max(np.abs(ref_all[0])))
        return out

    def get_annual_mb(self, heights, *args, **kwargs):
        return self._checked('get_annual_mb', heights, *args, **kwargs)

    def get_monthly_mb(self, heights, *args, **kwargs):
        return self._checked('get_monthly_mb', heights, *args, **kwargs)

    def get_daily_mb(self, heights, *args, **kwargs):
        return self._checked('get_daily_mb', heights, *args, **kwargs)


@pytest.fixture(scope='class')
def hef_daily_data(hef_gdir):
    """Adds what the DailyTIModel needs to the ``hef_gdir`` of the class:
    the daily climate data, and the settings file ``_daily`` (the daily
    model has another ``temp_melt`` than the calibration of the directory).

    Once per class. To use with ``@pytest.mark.usefixtures``.
    """
    tasks.process_gswp3_w5e5_data(hef_gdir, daily=True)
    hef_gdir.create_new_settings('_daily', parent_filesuffix='')


def _init_trapezoidal_downstream(gdir):
    """Model flowlines with a trapezoidal downstream line.

    The HEF test directories are built with a parabolic one, and the shape
    is a build parameter: another value needs its own settings file. The
    tests then go on with the default settings.
    """
    sfx = '_trapezoidal'
    gdir.create_new_settings(sfx, ignore_existing=True, overwrite=True,
                             data={'downstream_line_shape': 'trapezoidal'})
    init_present_time_glacier(gdir, settings_filesuffix=sfx,
                              input_filesuffix='', output_filesuffix='')
    gdir.settings_filesuffix = ''


@pytest.mark.test_env("models_dynamics")
class TestInitPresentDayFlowline:

    @pytest.mark.parametrize('downstream_line_shape', ['parabola', 'trapezoidal'])
    def test_init_present_time_glacier(self, hef_gdir, downstream_line_shape):

        gdir = hef_gdir
        # (a build parameter: another value than the one of the directory
        # needs its own settings file)
        sfx = '_' + downstream_line_shape
        gdir.create_new_settings(
            sfx, data={'downstream_line_shape': downstream_line_shape})
        init_present_time_glacier(gdir, settings_filesuffix=sfx,
                                  input_filesuffix='', output_filesuffix='')

        fls = gdir.read_store('model_flowlines')
        inv = gdir.read_store('inversion_output')

        assert gdir.rgi_date == 2003
        assert len(fls) == 3
        vol = 0.
        area = 0.
        for fl in fls:
            refo = 1 if fl is fls[-1] else 0
            assert fl.order == refo
            ref = np.arange(len(fl.surface_h)) * fl.dx
            np.testing.assert_allclose(ref, fl.dis_on_line,
                                       rtol=0.001,
                                       atol=0.01)
            assert (len(fl.surface_h) ==
                    len(fl.bed_h) ==
                    len(fl.bed_shape) ==
                    len(fl.dis_on_line) ==
                    len(fl.widths) ==
                    len(fl.bin_area_m2)
                    )

            assert np.all(fl.widths >= 0)
            vol += fl.volume_m3
            area += fl.area_km2

        # New loc stuff - checked with google maps
        lons = fl.point_lons
        lats = fl.point_lats
        assert_allclose([lons[0], lats[0]], [10.7470, 46.8048], atol=1e-4)
        assert_allclose([lons[-1], lats[-1]], [10.8543, 46.8371], atol=1e-4)

        # Diags
        ref_vol = 0.
        ref_area = 0.
        for cl in inv:
            ref_vol += np.sum(cl['volume'])
            ref_area += np.sum(cl['width'] * fl.dx_meter)

        np.testing.assert_allclose(ref_vol, vol)
        np.testing.assert_allclose(6900.0, fls[-1].length_m, atol=101)
        np.testing.assert_allclose(gdir.rgi_area_km2, ref_area * 1e-6)
        np.testing.assert_allclose(gdir.rgi_area_km2, area)

        # test that final downstream line has the desired shape
        fl = fls[-1]
        ice_mask = fls[-1].thick > 0.
        if downstream_line_shape == 'parabola':
            assert np.all(np.isfinite(fl.bed_shape[~ice_mask]))
            assert np.all(~np.isfinite(fl._w0_m[~ice_mask]))
        if downstream_line_shape == 'trapezoidal':
            assert np.all(np.isfinite(fl._w0_m[~ice_mask]))
            assert np.all(~np.isfinite(fl.bed_shape[~ice_mask]))
            # check that bottom width of downstream line is larger than minimum
            assert np.all(fl._w0_m[~ice_mask] >
                          gdir.settings['downstream_min_bottom_width'])

        if do_plot:
            plt.plot(fls[-1].bed_h, color='k')
            plt.plot(fls[-1].surface_h)
            plt.figure()
            plt.plot(fls[-1].surface_h - fls[-1].bed_h)
            plt.show()

        # test if providing a filesuffix is working
        init_present_time_glacier(gdir, output_filesuffix='_test')
        assert gdir.has_file('model_flowlines', filesuffix='_test')

        gdir.create_new_settings(
            '_free', data={'downstream_line_shape': 'free_shape'},
            ignore_existing=True, overwrite=True)
        with pytest.raises(InvalidParamsError):
            init_present_time_glacier(gdir, settings_filesuffix='_free',
                                      input_filesuffix='')

    def test_bin_gridded_variables(
        self, hef_elev_gdir, rgi62_itmix_df, monkeypatch
    ):
        """Binning after the calibration gives the build-time values and
        leaves the flowlines alone."""

        gdir = hef_elev_gdir
        gdir.rgi_id = 'RGI60-11.00897'  # for the consensus file

        ft = utils.get_demo_file('RGI60-11.00897_thickness.tif')
        monkeypatch.setattr(utils, 'file_downloader', lambda x: ft)
        bedtopo.add_consensus_thickness(gdir)
        vn = 'consensus_ice_thickness'
        cdf = pd.read_parquet(rgi62_itmix_df, engine='pyarrow')
        ref_vol = cdf.loc[gdir.rgi_id].vol_itmix_m3

        fp = gdir.get_filepath('elevation_band_flowline')
        fp_fdx = gdir.get_filepath('elevation_band_flowline',
                                   filesuffix='_fixed_dx')
        fp_fls = gdir.get_store_filepath('inversion_flowlines')
        if os.path.exists(fp_fdx):
            os.remove(fp_fdx)
        with open(fp_fls, 'rb') as f:
            fls_before = f.read()
        diag_before = gdir.get_diagnostics()
        df_before = pd.read_csv(fp, index_col=0, float_precision='round_trip')

        tasks.bin_gridded_variables(gdir, bin_variables=[vn, 'foo'])

        # Nothing else changed
        with open(fp_fls, 'rb') as f:
            assert f.read() == fls_before
        assert gdir.get_diagnostics() == diag_before
        df = pd.read_csv(fp, index_col=0, float_precision='round_trip')
        pd.testing.assert_frame_equal(df[df_before.columns], df_before)
        assert 'foo' not in df

        # Volumes preserved, and the fixed dx table fits the flowline
        assert_allclose((df[vn] * df['area']).sum(), ref_vol)
        fdf = pd.read_csv(fp_fdx, index_col=0)
        assert_allclose((fdf[vn] * fdf['area_m2']).sum(), ref_vol)
        fl = gdir.read_store('inversion_flowlines')[0]
        assert_allclose(fdf['widths_m'], fl.widths_m)
        assert_allclose(fdf.index, np.arange(fl.nx) * fl.dx_meter)

        # Running it twice changes nothing. The totals follow their
        # variable when one is missing
        tasks.bin_gridded_variables(gdir, bin_variables=['foo', vn],
                                    preserve_totals=[False, True])
        pd.testing.assert_frame_equal(
            pd.read_csv(fp, index_col=0, float_precision='round_trip'), df)

        # The model can be initialised from it
        tasks.init_present_time_glacier(gdir, output_filesuffix='_binned',
                                        use_binned_thickness_data=vn)
        fl_binned = gdir.read_store('model_flowlines', filesuffix='_binned')[0]
        assert_allclose(fl_binned.volume_m3, ref_vol)

        # Same values as when binning while computing the flowlines
        centerlines.elevation_band_flowline(gdir, bin_variables=[vn])
        centerlines.fixed_dx_elevation_band_flowline(gdir, bin_variables=[vn])
        df_build = pd.read_csv(fp, index_col=0)
        assert_allclose(df_build[vn], df[vn])
        assert_allclose(pd.read_csv(fp_fdx, index_col=0)[vn], fdf[vn])

        # Bins which don't match the flowline
        # (the parameter is recorded in the directory: this is caught when
        # it is read. Directories built before it was recorded get to the
        # check of the task itself)
        monkeypatch.setitem(cfg.PARAMS, 'elevation_band_flowline_binsize', 20)
        with pytest.raises(InvalidWorkflowError,
                           match='built with elevation_band_flowline_binsize'):
            tasks.bin_gridded_variables(gdir, bin_variables=vn)
        settings = gdir.read_yml('settings')
        try:
            gdir.write_yml({k: v for k, v in settings.items()
                            if k != 'elevation_band_flowline_binsize'},
                           'settings')
            with pytest.raises(InvalidWorkflowError, match='does not match'):
                tasks.bin_gridded_variables(gdir, bin_variables=vn)
        finally:
            gdir.write_yml(settings, 'settings')
        monkeypatch.undo()

        # Centerlines
        gdir.add_to_diagnostics('flowline_type', 'centerlines')
        try:
            with pytest.raises(InvalidWorkflowError, match='elevation band'):
                tasks.bin_gridded_variables(gdir, bin_variables=vn)
        finally:
            gdir.add_to_diagnostics('flowline_type', 'elevation_band')

    def test_init_present_time_glacier_obs_thick(
        self, hef_elev_gdir, rgi62_itmix_df, monkeypatch
    ):

        gdir = hef_elev_gdir

        # need to change rgi_id, which is needed to be different in other tests
        # when comparing to centerlines
        gdir.rgi_id = 'RGI60-11.00897'

        # add some thickness data
        ft = utils.get_demo_file('RGI60-11.00897_thickness.tif')
        monkeypatch.setattr(utils, 'file_downloader', lambda x: ft)
        bedtopo.add_consensus_thickness(gdir)
        vn = 'consensus_ice_thickness'
        centerlines.elevation_band_flowline(gdir, bin_variables=[vn])
        centerlines.fixed_dx_elevation_band_flowline(gdir,
                                                     bin_variables=[vn])

        tasks.init_present_time_glacier(gdir, output_filesuffix='_consensus',
                                        use_binned_thickness_data=vn)
        fl_consensus = gdir.read_store('model_flowlines',
                                        filesuffix='_consensus')[0]

        # check that resulting flowline has the same volume as observation
        cdf = pd.read_parquet(rgi62_itmix_df, engine='pyarrow')
        ref_vol = cdf.loc[gdir.rgi_id].vol_itmix_m3
        np.testing.assert_allclose(fl_consensus.volume_m3, ref_vol)

        # should be trapezoid where ice
        assert np.all(fl_consensus.is_trapezoid[fl_consensus.thick > 0])

        # test that we can use fl in an dynamic model run without an error
        mb = LinearMassBalance(3000.)
        model_ref = FluxBasedModel(gdir.read_store('model_flowlines'),
                                   mb_model=mb)
        model_ref.run_until(100)
        model_consensus = FluxBasedModel([fl_consensus], mb_model=mb)
        model_consensus.run_until(100)
        np.testing.assert_allclose(model_ref.volume_km3,
                                   model_consensus.volume_km3,
                                   atol=0.02)

        # test that if w0<0 it is converted to rectangular
        # set some thickness to very large values to force it
        df_fixed_dx = pd.read_csv(gdir.get_filepath('elevation_band_flowline',
                                                    filesuffix='_fixed_dx'),
                                                    index_col=0)

        # Check consistency between csv and flowline object
        fl_inv = gdir.read_store('inversion_flowlines')[0]
        assert fl_inv.nx == len(df_fixed_dx)
        assert fl_inv.dx_meter == (df_fixed_dx.index[1] - df_fixed_dx.index[0])
        np.testing.assert_allclose(fl_inv.dx_meter * np.arange(fl_inv.nx), df_fixed_dx.index)
        new_thick = df_fixed_dx['consensus_ice_thickness']
        new_thick.iloc[-10:] = new_thick.iloc[-10:] + 1000
        df_fixed_dx['consensus_ice_thickness'] = new_thick
        ref_vol_rect = np.sum(df_fixed_dx['area_m2'] * new_thick)
        df_fixed_dx.to_csv(gdir.get_filepath('elevation_band_flowline',
                                             filesuffix='_fixed_dx'))

        tasks.init_present_time_glacier(gdir, output_filesuffix='_consensus_rect',
                                        use_binned_thickness_data=vn)
        fl_consensus_rect = gdir.read_store('model_flowlines',
                                             filesuffix='_consensus_rect')[0]

        np.testing.assert_allclose(fl_consensus_rect.volume_m3, ref_vol_rect)
        assert np.sum(fl_consensus_rect.is_rectangular) == 10

    @pytest.mark.usefixtures('hef_daily_data')
    @pytest.mark.parametrize("cl", [massbalance.MonthlyTIModel,
                                    massbalance.DailyTIModel,],)
    def test_present_time_glacier_massbalance(self, hef_gdir, cl):

        gdir = hef_gdir
        gdir.settings['downstream_line_shape'] = cfg.PARAMS['downstream_line_shape']
        init_present_time_glacier(gdir)

        mbdf = gdir.get_ref_mb_data()

        if is_daily_model(cl):
            # daily need to be calibrated first
            ref_mb = mbdf.ANNUAL_BALANCE.mean()
            ref_mb_period = f'{mbdf.index[0]}-01-01_{mbdf.index[-1] + 1}-01-01'
            tasks.mb_calibration_from_scalar_mb(
                gdir,
                ref_mb=ref_mb,
                ref_mb_period=ref_mb_period,
                mb_model_class=cl,
                settings_filesuffix="_daily",
                observations_filesuffix='_daily',
                overwrite_gdir=True,
            )
            mb_mod = cl(gdir, settings_filesuffix='_daily')

        else:
            mb_mod = cl(gdir)

        fls = gdir.read_store('model_flowlines')
        glacier = FlowlineModel(fls, mb_model=cl)

        hgts = np.array([])
        widths = np.array([])
        for fl in glacier.fls:
            hgts = np.concatenate((hgts, fl.surface_h))
            widths = np.concatenate((widths, fl.widths_m))
        tot_mb = []
        refmb = []
        grads = np.zeros_like(hgts)
        for yr, mb in mbdf.iterrows():
            refmb.append(mb['ANNUAL_BALANCE'])
            mbh = (mb_mod.get_annual_mb(hgts, yr) * mb_mod.sec_in_year(yr) *
                   cfg.PARAMS['ice_density'])
            grads += mbh
            tot_mb.append(np.average(mbh, weights=widths))
        grads /= len(tot_mb)

        # Bias
        assert np.abs(utils.md(tot_mb, refmb)) < 50

        mb_profile_constant_dh = gdir.get_ref_mb_profile(constant_dh=True)
        step_dh = mb_profile_constant_dh.columns[1:] - mb_profile_constant_dh.columns[:-1]
        assert np.all(step_dh == 50)
        mb_profile_raw = gdir.get_ref_mb_profile()

        mb_profile_constant_dh_filtered_0_6 = gdir.get_ref_mb_profile(constant_dh=True,
                                                                      obs_ratio_needed=0.6)
        mb_profile_constant_dh_filtered_1 = gdir.get_ref_mb_profile(constant_dh=True,
                                                                    obs_ratio_needed=1)
        n = len(mb_profile_constant_dh.index)
        n_obs_h_0_6 = mb_profile_constant_dh_filtered_0_6.describe().loc['count']
        n_obs_h_1 = mb_profile_constant_dh_filtered_1.describe().loc['count']
        assert np.all(n_obs_h_0_6 / n >= 0.6)
        assert np.all(n_obs_h_1 / n >= 1)

        # fake "filter" that is not really filtering should give
        # the same estimate as default (filter = 0)
        mb_profile_constant_dh_filtered_0 = gdir.get_ref_mb_profile(constant_dh=True,
                                                                    obs_ratio_needed=0.00001)
        np.testing.assert_allclose(mb_profile_constant_dh_filtered_0, mb_profile_constant_dh)

        # Gradient
        dfg = mb_profile_raw.mean()
        dfg_constant_dh = mb_profile_constant_dh.mean()
        dfg_constant_dh_0_6 = mb_profile_constant_dh_filtered_0_6.mean()

        # Take the altitudes below 3100 and fit a line
        pok = np.where(hgts < 3100)
        dfg = dfg[dfg.index < 3100]
        dfg_constant_dh = dfg_constant_dh[dfg_constant_dh.index < 3100]
        dfg_constant_dh_0_6 = dfg_constant_dh_0_6[dfg_constant_dh_0_6.index < 3100]

        from scipy.stats import linregress
        slope_obs, _, _, _, _ = linregress(dfg.index, dfg.values)
        slope_obs_constant_dh, _, _, _, _ = linregress(dfg_constant_dh.index,
                                                       dfg_constant_dh.values)
        slope_obs_constant_dh_0_6, _, _, _, _ = linregress(dfg_constant_dh_0_6.index,
                                                           dfg_constant_dh_0_6.values)
        slope_our, _, _, _, _ = linregress(hgts[pok], grads[pok])

        np.testing.assert_allclose(slope_obs, slope_our, rtol=0.15)
        # the observed MB gradient and the interpolated observed one (with
        # constant dh) should be very similar!
        np.testing.assert_allclose(slope_obs, slope_obs_constant_dh, rtol=0.01)
        # the filtered slope with obs_ratio_0_6 should be at least a bit similar to
        # the one where all elevation band measurements are taken into account
        np.testing.assert_allclose(slope_obs_constant_dh, slope_obs_constant_dh_0_6, rtol=0.2)


@pytest.fixture(scope='class')
def other_glacier_cfg():
    cfg.initialize()
    cfg.PATHS['dem_file'] = get_demo_file('srtm_oetztal.tif')
    cfg.PATHS['climate_file'] = get_demo_file('histalp_merged_hef.nc')
    cfg.PARAMS['prcp_fac_default'] = 2.5
    cfg.PARAMS['baseline_climate'] = 'CRU'


@pytest.mark.usefixtures('other_glacier_cfg')
@pytest.mark.test_env("models_dynamics")
class TestInitFlowlineOtherGlacier:
    def test_define_divides(self, class_case_dir):

        from oggm.core import centerlines
        from oggm.core import inversion
        from oggm.core import gis
        from oggm import GlacierDirectory
        import geopandas as gpd

        hef_file = utils.get_demo_file('rgi_oetztal.shp')
        rgidf = gpd.read_file(hef_file)

        # This is another glacier with divides
        entity = rgidf.loc[rgidf.RGIId == 'RGI50-11.00719_d01'].iloc[0]
        gdir = GlacierDirectory(entity, base_dir=class_case_dir,
                                intersects=get_demo_file('rgi_intersect_oetztal.shp'))
        gis.define_glacier_region(gdir)
        gis.glacier_masks(gdir)
        centerlines.compute_centerlines(gdir)
        centerlines.initialize_flowlines(gdir)
        centerlines.compute_downstream_line(gdir)
        centerlines.compute_downstream_bedshape(gdir)
        centerlines.catchment_area(gdir)
        centerlines.catchment_width_geom(gdir)
        centerlines.catchment_width_correction(gdir)
        cfg.PARAMS['baseline_climate'] = ''
        climate.process_custom_climate_data(gdir)
        ref_mb_period = '1980-01-01_2000-01-01'
        ref_mb = -500
        massbalance.mb_calibration_from_scalar_mb(gdir,
                                                  ref_mb=ref_mb,
                                                  ref_mb_period=ref_mb_period)
        massbalance.apparent_mb_from_any_mb(gdir, mb_years=(1980, 2000))
        inversion.prepare_for_inversion(gdir)
        v = inversion.mass_conservation_inversion(gdir)
        init_present_time_glacier(gdir)

        myarea = 0.
        cls = gdir.read_store('inversion_flowlines')
        for cl in cls:
            myarea += np.sum(cl.widths * cl.dx * gdir.grid.dx ** 2)

        np.testing.assert_allclose(myarea, gdir.rgi_area_m2, rtol=1e-2)

        myarea = 0.
        cls = gdir.read_store('inversion_flowlines')
        for cl in cls:
            myarea += np.sum(cl.widths * cl.dx * gdir.grid.dx ** 2)

        np.testing.assert_allclose(myarea, gdir.rgi_area_m2, rtol=1e-2)

        fls = gdir.read_store('model_flowlines')
        if cfg.PARAMS['grid_dx_method'] == 'square':
            assert len(fls) == 4
        vol = 0.
        area = 0.
        for fl in fls:
            ref = np.arange(len(fl.surface_h)) * fl.dx
            np.testing.assert_allclose(ref, fl.dis_on_line,
                                       rtol=0.001,
                                       atol=0.01)
            assert (len(fl.surface_h) ==
                    len(fl.bed_h) ==
                    len(fl.bed_shape) ==
                    len(fl.dis_on_line) ==
                    len(fl.widths))

            assert np.all(fl.widths >= 0)
            vol += fl.volume_km3
            area += fl.area_km2

        rtol = 0.08
        np.testing.assert_allclose(gdir.rgi_area_km2, area, rtol=rtol)
        np.testing.assert_allclose(v * 1e-9, vol, rtol=rtol)


def _brute_force_climate(temp, prcp, tau, temp_melt, temp_all_solid,
                         temp_all_liq):
    """Summed tempformelt and prcpsol of one period at the temperature
    offsets tau, straight from the formulas of the TI models."""
    t = np.asarray(temp)[:, None] + np.atleast_1d(tau)[None, :]
    tempformelt = np.clip(t - temp_melt, 0, None).sum(axis=0)
    fac = 1 - (t - temp_all_solid) / (temp_all_liq - temp_all_solid)
    prcpsol = (np.asarray(prcp)[:, None] * np.clip(fac, 0, 1)).sum(axis=0)
    return tempformelt, prcpsol


def _direct_profile_nodes(temp, prcp, temp_melt, temp_all_solid, temp_all_liq):
    """Nodes of one period, the slow way: all time steps are evaluated at
    each temperature offset where one of them changes its slope."""
    x_melt = np.unique(temp_melt - temp)
    y_melt = _brute_force_climate(temp, prcp, x_melt, temp_melt,
                                  temp_all_solid, temp_all_liq)[0]
    wet = prcp > 0
    if not np.any(wet):
        return (x_melt, y_melt), (np.zeros(1), np.zeros(1))
    x_sol = np.unique(np.concatenate([temp_all_solid - temp[wet],
                                      temp_all_liq - temp[wet]]))
    y_sol = _brute_force_climate(temp, prcp, x_sol, temp_melt,
                                 temp_all_solid, temp_all_liq)[1]
    return (x_melt, y_melt), (x_sol, y_sol)


@pytest.mark.test_env("models_mb")
class TestMBProfiles:
    """The profiles give the same climate as the sum over all days."""

    temp_melt = -1.
    temp_all_solid = 0.
    temp_all_liq = 2.
    thresholds = (temp_melt, temp_all_solid, temp_all_liq)

    @pytest.fixture(scope='class')
    def forcing(self):
        """Two years of daily data (2000 is a leap year)."""
        rng = np.random.default_rng(42)
        dates = pd.date_range('1999-01-01', '2000-12-31', freq='D')
        years, months = dates.year.values, dates.month.values
        doy = dates.dayofyear.values
        # one decimal only: days with the same temperature are frequent, and
        # so are days where temp_all_solid of one day is temp_all_liq of
        # another one
        temp = np.round(-3 - 9 * np.cos(2 * np.pi * (doy - 20) / 365) +
                        rng.normal(0, 4, len(dates)), 1)
        temp[10] = temp[11]
        assert len(np.unique(temp)) < len(temp) / 2
        # dry days, and a completely dry month
        prcp = rng.gamma(0.8, 6, len(dates)) * (rng.random(len(dates)) > 0.4)
        prcp[(years == 1999) & (months == 8)] = 0
        assert np.sum(prcp == 0) > 250
        return temp, prcp, years, months

    @pytest.fixture(scope='class')
    def profiles(self, forcing):
        return massbalance.MBProfiles(*forcing, *self.thresholds)

    @pytest.fixture(scope='class')
    def tau(self):
        """Temperature offsets: within the nodes and far outside of them."""
        rng = np.random.default_rng(1)
        return np.concatenate([rng.uniform(-30, 30, 200), [-500., 500.]])

    def _periods(self, forcing, profiles):
        """Both kinds of periods, each with the days of all its periods."""
        temp, prcp, years, months = forcing
        out = []
        for periods, key in [(profiles.annual, years),
                             (profiles.monthly, years * 12 + months - 1)]:
            assert_allclose(periods.key, np.unique(key))
            out.append((periods, [key == k for k in periods.key]))
        return out

    def test_periods(self, forcing, profiles):
        temp, prcp, years, months = forcing

        annual, monthly = profiles.annual, profiles.monthly
        np.testing.assert_array_equal(annual.key, [1999, 2000])
        np.testing.assert_array_equal(annual.n_days, [365, 366])
        assert len(monthly.key) == 24
        np.testing.assert_array_equal(monthly.key[[0, -1]],
                                      [1999 * 12, 2000 * 12 + 11])
        # February in a normal and in a leap year
        np.testing.assert_array_equal(monthly.n_days[[1, 13]], [28, 29])
        assert profiles.month_key(2000, 2) == monthly.key[13]

        for periods, days in self._periods(forcing, profiles):
            for i, d in enumerate(days):
                assert periods.n_days[i] == d.sum()
                assert_allclose(periods.temp_mean[i], temp[d].mean(),
                                rtol=1e-12)
                assert_allclose(periods.prcp_sum[i], prcp[d].sum(), rtol=1e-12)

        assert (profiles.temp_melt, profiles.temp_all_solid,
                profiles.temp_all_liq) == self.thresholds

    def test_against_brute_force(self, forcing, profiles, tau):
        temp, prcp, years, months = forcing

        for periods, days in self._periods(forcing, profiles):
            for i, d in enumerate(days):
                ref_melt, ref_sol = _brute_force_climate(temp[d], prcp[d], tau,
                                                         *self.thresholds)
                assert_allclose(periods.melt.interp(i, tau), ref_melt,
                                rtol=1e-12, atol=1e-9)
                assert_allclose(periods.sol.interp(i, tau), ref_sol,
                                rtol=1e-12, atol=1e-9)

        # the same with the public methods
        for yr in [1999, 2000]:
            d = years == yr
            ref_melt, ref_sol = _brute_force_climate(temp[d], prcp[d], tau,
                                                     *self.thresholds)
            t, tmelt, p, psol = profiles.get_annual_climate(tau, yr)
            assert_allclose(t, temp[d].mean() + tau, rtol=1e-12)
            assert_allclose(tmelt, ref_melt, rtol=1e-12, atol=1e-9)
            assert_allclose(p, np.full(len(tau), prcp[d].sum()), rtol=1e-12)
            assert_allclose(psol, ref_sol, rtol=1e-12, atol=1e-9)
            for m in range(1, 13):
                d = (years == yr) & (months == m)
                ref_melt, ref_sol = _brute_force_climate(
                    temp[d], prcp[d], tau, *self.thresholds)
                t, tmelt, p, psol = profiles.get_monthly_climate(tau, yr, m)
                assert_allclose(t, temp[d].mean() + tau, rtol=1e-12)
                assert_allclose(tmelt, ref_melt, rtol=1e-12, atol=1e-9)
                assert_allclose(p, np.full(len(tau), prcp[d].sum()),
                                rtol=1e-12)
                assert_allclose(psol, ref_sol, rtol=1e-12, atol=1e-9)

        # a single offset, and the dry month
        t, tmelt, p, psol = profiles.get_monthly_climate(0.5, 1999, 8)
        assert t.shape == tmelt.shape == p.shape == psol.shape == (1,)
        assert p[0] == 0 and psol[0] == 0

    def test_against_direct_construction(self, forcing, profiles):
        temp, prcp, years, months = forcing

        for periods, days in self._periods(forcing, profiles):
            n_melt = n_sol = 0
            for i, d in enumerate(days):
                melt, sol = _direct_profile_nodes(temp[d], prcp[d],
                                                  *self.thresholds)
                for nodes, (x, y) in [(periods.melt, melt),
                                      (periods.sol, sol)]:
                    assert len(nodes[i][0]) == len(x)
                    assert_allclose(nodes[i][0], x, rtol=1e-12, atol=1e-12)
                    assert_allclose(nodes[i][1], y, rtol=1e-12, atol=1e-9)
                    assert np.all(np.diff(nodes[i][0]) > 0)
                n_melt += len(melt[0])
                n_sol += len(sol[0])
            assert len(periods.melt) == len(periods.sol) == len(days)
            assert len(periods.melt.x) == len(periods.melt.y) == n_melt
            assert len(periods.sol.x) == len(periods.sol.y) == n_sol
            # days with the same temperature share a node
            assert n_melt < len(temp)

        # the dry month has one node
        x, y = profiles.monthly.sol[7]
        np.testing.assert_array_equal(x, [0])
        np.testing.assert_array_equal(y, [0])
        with pytest.raises(IndexError):
            profiles.monthly.sol[24]

    def test_outside_of_nodes(self, forcing, profiles):
        temp, prcp, years, months = forcing

        for periods, days in self._periods(forcing, profiles):
            for i, d in enumerate(days):
                xm, ym = periods.melt[i]
                xs, ys = periods.sol[i]
                # cold side: no melt, all precipitation is solid
                cold = np.array([-1000., -100., xm[0] - 1e-3, xm[0]])
                np.testing.assert_array_equal(periods.melt.interp(i, cold), 0)
                cold = np.array([-1000., -100., xs[0] - 1e-3, xs[0]])
                np.testing.assert_array_equal(periods.sol.interp(i, cold),
                                              periods.prcp_sum[i])
                # warm side: all days melt, all precipitation is liquid
                warm = np.array([xm[-1], xm[-1] + 1e-3, 100., 1000.])
                assert_allclose(periods.melt.interp(i, warm),
                                np.sum(temp[d][:, None] + warm -
                                       self.temp_melt, axis=0), rtol=1e-12)
                assert_allclose(np.diff(periods.melt.interp(i, warm[-2:])),
                                900 * d.sum(), rtol=1e-12)
                warm = np.array([xs[-1], xs[-1] + 1e-3, 100., 1000.])
                assert_allclose(periods.sol.interp(i, warm), 0, atol=1e-9)
            # never negative, also not by round-off
            assert periods.melt.y.min() == 0
            assert periods.sol.y.min() >= 0

    @pytest.mark.parametrize('order', ['increasing', 'decreasing', 'unsorted',
                                       'single'])
    def test_interp_many(self, forcing, profiles, tau, order):
        if order == 'increasing':
            tau = np.sort(tau)
        elif order == 'decreasing':
            tau = np.sort(tau)[::-1]
        elif order == 'single':
            tau = tau[:1]

        rng = np.random.default_rng(3)
        for periods, days in self._periods(forcing, profiles):
            n = len(days)
            for nodes in [periods.melt, periods.sol]:
                ref = np.array([nodes.interp(i, tau) for i in range(n)])
                assert ref.shape == (n, len(tau))
                # all periods, some of them in another order (and twice),
                # and a single one
                for idx in [np.arange(n), rng.integers(0, n, 7), [n - 1]]:
                    out = nodes.interp_many(idx, tau)
                    assert out.shape == (len(idx), len(tau))
                    assert_allclose(out, ref[idx], rtol=1e-12, atol=1e-9)

        # the dry month: a period with a single node
        out = profiles.monthly.sol.interp_many([6, 7, 8], tau)
        np.testing.assert_array_equal(out[1], 0)
        assert out[0].max() > 0 and out[2].max() > 0

    def test_series(self, forcing, profiles, tau):
        temp, prcp, years, months = forcing

        tmelt, psol = profiles.get_annual_series(tau, [2000, 1999])
        assert tmelt.shape == psol.shape == (2, len(tau))
        for i, yr in enumerate([2000, 1999]):
            _, ref_melt, _, ref_sol = profiles.get_annual_climate(tau, yr)
            assert_allclose(tmelt[i], ref_melt, rtol=1e-12, atol=1e-9)
            assert_allclose(psol[i], ref_sol, rtol=1e-12, atol=1e-9)

        # the months of a "hydrological year" across the year boundary
        yrs = np.repeat([1999, 2000], [3, 9])
        mths = np.append(np.arange(10, 13), np.arange(1, 10))
        tmelt, psol = profiles.get_monthly_series(tau, yrs, mths)
        assert tmelt.shape == psol.shape == (12, len(tau))
        for i, (yr, m) in enumerate(zip(yrs, mths)):
            _, ref_melt, _, ref_sol = profiles.get_monthly_climate(tau, yr, m)
            assert_allclose(tmelt[i], ref_melt, rtol=1e-12, atol=1e-9)
            assert_allclose(psol[i], ref_sol, rtol=1e-12, atol=1e-9)

        # the months of a year add up to the year
        tmelt, psol = profiles.get_monthly_series(tau, np.full(12, 2000),
                                                  np.arange(1, 13))
        ref_melt, ref_sol = profiles.get_annual_series(tau, [2000])
        assert_allclose(tmelt.sum(axis=0), ref_melt[0], rtol=1e-12, atol=1e-9)
        assert_allclose(psol.sum(axis=0), ref_sol[0], rtol=1e-12, atol=1e-9)

        # one period only
        tmelt, psol = profiles.get_annual_series(tau, 2000)
        assert tmelt.shape == psol.shape == (1, len(tau))

        # periods which are not there
        with pytest.raises(ValueError, match='not available'):
            profiles.get_annual_climate(tau, 1998)
        with pytest.raises(ValueError, match='not available'):
            profiles.get_annual_series(tau, [2000, 2001])
        with pytest.raises(ValueError, match='not available'):
            profiles.get_monthly_climate(tau, 2001, 1)
        with pytest.raises(ValueError, match='not available'):
            profiles.get_monthly_series(tau, [1998, 1999], [12, 1])

    def test_wrong_input(self, forcing):
        temp, prcp, years, months = forcing
        with pytest.raises(InvalidParamsError, match='temp_all_liq'):
            massbalance.MBProfiles(temp, prcp, years, months, -1., 2., 2.)
        with pytest.raises(InvalidParamsError, match='same'):
            massbalance.MBProfiles(temp, prcp[:-1], years, months,
                                   *self.thresholds)
        with pytest.raises(InvalidParamsError, match='same'):
            massbalance.MBProfiles(temp, prcp, years[:-1], months,
                                   *self.thresholds)
        with pytest.raises(InvalidParamsError, match='same'):
            massbalance.MBProfiles([], [], [], [], *self.thresholds)
        # one invalid day would make all following periods invalid
        for i, value in [(0, np.nan), (0, np.inf), (1, np.nan), (1, -np.inf)]:
            data = [temp.copy(), prcp.copy()]
            data[i][400] = value
            with pytest.raises(InvalidParamsError, match='invalid'):
                massbalance.MBProfiles(*data, years, months, *self.thresholds)
        # and precipitation is not negative
        neg = prcp.copy()
        neg[10] = -1e-6
        with pytest.raises(InvalidParamsError, match='negative'):
            massbalance.MBProfiles(temp, neg, years, months, *self.thresholds)

    def test_special_input(self, forcing, profiles, tau):
        temp, prcp, years, months = forcing

        # the order of the days does not matter
        order = np.random.default_rng(5).permutation(len(temp))
        shuffled = massbalance.MBProfiles(temp[order], prcp[order],
                                          years[order], months[order],
                                          *self.thresholds)
        yrs, mths = np.full(12, 2000), np.arange(1, 13)
        assert_allclose(shuffled.get_monthly_series(tau, yrs, mths),
                        profiles.get_monthly_series(tau, yrs, mths),
                        rtol=1e-12, atol=1e-9)

        # a single day
        one = massbalance.MBProfiles([1.5], [3.], [2000], [6],
                                     *self.thresholds)
        ref = _brute_force_climate(np.array([1.5]), np.array([3.]), tau,
                                   *self.thresholds)
        assert_allclose(one.get_annual_series(tau, [2000]),
                        np.array(ref)[:, None, :], rtol=1e-12, atol=1e-12)
        assert_allclose(one.get_monthly_climate(tau, 2000, 6)[1::2], ref,
                        rtol=1e-12, atol=1e-12)

        # no precipitation at all
        dry = massbalance.MBProfiles(temp, prcp * 0, years, months,
                                     *self.thresholds)
        tmelt, psol = dry.get_annual_series(tau, [1999, 2000])
        np.testing.assert_array_equal(psol, 0)
        assert_allclose(tmelt, profiles.get_annual_series(tau, [1999, 2000])[0])

        # a single offset and a single period, as scalars
        tmelt, psol = profiles.get_annual_series(0.5, 2000)
        assert tmelt.shape == psol.shape == (1, 1)
        ref = profiles.get_annual_climate(0.5, 2000)
        assert_allclose([tmelt[0, 0], psol[0, 0]], [ref[1][0], ref[3][0]],
                        rtol=1e-12)
        tmelt, psol = profiles.get_monthly_series(0.5, 2000, 2)
        assert tmelt.shape == psol.shape == (1, 1)
        # offsets with more than one dimension are not supported
        with pytest.raises(ValueError, match='one-dimensional'):
            profiles.get_annual_series(tau.reshape(2, -1), [2000])

    def test_file_round_trip(self, profiles, tau, tmp_path):
        from oggm.utils import ncDataset

        assert profiles.attrs == {}
        fpath = str(tmp_path / 'profiles.nc')
        attrs = {'ref_hgt': 2252., 'climate_source': 'fake'}
        profiles.to_netcdf(fpath, attrs=attrs)

        def same(p1, p2):
            for name in ['key', 'n_days', 'temp_mean', 'prcp_sum']:
                a1, a2 = getattr(p1, name), getattr(p2, name)
                assert a1.dtype == a2.dtype
                np.testing.assert_array_equal(a1, a2)
            for q in ['melt', 'sol']:
                n1, n2 = getattr(p1, q), getattr(p2, q)
                for name in ['x', 'y', 'start']:
                    a1, a2 = getattr(n1, name), getattr(n2, name)
                    assert a1.dtype == a2.dtype
                    np.testing.assert_array_equal(a1, a2)
            np.testing.assert_array_equal(p1.melt.slope, p2.melt.slope)
            assert p1.sol.slope is None and p2.sol.slope is None

        for lazy in [True, False]:
            read = massbalance.MBProfiles.from_netcdf(fpath, lazy=lazy)
            assert read.attrs == attrs
            assert (read.temp_melt, read.temp_all_solid,
                    read.temp_all_liq) == self.thresholds
            same(read.annual, profiles.annual)
            ref = profiles.get_annual_series(tau, [1999, 2000])
            out = read.get_annual_series(tau, [1999, 2000])
            np.testing.assert_array_equal(out, ref)
            # the monthly profiles are read when needed
            assert (read._monthly is None) == lazy
            same(read.monthly, profiles.monthly)
            assert read._monthly is not None
            ref = profiles.get_monthly_climate(tau, 2000, 2)
            out = read.get_monthly_climate(tau, 2000, 2)
            np.testing.assert_array_equal(out, ref)

        # writing profiles which were read gives the same file content
        fpath2 = str(tmp_path / 'profiles_2.nc')
        massbalance.MBProfiles.from_netcdf(fpath).to_netcdf(
            fpath2, attrs=attrs)
        with ncDataset(fpath) as nc1, ncDataset(fpath2) as nc2:
            assert set(nc1.variables) == set(nc2.variables)
            assert len(nc1.variables) == 20
            for vn in nc1.variables:
                np.testing.assert_array_equal(nc1.variables[vn][:],
                                              nc2.variables[vn][:])
            assert ({k: nc1.getncattr(k) for k in nc1.ncattrs()} ==
                    {k: nc2.getncattr(k) for k in nc2.ncattrs()})

        # a file of another version is not read
        with ncDataset(fpath, 'a') as nc:
            nc.mb_profiles_version = 0
        with pytest.raises(InvalidWorkflowError, match='compute them again'):
            massbalance.MBProfiles.from_netcdf(fpath)


@pytest.mark.test_env("models_mb")
class TestMBProfilesTask:
    """The task writing the profiles of a daily climate file."""

    @pytest.fixture
    def gdir(self, hef_gdir, hef_daily_data, case_dir):
        """An own copy for each test: they add and change files."""
        gdir = tasks.copy_to_basedir(hef_gdir, base_dir=case_dir, setup='all')
        tasks.process_mb_profiles(gdir)
        return gdir

    @staticmethod
    def _fpath(gdir, name='climate_historical_daily'):
        return os.path.join(gdir.dir, f'mb_profiles_{name}.nc')

    def test_profiles(self, gdir):
        # one file, named after the climate file
        assert glob.glob(os.path.join(gdir.dir, 'mb_profiles*')) == [
            self._fpath(gdir)]
        assert massbalance._mb_profiles_filepath(gdir) == self._fpath(gdir)

        fp_clim = gdir.get_filepath('climate_historical', filesuffix='_daily')
        profiles = massbalance.MBProfiles.from_netcdf(self._fpath(gdir))
        assert profiles.temp_melt == 0
        assert profiles.temp_all_solid == gdir.settings['temp_all_solid']
        assert profiles.temp_all_liq == gdir.settings['temp_all_liq']
        np.testing.assert_array_equal(profiles.annual.key,
                                      np.arange(1901, 2020))
        assert len(profiles.monthly.key) == 119 * 12
        assert profiles.annual.n_days.sum() == 43464
        attrs = profiles.attrs
        with utils.ncDataset(fp_clim) as nc:
            assert attrs['ref_hgt'] == nc.ref_hgt
            assert attrs['climate_source'] == nc.climate_source
        assert attrs['climate_source'] == 'GSWP3_W5E5_daily'
        assert attrs['climate_filename'] == 'climate_historical'
        assert attrs['climate_input_filesuffix'] == '_daily'
        assert attrs['use_leap_years'] == 1
        assert attrs['oggm_version'] == oggm.__version__
        assert attrs['climate_file_size'] == os.path.getsize(fp_clim)
        assert_allclose(attrs['climate_file_mtime'], os.path.getmtime(fp_clim))
        assert massbalance._mb_profiles_fit_climate_file(attrs, fp_clim)

        # They give the climate of the daily model
        temp_bias, prcp_fac = -0.7, 1.8
        mb_mod = massbalance.DailyTIModel(gdir, settings_filesuffix='_daily',
                                          check_calib_params=False,
                                          temp_bias=temp_bias,
                                          prcp_fac=prcp_fac)
        heights = np.linspace(1500, 4500, 31)
        tau = temp_bias + mb_mod.grad[0] * (heights - attrs['ref_hgt'])
        for yr in [1901, 1960, 2000, 2019]:
            ref = mb_mod.get_annual_climate(heights, year=yr)
            t, tmelt, prcp, prcpsol = profiles.get_annual_climate(tau, yr)
            for r, o in zip(ref, [t, tmelt, prcp * prcp_fac,
                                  prcpsol * prcp_fac]):
                assert_allclose(o, r, rtol=1e-10, atol=1e-8)
            for m in [1, 2, 7, 12]:
                ref = mb_mod.get_monthly_climate(
                    heights, year=date_to_floatyear(yr, m))
                t, tmelt, prcp, prcpsol = profiles.get_monthly_climate(tau, yr,
                                                                       m)
                for r, o in zip(ref, [t, tmelt, prcp * prcp_fac,
                                      prcpsol * prcp_fac]):
                    assert_allclose(o, r, rtol=1e-10, atol=1e-8)

    def test_task(self, gdir):
        from oggm.utils import ncDataset

        def content():
            with ncDataset(self._fpath(gdir)) as nc:
                nc.set_auto_mask(False)
                return ({k: nc.variables[k][:] for k in nc.variables},
                        {k: nc.getncattr(k) for k in nc.ncattrs()})

        # Running it again changes nothing
        ref_vars, ref_attrs = content()
        assert len(ref_vars) == 20
        tasks.process_mb_profiles(gdir)
        workflow.execute_entity_task(tasks.process_mb_profiles, [gdir])
        out_vars, out_attrs = content()
        assert out_attrs == ref_attrs
        for k in ref_vars:
            np.testing.assert_array_equal(out_vars[k], ref_vars[k])

        # also with multiprocessing
        os.remove(self._fpath(gdir))
        cfg.PARAMS['use_multiprocessing'] = True
        cfg.PARAMS['mp_processes'] = 2
        workflow.execute_entity_task(tasks.process_mb_profiles, [gdir])
        cfg.PARAMS['use_multiprocessing'] = False
        out_vars, out_attrs = content()
        assert out_attrs == ref_attrs
        for k in ref_vars:
            np.testing.assert_array_equal(out_vars[k], ref_vars[k])

        # Other thresholds give other profiles, in the same file
        ModelSettings(gdir, filesuffix='_cold', parent_filesuffix='')
        gdir.settings_filesuffix = '_cold'
        gdir.settings['temp_all_solid'] = -1.
        gdir.settings['temp_all_liq'] = 3.
        gdir.settings_filesuffix = ''
        tasks.process_mb_profiles(gdir, settings_filesuffix='_cold',
                                  temp_melt=-1.5, use_leap_years=True)
        out_vars, out_attrs = content()
        assert (out_attrs['temp_melt'], out_attrs['temp_all_solid'],
                out_attrs['temp_all_liq']) == (-1.5, -1., 3.)
        assert_allclose(out_vars['annual_melt_x'],
                        ref_vars['annual_melt_x'] - 1.5)
        # the solid precipitation of a year starts to decrease at
        # temp_all_solid - (temperature of its warmest wet day) and is zero
        # from temp_all_liq - (temperature of its coldest wet day) on
        s_ref = ref_vars['annual_sol_start']
        s_out = out_vars['annual_sol_start']
        assert_allclose(out_vars['annual_sol_x'][s_out[:-1]],
                        ref_vars['annual_sol_x'][s_ref[:-1]] - 1)
        assert_allclose(out_vars['annual_sol_x'][s_out[1:] - 1],
                        ref_vars['annual_sol_x'][s_ref[1:] - 1] + 1)
        np.testing.assert_array_equal(out_vars['annual_prcp_sum'],
                                      ref_vars['annual_prcp_sum'])
        assert glob.glob(os.path.join(gdir.dir, 'mb_profiles*')) == [
            self._fpath(gdir)]

    def test_other_climate_files(self, gdir):
        ref = massbalance.MBProfiles.from_netcdf(self._fpath(gdir))

        # another filesuffix
        tasks.process_gswp3_w5e5_data(gdir, daily=True, y0=2000, y1=2009,
                                      output_filesuffix='_short')
        tasks.process_mb_profiles(gdir, input_filesuffix='_daily_short')
        fp = self._fpath(gdir, 'climate_historical_daily_short')
        assert os.path.exists(fp)
        assert massbalance._mb_profiles_filepath(
            gdir, input_filesuffix='_daily_short') == fp
        short = massbalance.MBProfiles.from_netcdf(fp)
        np.testing.assert_array_equal(short.annual.key, np.arange(2000, 2010))
        assert short.attrs['climate_input_filesuffix'] == '_daily_short'
        tau = np.linspace(-10, 10, 21)
        assert_allclose(short.get_annual_series(tau, [2000, 2009]),
                        ref.get_annual_series(tau, [2000, 2009]),
                        rtol=1e-10, atol=1e-8)

        # another file
        fp_clim = gdir.get_filepath('gcm_data', filesuffix='_fake_daily')
        shutil.copyfile(gdir.get_filepath('climate_historical',
                                          filesuffix='_daily_short'), fp_clim)
        with utils.ncDataset(fp_clim, 'a') as nc:
            nc.climate_source = 'FAKE-GCM_ssp585'
        tasks.process_mb_profiles(gdir, filename='gcm_data',
                                  input_filesuffix='_fake_daily')
        fp = self._fpath(gdir, 'gcm_data_fake_daily')
        assert massbalance._mb_profiles_filepath(
            gdir, filename='gcm_data', input_filesuffix='_fake_daily') == fp
        gcm = massbalance.MBProfiles.from_netcdf(fp)
        assert gcm.attrs['climate_source'] == 'FAKE-GCM_ssp585'
        assert gcm.attrs['climate_filename'] == 'gcm_data'
        assert massbalance._mb_profiles_fit_climate_file(gcm.attrs, fp_clim)
        np.testing.assert_array_equal(gcm.annual.melt.y, short.annual.melt.y)

        # each climate file has its own profiles, the first ones are as before
        assert len(glob.glob(os.path.join(gdir.dir, 'mb_profiles*'))) == 3
        out = massbalance.MBProfiles.from_netcdf(self._fpath(gdir))
        assert out.attrs == ref.attrs
        np.testing.assert_array_equal(out.annual.sol.y, ref.annual.sol.y)

    def test_fit_climate_file(self, gdir, case_dir):
        fit = massbalance._mb_profiles_fit_climate_file
        fp_clim = gdir.get_filepath('climate_historical', filesuffix='_daily')
        attrs = massbalance.MBProfiles.from_netcdf(self._fpath(gdir)).attrs
        assert fit(attrs, fp_clim)

        # Copies of the directory keep the profiles valid
        for setup in ['run', 'inversion', 'all']:
            base_dir = os.path.join(case_dir, 'copy_' + setup)
            new_gdir = tasks.copy_to_basedir(gdir, base_dir=base_dir,
                                             setup=setup)
            assert os.path.exists(self._fpath(new_gdir))
            assert fit(
                massbalance.MBProfiles.from_netcdf(self._fpath(new_gdir)).attrs,
                new_gdir.get_filepath('climate_historical',
                                      filesuffix='_daily'))
        # ... and so does a tar file
        base_dir = os.path.join(case_dir, 'from_tar')
        utils.gdir_to_tar(gdir, base_dir=base_dir, delete=False)
        new_gdir = oggm.GlacierDirectory(gdir.rgi_id, base_dir=base_dir,
                                         from_tar=True)
        assert new_gdir.dir != gdir.dir
        assert fit(
            massbalance.MBProfiles.from_netcdf(self._fpath(new_gdir)).attrs,
            new_gdir.get_filepath('climate_historical', filesuffix='_daily'))

        # The time of the file only has to fit within two seconds
        mtime = os.path.getmtime(fp_clim)
        os.utime(fp_clim, (mtime + 1.5, mtime + 1.5))
        assert fit(attrs, fp_clim)
        os.utime(fp_clim, (mtime - 1.5, mtime - 1.5))
        assert fit(attrs, fp_clim)
        os.utime(fp_clim, (mtime + 10, mtime + 10))
        assert not fit(attrs, fp_clim)
        os.utime(fp_clim, (mtime - 10, mtime - 10))
        assert not fit(attrs, fp_clim)
        os.utime(fp_clim, (mtime, mtime))
        assert fit(attrs, fp_clim)

        # A new climate file needs new profiles
        tasks.process_gswp3_w5e5_data(gdir, daily=True, y0=1950)
        assert not fit(attrs, fp_clim)
        # the profiles in the directory are the old ones, until the task
        # is run again
        assert not fit(
            massbalance.MBProfiles.from_netcdf(self._fpath(gdir)).attrs,
            fp_clim)
        tasks.process_mb_profiles(gdir)
        new_attrs = massbalance.MBProfiles.from_netcdf(
            self._fpath(gdir)).attrs
        assert fit(new_attrs, fp_clim)
        # also if it was written at the same time
        os.utime(fp_clim, (mtime, mtime))
        assert not fit(attrs, fp_clim)

        # No climate file, or profiles which know nothing about it
        os.remove(fp_clim)
        assert not fit(new_attrs, fp_clim)
        assert not fit({}, self._fpath(gdir))
        assert not fit({'climate_file_size': 1}, self._fpath(gdir))

    def test_wrong_climate_files(self, gdir):
        from oggm.utils import ncDataset

        # no file
        with pytest.raises(InvalidWorkflowError, match='does not exist'):
            tasks.process_mb_profiles(gdir, input_filesuffix='_not_there')
        # monthly data
        with pytest.raises(InvalidWorkflowError, match='full calendar years'):
            tasks.process_mb_profiles(gdir, input_filesuffix='')
        # a calendar without leap years is not what the file has
        with pytest.raises(InvalidWorkflowError, match='full calendar years'):
            tasks.process_mb_profiles(gdir, use_leap_years=False)

        # not full years
        fp_clim = gdir.get_filepath('climate_historical', filesuffix='_daily')
        with xr.open_dataset(fp_clim) as ds:
            ds = ds.isel(time=slice(0, -10)).load()
        gdir.write_climate_file(ds.time.values, ds.prcp.values, ds.temp.values,
                                ds.ref_hgt, ds.ref_pix_lon, ds.ref_pix_lat,
                                source='cut', filesuffix='_daily_cut',
                                daily=True)
        with pytest.raises(InvalidWorkflowError, match='full calendar years'):
            tasks.process_mb_profiles(gdir, input_filesuffix='_daily_cut')
        # the check can be switched off: the last year (and month) then
        # only has the days of the file
        tasks.process_mb_profiles(gdir, input_filesuffix='_daily_cut',
                                  check_climate_data=False)
        fp_cut = self._fpath(gdir, 'climate_historical_daily_cut')
        cut = massbalance.MBProfiles.from_netcdf(fp_cut)
        ref = massbalance.MBProfiles.from_netcdf(self._fpath(gdir))
        np.testing.assert_array_equal(cut.annual.key, ref.annual.key)
        np.testing.assert_array_equal(cut.annual.n_days[:-1],
                                      ref.annual.n_days[:-1])
        assert cut.annual.n_days[-1] == 355
        assert cut.monthly.n_days[-1] == 21
        tau = np.linspace(-10, 10, 21)
        assert_allclose(cut.get_annual_series(tau, [1901, 2018]),
                        ref.get_annual_series(tau, [1901, 2018]),
                        rtol=1e-10, atol=1e-8)
        os.remove(fp_cut)

        # invalid values
        for vn, value, match in [('temp', np.nan, 'invalid'),
                                 ('prcp', np.nan, 'invalid'),
                                 ('prcp', -1., 'negative')]:
            fp_bad = gdir.get_filepath('climate_historical',
                                       filesuffix='_daily_bad')
            shutil.copyfile(fp_clim, fp_bad)
            with ncDataset(fp_bad, 'a') as nc:
                nc.variables[vn][1000] = value
            with pytest.raises(InvalidParamsError, match=match):
                tasks.process_mb_profiles(gdir, input_filesuffix='_daily_bad')
        # the failed calls have written nothing
        assert glob.glob(os.path.join(gdir.dir, 'mb_profiles*')) == [
            self._fpath(gdir)]


@pytest.mark.test_env("models_mb")
class TestDailyTIModelWithProfiles:
    """The DailyTIModel with the mass balance profiles gives the same as the
    computation from all the days (``use_mb_profiles=False``)."""

    # mass balance (m of ice per second) and climate (K, K day, kg m-2)
    kw_mb = dict(rtol=1e-9, atol=1e-17)
    kw_clim = dict(rtol=1e-9, atol=1e-8)
    kw_model = dict(settings_filesuffix='_daily', check_calib_params=False)

    @pytest.fixture
    def gdir(self, hef_gdir, hef_daily_data, case_dir):
        """An own copy for each test: they add and change files."""
        gdir = tasks.copy_to_basedir(hef_gdir, base_dir=case_dir, setup='all')
        tasks.process_mb_profiles(gdir)
        # the settings of the daily model: with the profiles
        gdir.settings_filesuffix = '_daily'
        gdir.settings['use_mb_profiles'] = True
        gdir.settings_filesuffix = ''
        return gdir

    def _models(self, gdir, **kwargs):
        """The model with the profiles, and the one without."""
        kwargs = {**self.kw_model, **kwargs}
        return (massbalance.DailyTIModel(gdir, use_mb_profiles=True,
                                         **kwargs),
                massbalance.DailyTIModel(gdir, use_mb_profiles=False,
                                         **kwargs))

    def test_keyword_and_settings(self, gdir):
        DailyTIModel = massbalance.DailyTIModel
        # The default is the one of the settings, and of the parameter file
        # if the settings do not have it
        assert cfg.PARAMS['use_mb_profiles'] is False
        mod = DailyTIModel(gdir, check_calib_params=False)
        assert mod.use_mb_profiles is False
        assert mod.profiles is None
        mod = DailyTIModel(gdir, **self.kw_model)
        assert mod.use_mb_profiles is True
        assert mod.profiles is not None
        # (a build parameter, recorded in the directory by the model above:
        # another value needs its own settings file)
        gdir.create_new_settings('_profiles', data={'use_mb_profiles': True})
        assert DailyTIModel(gdir, settings_filesuffix='_profiles',
                            check_calib_params=False).profiles is not None
        # The keyword decides
        mod = DailyTIModel(gdir, use_mb_profiles=False, **self.kw_model)
        assert mod.profiles is None
        mod = DailyTIModel(gdir, check_calib_params=False,
                           use_mb_profiles=True)
        assert mod.profiles is not None
        assert '- use_mb_profiles: True' in repr(mod)
        # also through other models and tasks
        mod = massbalance.MultipleFlowlineMassBalance(
            gdir, mb_model_class=DailyTIModel, use_inversion_flowlines=True,
            **self.kw_model)
        assert all(m.profiles is not None for m in mod.flowline_mb_models)
        mod = massbalance.ConstantMassBalance(
            gdir, mb_model_class=DailyTIModel, y0=1985,
            check_calib_params=False)
        assert mod.mbmod.profiles is None
        # other models do not have it
        assert not hasattr(massbalance.MonthlyTIModel(gdir),
                           'use_mb_profiles')

    @staticmethod
    def _heights(gdir):
        """The heights of the glacier, and far below and above it."""
        h, w = gdir.get_inversion_flowline_hw()
        return np.concatenate([h, np.linspace(9000, -2000, 23)]), h, w

    def _check(self, mod, ref, heights, years, months=(1, 2, 7, 12)):
        """Annual and monthly mass balance and climate of some years."""
        for yr in years:
            calls = [('get_annual_mb', 'get_annual_climate', yr)]
            calls += [('get_monthly_mb', 'get_monthly_climate',
                       date_to_floatyear(int(np.floor(yr)), m))
                      for m in months]
            for get_mb, get_climate, y in calls:
                out = getattr(mod, get_mb)(heights, year=y, add_climate=True)
                exp = getattr(ref, get_mb)(heights, year=y, add_climate=True)
                assert len(out) == len(exp) == 5
                assert_allclose(out[0], exp[0], **self.kw_mb)
                for o, e in zip(out[1:], exp[1:]):
                    assert o.shape == e.shape == (len(heights),)
                    assert_allclose(o, e, **self.kw_clim)
                assert_allclose(getattr(mod, get_mb)(heights, year=y),
                                exp[0], **self.kw_mb)
                for o, e in zip(getattr(mod, get_climate)(heights, year=y),
                                exp[1:]):
                    assert_allclose(o, e, **self.kw_clim)

    def test_mb_and_climate(self, gdir):
        mod, ref = self._models(gdir)
        assert isinstance(mod.profiles, massbalance.MBProfiles)
        assert ref.profiles is None
        for k in ['ys', 'ye', 'ys_float', 'ye_float', 'ref_hgt',
                  'climate_source']:
            assert getattr(mod, k) == getattr(ref, k)
        assert (mod.ys, mod.ye) == (1901, 2019)
        heights, h, w = self._heights(gdir)

        self._check(mod, ref, heights, list(range(1901, 2020, 10)) + [2019])
        # float years, lists of heights
        self._check(mod, ref, list(heights), [1950.4, 2000.99])

        # other parameters on the same models, and back
        params = ['melt_f', 'temp_bias', 'prcp_fac', 'bias']
        orig = [getattr(mod, k) for k in params]
        for values in [(3., -2.5, 0.7, 0.), (9., 1.3, 3.1, 250.),
                       (5., 0., 1., -100.), orig]:
            for m in (mod, ref):
                for k, v in zip(params, values):
                    setattr(m, k, v)
            self._check(mod, ref, heights, [1901, 1988, 2019])
        with pytest.raises(InvalidParamsError, match='above zero'):
            mod.prcp_fac = -1
        assert mod.prcp_fac == orig[2]

        # the daily climate file was never needed
        assert not mod._climate_series_loaded
        assert ref._climate_series_loaded

    def test_series_and_specific_mb(self, gdir, monkeypatch):
        mod, ref = self._models(gdir, bias=120.)
        for res in ['annual', 'monthly']:
            assert mod.has_fast_mb_series(res)
            assert not ref.has_fast_mb_series(res)
        assert not mod.has_fast_mb_series('daily')
        heights, h, w = self._heights(gdir)
        fls = gdir.read_store('inversion_flowlines')

        # annual series
        years = np.arange(1901, 2020)
        out = mod.get_annual_mb_series(heights, years)
        assert out.shape == (len(heights), len(years))
        assert_allclose(out[:, ::7], ref.get_annual_mb_series(heights,
                                                              years[::7]),
                        **self.kw_mb)
        for i in [0, 50, 118]:
            assert_allclose(out[:, i],
                            mod.get_annual_mb(heights, year=years[i]),
                            rtol=1e-12, atol=1e-20)
        # float years in any order, a single year and a single height
        yrs = [2003.7, 1950., 1950.2, 1999.]
        assert_allclose(mod.get_annual_mb_series(heights, yrs),
                        ref.get_annual_mb_series(heights, yrs), **self.kw_mb)
        assert mod.get_annual_mb_series(2500., 2000).shape == (1, 1)

        # monthly series: hydrological years, across the calendar years
        # and with the first one of the record
        myears = massbalance._hydro_year_monthly_floatyears(
            [1902, 1950, 2000, 2019], 10)
        out = mod.get_monthly_mb_series(heights, myears.ravel())
        assert out.shape == (len(heights), myears.size)
        assert_allclose(out, ref.get_monthly_mb_series(heights,
                                                       myears.ravel()),
                        **self.kw_mb)
        assert_allclose(out[:, 5],
                        mod.get_monthly_mb(heights, year=myears.ravel()[5]),
                        rtol=1e-12, atol=1e-20)

        # in chunks of time it is the same
        monkeypatch.setattr(massbalance, '_MB_SERIES_CHUNK_SIZE',
                            3 * len(heights))
        np.testing.assert_array_equal(
            mod.get_annual_mb_series(heights, years[:20]),
            mod.get_annual_mb_series(heights, years)[:, :20])
        np.testing.assert_array_equal(
            mod.get_monthly_mb_series(heights, myears.ravel()), out)
        monkeypatch.undo()

        # specific mass balance (mm w.e.), annual and monthly
        kw = dict(rtol=1e-9, atol=1e-6)
        assert_allclose(mod.get_specific_mb(h, w, year=years[::5]),
                        ref.get_specific_mb(h, w, year=years[::5]), **kw)
        assert_allclose(mod.get_specific_mb(fls=fls, year=years[::5]),
                        ref.get_specific_mb(fls=fls, year=years[::5]), **kw)
        assert_allclose(mod.get_specific_mb(h, w, year=2000),
                        ref.get_specific_mb(h, w, year=2000), **kw)
        smb, smb_ref = [
            m.get_specific_mb(fls=fls, year=myears.ravel(),
                              time_resolution='monthly').reshape(myears.shape)
            for m in (mod, ref)]
        assert_allclose(smb, smb_ref, **kw)
        # the hydrological years
        assert_allclose(smb.sum(axis=1), smb_ref.sum(axis=1), **kw)

        # equilibrium line altitude
        assert_allclose(mod.get_ela(year=[1950, 2003]),
                        ref.get_ela(year=[1950, 2003]), atol=1e-3)
        assert not mod._climate_series_loaded

    @pytest.mark.parametrize('case', ['prcp_gradient', 'lapserates', 'both'])
    def test_gradients(self, gdir, case):
        """Precipitation gradient and monthly lapse rates."""
        kwargs = dict(bias=80.)
        if case != 'lapserates':
            # with the reduction at the top of the glacier
            kwargs['prcp_default_gradient'] = 3e-4
        if case != 'prcp_gradient':
            clim = -0.0065 + 0.002 * np.cos(np.arange(12) / 12 * 2 * np.pi)
            gdir.settings_filesuffix = '_daily'
            gdir.settings['temp_lapserates_clim'] = clim.tolist()
            gdir.settings_filesuffix = ''
            kwargs['temp_use_lapserates_clim'] = True
        mod, ref = self._models(gdir, **kwargs)
        plain = massbalance.DailyTIModel(gdir, bias=80., **self.kw_model)
        heights, h, w = self._heights(gdir)
        fls = gdir.read_store('inversion_flowlines')

        # it matters
        assert not np.allclose(mod.get_annual_mb(h, year=2000),
                               plain.get_annual_mb(h, year=2000), rtol=1e-3)
        self._check(mod, ref, heights, [1901, 1988, 2019.3],
                    months=range(1, 13))

        # the series, twice (the second one from the cache), and with
        # another temperature bias
        years = np.arange(1980, 2020)
        myears = massbalance._hydro_year_monthly_floatyears([1902, 2019], 10)
        myears = myears.ravel()
        for temp_bias in [mod.temp_bias, mod.temp_bias, -1.3]:
            mod.temp_bias = ref.temp_bias = temp_bias
            out = mod.get_annual_mb_series(heights, years)
            assert_allclose(out[:, ::7],
                            ref.get_annual_mb_series(heights, years[::7]),
                            **self.kw_mb)
            assert_allclose(out[:, 3],
                            mod.get_annual_mb(heights, year=years[3]),
                            rtol=1e-12, atol=1e-20)
            out = mod.get_monthly_mb_series(heights, myears)
            assert_allclose(out, ref.get_monthly_mb_series(heights, myears),
                            **self.kw_mb)
            assert_allclose(out[:, 5],
                            mod.get_monthly_mb(heights, year=myears[5]),
                            rtol=1e-12, atol=1e-20)
            kw = dict(rtol=1e-9, atol=1e-6)
            assert_allclose(mod.get_specific_mb(fls=fls, year=years[::5]),
                            ref.get_specific_mb(fls=fls, year=years[::5]),
                            **kw)
            assert_allclose(
                mod.get_specific_mb(h, w, year=myears,
                                    time_resolution='monthly'),
                ref.get_specific_mb(h, w, year=myears,
                                    time_resolution='monthly'), **kw)
        assert len(mod._mb_series_cache) > 0
        assert not mod._climate_series_loaded

        # The daily series are read later, when another settings file can
        # be the one of the gdir: same lapse rates, same period
        mod.ys = ref.ys = 1950
        gdir.settings_filesuffix = ''
        myr = date_to_floatyear(2000, 7, 15)
        assert_allclose(mod.get_daily_mb(heights, year=myr),
                        ref.get_daily_mb(heights, year=myr), **self.kw_mb)
        assert mod._climate_series_loaded
        np.testing.assert_array_equal(mod.grad, ref.grad)
        assert mod.ys == 1950

        if case == 'both':
            # a climate file without the last 45 days: the last year has
            # no December
            with xr.open_dataset(gdir.get_filepath(
                    'climate_historical', filesuffix='_daily')) as ds:
                ds = ds.sel(time=slice('2015', None))
                ds = ds.isel(time=slice(0, -45)).load()
            gdir.write_climate_file(ds.time.values, ds.prcp.values,
                                    ds.temp.values, ds.ref_hgt,
                                    ds.ref_pix_lon, ds.ref_pix_lat,
                                    source='cut', filesuffix='_daily_cut',
                                    daily=True)
            tasks.process_mb_profiles(gdir, input_filesuffix='_daily_cut',
                                      check_climate_data=False)
            mod, ref = self._models(gdir, input_filesuffix='_daily_cut',
                                    check_climate_data=False, **kwargs)
            yrs = [2018, 2019]
            assert_allclose(mod.get_annual_mb_series(h, yrs),
                            ref.get_annual_mb_series(h, yrs), **self.kw_mb)
            assert_allclose(mod.get_annual_mb(h, year=2019),
                            ref.get_annual_mb(h, year=2019), **self.kw_mb)

        if case == 'lapserates':
            # they have to be there
            gdir.settings_filesuffix = '_daily'
            gdir.settings['temp_lapserates_clim'] = None
            gdir.settings_filesuffix = ''
            with pytest.raises(InvalidWorkflowError,
                               match='process_lapserates_clim'):
                self._models(gdir, **kwargs)

    def test_local_factors(self, gdir):
        """The local factors of the flowlines (with precipitation gradient)."""
        gdir.settings_filesuffix = '_daily'
        gdir.settings['use_local_prcp_factors'] = True
        gdir.settings['use_local_melt_f_factors'] = True
        gdir.settings_filesuffix = ''
        mod, ref = self._models(gdir, bias=80., prcp_default_gradient=3e-4)
        fls = gdir.read_store('inversion_flowlines')
        for fl in fls:
            fl.local_prcp_factors = np.linspace(1.5, 0.7, fl.nx)
            fl.local_melt_f_factors = np.linspace(1, 0.4, fl.nx)
        fl_id = len(fls) - 1
        h = fls[fl_id].surface_h
        kw_fl = dict(fl_id=fl_id, fls=fls)

        for yr, get_mb in [(1950, 'get_annual_mb'), (2000.5, 'get_annual_mb'),
                           (1950, 'get_monthly_mb'),
                           (2000.5, 'get_monthly_mb')]:
            out = getattr(mod, get_mb)(h, year=yr, add_climate=True, **kw_fl)
            exp = getattr(ref, get_mb)(h, year=yr, add_climate=True, **kw_fl)
            assert_allclose(out[0], exp[0], **self.kw_mb)
            for o, e in zip(out[1:], exp[1:]):
                assert_allclose(o, e, **self.kw_clim)
            # heights alone are just heights
            no_fl = getattr(mod, get_mb)(h, year=yr)
            assert_allclose(no_fl, getattr(ref, get_mb)(h, year=yr),
                            **self.kw_mb)
            assert not np.allclose(out[0], no_fl, rtol=1e-3, atol=0)

        # the series
        years = np.arange(1990, 2003)
        myears = massbalance._hydro_year_monthly_floatyears([1995, 2019], 10)
        myears = myears.ravel()
        for get_series, get_mb, yrs in [
                ('get_annual_mb_series', 'get_annual_mb', years),
                ('get_monthly_mb_series', 'get_monthly_mb', myears)]:
            out = getattr(mod, get_series)(h, yrs, **kw_fl)
            assert_allclose(out, getattr(ref, get_series)(h, yrs, **kw_fl),
                            **self.kw_mb)
            for i in [0, 7]:
                assert_allclose(out[:, i],
                                getattr(mod, get_mb)(h, year=yrs[i], **kw_fl),
                                rtol=1e-12, atol=1e-20)
            no_fl = getattr(mod, get_series)(h, yrs)
            assert_allclose(no_fl, getattr(ref, get_series)(h, yrs),
                            **self.kw_mb)
            assert not np.allclose(out, no_fl, rtol=1e-3, atol=0)

        # the specific mass balance of the flowlines (as the calibration)
        kw = dict(rtol=1e-9, atol=1e-6)
        smb = mod.get_specific_mb(fls=fls, year=years)
        assert_allclose(smb, ref.get_specific_mb(fls=fls, year=years), **kw)
        mbmod = massbalance.MultipleFlowlineMassBalance(
            gdir, fls=fls, mb_model_class=massbalance.DailyTIModel,
            bias=80., prcp_default_gradient=3e-4, **self.kw_model)
        assert all(m.profiles is not None for m in mbmod.flowline_mb_models)
        assert_allclose(mbmod.get_specific_mb(year=years), smb, **kw)
        for fl in fls:
            fl.local_prcp_factors = fl.local_melt_f_factors = None
        assert np.all(np.abs(mod.get_specific_mb(fls=fls, year=years) - smb)
                      > 50)
        assert not mod._climate_series_loaded

    def test_period_and_repeat(self, gdir):
        heights, h, w = self._heights(gdir)
        mod, ref = self._models(gdir, ys=1950, ye=1980)
        for k in ['ys', 'ye', 'ys_float', 'ye_float']:
            assert getattr(mod, k) == getattr(ref, k)
        assert (mod.ys, mod.ye) == (1950, 1980)
        self._check(mod, ref, heights, [1950, 1965, 1980])
        for m in (mod, ref):
            assert m.is_year_valid(1950) and m.is_year_valid(1980.5)
            assert not m.is_year_valid(1949.9) and not m.is_year_valid(1981)
            for yr in [1949, 1981]:
                with pytest.raises(ValueError, match='valid time bounds'):
                    m.get_annual_mb(heights, year=yr)
                with pytest.raises(ValueError, match='valid time bounds'):
                    m.get_monthly_mb(heights, year=yr)
                with pytest.raises(ValueError, match='valid time bounds'):
                    m.get_annual_mb_series(heights, [1960, yr])
                with pytest.raises(ValueError, match='valid time bounds'):
                    m.get_monthly_mb_series(heights, [1960, yr])

        mod, ref = self._models(gdir, ys=1950, ye=1980, repeat=True)
        yrs = [1901, 1949, 1950, 1981, 2012, 2100]
        self._check(mod, ref, heights, yrs)
        assert_allclose(mod.get_annual_mb_series(heights, yrs),
                        ref.get_annual_mb_series(heights, yrs), **self.kw_mb)
        myrs = date_to_floatyear(yrs, [1, 2, 3, 10, 11, 12])
        assert_allclose(mod.get_monthly_mb_series(heights, myrs),
                        ref.get_monthly_mb_series(heights, myrs),
                        **self.kw_mb)
        assert_allclose(mod.get_specific_mb(h, w, year=yrs),
                        ref.get_specific_mb(h, w, year=yrs),
                        rtol=1e-9, atol=1e-6)

    def test_climate_file_is_read_when_needed(self, gdir, monkeypatch):
        heights, h, w = self._heights(gdir)
        reads = []
        read_climate_file = massbalance.DailyTIModel._read_climate_file

        def count(self, *args):
            reads.append(1)
            return read_climate_file(self, *args)

        monkeypatch.setattr(massbalance.DailyTIModel, '_read_climate_file',
                            count)

        # Monthly and annual values do not need the daily climate file
        mod = massbalance.DailyTIModel(gdir, **self.kw_model)
        mod.get_annual_mb(heights, year=2000)
        mod.get_monthly_mb(heights, year=2000.5, add_climate=True)
        mod.get_annual_mb_series(heights, [1990, 2000])
        mod.get_monthly_mb_series(heights, [1990.2, 2000])
        mod.get_specific_mb(h, w, year=np.arange(1990, 2000))
        mod.get_ela(year=2000)
        mod.temp_bias = 0.8
        mod.prcp_fac = 1.7
        repr(mod)
        assert reads == []
        assert not mod._climate_series_loaded

        # Daily values do, and the parameters set before are used
        myr = date_to_floatyear(2000, 6, 15)
        out = mod.get_daily_mb(heights, year=myr, add_climate=True)
        assert reads == [1]
        assert mod._climate_series_loaded
        ref = massbalance.DailyTIModel(gdir, use_mb_profiles=False,
                                       temp_bias=0.8, prcp_fac=1.7,
                                       **self.kw_model)
        assert reads == [1, 1]
        for o, e in zip(out, ref.get_daily_mb(heights, year=myr,
                                              add_climate=True)):
            np.testing.assert_array_equal(o, e)
        for k in ['temp', 'prcp', 'grad', 'years', 'months', 'days']:
            np.testing.assert_array_equal(getattr(mod, k), getattr(ref, k))
        self._check(mod, ref, heights, [2000])

        # Parameters set afterwards change both the daily series and the
        # monthly and annual values
        for m in (mod, ref):
            m.temp_bias = -1.2
            m.prcp_fac = 2.2
        assert_allclose(mod.temp, ref.temp, rtol=0, atol=1e-12)
        assert_allclose(mod.prcp, ref.prcp, rtol=1e-12)
        for o, e in zip(mod.get_daily_climate(heights, year=myr),
                        ref.get_daily_climate(heights, year=myr)):
            assert_allclose(o, e, rtol=1e-12, atol=1e-12)
        self._check(mod, ref, heights, [1901, 2000])
        assert reads == [1, 1]
        exp = mod.get_annual_mb(heights, year=2000)

        # Without daily climate file the profiles are enough for monthly
        # and annual values
        os.remove(gdir.get_filepath('climate_historical',
                                    filesuffix='_daily'))
        mod = massbalance.DailyTIModel(gdir, temp_bias=-1.2, prcp_fac=2.2,
                                       **self.kw_model)
        assert_allclose(mod.get_annual_mb(heights, year=2000), exp,
                        rtol=1e-12, atol=1e-20)
        mod.get_monthly_mb(heights, year=2000.5)
        with pytest.raises(InvalidWorkflowError, match='does not exist'):
            mod.get_daily_mb(heights, year=myr)
        with pytest.raises(InvalidWorkflowError, match='does not exist'):
            mod.years
        assert reads == [1, 1]

    def test_profiles_have_to_fit(self, gdir):
        heights, h, w = self._heights(gdir)
        kw = self.kw_model
        fp = massbalance._mb_profiles_filepath(gdir)
        fp_clim = gdir.get_filepath('climate_historical', filesuffix='_daily')
        DailyTIModel = massbalance.DailyTIModel

        # Other thresholds than the ones of the profiles
        with pytest.raises(InvalidWorkflowError,
                           match='temp_melt=0.0, but the model uses '
                                 'temp_melt=-1.0'):
            DailyTIModel(gdir, temp_melt=-1., **kw)
        gdir.settings_filesuffix = '_daily'
        gdir.settings['temp_all_liq'] = 3.
        with pytest.raises(InvalidWorkflowError,
                           match='temp_all_liq=2.0, but the model uses '
                                 'temp_all_liq=3.0'):
            DailyTIModel(gdir, **kw)
        with pytest.raises(InvalidWorkflowError, match='use_leap_years'):
            DailyTIModel(gdir, check_calib_params=False, use_leap_years=False,
                         use_mb_profiles=True)
        # ... which is no problem without the profiles
        DailyTIModel(gdir, use_mb_profiles=False, **kw)

        # The task has to be run for them
        tasks.process_mb_profiles(gdir, settings_filesuffix='_daily',
                                  temp_melt=-1.)
        mod, ref = self._models(gdir, temp_melt=-1.)
        assert (mod.profiles.temp_melt, mod.profiles.temp_all_liq) == (-1, 3)
        self._check(mod, ref, heights, [1901, 2000])
        with pytest.raises(InvalidWorkflowError, match='temp_melt'):
            DailyTIModel(gdir, **kw)

        # The climate file has changed since
        mtime = os.path.getmtime(fp_clim)
        os.utime(fp_clim, (mtime + 60, mtime + 60))
        with pytest.raises(InvalidWorkflowError,
                           match='climate file as it is now'):
            DailyTIModel(gdir, temp_melt=-1., **kw)
        DailyTIModel(gdir, temp_melt=-1., use_mb_profiles=False, **kw)
        os.utime(fp_clim, (mtime, mtime))
        DailyTIModel(gdir, temp_melt=-1., **kw)

        # No profiles: the model tells what to do, and writes nothing
        os.remove(fp)
        with pytest.raises(InvalidWorkflowError,
                           match='do not exist. Run `tasks.process_mb_'
                                 'profiles'):
            DailyTIModel(gdir, temp_melt=-1., **kw)
        with pytest.raises(InvalidWorkflowError, match='use_mb_profiles'):
            massbalance.MultipleFlowlineMassBalance(
                gdir, mb_model_class=DailyTIModel,
                use_inversion_flowlines=True, temp_melt=-1., **kw)
        with pytest.raises(InvalidWorkflowError, match='use_mb_profiles'):
            massbalance.ConstantMassBalance(
                gdir, mb_model_class=DailyTIModel, y0=1985, temp_melt=-1.,
                **kw)
        assert glob.glob(os.path.join(gdir.dir, 'mb_profiles*')) == []
        DailyTIModel(gdir, temp_melt=-1., use_mb_profiles=False, **kw)

    def test_other_climate_files(self, gdir):
        heights, h, w = self._heights(gdir)

        # another filesuffix
        tasks.process_gswp3_w5e5_data(gdir, daily=True, y0=2000, y1=2009,
                                      output_filesuffix='_short')
        tasks.process_mb_profiles(gdir, input_filesuffix='_daily_short')
        mod, ref = self._models(gdir, input_filesuffix='_daily_short')
        for k in ['ys', 'ye', 'ys_float', 'ye_float']:
            assert getattr(mod, k) == getattr(ref, k)
        assert (mod.ys, mod.ye) == (2000, 2009)
        self._check(mod, ref, heights, [2000, 2004, 2009])
        with pytest.raises(ValueError, match='valid time bounds'):
            mod.get_annual_mb(heights, year=1999)

        # another file, e.g. of a GCM
        fp_clim = gdir.get_filepath('gcm_data', filesuffix='_fake_daily')
        shutil.copyfile(gdir.get_filepath('climate_historical',
                                          filesuffix='_daily_short'), fp_clim)
        with utils.ncDataset(fp_clim, 'a') as nc:
            nc.climate_source = 'FAKE-GCM_ssp585'
        with pytest.raises(InvalidWorkflowError, match='do not exist'):
            self._models(gdir, filename='gcm_data',
                         input_filesuffix='_fake_daily')
        tasks.process_mb_profiles(gdir, filename='gcm_data',
                                  input_filesuffix='_fake_daily')
        mod, ref = self._models(gdir, filename='gcm_data',
                                input_filesuffix='_fake_daily', repeat=True)
        assert mod.climate_source == ref.climate_source == 'FAKE-GCM_ssp585'
        self._check(mod, ref, heights, [2000, 2009, 2031])

        # a climate file with an incomplete last year
        with xr.open_dataset(gdir.get_filepath(
                'climate_historical', filesuffix='_daily_short')) as ds:
            ds = ds.isel(time=slice(0, -10)).load()
        gdir.write_climate_file(ds.time.values, ds.prcp.values, ds.temp.values,
                                ds.ref_hgt, ds.ref_pix_lon, ds.ref_pix_lat,
                                source='cut', filesuffix='_daily_cut',
                                daily=True)
        tasks.process_mb_profiles(gdir, input_filesuffix='_daily_cut',
                                  check_climate_data=False)
        for use_mb_profiles in [True, False]:
            with pytest.raises(InvalidWorkflowError,
                               match='full calendar years'):
                massbalance.DailyTIModel(gdir, input_filesuffix='_daily_cut',
                                         use_mb_profiles=use_mb_profiles,
                                         **self.kw_model)
        mod, ref = self._models(gdir, input_filesuffix='_daily_cut',
                                check_climate_data=False)
        for k in ['ys', 'ye', 'ys_float', 'ye_float']:
            assert getattr(mod, k) == getattr(ref, k)
        assert mod.profiles is not None
        self._check(mod, ref, heights, [2000, 2009])

    def test_monthly_parameters(self, gdir):
        # With 12 values for the temperature bias or the precipitation
        # factor the profiles cannot be used: all is as without them
        heights, h, w = self._heights(gdir)
        mod, ref = self._models(gdir)
        yrs = [1990, 2000]
        for k, values in [('temp_bias', np.linspace(-1, 1, 12)),
                          ('prcp_fac', np.linspace(1, 3, 12))]:
            orig = getattr(mod, k)
            for m in (mod, ref):
                setattr(m, k, values)
            assert not mod._use_profiles
            assert not mod.has_fast_mb_series('annual')
            assert not mod.has_fast_mb_series('monthly')
            # each day has the value of its month
            for m in (mod, ref):
                np.testing.assert_array_equal(getattr(m, k),
                                              values[m.months - 1])
            # e.g. July is as with the single value of July
            single = massbalance.DailyTIModel(gdir, use_mb_profiles=False,
                                              **self.kw_model)
            setattr(single, k, values[6])
            assert_allclose(ref.get_monthly_mb(heights, year=2000.5),
                            single.get_monthly_mb(heights, year=2000.5),
                            **self.kw_mb)
            for yr in yrs:
                for o, e in zip(
                        mod.get_annual_mb(heights, year=yr, add_climate=True),
                        ref.get_annual_mb(heights, year=yr, add_climate=True)):
                    np.testing.assert_array_equal(o, e)
                for o, e in zip(
                        mod.get_monthly_mb(heights, year=yr + 0.5,
                                           add_climate=True),
                        ref.get_monthly_mb(heights, year=yr + 0.5,
                                           add_climate=True)):
                    np.testing.assert_array_equal(o, e)
            np.testing.assert_array_equal(
                mod.get_annual_mb_series(heights, yrs),
                ref.get_annual_mb_series(heights, yrs))
            np.testing.assert_array_equal(
                mod.get_specific_mb(h, w, year=yrs),
                ref.get_specific_mb(h, w, year=yrs))
            # with a single value the profiles are used again
            for m in (mod, ref):
                setattr(m, k, orig)
            assert mod._use_profiles
            assert mod.has_fast_mb_series('annual')
            self._check(mod, ref, heights, yrs)

    def test_series_cache(self, gdir):
        # The climate of the last series is remembered: same results,
        # bit for bit
        heights, h, w = self._heights(gdir)
        fls = gdir.read_store('inversion_flowlines')
        DailyTIModel = massbalance.DailyTIModel
        years = np.arange(1980, 2000)
        myears = massbalance._hydro_year_monthly_floatyears(
            np.arange(1990, 1995), 10).ravel()

        # The size is the one of the keyword, the settings or the
        # parameter file
        assert cfg.PARAMS['mb_series_cache_size'] == 32
        assert cfg.PARAMS['mb_series_cache_max_mb'] == 10
        mod = DailyTIModel(gdir, **self.kw_model)
        assert mod.mb_series_cache_size == 32
        ref = DailyTIModel(gdir, mb_series_cache_size=0, **self.kw_model)
        assert ref.mb_series_cache_size == 0
        gdir.settings['mb_series_cache_size'] = 4
        small = DailyTIModel(gdir, **self.kw_model)
        assert small.mb_series_cache_size == 4

        # count the interpolations
        counts = {}
        for name, m in [('mod', mod), ('small', small), ('ref', ref)]:
            counts[name] = []
            for fname in ['get_annual_series', 'get_monthly_series']:
                def count(*args, _f=getattr(m.profiles, fname),
                          _c=counts[name]):
                    _c.append(1)
                    return _f(*args)
                setattr(m.profiles, fname, count)

        def call_all(m):
            return [m.get_annual_mb_series(heights, years),
                    m.get_monthly_mb_series(heights, myears),
                    m.get_specific_mb(h, w, year=years),
                    m.get_specific_mb(fls=fls, year=myears,
                                      time_resolution='monthly')]

        # A long random sequence of parameters, with temperature biases
        # which come back
        rng = np.random.default_rng(0)
        for i in range(60):
            params = dict(melt_f=rng.uniform(2, 10),
                          prcp_fac=rng.uniform(0.5, 4),
                          temp_bias=rng.choice([-2., 0., 0.5, 1.7, 3.]),
                          bias=rng.choice([0., 100.]))
            for m in (mod, small, ref):
                for k, v in params.items():
                    setattr(m, k, v)
            exp = call_all(ref)
            for m in (mod, small):
                for o, e in zip(call_all(m), exp):
                    np.testing.assert_array_equal(o, e)
        # one interpolation per flowline, resolution and temperature bias
        n_keys = 5 * (2 + 1 + len(fls))
        assert len(counts['mod']) == n_keys
        assert len(counts['ref']) == 60 * (2 + 1 + len(fls))
        # never more than asked for: the oldest ones are forgotten
        assert len(mod._mb_series_cache) == n_keys <= 32
        assert len(small._mb_series_cache) == 4
        assert ref._mb_series_cache == {}
        n = len(counts['small'])
        for i in range(3):
            small.get_annual_mb_series(heights, years[:5])
        assert len(counts['small']) == n + 1
        assert len(small._mb_series_cache) == 4

        # What is remembered cannot be changed, and does not change
        key = list(mod._mb_series_cache)[0]
        copies = [a.copy() for a in mod._mb_series_cache[key]]
        for a in mod._mb_series_cache[key]:
            assert not a.flags.writeable
            with pytest.raises(ValueError, match='read-only'):
                a[0, 0] = 1
        mod.melt_f = 3.3
        call_all(mod)
        for a, c in zip(mod._mb_series_cache[key], copies):
            np.testing.assert_array_equal(a, c)

        # It is not copied or stored with the model
        import pickle
        orig = DailyTIModel(gdir, mb_series_cache_size=32, **self.kw_model)
        exp = orig.get_annual_mb_series(heights, years)
        assert len(orig._mb_series_cache) == 1
        for new in [copy.deepcopy(orig), pickle.loads(pickle.dumps(orig))]:
            assert new._mb_series_cache == {}
            assert new.mb_series_cache_size == 32
            np.testing.assert_array_equal(
                new.get_annual_mb_series(heights, years), exp)
            assert len(new._mb_series_cache) == 1
        assert len(orig._mb_series_cache) == 1

        # Large series are not remembered: many heights (as with 2D
        # data) for many years
        many = np.linspace(2000, 3500, 40000)
        n = len(counts['mod'])
        out = mod.get_annual_mb_series(many, years)
        mod.get_annual_mb_series(many[:100], years)
        assert len(mod._mb_series_cache) == n_keys + 1
        np.testing.assert_array_equal(mod.get_annual_mb_series(many, years),
                                      out)
        assert len(counts['mod']) == n + 3
        # the limit can be changed
        ref = DailyTIModel(gdir, mb_series_cache_size=0, **self.kw_model)
        # ... for all entries together: here there is room for two
        nbytes = 2 * 8 * len(heights) * len(years)
        gdir.settings['mb_series_cache_max_mb'] = 2.5 * nbytes / 1e6
        two = DailyTIModel(gdir, mb_series_cache_size=32, **self.kw_model)
        for temp_bias in [0., 1., 2., 3., 2.]:
            two.temp_bias = temp_bias
            ref.temp_bias = temp_bias
            np.testing.assert_array_equal(
                two.get_annual_mb_series(heights, years),
                ref.get_annual_mb_series(heights, years))
        assert [k[1] for k in two._mb_series_cache] == [2., 3.]
        # one which needs more than half of it leaves room for itself only
        two.get_annual_mb_series(np.append(heights, heights), years)
        assert len(two._mb_series_cache) == 1
        ref.temp_bias = 0.
        gdir.settings['mb_series_cache_max_mb'] = 0.001
        tiny = DailyTIModel(gdir, **self.kw_model)
        np.testing.assert_array_equal(
            tiny.get_annual_mb_series(heights, years),
            ref.get_annual_mb_series(heights, years))
        assert tiny._mb_series_cache == {}
        gdir.settings['mb_series_cache_max_mb'] = 100
        large = DailyTIModel(gdir, **self.kw_model)
        np.testing.assert_array_equal(
            large.get_annual_mb_series(many, years),
            ref.get_annual_mb_series(many, years))
        assert len(large._mb_series_cache) == 1

        # Without profiles, and with 12 monthly parameters, there is
        # nothing to remember
        days = DailyTIModel(gdir, use_mb_profiles=False, **self.kw_model)
        days.get_annual_mb_series(heights, years[:2])
        assert days._mb_series_cache == {}
        n = len(mod._mb_series_cache)
        mod.temp_bias = np.linspace(-1, 1, 12)
        mod.get_annual_mb_series(heights, years[:2])
        assert len(mod._mb_series_cache) == n

    def test_wrapper_models(self, gdir):
        # the constant climate is for the heights of the glacier only
        heights, w = gdir.get_inversion_flowline_hw()
        h = heights
        without = partial(massbalance.DailyTIModel, use_mb_profiles=False)
        kw_smb = dict(rtol=1e-9, atol=1e-6)

        for cls, kw in [(massbalance.ConstantMassBalance, dict(y0=1985)),
                        (massbalance.RandomMassBalance,
                         dict(y0=1985, seed=3))]:
            mod = cls(gdir, mb_model_class=massbalance.DailyTIModel,
                      **kw, **self.kw_model)
            ref = cls(gdir, mb_model_class=without, **kw, **self.kw_model)
            assert mod.mbmod.profiles is not None
            assert ref.mbmod.profiles is None
            for temp_bias in [0, 1.5]:
                mod.temp_bias = temp_bias
                ref.temp_bias = temp_bias
                for yr in [0, 5, 20.5]:
                    assert_allclose(mod.get_annual_mb(heights, year=yr),
                                    ref.get_annual_mb(heights, year=yr),
                                    **self.kw_mb)
                    assert_allclose(mod.get_monthly_mb(heights, year=yr),
                                    ref.get_monthly_mb(heights, year=yr),
                                    **self.kw_mb)
                    for o, e in zip(mod.get_annual_climate(heights, year=yr),
                                    ref.get_annual_climate(heights, year=yr)):
                        assert_allclose(o, e, **self.kw_clim)
                assert_allclose(mod.get_specific_mb(h, w, year=np.arange(5)),
                                ref.get_specific_mb(h, w, year=np.arange(5)),
                                **kw_smb)
            assert not mod.mbmod._climate_series_loaded

            mod = massbalance.UncertainMassBalance(
                mod, rdn_bias_seed=1, rdn_prcp_fac_seed=2,
                rdn_temp_bias_seed=3)
            ref = massbalance.UncertainMassBalance(
                ref, rdn_bias_seed=1, rdn_prcp_fac_seed=2,
                rdn_temp_bias_seed=3)
            assert_allclose(mod.get_specific_mb(h, w, year=np.arange(10)),
                            ref.get_specific_mb(h, w, year=np.arange(10)),
                            **kw_smb)

    def test_multiple_flowlines(self, gdir):
        fls = gdir.read_store('inversion_flowlines')
        assert len(fls) > 1
        mod = massbalance.MultipleFlowlineMassBalance(
            gdir, fls=fls, mb_model_class=massbalance.DailyTIModel,
            **self.kw_model)
        ref = massbalance.MultipleFlowlineMassBalance(
            gdir, fls=fls, mb_model_class=massbalance.DailyTIModel,
            use_mb_profiles=False, **self.kw_model)
        assert mod.has_fast_mb_series('annual')
        assert not ref.has_fast_mb_series('annual')

        kw_smb = dict(rtol=1e-9, atol=1e-6)
        years = np.arange(1990, 2000)
        assert_allclose(mod.get_specific_mb(year=years),
                        ref.get_specific_mb(year=years), **kw_smb)
        myears = massbalance._hydro_year_monthly_floatyears([1995, 1996], 10)
        assert_allclose(
            mod.get_specific_mb(year=myears.ravel(),
                                time_resolution='monthly'),
            ref.get_specific_mb(year=myears.ravel(),
                                time_resolution='monthly'), **kw_smb)
        for i, fl in enumerate(fls):
            assert_allclose(mod.get_annual_mb(fl.surface_h, year=1995,
                                              fl_id=i),
                            ref.get_annual_mb(fl.surface_h, year=1995,
                                              fl_id=i), **self.kw_mb)
            assert_allclose(mod.get_monthly_mb(fl.surface_h, year=1995.5,
                                               fl_id=i),
                            ref.get_monthly_mb(fl.surface_h, year=1995.5,
                                               fl_id=i), **self.kw_mb)
        mod.temp_bias = 1.
        ref.temp_bias = 1.
        assert_allclose(mod.get_specific_mb(year=years),
                        ref.get_specific_mb(year=years), **kw_smb)
        assert not any(m._climate_series_loaded
                       for m in mod.flowline_mb_models)

    @pytest.mark.slow
    def test_calibration(self, gdir):
        without = partial(massbalance.DailyTIModel, use_mb_profiles=False)
        models = [('_daily', partial(massbalance.DailyTIModel,
                                     use_mb_profiles=True)),
                  ('_daily_ref', without)]
        mbdf = gdir.get_ref_mb_data()['ANNUAL_BALANCE']
        ref_mb_period = f'{mbdf.index[0]}-01-01_{mbdf.index[-1] + 1}-01-01'
        params = ['melt_f', 'prcp_fac', 'temp_bias']

        # to a mean mass balance, with one and with three parameters
        for kwargs in [dict(), dict(calibrate_param1='prcp_fac',
                                    calibrate_param2='melt_f',
                                    calibrate_param3='temp_bias')]:
            out = []
            for sfx, cls in models:
                ModelSettings(gdir, filesuffix=sfx, parent_filesuffix='')
                out.append(massbalance.mb_calibration_from_scalar_mb(
                    gdir, settings_filesuffix=sfx,
                    observations_filesuffix=sfx, overwrite_gdir=True,
                    ref_mb=mbdf.mean(), ref_mb_period=ref_mb_period,
                    mb_model_class=cls, **kwargs))
            for k in params:
                assert_allclose(out[0][k], out[1][k], rtol=1e-7, atol=1e-9)
            assert (out[0]['mb_global_params'] ==
                    out[1]['mb_global_params'])
        # the calibrated model does not complain
        massbalance.DailyTIModel(gdir, settings_filesuffix='_daily',
                                 use_mb_profiles=True)

        # to the annual mass balance of hydrological years. The optimiser
        # is iterative: round-off differences can change its path
        for calibrate_params in [('melt_f',), ('melt_f', 'prcp_fac')]:
            out = [massbalance.mb_calibration_to_rmsd(
                gdir, settings_filesuffix='_daily', ref_df=mbdf,
                calibrate_params=calibrate_params, mb_model_class=cls,
                write_to_gdir=False, optimisation_kwargs={'seed': 42})
                for _, cls in models]
            assert_allclose(out[0]['rmsd'], out[1]['rmsd'], rtol=1e-6)
            for k in params:
                assert_allclose(out[0][k], out[1][k], rtol=1e-4, atol=1e-6)

        # With and without the cache of the series the optimiser sees the
        # same numbers: identical results
        with_cache = partial(massbalance.DailyTIModel, use_mb_profiles=True)
        no_cache = partial(with_cache, mb_series_cache_size=0)
        out = [massbalance.mb_calibration_to_rmsd(
            gdir, settings_filesuffix='_daily', ref_df=mbdf,
            calibrate_params=('melt_f', 'prcp_fac'), mb_model_class=cls,
            write_to_gdir=False, optimisation_kwargs={'seed': 42})
            for cls in (with_cache, no_cache)]
        for k in params + ['rmsd']:
            assert out[0][k] == out[1][k]

        # With 2D heights as well, as long as the series are small enough
        # to be remembered
        def calibrate_2d(cls):
            return massbalance.mb_calibration_from_scalar_mb(
                gdir, settings_filesuffix='_daily',
                observations_filesuffix='_daily', overwrite_gdir=True,
                ref_mb=mbdf.mean(), ref_mb_period=ref_mb_period,
                mb_model_class=cls, use_2d_mb=True, return_mb_model=True)

        df, mod = calibrate_2d(with_cache)
        assert len(mod._mb_series_cache) > 0
        df_ref, mod = calibrate_2d(no_cache)
        assert mod._mb_series_cache == {}
        gdir.settings_filesuffix = '_daily'
        gdir.settings['mb_series_cache_max_mb'] = 0.1
        df_max, mod = calibrate_2d(with_cache)
        assert mod._mb_series_cache == {}
        for k in params:
            assert df[k] == df_ref[k] == df_max[k]

    @pytest.mark.slow
    def test_runs_and_tasks(self, gdir):
        without = partial(massbalance.DailyTIModel, use_mb_profiles=False)
        models = [('_profiles', partial(massbalance.DailyTIModel,
                                        use_mb_profiles=True)),
                  ('_days', without)]
        init_present_time_glacier(gdir)
        kw = dict(settings_filesuffix='_daily',
                  climate_input_filesuffix='_daily')
        gdir.settings_filesuffix = '_daily'
        gdir.settings['store_model_geometry'] = True
        # the daily model has another temp_melt than the calibration
        mbdf = gdir.get_ref_mb_data()['ANNUAL_BALANCE']
        massbalance.mb_calibration_from_scalar_mb(
            gdir, settings_filesuffix='_daily',
            observations_filesuffix='_daily', overwrite_gdir=True,
            ref_mb=mbdf.mean(),
            ref_mb_period=f'{mbdf.index[0]}-01-01_{mbdf.index[-1] + 1}-01-01',
            mb_model_class=massbalance.DailyTIModel)
        # the settings still ask for the profiles
        assert gdir.settings['use_mb_profiles'] is True

        def atol(vn):
            # The mass balance agrees to round-off (see the other tests),
            # but the dynamical model amplifies round-off: on this glacier,
            # a relative change of 1e-14 of the mass balance changes the
            # output by up to 2e4 m3 (volume), 2e3 m2 (area), 2e7 kg (mass),
            # 1e6 kg (all hydrological fluxes, whatever their size) and
            # 3e-4 K (temperature on the glacier) within 10 to 40 years.
            # With the profiles the differences are of the same size. The
            # tolerances are about ten times these values.
            if vn.startswith('temp'):
                return 3e-3
            if vn.startswith('length'):
                # no difference found, but it changes by grid points
                return 200
            if 'area' in vn:
                return 2e4
            if vn.startswith('mass'):
                return 2e8
            if vn.startswith(('volume', 'calving')):
                return 2e5
            return 1e7

        def compare(filename, output_filesuffix):
            out = []
            for sfx, _ in models:
                fp = gdir.get_filepath(filename,
                                       filesuffix=output_filesuffix + sfx)
                with xr.open_dataset(fp) as ds:
                    out.append(ds.load())
            assert len(out[0].data_vars) > 3
            for vn in out[0].data_vars:
                if out[0][vn].dtype.kind != 'f':
                    continue
                v0, v1 = out[0][vn].values, out[1][vn].values
                if np.all(np.isnan(v1)):
                    assert np.all(np.isnan(v0)), vn
                    continue
                assert_allclose(v0, v1, rtol=0, atol=atol(vn), err_msg=vn)

        # dynamic runs, with annual and monthly mass balance updates
        for sfx, cls in models:
            tasks.run_from_climate_data(gdir, mb_model_class=cls,
                                        ys=1980, ye=2020,
                                        output_filesuffix='_annual' + sfx,
                                        **kw)
            tasks.run_from_climate_data(gdir, mb_model_class=cls,
                                        ys=2000, ye=2010,
                                        mb_elev_feedback='monthly',
                                        store_monthly_step=True,
                                        output_filesuffix='_monthly' + sfx,
                                        **kw)
            tasks.run_with_hydro(gdir, run_task=run_from_climate_data,
                                 mb_model_class=cls, ys=2000, ye=2010,
                                 store_monthly_hydro=True,
                                 output_filesuffix='_hydro' + sfx, **kw)
        compare('model_diagnostics', '_annual')
        compare('model_diagnostics', '_monthly')
        compare('model_diagnostics', '_hydro')

        # the mass balance tasks, also with multiprocessing
        out = [massbalance.fixed_geometry_mass_balance(
            gdir, mb_model_class=cls, **kw) for _, cls in models]
        assert_allclose(out[0], out[1], rtol=1e-9, atol=1e-6)
        ela = [massbalance.compute_ela(
            gdir, mb_model_class=cls, ys=1990, ye=2000, **kw)
            for _, cls in models]
        assert_allclose(ela[0], ela[1], atol=1e-3)

        cfg.PARAMS['use_multiprocessing'] = True
        cfg.PARAMS['mp_processes'] = 2
        workflow.execute_entity_task(tasks.process_mb_profiles, [gdir])
        out_mp = workflow.execute_entity_task(
            tasks.fixed_geometry_mass_balance, [gdir],
            mb_model_class=massbalance.DailyTIModel, **kw)[0]
        cfg.PARAMS['use_multiprocessing'] = False
        assert_allclose(out_mp, out[0], rtol=1e-12)


@pytest.mark.test_env("models_mb")
class TestLocalMBFactors:
    """The local factors of the flowlines (solid precipitation and melt
    factor) and their use by the temperature index models."""

    names = centerlines.LOCAL_FACTOR_NAMES
    # settings with both factors switched on
    sfx = '_local'
    yr = 1990

    @pytest.fixture(scope='class')
    def gdir(self, hef_elev_gdir):
        """The class copy with dummy factors in gridded_data (there is no
        such data in the shop yet), binned to the elevation band flowline.
        Adds the daily climate data and the settings of the tests."""
        gdir = hef_elev_gdir

        # Without data there are no factors
        for fl in (gdir.read_store('inversion_flowlines') +
                   gdir.read_store('model_flowlines')):
            assert fl.local_prcp_factors is None
            assert fl.local_melt_f_factors is None

        with utils.ncDataset(gdir.get_filepath('gridded_data'), 'a') as nc:
            topo = nc.variables['topo_smoothed'][:]
            mask = nc.variables['glacier_mask'][:] == 1
            zmin, zmax = topo[mask].min(), topo[mask].max()
            x = (topo - zmin) / (zmax - zmin)
            # more snow at the top (avalanches): 0.8 to 1.6
            v = nc.createVariable(self.names[0], 'f4', ('y', 'x'))
            v[:] = 0.8 + 0.8 * x
            # less melt at the tongue (debris), nothing known at the top
            v = nc.createVariable(self.names[1], 'f4', ('y', 'x'))
            v[:] = np.where(x < 0.5, 0.4 + x, np.nan)

        # The total of a factor is never preserved (the default here)
        tasks.elevation_band_flowline(gdir, bin_variables=list(self.names))
        # No bin_variables here: the standard names are found in the table
        tasks.fixed_dx_elevation_band_flowline(gdir)
        tasks.init_present_time_glacier(gdir)

        tasks.process_gswp3_w5e5_data(gdir, daily=True)
        gdir.create_new_settings(self.sfx, parent_filesuffix='',
                                 data={'use_local_prcp_factors': True,
                                       'use_local_melt_f_factors': True})
        return gdir

    @staticmethod
    def _model(cl, gdir, sfx='', **kwargs):
        """The model (not checked against the calibration) and the model
        flowlines."""
        mb = cl(gdir, settings_filesuffix=sfx, check_calib_params=False,
                **kwargs)
        return mb, gdir.read_store('model_flowlines')

    def test_flowlines(self, gdir):
        df = pd.read_csv(gdir.get_filepath('elevation_band_flowline'),
                         index_col=0)
        fl = gdir.read_store('inversion_flowlines')[0]
        for name in self.names:
            fac = getattr(fl, name)
            assert fac.shape == (fl.nx,)
            assert np.all(np.isfinite(fac))
            # Same area weighted mean as on the bands, which is the mean of
            # the pixels of the glacier with 1 where there is no data
            # (their total is not preserved, whatever is asked for)
            assert df[name].notnull().all()
            with utils.ncDataset(gdir.get_filepath('gridded_data')) as nc:
                mask = nc.variables['glacier_mask'][:] == 1
                pix = np.ma.filled(nc.variables[name][:].astype(float),
                                   np.nan)[mask]
            pix = np.where(np.isfinite(pix), pix, 1)
            assert_allclose(np.average(df[name], weights=df['area']),
                            pix.mean())
            assert_allclose(np.average(fac, weights=fl.widths), pix.mean())
        assert_allclose(fl.local_prcp_factors[[0, -1]], [1.6, 0.8], atol=0.05)
        assert fl.local_prcp_factors[0] > fl.local_prcp_factors[-1]
        # (the melt factor has no data on the upper half of the glacier)
        assert (pix == 1).sum() > 100
        assert_allclose(fl.local_melt_f_factors[0], 1, atol=0.01)
        assert_allclose(fl.local_melt_f_factors[-1], 0.4, atol=0.05)

        # A constant factor stays what it is, although the area of the
        # flowline (RGI) is not the one of the bands
        dfc = df.copy()
        dfc[self.names[0]] = 1.3
        dis = centerlines._fixed_dx_points(dfc, fl.dx_meter)
        out = centerlines._local_factors_on_fixed_dx(dfc, dis, fl.widths_m)
        assert_allclose(out[self.names[0]], 1.3)
        dfc[self.names[0]] = -1
        with pytest.raises(InvalidParamsError, match='not negative'):
            centerlines._local_factors_on_fixed_dx(dfc, dis, fl.widths_m)

        # The model flowlines carry them, with 1 on the downstream line
        mfl = gdir.read_store('model_flowlines')[0]
        assert mfl.nx > fl.nx
        for name in self.names:
            assert_allclose(getattr(mfl, name)[:fl.nx], getattr(fl, name))
            assert np.all(getattr(mfl, name)[fl.nx:] == 1)

        # And so do the geometry files of the runs
        ds = mfl.to_geometry_dataset()
        mfl_back = flowline_from_dataset(ds)
        for name in self.names:
            assert_allclose(getattr(mfl_back, name), getattr(mfl, name))
        mfl.local_melt_f_factors = None
        ds = mfl.to_geometry_dataset()
        assert self.names[1] not in ds
        mfl_back = flowline_from_dataset(ds)
        assert mfl_back.local_melt_f_factors is None
        assert_allclose(mfl_back.local_prcp_factors, mfl.local_prcp_factors)

        # Factors binned after the flowline was computed (e.g. add-ons to
        # the pre-processed directories): the same, and nothing else changes
        fls_none = gdir.read_store('inversion_flowlines')
        ref_mb = fls_none[0].apparent_mb
        for name in self.names:
            setattr(fls_none[0], name, None)
        gdir.write_store(fls_none, 'inversion_flowlines')
        tasks.bin_gridded_variables(gdir, bin_variables=list(self.names))
        assert gdir.read_store('inversion_flowlines')[0].local_prcp_factors is None
        tasks.local_factors_to_flowlines(gdir)
        fl_new = gdir.read_store('inversion_flowlines')[0]
        odf = pd.read_csv(gdir.get_filepath('elevation_band_flowline',
                                            filesuffix='_fixed_dx'),
                          index_col=0)
        for name in self.names:
            assert_allclose(getattr(fl_new, name), getattr(fl, name))
            # the table of the fixed dx flowline has the same values
            assert_allclose(odf[name], getattr(fl, name))
        assert_allclose(fl_new.widths, fl.widths)
        if ref_mb is None:
            assert fl_new.apparent_mb is None
        else:
            assert_allclose(fl_new.apparent_mb, ref_mb)

        # Stores written before the factors existed can be read
        from oggm.utils import transcoder
        assert transcoder._OPTIONAL_ATTRS == self.names
        assert (list(massbalance.LOCAL_FACTOR_SWITCHES) ==
                ['use_local_prcp_factors', 'use_local_melt_f_factors'])
        arrays, meta = transcoder.encode_npz([fl], 'inversion_flowlines')
        for name in self.names:
            del meta['root']['items'][0]['fields'][name]
        fl_old = transcoder.decode_npz(arrays, meta, 'inversion_flowlines')[0]
        assert fl_old.local_prcp_factors is None
        assert fl_old.local_melt_f_factors is None

    @pytest.mark.parametrize("cl", [massbalance.MonthlyTIModel,
                                    massbalance.DailyTIModel])
    @pytest.mark.parametrize("gradients", [False, True])
    def test_mb(self, gdir, cl, gradients):
        kwargs = {}
        if gradients:
            # together with the precipitation and temperature gradients
            kwargs = dict(prcp_default_gradient=3e-4,
                          temp_default_gradient=-0.005)
        ref, fls = self._model(cl, gdir, **kwargs)
        mb, _ = self._model(cl, gdir, sfx=self.sfx, **kwargs)
        assert not ref.use_local_prcp_factors
        assert not ref.use_local_melt_f_factors
        assert mb.use_local_prcp_factors and mb.use_local_melt_f_factors
        fl = fls[0]
        h = fl.surface_h
        f_p, f_m = fl.local_prcp_factors, fl.local_melt_f_factors
        kw = dict(fl_id=0, fls=fls)

        methods = [('get_annual_mb', self.yr, mb.sec_in_year(self.yr), 1),
                   ('get_monthly_mb', self.yr + 6.5 / 12,
                    mb.sec_in_month(self.yr + 6.5 / 12), 12)]
        if is_daily_model(cl):
            methods.append(('get_daily_mb', self.yr + 0.5, cfg.SEC_IN_DAY,
                            mb.days_in_year(self.yr)))
        for name, yr, seconds, nbias in methods:
            # Switched off: the flowlines change nothing
            out_ref = getattr(ref, name)(h, year=yr, add_climate=True)
            out = getattr(ref, name)(h, year=yr, add_climate=True, **kw)
            for a, b in zip(out, out_ref):
                np.testing.assert_array_equal(a, b)

            # Switched on, but heights only: no factors either
            out = getattr(mb, name)(h, year=yr, add_climate=True)
            for a, b in zip(out, out_ref):
                np.testing.assert_array_equal(a, b)

            # With the flowlines: the equation with the two factors
            _, t, tmelt, prcp, prcpsol = out_ref
            out = getattr(mb, name)(h, year=yr, add_climate=True, **kw)
            expected = (f_p * prcpsol - f_m * mb.melt_f * tmelt -
                        mb.bias / nbias) / seconds / mb.ice_density
            assert_allclose(out[0], expected, rtol=1e-10, atol=1e-18)
            assert_allclose(getattr(mb, name)(h, year=yr, **kw), out[0])
            assert np.abs(out[0] - out_ref[0]).max() > 1e-9
            # The climate: the snow which the mass balance gets, the same
            # rain and the same temperatures
            np.testing.assert_array_equal(out[1], t)
            np.testing.assert_array_equal(out[2], tmelt)
            assert_allclose(out[4], f_p * prcpsol, rtol=1e-12)
            assert_allclose(out[3] - out[4], prcp - prcpsol, atol=1e-9)

        # The series and the specific mass balance
        years = np.arange(self.yr, self.yr + 3)
        loop = np.stack([mb.get_annual_mb(h, year=y, **kw) for y in years],
                        axis=-1)
        assert_allclose(mb.get_annual_mb_series(h, years, **kw), loop,
                        rtol=1e-10, atol=1e-18)
        months = self.yr + (np.arange(24) + 0.5) / 12
        loop = np.stack([mb.get_monthly_mb(h, year=y, **kw) for y in months],
                        axis=-1)
        assert_allclose(mb.get_monthly_mb_series(h, months, **kw), loop,
                        rtol=1e-10, atol=1e-18)
        smb = mb.get_specific_mb(fls=fls, year=years)
        w = np.where(fl.thick > 0, fl.widths, 0)
        expected = [np.average(mb.get_annual_mb(h, year=y, **kw), weights=w) *
                    mb.sec_in_year(y) * mb.ice_density for y in years]
        assert_allclose(smb, expected, rtol=1e-10)
        smb_ref = ref.get_specific_mb(fls=fls, year=years)
        assert np.abs(smb - smb_ref).min() > 1
        assert_allclose(mb.get_specific_mb(h, w, year=years), smb_ref)

        # The heights have to be the grid points of the flowline
        with pytest.raises(InvalidParamsError, match='grid points'):
            mb.get_annual_mb(h[:-1], year=self.yr, **kw)

        # A flowline without factors, or with one of them only
        fls_one = copy.deepcopy(fls)
        fls_one[0].local_prcp_factors = None
        out = mb.get_annual_mb(h, year=self.yr, add_climate=True,
                               fl_id=0, fls=fls_one)
        _, t, tmelt, prcp, prcpsol = ref.get_annual_mb(h, year=self.yr,
                                                       add_climate=True)
        expected = ((prcpsol - f_m * mb.melt_f * tmelt - mb.bias) /
                    mb.sec_in_year(self.yr) / mb.ice_density)
        assert_allclose(out[0], expected, rtol=1e-10, atol=1e-18)
        np.testing.assert_array_equal(out[4], prcpsol)
        fls_one[0].local_melt_f_factors = None
        np.testing.assert_array_equal(
            mb.get_annual_mb(h, year=self.yr, fl_id=0, fls=fls_one),
            ref.get_annual_mb(h, year=self.yr))

    def test_switches(self, gdir):
        # One switch only, as argument of the settings
        gdir.create_new_settings('_local_prcp', parent_filesuffix='',
                                 data={'use_local_prcp_factors': True})
        cl = massbalance.MonthlyTIModel
        ref, fls = self._model(cl, gdir)
        mb, _ = self._model(cl, gdir, sfx='_local_prcp')
        assert mb.use_local_prcp_factors and not mb.use_local_melt_f_factors
        fl = fls[0]
        h = fl.surface_h
        _, _, tmelt, _, prcpsol = ref.get_annual_mb(h, year=self.yr,
                                                    add_climate=True)
        expected = ((fl.local_prcp_factors * prcpsol - mb.melt_f * tmelt -
                     mb.bias) / mb.sec_in_year(self.yr) / mb.ice_density)
        assert_allclose(mb.get_annual_mb(h, year=self.yr, fl_id=0, fls=fls),
                        expected, rtol=1e-10, atol=1e-18)

        # The global switch is a build parameter: the directory was
        # calibrated without the factors
        cfg.PARAMS['use_local_melt_f_factors'] = True
        try:
            with pytest.raises(InvalidWorkflowError,
                               match='built with use_local_melt_f_factors'):
                self._model(cl, gdir)
        finally:
            cfg.PARAMS['use_local_melt_f_factors'] = False
        # the other switch, also in a settings file
        gdir.create_new_settings('_local_melt_f',
                                 data={'use_local_melt_f_factors': True})
        mb, _ = self._model(cl, gdir, sfx='_local_melt_f')
        assert mb.use_local_melt_f_factors
        assert not mb.use_local_prcp_factors

        # They are part of the calibration: the default settings were
        # calibrated without factors
        with pytest.raises(InvalidWorkflowError, match='use_local_prcp_fac'):
            cl(gdir, settings_filesuffix=self.sfx)
        assert 'use_local_prcp_factors: True' in repr(mb.__class__(
            gdir, settings_filesuffix=self.sfx, check_calib_params=False))

    def test_wrappers(self, gdir):
        cl = massbalance.MonthlyTIModel
        mb, fls = self._model(cl, gdir, sfx=self.sfx)
        ref, _ = self._model(cl, gdir)
        fl = fls[0]
        h = fl.surface_h
        kw = dict(fl_id=0, fls=fls)
        expected = mb.get_annual_mb(h, year=self.yr, **kw)

        # One model per flowline: the flowline of the call is passed on
        mmb = massbalance.MultipleFlowlineMassBalance(
            gdir, fls=fls, settings_filesuffix=self.sfx,
            check_calib_params=False)
        assert_allclose(mmb.get_annual_mb(h, year=self.yr, **kw), expected)
        assert_allclose(mmb.get_annual_mb_on_flowlines(year=self.yr)[2],
                        expected)
        years = np.arange(self.yr, self.yr + 3)
        assert_allclose(mmb.get_specific_mb(year=years),
                        mb.get_specific_mb(fls=fls, year=years))
        # The ELA is the one of the climatic mass balance
        mmb_ref = massbalance.MultipleFlowlineMassBalance(
            gdir, fls=fls, check_calib_params=False)
        assert_allclose(mmb.get_ela(year=years), mmb_ref.get_ela(year=years))
        assert_allclose(mb.get_ela(year=self.yr, **kw),
                        ref.get_ela(year=self.yr))

        # The 2D calibration has no flowlines: not with the factors
        assert 'heights' in massbalance._calibration_geometry(gdir, cl, True)
        gdir.settings_filesuffix = self.sfx
        try:
            with pytest.raises(InvalidWorkflowError, match='use_2d_mb'):
                massbalance._calibration_geometry(gdir, cl, True)
            assert 'fls' in massbalance._calibration_geometry(gdir, cl, False)
        finally:
            gdir.settings_filesuffix = ''

        # Random climate: the model of the year
        rmb = massbalance.RandomMassBalance(
            gdir, y0=self.yr, halfsize=5, seed=1,
            settings_filesuffix=self.sfx, check_calib_params=False)
        ryr = rmb.get_state_yr(0)
        assert_allclose(rmb.get_annual_mb(h, year=0, **kw),
                        mb.get_annual_mb(h, year=ryr, **kw))

        # Constant climate: the factors come after the interpolation
        halfsize = 5
        years = np.arange(self.yr - halfsize, self.yr + halfsize + 1)
        cmb = massbalance.ConstantMassBalance(
            gdir, y0=self.yr, halfsize=halfsize,
            settings_filesuffix=self.sfx, check_calib_params=False)
        cmb_ref = massbalance.ConstantMassBalance(
            gdir, y0=self.yr, halfsize=halfsize, check_calib_params=False)
        np.testing.assert_array_equal(cmb.get_annual_mb(h),
                                      cmb_ref.get_annual_mb(h))
        # the ELA of the wrappers ignores the flowlines as well
        assert_allclose(cmb.get_ela(**kw), cmb_ref.get_ela())
        assert_allclose(rmb.get_ela(year=0, **kw), mb.get_ela(year=ryr))
        expected = np.mean([mb.get_annual_mb(h, year=y, **kw)
                            for y in years], axis=0)
        out = cmb.get_annual_mb(h, **kw)
        scale = np.abs(expected).max()
        assert_allclose(out, expected, atol=scale * 2e-3)
        assert np.abs(out - cmb_ref.get_annual_mb(h)).max() > scale * 0.05
        mo = self.yr + 6.5 / 12
        expected = np.mean([mb.get_monthly_mb(h, year=y + 6.5 / 12, **kw)
                            for y in years], axis=0)
        assert_allclose(cmb.get_monthly_mb(h, year=mo, **kw), expected,
                        atol=np.abs(expected).max() * 2e-3)
        # ... also for the climate, and again after a change of the model
        out = cmb.get_annual_mb(h, add_climate=True, **kw)
        out_ref = cmb.get_annual_mb(h, add_climate=True)
        assert_allclose(out[4], fl.local_prcp_factors * out_ref[4])
        assert_allclose(out[3] - out[4], out_ref[3] - out_ref[4], atol=1e-9)
        cmb.temp_bias = cmb.temp_bias + 1
        mb.temp_bias = mb.temp_bias + 1
        expected = np.mean([mb.get_annual_mb(h, year=y, **kw)
                            for y in years], axis=0)
        assert_allclose(cmb.get_annual_mb(h, **kw), expected,
                        atol=scale * 2e-3)

    def test_sfc_type(self, gdir, caplog):
        """The buckets belong to the grid points, and so do the factors:
        they are the ones of the flowline of the model, for all calls."""
        mb, fls = self._model(massbalance.MonthlyTIModel, gdir, sfx=self.sfx)
        fl = fls[0]
        h = fl.surface_h
        kw = dict(fl_id=0, fls=fls)

        def sfc_model(sfx=self.sfx, fl=fl, **kwargs):
            return massbalance.SfcTypeTIModel(
                gdir, fl=fl, settings_filesuffix=sfx,
                check_calib_params=False, **kwargs)

        sfc = sfc_model()
        assert_allclose(sfc.local_prcp_factors, fl.local_prcp_factors)
        assert_allclose(sfc.local_melt_f_factors, fl.local_melt_f_factors)

        # The factor of the snow, without surface type distinction: the
        # temperature index model
        fl_p = copy.deepcopy(fl)
        fl_p.local_melt_f_factors = None
        kw_p = dict(fl_id=0, fls=[fl_p])
        sfc = sfc_model(fl=fl_p, melt_f_ratio=1)
        assert sfc.local_melt_f_factors is None
        expected = mb.get_annual_mb(h, year=self.yr, add_climate=True, **kw_p)
        # with heights only as well: they are the ones of the grid points
        out = sfc.get_annual_mb(h, year=self.yr, add_climate=True)
        for a, b in zip(out, expected):
            assert_allclose(a, b, rtol=1e-6, atol=1e-13)
        mo = utils.date_to_floatyear(self.yr + 1, 7)
        assert_allclose(sfc.get_monthly_mb(h, year=mo, **kw_p),
                        mb.get_monthly_mb(h, year=mo, **kw_p),
                        rtol=1e-6, atol=1e-13)

        # The factor of the melt is the one of the ice (e.g. debris): snow
        # and firn melt as without it
        sfc_p = sfc_model(fl=fl_p)
        sfc = sfc_model()
        out_p = sfc_p.get_annual_mb(h, year=self.yr)
        out = sfc.get_annual_mb(h, year=self.yr)
        snow_p, firn_p, ice_p = sfc_p.get_annual_melt(self.yr)
        snow, firn, ice = sfc.get_annual_melt(self.yr)
        assert ice_p.max() > 100
        assert_allclose(snow, snow_p)
        assert_allclose(firn, firn_p)
        assert_allclose(ice, fl.local_melt_f_factors * ice_p)
        assert_allclose(sfc.mb_buckets.values, sfc_p.mb_buckets.values)
        assert_allclose((out - out_p) * sfc.sec_in_year(self.yr) *
                        sfc.ice_density, ice_p - ice, atol=1e-6)

        # Switched off, or a flowline without factors: none
        ref = sfc_model(sfx='', melt_f_ratio=1)
        assert ref.local_prcp_factors is None
        assert ref.local_melt_f_factors is None
        out_ref = ref.get_annual_mb(h, year=self.yr)
        assert np.abs(expected[0] - out_ref).max() > 1e-9
        fl_none = copy.deepcopy(fl)
        fl_none.local_prcp_factors = None
        fl_none.local_melt_f_factors = None
        assert_allclose(sfc_model(fl=fl_none, melt_f_ratio=1).get_annual_mb(
            h, year=self.yr), out_ref)

        # No snow at all is no accumulation
        fl_mod = copy.deepcopy(fl)
        fl_mod.local_prcp_factors = np.zeros(fl.nx)
        sfc = sfc_model(fl=fl_mod)
        out = sfc.get_annual_mb(h, year=self.yr, add_climate=True)
        assert np.all(out[0] <= 0)
        assert np.all(out[4] == 0)
        assert np.all(sfc.mb_buckets.values == 0)
        snow, firn, ice = sfc.get_annual_melt(self.yr)
        assert np.all(snow == 0) and np.all(firn == 0)
        assert_allclose(-out[0] * sfc.sec_in_year(self.yr) * sfc.ice_density,
                        ice, atol=1e-6)

        # The state of the model has the factors
        sfc = sfc_model()
        sfc.get_annual_mb(h, year=self.yr)
        sfc.save_to_file(filesuffix='_local_factors')
        sfc_l = massbalance.SfcTypeTIModel.load_from_file(
            gdir, filesuffix='_local_factors')
        assert_allclose(sfc_l.local_prcp_factors, fl.local_prcp_factors)
        assert_allclose(sfc_l.local_melt_f_factors, fl.local_melt_f_factors)
        assert_allclose(sfc_l.get_annual_mb(h, year=self.yr + 1),
                        sfc.get_annual_mb(h, year=self.yr + 1))
        ref = sfc_model(sfx='')
        ref.get_annual_mb(h, year=self.yr)
        ref.save_to_file(filesuffix='_local_factors')
        ref_l = massbalance.SfcTypeTIModel.load_from_file(
            gdir, filesuffix='_local_factors')
        assert ref_l.local_prcp_factors is None
        assert ref_l.local_melt_f_factors is None

        # On the height bins of a constant climate there are no grid
        # points: the factors of the flowline are mapped to the heights
        ckw = dict(mb_model_class=massbalance.SfcTypeTIModel, y0=self.yr,
                   halfsize=2, settings_filesuffix=self.sfx,
                   check_calib_params=False)
        years = np.arange(self.yr - 2, self.yr + 3)
        cmb = massbalance.ConstantMassBalance(gdir, fl=fl, **ckw)
        assert np.all(np.diff(h) <= 0)
        for name in self.names:
            fac = getattr(cmb.mbmod, name)
            assert fac.shape == cmb.hbins.shape
            # (but for the step to 1 at the end of the glacier, which the
            # bins smooth for the two points around it)
            diff = np.abs(np.interp(h[::-1], cmb.hbins, fac) -
                          getattr(fl, name)[::-1])
            assert (diff > 0.02).sum() <= 2
            assert diff.max() < 0.15
            # outside of the flowline: the factor of its end points
            assert fac[0] == getattr(fl, name)[-1]
            assert fac[-1] == getattr(fl, name)[0]
        # For this geometry it is the model on the flowline
        sfc = sfc_model()
        expected = np.mean([sfc.get_annual_mb(h, year=y) for y in years],
                           axis=0)
        scale = np.abs(expected).max()
        # (again but for the two points around the end of the glacier)
        diff = np.abs(cmb.get_annual_mb(h, **kw) - expected)
        assert (diff > scale * 0.02).sum() <= 2
        assert diff.max() < scale * 0.15
        # Without the flowline: no factors (with a warning)
        assert 'needs the flowline' not in caplog.text
        cmb_no = massbalance.ConstantMassBalance(gdir, **ckw)
        assert 'needs the flowline' in caplog.text
        assert cmb_no.mbmod.local_prcp_factors is None
        assert cmb_no.mbmod.local_melt_f_factors is None
        assert np.abs(cmb_no.get_annual_mb(h) -
                      expected).max() > scale * 0.1
        # One model per flowline (e.g. the dynamic spinup): each gets its
        # flowline
        mmb = massbalance.MultipleFlowlineMassBalance(
            gdir, fls=fls, mb_model_class=partial(
                massbalance.ConstantMassBalance,
                mb_model_class=massbalance.SfcTypeTIModel),
            y0=self.yr, halfsize=2, settings_filesuffix=self.sfx,
            check_calib_params=False)
        assert_allclose(mmb.flowline_mb_models[0].mbmod.local_prcp_factors,
                        cmb.mbmod.local_prcp_factors)
        assert_allclose(mmb.get_annual_mb(h, year=0, **kw),
                        cmb.get_annual_mb(h, **kw))

        # One model per flowline: each gets its flowline
        mmb = massbalance.MultipleFlowlineMassBalance(
            gdir, fls=fls, mb_model_class=massbalance.SfcTypeTIModel,
            settings_filesuffix=self.sfx, check_calib_params=False)
        assert_allclose(mmb.flowline_mb_models[0].local_prcp_factors,
                        fl.local_prcp_factors)
        assert_allclose(mmb.get_annual_mb(h, year=self.yr, **kw),
                        sfc_model().get_annual_mb(h, year=self.yr))

    def test_sfc_type_dynamic_spinup(self, gdir, caplog):
        """A dynamic spinup with the surface type model and the factors: the
        constant climate of its spinup phase gets them as well."""
        import logging
        sfx = '_local_spinup'
        sfc_class = massbalance.SfcTypeTIModel
        gdir.create_new_settings(sfx, parent_filesuffix=self.sfx)
        tasks.mb_calibration_from_scalar_mb(
            gdir, settings_filesuffix=sfx, observations_filesuffix=sfx,
            ref_mb=-400., ref_mb_period='1990-01-01_2000-01-01',
            overwrite_gdir=True, mb_model_class=sfc_class)
        tasks.init_present_time_glacier(gdir, settings_filesuffix=sfx,
                                        input_filesuffix='')
        mfl = gdir.read_store('model_flowlines', filesuffix=sfx)[0]
        assert mfl.local_prcp_factors is not None

        # The spinup phase: one constant climate model per flowline, with
        # the factors of the flowline on its height bins
        mb_spinup = massbalance.MultipleFlowlineMassBalance(
            gdir, settings_filesuffix=sfx, flowlines_filesuffix=sfx,
            mb_model_class=partial(massbalance.ConstantMassBalance,
                                   mb_model_class=sfc_class),
            y0=1990, halfsize=2)
        for name in self.names:
            fac = getattr(mb_spinup.flowline_mb_models[0].mbmod, name)
            assert fac.min() < 0.9 or fac.max() > 1.1

        precision_percent = 10
        # the climate data of the tests ends in 2002
        target_yr = 2002
        with caplog.at_level(logging.WARNING):
            model = run_dynamic_spinup(
                gdir, settings_filesuffix=sfx, observations_filesuffix=sfx,
                target_yr=target_yr, target_value=mfl.area_km2,
                model_flowlines_filesuffix=sfx, mb_model_class=sfc_class,
                minimise_for='area', precision_percent=precision_percent,
                precision_absolute=1, output_filesuffix=sfx)
        # no model of the task was left without its flowline
        assert 'needs the flowline' not in caplog.text
        assert model.yr == target_yr
        assert_allclose(model.area_km2, mfl.area_km2,
                        rtol=precision_percent / 100)
        # The run starts before the target year and its flowlines have the
        # factors
        fmod = FileModel(gdir.get_filepath('model_geometry', filesuffix=sfx))
        assert fmod.y0 < target_yr - 5
        for name in self.names:
            assert_allclose(getattr(fmod.fls[0], name), getattr(mfl, name))
            assert_allclose(getattr(model.fls[0], name), getattr(mfl, name))

    def test_workflow(self, gdir):
        """Calibration, inversion and a run with the factors."""
        sfx = '_local_run'
        gdir.create_new_settings(sfx, parent_filesuffix=self.sfx)
        ref_mb = -400.
        ref_mb_period = '1980-01-01_2000-01-01'
        years = np.arange(1980, 2000)
        melt_f_ref = gdir.settings['melt_f']
        tasks.mb_calibration_from_scalar_mb(
            gdir, settings_filesuffix=sfx, observations_filesuffix=sfx,
            ref_mb=ref_mb, ref_mb_period=ref_mb_period, overwrite_gdir=True)
        gdir.settings_filesuffix = sfx
        melt_f = gdir.settings['melt_f']
        assert gdir.settings['mb_global_params']['use_local_prcp_factors']
        assert gdir.settings['mb_global_params']['use_local_melt_f_factors']
        gdir.settings_filesuffix = ''
        assert melt_f != melt_f_ref

        # The calibrated model gives the reference, with the factors only
        fls = gdir.read_store('inversion_flowlines')
        mb = massbalance.MonthlyTIModel(gdir, settings_filesuffix=sfx)
        smb = mb.get_specific_mb(fls=fls, year=years)
        assert_allclose(smb.mean(), ref_mb, atol=1e-3)
        smb = mb.get_specific_mb(fls[0].surface_h, fls[0].widths,
                                 year=years)
        assert np.abs(smb.mean() - ref_mb) > 10

        # A dynamical run, with the hydrological output
        cfg.PARAMS['store_diagnostic_variables'] = ALL_DIAGS
        cfg.PARAMS['store_model_geometry'] = True
        tasks.init_present_time_glacier(gdir, settings_filesuffix=sfx,
                                        input_filesuffix='')
        tasks.run_with_hydro(gdir, run_task=tasks.run_from_climate_data,
                             settings_filesuffix=sfx, ys=1980, ye=2000,
                             output_filesuffix=sfx)
        tasks.run_from_climate_data(gdir, ys=1980, ye=2000,
                                    output_filesuffix='_nolocal')
        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix=sfx)) as ds:
            odf = ds[['volume_m3', 'model_mb', 'residual_mb',
                      'melt_on_glacier']].to_dataframe().iloc[:-1]
        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_nolocal')) as ds:
            assert np.abs(ds.volume_m3.values[-1] /
                          odf['volume_m3'].iloc[-1] - 1) > 0.01
        # The mass balance of the hydrological output is the one of the
        # run: the residual of its reconstruction is small (it would be
        # large without the factors)
        reconstructed_vol = (odf['model_mb'].cumsum() /
                             cfg.PARAMS['ice_density'] +
                             odf['volume_m3'].iloc[0])
        assert_allclose(odf['volume_m3'].iloc[1:], reconstructed_vol.iloc[:-1])
        assert_allclose(odf['residual_mb'] / odf['melt_on_glacier'], 0,
                        atol=0.025)
        # The climatic mb of the flowline diagnostics is the one of the run,
        # whatever the elevation feedback (which changes little in a year)
        cmbs = {}
        for feedback in ['annual', 'monthly']:
            tasks.run_from_climate_data(
                gdir, settings_filesuffix=sfx, ys=1980, ye=1982,
                mb_elev_feedback=feedback, store_fl_diagnostics=True,
                output_filesuffix=sfx + '_' + feedback)
            fp = gdir.get_filepath('fl_diagnostics',
                                   filesuffix=sfx + '_' + feedback)
            with xr.open_dataset(fp, group='fl_0') as ds:
                cmbs[feedback] = ds.climatic_mb.isel(time=1).values
        # (it is only stored where there is ice)
        ice = (cmbs['annual'] != 0) & (cmbs['monthly'] != 0)
        assert ice.sum() > 30
        assert np.abs(cmbs['annual'][ice]).max() > 1
        assert_allclose(cmbs['annual'][ice], cmbs['monthly'][ice], atol=0.3)

        # The geometry file has the factors, for the runs starting from it
        fmod = FileModel(gdir.get_filepath('model_geometry', filesuffix=sfx))
        mfl = gdir.read_store('model_flowlines', filesuffix=sfx)[0]
        for name in self.names:
            assert_allclose(getattr(fmod.fls[0], name), getattr(mfl, name))


@pytest.mark.test_env("models_mb")
class TestMassBalanceModels:
    def test_past_mb_model(self, hef_gdir):

        rho = cfg.PARAMS['ice_density']

        gdir = hef_gdir
        init_present_time_glacier(gdir)

        # Climate period
        yrp = [1851, 2000]

        # Flowlines height
        h, w = gdir.get_inversion_flowline_hw()

        mb_mod = massbalance.MonthlyTIModel(gdir, bias=0)
        for i, yr in enumerate(np.arange(yrp[0], yrp[1] + 1)):
            my_mb_on_h = (mb_mod.get_annual_mb(h, yr) * mb_mod.sec_in_year(yr) *
                          rho)
            ela_z = mb_mod.get_ela(year=yr)
            totest = (mb_mod.get_annual_mb([ela_z], year=yr) *
                      mb_mod.sec_in_year(yr) * rho)
            assert_allclose(totest[0], 0, atol=1)

        mb_mod = massbalance.MonthlyTIModel(gdir)
        for i, yr in enumerate(np.arange(yrp[0], yrp[1] + 1)):
            ela_z = mb_mod.get_ela(year=yr)
            totest = (mb_mod.get_annual_mb([ela_z], year=yr) *
                      mb_mod.sec_in_year(yr) * rho)
            assert_allclose(totest[0], 0, atol=1)

        # real data
        h, w = gdir.get_inversion_flowline_hw()
        mbdf = gdir.get_ref_mb_data()
        mbdf.loc[yr, 'MY_MB'] = np.nan
        mb_mod = massbalance.MonthlyTIModel(gdir)
        for yr in mbdf.index.values:
            my_mb_on_h = (mb_mod.get_annual_mb(h, yr) *
                          mb_mod.sec_in_year(yr) * rho)
            mbdf.loc[yr, 'MY_MB'] = np.average(my_mb_on_h, weights=w)

        np.testing.assert_allclose(mbdf['ANNUAL_BALANCE'].mean(),
                                   mbdf['MY_MB'].mean(),
                                   atol=1e-2)
        mbdf['MY_ELA'] = mb_mod.get_ela(year=mbdf.index.values)
        assert mbdf[['MY_ELA', 'MY_MB']].corr().values[0, 1] < -0.9
        assert mbdf[['MY_ELA', 'ANNUAL_BALANCE']].corr().values[0, 1] < -0.6

        mb_mod = massbalance.MonthlyTIModel(gdir, bias=0)
        for yr in mbdf.index.values:
            my_mb_on_h = (mb_mod.get_annual_mb(h, yr) * mb_mod.sec_in_year(yr) *
                          rho)
            mbdf.loc[yr, 'MY_MB'] = np.average(my_mb_on_h, weights=w)

        np.testing.assert_allclose(mbdf['ANNUAL_BALANCE'].mean(),
                                   mbdf['MY_MB'].mean(),
                                   atol=1e-2)

        mb_mod = massbalance.MonthlyTIModel(gdir)
        for yr in mbdf.index.values:
            my_mb_on_h = (mb_mod.get_annual_mb(h, yr) * mb_mod.sec_in_year(yr) *
                          rho)
            mbdf.loc[yr, 'MY_MB'] = np.average(my_mb_on_h, weights=w)
            mb_mod.temp_bias = 1
            my_mb_on_h = (mb_mod.get_annual_mb(h, yr) * mb_mod.sec_in_year(yr) *
                          rho)
            mbdf.loc[yr, 'BIASED_MB'] = np.average(my_mb_on_h, weights=w)
            mb_mod.temp_bias = 0

        np.testing.assert_allclose(mbdf['ANNUAL_BALANCE'].mean(),
                                   mbdf['MY_MB'].mean(),
                                   atol=1e-2)
        assert mbdf.ANNUAL_BALANCE.mean() > mbdf.BIASED_MB.mean()

        # Repeat
        mb_mod = massbalance.MonthlyTIModel(gdir, repeat=True, ys=1901, ye=1950)
        yrs = np.arange(100) + 1901
        mb = mb_mod.get_specific_mb(h, w, year=yrs)
        assert_allclose(mb[50], mb[-50])

        # Go for glacier wide now
        fls = gdir.read_store('inversion_flowlines')
        mb_gw_mod = massbalance.MultipleFlowlineMassBalance(gdir, fls=fls,
                                                            repeat=True,
                                                            ys=1901, ye=1950)
        mb_gw = mb_gw_mod.get_specific_mb(year=yrs)
        assert_allclose(mb, mb_gw)

        # Test massbalance task
        s = massbalance.fixed_geometry_mass_balance(gdir)
        assert s.index[0] == 1802
        assert s.index[-1] == 2002

        s = massbalance.fixed_geometry_mass_balance(gdir, ys=1990, ye=2000)
        assert s.index[0] == 1990
        assert s.index[-1] == 2000

        s = massbalance.fixed_geometry_mass_balance(gdir,
                                                    years=mbdf.index.values)
        assert_allclose(s, mbdf['MY_MB'])

        # compare get_monhtly_mb and get_annual_mb
        mb_mod = massbalance.MonthlyTIModel(gdir)
        yr = 2000
        mb_annual, t_a, tmelt_a, prcp_a, prcpsol_a = mb_mod.get_annual_mb(
            h, year=yr, add_climate=True
        )
        mb_monthly = []
        t_m = []
        tmelt_m = []
        prcp_m = []
        prcpsol_m = []
        for fyr in utils.float_years_timeseries(y0=2000, y1=2001)[:-1]:
            mb_tmp, t_tmp, tmelt_tmp, prcp_tmp, prcpsol_tmp = mb_mod.get_monthly_mb(
                h, year=fyr, add_climate=True
            )
            mb_monthly.append(mb_tmp)
            t_m.append(t_tmp)
            tmelt_m.append(tmelt_tmp)
            prcp_m.append(prcp_tmp)
            prcpsol_m.append(prcpsol_tmp)

        # climate forcing of mb should be the same
        np.testing.assert_allclose(np.sum(tmelt_m, axis=0), tmelt_a)
        np.testing.assert_allclose(np.sum(prcpsol_m, axis=0), prcpsol_a)
        np.testing.assert_allclose((np.sum(prcpsol_m, axis=0) -
                                    mb_mod.melt_f * np.sum(tmelt_m,axis=0)) /
                                   mb_mod.sec_in_year(yr) / mb_mod.ice_density,
                                   mb_annual)

        # test implementation of days of month in MonthlyTIModel.get_annual_mb
        myr = utils.date_to_floatyear(np.repeat(int(np.floor(yr)), 12),
                                      np.arange(1, 13))
        days_of_month = [mb_mod.days_in_month(year=yr) for yr in myr]
        # no leap years should be used in MonthlyTIModel
        assert np.sum(days_of_month) == 365

    def test_repr(self, hef_gdir):
        from textwrap import dedent

        expected = dedent("""\
        <oggm.MassBalanceModel>
          Class: MonthlyTIModel
          Attributes:
            - hemisphere: nh
            - climate_source: histalp_merged_hef.nc
            - melt_f: 6.54
            - prcp_fac: 2.50
            - temp_bias: 0.00
            - bias: 0.00
            - settings_filesuffix:\x20
            - ice_density: 900.0
            - use_leap_years: False
            - filename: climate_historical
            - input_filesuffix:\x20
            - temp_all_solid: 0.0
            - temp_all_liq: 2.0
            - temp_melt: -1.0
            - temp_default_gradient: -0.0065
            - temp_use_lapserates_clim: False
            - prcp_default_gradient: 0.0
            - prcp_gradient_min_fac: 0.8
            - prcp_top_reduction_zfrac: 0.75
            - prcp_top_reduction_fac: 0.875
            - prcp_top_reduction_min_zrange: 1000.0
            - use_local_prcp_factors: False
            - use_local_melt_f_factors: False
            - repeat: False
            - ref_hgt: 3160.0
            - ys: 1802
            - ye: 2002
            - ys_float: 1802.0
            - ye_float: 2002.9150684931508
        """)
        mb_mod = massbalance.MonthlyTIModel(hef_gdir, bias=0)
        assert mb_mod.__repr__() == expected

    @pytest.mark.usefixtures('hef_daily_data')
    def test_repr_daily_and_sfc_type(self, hef_gdir):
        from textwrap import dedent

        expected = dedent(f"""\
        <oggm.MassBalanceModel>
          Class: DailyTIModel
          Attributes:
            - hemisphere: nh
            - climate_source: GSWP3_W5E5_daily
            - melt_f: 6.54
            - prcp_fac: 2.50
            - temp_bias: 0.00
            - bias: 0.00
            - settings_filesuffix: _daily
            - use_mb_profiles: False
            - mb_series_cache_size: 32
            - ice_density: 900.0
            - use_leap_years: True
            - filename: climate_historical
            - input_filesuffix: _daily
            - temp_all_solid: 0.0
            - temp_all_liq: 2.0
            - temp_melt: 0.0
            - temp_default_gradient: -0.0065
            - temp_use_lapserates_clim: False
            - prcp_default_gradient: 0.0
            - prcp_gradient_min_fac: 0.8
            - prcp_top_reduction_zfrac: 0.75
            - prcp_top_reduction_fac: 0.875
            - prcp_top_reduction_min_zrange: 1000.0
            - use_local_prcp_factors: False
            - use_local_melt_f_factors: False
            - repeat: False
            - ref_hgt: 2252.0
            - ys: 1901
            - ye: 2019
            - ys_float: 1901.0
            - ye_float: 2019.9972602739726
        """
                          )
        mb_mod = massbalance.DailyTIModel(hef_gdir,
                                          settings_filesuffix='_daily', bias=0,
                                          check_calib_params=False)
        assert mb_mod.__repr__() == expected

        expected = dedent(f"""\
        <oggm.MassBalanceModel>
          Class: SfcTypeTIModel
          Attributes:
            - settings_filesuffix: _daily
            - hemisphere: nh
            - ice_density: 900.0
            - use_leap_years: True
            - mb_model_class: MonthlyTIModel
            - filename: climate_historical
            - input_filesuffix:\x20
            - bias: 0.0
            - ye: 2002
            - aging_frequency: monthly
            - climate_resolution: monthly
            - spinup_years: 6
            - save_spinup_mbs: True
            - tau_e: 1.0
            - melt_f_ratio: 0.5
            - melt_f_change: neg_exp
            - snow_density: 300
            - density_change: neg_exp
            - store_buckets: False
            - use_previous_mbs: False
            - store_snowline: False
            - snowline_interpolation: True
        """)
        mb_mod = massbalance.SfcTypeTIModel(hef_gdir,
                                            settings_filesuffix='_daily',
                                            check_calib_params=False)
        assert mb_mod.__repr__() == expected

    def test_time_axis(self, hef_gdir, case_dir):
        # The dates of the models must be the ones cftime decodes from the
        # climate file, for the monthly, the daily and a GCM file
        import cftime
        from oggm.utils import ncDataset

        # an own copy: the files added here are not for the rest of the class
        gdir = tasks.copy_to_basedir(hef_gdir, base_dir=case_dir, setup='all')

        f = get_demo_file('cesm.TREFHT.160001-200512.selection.nc')
        cfg.PATHS['cesm_temp_file'] = f
        f = get_demo_file('cesm.PRECC.160001-200512.selection.nc')
        cfg.PATHS['cesm_precc_file'] = f
        f = get_demo_file('cesm.PRECL.160001-200512.selection.nc')
        cfg.PATHS['cesm_precl_file'] = f
        gcm_climate.process_cesm_data(gdir)
        tasks.process_gswp3_w5e5_data(gdir, daily=True)

        ModelSettings(gdir, filesuffix='_daily', parent_filesuffix='')
        models = [
            (massbalance.MonthlyTIModel, 'climate_historical', '', 'standard',
             dict()),
            (massbalance.DailyTIModel, 'climate_historical', '_daily',
             'standard',
             dict(settings_filesuffix='_daily', check_calib_params=False)),
            (massbalance.MonthlyTIModel, 'gcm_data', '', 'noleap',
             dict(filename='gcm_data')),
        ]
        for mb_model_class, filename, suffix, cal, kwargs in models:
            fpath = gdir.get_filepath(filename, filesuffix=suffix)
            with ncDataset(fpath) as nc:
                time = nc.variables['time']
                assert time.calendar == cal
                ref = cftime.num2date(time[:], time.units,
                                      calendar=time.calendar)
            ref_y = np.array([t.year for t in ref])
            ref_m = np.array([t.month for t in ref])
            ref_d = np.array([t.day for t in ref])

            mb_mod = mb_model_class(gdir, **kwargs)
            np.testing.assert_array_equal(mb_mod.years, ref_y)
            np.testing.assert_array_equal(mb_mod.months, ref_m)
            np.testing.assert_array_equal(mb_mod.days, ref_d)

            # a selection of years
            ys, ye = ref_y[0] + 10, ref_y[-1] - 10
            pok = (ref_y >= ys) & (ref_y <= ye)
            mb_mod = mb_model_class(gdir, ys=ys, ye=ye, **kwargs)
            np.testing.assert_array_equal(mb_mod.years, ref_y[pok])
            np.testing.assert_array_equal(mb_mod.months, ref_m[pok])
            np.testing.assert_array_equal(mb_mod.days, ref_d[pok])
            assert (mb_mod.ys, mb_mod.ye) == (ys, ye)

    def test_check_calib_params_climate_source(self, hef_gdir):
        # The baseline climate source check should fire when the baseline
        # climate of the gdir was swapped after calibration, but not when
        # deliberately running with another climate file (e.g. a GCM).
        from oggm.utils import ncDataset

        gdir = hef_gdir

        # The default run is fine
        massbalance.MonthlyTIModel(gdir)

        # Fake a GCM file: same data, but another climate source
        fpath = gdir.get_filepath('climate_historical')
        gcm_path = gdir.get_filepath('gcm_data', filesuffix='_fake_gcm')
        shutil.copyfile(fpath, gcm_path)
        with ncDataset(gcm_path, 'a') as nc:
            nc.climate_source = 'FAKE-GCM_ssp585'

        try:
            # A GCM run never matches the calibration climate source by
            # construction - this should not raise
            massbalance.MonthlyTIModel(gdir, filename='gcm_data',
                                       input_filesuffix='_fake_gcm')

            # But a swapped baseline climate still has to raise
            with ncDataset(fpath, 'a') as nc:
                source = nc.climate_source
                nc.climate_source = 'FAKE-BASELINE'
            try:
                with pytest.raises(InvalidWorkflowError,
                                   match='FAKE-BASELINE'):
                    massbalance.MonthlyTIModel(gdir)
            finally:
                with ncDataset(fpath, 'a') as nc:
                    nc.climate_source = source
        finally:
            os.remove(gcm_path)

    @pytest.mark.usefixtures('hef_daily_data')
    @pytest.mark.parametrize("cl", [massbalance.MonthlyTIModel,
                                    massbalance.DailyTIModel,],)
    def test_prcp_fac_temp_bias_update(self, hef_gdir, cl):

        gdir = hef_gdir
        init_present_time_glacier(gdir)

        if is_daily_model(cl):
            check_calib_params = False
            settings_filesuffix = '_daily'
        else:
            check_calib_params = True
            settings_filesuffix = ''
        mb_mod = cl(gdir, settings_filesuffix=settings_filesuffix, bias=0,
                    check_calib_params=check_calib_params)
        # save old precipitation/temperature time series
        prcp_old = mb_mod.prcp.copy()
        temp_old = mb_mod.temp.copy()
        prcp_fac_old = cfg.PARAMS['prcp_fac_default']
        temp_bias_old = 0
        # basic checks
        assert mb_mod.prcp_fac == prcp_fac_old
        assert mb_mod._prcp_fac == prcp_fac_old
        assert mb_mod.temp_bias == temp_bias_old

        # Now monthly stuff
        mb_mod.temp_bias = [0] * 12
        np.testing.assert_allclose(mb_mod.temp_bias, temp_bias_old)
        mb_mod.prcp_fac = [prcp_fac_old] * 12
        np.testing.assert_allclose(mb_mod.prcp_fac, prcp_fac_old)

        # increase prcp by factor of 10 and add a temperature bias of 1
        factor = 10
        mb_mod.prcp_fac = factor
        temp_bias = 1
        mb_mod.temp_bias = temp_bias
        assert mb_mod.prcp_fac == factor
        assert mb_mod._prcp_fac == factor
        assert mb_mod.temp_bias == temp_bias
        assert mb_mod._temp_bias == temp_bias
        prcp_new = mb_mod.prcp
        temp_new = mb_mod.temp
        assert_allclose(prcp_new, prcp_old * factor / prcp_fac_old)
        assert_allclose(temp_new, temp_old + temp_bias - temp_bias_old)

        # check if it gets back to the old prcp/temp time series
        mb_mod.prcp_fac = prcp_fac_old
        assert mb_mod.prcp_fac == prcp_fac_old
        assert mb_mod._prcp_fac == prcp_fac_old
        assert_allclose(mb_mod.prcp, prcp_old)

        mb_mod.temp_bias = temp_bias_old
        assert mb_mod.temp_bias == temp_bias_old
        assert mb_mod._temp_bias == temp_bias_old
        assert_allclose(mb_mod.temp, temp_old)

        # check if error occurs for invalid prcp_fac
        with pytest.raises(InvalidParamsError):
            mb_mod.prcp_fac = -100

    @pytest.mark.usefixtures('hef_daily_data')
    @pytest.mark.parametrize("cl", [massbalance.MonthlyTIModel,
                                    massbalance.DailyTIModel,
                                    massbalance.ConstantMassBalance,
                                    massbalance.RandomMassBalance,])
    def test_glacierwide_mb_model(self, hef_gdir, cl):
        gdir = hef_gdir
        init_present_time_glacier(gdir)

        check_calib_params = True
        settings_filesuffix = ''
        if is_daily_model(cl):
            start_year = 1979
            eval_year = 2000
            yrs = np.arange(39) + start_year  # data until 2019
            check_calib_params = False
            settings_filesuffix = '_daily'
        else:
            start_year = 1901
            eval_year = 1950
            yrs = np.arange(100) + start_year

        fls = gdir.read_store('model_flowlines')
        h = np.array([])
        w = np.array([])
        for fl in fls:
            w = np.append(w, fl.widths)
            h = np.append(h, fl.surface_h)

        if cl is massbalance.RandomMassBalance:
            kwargs = {'seed': 0, 'y0': 1985}
        elif cl is massbalance.ConstantMassBalance:
            kwargs = {'y0': 1985}
        else:
            kwargs = {}

        mb = cl(gdir, settings_filesuffix=settings_filesuffix,
                check_calib_params=check_calib_params, **kwargs)
        mb_gw = massbalance.MultipleFlowlineMassBalance(
            gdir, settings_filesuffix=settings_filesuffix, fls=fls,
            mb_model_class=cl, check_calib_params=check_calib_params, **kwargs)

        assert_allclose(mb.get_specific_mb(h, w, year=yrs),
                        mb_gw.get_specific_mb(year=yrs))

        assert_allclose(mb.get_ela(year=yrs),
                        mb_gw.get_ela(year=yrs))

        _h, _w, mbs_gw = mb_gw.get_annual_mb_on_flowlines(year=eval_year)
        mbs_h = mb.get_annual_mb(_h, year=eval_year)

        assert_allclose(mbs_h, mbs_gw)

        _h, _w, mbs_gw = mb_gw.get_monthly_mb_on_flowlines(year=eval_year)
        mbs_h = mb.get_monthly_mb(_h, year=eval_year)

        assert_allclose(mbs_h, mbs_gw)

        if is_daily_model(cl):
            _h, _w, mbs_gw = mb_gw.get_daily_mb_on_flowlines(year=eval_year)
            mbs_h = mb.get_daily_mb(_h, year=eval_year)

            assert_allclose(mbs_h, mbs_gw)

        mb.bias = 100
        mb_gw.bias = 100

        assert_allclose(mb.get_specific_mb(h, w, year=yrs[:10]),
                        mb_gw.get_specific_mb(year=yrs[:10]))

        assert_allclose(mb.get_ela(year=yrs[:10]),
                        mb_gw.get_ela(year=yrs[:10]))

        mb.temp_bias = 100
        mb_gw.temp_bias = 100

        assert mb.temp_bias == mb_gw.temp_bias

        assert_allclose(mb.get_specific_mb(h, w, year=yrs[:10]),
                        mb_gw.get_specific_mb(year=yrs[:10]))

        assert_allclose(mb.get_ela(year=yrs[:10]),
                        mb_gw.get_ela(year=yrs[:10]))

        mb.prcp_fac = 100
        mb_gw.prcp_fac = 100

        assert mb.prcp_fac == mb_gw.prcp_fac

        assert_allclose(mb.get_specific_mb(h, w, year=yrs[:10]),
                        mb_gw.get_specific_mb(year=yrs[:10]))

        assert_allclose(mb.get_ela(year=yrs[:10]),
                        mb_gw.get_ela(year=yrs[:10]))

        assert_allclose(mb.get_ela(year=yrs[:30]),
                        mb_gw.get_ela(year=yrs[:30]))

        if issubclass(cl, (massbalance.MonthlyTIModel,
                           massbalance.DailyTIModel,),):
            mb = cl(gdir, settings_filesuffix=settings_filesuffix,
                    check_calib_params=check_calib_params)
            mb_gw = massbalance.MultipleFlowlineMassBalance(
                gdir, settings_filesuffix=settings_filesuffix,
                mb_model_class=cl, check_calib_params=check_calib_params)
            mb = massbalance.UncertainMassBalance(mb, rdn_bias_seed=1,
                                                  rdn_prcp_fac_seed=2,
                                                  rdn_temp_bias_seed=3)
            mb_gw = massbalance.UncertainMassBalance(mb_gw, rdn_bias_seed=1,
                                                     rdn_prcp_fac_seed=2,
                                                     rdn_temp_bias_seed=3)
        assert_allclose(mb.get_specific_mb(h, w, year=yrs[:30]),
                        mb_gw.get_specific_mb(fls=fls, year=yrs[:30]))

    def test_mb_series(self, hef_gdir):
        # The vectorised get_*_mb_series of MonthlyTIModel give the same
        # results as the calls to get_monthly_mb and get_annual_mb, and so
        # does get_specific_mb
        gdir = hef_gdir
        fls = gdir.read_store('inversion_flowlines')
        assert len(fls) > 1
        h = np.concatenate([fl.surface_h for fl in fls])
        hw, ww = gdir.get_inversion_flowline_hw()
        years = np.arange(1960, 2003)
        months = utils.date_to_floatyear(np.repeat(np.arange(1995, 2003), 12),
                                         np.tile(np.arange(1, 13), 8))

        def loop(fn, yrs):
            return np.stack([fn(h, year=y) for y in yrs], axis=-1)

        def loop_specific_mb(mod, **kwargs):
            # The generic implementation: one call per time step
            mod.has_fast_mb_series = lambda time_resolution='annual': False
            try:
                return mod.get_specific_mb(**kwargs)
            finally:
                del mod.has_fast_mb_series

        setups = [({}, {}),
                  ({'use_leap_years': True}, {}),
                  ({'bias': 100.}, {}),
                  ({}, {'temp_bias': np.linspace(-1, 1, 12),
                        'prcp_fac': np.linspace(2, 3, 12)}),
                  ({'ys': 1990, 'ye': 1999, 'repeat': True}, {}),
                  ]
        for kwargs, attrs in setups:
            mod = massbalance.MonthlyTIModel(gdir, **kwargs)
            for k, v in attrs.items():
                setattr(mod, k, v)
            assert mod.has_fast_mb_series('annual')
            assert mod.has_fast_mb_series('monthly')
            assert not mod.has_fast_mb_series('daily')

            out = mod.get_annual_mb_series(h, years)
            assert out.shape == (len(h), len(years))
            assert_allclose(out, loop(mod.get_annual_mb, years),
                            rtol=1e-10, atol=1e-16)
            out = mod.get_monthly_mb_series(h, months)
            assert out.shape == (len(h), len(months))
            assert_allclose(out, loop(mod.get_monthly_mb, months),
                            rtol=1e-10, atol=1e-16)

            for tr, yrs in [('annual', years), ('monthly', months)]:
                ref = loop_specific_mb(mod, fls=fls, year=yrs,
                                       time_resolution=tr)
                out = mod.get_specific_mb(fls=fls, year=yrs, time_resolution=tr)
                assert_allclose(out, ref, rtol=1e-10, atol=1e-8)
                ref = loop_specific_mb(mod, heights=hw, widths=ww, year=yrs,
                                       time_resolution=tr)
                out = mod.get_specific_mb(heights=hw, widths=ww, year=yrs,
                                          time_resolution=tr)
                assert_allclose(out, ref, rtol=1e-10, atol=1e-8)

        # One time step: same shapes and types as before
        mod = massbalance.MonthlyTIModel(gdir)
        assert mod.get_monthly_mb_series(h, 2000.5).shape == (len(h), 1)
        assert mod.get_annual_mb_series(h, 2000).shape == (len(h), 1)
        assert np.ndim(mod.get_specific_mb(fls=fls, year=2000)) == 0
        assert_allclose(mod.get_specific_mb(fls=fls, year=2000),
                        loop_specific_mb(mod, fls=fls, year=2000))

        # Out of the climate data
        with pytest.raises(ValueError):
            mod.get_annual_mb_series(h, [1990, 1700])
        with pytest.raises(ValueError):
            mod.get_monthly_mb_series(h, [2000.5, 2100.5])

        # Several flowlines, with one MB model each
        mbmod = massbalance.MultipleFlowlineMassBalance(
            gdir, use_inversion_flowlines=True)
        assert mbmod.has_fast_mb_series('annual')
        assert_allclose(mbmod.get_specific_mb(year=years),
                        loop_specific_mb(mbmod, year=years), rtol=1e-10)
        assert_allclose(mbmod.get_annual_mb_series(fls[0].surface_h, years,
                                                   fl_id=0),
                        mod.get_annual_mb_series(fls[0].surface_h, years),
                        rtol=1e-10, atol=1e-16)

        # A subclass overriding the methods is not bypassed
        class MyModel(massbalance.MonthlyTIModel):
            def get_monthly_mb(self, heights, year=None, **kwargs):
                return 2 * super().get_monthly_mb(heights, year=year)

        mymod = MyModel(gdir)
        assert not mymod.has_fast_mb_series('monthly')
        assert mymod.has_fast_mb_series('annual')
        assert_allclose(mymod.get_monthly_mb_series(h, months),
                        2 * mod.get_monthly_mb_series(h, months),
                        rtol=1e-10, atol=1e-16)
        tasks.process_gswp3_w5e5_data(gdir, daily=True)
        daily = massbalance.DailyTIModel(gdir, check_calib_params=False)
        assert not daily.has_fast_mb_series('annual')
        assert not daily.has_fast_mb_series('monthly')

    @pytest.mark.usefixtures('hef_daily_data')
    @pytest.mark.parametrize("model", [massbalance.MonthlyTIModel,
                                       massbalance.DailyTIModel,
                                       massbalance.SfcTypeTIModel,
                                       ])
    def test_get_specific_mb(self, hef_gdir, model):

        check_calib_params = True
        settings_filesuffix = ''
        if is_daily_model(model):
            check_calib_params = False
            settings_filesuffix = '_daily'

        gdir = hef_gdir
        init_present_time_glacier(gdir)
        ys = 1979
        ye = 2002
        years = np.arange(ys, ye + 1)
        fls = gdir.read_store("inversion_flowlines")
        if issubclass(model, massbalance.SfcTypeTIModel):
            # SfcTypeTIModel has a fixed grid of points defined at
            # initialisation. mb_mod_native below is built without an
            # explicit `fl`, so it defaults to only the main flowline
            # (fls[-1]) - use its heights/widths here instead of the
            # concatenation over all flowlines, which would not match the
            # number of grid points it was initialised with.
            heights_native = fls[-1].surface_h
            widths_native = fls[-1].widths
        else:
            heights_native = np.concatenate([i.surface_h for i in fls], axis=0)
            widths_native = np.concatenate([i.widths for i in fls], axis=0)

        stateful_kwargs = {}
        if issubclass(model, massbalance.SfcTypeTIModel):
            # SfcTypeTIModel keeps a running bucket state and by default
            # refuses to go back to an already-passed year. Below we query
            # the same years repeatedly (once as an array, then again as
            # single values / at a different time_resolution), so we need
            # to allow retrieving already-computed years.
            stateful_kwargs['use_previous_mbs'] = True

        mb_mod_native = model(gdir, settings_filesuffix=settings_filesuffix,
                              check_calib_params=check_calib_params,
                              ys=ys, ye=ye, **stateful_kwargs)
        mb_mod_multi_fls = massbalance.MultipleFlowlineMassBalance(
            gdir, settings_filesuffix=settings_filesuffix, fls=fls,
            mb_model_class=model, check_calib_params=check_calib_params,
            ys=ys, ye=ye, **stateful_kwargs,
        )

        for mb_mod, fls, heights, widths in zip(
                [mb_mod_native, mb_mod_multi_fls], [None, fls],
                [heights_native, None], [widths_native, None]):
            # test call with array
            smb = mb_mod.get_specific_mb(year=years, fls=fls, heights=heights,
                                         widths=widths,)
            assert isinstance(smb, np.ndarray)
            assert smb.shape == (1 + (ye - ys),)
            # test call with single value
            smb_single = mb_mod.get_specific_mb(year=years[0], fls=fls,
                                                heights=heights, widths=widths,)
            assert isinstance(smb_single, float)
            assert smb_single == smb[0]

            # monthly resolution
            years_m = utils.float_years_timeseries(ys, ye, include_last_year=True)
            smb_monthly = mb_mod.get_specific_mb(year=years_m, fls=fls,
                                                 heights=heights, widths=widths,
                                                 time_resolution='monthly',)
            assert isinstance(smb_monthly, np.ndarray)
            assert len(smb) * 12 == len(smb_monthly)
            # should be the same as annual in total
            np.testing.assert_allclose(smb.sum(), smb_monthly.sum())
            # and also per year it should be the same
            np.testing.assert_allclose(smb,
                                       smb_monthly.reshape((len(smb), 12)).sum(axis=1))
            # test call with single value
            smb_monthly_single = mb_mod.get_specific_mb(year=years_m[0],
                                                        fls=fls,
                                                        heights=heights,
                                                        widths=widths,
                                                        time_resolution='monthly',
            )
            assert isinstance(smb_monthly_single, float)
            assert smb_monthly_single == smb_monthly[0]

            if is_daily_model(model):
                # daily resolution
                years_d = utils.float_years_timeseries(ys, ye, daily=True,
                                                       include_last_year=True)
                smb_daily = mb_mod.get_specific_mb(year=years_d, fls=fls,
                                                   heights=heights,
                                                   widths=widths,
                                                   time_resolution='daily',)
                assert isinstance(smb_daily, np.ndarray)
                total_days = sum(
                    [mb_mod.days_in_year(yr) for yr in years])
                assert len(smb_daily) == total_days
                # should be the same as annual in total
                np.testing.assert_allclose(smb.sum(), smb_daily.sum())
                # also for each year it should be the same,
                # a bit complicated because of leap years
                start_index = 0
                for i, yr in enumerate(years):
                    end_index = start_index + mb_mod.days_in_year(yr)
                    np.testing.assert_allclose(smb[i],
                                               smb_daily[start_index:end_index].sum())
                    start_index = end_index
                # test call with single value
                smb_daily_single = mb_mod.get_specific_mb(year=years_d[0],
                                                          fls=fls,
                                                          heights=heights,
                                                          widths=widths,
                                                          time_resolution='daily',)
                assert isinstance(smb_daily_single, float)
                assert smb_daily_single == smb_daily[0]

    @pytest.mark.usefixtures('hef_daily_data')
    @pytest.mark.parametrize("model", [massbalance.MonthlyTIModel,
                                       massbalance.DailyTIModel])
    def test_get_ela(self, hef_gdir, model):

        check_calib_params = True
        settings_filesuffix = ''
        if is_daily_model(model):
            check_calib_params = False
            settings_filesuffix = '_daily'
        gdir = hef_gdir
        init_present_time_glacier(gdir)
        ys = 1979
        ye = 2019
        years = np.arange(ys, ye + 1)

        fls = gdir.read_store("inversion_flowlines")
        mb_mod = massbalance.MultipleFlowlineMassBalance(
            gdir,
            settings_filesuffix=settings_filesuffix,
            fls=fls,
            mb_model_class=model,
            check_calib_params=check_calib_params,
            repeat=True,
            ys=ys,
            ye=ye,
        )
        ela = mb_mod.get_ela(year=years)
        assert isinstance(ela, np.ndarray)
        assert ela.shape == (1 + (ye - ys),)

        for i, (yr, ela_array) in enumerate(zip(years, ela)):
            ela_z = mb_mod.get_ela(year=yr)
            assert isinstance(ela_z, float)
            assert ela_z == ela_array
            totest = (mb_mod.flowline_mb_models[-1].get_annual_mb([ela_z], year=yr) *
                      mb_mod.flowline_mb_models[-1].sec_in_year(yr) * mb_mod.ice_density)
            assert_allclose(totest[0], 0, atol=1)

    @pytest.mark.usefixtures('hef_daily_data')
    def test_daily_mb_model(self, hef_gdir):

        # add monthly w5e5 (daily is there) for 'fair' comparisons of
        # MonthlyTIModel to DailyTIModel later in the tests
        tasks.process_gswp3_w5e5_data(hef_gdir, output_filesuffix='_monthly')

        gdir = hef_gdir
        init_present_time_glacier(gdir)

        # Flowlines height of the main flowline
        h, w = gdir.get_inversion_flowline_hw()
        h = sorted(h)

        # for the daily model we use an own settings file because of tmelt = 0
        # and we use the other parameters as for monthly by using
        # parent_filesuffix='' (see the fixture hef_daily_data)
        mb_mod_daily = massbalance.DailyTIModel(gdir,
                                                settings_filesuffix='_daily',
                                                check_calib_params=False)
        mb_mod_monthly = massbalance.MonthlyTIModel(gdir,
                                                    input_filesuffix='_monthly',
                                                    check_calib_params=False)

        # compare MonthlyTIModel and DailyTIModel for annual mb
        yr = 2000  # just a random pick
        mb_annual_d, t_d, tmelt_d, prcp_d, prcpsol_d = mb_mod_daily.get_annual_mb(
            year=yr, heights=h, add_climate=True)
        mb_annual_m, t_m, tmelt_m, prcp_m, prcpsol_m = mb_mod_monthly.get_annual_mb(
            year=yr, heights=h, add_climate=True)

        # check that the raw climate is similar
        np.testing.assert_allclose(prcp_d, prcp_m)
        np.testing.assert_allclose(t_d, t_m, atol=0.02)

        # plot for looking at how mb gradient is changing
        if do_plot:
            plt.plot(prcpsol_d, h, label='daily')
            plt.plot(prcpsol_m, h, label='monthly')
            plt.title(f'annual solid prcp for {yr}')
            plt.legend()
            plt.show()

            plt.plot(tmelt_d, h, label='daily')
            plt.plot(tmelt_m, h, label='monthly')
            plt.title(f'annual temperature for melt {yr}')
            plt.legend()
            plt.show()

            plt.plot(mb_annual_d, h, label='daily')
            plt.plot(mb_annual_m, h, label='monthly')
            plt.title(f'annual mb for {yr}')
            plt.legend()
            plt.show()

        # because gradients are changing we can not expect a good fit here
        np.testing.assert_allclose(prcpsol_d, prcpsol_m, atol=340)
        np.testing.assert_allclose(tmelt_d, tmelt_m, atol=125)
        np.testing.assert_allclose(mb_annual_d, mb_annual_m, atol=4e-8)

        # compare MonthlyTIModel and DailyTIModel for monthly mb
        yr = 2000  # just a random pick
        m = 6  # just a random pick
        myr = utils.date_to_floatyear(yr, m)
        mb_monthly_d, t_d, tmelt_d, prcp_d, prcpsol_d = mb_mod_daily.get_monthly_mb(
            year=myr, heights=h, add_climate=True)
        mb_monthly_m, t_m, tmelt_m, prcp_m, prcpsol_m = mb_mod_monthly.get_monthly_mb(
            year=myr, heights=h, add_climate=True)
        # check that the raw climate is similar
        np.testing.assert_allclose(prcp_d, prcp_m)
        np.testing.assert_allclose(t_d, t_m, atol=1e-4)

        # plot for looking at how mb gradient is changing
        if do_plot:
            plt.plot(prcpsol_d, h, label='daily')
            plt.plot(prcpsol_m, h, label='monthly')
            plt.title(f'monthly solid prcp for {m:02d}.{yr}')
            plt.legend()
            plt.show()

            plt.plot(tmelt_d, h, label='daily')
            plt.plot(tmelt_m, h, label='monthly')
            plt.title(f'monthly temperature for melt for {m:02d}.{yr}')
            plt.legend()
            plt.show()

            plt.plot(mb_monthly_d, h, label='daily')
            plt.plot(mb_monthly_m, h, label='monthly')
            plt.title(f'monthly mb for {m:02d}.{yr}')
            plt.legend()
            plt.show()

        # because gradients are changing we can not expect a good fit here
        np.testing.assert_allclose(prcpsol_d, prcpsol_m, atol=170)
        np.testing.assert_allclose(tmelt_d, tmelt_m, atol=180)
        np.testing.assert_allclose(mb_monthly_d, mb_monthly_m, atol=1e-7)

        # look at daily mb, should look similar from the curves as monthly mb
        # from MonthlyTIModel
        yr = 2000  # just a random pick
        m = 6  # just a random pick
        d = 15  # just a random pick
        myr = utils.date_to_floatyear(yr, m, d)
        mb_daily_d, t_d, tmelt_d, prcp_d, prcpsol_d = mb_mod_daily.get_daily_mb(
            year=myr, heights=h, add_climate=True)
        assert isinstance(mb_daily_d, np.ndarray)
        assert mb_daily_d.shape[0] == len(h)

        if do_plot:

            plt.plot(prcpsol_d, h, label='daily')
            plt.title(f'daily solid prcp for {d:02d}.{m:02d}.{yr}')
            plt.legend()
            plt.show()

            plt.plot(tmelt_d, h, label='daily')
            plt.title(f'daily temperature for melt for {d:02d}.{m:02d}.{yr}')
            plt.legend()
            plt.show()

            plt.plot(mb_daily_d, h, label='daily')
            plt.title(f'daily mb for {d:02d}.{m:02d}.{yr}')
            plt.legend()
            plt.show()

        # real data (copy from MonthlyTIModel testing)
        # need to recalibrate for daily first
        mbdf = hef_gdir.get_ref_mb_data()['ANNUAL_BALANCE']
        ref_mb = mbdf.mean()
        ref_mb_period = f'{mbdf.index[0]}-01-01_{mbdf.index[-1] + 1}-01-01'

        # before recalibration compare specific mb of monthly and daily with
        # same parameters
        fls = gdir.read_store('inversion_flowlines')
        y0, y1 = ref_mb_period.split('_')
        y0 = int(y0.split('-')[0])
        y1 = int(y1.split('-')[0])
        years = np.arange(y0, y1)
        specific_mb_d = mb_mod_daily.get_specific_mb(fls=fls, year=years).mean()
        specific_mb_m = mb_mod_monthly.get_specific_mb(fls=fls, year=years).mean()
        # there is a small difference (total value in order of 280)
        np.testing.assert_allclose(specific_mb_d, specific_mb_m, atol=15)
        assert specific_mb_d > specific_mb_m
        # daily specific mb is larger than monthly with same melt_f -> after
        # calibration we expect a larger melt_f

        # do recalibration for daily and monthly
        ModelSettings(gdir, filesuffix='_monthly', parent_filesuffix='')
        massbalance.mb_calibration_from_scalar_mb(
            gdir, settings_filesuffix='_monthly',
            observations_filesuffix='_monthly',
            overwrite_gdir=True,
            ref_mb=ref_mb, ref_mb_period=ref_mb_period,
            mb_model_class=massbalance.MonthlyTIModel,
            input_filesuffix='_monthly',
        )
        massbalance.mb_calibration_from_scalar_mb(
            gdir, settings_filesuffix='_daily',
            observations_filesuffix='_daily',
            overwrite_gdir=True,
            ref_mb=ref_mb, ref_mb_period=ref_mb_period,
            mb_model_class=massbalance.DailyTIModel)

        settings_monthly = ModelSettings(gdir, filesuffix='_monthly')
        settings_daily = ModelSettings(gdir, filesuffix='_daily')
        assert settings_daily['melt_f'] > settings_monthly['melt_f']
        assert settings_daily['prcp_fac'] == settings_monthly['prcp_fac']
        assert settings_daily['temp_bias'] == settings_monthly['temp_bias']
        # after calibration the specific mb should be very close
        mb_mod_daily = massbalance.DailyTIModel(
            gdir, settings_filesuffix='_daily')
        mb_mod_monthly = massbalance.MonthlyTIModel(
            gdir, settings_filesuffix='_monthly', input_filesuffix='_monthly')
        specific_mb_d = mb_mod_daily.get_specific_mb(fls=fls, year=years).mean()
        specific_mb_m = mb_mod_monthly.get_specific_mb(fls=fls, year=years).mean()
        np.testing.assert_allclose(specific_mb_d, specific_mb_m)

        if do_plot:
            # look at monthly and daily profiles after calibration
            # one annual profile
            yr = 2000  # just a random pick
            mb_annual_d = mb_mod_daily.get_annual_mb(year=yr, heights=h)
            mb_annual_m = mb_mod_monthly.get_annual_mb(year=yr, heights=h)

            plt.plot(mb_annual_d, h, label='daily')
            plt.plot(mb_annual_m, h, label='monthly')
            plt.title('Comparing monthly and daily after calibration '
                      f'for {yr}')
            plt.legend(); plt.grid('on');
            plt.show()

            # one monthly profile
            yr = 2000  # just a random pick
            m = 6  # just a random pick
            myr = utils.date_to_floatyear(yr, m)
            mb_monthly_d = mb_mod_daily.get_monthly_mb(year=myr, heights=h)
            mb_monthly_m = mb_mod_monthly.get_monthly_mb(year=myr, heights=h)

            plt.plot(mb_monthly_d, h, label='daily')
            plt.plot(mb_monthly_m, h, label='monthly')
            plt.title('Comparing monthly and daily after calibration '
                      f'for {m:02d}.{yr}')
            plt.legend(); plt.grid('on');
            plt.show()

        # now actually compare to real data
        h, w = gdir.get_inversion_flowline_hw()
        mbdf = gdir.get_ref_mb_data()
        mbdf.loc[yr, 'MY_MB'] = np.nan
        mb_mod = massbalance.DailyTIModel(gdir, settings_filesuffix='_daily')
        for yr in mbdf.index.values:
            my_mb_on_h = (mb_mod.get_annual_mb(h, yr) * mb_mod.sec_in_year(yr) *
                          mb_mod.ice_density)
            mbdf.loc[yr, 'MY_MB'] = np.average(my_mb_on_h, weights=w)

        np.testing.assert_allclose(mbdf['ANNUAL_BALANCE'].mean(),
                                   mbdf['MY_MB'].mean(),
                                   atol=1e-2)
        mbdf['MY_ELA'] = mb_mod.get_ela(year=mbdf.index.values)
        assert mbdf[['MY_ELA', 'MY_MB']].corr().values[0, 1] < -0.9
        assert mbdf[['MY_ELA', 'ANNUAL_BALANCE']].corr().values[0, 1] < -0.6

        mb_mod = massbalance.DailyTIModel(gdir, settings_filesuffix='_daily',
                                          bias=0)
        for yr in mbdf.index.values:
            my_mb_on_h = (mb_mod.get_annual_mb(h, yr) * mb_mod.sec_in_year(yr) *
                          mb_mod.ice_density)
            mbdf.loc[yr, 'MY_MB'] = np.average(my_mb_on_h, weights=w)

        np.testing.assert_allclose(mbdf['ANNUAL_BALANCE'].mean(),
                                   mbdf['MY_MB'].mean(),
                                   atol=1e-2)

        mb_mod = massbalance.DailyTIModel(gdir, settings_filesuffix='_daily')
        for yr in mbdf.index.values:
            my_mb_on_h = (mb_mod.get_annual_mb(h, yr) * mb_mod.sec_in_year(yr) *
                          mb_mod.ice_density)
            mbdf.loc[yr, 'MY_MB'] = np.average(my_mb_on_h, weights=w)
            mb_mod.temp_bias = 1
            my_mb_on_h = (mb_mod.get_annual_mb(h, yr) * mb_mod.sec_in_year(yr) *
                          mb_mod.ice_density)
            mbdf.loc[yr, 'BIASED_MB'] = np.average(my_mb_on_h, weights=w)
            mb_mod.temp_bias = 0

        np.testing.assert_allclose(mbdf['ANNUAL_BALANCE'].mean(),
                                   mbdf['MY_MB'].mean(),
                                   atol=1e-2)
        assert mbdf.ANNUAL_BALANCE.mean() > mbdf.BIASED_MB.mean()

        # Repeat
        mb_mod = massbalance.DailyTIModel(gdir, settings_filesuffix='_daily',
                                          repeat=True, ys=1901, ye=1950)
        yrs = np.arange(100) + 1901
        mb = mb_mod.get_specific_mb(h, w, year=yrs)
        assert_allclose(mb[50], mb[-50])

        # Go for glacier wide now
        fls = gdir.read_store('inversion_flowlines')
        mb_gw_mod = massbalance.MultipleFlowlineMassBalance(
            gdir, mb_model_class=massbalance.DailyTIModel,
            settings_filesuffix='_daily', fls=fls, repeat=True, ys=1901, ye=1950)
        mb_gw = mb_gw_mod.get_specific_mb(year=yrs)
        assert_allclose(mb, mb_gw)

        # Test massbalance task
        s = massbalance.fixed_geometry_mass_balance(
            gdir, mb_model_class=massbalance.DailyTIModel,
            settings_filesuffix='_daily', climate_input_filesuffix='_daily',
        )
        assert s.index[0] == 1901
        assert s.index[-1] == 2019

        s = massbalance.fixed_geometry_mass_balance(
            gdir, mb_model_class=massbalance.DailyTIModel,
            settings_filesuffix='_daily', climate_input_filesuffix='_daily',
            ys=1990, ye=2000)
        assert s.index[0] == 1990
        assert s.index[-1] == 2000

        s = massbalance.fixed_geometry_mass_balance(
            gdir, mb_model_class=massbalance.DailyTIModel,
            settings_filesuffix='_daily', climate_input_filesuffix='_daily',
            years=mbdf.index.values)
        assert_allclose(s, mbdf['MY_MB'])

        # compare MonthlyTIModel and DailyTIModel with dynamic run, both
        # calibrated to the same mb with mb_calibration_from_scalar_mb
        tasks.run_from_climate_data(gdir, settings_filesuffix='_daily',
                                    mb_model_class=massbalance.DailyTIModel,
                                    climate_input_filesuffix='_daily',
                                    ys=1980, ye=2020,
                                    output_filesuffix='_daily')
        tasks.run_from_climate_data(gdir, settings_filesuffix='_monthly',
                                    mb_model_class=massbalance.MonthlyTIModel,
                                    climate_input_filesuffix='_monthly',
                                    ys=1980, ye=2020,
                                    output_filesuffix='_monthly')
        ds_daily = utils.compile_run_output(gdir, input_filesuffix='_daily')
        ds_monthly = utils.compile_run_output(gdir, input_filesuffix='_monthly')

        if do_plot:
            ds_daily.volume.plot(label='daily')
            ds_monthly.volume.plot(label='monthly')
            plt.legend()
            plt.show()

            ds_daily.area.plot(label='daily')
            ds_monthly.area.plot(label='monthly')
            plt.legend()
            plt.show()

        # quite some differences after static calibration
        np.testing.assert_allclose(ds_daily.volume[-1], ds_monthly.volume[-1],
                                   atol=3e7)

    @pytest.mark.usefixtures('hef_daily_data')
    def test_temp_melt_not_persisted_by_ctor(self, hef_gdir):
        """Constructing model with explicit default temp_melt shouldn't
        write to gdir settings file, and calib params check should catch
        the mismatch.
        """

        gdir = hef_gdir

        # (the value the directory was calibrated with is recorded)
        stored_before = gdir.read_yml('settings')
        assert stored_before["temp_melt"] == -1

        # DailyTIModel defaults temp_melt=0.0 while gdir calibrated with
        # monthly model (temp_melt=-1)
        with pytest.raises(InvalidWorkflowError, match="temp_melt"):
            massbalance.DailyTIModel(gdir)

        # explicit kwarg mismatching the calibration also raises
        with pytest.raises(InvalidWorkflowError, match="temp_melt"):
            massbalance.MonthlyTIModel(gdir, temp_melt=5.0)

        # opting out of the check works, uses value for instance
        mb_mod = massbalance.DailyTIModel(gdir, check_calib_params=False)
        assert mb_mod.temp_melt == 0.0

        # and in no case are the values of the models written to the
        # settings file (the first read of other parameters is recorded)
        assert gdir.read_yml('settings')["temp_melt"] == -1

        # monthly model still fine
        mb_mod = massbalance.MonthlyTIModel(gdir)
        assert mb_mod.temp_melt == gdir.settings["temp_melt"]

    @pytest.mark.usefixtures('hef_daily_data')
    def test_prcp_gradient(self, hef_gdir, monkeypatch):

        gdir = hef_gdir
        heights = np.linspace(1000, 4500, 71)
        fls = gdir.read_store('inversion_flowlines')
        zmin = np.min([fl.surface_h.min() for fl in fls])
        zmax = np.max([fl.surface_h.max() for fl in fls])
        assert zmax - zmin > 1000

        # Off by default
        ref = massbalance.MonthlyTIModel(gdir)
        assert ref.prcp_default_gradient == 0
        assert ref._get_prcp_height_factor(heights) is None

        # The calibration stored the global params
        g = 1.5e-4
        with pytest.raises(InvalidWorkflowError,
                           match='prcp_default_gradient'):
            massbalance.MonthlyTIModel(gdir, prcp_default_gradient=g)

        mb = massbalance.MonthlyTIModel(gdir, prcp_default_gradient=g,
                                        check_calib_params=False)
        assert mb.prcp_top_reduction_zrange == (zmin, zmax)
        fac = mb._get_prcp_height_factor(heights)

        z_thr = zmin + 0.75 * (zmax - zmin)
        f_thr = 1 + g * (z_thr - mb.ref_hgt)
        lin = 1 + g * (heights - mb.ref_hgt)
        # linear between the floor and the top reduction
        ok = (heights <= z_thr) & (lin >= 0.8)
        assert ok.sum() > 10
        assert_allclose(fac[ok], lin[ok])
        # floor below the reference height
        low = lin < 0.8
        assert low.sum() > 5
        assert_allclose(fac[low], 0.8)
        # GloGEM reduction at the top: down to 87.5% of the value at the
        # threshold, constant above zmax
        top = heights >= zmax
        assert top.sum() > 5
        assert_allclose(fac[top], 0.875 * f_thr)
        mid = (heights > z_thr) & (heights < zmax)
        assert mid.sum() > 3
        assert np.all(np.diff(fac[mid]) < 0)
        assert np.all((fac[mid] < f_thr) & (fac[mid] > 0.875 * f_thr))

        # Applied to the model precipitation, 1D and 2D paths
        _, _, p0, ps0 = ref.get_monthly_climate(heights, year=2000)
        _, _, p1, ps1 = mb.get_monthly_climate(heights, year=2000)
        assert_allclose(p1, p0 * fac)
        assert_allclose(ps1, ps0 * fac)
        _, _, p0, ps0 = ref.get_annual_climate(heights, year=2000)
        _, _, p1, ps1 = mb.get_annual_climate(heights, year=2000)
        assert_allclose(p1, p0 * fac)
        assert_allclose(ps1, ps0 * fac)
        dmb = (mb.get_annual_mb(heights, year=2000) -
               ref.get_annual_mb(heights, year=2000))
        ok = (ps0 > 0) & (np.abs(fac - 1) > 1e-3)
        assert ok.sum() > 50
        assert_allclose(np.sign(dmb[ok]), np.sign(fac[ok] - 1))

        # Fast series and per-year methods agree
        years = np.arange(1990, 2000)
        loop = np.stack([mb.get_annual_mb(heights, year=y) for y in years],
                        axis=1)
        assert_allclose(mb.get_annual_mb_series(heights, years), loop)
        myears = utils.date_to_floatyear(np.repeat(1999, 12), np.arange(1, 13))
        loop = np.stack([mb.get_monthly_mb(heights, year=y) for y in myears],
                        axis=1)
        assert_allclose(mb.get_monthly_mb_series(heights, myears), loop)

        # The parameters can be changed after instantiation
        mb.prcp_top_reduction_fac = 1
        assert_allclose(mb._get_prcp_height_factor(heights),
                        np.clip(lin, 0.8, None))
        mb.prcp_top_reduction_fac = 0.875
        mb.prcp_top_reduction_zrange = (3000, 3900)  # range < 1000 m
        assert_allclose(mb._get_prcp_height_factor(heights),
                        np.clip(lin, 0.8, None))
        # unless the min range is 0
        mb.prcp_top_reduction_min_zrange = 0
        fac_small = mb._get_prcp_height_factor(heights)
        z_thr = 3000 + 0.75 * 900
        assert_allclose(fac_small[heights <= z_thr],
                        np.clip(lin, 0.8, None)[heights <= z_thr])
        assert_allclose(fac_small[heights >= 3900],
                        0.875 * (1 + g * (z_thr - mb.ref_hgt)))
        mb.prcp_top_reduction_min_zrange = 1000
        mb.prcp_top_reduction_zrange = (zmin, zmax)
        # without the floor (and without the top reduction)
        mb.prcp_top_reduction_fac = 1
        mb.prcp_gradient_min_fac = 0
        assert_allclose(mb._get_prcp_height_factor(heights),
                        np.clip(lin, 0, None))
        mb.prcp_default_gradient = 0
        _, _, p1, _ = mb.get_annual_climate(heights, year=2000)
        assert_allclose(p1, p0)

        # Elevation range from the DEM without inversion flowlines
        monkeypatch.setattr(gdir, 'has_file',
                            lambda f, **kw: f == 'gridded_data')
        mb = massbalance.MonthlyTIModel(gdir, prcp_default_gradient=g,
                                        check_calib_params=False)
        dzmin, dzmax = mb.prcp_top_reduction_zrange
        assert dzmin < zmin < dzmin + 100
        assert dzmax - 100 < zmax < dzmax
        monkeypatch.setattr(gdir, 'has_file', lambda f, **kw: False)
        mb = massbalance.MonthlyTIModel(gdir, prcp_default_gradient=g,
                                        check_calib_params=False)
        with pytest.raises(InvalidWorkflowError, match='zrange'):
            mb.get_annual_mb(heights, year=2000)
        mb = massbalance.MonthlyTIModel(gdir, prcp_default_gradient=g,
                                        prcp_top_reduction_zrange=(zmin, zmax),
                                        check_calib_params=False)
        _, _, p1, _ = mb.get_annual_climate(heights, year=2000)
        assert_allclose(p1, p0 * fac)
        monkeypatch.undo()

        # Daily and surface type models
        kw = dict(check_calib_params=False)
        ref = massbalance.DailyTIModel(gdir, **kw)
        mb = massbalance.DailyTIModel(gdir, prcp_default_gradient=g, **kw)
        fac = mb._get_prcp_height_factor(heights)
        _, _, p0, _ = ref.get_daily_climate(heights, year=2000)
        _, _, p1, _ = mb.get_daily_climate(heights, year=2000)
        assert_allclose(p1, p0 * fac)
        sfc = massbalance.SfcTypeTIModel(gdir, prcp_default_gradient=g, **kw)
        assert sfc.mbmod.prcp_default_gradient == g
        assert sfc.mbmod.prcp_top_reduction_zrange == (zmin, zmax)

    @pytest.mark.slow
    @pytest.mark.usefixtures('hef_daily_data')
    def test_sfc_type_mb_model(self, hef_gdir):

        # add monthly w5e5 (daily is there) for 'fair' comparisons of
        # MonthlyTIModel to DailyTIModel later in the tests
        tasks.process_gswp3_w5e5_data(hef_gdir, output_filesuffix='_monthly')

        gdir = hef_gdir
        init_present_time_glacier(gdir)

        # only use main flowline for tests
        inv_fl = gdir.read_store('inversion_flowlines')[-1]
        h = inv_fl.surface_h

        # test different combinations of climate resolution and aging
        clim_res_aging_pairs = [('daa', ('daily_timodel', 'annual', 'annual')),
                                ('dma', ('daily_timodel', 'monthly', 'annual')),
                                ('dda', ('daily_timodel', 'daily', 'annual')),
                                ('dmm', ('daily_timodel', 'monthly', 'monthly')),
                                ('ddm', ('daily_timodel', 'daily', 'monthly')),
                                ('maa', ('monthly_timodel', 'annual', 'annual')),
                                ('mma', ('monthly_timodel', 'monthly', 'annual')),
                                ('mmm', ('monthly_timodel', 'monthly', 'monthly')),
                                ]
        # container for saving outcomes of different options for comparisions
        smb_annual = {}
        ice_mb_annual = {}
        smb_monthly_4 = {}
        smb_monthly_8 = {}
        smb_daily_3_9 = {}
        smb_daily_5_9 = {}
        for setting, (ti_model, clim_res, aging) in clim_res_aging_pairs:
            if ti_model == 'daily_timodel':
                mb_model_class = massbalance.DailyTIModel
                settings_filesuffix = '_daily'
                input_filesuffix = '_daily'
            elif ti_model == 'monthly_timodel':
                mb_model_class = massbalance.MonthlyTIModel
                settings_filesuffix = ''
                input_filesuffix = '_monthly'
            else:
                raise NotImplementedError(f"ti_model: {ti_model}")

            def get_fresh_mb_mod(settings_filesuffix, mb_model_class,
                                 input_filesuffix, clim_res, aging):
                return massbalance.SfcTypeTIModel(
                    gdir,
                    settings_filesuffix=settings_filesuffix,
                    mb_model_class=mb_model_class,
                    ys=2000,
                    climate_resolution=clim_res,
                    aging_frequency=aging,
                    save_spinup_mbs=True,
                    store_buckets=clim_res,
                    use_previous_mbs=True,
                    check_calib_params=False,
                    input_filesuffix=input_filesuffix,
                )
            mb_mod = get_fresh_mb_mod(settings_filesuffix, mb_model_class,
                                      input_filesuffix, clim_res, aging)

            assert inv_fl.nx == mb_mod.mb_buckets_np.shape[0]
            np.testing.assert_allclose(inv_fl.surface_h, mb_mod.spinup_heights)

            target_year_annual = 2002
            # after making this call all mbs from ys to 2002 were calculated and
            # all buckets are stored
            smb_annual[setting] = mb_mod.get_annual_mb(heights=h,
                                                       year=target_year_annual)
            assert mb_mod.mb_buckets_year == target_year_annual + 1
            # here we test getting the ice_mb and to get a previously calculated
            # value
            ice_mb_annual[setting] = mb_mod.get_annual_mb(
                heights=h, year=target_year_annual,
                climatic_mb_or_ice_mb='ice_mb')

            # test elevation feedback of mb_buckets heights for get_annual_mb
            # need a fresh mb model, because of 'buckets-memory'
            mb_mod_elev = get_fresh_mb_mod(
                settings_filesuffix, mb_model_class, input_filesuffix, clim_res,
                aging)
            smb_annual_mb_elev = mb_mod_elev.get_annual_mb(
                heights=h, year=target_year_annual,
                include_mb_model_heights=True)
            # including extra height of buckets gives the same (bucket_height=0)
            # or a more positive (less negative) smb value
            assert np.all(smb_annual_mb_elev - smb_annual[setting] >= 0.)
            assert np.any(smb_annual_mb_elev - smb_annual[setting] > 0.)

            if clim_res in ['monthly', 'daily']:
                target_year_month = target_year_annual + 1
                # test get_monthly_mb call
                smb_monthly_4[setting] = mb_mod.get_monthly_mb(
                    heights=h,
                    year=date_to_floatyear(y=target_year_month, m=4))
                assert mb_mod.mb_buckets_year == date_to_floatyear(
                    y=target_year_month, m=5)
                smb_monthly_8[setting] = mb_mod.get_monthly_mb(
                    heights=h, year=date_to_floatyear(y=target_year_month, m=8))
                assert mb_mod.mb_buckets_year == date_to_floatyear(
                    y=target_year_month, m=9)

                # test elevation feedback of mb_buckets heights for get_monthly_mb
                smb_monthly_4_mb_elev = mb_mod_elev.get_monthly_mb(
                    heights=h, year=date_to_floatyear(y=target_year_month, m=4),
                    include_mb_model_heights=True)
                # including extra height of buckets gives the same (bucket_height=0)
                # or a more positive (less negative) smb value;
                # -1e-20 floating point precision
                assert np.all(smb_monthly_4_mb_elev - smb_monthly_4[setting] >= -1e-20)
                if ti_model == 'daily_timodel':
                    # The monthly climate has no melt in this month (the
                    # monthly mean temperature is below temp_melt at all
                    # heights) and all precipitation is solid: the extra
                    # height then changes nothing. With daily data some days
                    # have melt
                    assert np.any(
                        smb_monthly_4_mb_elev - smb_monthly_4[setting] > 0)
                else:
                    assert_allclose(smb_monthly_4_mb_elev,
                                    smb_monthly_4[setting], rtol=0, atol=1e-20)

            if clim_res in ['daily']:
                target_year_day = target_year_month
                smb_daily_3_9[setting] = mb_mod.get_daily_mb(
                    heights=h,
                    year=date_to_floatyear(y=target_year_day, m=9, d=3))
                assert mb_mod.mb_buckets_year == date_to_floatyear(
                    y=target_year_day, m=9, d=4)
                smb_daily_5_9[setting] = mb_mod.get_daily_mb(
                    heights=h,
                    year=date_to_floatyear(y=target_year_day, m=9, d=5))
                assert mb_mod.mb_buckets_year == date_to_floatyear(
                    y=target_year_day, m=9, d=6)

                # test elevation feedback of mb_buckets heights for get_daily_mb
                smb_daily_3_9_mb_elev = mb_mod_elev.get_daily_mb(
                    heights=h,
                    year=date_to_floatyear(y=target_year_day, m=9, d=3),
                    include_mb_model_heights=True)
                # including extra height of buckets gives the same (bucket_height=0)
                # or a more positive (less negative) smb value
                assert np.all(smb_daily_3_9_mb_elev - smb_daily_3_9[setting] >= -1e-20)
                assert np.any(smb_daily_3_9_mb_elev - smb_daily_3_9[setting] > 0)

            mb_buckets = mb_mod.mb_buckets_stored

            # check if current bucket is the same as the stored one
            np.testing.assert_allclose(
                mb_mod.mb_buckets_np[:, :-1],  # exclude ice bucket
                mb_buckets[mb_mod.mb_buckets_year])

            # for monthly and annual climate resolution we run a longer period
            # for a more comprehensive test, daily takes a very long time
            if clim_res in ['monthly', 'annual']:
                mb_mod.get_annual_mb(heights=h,
                                     year=2019)

            for yr in mb_buckets:
                # check snow bucket is empty after aging
                should_be_empty = False
                y, m, d = floatyear_to_date(yr, return_day=True)
                if aging == 'annual' and m == 1 and d == 1:
                    should_be_empty = True
                elif aging == 'monthly' and d == 1:
                    should_be_empty = True

                if should_be_empty:
                    assert not np.any(mb_buckets[yr].values[:, 0])

                # only after the spinup years ice formation should be possible
                if yr < 2000 - 1:
                    # oldest firn layer should be empty
                    assert not np.any(mb_buckets[yr].values[:, -1])
                else:
                    if aging == 'annual':
                        # with annual aging there should be something in the
                        # oldest firn layer for our example with HEF
                        assert np.any(mb_buckets[yr].values[:, -1])

                # check that stored heights equal the provided once
                if yr < mb_mod.mb_buckets_year:
                    np.testing.assert_allclose(
                        mb_mod.mb_heights[yr], h)

            # check allocated array mb_mod._climatic_mb has correct shape
            mb_mod.get_annual_mb(heights=h,
                                 year=mb_mod.ye)
            max_used_index = mb_mod._year_to_index[max(mb_mod._year_to_index)]
            # +1 because index starts with 0
            assert max_used_index + 1 == mb_mod._climatic_mb.shape[0]

            # check the melt split by surface type
            snow_melt, firn_melt, ice_melt = mb_mod.get_annual_melt(
                year=target_year_annual)
            # melt can never be negative
            assert np.all(snow_melt >= 0)
            assert np.all(firn_melt >= 0)
            assert np.all(ice_melt >= 0)
            # for HEF there is some snow and ice melt in this year
            assert np.sum(snow_melt) > 0
            assert np.sum(ice_melt) > 0
            # firn only melts in years when the melt at a grid point eats
            # through all buckets younger than one year; this happens at some
            # point during the modelled period (e.g. summer 2003), but not
            # necessarily in the target year
            assert mb_mod.firn_melt.values.sum() > 0
            # the components sum up to solid precipitation minus climatic mb
            # (which shows that pure aging is never counted as melt)
            mb_out = mb_mod.get_annual_mb(heights=h, year=target_year_annual,
                                          add_climate=True)
            annual_mb, _, _, _, prcpsol = mb_out
            annual_mb_kg = (annual_mb * mb_mod.sec_in_year(target_year_annual)
                            * mb_mod.mbmod.ice_density) + mb_mod.mbmod.bias
            np.testing.assert_allclose(snow_melt + firn_melt + ice_melt,
                                       prcpsol - annual_mb_kg,
                                       atol=1e-6)

            if clim_res in ['monthly', 'daily']:
                # the monthly melt components sum up to the annual ones
                monthly_sums = np.zeros((3, len(h)))
                for month in np.arange(1, 13):
                    melts = mb_mod.get_monthly_melt(
                        year=date_to_floatyear(y=target_year_annual, m=month))
                    for c, melt in enumerate(melts):
                        monthly_sums[c] += melt
                np.testing.assert_allclose(monthly_sums[0], snow_melt,
                                           atol=1e-6)
                np.testing.assert_allclose(monthly_sums[1], firn_melt,
                                           atol=1e-6)
                np.testing.assert_allclose(monthly_sums[2], ice_melt,
                                           atol=1e-6)

                # aging is not counted as melt: at the highest grid point in
                # deep winter there is no melt at all, although the buckets
                # aged (and with monthly aging even snow became firn); only
                # floating point noise is allowed
                melts_jan = mb_mod.get_monthly_melt(
                    year=date_to_floatyear(y=target_year_annual, m=1))
                for melt in melts_jan:
                    np.testing.assert_allclose(melt[0], 0, atol=1e-9)

        if do_plot:
            # compare sfc tracking to mb_models without surface tracking
            mb_mod_daily = massbalance.DailyTIModel(
                gdir, settings_filesuffix='_daily', check_calib_params=False)
            mb_mod_monthly = massbalance.MonthlyTIModel(
                gdir, input_filesuffix='_monthly', check_calib_params=False)

            # plot comparing climatic mass balance
            plt.figure(figsize=(5, 7))
            plt.plot(mb_mod_daily.get_annual_mb(h, target_year_annual), h,
                     c='k',
                     label='DailyTIModel without sfc tracking')
            plt.plot(mb_mod_monthly.get_annual_mb(h, target_year_annual), h,
                     c='k', ls='--',
                     label='MonthlyTIModel without sfc tracking')
            plt.plot(smb_annual['daa'], h, c='C0',
                     label='SMB: ti_model: daily, clim: annual, aging: annual')
            plt.plot(smb_annual['dma'], h, c='C1',
                     label='SMB: ti_model: daily, clim: monthly, aging: annual')
            plt.plot(smb_annual['dda'], h, c='C3',
                     label='SMB: ti_model: daily, clim: daily, aging: annual')
            plt.plot(smb_annual['dmm'], h, c='C2',
                     label='SMB: ti_model: daily, clim: monthly, aging: monthly')
            plt.plot(smb_annual['ddm'], h, c='C4',
                     label='SMB: ti_model: daily, clim: daily, aging: monthly')
            plt.plot(smb_annual['maa'], h, c='C0', ls='--',
                     label='SMB: ti_model: monthly, clim: annual, aging: annual')
            plt.plot(smb_annual['mma'], h, c='C1', ls='--',
                     label='SMB: ti_model: monthly, clim: monthly, aging: annual')
            plt.plot(smb_annual['mmm'], h, c='C2', ls='--',
                     label='SMB: ti_model: monthly, clim: monthly, aging: monthly')
            plt.title(f"Annual climatic mb for the year {target_year_annual}")
            plt.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01))
            plt.tight_layout()
            plt.show()

            # plot looking at ice mass balance which is important for dynamics
            plt.figure(figsize=(5, 7))
            plt.plot(mb_mod_daily.get_annual_mb(h, target_year_annual), h,
                     c='k',
                     label='DailyTIModel without sfc tracking')
            plt.plot(mb_mod_monthly.get_annual_mb(h, target_year_annual), h,
                     c='k', ls='--',
                     label='MonthlyTIModel without sfc tracking')
            plt.plot(ice_mb_annual['daa'], h, c='C0',
                     label='ICE-MB: ti_model: daily, clim: annual, aging: annual')
            plt.plot(ice_mb_annual['dma'], h, c='C1',
                     label='ICE-MB: ti_model: daily, clim: monthly, aging: annual')
            plt.plot(ice_mb_annual['dda'], h, c='C3',
                     label='ICE-MB: ti_model: daily, clim: daily, aging: annual')
            plt.plot(ice_mb_annual['dmm'], h, c='C2',
                     label='ICE-MB: ti_model: daily, clim: monthly, aging: monthly')
            plt.plot(ice_mb_annual['ddm'], h, c='C4',
                     label='ICE-MB: ti_model: daily, clim: daily, aging: monthly')
            plt.plot(ice_mb_annual['maa'], h, c='C0', ls='--',
                     label='ICE-MB: ti_model: monthly, clim: annual, aging: annual')
            plt.plot(ice_mb_annual['mma'], h, c='C1', ls='--',
                     label='ICE-MB: ti_model: monthly, clim: monthly, aging: annual')
            plt.plot(ice_mb_annual['mmm'], h, c='C2', ls='--',
                     label='ICE-MB: ti_model: monthly, clim: monthly, aging: monthly')
            plt.title(f"Annual Ice MB for the year {target_year_annual}")
            plt.legend(loc='lower center', bbox_to_anchor=(0.5, 1.04))
            plt.tight_layout()
            plt.show()

            # looking at monthly profiles, 2019.04
            plt.figure(figsize=(5, 7))
            plt.plot(mb_mod_daily.get_monthly_mb(
                h, date_to_floatyear(y=target_year_month, m=4)),
                     h, c='k', label='DailyTIModel without sfc tracking')
            plt.plot(mb_mod_monthly.get_monthly_mb(
                h, date_to_floatyear(y=target_year_month, m=4)),
                     h, c='k', ls='--',
                     label='MonthlyTIModel without sfc tracking')
            plt.plot(smb_monthly_4['dma'], h, c='C0',
                     label='SMB: ti_model: daily, clim: monthly, aging: annual')
            plt.plot(smb_monthly_4['dda'], h, c='C2',
                     label='SMB: ti_model: daily, clim: daily, aging: annual')
            plt.plot(smb_monthly_4['dmm'], h, c='C1',
                     label='SMB: ti_model: daily, clim: monthly, aging: monthly')
            plt.plot(smb_monthly_4['ddm'], h, c='C3',
                     label='SMB: ti_model: daily, clim: daily, aging: monthly')
            plt.plot(smb_monthly_4['mma'], h, c='C0', ls='--',
                     label='SMB: ti_model: monthly, clim: monthly, aging: annual')
            plt.plot(smb_monthly_4['mmm'], h, c='C1', ls='--',
                     label='SMB: ti_model: monthly, clim: monthly, aging: monthly')
            plt.title(f'Monthly Profiles for April {target_year_month}')
            plt.legend(loc='lower center', bbox_to_anchor=(0.5, 1.04))
            plt.tight_layout()
            plt.show()

            # looking at monthly profiles, 2019.08
            plt.figure(figsize=(5, 7))
            plt.plot(mb_mod_daily.get_monthly_mb(
                h, date_to_floatyear(y=target_year_month, m=8)),
                     h, c='k', label='DailyTIModel without sfc tracking')
            plt.plot(mb_mod_monthly.get_monthly_mb(
                h, date_to_floatyear(y=target_year_month, m=8)),
                     h, c='k', ls='--',
                     label='MonthlyTIModel without sfc tracking')
            plt.plot(smb_monthly_8['dma'], h, c='C0',
                     label='SMB: ti_model: daily, clim: monthly, aging: annual')
            plt.plot(smb_monthly_8['dda'], h, c='C2',
                     label='SMB: ti_model: daily, clim: daily, aging: annual')
            plt.plot(smb_monthly_8['dmm'], h, c='C1',
                     label='SMB: ti_model: daily, clim: monthly, aging: monthly')
            plt.plot(smb_monthly_8['ddm'], h, c='C3',
                     label='SMB: ti_model: daily, clim: daily, aging: monthly')
            plt.plot(smb_monthly_8['mma'], h, c='C0', ls='--',
                     label='SMB: ti_model: monthly, clim: monthly, aging: annual')
            plt.plot(smb_monthly_8['mmm'], h, c='C1', ls='--',
                     label='SMB: ti_model: monthly, clim: monthly, aging: monthly')
            plt.title(f'Monthly Profiles for August {target_year_month}')
            plt.legend(loc='lower center', bbox_to_anchor=(0.5, 1.04))
            plt.tight_layout()
            plt.show()

            # looking at daily profiles
            plt.figure(figsize=(5, 7))
            plt.plot(mb_mod_daily.get_daily_mb(
                h, date_to_floatyear(y=target_year_day, m=9, d=3)),
                h, c='k', label='DailyTIModel without sfc tracking')
            plt.plot(smb_daily_3_9['dda'], h, c='C0',
                     label='SMB: ti_model: daily, clim: daily, aging: annual')
            plt.plot(smb_daily_3_9['ddm'], h, c='C2',
                     label='SMB: ti_model: daily, clim: daily, aging: monthly')
            plt.title(f'Daily Profiles for 03.09.{target_year_day}')
            plt.legend(loc='lower center', bbox_to_anchor=(0.5, 1.04))
            plt.tight_layout()
            plt.show()

            # looking at daily profiles
            plt.figure(figsize=(5, 7))
            plt.plot(mb_mod_daily.get_daily_mb(
                h, date_to_floatyear(y=target_year_day, m=9, d=5)),
                h, c='k', label='DailyTIModel without sfc tracking')
            plt.plot(smb_daily_5_9['dda'], h, c='C0',
                     label='SMB: ti_model: daily, clim: daily, aging: annual')
            plt.plot(smb_daily_5_9['ddm'], h, c='C2',
                     label='SMB: ti_model: daily, clim: daily, aging: monthly')
            plt.title(f'Daily Profiles for 05.09.{target_year_day}')
            plt.legend(loc='lower center', bbox_to_anchor=(0.5, 1.04))
            plt.tight_layout()
            plt.show()

        # test check of available climate data
        with pytest.raises(ValueError,
                           match='Climate data for spinup not available. *'):
            massbalance.SfcTypeTIModel(gdir, settings_filesuffix='_daily',
                                       mb_model_class=massbalance.DailyTIModel,
                                       ys=1800, check_calib_params=False,)

        mb_mod = massbalance.SfcTypeTIModel(
            gdir,
            settings_filesuffix="_daily",
            mb_model_class=massbalance.DailyTIModel,
            ys=2000,
            use_previous_mbs=False,
            check_calib_params=False,
        )
        mb_mod.get_annual_mb(heights=h, year=2000)
        # calling the same year a second time with use_previous_mbs=False
        # should raise
        with pytest.raises(
            InvalidWorkflowError, match="The current buckets are valid for"
        ):
            mb_mod.get_annual_mb(heights=h, year=2000)

        # Look at different options of defining the melt_f per bucket
        mb_mod = massbalance.SfcTypeTIModel(
            gdir, settings_filesuffix='_daily',
            mb_model_class=massbalance.DailyTIModel, check_calib_params=False,
            climate_resolution='monthly', aging_frequency='monthly',
            melt_f_change="neg_exp", melt_f_ratio=0.5)
        melt_f_exp = np.asarray(list(mb_mod.melt_f_buckets.values()))
        # check ratio
        np.testing.assert_allclose(melt_f_exp[0] / melt_f_exp[-1], 0.5, atol=1e-3)

        mb_mod = massbalance.SfcTypeTIModel(
            gdir, settings_filesuffix='_daily',
            mb_model_class=massbalance.DailyTIModel, check_calib_params=False,
            climate_resolution='monthly', aging_frequency='monthly',
            melt_f_change="neg_exp", melt_f_ratio=0.5, tau_e=0.5)
        melt_f_exp_05 = np.asarray(list(mb_mod.melt_f_buckets.values()))
        # check ratio
        np.testing.assert_allclose(melt_f_exp_05[0] / melt_f_exp_05[-1], 0.5,
                                   atol=1e-3)

        mb_mod = massbalance.SfcTypeTIModel(
            gdir, settings_filesuffix='_daily', ys=2000,
            mb_model_class=massbalance.DailyTIModel, check_calib_params=False,
            climate_resolution='monthly', aging_frequency='monthly',
            melt_f_change="linear", melt_f_ratio=0.5)
        melt_f_linear = np.asarray(list(mb_mod.melt_f_buckets.values()))
        np.testing.assert_allclose(melt_f_linear[0] / melt_f_linear[-1], 0.5)

        np.testing.assert_allclose(melt_f_linear[0], melt_f_exp[0])
        np.testing.assert_allclose(melt_f_exp[0], melt_f_exp_05[0])
        np.testing.assert_allclose(melt_f_linear[-1], melt_f_exp[-1], atol=2e-2)
        np.testing.assert_allclose(melt_f_exp[-1], melt_f_exp_05[-1], atol=2e-2)
        np.testing.assert_allclose(melt_f_linear[-1], gdir.settings['melt_f'])
        # the exponential decay is not perfectly between 0 and 1
        np.testing.assert_allclose(melt_f_exp[-1], gdir.settings['melt_f'],
                                   atol=2e-2)
        np.testing.assert_allclose(melt_f_exp_05[-1], gdir.settings['melt_f'],
                                   atol=1e-4)

        if do_plot:
            plt.plot(melt_f_exp, label='melt_f_change = neg_exp, tau_e = 1')
            plt.plot(melt_f_exp_05, label='melt_f_change = neg_exp, tau_e = 0.5')
            plt.plot(melt_f_linear, label='melt_f_change = linear')

            plt.legend()
            plt.show()

        # test changing melt_f also adapts melt_f_buckets and resets buckets
        mb_mod.get_annual_mb(h, 2005)
        # bucket year is always one timestep ahead of the last calculated mb
        assert mb_mod.mb_buckets_year == 2006
        mb_buckets_2006 = mb_mod.mb_buckets.copy()
        mb_mod.melt_f = 5
        melt_f_linear_5 = np.asarray(list(mb_mod.melt_f_buckets.values()))
        np.testing.assert_allclose(melt_f_linear_5[0] / melt_f_linear_5[-1], 0.5)
        assert melt_f_linear_5[-1] == 5
        # should be reset to the ys
        assert mb_mod.mb_buckets_year == 2000

        # test starting from user provided spinup buckets
        mb_mod = massbalance.SfcTypeTIModel(
            gdir, settings_filesuffix='_daily',
            mb_model_class=massbalance.DailyTIModel, check_calib_params=False,
            climate_resolution='monthly', aging_frequency='monthly',
            ys=2000, spinup_buckets=mb_buckets_2006)
        np.testing.assert_allclose(mb_mod.mb_buckets, mb_buckets_2006)
        # after running it should be differnt
        mb_mod.get_annual_mb(h, 2001)
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(mb_mod.mb_buckets, mb_buckets_2006)
        # but after setting a mb parameter it should be reset
        mb_mod.prcp_fac = 1
        np.testing.assert_allclose(mb_mod.mb_buckets, mb_buckets_2006)

        # test fixed_geometry_mass_balance
        s = massbalance.fixed_geometry_mass_balance(
            gdir, mb_model_class=massbalance.SfcTypeTIModel)
        assert s.index[0] == 1808
        assert s.index[-1] == 2002

    @pytest.mark.usefixtures('hef_daily_data')
    def test_sfc_type_climate_steps_in_blocks(self, hef_gdir):
        """The climate steps between two aging dates are computed at once:
        the results are the same as with one step after the other."""
        gdir = hef_gdir
        h = gdir.read_store('inversion_flowlines')[-1].surface_h

        StepByStep = SfcTypeStepByStep

        def run(cls, local_factors=False, ys=1999, **kwargs):
            mb = cls(gdir, ys=ys, check_calib_params=False, **kwargs)
            if local_factors:
                # the factors of the grid points (taken from the flowline
                # otherwise)
                x = np.linspace(0, 1, len(h))
                mb.local_prcp_factors = 0.8 + 0.5 * x
                mb.local_melt_f_factors = 1.1 - 0.6 * x
                mb.reset_state()
            # several years at once, then one year with other heights
            out = [mb.get_annual_mb(h, ys + 1),
                   mb.get_annual_mb(h + 20, ys + 2)]
            if mb.climate_resolution != 'annual':
                out += [mb.get_monthly_mb(h, date_to_floatyear(ys + 3, m))
                        for m in [1, 2]]
            if mb.climate_resolution == 'daily':
                out += [mb.get_daily_mb(h, date_to_floatyear(ys + 3, 3, d))
                        for d in [1, 2]]
            if mb.climate_resolution != 'annual':
                # from the middle of a month over several months
                out += [mb.get_monthly_mb(h, date_to_floatyear(ys + 3, 6))]
            return mb, out

        def compare(mb, mb_ref, out, out_ref):
            assert mb.mb_buckets_year == mb_ref.mb_buckets_year
            assert mb._year_to_index == mb_ref._year_to_index
            assert list(mb._year_to_index) == list(mb_ref._year_to_index)
            n = mb_ref._current_index
            assert mb._current_index == n
            assert n > 0
            # all in kg m-2 per climate step
            for name in ['_climatic_mb', '_ice_mb', '_snow_melt',
                         '_firn_melt', '_ice_melt']:
                ref = getattr(mb_ref, name)[:n]
                if name != '_firn_melt':
                    # (no firn with only a snow bucket)
                    assert np.abs(ref).max() > 1
                assert_allclose(getattr(mb, name)[:n], ref, rtol=0,
                                atol=1e-9, err_msg=name)
            assert np.all(mb._snow_melt[:n] >= 0)
            assert np.all(mb._firn_melt[:n] >= 0)
            assert np.all(mb._ice_melt[:n] >= 0)
            assert_allclose(mb._mb_heights[:n], mb_ref._mb_heights[:n])
            assert mb.mb_buckets_np.min() >= 0
            assert_allclose(mb.mb_buckets_np, mb_ref.mb_buckets_np, rtol=0,
                            atol=1e-9)
            for o, o_ref in zip(out, out_ref):
                assert_allclose(o, o_ref, rtol=1e-9, atol=1e-18)
            if mb_ref.store_buckets:
                assert (list(mb.mb_buckets_stored) ==
                        list(mb_ref.mb_buckets_stored))
                assert len(mb_ref.mb_buckets_stored) > 0
                for k, df_ref in mb_ref.mb_buckets_stored.items():
                    assert_allclose(mb.mb_buckets_stored[k].values,
                                    df_ref.values, rtol=0, atol=1e-9)
            if mb_ref.store_snowline:
                assert len(mb_ref.snowline) > 0
                np.testing.assert_array_equal(mb.snowline_year,
                                              mb_ref.snowline_year)
                # (interpolated between two grid points: round-off)
                assert_allclose(mb.snowline, mb_ref.snowline,
                                rtol=0, atol=1e-8)
                assert mb.snowline_inf_values == mb_ref.snowline_inf_values

        daily = dict(settings_filesuffix='_daily',
                     mb_model_class=massbalance.DailyTIModel,
                     climate_resolution='daily')
        bucket_dates = [date_to_floatyear(1998, 7, 14),
                        date_to_floatyear(2000, 2, 1),
                        date_to_floatyear(2002, 4, 20)]
        snowline_dates = [date_to_floatyear(1997, 9, 1),
                          date_to_floatyear(2000, 8, 17),
                          date_to_floatyear(2002, 5, 31),
                          # never reached
                          date_to_floatyear(2010, 8, 17)]
        cases = [
            # daily climate
            dict(aging_frequency='monthly', store_snowline=True,
                 store_buckets='monthly', **daily),
            dict(aging_frequency='annual', store_snowline=True,
                 melt_f_change='linear', **daily),
            dict(aging_frequency='monthly', store_buckets_dates=bucket_dates,
                 store_snowline_dates=snowline_dates, **daily),
            dict(aging_frequency='monthly', local_factors=True,
                 save_spinup_mbs=False, **daily),
            dict(aging_frequency='monthly', store_buckets='daily',
                 spinup_years=2, **daily),
            # only a snow bucket, and without surface type distinction
            dict(aging_frequency='annual', spinup_years=1,
                 store_snowline=True, **daily),
            dict(aging_frequency='annual', melt_f_ratio=1, **daily),
            # monthly climate (monthly aging: one step per block)
            dict(aging_frequency='monthly', store_snowline=True,
                 store_buckets='monthly', local_factors=True),
            dict(aging_frequency='annual', store_snowline=True,
                 store_buckets='annual'),
            dict(aging_frequency='annual', local_factors=True,
                 store_buckets_dates=[date_to_floatyear(2000, 5)],
                 store_snowline_dates=[date_to_floatyear(2000, 9),
                                       date_to_floatyear(2001, 1)]),
            # monthly climate of the daily model: read step by step
            dict(settings_filesuffix='_daily',
                 mb_model_class=massbalance.DailyTIModel,
                 climate_resolution='monthly', aging_frequency='annual',
                 store_snowline=True),
            # annual climate: one step after the other as before
            dict(climate_resolution='annual', aging_frequency='annual',
                 store_buckets='annual'),
            # a repeated climate: the spinup before the first year of the
            # climate file uses its last years
            dict(aging_frequency='annual', repeat=True, ys=1802,
                 store_snowline=True),
            dict(aging_frequency='monthly', repeat=True, ys=1904, **daily),
            # years of 365 days
            dict(aging_frequency='monthly', use_leap_years=False,
                 store_snowline=True, **daily),
            dict(aging_frequency='annual', use_leap_years=False),
            # the spinup on given heights, and without a spinup: with given
            # buckets
            dict(aging_frequency='monthly', hbins=h - 30.,
                 store_snowline=True, **daily),
            dict(aging_frequency='monthly', store_buckets='monthly',
                 spinup_buckets=massbalance.SfcTypeTIModel(
                     gdir, ys=1999, check_calib_params=False,
                     **daily).mb_buckets_np[:, :-1] * 0.7, **daily),
        ]
        for kwargs in cases:
            mb, out = run(massbalance.SfcTypeTIModel, **kwargs)
            mb_ref, out_ref = run(StepByStep, **kwargs)
            compare(mb, mb_ref, out, out_ref)

            # the same again after a reset
            mb.reset_state()
            mb.get_annual_mb(h, kwargs.get('ys', 1999) + 1)
            n = mb._current_index
            assert_allclose(mb._climatic_mb[:n], mb_ref._climatic_mb[:n],
                            rtol=0, atol=1e-9)

        # the snowlines of given dates are the ones of these dates
        kwargs = dict(aging_frequency='monthly', **daily)
        mb_all, _ = run(massbalance.SfcTypeTIModel, store_snowline=True,
                        **kwargs)
        mb, _ = run(massbalance.SfcTypeTIModel,
                    store_snowline_dates=snowline_dates, **kwargs)
        assert mb.store_snowline
        np.testing.assert_array_equal(mb.snowline_year, snowline_dates[:-1])
        assert len(mb_all.snowline) > 1500
        all_dates = list(mb_all.snowline_year)
        np.testing.assert_array_equal(
            mb.snowline,
            [mb_all.snowline[all_dates.index(d)] for d in snowline_dates[:-1]])
        # there is a snowline in summer
        assert np.isfinite(mb.snowline[1])
        # and the snow cover is only computed for these dates
        nr_dates = []
        append_snowlines = mb._append_snowlines

        def count_dates(heights, snow_covered, dates, **kwargs):
            assert snow_covered.shape == (len(h), len(dates))
            nr_dates.append(len(dates))
            append_snowlines(heights, snow_covered, dates, **kwargs)

        mb._append_snowlines = count_dates
        snowline = mb.snowline
        mb.reset_state()
        # (the one of the spinup)
        assert len(mb.snowline) == 1
        mb.get_monthly_mb(h, date_to_floatyear(2002, 6))
        np.testing.assert_array_equal(mb.snowline, snowline)
        assert nr_dates == [1, 1, 1]

        # the snowline is the lowest height with snow, in whatever order
        # the heights are given
        hbins = np.linspace(h.max(), h.min(), 40)
        order = np.random.RandomState(0).permutation(len(hbins))
        for cls in [massbalance.SfcTypeTIModel, StepByStep]:
            snowlines = []
            for hb in [hbins, hbins[::-1], hbins[order]]:
                mb = cls(gdir, hbins=hb, ys=1999, store_snowline=True,
                         check_calib_params=False)
                mb.get_annual_mb(hb, 2001)
                snowlines.append(mb.snowline)
            assert np.isfinite(snowlines[0]).sum() > 20
            assert len(np.unique(snowlines[0])) > 5
            np.testing.assert_array_equal(snowlines[1], snowlines[0])
            np.testing.assert_array_equal(snowlines[2], snowlines[0])

        # the heights have to be the ones of the grid points
        with pytest.raises(InvalidParamsError, match='Number of heights'):
            mb.get_annual_mb(h[:-1], 2003)

        # the melt factor of snow can not be zero
        with pytest.raises(InvalidParamsError, match='melt_f_ratio'):
            massbalance.SfcTypeTIModel(gdir, melt_f_ratio=0,
                                       check_calib_params=False)

        for cls in [massbalance.SfcTypeTIModel, StepByStep]:
            # The same errors as with single steps. Years after the climate
            # period
            mb = cls(gdir, ys=2000, check_calib_params=False,
                     aging_frequency='annual')
            mb.get_annual_mb(h, 2001)
            with pytest.raises(ValueError, match='out of the valid time'):
                mb.get_annual_mb(h, 2003)
            if cls is massbalance.SfcTypeTIModel:
                # with the blocks, a call which fails changes nothing
                assert mb.mb_buckets_year == 2002
            # A repeated daily climate, where the days of the mapped years
            # are not the ones of the years asked for (the leap day): the
            # climate of all steps can not be read at once, and the single
            # steps do not find the day
            with pytest.raises(IndexError):
                cls(gdir, ys=1901, check_calib_params=False, repeat=True,
                    aging_frequency='monthly', **daily)

    def test_sfc_type_snowline_snow_buckets(self, hef_gdir):
        """The snowline is the lowest height with snow, and snow is what is
        in the snow buckets: younger than 12 months with monthly aging, of
        the current year with annual aging."""
        gdir = hef_gdir
        h = gdir.read_store('inversion_flowlines')[-1].surface_h

        # the start month of the snowline is gone
        with pytest.raises(InvalidParamsError,
                           match='store_snowline_start_month'):
            massbalance.SfcTypeTIModel(gdir, check_calib_params=False,
                                       store_snowline=True,
                                       store_snowline_start_month='Oct')
        # but a state file of a model which had it can still be read
        mb = massbalance.SfcTypeTIModel(gdir, ys=1995, store_snowline=True,
                                        check_calib_params=False)
        mb.get_annual_mb(h, 1996)
        ds = mb._to_dataset()
        assert 'store_snowline_start_month' not in ds.attrs
        ds.attrs['store_snowline_start_month'] = 'Oct'
        ds.to_netcdf(gdir.get_filepath('mb_model_state',
                                       filesuffix='_start_month'))
        mb_loaded = massbalance.SfcTypeTIModel.load_from_file(
            gdir, filesuffix='_start_month')
        assert mb_loaded.store_snowline
        mb.get_annual_mb(h, 1998)
        mb_loaded.get_annual_mb(h, 1998)
        n = len(mb_loaded.snowline)
        assert n > 12
        np.testing.assert_array_equal(mb_loaded.snowline, mb.snowline[-n:])

        for aging, nr_snow in [('monthly', 12), ('annual', 1)]:
            for cls in [massbalance.SfcTypeTIModel, SfcTypeStepByStep]:
                mb = cls(gdir, ys=1990, check_calib_params=False,
                         aging_frequency=aging, store_snowline=True,
                         snowline_interpolation=False,
                         store_buckets='monthly')
                mb.get_annual_mb(h, 2001)
                assert mb._nr_snow_buckets == nr_snow
                assert len(mb.snowline) > 200
                # the stored buckets and snowlines have the same dates
                np.testing.assert_array_equal(mb.snowline_year,
                                              list(mb.mb_buckets_stored))
                expected = []
                firn_below = 0
                for buckets in mb.mb_buckets_stored.values():
                    buckets = buckets.values
                    has_snow = buckets[:, :nr_snow].sum(axis=1) > 0
                    expected.append(-np.inf if has_snow.all() else
                                    h[has_snow].min() if has_snow.any() else
                                    np.inf)
                    # firn only (older than the snow buckets) is no snow
                    has_firn = buckets[:, nr_snow:].sum(axis=1) > 0
                    firn_below += np.any(h[has_firn & ~has_snow] <
                                         expected[-1])
                np.testing.assert_array_equal(mb.snowline, expected)
                # snow everywhere, and a snowline on the glacier
                assert np.sum(np.isneginf(expected)) > 20
                assert len(np.unique(expected)) > 10
                assert firn_below > 5
                if aging == 'annual':
                    # no snow on the first of January
                    _, months = floatyear_to_date(mb.snowline_year)
                    assert np.all(np.isposinf(mb.snowline[months == 1]))

    @pytest.mark.usefixtures('hef_daily_data')
    def test_sfc_type_snowline_interpolation(self, hef_gdir):
        """The interpolated snowline is between the lowest grid point with
        snow and the next one below, the same with blocks and single steps,
        and closer to the snowline of a model on a fine grid."""
        gdir = hef_gdir
        h = gdir.read_store('inversion_flowlines')[-1].surface_h
        assert np.all(np.diff(h) < 0)
        daily = dict(settings_filesuffix='_daily',
                     mb_model_class=massbalance.DailyTIModel,
                     climate_resolution='daily')
        kwargs = dict(ys=1996, check_calib_params=False)

        def run(cls=massbalance.SfcTypeTIModel, heights=h, ye=2001, **kw):
            mb = cls(gdir, hbins=heights, **kwargs, **kw)
            # several years at once, and month by month
            mb.get_annual_mb(heights, ye - 1)
            for m in range(1, 13):
                mb.get_monthly_mb(heights, date_to_floatyear(ye, m))
            return mb

        def on_glacier(snowline, year):
            # dates with a snowline on the glacier, after the spinup (the
            # snowlines of the spinup have other heights for the fine grid)
            return np.isfinite(snowline) & (np.asarray(year) > kwargs['ys'])

        for clim, aging in [(daily, 'monthly'), (daily, 'annual'),
                            ({}, 'monthly'), ({}, 'annual')]:
            kw = dict(aging_frequency=aging, store_snowline=True, **clim)
            mb_grid = run(snowline_interpolation=False, **kw)
            # (the default)
            mb = run(**kw)
            mb_ref = run(SfcTypeStepByStep, **kw)
            assert not mb_grid.snowline_interpolation
            assert mb.snowline_interpolation

            # blocks and single steps
            np.testing.assert_array_equal(mb.snowline_year,
                                          mb_ref.snowline_year)
            np.testing.assert_array_equal(np.isfinite(mb.snowline),
                                          np.isfinite(mb_ref.snowline))
            ok = np.isfinite(mb.snowline)
            assert ok.sum() > 20
            assert_allclose(mb.snowline[ok], mb_ref.snowline[ok],
                            rtol=0, atol=1e-8)
            assert mb.snowline_inf_values == mb_ref.snowline_inf_values
            assert_allclose(mb._snowline_excess, mb_ref._snowline_excess,
                            rtol=0, atol=1e-9)
            # the mass balance does not know about it
            n = mb._current_index
            np.testing.assert_array_equal(mb._climatic_mb[:n],
                                          mb_grid._climatic_mb[:n])

            # the same dates, and the same dates without a snowline on the
            # glacier, as without the interpolation
            np.testing.assert_array_equal(mb.snowline_year,
                                          mb_grid.snowline_year)
            grid = mb_grid.snowline
            np.testing.assert_array_equal(mb.snowline[~ok], grid[~ok])
            # between the lowest grid point with snow and the next one
            # below (the lowest grid point has no one below)
            i_grid = np.searchsorted(-h, -grid[ok])
            np.testing.assert_array_equal(h[i_grid], grid[ok])
            below = h[np.minimum(i_grid + 1, len(h) - 1)]
            assert np.all(mb.snowline[ok] <= grid[ok])
            assert np.all(mb.snowline[ok] >= below)
            between = (mb.snowline[ok] < grid[ok]) & (mb.snowline[ok] > below)
            assert between.mean() > 0.5

            # only some dates: the same values
            dates = mb.snowline_year[ok][::7]
            mb_dates = run(store_snowline_dates=dates, **kw)
            np.testing.assert_array_equal(mb_dates.snowline_year, dates)
            assert_allclose(mb_dates.snowline, mb.snowline[ok][::7],
                            rtol=0, atol=1e-8)

            # heights in another order
            mb_up = run(heights=h[::-1], **kw)
            assert_allclose(mb_up.snowline[ok], mb.snowline[ok],
                            rtol=0, atol=1e-8)

            # a model on a fine grid as the truth: the interpolated
            # snowline is closer, and has no mean error of half a grid step
            h_fine = np.arange(h.max(), h.min() - 2, -2.)
            mb_fine = run(heights=h_fine, snowline_interpolation=False,
                          **kw)
            use = on_glacier(mb_fine.snowline, mb_fine.snowline_year) & ok
            assert use.sum() > 20
            err_grid = grid[use] - mb_fine.snowline[use]
            err = mb.snowline[use] - mb_fine.snowline[use]
            # (the fine grid itself is 1 m too high on average)
            assert np.mean(err_grid) > 4
            assert np.abs(np.mean(err)) < 2
            # with monthly climate there are few dates
            factor = 2 if clim else 1.2
            assert (np.sqrt(np.mean(err**2)) <
                    np.sqrt(np.mean(err_grid**2)) / factor)

            # the state file: go on after a load with the same snowlines
            mb_half = massbalance.SfcTypeTIModel(
                gdir, hbins=h, **kwargs, **kw)
            stop = date_to_floatyear(1999, 8)
            mb_half.get_monthly_mb(h, stop)
            # the snowline is on the glacier when the model is saved: grid
            # points with snow, and snow free ones with an excess
            assert mb_half.snowline_year[-1] == date_to_floatyear(1999, 9)
            assert np.isfinite(mb_half.snowline[-1])
            assert h.min() < mb_half.snowline[-1] < h.max()
            excess = mb_half._snowline_excess.copy()
            has_snow = np.any(
                mb_half.mb_buckets_np[:, :mb_half._nr_snow_buckets] > 0,
                axis=1)
            assert 5 < has_snow.sum() < len(h) - 5
            assert np.all(excess[has_snow] == 0)
            # (zero where the snow just turned into firn by the aging)
            assert np.sum(excess[~has_snow] > 0) > 5
            mb_half.save_to_file(filesuffix='_test_interp')
            mb_loaded = massbalance.SfcTypeTIModel.load_from_file(
                gdir, filesuffix='_test_interp')
            assert mb_loaded.snowline_interpolation
            np.testing.assert_array_equal(mb_loaded._snowline_excess, excess)
            # also after a reset of the loaded model
            mb_loaded.get_monthly_mb(h, date_to_floatyear(1999, 10))
            assert np.any(mb_loaded._snowline_excess != excess)
            mb_loaded.reset_state()
            np.testing.assert_array_equal(mb_loaded._snowline_excess, excess)
            mb_loaded.get_annual_mb(h, 2000)
            assert len(mb_loaded.snowline) > 10
            after = np.isin(mb.snowline_year, mb_loaded.snowline_year)
            np.testing.assert_array_equal(mb.snowline_year[after],
                                          mb_loaded.snowline_year)
            assert_allclose(mb_loaded.snowline, mb.snowline[after],
                            rtol=0, atol=1e-8)

            # a reset starts the excess again
            mb.reset_state()
            assert (mb._snowline_excess is None or
                    not np.shares_memory(mb._snowline_excess,
                                         mb_ref._snowline_excess))
            mb.get_annual_mb(h, 2000)
            n = len(mb.snowline)
            assert_allclose(mb.snowline, mb_ref.snowline[:n],
                            rtol=0, atol=1e-8)

    @pytest.mark.parametrize('ys', [1995, None])
    def test_sfc_type_reset_state_snowline(self, hef_gdir, ys):
        """A reset (e.g. new parameters) also empties the stored snowlines:
        they are computed again, with the new parameters."""
        gdir = hef_gdir
        h = gdir.read_store('inversion_flowlines')[-1].surface_h
        kwargs = dict(ys=ys, store_snowline=True, check_calib_params=False)

        mb = massbalance.SfcTypeTIModel(gdir, **kwargs)
        mb.get_annual_mb(h, 1996)
        snowline = mb.snowline
        snowline_year = mb.snowline_year
        assert len(snowline) > 24
        assert np.isfinite(snowline).sum() > 5

        # other parameters, with a reset. The glacier is not snow free or
        # snow covered at all dates afterwards
        melt_f = mb.melt_f * 1.5
        mb.melt_f = melt_f
        if ys is not None:
            # the spinup is done again
            assert len(mb.snowline) == 12 * mb.spinup_years
        mb.get_annual_mb(h, 1996)
        np.testing.assert_array_equal(mb.snowline_year, snowline_year)
        assert np.sum(mb.snowline != snowline) > 5

        # the same as a new model with these parameters
        mb_new = massbalance.SfcTypeTIModel(gdir, melt_f=melt_f, **kwargs)
        mb_new.get_annual_mb(h, 1996)
        np.testing.assert_array_equal(mb.snowline_year, mb_new.snowline_year)
        np.testing.assert_array_equal(mb.snowline, mb_new.snowline)
        assert mb.snowline_inf_values == mb_new.snowline_inf_values

        # a reset without a change gives the snowlines again, once
        mb.reset_state()
        mb.get_annual_mb(h, 1996)
        np.testing.assert_array_equal(mb.snowline_year, mb_new.snowline_year)
        np.testing.assert_array_equal(mb.snowline, mb_new.snowline)

    @pytest.mark.usefixtures('hef_daily_data')
    def test_sfc_type_climate_steps_in_blocks_dynamics(self, hef_gdir):
        """Dynamic runs, where the surface heights change with each mass
        balance call: the same with the climate steps computed in blocks as
        with one step after the other."""
        gdir = hef_gdir
        init_present_time_glacier(gdir)
        gdir.settings['store_model_geometry'] = True
        assert len(gdir.read_store('model_flowlines')) > 1

        # Each mass balance call of the runs is checked against the single
        # steps (see SfcTypeChecked), with the same heights. The outputs of
        # two runs are not compared: round-off in the mass balance can
        # decide if a grid point at the terminus has ice or not, and the
        # area and what depends on it then differ by one grid point
        daily = dict(mb_model_class=massbalance.DailyTIModel,
                     climate_resolution='daily')
        hydro = dict(run_task=run_from_climate_data,
                     store_monthly_hydro=True)
        cases = [
            # (task, keywords of the mass balance model, of the task, number
            # of mass balance calls per flowline and year at least)
            (tasks.run_from_climate_data, daily,
             dict(mb_elev_feedback='annual'), 1),
            (tasks.run_from_climate_data, daily,
             dict(mb_elev_feedback='monthly'), 12),
            (tasks.run_from_climate_data,
             dict(aging_frequency='annual', **daily),
             dict(mb_elev_feedback='annual',
                  include_mb_model_heights=False), 1),
            (tasks.run_with_hydro, daily, hydro, 12),
            # monthly climate
            (tasks.run_from_climate_data, dict(aging_frequency='annual'),
             dict(mb_elev_feedback='monthly'), 12),
            (tasks.run_with_hydro, {}, hydro, 12),
        ]
        ys, ye = 1990, 1994
        n_fls = len(gdir.read_store('model_flowlines'))
        for i, (task, mb_kwargs, task_kwargs, n_calls) in enumerate(cases):
            sfx = '_daily' if 'mb_model_class' in mb_kwargs else ''
            SfcTypeChecked.nr_checked = 0
            SfcTypeChecked.max_mb = 0
            task(gdir, settings_filesuffix=sfx,
                 mb_model_class=partial(SfcTypeChecked,
                                        check_calib_params=False,
                                        **mb_kwargs),
                 ys=ys, ye=ye, output_filesuffix=f'_checked_{i}',
                 **task_kwargs)
            assert SfcTypeChecked.nr_checked >= n_calls * n_fls * (ye - ys)
            # there is a mass balance to compare (m of ice per second)
            assert SfcTypeChecked.max_mb > 1e-8

            # the glacier changes
            fp = gdir.get_filepath('model_diagnostics',
                                   filesuffix=f'_checked_{i}')
            with xr.open_dataset(fp) as ds:
                volume = ds.volume_m3.values
            assert np.abs(volume[-1] - volume[0]) > 1e-3 * volume[0]

    @pytest.mark.usefixtures('hef_daily_data')
    def test_sfc_type_climate_steps_in_blocks_wrappers(self, hef_gdir):
        """The surface type model within the other mass balance models and
        loaded from a file: the same with the climate steps computed in
        blocks as with one step after the other."""
        gdir = hef_gdir
        init_present_time_glacier(gdir)
        fls = gdir.read_store('model_flowlines')
        h = fls[-1].surface_h
        daily = dict(settings_filesuffix='_daily',
                     mb_model_class=massbalance.DailyTIModel,
                     climate_resolution='daily')
        kw = dict(ys=1992, check_calib_params=False)
        classes = [massbalance.SfcTypeTIModel, SfcTypeStepByStep]

        def compare(out):
            # the mass balance in m of ice per second
            out, ref = np.asarray(out[0]), np.asarray(out[1])
            assert np.abs(ref).max() > 1e-8
            assert_allclose(out, ref, rtol=1e-9, atol=1e-18)

        for clim in [daily, {}]:
            # ConstantMassBalance: the buckets on height bins, the mean of
            # some years
            out = []
            for cls in classes:
                mb = massbalance.ConstantMassBalance(
                    gdir, mb_model_class=partial(cls, **clim), y0=1996,
                    halfsize=2, use_previous_mbs=True, **kw)
                assert type(mb.mbmod) is cls
                assert len(mb.mbmod.buckets_grid_point_label) == len(mb.hbins)
                out.append([mb.get_annual_mb(h)] +
                           [mb.get_monthly_mb(h, year=date_to_floatyear(0, m))
                            for m in [2, 7, 12]])
            compare(out)

            # RandomMassBalance: years in a random order
            out = []
            for cls in classes:
                mb = massbalance.RandomMassBalance(
                    gdir, mb_model_class=partial(cls, **clim), y0=1996,
                    halfsize=3, seed=1, hbins=h, use_previous_mbs=True, **kw)
                assert type(mb.mbmod) is cls
                out.append([mb.get_annual_mb(h, year=yr) for yr in range(8)] +
                           [mb.get_monthly_mb(h, year=date_to_floatyear(9, m))
                            for m in [2, 7]])
                state_yrs = [mb.get_state_yr(yr) for yr in range(8)]
                assert np.any(np.diff(state_yrs) < 0)
            compare(out)

            # MultipleFlowlineMassBalance, and UncertainMassBalance around
            # it: other parameters for each year
            out = []
            for cls in classes:
                mb = massbalance.MultipleFlowlineMassBalance(
                    gdir, fls=fls, mb_model_class=partial(cls, **clim), **kw)
                assert len(mb.flowline_mb_models) == len(fls) > 1
                assert type(mb.flowline_mb_models[0]) is cls
                out_cls = [mb.get_specific_mb(fls=fls, year=yr)
                           for yr in [1993, 1994]]
                out_cls += [mb.get_annual_mb(fl.surface_h, year=1995, fl_id=i)
                            for i, fl in enumerate(fls)]
                mb = massbalance.UncertainMassBalance(
                    mb, rdn_temp_bias_seed=1, rdn_prcp_fac_seed=2,
                    rdn_bias_seed=3)
                unc = [mb.get_annual_mb(h, year=yr, fl_id=len(fls) - 1)
                       for yr in [1996, 1997]]
                assert np.abs(unc[0] - out_cls[-1]).max() > 1e-9
                # (in m of ice per second as the others)
                out.append(np.concatenate(
                    [np.atleast_1d(o) / (SEC_IN_YEAR * 900. if i < 2 else 1)
                     for i, o in enumerate(out_cls + unc)]))
            compare(out)

            # A model loaded from a file, saved in the middle of a month
            # for the daily climate
            mb = massbalance.SfcTypeTIModel(gdir, fl=fls[-1],
                                            store_snowline=True, **clim, **kw)
            if clim:
                mb.get_daily_mb(h, date_to_floatyear(1994, 6, 17))
            else:
                mb.get_monthly_mb(h, date_to_floatyear(1994, 6))
            mb.save_to_file(filesuffix='_blocks')
            out, snowlines = [], []
            for cls in classes:
                mb = cls.load_from_file(gdir, filesuffix='_blocks')
                assert type(mb) is cls
                out.append([mb.get_annual_mb(h, year=1996)] +
                           [mb.get_monthly_mb(h, date_to_floatyear(1997, m))
                            for m in [1, 2, 3]])
                snowlines.append(mb.snowline)
            compare(out)
            assert np.isfinite(snowlines[1]).sum() > 2
            # (interpolated between two grid points: the same up to
            # round-off, with and without snow on the same dates)
            np.testing.assert_array_equal(np.isfinite(snowlines[0]),
                                          np.isfinite(snowlines[1]))
            assert_allclose(snowlines[0], snowlines[1], rtol=1e-12)

    @pytest.mark.usefixtures('hef_daily_data')
    def test_sfc_type_climate_steps_in_blocks_other_runs(self, hef_gdir):
        """A run with a constant climate, a dynamic spinup and a calving
        glacier: each mass balance call is checked against single steps
        (see SfcTypeChecked)."""
        gdir = hef_gdir
        init_present_time_glacier(gdir)
        daily = dict(settings_filesuffix='_daily',
                     mb_model_class=massbalance.DailyTIModel,
                     climate_resolution='daily')
        n_fls = len(gdir.read_store('model_flowlines'))

        def start():
            SfcTypeChecked.nr_checked = 0
            SfcTypeChecked.max_mb = 0

        def checked(nr_calls):
            assert SfcTypeChecked.nr_checked >= nr_calls
            assert SfcTypeChecked.max_mb > 1e-8

        for clim in [daily, {}]:
            sfx = clim.get('settings_filesuffix', '')
            mb_class = partial(SfcTypeChecked, check_calib_params=False,
                               **{k: v for k, v in clim.items()
                                  if k != 'settings_filesuffix'})

            # a constant climate: the mean of 5 years on height bins
            start()
            tasks.run_constant_climate(
                gdir, settings_filesuffix=sfx, y0=1996, halfsize=2,
                nyears=5, mb_model_class=partial(mb_class, ys=1992),
                output_filesuffix='_checked_constant')
            checked(5 * n_fls)

            # a dynamic spinup: a constant climate first, then the climate
            # of the years up to the target year
            start()
            fls = gdir.read_store('model_flowlines')
            model = run_dynamic_spinup(
                gdir, settings_filesuffix=sfx, target_yr=2000,
                target_value=np.sum([fl.area_km2 for fl in fls]),
                minimise_for='area', precision_percent=20,
                precision_absolute=1, spinup_start_yr=1990,
                mb_model_class=mb_class, add_fixed_geometry_spinup=False,
                climate_input_filesuffix='_daily' if clim else '',
                output_filesuffix='_checked_spinup')
            assert model.yr == 2000
            checked(10 * n_fls)

        # A calving glacier (k-calving of the FluxBasedModel on an ideal
        # bed), with the climate of the directory at its heights: the bed
        # goes from 260 m to below the sea level, a colder climate gives
        # an ELA below the sea level
        fls = bu_tidewater_bed()
        start()
        mb = SfcTypeChecked(gdir, hbins=fls[-1].surface_h, ys=1990,
                            check_calib_params=False, **daily)
        mb.temp_bias = -24
        assert mb._steps.temp_bias == -24
        mb_start = mb.get_annual_mb(fls[-1].surface_h, 1990)
        assert mb_start.min() > 0
        # with melt at the lower heights
        assert mb._snow_melt[:mb._current_index].sum(axis=0).max() > 500
        mb.reset_state()
        model = FluxBasedModel(fls, mb_model=mb, y0=1990, is_tidewater=True,
                               flux_gate=0.12, do_kcalving=True,
                               calving_k=0.2)
        h_start = fls[-1].surface_h.copy()
        model.run_until(2000)
        assert model.calving_m3_since_y0 > 0
        assert np.abs(model.fls[-1].surface_h - h_start).max() > 10
        checked(10)

    def test_sfc_type_apparent_mb_from_any_mb_multiple_fl(self, hef_gdir):
        """apparent_mb_from_any_mb with SfcTypeTIModel and centerlines, i.e.
        several flowlines of different length (SfcTypeTIModel needs to know
        the length of its corresponding flowline at initialisation).
        """
        gdir = hef_gdir

        fls = gdir.read_store('inversion_flowlines')
        # be sure we have multiple flowlines
        assert len(fls) > 1

        massbalance.apparent_mb_from_any_mb(
            gdir, mb_model_class=massbalance.SfcTypeTIModel,
            mb_years=(2000, 2003),
            output_filesuffix='_sfc_type_multiple_fls'
        )

        fls = gdir.read_store('inversion_flowlines',
                               filesuffix='_sfc_type_multiple_fls')
        # mass flux is close to zero at the terminus of the main flowline
        np.testing.assert_allclose(fls[-1].flux_out, 0, atol=1e-7)
        # every flowline got a sensible apparent mb assigned
        for fl in fls:
            assert np.isfinite(fl.flux_out)
            assert np.any(fl.apparent_mb != 0)

        # test that inversion and flowline initialisation is working
        workflow.inversion_tasks(gdir,
                                 input_filesuffix='_sfc_type_multiple_fls',
                                 output_filesuffix='_sfc_type_multiple_fls',
                                 )
        init_present_time_glacier(gdir,
                                  input_filesuffix='_sfc_type_multiple_fls',
                                  output_filesuffix='_sfc_type_multiple_fls',
                                  )
        fls = gdir.read_store('model_flowlines',
                               filesuffix='_sfc_type_multiple_fls')

        for fl in fls:
            assert fl.volume_m3 > 0

    def test_sfc_type_inversion_firn_volume(self, hef_gdir):
        """The volume calibration of the inversion matches ice + firn to the
        reference volume for models with a snow/firn bucket system.
        """
        gdir = hef_gdir
        ref_vol = tasks.get_inversion_volume(gdir)
        sfx = '_inv_firn'
        ModelSettings(gdir, filesuffix=sfx, parent_filesuffix='')
        # (the test glacier was inverted with sliding and an A far from the
        # default: without sliding, A is outside of the default bounds)
        kwargs = dict(settings_filesuffix=sfx, observations_filesuffix=sfx,
                      input_filesuffix=sfx, output_filesuffix=sfx,
                      a_bounds=(0.1, 100))

        # without buckets there is no firn
        massbalance.apparent_mb_from_any_mb(
            gdir, settings_filesuffix=sfx, input_filesuffix='',
            output_filesuffix=sfx, mb_years=(2000, 2003))
        gdir.settings_filesuffix = sfx
        assert gdir.settings['inversion_firn_volume_m3'] == 0
        out = workflow.calibrate_inversion_from_volume(
            gdir, ref_volume_m3=ref_vol, **kwargs)
        assert out['vol_firn_m3'] == 0
        assert_allclose(out['vol_oggm_m3'], ref_vol, rtol=1e-2)

        massbalance.apparent_mb_from_any_mb(
            gdir, settings_filesuffix=sfx, input_filesuffix='',
            output_filesuffix=sfx, mb_years=(2000, 2003),
            mb_model_class=massbalance.SfcTypeTIModel)
        gdir.settings_filesuffix = sfx
        firn_vol = gdir.settings['inversion_firn_volume_m3']
        # several meters of firn on average (~10% of the volume here)
        assert 0.05 < firn_vol / ref_vol < 0.2

        # entity task version
        out = workflow.calibrate_inversion_from_volume(
            gdir, ref_volume_m3=ref_vol, **kwargs)
        assert out['vol_firn_m3'] == firn_vol
        assert_allclose(out['vol_oggm_m3'] + firn_vol, ref_vol, rtol=1e-2)
        assert out['vol_oggm_m3'] < ref_vol - firn_vol / 2
        # the requested settings and observations files are still selected
        assert gdir.settings_filesuffix == sfx
        assert gdir.observations_filesuffix == sfx
        # the observation is ice + firn, in the requested observations file
        gdir.observations_filesuffix = sfx
        assert_allclose(gdir.observations['ref_volume_m3']['value'],
                        out['vol_oggm_m3'] + firn_vol)

        # global task version
        df = workflow.calibrate_inversion_from_ref_table(
            [gdir], ref_volume_m3=ref_vol, **kwargs)
        vol_ice = df['vol_oggm_m3'].iloc[0]
        assert df['vol_firn_m3'].iloc[0] == firn_vol
        assert_allclose(vol_ice + firn_vol, ref_vol, rtol=1e-2)
        assert gdir.settings_filesuffix == sfx
        assert gdir.observations_filesuffix == sfx
        # the observation is ice + firn
        gdir.observations_filesuffix = sfx
        assert_allclose(gdir.observations['ref_volume_m3']['value'],
                        vol_ice + firn_vol)

        # calibrating again to the stored observation (as done in the dynamic
        # melt_f calibration) does not remove the firn a second time
        df = workflow.calibrate_inversion_from_ref_table(
            [gdir], ref_volume_m3=gdir.observations['ref_volume_m3']['value'],
            **kwargs)
        assert_allclose(df['vol_oggm_m3'].iloc[0], vol_ice, rtol=1e-2)

    @pytest.mark.slow
    def test_sfc_type_save_load(self, hef_gdir):
        """Test SfcTypeTIModel.save_to_file and load_from_file."""

        gdir = hef_gdir
        init_present_time_glacier(gdir)
        h = gdir.read_store('inversion_flowlines')[-1].surface_h

        # Helper: verify that two model instances have an identical state
        def assert_models_equal(m1, m2):
            np.testing.assert_allclose(m1.mb_buckets_np, m2.mb_buckets_np)
            assert m1.mb_buckets_year == m2.mb_buckets_year
            assert m1.buckets == m2.buckets
            np.testing.assert_allclose(
                list(m1.melt_f_buckets.values()),
                list(m2.melt_f_buckets.values()))
            np.testing.assert_allclose(
                list(m1.density_buckets.values()),
                list(m2.density_buckets.values()))
            np.testing.assert_allclose(m1.spinup_heights, m2.spinup_heights)
            np.testing.assert_allclose(
                m1.buckets_grid_point_label, m2.buckets_grid_point_label)

        # Helper: a loaded model has no history, and starts at the date of
        # the saved buckets
        def assert_no_history(m_loaded, m_saved):
            assert m_loaded._current_index == 0
            assert m_loaded._year_to_index == {}
            assert m_loaded.ys == int(m_saved.mb_buckets_year)
            assert not m_loaded.save_spinup_mbs
            if m_loaded.store_snowline:
                assert len(m_loaded.snowline) == 0
                assert len(m_loaded.snowline_year) == 0

        # Helper: only the state is stored in the file, no history
        def assert_file_state_only(filesuffix, group=None):
            fp = gdir.get_filepath('mb_model_state', filesuffix=filesuffix)
            with xr.open_dataset(fp, group=group) as ds:
                assert 'time' not in ds.dims
                assert 'current_index' not in ds.attrs
                for vn in ['climatic_mb', 'ice_mb', 'mb_heights_stored',
                           'snow_melt', 'firn_melt', 'ice_melt',
                           'snowline', 'snowline_year']:
                    assert vn not in ds.variables
                for vn in ['mb_buckets', 'melt_f_buckets', 'density_buckets',
                           'buckets_grid_point_label', 'spinup_heights']:
                    assert vn in ds.variables
                assert set(ds['mb_buckets'].dims) == {'grid_point', 'bucket'}
                assert 'mb_buckets_year' in ds.attrs

        # Test 1: annual climate / annual aging

        # 1a: save before any computation (current_index == 0)
        mb_mod = massbalance.SfcTypeTIModel(
            gdir, mb_model_class=massbalance.MonthlyTIModel,
            climate_resolution='annual', aging_frequency='annual',
            ys=1990, check_calib_params=False)
        mb_mod.save_to_file(filesuffix='_test_annual')
        mb_loaded = massbalance.SfcTypeTIModel.load_from_file(
            gdir, filesuffix='_test_annual')
        assert_models_equal(mb_mod, mb_loaded)
        assert_no_history(mb_loaded, mb_mod)
        assert_file_state_only('_test_annual')

        # 1b: continue on both models; results must match exactly
        mb1 = mb_mod.get_annual_mb(h, year=1996)
        mb2 = mb_loaded.get_annual_mb(h, year=1996)
        np.testing.assert_allclose(mb1, mb2)
        assert_models_equal(mb_mod, mb_loaded)
        # no spinup was done for the loaded model, so here both have the
        # same history (the default spinup mbs are not saved for ys=1990)

        # 1c: save after computation and reload
        mb_mod.save_to_file(filesuffix='_test_annual_mid')
        mb_loaded_mid = massbalance.SfcTypeTIModel.load_from_file(
            gdir, filesuffix='_test_annual_mid')
        assert_models_equal(mb_mod, mb_loaded_mid)
        # the history of the saved model is not in the file
        assert mb_mod._current_index > 0
        assert_no_history(mb_loaded_mid, mb_mod)
        assert mb_loaded_mid.ys == 1997
        assert_file_state_only('_test_annual_mid')
        # the output arrays only cover what comes after the saved state
        assert (mb_loaded_mid._climatic_mb.shape[0] ==
                mb_loaded_mid.ye + 1 - 1997)
        assert (mb_loaded_mid._climatic_mb.shape[0] <
                mb_mod._climatic_mb.shape[0])
        # values before the saved state can not be computed anymore
        with pytest.raises(InvalidWorkflowError):
            mb_loaded_mid.get_annual_mb(h, year=1995)

        # 1d: continue from loaded mid-state; must give identical output
        for yr in range(1997, 2000):
            mb_orig = mb_mod.get_annual_mb(h, year=yr)
            mb_file = mb_loaded_mid.get_annual_mb(h, year=yr)
            np.testing.assert_allclose(mb_orig, mb_file)
        assert_models_equal(mb_mod, mb_loaded_mid)
        # the new history of the loaded model is the end of the original one
        n_new = mb_loaded_mid._current_index
        assert n_new == 3
        assert list(mb_loaded_mid._year_to_index) == [1997, 1998, 1999]
        for vn in ['_climatic_mb', '_ice_mb', '_mb_heights', '_snow_melt',
                   '_firn_melt', '_ice_melt']:
            np.testing.assert_allclose(
                getattr(mb_loaded_mid, vn)[:n_new],
                getattr(mb_mod, vn)[mb_mod._current_index - n_new:
                                    mb_mod._current_index])

        # 1e: custom fl behaves identically (spinup_heights and
        #     buckets_grid_point_label are restored, no fl object needed)
        custom_fl = gdir.read_store('inversion_flowlines')[-1]
        mb_mod_fl = massbalance.SfcTypeTIModel(
            gdir, mb_model_class=massbalance.MonthlyTIModel,
            fl=custom_fl,
            climate_resolution='annual', aging_frequency='annual',
            ys=1990, check_calib_params=False)
        mb_mod_fl.get_annual_mb(h, year=1996)
        mb_mod_fl.save_to_file(filesuffix='_test_custom_fl')
        mb_loaded_fl = massbalance.SfcTypeTIModel.load_from_file(
            gdir, filesuffix='_test_custom_fl')
        assert_models_equal(mb_mod_fl, mb_loaded_fl)

        for yr in range(1997, 2000):
            mb_orig = mb_mod_fl.get_annual_mb(h, year=yr)
            mb_file = mb_loaded_fl.get_annual_mb(h, year=yr)
            np.testing.assert_allclose(mb_orig, mb_file)

        # Test 2: monthly climate / monthly aging
        mb_mod_m = massbalance.SfcTypeTIModel(
            gdir, mb_model_class=massbalance.MonthlyTIModel,
            climate_resolution='monthly', aging_frequency='monthly',
            ys=1990, check_calib_params=False,
            use_previous_mbs=True)

        # advance a couple of years via annual mb (triggers all monthly steps)
        mb_mod_m.get_annual_mb(h, year=1993)

        mb_mod_m.save_to_file(filesuffix='_test_monthly')
        mb_loaded_m = massbalance.SfcTypeTIModel.load_from_file(
            gdir, filesuffix='_test_monthly')
        assert_models_equal(mb_mod_m, mb_loaded_m)
        assert_no_history(mb_loaded_m, mb_mod_m)
        assert mb_loaded_m.use_previous_mbs

        # a previously computed year can be retrieved from the original
        # model, but not from the loaded one: the history is not stored
        mb_mod_m.get_annual_mb(h, year=1992)
        with pytest.raises(InvalidWorkflowError,
                           match='No stored mass balance available'):
            mb_loaded_m.get_annual_mb(h, year=1992)

        # continue forward
        for yr in range(1994, 2000):
            mb_orig = mb_mod_m.get_annual_mb(h, year=yr)
            mb_file = mb_loaded_m.get_annual_mb(h, year=yr)
            np.testing.assert_allclose(mb_orig, mb_file)
        assert_models_equal(mb_mod_m, mb_loaded_m)
        # years computed after the load can be retrieved from both
        np.testing.assert_allclose(mb_mod_m.get_annual_mb(h, year=1996),
                                   mb_loaded_m.get_annual_mb(h, year=1996))

        # 2b: save in the middle of a year, and continue monthly
        mb_mod_m.get_monthly_mb(h, year=utils.date_to_floatyear(2000, 5))
        assert mb_mod_m.mb_buckets_year == utils.date_to_floatyear(2000, 6)
        mb_mod_m.save_to_file(filesuffix='_test_monthly_mid')
        mb_loaded_m = massbalance.SfcTypeTIModel.load_from_file(
            gdir, filesuffix='_test_monthly_mid')
        assert_models_equal(mb_mod_m, mb_loaded_m)
        assert_no_history(mb_loaded_m, mb_mod_m)
        assert mb_loaded_m.ys == 2000
        for mth in range(6, 13):
            fyr = utils.date_to_floatyear(2000, mth)
            np.testing.assert_allclose(mb_mod_m.get_monthly_mb(h, year=fyr),
                                       mb_loaded_m.get_monthly_mb(h, year=fyr))
        np.testing.assert_allclose(mb_mod_m.get_annual_mb(h, year=2001),
                                   mb_loaded_m.get_annual_mb(h, year=2001))
        assert_models_equal(mb_mod_m, mb_loaded_m)

        # Test 3: store_snowline
        mb_mod_sl = massbalance.SfcTypeTIModel(
            gdir, mb_model_class=massbalance.MonthlyTIModel,
            climate_resolution='monthly', aging_frequency='annual',
            ys=1990, check_calib_params=False,
            store_snowline=True)
        mb_mod_sl.get_annual_mb(h, year=1993)
        assert len(mb_mod_sl.snowline) > 0  # sanity check

        mb_mod_sl.save_to_file(filesuffix='_test_snowline')
        mb_loaded_sl = massbalance.SfcTypeTIModel.load_from_file(
            gdir, filesuffix='_test_snowline')
        assert_models_equal(mb_mod_sl, mb_loaded_sl)
        # the snowline is history too: it is not stored, but the settings are
        assert_file_state_only('_test_snowline')
        assert_no_history(mb_loaded_sl, mb_mod_sl)
        assert mb_loaded_sl.store_snowline
        n_sl_saved = len(mb_mod_sl.snowline)

        # the snowline is computed again after the load, with the same values
        mb_mod_sl.get_annual_mb(h, year=2000)
        mb_loaded_sl.get_annual_mb(h, year=2000)
        assert len(mb_loaded_sl.snowline) > 0
        np.testing.assert_allclose(mb_mod_sl.snowline[n_sl_saved:],
                                   mb_loaded_sl.snowline)
        np.testing.assert_allclose(mb_mod_sl.snowline_year[n_sl_saved:],
                                   mb_loaded_sl.snowline_year)

        # Test 4: filesuffix parameter is respected
        mb_mod.save_to_file(filesuffix='_suffix_check')
        mb_loaded_suffix = massbalance.SfcTypeTIModel.load_from_file(
            gdir, filesuffix='_suffix_check')
        assert_models_equal(mb_mod, mb_loaded_suffix)

        # Test 5: scenario branch: new climate_input_filesuffix preserves
        #         the bucket state (as for the same climate, no MB history)
        mb_mod_branch = massbalance.SfcTypeTIModel(
            gdir, mb_model_class=massbalance.MonthlyTIModel,
            climate_resolution='annual', aging_frequency='annual',
            ys=1990, check_calib_params=False)
        mb_mod_branch.get_annual_mb(h, year=1995)
        mb_mod_branch.save_to_file(filesuffix='_test_branch')

        # Passing climate_input_filesuffix (here identical, default is None)
        # is the scenario-branch: bucket state is kept, no MB history.
        mb_loaded_branch = massbalance.SfcTypeTIModel.load_from_file(
            gdir, filesuffix='_test_branch',
            climate_input_filesuffix='')

        # bucket state must be preserved exactly
        np.testing.assert_allclose(
            mb_mod_branch.mb_buckets_np, mb_loaded_branch.mb_buckets_np)
        assert (mb_loaded_branch.mb_buckets_year ==
                mb_mod_branch.mb_buckets_year)
        # scenario branch: MB output history is reset
        assert mb_loaded_branch._current_index == 0
        assert mb_loaded_branch._year_to_index == {}
        # ys is set to int(mb_buckets_year) so arrays are sized for the new period
        assert mb_loaded_branch.ys == int(mb_mod_branch.mb_buckets_year)

        # Test 6: MultipleFlowlineMassBalance save_to_file / load_from_file
        mb_multi = massbalance.MultipleFlowlineMassBalance(
            gdir,
            mb_model_class=partial(massbalance.SfcTypeTIModel,
                                   mb_model_class=massbalance.MonthlyTIModel,
                                   ys=1990,
                                   ),
            check_calib_params=False)
        # advance state so there is something non-trivial to save
        fls = gdir.read_store('model_flowlines')
        for i, fl in enumerate(fls):
            mb_multi.get_annual_mb(fl.surface_h, year=1997, fl_id=i)

        mb_multi.save_to_file(filesuffix='_test_multi')

        # load without new climate
        mb_multi_loaded = massbalance.MultipleFlowlineMassBalance.load_from_file(
            gdir, filesuffix='_test_multi')
        assert len(mb_multi_loaded.flowline_mb_models) == len(
            mb_multi.flowline_mb_models)
        for i, fl in enumerate(fls):
            assert_models_equal(mb_multi.flowline_mb_models[i],
                                mb_multi_loaded.flowline_mb_models[i])
            assert_no_history(mb_multi_loaded.flowline_mb_models[i],
                              mb_multi.flowline_mb_models[i])
            assert_file_state_only('_test_multi', group=f'fl_{i}')

        # load with new climate, scenario branch (bucket state kept, history reset)
        mb_multi_branch = massbalance.MultipleFlowlineMassBalance.load_from_file(
            gdir, filesuffix='_test_multi', climate_input_filesuffix='')
        for i, fl in enumerate(fls):
            np.testing.assert_allclose(
                mb_multi.flowline_mb_models[i].mb_buckets_np,
                mb_multi_branch.flowline_mb_models[i].mb_buckets_np)
            assert mb_multi_branch.flowline_mb_models[i]._current_index == 0

        # continue on both; results must match
        for i, fl in enumerate(fls):
            np.testing.assert_allclose(
                mb_multi.get_annual_mb(fl.surface_h, year=1999, fl_id=i),
                mb_multi_loaded.get_annual_mb(fl.surface_h, year=1999,
                                              fl_id=i))

        # Test 7: test with dynamic run and multiple flowlines
        continues_run = tasks.run_from_climate_data(
            gdir,
            mb_model_class=partial(
                massbalance.SfcTypeTIModel,
                mb_model_class=massbalance.MonthlyTIModel,
                ys=1990,),
            ys=1990, ye=1993,
            mb_elev_feedback='monthly',
            save_mb_model_state_filesuffix='continues_run',
        )

        part1_run = tasks.run_from_climate_data(
            gdir,
            mb_model_class=partial(
                massbalance.SfcTypeTIModel,
                mb_model_class=massbalance.MonthlyTIModel,
                ys=1990, ),
            ys=1990, ye=1991,
            mb_elev_feedback='monthly',
            save_mb_model_state_filesuffix='part1_run',
        )
        # pass part1_run.fls for glacier geometry
        part2_run = tasks.run_from_climate_data(
            gdir,
            mb_model_state_filesuffix='part1_run',
            ys=1991, ye=1993,
            init_model_fls=part1_run.fls,
            mb_elev_feedback='monthly',
            save_mb_model_state_filesuffix='part2_run',
        )

        np.testing.assert_allclose(continues_run.volume_m3, part2_run.volume_m3,
                                   rtol=1e-5)

        # the files of the dynamic runs only store the state
        for i, fl in enumerate(fls):
            assert_file_state_only('continues_run', group=f'fl_{i}')
            assert_file_state_only('part2_run', group=f'fl_{i}')

        continues_mb = massbalance.MultipleFlowlineMassBalance.load_from_file(
            gdir, filesuffix='continues_run')
        part2_mb = massbalance.MultipleFlowlineMassBalance.load_from_file(
            gdir, filesuffix='part2_run')
        # buckets are not too different
        for i, fl in enumerate(fls):
            np.testing.assert_allclose(
                continues_mb.flowline_mb_models[i].mb_buckets_np,
                part2_mb.flowline_mb_models[i].mb_buckets_np,
                atol=1e-2)

    def test_sfc_type_restart_selects_mb_model_state(self, hef_gdir, caplog):
        """A restart with init_model_filesuffix uses the bucket state of the
        previous run automatically, if there is one for the restart date."""
        import logging
        from oggm.core.flowline import _select_mb_model_state_filesuffix

        gdir = hef_gdir
        init_present_time_glacier(gdir)

        sfc_class = partial(massbalance.SfcTypeTIModel,
                            mb_model_class=massbalance.MonthlyTIModel)
        msg_loaded = 'is loaded from the mb_model_state file'
        msg_rebuild = 'rebuilt with a fresh spinup'

        def restart(**kwargs):
            caplog.clear()
            with caplog.at_level(logging.INFO, logger='oggm.core.flowline'):
                return tasks.run_from_climate_data(
                    gdir, ye=1996, mb_elev_feedback='monthly', **kwargs)

        # the reference: one run from 1990 to 1996
        ref_run = tasks.run_from_climate_data(
            gdir, mb_model_class=sfc_class, ys=1990, ye=1996,
            mb_elev_feedback='monthly')

        # the first part, with and without the state of the buckets
        tasks.run_from_climate_data(
            gdir, mb_model_class=sfc_class, ys=1990, ye=1993,
            mb_elev_feedback='monthly', store_model_geometry=True,
            output_filesuffix='_part1',
            save_mb_model_state_filesuffix='_part1')
        tasks.run_from_climate_data(
            gdir, mb_model_class=sfc_class, ys=1990, ye=1993,
            mb_elev_feedback='monthly', store_model_geometry=True,
            output_filesuffix='_part1_no_state')
        assert gdir.has_file('mb_model_state', filesuffix='_part1')
        assert not gdir.has_file('mb_model_state',
                                 filesuffix='_part1_no_state')

        # (a) the file is selected automatically: same as the reference
        auto_run = restart(mb_model_class=sfc_class,
                           init_model_filesuffix='_part1')
        assert msg_loaded in caplog.text
        assert msg_rebuild not in caplog.text
        assert auto_run.yr == 1996
        for mb_mod in auto_run.mb_model.flowline_mb_models:
            assert isinstance(mb_mod, massbalance.SfcTypeTIModel)
            # the buckets were not rebuilt, the model starts from the state
            assert mb_mod.ys == 1993
        np.testing.assert_allclose(auto_run.volume_m3, ref_run.volume_m3,
                                   rtol=1e-5)

        # and it is the same as giving the file explicitly
        explicit_run = restart(mb_model_class=sfc_class,
                               init_model_filesuffix='_part1',
                               mb_model_state_filesuffix='_part1')
        assert msg_loaded not in caplog.text
        assert msg_rebuild not in caplog.text
        np.testing.assert_allclose(auto_run.volume_m3,
                                   explicit_run.volume_m3)
        for mb_auto, mb_explicit in zip(
                auto_run.mb_model.flowline_mb_models,
                explicit_run.mb_model.flowline_mb_models):
            np.testing.assert_allclose(mb_auto.mb_buckets_np,
                                       mb_explicit.mb_buckets_np)

        # changing a parameter resets a model: a loaded one goes back to the
        # complete saved state, incl. the ice formed by the last aging step
        # (in the ice bucket until the next climate step)
        mb_loaded = massbalance.MultipleFlowlineMassBalance.load_from_file(
            gdir, filesuffix='_part1')
        saved_buckets = [m.mb_buckets_np.copy()
                         for m in mb_loaded.flowline_mb_models]
        assert np.any([np.any(b[:, -1] > 0) for b in saved_buckets])
        mb_loaded.temp_bias += 0.
        mb_loaded.prcp_fac *= 1.
        for m, b in zip(mb_loaded.flowline_mb_models, saved_buckets):
            np.testing.assert_allclose(m.mb_buckets_np, b)
            assert m.mb_buckets_year == 1993
        # so run kwargs which change parameters do not change the start
        for kwargs in [dict(temperature_bias=0.),
                       dict(precipitation_factor=1.)]:
            kwarg_run = restart(mb_model_class=sfc_class,
                                init_model_filesuffix='_part1', **kwargs)
            assert msg_loaded in caplog.text
            np.testing.assert_allclose(kwarg_run.volume_m3,
                                       auto_run.volume_m3, rtol=1e-12)
            np.testing.assert_allclose(kwarg_run.mass_kg, auto_run.mass_kg,
                                       rtol=1e-12)

        # also with a "new" climate (scenario branching)
        branch_run = restart(mb_model_class=sfc_class,
                             init_model_filesuffix='_part1',
                             climate_input_filesuffix='')
        assert msg_loaded in caplog.text
        np.testing.assert_allclose(auto_run.volume_m3, branch_run.volume_m3)

        # (b) this can be switched off: the buckets are rebuilt (6 years of
        # spinup before the restart, which are stored per default)
        fresh_run = restart(mb_model_class=sfc_class,
                            init_model_filesuffix='_part1',
                            mb_model_state_filesuffix=False)
        assert msg_loaded not in caplog.text
        fresh_mb = fresh_run.mb_model.flowline_mb_models[-1]
        auto_mb = auto_run.mb_model.flowline_mb_models[-1]
        assert fresh_mb.save_spinup_mbs
        assert fresh_mb._current_index > auto_mb._current_index
        # close to the exact restart, but not the same
        assert fresh_run.volume_m3 != auto_run.volume_m3
        np.testing.assert_allclose(fresh_run.volume_m3, auto_run.volume_m3,
                                   rtol=0.01)

        # (c) no state for the restart date: fresh spinup, and we say it
        other_yr_run = restart(mb_model_class=sfc_class,
                               init_model_filesuffix='_part1',
                               init_model_yr=1992)
        assert msg_loaded not in caplog.text
        assert msg_rebuild in caplog.text
        assert 'are valid for 1993.0, but the run starts in 1992' in caplog.text
        assert 'WARNING' in [r.levelname for r in caplog.records]
        assert other_yr_run.yr == 1996
        assert other_yr_run.mb_model.flowline_mb_models[-1].save_spinup_mbs

        # (d) no file for this run: fresh spinup, and we say it
        no_state_run = restart(mb_model_class=sfc_class,
                               init_model_filesuffix='_part1_no_state')
        assert msg_loaded not in caplog.text
        assert msg_rebuild in caplog.text
        assert 'no mb_model_state file' in caplog.text
        np.testing.assert_allclose(no_state_run.volume_m3,
                                   fresh_run.volume_m3)

        # (e) other MB models are not concerned
        monthly_run = restart(init_model_filesuffix='_part1')
        assert msg_loaded not in caplog.text
        assert msg_rebuild not in caplog.text
        for mb_mod in monthly_run.mb_model.flowline_mb_models:
            assert isinstance(mb_mod, massbalance.MonthlyTIModel)

        # (f) the selection itself
        kwargs = dict(ys=1993, init_model_yr=1993)
        for mb_class in [massbalance.SfcTypeTIModel, sfc_class,
                         partial(sfc_class, spinup_years=3)]:
            assert _select_mb_model_state_filesuffix(
                gdir, '_part1', mb_model_class=mb_class, **kwargs) == '_part1'
        for mb_class in [massbalance.MonthlyTIModel,
                         partial(massbalance.DailyTIModel, bias=0)]:
            assert _select_mb_model_state_filesuffix(
                gdir, '_part1', mb_model_class=mb_class, **kwargs) is None
        assert _select_mb_model_state_filesuffix(
            gdir, '_part1_no_state', mb_model_class=sfc_class,
            **kwargs) is None
        # (g) no stale state: when a run replaces the geometry of a previous
        # one, the state of the previous run is deleted with it
        def first_part(filesuffix, save=True, **kwargs):
            tasks.run_from_climate_data(
                gdir, mb_model_class=sfc_class, ys=1990, ye=1993,
                mb_elev_feedback='monthly', output_filesuffix=filesuffix,
                save_mb_model_state_filesuffix=filesuffix if save else None,
                **kwargs)

        first_part('_stale', store_model_geometry=True)
        assert gdir.has_file('mb_model_state', filesuffix='_stale')
        # a run which does not write a new geometry keeps the pair of files
        first_part('_stale', save=False, store_model_geometry=False)
        assert gdir.has_file('model_geometry', filesuffix='_stale')
        assert gdir.has_file('mb_model_state', filesuffix='_stale')
        # a run which writes a new geometry but no state deletes the old one
        first_part('_stale', save=False, store_model_geometry=True)
        assert gdir.has_file('model_geometry', filesuffix='_stale')
        assert not gdir.has_file('mb_model_state', filesuffix='_stale')
        stale_run = restart(mb_model_class=sfc_class,
                            init_model_filesuffix='_stale')
        assert msg_loaded not in caplog.text
        assert 'no mb_model_state file' in caplog.text
        np.testing.assert_allclose(stale_run.volume_m3, fresh_run.volume_m3)
        # other files are not concerned
        assert gdir.has_file('mb_model_state', filesuffix='_part1')

        # a run can continue "in place": the state is read before the files
        # are replaced, and a new one is written
        first_part('_inplace', store_model_geometry=True)
        inplace_run = restart(mb_model_class=sfc_class,
                              init_model_filesuffix='_inplace',
                              output_filesuffix='_inplace',
                              store_model_geometry=True,
                              save_mb_model_state_filesuffix='_inplace')
        assert msg_loaded in caplog.text
        np.testing.assert_allclose(inplace_run.volume_m3, auto_run.volume_m3)
        mb_inplace = massbalance.MultipleFlowlineMassBalance.load_from_file(
            gdir, filesuffix='_inplace')
        for m in mb_inplace.flowline_mb_models:
            assert m.mb_buckets_year == 1996

        # a file with the state of a single model can not be used
        mb_single = massbalance.SfcTypeTIModel(
            gdir, mb_model_class=massbalance.MonthlyTIModel, ys=1993,
            check_calib_params=False)
        mb_single.save_to_file(filesuffix='_single')
        caplog.clear()
        assert _select_mb_model_state_filesuffix(
            gdir, '_single', mb_model_class=sfc_class, **kwargs) is None
        assert 'not saved by a MultipleFlowlineMassBalance' in caplog.text
        # run start different from the state or from the geometry
        for ys, init_model_yr in [(1994, 1994), (1993, 1992), (1994, 1993)]:
            assert _select_mb_model_state_filesuffix(
                gdir, '_part1', mb_model_class=sfc_class, ys=ys,
                init_model_yr=init_model_yr) is None

    def test_sfc_type_restart_with_other_settings(self, hef_gdir):
        """The saved bucket state can be combined with other settings, e.g.
        for sensitivity experiments which all start from the same state."""

        gdir = hef_gdir
        init_present_time_glacier(gdir)
        sfc_class = partial(massbalance.SfcTypeTIModel,
                            mb_model_class=massbalance.MonthlyTIModel)

        # the default settings, and other ones with a larger melt factor
        melt_f = gdir.settings['melt_f']
        temp_bias = gdir.settings['temp_bias']
        gdir.create_new_settings(filesuffix='_sens', parent_filesuffix='',
                                 data={'melt_f': melt_f * 1.2})
        assert gdir.settings_filesuffix == ''
        assert gdir.settings['melt_f'] == melt_f

        # the common start: a run with the default settings
        hist_run = tasks.run_from_climate_data(
            gdir, mb_model_class=sfc_class, ys=1990, ye=1993,
            store_model_geometry=True, output_filesuffix='_hist',
            save_mb_model_state_filesuffix='_hist')
        hist_mb = hist_run.mb_model

        # --- load_from_file
        load = massbalance.MultipleFlowlineMassBalance.load_from_file
        # default: the model as it was saved
        mb_file = load(gdir, filesuffix='_hist')
        # the state with the parameters of other settings
        mb_sens = load(gdir, filesuffix='_hist', settings_filesuffix='_sens')
        # and explicitly with the default settings
        mb_default = load(gdir, filesuffix='_hist', settings_filesuffix='')
        assert gdir.settings_filesuffix == ''
        assert len(mb_sens.flowline_mb_models) > 1
        for m_hist, m_file, m_sens, m_default in zip(
                hist_mb.flowline_mb_models, mb_file.flowline_mb_models,
                mb_sens.flowline_mb_models, mb_default.flowline_mb_models):
            for m in [m_file, m_sens, m_default]:
                # same state and same model options
                np.testing.assert_allclose(m.mb_buckets_np,
                                           m_hist.mb_buckets_np)
                assert m.mb_buckets_year == m_hist.mb_buckets_year == 1993
                assert m.buckets == m_hist.buckets
                assert m.melt_f_ratio == m_hist.melt_f_ratio
                assert m.temp_bias == temp_bias
                assert m.prcp_fac == m_hist.prcp_fac
            assert m_file.settings_filesuffix == ''
            assert m_default.settings_filesuffix == ''
            assert m_sens.settings_filesuffix == '_sens'
            assert m_file.melt_f == m_default.melt_f == melt_f
            np.testing.assert_allclose(m_sens.melt_f, melt_f * 1.2)
            # the melt factors of the buckets follow
            np.testing.assert_allclose(
                list(m_sens.melt_f_buckets.values()),
                np.array(list(m_file.melt_f_buckets.values())) * 1.2)

        # --- run_from_climate_data: the parameters are the ones of the run
        default_run = tasks.run_from_climate_data(
            gdir, mb_model_class=sfc_class, init_model_filesuffix='_hist',
            ye=1997, output_filesuffix='_proj')
        sens_run = tasks.run_from_climate_data(
            gdir, settings_filesuffix='_sens', mb_model_class=sfc_class,
            init_model_filesuffix='_hist', ye=1997,
            output_filesuffix='_proj_sens')
        for m_default, m_sens in zip(default_run.mb_model.flowline_mb_models,
                                     sens_run.mb_model.flowline_mb_models):
            # both started from the saved state, without a new spinup
            assert m_default.ys == m_sens.ys == 1993
            assert m_default.melt_f == melt_f
            np.testing.assert_allclose(m_sens.melt_f, melt_f * 1.2)
        # more melt, less ice
        assert sens_run.volume_m3 < default_run.volume_m3 * 0.999

        # the same with the file given explicitly ...
        sens_run_explicit = tasks.run_from_climate_data(
            gdir, settings_filesuffix='_sens', init_model_filesuffix='_hist',
            mb_model_state_filesuffix='_hist', ye=1997,
            output_filesuffix='_proj_sens_explicit')
        np.testing.assert_allclose(sens_run_explicit.volume_m3,
                                   sens_run.volume_m3)
        # ... and with the mb model loaded by hand
        sens_run_by_hand = tasks.run_from_climate_data(
            gdir, settings_filesuffix='_sens', init_model_filesuffix='_hist',
            mb_model=load(gdir, filesuffix='_hist',
                          settings_filesuffix='_sens'),
            ye=1997, output_filesuffix='_proj_sens_by_hand')
        np.testing.assert_allclose(sens_run_by_hand.volume_m3,
                                   sens_run.volume_m3)

        # a temperature_bias of the first run is not applied a second time
        tasks.run_from_climate_data(
            gdir, mb_model_class=sfc_class, ys=1990, ye=1993,
            temperature_bias=0.5, store_model_geometry=True,
            output_filesuffix='_hist_tb',
            save_mb_model_state_filesuffix='_hist_tb')
        # (the file stores the parameters the first run has used)
        for m in load(gdir, filesuffix='_hist_tb').flowline_mb_models:
            np.testing.assert_allclose(m.temp_bias, temp_bias + 0.5)
        for m in load(gdir, filesuffix='_hist_tb',
                      settings_filesuffix='').flowline_mb_models:
            assert m.temp_bias == temp_bias
        tb_run = tasks.run_from_climate_data(
            gdir, mb_model_class=sfc_class, init_model_filesuffix='_hist_tb',
            temperature_bias=0.5, ye=1997, output_filesuffix='_proj_tb')
        no_tb_run = tasks.run_from_climate_data(
            gdir, mb_model_class=sfc_class, init_model_filesuffix='_hist_tb',
            ye=1997, output_filesuffix='_proj_no_tb')
        for m_tb, m_no_tb in zip(tb_run.mb_model.flowline_mb_models,
                                 no_tb_run.mb_model.flowline_mb_models):
            assert m_tb.ys == m_no_tb.ys == 1993
            np.testing.assert_allclose(m_tb.temp_bias, temp_bias + 0.5)
            assert m_no_tb.temp_bias == temp_bias

    def test_sfc_type_projection_from_state_all_outputs(self, hef_gdir):
        """A projection from a saved bucket state works with all the outputs
        switched on, and is the same as a run without a restart."""

        gdir = hef_gdir
        init_present_time_glacier(gdir)
        gdir.settings['store_model_geometry'] = True
        n_fls = len(gdir.read_store('model_flowlines'))
        assert n_fls > 1

        # the "GCM" is a copy of the historical climate: a projection from
        # the saved state must then give the same as a continuous run
        shutil.copy(gdir.get_filepath('climate_historical'),
                    gdir.get_filepath('gcm_data', filesuffix='_fake'))

        ys, ym, ye = 1990, 1994, 1998
        sfc_class = partial(massbalance.SfcTypeTIModel,
                            mb_model_class=massbalance.MonthlyTIModel)
        proj_kwargs = dict(climate_filename='gcm_data',
                           climate_input_filesuffix='_fake',
                           mb_model_class=sfc_class, ye=ye)

        def read_diag(filesuffix):
            fp = gdir.get_filepath('model_diagnostics', filesuffix=filesuffix)
            with xr.open_dataset(fp) as ds:
                return ds.load()

        def assert_close(ds, ds_ref, vns, rtol):
            # relative to the largest value: many values are (close to) zero
            for vn in vns:
                ref = ds_ref[vn].values
                np.testing.assert_allclose(
                    ds[vn].values, ref, rtol=rtol,
                    atol=rtol * np.nanmax(np.abs(ref)), err_msg=vn)

        geom_vars = ['volume_m3', 'volume_ice_m3', 'volume_firn_m3',
                     'mass_kg', 'mass_ice_kg', 'mass_firn_kg', 'area_m2',
                     'length_m']
        hydro_vars = ['melt_on_glacier', 'liq_prcp_on_glacier',
                      'snowfall_on_glacier', 'snow_melt_on_glacier',
                      'firn_melt_on_glacier', 'ice_melt_on_glacier',
                      'on_area', 'temp_on_glacier']

        # --- annual mb_elev_feedback: hydro (annual and monthly) and
        # flowline diagnostics
        all_outputs = dict(run_task=run_from_climate_data,
                           store_monthly_hydro=True,
                           store_fl_diagnostics=True)
        tasks.run_with_hydro(gdir, mb_model_class=sfc_class, ys=ys, ye=ye,
                             output_filesuffix='_ref', **all_outputs)
        tasks.run_with_hydro(gdir, mb_model_class=sfc_class, ys=ys, ye=ym,
                             output_filesuffix='_hist',
                             save_mb_model_state_filesuffix='_hist',
                             **all_outputs)
        # the state of the buckets is selected automatically
        tasks.run_with_hydro(gdir, init_model_filesuffix='_hist',
                             output_filesuffix='_proj', **proj_kwargs,
                             **all_outputs)

        ds_proj = read_diag('_proj')
        ds_ref = read_diag('_ref').sel(time=ds_proj.time)
        np.testing.assert_allclose(ds_proj.time, np.arange(ym, ye + 1))
        assert_close(ds_proj, ds_ref, geom_vars, rtol=1e-4)
        # the last year of the hydro output is always NaN
        odf_proj = ds_proj.isel(time=slice(0, -1))
        odf_ref = ds_ref.isel(time=slice(0, -1))
        assert_close(odf_proj, odf_ref, hydro_vars, rtol=1e-3)
        assert_close(odf_proj, odf_ref, [vn + '_monthly' for vn in hydro_vars
                                         if vn != 'on_area'], rtol=1e-3)
        for vn in hydro_vars:
            assert np.all(np.isfinite(odf_proj[vn]))
        # the projection is mass conserving and the melt components add up
        np.testing.assert_allclose(
            odf_proj['snowfall_on_glacier'].values -
            odf_proj['melt_on_glacier'].values,
            ds_proj['mass_kg'].values[1:] - ds_proj['mass_kg'].values[:-1])
        np.testing.assert_allclose(
            (odf_proj['snow_melt_on_glacier'] +
             odf_proj['firn_melt_on_glacier'] +
             odf_proj['ice_melt_on_glacier']).values,
            odf_proj['melt_on_glacier'].values)
        assert odf_proj['firn_melt_on_glacier'].sum() > 0

        # flowline diagnostics
        fl_vars = ['volume_m3', 'volume_ice_m3', 'volume_firn_m3',
                   'thickness_m', 'mass_kg', 'climatic_mb', 'dhdt']
        for fl_id in range(n_fls):
            with xr.open_dataset(
                    gdir.get_filepath('fl_diagnostics', filesuffix='_proj'),
                    group=f'fl_{fl_id}') as ds:
                ds_fl = ds.load()
            with xr.open_dataset(
                    gdir.get_filepath('fl_diagnostics', filesuffix='_ref'),
                    group=f'fl_{fl_id}') as ds:
                ds_fl_ref = ds.load().sel(time=ds_fl.time)
            # the first step has no climatic_mb and dhdt in the projection
            assert_close(ds_fl.isel(time=slice(1, None)),
                         ds_fl_ref.isel(time=slice(1, None)),
                         fl_vars, rtol=1e-3)
            assert np.any(ds_fl['climatic_mb'].isel(time=slice(1, None)) != 0)

        # --- monthly storage of the model geometry and diagnostics
        tasks.run_from_climate_data(
            gdir, init_model_filesuffix='_hist', store_monthly_step=True,
            store_model_geometry=True, store_fl_diagnostics=True,
            output_filesuffix='_proj_monthly', **proj_kwargs)
        ds_proj_m = read_diag('_proj_monthly')
        assert len(ds_proj_m.time) == (ye - ym) * 12 + 1
        assert_close(ds_proj_m.isel(time=slice(0, None, 12)), ds_ref,
                     ['volume_m3', 'mass_kg', 'mass_firn_kg'], rtol=1e-3)
        for fn in ['model_geometry', 'fl_diagnostics']:
            assert gdir.has_file(fn, filesuffix='_proj_monthly')

        # --- monthly mb_elev_feedback (not possible with run_with_hydro)
        # Here the flowline diagnostics revisit mass balance values of the
        # run: this works without use_previous_mbs, with and without restart
        ref_fb = tasks.run_from_climate_data(
            gdir, mb_model_class=sfc_class, ys=ys, ye=ye,
            mb_elev_feedback='monthly', store_fl_diagnostics=True,
            output_filesuffix='_ref_fb')
        tasks.run_from_climate_data(
            gdir, mb_model_class=sfc_class, ys=ys, ye=ym,
            mb_elev_feedback='monthly', output_filesuffix='_hist_fb',
            save_mb_model_state_filesuffix='_hist_fb')
        proj_fb = tasks.run_from_climate_data(
            gdir, init_model_filesuffix='_hist_fb',
            mb_elev_feedback='monthly', store_fl_diagnostics=True,
            output_filesuffix='_proj_fb', **proj_kwargs)
        for run in [ref_fb, proj_fb]:
            for mb_mod in run.mb_model.flowline_mb_models:
                # the models still refuse to go back in time after the run
                assert not mb_mod.use_previous_mbs
        for mb_mod in proj_fb.mb_model.flowline_mb_models:
            assert mb_mod.ys == ym
        ds_proj_fb = read_diag('_proj_fb')
        assert_close(ds_proj_fb, read_diag('_ref_fb').sel(time=ds_proj_fb.time),
                     geom_vars, rtol=1e-4)
        for fl_id in range(n_fls):
            with xr.open_dataset(
                    gdir.get_filepath('fl_diagnostics',
                                      filesuffix='_proj_fb'),
                    group=f'fl_{fl_id}') as ds:
                ds_fl = ds.load()
            with xr.open_dataset(
                    gdir.get_filepath('fl_diagnostics', filesuffix='_ref_fb'),
                    group=f'fl_{fl_id}') as ds:
                ds_fl_ref = ds.load().sel(time=ds_fl.time)
            assert_close(ds_fl.isel(time=slice(1, None)),
                         ds_fl_ref.isel(time=slice(1, None)),
                         ['thickness_m', 'climatic_mb', 'dhdt'], rtol=1e-3)
            assert np.any(ds_fl['climatic_mb'].isel(time=slice(1, None)) != 0)

    def test_sfc_type_mb_calibration_for_multiple_flowlines(self, hef_gdir):

        gdir = hef_gdir
        init_present_time_glacier(gdir)

        fls = gdir.read_store('inversion_flowlines')
        # make sure we are actually testing multiple flowlines
        assert len(fls) > 1

        df, mb_mod = massbalance.mb_calibration_from_scalar_mb(
            gdir, observations_filesuffix='_sfc_type_multi_fl',
            calibrate_param1='melt_f',
            ref_mb=0, ref_mb_years=(1970, 2001),
            write_to_gdir=False,
            return_mb_model=True,
            mb_model_class=massbalance.SfcTypeTIModel,
            ys=1970, use_previous_mbs=True,
        )

        assert isinstance(mb_mod, massbalance.MultipleFlowlineMassBalance)
        assert len(mb_mod.flowline_mb_models) == len(fls)
        for fl, mbmod in zip(fls, mb_mod.flowline_mb_models):
            # melt_f was correctly broadcast to every flowline mb model
            assert_allclose(mbmod.melt_f, df['melt_f'], rtol=1e-10)
            # each flowline mb model is bound to its own flowline's grid
            assert len(mbmod.buckets_grid_point_label) == fl.nx

        assert_allclose(mb_mod.melt_f, df['melt_f'], rtol=1e-10)
        assert mb_mod.filename == mb_mod.flowline_mb_models[0].filename
        assert (mb_mod.input_filesuffix ==
               mb_mod.flowline_mb_models[0].input_filesuffix)

        # the calibrated model reproduces the reference specific mb (0)
        smb = mb_mod.get_specific_mb(fls=fls, year=np.arange(1970, 2001))
        np.testing.assert_allclose(smb.mean(), 0, atol=1e-6)

    @pytest.mark.slow
    def test_sfc_type_mb_model_calib_dynamics(self, tmp_path):

        cfg.initialize()
        cfg.PATHS['working_dir'] = str(tmp_path)

        # sfc tracking only works with a single flowline
        gdir = workflow.init_glacier_directories(
            ['RGI60-11.00897'],  # Hintereisferner
            from_prepro_level=3, prepro_border=160,
            prepro_base_url='https://cluster.klima.uni-bremen.de/~oggm/'
                            'test_gdirs/oggm_v1.6/L3-L5_files/2023.1/'
                            'elev_bands/W5E5/')[0]

        # add daily climate
        tasks.process_gswp3_w5e5_data(gdir, daily=True)

        # data for calibration
        mbdf = gdir.get_ref_mb_data()['ANNUAL_BALANCE']
        ref_mb = mbdf.mean()
        ref_mb_period = f'{mbdf.index[0]}-01-01_{mbdf.index[-1] + 1}-01-01'
        # keep the temperature bias of the preprocessed directory (a
        # calibration starts from 0 otherwise)
        temp_bias = gdir.settings['temp_bias']

        # prepare settings for pure Daily and SfcTypeDaily
        ModelSettings(gdir, filesuffix='_daily', parent_filesuffix='')
        ModelSettings(gdir, filesuffix='_daily_sfc', parent_filesuffix='')

        # calibrate Daily
        massbalance.mb_calibration_from_scalar_mb(
            gdir, settings_filesuffix='_daily',
            observations_filesuffix='_daily',
            overwrite_gdir=True,
            ref_mb=ref_mb, ref_mb_period=ref_mb_period,
            temp_bias=temp_bias,
            calibrate_param1='prcp_fac',
            calibrate_param2='melt_f',
            calibrate_param3='temp_bias',
            mb_model_class=massbalance.DailyTIModel)

        df, mb_mod_calib = massbalance.mb_calibration_from_scalar_mb(
            gdir, settings_filesuffix='_daily_sfc',
            observations_filesuffix='_daily_sfc',
            overwrite_gdir=True,
            ref_mb=ref_mb, ref_mb_period=ref_mb_period,
            temp_bias=temp_bias,
            calibrate_param1='prcp_fac',
            calibrate_param2='melt_f',
            calibrate_param3='temp_bias',
            return_mb_model=True,
            mb_model_class=partial(massbalance.SfcTypeTIModel,
                                   mb_model_class=massbalance.DailyTIModel,
                                   ys=mbdf.index[0],  # this defines the year of the initial bucket
                                   ),
        )

        gdir.settings_filesuffix = '_daily'
        daily_settings = gdir.settings
        gdir.settings_filesuffix = '_daily_sfc'
        daily_sfc_settings = gdir.settings

        # including surface tracking increases the needed energy for melt, to
        # compensate for this we expect a smaller prcp_fac after calibration
        # (if the other parameters are the same)
        assert daily_settings['melt_f'] == daily_sfc_settings['melt_f']
        assert daily_settings['temp_bias'] == daily_sfc_settings['temp_bias']
        assert daily_settings['prcp_fac'] > daily_sfc_settings['prcp_fac']

        # test if buckets are the same after calibration and if we newly
        # initilize the model
        mb_mod_new = massbalance.SfcTypeTIModel(
            gdir, settings_filesuffix='_daily_sfc',
            mb_model_class=massbalance.DailyTIModel,
            ys=mbdf.index[0])
        # by calling one of the last years, all previous values need to be
        # computed as well
        mb_mod_new.get_specific_mb(
            fls=gdir.read_store('inversion_flowlines'), year=2019)
        assert mb_mod_calib.mb_buckets_year == mb_mod_new.mb_buckets_year
        np.testing.assert_allclose(mb_mod_calib.mb_buckets_np,
                                   mb_mod_new.mb_buckets_np)
        np.testing.assert_allclose(mb_mod_calib.climatic_mb.values,
                                   mb_mod_new.climatic_mb.values)
        np.testing.assert_allclose(mb_mod_calib.ice_mb.values,
                                   mb_mod_new.ice_mb.values)

        # now conduct two dynamic runs and compare
        tasks.run_from_climate_data(gdir, settings_filesuffix='_daily',
                                    mb_model_class=massbalance.DailyTIModel,
                                    climate_input_filesuffix='_daily',
                                    ys=1980, ye=2020,
                                    mb_elev_feedback='monthly',
                                    output_filesuffix='_daily')
        ds_daily = utils.compile_run_output(gdir, input_filesuffix='_daily')

        dyn_model = tasks.run_from_climate_data(
            gdir, settings_filesuffix='_daily_sfc',
            mb_model_class=partial(
                massbalance.SfcTypeTIModel,
                mb_model_class=massbalance.DailyTIModel,
                ys=mbdf.index[0]),
            climate_input_filesuffix='_daily',
            ys=1980, ye=2020,
            store_model_geometry=True, store_fl_diagnostics=True,
            store_monthly_step=True, mb_elev_feedback='monthly',
            include_mb_model_heights=False, include_firn_outputs=False,
            output_filesuffix='_daily_sfc')
        ds_daily_sfc = utils.compile_run_output(gdir,
                                                input_filesuffix='_daily_sfc')
        with xr.open_dataset(
                gdir.get_filepath('fl_diagnostics',
                                  filesuffix='_daily_sfc'),
                group=f'fl_0') as ds_fl_sfc:
            ds_fl_sfc = ds_fl_sfc.load()

        if do_plot:
            ds_daily.volume.plot(label='DailyTIModel')
            ds_daily_sfc.volume.plot(label='SfcTypeTIModel with DailyTIModel')
            plt.legend()
            plt.show()

        # including surface tracking we expect slower retreat as more energy is
        # needed to melt the input mass
        assert ds_daily.volume[-1] < ds_daily_sfc.volume[-1]

        # test for include mb_model_heights in dynamics
        dyn_model_elev = tasks.run_from_climate_data(
            gdir, settings_filesuffix='_daily_sfc',
            mb_model_class=partial(
                massbalance.SfcTypeTIModel,
                mb_model_class=massbalance.DailyTIModel,
                ys=mbdf.index[0]),
            climate_input_filesuffix='_daily',
            ys=1980, ye=2020,
            mb_elev_feedback='monthly',
            output_filesuffix='_daily_sfc_mb_elev',
            include_mb_model_heights=True,
        )
        ds_daily_sfc_elev = utils.compile_run_output(
            gdir, input_filesuffix='_daily_sfc_mb_elev')
        # test that including elevation feedback from mb_bucktes leads to larger
        # overall volume
        assert np.all(ds_daily_sfc_elev.volume - ds_daily_sfc.volume >= 0.)
        assert np.any(ds_daily_sfc_elev.volume - ds_daily_sfc.volume > 0.)

        # test firn outputs
        dyn_model_firn = tasks.run_from_climate_data(
            gdir, settings_filesuffix='_daily_sfc',
            mb_model_class=partial(
                massbalance.SfcTypeTIModel,
                mb_model_class=massbalance.DailyTIModel,
                ys=mbdf.index[0]),
            climate_input_filesuffix='_daily',
            ys=1980, ye=2020,
            store_model_geometry=True, store_fl_diagnostics=True,
            store_monthly_step=True, mb_elev_feedback='monthly',
            output_filesuffix='_daily_sfc_firn_output',
            include_firn_outputs=True, include_mb_model_heights=False,
        )
        ds_daily_sfc_firn = utils.compile_run_output(
            gdir, input_filesuffix='_daily_sfc_firn_output')
        with xr.open_dataset(
                gdir.get_filepath('fl_diagnostics',
                                  filesuffix='_daily_sfc_firn_output'),
                group=f'fl_0') as ds_fl_sfc_firn:
            ds_fl_sfc_firn = ds_fl_sfc_firn.load()

        # totals should be equal of ice + firn
        # glacier totals
        np.testing.assert_allclose(
            ds_daily_sfc_firn.mass_ice_kg + ds_daily_sfc_firn.mass_firn_kg,
            ds_daily_sfc_firn.mass_kg)
        np.testing.assert_allclose(
            ds_daily_sfc_firn.volume_ice + ds_daily_sfc_firn.volume_firn,
            ds_daily_sfc_firn.volume)
        # fl_diagnostics (float32 on disk)
        np.testing.assert_allclose(
            ds_fl_sfc_firn.mass_ice_kg + ds_fl_sfc_firn.mass_firn_kg,
            ds_fl_sfc_firn.mass_kg, rtol=1e-6)
        np.testing.assert_allclose(
            ds_fl_sfc_firn.volume_ice_m3 + ds_fl_sfc_firn.volume_firn_m3,
            ds_fl_sfc_firn.volume_m3, rtol=1e-6)
        np.testing.assert_allclose(
            ds_fl_sfc_firn.thickness_ice_m + ds_fl_sfc_firn.thickness_firn_m,
            ds_fl_sfc_firn.thickness_m, rtol=1e-6)

        # check firn density always larger then fresh snow
        snow_density = dyn_model_firn.mb_model.flowline_mb_models[0].snow_density
        # glacier totals
        assert np.all(
            ds_daily_sfc_firn.mass_firn_kg / ds_daily_sfc_firn.volume_firn >=
            snow_density)
        # fl_diagnostics
        fl_firn_density = ds_fl_sfc_firn.mass_firn_kg / ds_fl_sfc_firn.volume_firn_m3
        assert np.all(
            # deal with nan values
            np.where(np.isnan(fl_firn_density), snow_density, fl_firn_density) >=
            snow_density)

        # check max firn density inside of a plausible range, it can be larger
        # than ice density due to firn densification over time
        max_firn_density = 2000
        assert np.max(ds_daily_sfc_firn.mass_firn_kg /
                      ds_daily_sfc_firn.volume_firn) < max_firn_density
        assert np.max(np.where(np.isfinite(fl_firn_density),
                               fl_firn_density, 0)) < max_firn_density

        # check ice density always the same in dynamic model
        # glacier totals
        np.testing.assert_allclose(
            ds_daily_sfc_firn.mass_ice_kg / ds_daily_sfc_firn.volume_ice,
            dyn_model_firn.ice_density)
        # fl_diagnostics
        fl_ice_density = ds_fl_sfc_firn.mass_ice_kg / ds_fl_sfc_firn.volume_ice_m3
        # The file is float32: tiny volumes (practically zero) are subnormal
        # numbers with a few significant digits only, or zero.
        is_vol = ds_fl_sfc_firn.volume_ice_m3 > np.finfo(np.float32).tiny
        np.testing.assert_allclose(
            # deal with nan values and tiny volumes
            np.where(is_vol, fl_ice_density, dyn_model_firn.ice_density),
            dyn_model_firn.ice_density, rtol=1e-6)

        # current implementation: if firn output is not included set the total
        # to the ice values
        np.testing.assert_allclose(ds_daily_sfc.volume,
                                   ds_daily_sfc_firn.volume_ice)
        np.testing.assert_allclose(ds_daily_sfc.mass_kg,
                                   ds_daily_sfc_firn.mass_ice_kg)

        # test save_mb_model_state_filesuffix and mb_model_state_filesuffix

        # (a) Run historical period to 2010, saving MB state at the end
        dyn_model_hist = tasks.run_from_climate_data(
            gdir, settings_filesuffix='_daily_sfc',
            mb_model_class=partial(
                massbalance.SfcTypeTIModel,
                mb_model_class=massbalance.DailyTIModel,
                ys=mbdf.index[0]),
            climate_input_filesuffix='_daily',
            ys=1980, ye=2010,
            store_model_geometry=True,
            mb_elev_feedback='monthly',
            output_filesuffix='_daily_sfc_hist',
            save_mb_model_state_filesuffix='_hist_checkpoint')

        # saved file must exist
        assert gdir.has_file(
            'mb_model_state', filesuffix='_hist_checkpoint')

        # (b) Load the saved MultipleFlowlineMassBalance and verify bucket state
        mb_loaded = massbalance.MultipleFlowlineMassBalance.load_from_file(
            gdir, filesuffix='_hist_checkpoint')
        hist_mb_mod = dyn_model_hist.mb_model.flowline_mb_models[0]
        loaded_mb_mod = mb_loaded.flowline_mb_models[0]
        np.testing.assert_allclose(hist_mb_mod.mb_buckets_np,
                                   loaded_mb_mod.mb_buckets_np)
        assert hist_mb_mod.mb_buckets_year == loaded_mb_mod.mb_buckets_year
        # the MB history is not stored
        assert hist_mb_mod._current_index > 0
        assert loaded_mb_mod._current_index == 0

        # (c) Projection from the saved state using mb_model_state_filesuffix.
        # The bucket state is kept, there is no MB history, and the output
        # arrays are sized for 2010 to 2020.
        dyn_model_proj = tasks.run_from_climate_data(
            gdir, settings_filesuffix='_daily_sfc',
            climate_input_filesuffix='_daily',
            ys=2010, ye=2020,
            mb_elev_feedback='monthly',
            init_model_filesuffix='_daily_sfc_hist',
            output_filesuffix='_daily_sfc_proj',
            mb_model_state_filesuffix='_hist_checkpoint')

        # projection MB model starts from the saved state, without history
        proj_mb_mod = dyn_model_proj.mb_model.flowline_mb_models[0]
        assert proj_mb_mod.ys == int(hist_mb_mod.mb_buckets_year)
        # historical mb should cover the entire period provided
        # (ys + spinup_years to ye)
        assert hist_mb_mod._climatic_mb.shape[0] == (2020 - mbdf.index[0] +
                                                     proj_mb_mod.spinup_years) * 12
        # the projection only should start at ys = 2010
        assert proj_mb_mod._climatic_mb.shape[0] == (2020 - 2010) * 12

        # (d) Running the same projection twice from the same saved state must
        # give identical volume output
        dyn_model_proj2 = tasks.run_from_climate_data(
            gdir, settings_filesuffix='_daily_sfc',
            climate_input_filesuffix='_daily',
            ys=2010, ye=2020,
            mb_elev_feedback='monthly',
            init_model_filesuffix='_daily_sfc_hist',
            output_filesuffix='_daily_sfc_proj2',
            mb_model_state_filesuffix='_hist_checkpoint')

        ds_proj = utils.compile_run_output(
            gdir, input_filesuffix='_daily_sfc_proj')
        ds_proj2 = utils.compile_run_output(
            gdir, input_filesuffix='_daily_sfc_proj2')
        np.testing.assert_allclose(ds_proj.volume.values,
                                   ds_proj2.volume.values)

        # we should get the same when doing a continues run
        dyn_model_hist = tasks.run_from_climate_data(
            gdir, settings_filesuffix='_daily_sfc',
            mb_model_class=partial(
                massbalance.SfcTypeTIModel,
                mb_model_class=massbalance.DailyTIModel,
                ys=mbdf.index[0]),
            climate_input_filesuffix='_daily',
            ys=1980, ye=2020,
            store_model_geometry=True,
            mb_elev_feedback='monthly',
            output_filesuffix='_daily_sfc_continues_run',
            save_mb_model_state_filesuffix='_hist_continues_run')

        # a continues run should end up at the same volume at the end
        np.testing.assert_allclose(dyn_model_hist.volume_m3,
                                   ds_proj.volume.values[-1])

        # also snow buckets should be the same at the end
        continues_mb = massbalance.MultipleFlowlineMassBalance.load_from_file(
            gdir, filesuffix='_hist_continues_run')
        np.testing.assert_allclose(
            continues_mb.flowline_mb_models[0].mb_buckets_np,
            proj_mb_mod.mb_buckets_np, )

        # test run_with_hydro with both models
        gdir.settings_filesuffix = '_daily'
        gdir.settings['store_model_geometry'] = True
        tasks.run_with_hydro(
            run_task=run_from_climate_data, gdir=gdir,
            settings_filesuffix='_daily',
            mb_model_class=massbalance.DailyTIModel,
            climate_input_filesuffix='_daily', ys=1980, ye=2020,
            output_filesuffix='_daily_hydro')

        # for SfcTypeTIModel use_previous_mbs is set inside run_with_hydro,
        # because the stored mb values of the dynamical run are revisited
        gdir.settings_filesuffix = '_daily_sfc'
        gdir.settings['store_model_geometry'] = True
        tasks.run_with_hydro(
            run_task=run_from_climate_data,
            gdir=gdir, settings_filesuffix='_daily_sfc',
            mb_model_class=partial(
                massbalance.SfcTypeTIModel,
                mb_model_class=massbalance.DailyTIModel,
                ys=mbdf.index[0]),
            climate_input_filesuffix='_daily',
            store_monthly_hydro=True,
            ys=1980, ye=2020,
            output_filesuffix='_daily_sfc_hydro')

        # without surface type tracking the melt components are NaN
        with xr.open_dataset(
                gdir.get_filepath('model_diagnostics',
                                  filesuffix='_daily_hydro')) as ds:
            ds_hydro = ds.load()
        for vn in ['snow_melt_on_glacier', 'firn_melt_on_glacier',
                   'ice_melt_on_glacier']:
            assert np.all(np.isnan(ds_hydro[vn]))

        with xr.open_dataset(
                gdir.get_filepath('model_diagnostics',
                                  filesuffix='_daily_sfc_hydro')) as ds:
            ds_hydro_sfc = ds.load()

        # the last year of the hydro output is always NaN
        odf_sfc = ds_hydro_sfc.isel(time=slice(0, -1))

        # after the corrections the hydro output is mass conserving: the
        # on-glacier mass balance corresponds to the total mass change of the
        # dynamical run (incl. snow and firn buckets)
        np.testing.assert_allclose(
            odf_sfc['snowfall_on_glacier'].values -
            odf_sfc['melt_on_glacier'].values,
            ds_hydro_sfc['mass_kg'].values[1:] -
            ds_hydro_sfc['mass_kg'].values[:-1])

        # with surface type tracking the melt components sum up to the total
        # on-glacier melt, annually and monthly
        melt_sum = (odf_sfc['snow_melt_on_glacier'] +
                    odf_sfc['firn_melt_on_glacier'] +
                    odf_sfc['ice_melt_on_glacier'])
        np.testing.assert_allclose(melt_sum.values,
                                   odf_sfc['melt_on_glacier'].values)
        melt_sum_monthly = (odf_sfc['snow_melt_on_glacier_monthly'] +
                            odf_sfc['firn_melt_on_glacier_monthly'] +
                            odf_sfc['ice_melt_on_glacier_monthly'])
        np.testing.assert_allclose(melt_sum_monthly.values,
                                   odf_sfc['melt_on_glacier_monthly'].values,
                                   atol=1e-6)

        # all components are non-negative and each surface type contributes
        # some melt over the entire period
        for vn in ['snow_melt_on_glacier', 'firn_melt_on_glacier',
                   'ice_melt_on_glacier']:
            assert np.all(odf_sfc[vn].values >= 0)
            assert odf_sfc[vn].sum() > 0

        # most of the melt should come from snow and ice, firn melt is the
        # smallest contribution
        assert (odf_sfc['firn_melt_on_glacier'].sum() <
                odf_sfc['snow_melt_on_glacier'].sum())
        assert (odf_sfc['firn_melt_on_glacier'].sum() <
                odf_sfc['ice_melt_on_glacier'].sum())

        if do_plot:
            def plot_runoff(filesuffix, title):
                with xr.open_dataset(
                        gdir.get_filepath('model_diagnostics',
                                          filesuffix=filesuffix)) as ds:
                    ds = ds.isel(time=slice(0, -1)).load()
                sel_vars = [v for v in ds.variables
                            if 'month_2d' not in ds[v].dims]
                df_annual = ds[sel_vars].to_dataframe()
                runoff_vars = ['melt_off_glacier', 'melt_on_glacier',
                               'liq_prcp_off_glacier', 'liq_prcp_on_glacier']
                df_runoff = df_annual[runoff_vars] * 1e-9
                df_runoff = df_runoff.rolling(6, center=True,
                                              min_periods=1).mean()

                f, ax = plt.subplots(figsize=(10, 6))
                df_runoff.plot.area(ax=ax); plt.xlabel('Years');
                plt.ylabel('Runoff (Mt)'); plt.title(title);
                plt.show()

            plot_runoff('_daily_hydro', 'DailyTIModel')
            plot_runoff('_daily_sfc_hydro', 'SfcTypeTIModel with DailyTIModel')

        # test sfc_type model with dynamic melt_f calibration
        dyn_models = workflow.execute_entity_task(
            tasks.run_dynamic_melt_f_calibration,
            gdir,
            # the run_* tasks don't return their model through the workflow
            # per default (memory), here we do want it for the checks below
            return_value=True,
            ys=1979,
            ye=gdir.get_climate_info()['baseline_yr_1'] + 1,
            ignore_errors=True,
            ref_mb_err_scaling_factor=0.2,
            maxiter=5,
            mb_model_class=massbalance.SfcTypeTIModel,
            save_mb_model_state_filesuffix='_spinup_historical',
            kwargs_run_function={'maxiter': 5},
            output_filesuffix='_spinup_historical',
        )
        # if the above runs without an error it is fine, but still check a few
        # things
        assert isinstance(dyn_models[0].volume_m3, float)
        assert gdir.get_diagnostics()['used_spinup_option'] in [
            'dynamic melt_f calibration (full success)',
            # 'dynamic melt_f calibration (part success)',
            # 'dynamic spinup only',
        ]

        # check that the mb model state was saved
        assert gdir.has_file('mb_model_state', filesuffix='_spinup_historical')
        mb_model = (massbalance.MultipleFlowlineMassBalance.load_from_file(
            gdir,
            filesuffix='_spinup_historical', ))
        # check that the finally snow bucktes contain some values
        firn_thick = mb_model.flowline_mb_models[-1].columns_thickness_m
        assert np.all(np.isfinite(firn_thick))
        assert np.any(firn_thick > 0)  # at least some should be > 0
        assert np.all(firn_thick >= 0)

    @pytest.mark.slow
    def test_sfc_type_mass_conservation(self, hef_gdir):
        from oggm.core.flowline import MassConservationChecker

        gdir = hef_gdir
        tasks.process_gswp3_w5e5_data(gdir, output_filesuffix='_monthly')
        init_present_time_glacier(gdir)

        # SfcTypeTIModel only supports a single flowline; start from zero ice
        # so that total_mass (accumulated MB) equals final volume_m3
        fl = copy.deepcopy(gdir.read_store('model_flowlines')[-1])
        fl.thick = fl.thick * 0.
        fls = [fl]

        def make_mb_mod():
            return massbalance.SfcTypeTIModel(
                gdir,
                settings_filesuffix='',
                fl=fls[0],
                mb_model_class=massbalance.MonthlyTIModel,
                input_filesuffix='_monthly',
                ys=1950,
                use_previous_mbs=True,
                climate_resolution='monthly',
                aging_frequency='monthly',
                check_calib_params=False,
            )

        model = MassConservationChecker(
            fls, mb_model=make_mb_mod(), y0=1950,
            mb_elev_feedback='annual',
            include_mb_model_heights=False,
        )
        # dynamic run for 70 years
        model.run_until(2020)
        assert_allclose(model.total_mass, model.volume_ice_m3, rtol=1e-3)

        # same check with bucket heights included in elevation feedback
        model_elev = MassConservationChecker(
            fls, mb_model=make_mb_mod(), y0=1950,
            mb_elev_feedback='annual',
            include_mb_model_heights=True,
        )
        # dynamic run for 70 years
        model_elev.run_until(2020)
        assert_allclose(model_elev.total_mass, model_elev.volume_ice_m3, rtol=1e-3)

    def test_constant_mb_model(self, hef_gdir):

        rho = cfg.PARAMS['ice_density']

        gdir = hef_gdir
        init_present_time_glacier(gdir)

        h, w = gdir.get_inversion_flowline_hw()

        # We calibrate to zero
        df = massbalance.mb_calibration_from_scalar_mb(gdir,
                                                       observations_filesuffix='_constant',
                                                       calibrate_param1='temp_bias',
                                                       ref_mb=0,
                                                       ref_mb_years=(1970, 2001),
                                                       write_to_gdir=False)

        cmb_mod = massbalance.ConstantMassBalance(gdir,
                                                  melt_f=df['melt_f'],
                                                  temp_bias=df['temp_bias'],
                                                  prcp_fac=df['prcp_fac'],
                                                  y0=1985)
        ombh = cmb_mod.get_annual_mb(h) * SEC_IN_YEAR * rho
        otmb = np.average(ombh, weights=w)
        np.testing.assert_allclose(0., otmb, atol=0.2)

        mb_mod = massbalance.ConstantMassBalance(gdir, y0=2002 - 15)
        nmbh = mb_mod.get_annual_mb(h) * SEC_IN_YEAR * rho
        ntmb = np.average(nmbh, weights=w)

        assert ntmb < otmb

        if do_plot:  # pragma: no cover
            plt.plot(h, ombh, 'o', label='zero')
            plt.plot(h, nmbh, 'o', label='today')
            plt.legend()
            plt.show()

        orig_bias = cmb_mod.temp_bias
        cmb_mod.temp_bias = orig_bias + 1
        biasombh = cmb_mod.get_annual_mb(h) * SEC_IN_YEAR * rho
        biasotmb = np.average(biasombh, weights=w)
        assert biasotmb < (otmb - 500)

        cmb_mod.temp_bias = orig_bias
        nobiasombh = cmb_mod.get_annual_mb(h) * SEC_IN_YEAR * rho
        nobiasotmb = np.average(nobiasombh, weights=w)
        np.testing.assert_allclose(0, nobiasotmb, atol=0.2)

        months = np.arange(12)
        monthly_1 = months * 0.
        monthly_2 = months * 0.
        monthly_3 = months * 0.
        for m in months:
            yr = utils.date_to_floatyear(0, m + 1)
            cmb_mod.temp_bias = orig_bias
            tmp = cmb_mod.get_monthly_mb(h, yr) * SEC_IN_MONTH * rho
            monthly_1[m] = np.average(tmp, weights=w)
            cmb_mod.temp_bias = orig_bias + 1
            tmp = cmb_mod.get_monthly_mb(h, yr) * SEC_IN_MONTH * rho
            monthly_2[m] = np.average(tmp, weights=w)
            cmb_mod.temp_bias = [orig_bias] * 6 + [orig_bias + 1] + [orig_bias] * 5
            cmb_mod.prcp_fac = [10] * 3 + [2.5] * 9  # This adds solid precip in win
            tmp = cmb_mod.get_monthly_mb(h, yr) * SEC_IN_MONTH * rho
            monthly_3[m] = np.average(tmp, weights=w)
            cmb_mod.prcp_fac = 2.5

        if do_plot:  # pragma: no cover
            plt.plot(monthly_1, '-', label='Normal')
            plt.plot(monthly_2, '-', label='Temp bias')
            plt.plot(monthly_3, '-', label='Temp bias monthly')
            plt.legend()
            plt.show()

        # check that the winter months are close but summer months no
        np.testing.assert_allclose(monthly_1[:4], monthly_2[:4], atol=1)
        assert np.mean(monthly_3[:4]) > (np.mean(monthly_1[:4]) + 100)
        assert monthly_3[6] == monthly_2[6]
        assert monthly_3[7] != monthly_2[7]

        # Climate info
        h = np.sort(h)
        cmb_mod = massbalance.ConstantMassBalance(gdir,
                                                  melt_f=df['melt_f'],
                                                  temp_bias=df['temp_bias'],
                                                  prcp_fac=df['prcp_fac'],
                                                  y0=1985)
        t, tm, p, ps = cmb_mod.get_annual_climate(h)

        # Simple sanity checks
        assert np.all(np.diff(t) <= 0)
        assert np.all(np.diff(tm) <= 0)
        assert np.all(np.diff(p) == 0)
        assert np.all(np.diff(ps) >= 0)

        if do_plot:  # pragma: no cover
            f, axs = plt.subplots(1, 3, figsize=(9, 3))
            axs = axs.flatten()
            axs[0].plot(h, t, label='Temp')
            axs[0].legend()
            axs[1].plot(h, tm, label='TempMelt')
            axs[1].legend()
            axs[2].plot(h, p, label='Prcp')
            axs[2].plot(h, ps, label='SolidPrcp')
            axs[2].legend()
            plt.tight_layout()
            plt.show()

        # ELA
        elah = cmb_mod.get_ela()
        t, tm, p, ps = cmb_mod.get_annual_climate([elah])
        mb = ps - cmb_mod.mbmod.melt_f * tm
        # not perfect because of time/months/zinterp issues
        np.testing.assert_allclose(mb, 0, atol=0.2)

    def test_random_mb(self, hef_gdir):

        gdir = hef_gdir
        init_present_time_glacier(gdir)

        ref_mod = massbalance.ConstantMassBalance(gdir, y0=1985)
        mb_mod = massbalance.RandomMassBalance(gdir, seed=10, y0=1985)

        h, w = gdir.get_inversion_flowline_hw()

        ref_mbh = ref_mod.get_annual_mb(h, None) * SEC_IN_YEAR

        # two years shouldn't be equal
        r_mbh1 = mb_mod.get_annual_mb(h, 1) * SEC_IN_YEAR
        r_mbh2 = mb_mod.get_annual_mb(h, 2) * SEC_IN_YEAR
        assert not np.all(np.allclose(r_mbh1, r_mbh2))

        # the same year should be equal
        r_mbh1 = mb_mod.get_annual_mb(h, 1) * SEC_IN_YEAR
        r_mbh2 = mb_mod.get_annual_mb(h, 1) * SEC_IN_YEAR
        np.testing.assert_allclose(r_mbh1, r_mbh2)

        # After many trials the mb should be close to the same
        ny = 2000
        yrs = np.arange(ny)
        r_mbh = 0.
        mbts = yrs * 0.
        for i, yr in enumerate(yrs):
            mbts[i] = mb_mod.get_specific_mb(h, w, year=yr)
            assert isinstance(mbts[i], float)
            r_mbh += mb_mod.get_annual_mb(h, yr) * SEC_IN_YEAR
        r_mbh /= ny
        np.testing.assert_allclose(ref_mbh, r_mbh, atol=0.2)
        elats = mb_mod.get_ela(yrs[:200])
        assert np.corrcoef(mbts[:200], elats)[0, 1] < -0.95

        mb_mod.temp_bias = -0.5
        r_mbh_b = 0.
        for yr in yrs:
            r_mbh_b += mb_mod.get_annual_mb(h, yr) * SEC_IN_YEAR
        r_mbh_b /= ny
        assert np.mean(r_mbh) < np.mean(r_mbh_b)

        # Compare sigma from real climate and mine
        mb_ref = massbalance.MonthlyTIModel(gdir)
        mb_mod = massbalance.RandomMassBalance(gdir, y0=2002 - 15,
                                               seed=10)
        mb_ts = []
        mb_ts2 = []
        yrs = np.arange(1972, 2003, 1)
        for yr in yrs:
            mb_ts.append(np.average(mb_ref.get_annual_mb(h, yr) * SEC_IN_YEAR,
                                    weights=w))
            mb_ts2.append(np.average(mb_mod.get_annual_mb(h, yr) * SEC_IN_YEAR,
                                     weights=w))
        np.testing.assert_allclose(np.std(mb_ts), np.std(mb_ts2), rtol=0.15)

        # Monthly
        time = pd.date_range('1/1/1972', periods=31 * 12, freq='MS')
        yrs = utils.date_to_floatyear(time.year, time.month)

        ref_mb = np.zeros(12)
        my_mb = np.zeros(12)
        for yr, m in zip(yrs, time.month):
            ref_mb[m - 1] += np.average(mb_ref.get_monthly_mb(h, yr) *
                                        SEC_IN_MONTH, weights=w)
            my_mb[m - 1] += np.average(mb_mod.get_monthly_mb(h, yr) *
                                       SEC_IN_MONTH, weights=w)
        my_mb = my_mb / 31
        ref_mb = ref_mb / 31
        assert utils.rmsd(ref_mb, my_mb) < 0.1

        # Prescribe MB
        pdf = pd.Series(index=mb_mod._state_yr.keys(), data=mb_mod._state_yr.values())
        p_mod = massbalance.RandomMassBalance(gdir, prescribe_years=pdf)

        mb_ts = []
        mb_ts2 = []
        yrs = np.arange(1972, 2003, 1)
        for yr in yrs:
            mb_ts.append(np.average(mb_mod.get_annual_mb(h, yr) * SEC_IN_YEAR,
                                    weights=w))
            mb_ts2.append(np.average(p_mod.get_annual_mb(h, yr) * SEC_IN_YEAR,
                                     weights=w))
        np.testing.assert_allclose(mb_ts, mb_ts2)

    def test_random_mb_unique(self, hef_gdir):

        gdir = hef_gdir
        init_present_time_glacier(gdir)

        ref_mod = massbalance.ConstantMassBalance(gdir,
                                                  y0=2002 - 15,
                                                  halfsize=15)
        mb_mod = massbalance.RandomMassBalance(gdir, seed=10,
                                               y0=2002 - 15,
                                               unique_samples=True,
                                               halfsize=15)
        mb_mod2 = massbalance.RandomMassBalance(gdir, seed=20,
                                                y0=2002 - 15,
                                                unique_samples=True,
                                                halfsize=15)
        mb_mod3 = massbalance.RandomMassBalance(gdir, seed=20,
                                                y0=2002 - 15,
                                                unique_samples=True,
                                                halfsize=15)

        h, w = gdir.get_inversion_flowline_hw()

        ref_mbh = ref_mod.get_annual_mb(h, None) * SEC_IN_YEAR

        # the same year should be equal
        r_mbh1 = mb_mod.get_annual_mb(h, 1) * SEC_IN_YEAR
        r_mbh2 = mb_mod.get_annual_mb(h, 1) * SEC_IN_YEAR
        np.testing.assert_allclose(r_mbh1, r_mbh2)

        # test 31 years (2*halfsize +1)
        ny = 31
        yrs = np.arange(ny)
        mbts = yrs * 0.
        r_mbh = 0.
        r_mbh2 = 0.
        r_mbh3 = 0.

        mb_mod3.temp_bias = -0.5
        annual_previous = -999.
        for i, yr in enumerate(yrs):
            # specific mass balance
            mbts[i] = mb_mod.get_specific_mb(h, w, year=yr)

            # annual mass balance
            annual = mb_mod.get_annual_mb(h, yr) * SEC_IN_YEAR

            # annual mass balance must be different than the previous one
            assert not np.all(np.allclose(annual, annual_previous))

            # sum over all years should be equal to ref_mbh
            r_mbh += annual
            r_mbh2 += mb_mod2.get_annual_mb(h, yr) * SEC_IN_YEAR

            # mass balance with temperature bias
            r_mbh3 += mb_mod3.get_annual_mb(h, yr) * SEC_IN_YEAR

            annual_previous = annual

        r_mbh /= ny
        r_mbh2 /= ny
        r_mbh3 /= ny

        # test sums
        np.testing.assert_allclose(ref_mbh, r_mbh, atol=0.02)
        np.testing.assert_allclose(r_mbh, r_mbh2, atol=0.02)

        # test uniqueness
        # size
        assert (len(list(mb_mod._state_yr.values())) ==
                np.unique(list(mb_mod._state_yr.values())).size)
        # size2
        assert (len(list(mb_mod2._state_yr.values())) ==
                np.unique(list(mb_mod2._state_yr.values())).size)
        # state years 1 vs 2
        assert (np.all(np.unique(list(mb_mod._state_yr.values())) ==
                       np.unique(list(mb_mod2._state_yr.values()))))
        # state years 1 vs reference model
        assert (np.all(np.unique(list(mb_mod._state_yr.values())) ==
                       ref_mod.years))

        # test ela vs specific mb
        elats = mb_mod.get_ela(yrs[:200])
        assert np.corrcoef(mbts[:200], elats)[0, 1] < -0.95

        # test mass balance with temperature bias
        assert np.mean(r_mbh) < np.mean(r_mbh3)

    def test_uncertain_mb(self, hef_gdir):

        gdir = hef_gdir

        ref_mod = massbalance.ConstantMassBalance(gdir, y0=2002-15)

        # only change bias: this works as before
        mb_mod = massbalance.UncertainMassBalance(ref_mod,
                                                  rdn_temp_bias_sigma=0,
                                                  rdn_prcp_fac_sigma=0,
                                                  rdn_bias_sigma=100)
        yrs = np.arange(100)
        h, w = gdir.get_inversion_flowline_hw()
        ref_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        unc_mb = mb_mod.get_specific_mb(h, w, year=yrs)
        check_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        assert_allclose(ref_mb, check_mb)
        assert np.std(unc_mb) > 50

        mb_mod = massbalance.UncertainMassBalance(ref_mod)
        ref_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        temp_1 = ref_mod.mbmod.temp.copy()
        unc_mb = mb_mod.get_specific_mb(h, w, year=yrs)
        temp_2 = ref_mod.mbmod.temp.copy()
        check_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        temp_3 = ref_mod.mbmod.temp.copy()
        unc2_mb = mb_mod.get_specific_mb(h, w, year=yrs)

        assert_allclose(temp_1, temp_2)
        assert_allclose(temp_1, temp_3)
        assert_allclose(ref_mb, check_mb)
        assert_allclose(unc_mb, unc2_mb)
        assert np.std(unc_mb) > 50

        mb_mod = massbalance.UncertainMassBalance(ref_mod,
                                                  rdn_temp_bias_sigma=0.1,
                                                  rdn_prcp_fac_sigma=0,
                                                  rdn_bias_sigma=0)
        ref_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        unc_mb = mb_mod.get_specific_mb(h, w, year=yrs)
        check_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        assert_allclose(ref_mb, check_mb)
        assert np.std(unc_mb) > 50

        mb_mod = massbalance.UncertainMassBalance(ref_mod,
                                                  rdn_temp_bias_sigma=0,
                                                  rdn_prcp_fac_sigma=0.1,
                                                  rdn_bias_sigma=0)
        ref_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        unc_mb = mb_mod.get_specific_mb(h, w, year=yrs)
        check_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        assert_allclose(ref_mb, check_mb)
        assert np.std(unc_mb) > 50

        # Other MBs
        ref_mod = massbalance.MonthlyTIModel(gdir)
        mb_mod = massbalance.UncertainMassBalance(ref_mod)

        yrs = np.arange(100) + 1901
        ref_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        unc_mb = mb_mod.get_specific_mb(h, w, year=yrs)
        check_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        unc2_mb = mb_mod.get_specific_mb(h, w, year=yrs)

        assert_allclose(ref_mb, check_mb)
        assert_allclose(unc_mb, unc2_mb)
        assert np.std(unc_mb - ref_mb) > 50
        assert np.corrcoef(ref_mb, unc_mb)[0, 1] > 0.5

        # Other MBs
        ref_mod = massbalance.RandomMassBalance(gdir, y0=2002-15)
        mb_mod = massbalance.UncertainMassBalance(ref_mod)

        yrs = np.arange(100) + 1901
        ref_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        unc_mb = mb_mod.get_specific_mb(h, w, year=yrs)
        check_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        unc2_mb = mb_mod.get_specific_mb(h, w, year=yrs)

        assert_allclose(ref_mb, check_mb)
        assert_allclose(unc_mb, unc2_mb)
        assert np.std(unc_mb - ref_mb) > 50
        assert np.corrcoef(ref_mb, unc_mb)[0, 1] > 0.5

        # do the same but with larger _sigma:
        mb_mod = massbalance.UncertainMassBalance(ref_mod,
                                                  rdn_temp_bias_sigma=1)
        ref_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        temp_1 = ref_mod.mbmod.temp.copy()
        unc_mb = mb_mod.get_specific_mb(h, w, year=yrs)
        temp_2 = ref_mod.mbmod.temp.copy()
        check_mb = ref_mod.get_specific_mb(h, w, year=yrs)
        temp_3 = ref_mod.mbmod.temp.copy()
        unc2_mb = mb_mod.get_specific_mb(h, w, year=yrs)
        assert_allclose(temp_1, temp_2)
        assert_allclose(temp_1, temp_3)
        assert_allclose(ref_mb, check_mb)
        assert_allclose(unc_mb, unc2_mb)
        assert np.std(unc_mb) > 50

    def get_performance(self, gdir, model, start_year=1901, end_year=2002,
                        **kwargs) -> float:
        """Get model performance for monthly MB."""
        h, w = gdir.get_inversion_flowline_hw()
        # Climate period, 10 day timestep
        yrs = np.arange(start_year, end_year, 10 / 365)
        start_time = time.time()
        mb = model(gdir, **kwargs)
        for yr in yrs:
            mb.get_monthly_mb(h, yr)
        elapsed = time.time() - start_time

        return elapsed

    def test_get_performance(self, hef_gdir):
        gdir = hef_gdir
        init_present_time_glacier(gdir)
        t_01 = self.get_performance(
            gdir=gdir, model=massbalance.ConstantMassBalance, y0=2002 - 15
        )
        assert isinstance(t_01, float)

    @pytest.mark.usefixtures('hef_daily_data')
    def test_mb_performance(self, hef_gdir):

        gdir = hef_gdir
        init_present_time_glacier(gdir)

        # models
        y0 = 2002 - 15
        t1 = self.get_performance(
            gdir=gdir, model=massbalance.ConstantMassBalance, y0=y0)
        t2 = self.get_performance(gdir=gdir, model=massbalance.MonthlyTIModel)
        t3 = self.get_performance(
            gdir=gdir, model=massbalance.DailyTIModel, check_calib_params=False)

        try:
            # not faster as two and a half times t2
            assert t1 >= (t2 / 2.5)
            # daily is a bit slower
            assert t2 >= (t3 / 2.5)
        except AssertionError:
            # no big deal
            pytest.skip('Allowed failure')


@pytest.mark.test_env("models_dynamics")
class TestModelFlowlines():

    def test_rectangular(self):
        map_dx = 100.
        dx = 1.
        nx = 200
        coords = np.arange(0, nx - 0.5, 1)
        line = shpg.LineString(np.vstack([coords, coords * 0.]).T)

        bed_h = np.linspace(3000, 1000, nx)
        surface_h = bed_h + 100
        surface_h[:20] += 50
        surface_h[-20:] -= 100
        widths = bed_h * 0. + 20
        widths[:30] = 40
        widths[-30:] = 10
        ref_l = 18000

        rec = RectangularBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                     surface_h=surface_h, bed_h=bed_h,
                                     widths=widths)

        assert np.all([s == 'rectangular' for s in rec.shape_str])

        thick = surface_h - bed_h
        widths_m = widths * map_dx
        section = thick * widths_m
        vol_m3 = thick * map_dx * widths_m
        area_m2 = map_dx * widths_m
        area_m2[thick == 0] = 0

        assert_allclose(rec.thick, thick)
        assert_allclose(rec.widths, widths)
        assert_allclose(rec.widths_m, widths_m)
        assert_allclose(rec.section, section)
        assert_allclose(rec.area_m2, area_m2.sum())
        assert_allclose(rec.volume_m3, vol_m3.sum())
        assert_allclose(rec.length_m, ref_l)

        # We set something and everything stays same
        rec.thick = thick
        assert_allclose(rec.thick, thick)
        assert_allclose(rec.surface_h, surface_h)
        assert_allclose(rec.widths, widths)
        assert_allclose(rec.widths_m, widths_m)
        assert_allclose(rec.section, section)
        assert_allclose(rec.area_m2, area_m2.sum())
        assert_allclose(rec.volume_m3, vol_m3.sum())
        assert_allclose(rec.length_m, ref_l)
        rec.section = section
        assert_allclose(rec.thick, thick)
        assert_allclose(rec.surface_h, surface_h)
        assert_allclose(rec.widths, widths)
        assert_allclose(rec.widths_m, widths_m)
        assert_allclose(rec.section, section)
        assert_allclose(rec.area_m2, area_m2.sum())
        assert_allclose(rec.volume_m3, vol_m3.sum())
        assert_allclose(rec.length_m, ref_l)
        rec.surface_h = surface_h
        assert_allclose(rec.thick, thick)
        assert_allclose(rec.surface_h, surface_h)
        assert_allclose(rec.widths, widths)
        assert_allclose(rec.widths_m, widths_m)
        assert_allclose(rec.section, section)
        assert_allclose(rec.area_m2, area_m2.sum())
        assert_allclose(rec.volume_m3, vol_m3.sum())
        assert_allclose(rec.length_m, ref_l)

        # More adventurous
        rec.section = section / 2
        assert_allclose(rec.thick, thick / 2)
        assert_allclose(rec.widths, widths)
        assert_allclose(rec.widths_m, widths_m)
        assert_allclose(rec.section, section / 2)
        assert_allclose(rec.area_m2, area_m2.sum())
        assert_allclose(rec.volume_m3, (vol_m3 / 2).sum())

        # Water level
        rec = RectangularBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                     surface_h=surface_h, bed_h=bed_h,
                                     widths=widths, water_level=0)
        assert rec.volume_bsl_km3 == 0
        assert rec.volume_bwl_km3 == 0

        rec = RectangularBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                     surface_h=surface_h, bed_h=bed_h,
                                     widths=widths, water_level=5000)
        assert rec.volume_bsl_km3 == 0
        assert rec.volume_bwl_km3 == rec.volume_km3

    def test_trapeze_mixed_rec(self):

        # Special case of lambda = 0

        map_dx = 100.
        dx = 1.
        nx = 200
        coords = np.arange(0, nx - 0.5, 1)
        line = shpg.LineString(np.vstack([coords, coords * 0.]).T)

        bed_h = np.linspace(3000, 1000, nx)
        surface_h = bed_h + 100
        surface_h[:20] += 50
        surface_h[-20:] -= 80
        widths = bed_h * 0. + 20
        widths[:30] = 40
        widths[-30:] = 10

        lambdas = bed_h * 0.
        is_trap = np.ones(len(lambdas), dtype=bool)

        # tests
        thick = surface_h - bed_h
        widths_m = widths * map_dx
        section = thick * widths_m
        vol_m3 = thick * map_dx * widths_m
        area_m2 = map_dx * widths_m
        area_m2[thick == 0] = 0

        rec1 = TrapezoidalBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                      surface_h=surface_h,
                                      bed_h=bed_h, widths=widths,
                                      lambdas=lambdas)

        rec2 = MixedBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                surface_h=surface_h, bed_h=bed_h,
                                section=section, bed_shape=lambdas,
                                is_trapezoid=is_trap, lambdas=lambdas)

        assert np.all([s == 'trapezoid' for s in rec1.shape_str])

        recs = [rec1, rec2]
        for rec in recs:
            assert_allclose(rec.thick, thick)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, vol_m3.sum())

            # We set something and everything stays same
            rec.thick = thick
            assert_allclose(rec.thick, thick)
            assert_allclose(rec.surface_h, surface_h)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, vol_m3.sum())
            rec.section = section
            assert_allclose(rec.thick, thick)
            assert_allclose(rec.surface_h, surface_h)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, vol_m3.sum())
            rec.surface_h = surface_h
            assert_allclose(rec.thick, thick)
            assert_allclose(rec.surface_h, surface_h)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, vol_m3.sum())

            # More adventurous
            rec.section = section / 2
            assert_allclose(rec.thick, thick / 2)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section / 2)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, (vol_m3 / 2).sum())

    def test_trapeze_mixed_lambda1(self):

        # Real lambdas

        map_dx = 100.
        dx = 1.
        nx = 200
        coords = np.arange(0, nx - 0.5, 1)
        line = shpg.LineString(np.vstack([coords, coords * 0.]).T)

        bed_h = np.linspace(3000, 1000, nx)
        surface_h = bed_h + 100
        surface_h[:20] += 50
        surface_h[-20:] -= 80
        widths_0 = bed_h * 0. + 20
        widths_0[:30] = 40
        widths_0[-30:] = 10

        lambdas = bed_h * 0. + 1

        # tests
        thick = surface_h - bed_h
        widths_m = widths_0 * map_dx + lambdas * thick
        widths = widths_m / map_dx
        section = thick * (widths_0 * map_dx + widths_m) / 2
        vol_m3 = section * map_dx
        area_m2 = map_dx * widths_m
        area_m2[thick == 0] = 0

        is_trap = np.ones(len(lambdas), dtype=bool)

        rec1 = TrapezoidalBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                      surface_h=surface_h,
                                      bed_h=bed_h, widths=widths,
                                      lambdas=lambdas)

        rec2 = MixedBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                surface_h=surface_h, bed_h=bed_h,
                                section=section, bed_shape=lambdas,
                                is_trapezoid=is_trap, lambdas=lambdas)

        recs = [rec1, rec2]
        for rec in recs:
            assert_allclose(rec.thick, thick)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, vol_m3.sum())

            # We set something and everything stays same
            rec.thick = thick
            assert_allclose(rec.thick, thick)
            assert_allclose(rec.surface_h, surface_h)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, vol_m3.sum())
            rec.section = section
            assert_allclose(rec.thick, thick)
            assert_allclose(rec.surface_h, surface_h)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, vol_m3.sum())
            rec.surface_h = surface_h
            assert_allclose(rec.thick, thick)
            assert_allclose(rec.surface_h, surface_h)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, vol_m3.sum())

    def test_parab_conserves_shape(self):

        # Real parabolas
        map_dx = 100.
        dx = 1.
        nx = 200
        coords = np.arange(0, nx - 0.5, 1)
        line = shpg.LineString(np.vstack([coords, coords * 0.]).T)

        bed_h = np.linspace(3000, 1000, nx)
        surface_h = bed_h + 100
        surface_h[:20] += 50
        surface_h[-20:] -= 80

        shapes = bed_h * 0. + 0.003
        shapes[:30] = 0.002
        shapes[-30:] = 0.004

        # tests
        thick = surface_h - bed_h
        widths_m = np.sqrt(4 * thick / shapes)
        area_m2 = map_dx * widths_m
        area_m2[thick == 0] = 0

        fl = ParabolicBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                  surface_h=surface_h, bed_h=bed_h,
                                  bed_shape=shapes)

        fl2 = MixedBedFlowline(line=line, dx=dx, map_dx=map_dx,
                               surface_h=surface_h, bed_h=bed_h,
                               section=fl.section, bed_shape=shapes,
                               lambdas=np.zeros(len(shapes)),
                               is_trapezoid=np.zeros(len(shapes)).astype(bool))

        assert np.all([s == 'parabolic' for s in fl.shape_str])

        thick_bef = fl.thick
        widths_bef = fl.widths_m
        section_bef = fl.section
        assert_allclose(fl2.thick, thick_bef)
        assert_allclose(fl2.widths_m, widths_bef)

        fl.section = 0
        fl2.section = 0
        assert_allclose(fl.thick, 0)
        assert_allclose(fl.widths_m, 0)
        assert_allclose(fl2.thick, 0)
        assert_allclose(fl2.widths_m, 0)

        fl.section = section_bef
        fl2.section = section_bef
        assert_allclose(fl.thick, thick_bef)
        assert_allclose(fl.widths_m, widths_bef)
        assert_allclose(fl2.thick, thick_bef)
        assert_allclose(fl2.widths_m, widths_bef)

    def test_parab_mixed(self):

        # Real parabolas
        map_dx = 100.
        dx = 1.
        nx = 200
        coords = np.arange(0, nx - 0.5, 1)
        line = shpg.LineString(np.vstack([coords, coords * 0.]).T)

        bed_h = np.linspace(3000, 1000, nx)
        surface_h = bed_h + 100
        surface_h[:20] += 50
        surface_h[-20:] -= 80

        shapes = bed_h * 0. + 0.003
        shapes[:30] = 0.002
        shapes[-30:] = 0.004

        # tests
        thick = surface_h - bed_h
        widths_m = np.sqrt(4 * thick / shapes)
        widths = widths_m / map_dx
        section = 2 / 3 * widths_m * thick
        vol_m3 = section * map_dx
        area_m2 = map_dx * widths_m
        area_m2[thick == 0] = 0

        is_trap = np.zeros(len(shapes), dtype=bool)

        rec1 = ParabolicBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                    surface_h=surface_h, bed_h=bed_h,
                                    bed_shape=shapes)

        rec2 = MixedBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                surface_h=surface_h, bed_h=bed_h,
                                section=section, bed_shape=shapes,
                                is_trapezoid=is_trap, lambdas=shapes)

        recs = [rec1, rec2]
        for rec in recs:
            assert_allclose(rec.thick, thick)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, vol_m3.sum())

            # We set something and everything stays same
            rec.thick = thick
            assert_allclose(rec.thick, thick)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, vol_m3.sum())
            rec.section = section
            assert_allclose(rec.thick, thick)
            assert_allclose(rec.widths, widths)
            assert_allclose(rec.widths_m, widths_m)
            assert_allclose(rec.section, section)
            assert_allclose(rec.area_m2, area_m2.sum())
            assert_allclose(rec.volume_m3, vol_m3.sum())
            assert_allclose(rec.surface_h, surface_h)

    def test_mixed(self):

        # Set a section and see if it all matches

        map_dx = 100.
        dx = 1.
        nx = 200
        coords = np.arange(0, nx - 0.5, 1)
        line = shpg.LineString(np.vstack([coords, coords * 0.]).T)

        bed_h = np.linspace(3000, 1000, nx)
        surface_h = bed_h + 100
        surface_h[:20] += 50
        surface_h[-20:] -= 80
        widths_0 = bed_h * 0. + 20
        widths_0[:30] = 40
        widths_0[-30:] = 10

        lambdas = bed_h * 0. + 1
        lambdas[0:50] = 0

        thick = surface_h - bed_h
        widths_m = widths_0 * map_dx + lambdas * thick
        widths = widths_m / map_dx
        section_trap = thick * (widths_0 * map_dx + widths_m) / 2

        rec1 = TrapezoidalBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                      surface_h=surface_h,
                                      bed_h=bed_h, widths=widths,
                                      lambdas=lambdas)

        shapes = bed_h * 0. + 0.003
        shapes[-30:] = 0.004

        # tests
        thick = surface_h - bed_h
        widths_m = np.sqrt(4 * thick / shapes)
        section_para = 2 / 3 * widths_m * thick

        rec2 = ParabolicBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                    surface_h=surface_h, bed_h=bed_h,
                                    bed_shape=shapes)

        is_trap = np.ones(len(shapes), dtype=bool)
        is_trap[100:] = False

        section = section_trap.copy()
        section[~is_trap] = section_para[~is_trap]

        rec = MixedBedFlowline(line=line, dx=dx, map_dx=map_dx,
                               surface_h=surface_h, bed_h=bed_h,
                               section=section, bed_shape=shapes,
                               is_trapezoid=is_trap, lambdas=lambdas)

        thick = rec1.thick
        thick[~is_trap] = rec2.thick[~is_trap]
        assert_allclose(rec.thick, thick)

        widths = rec1.widths
        widths[~is_trap] = rec2.widths[~is_trap]
        assert_allclose(rec.widths, widths)

        widths_m = rec1.widths_m
        widths_m[~is_trap] = rec2.widths_m[~is_trap]
        assert_allclose(rec.widths_m, widths_m)

        section = rec1.section
        section[~is_trap] = rec2.section[~is_trap]
        assert_allclose(rec.section, section)

        # We set something and everything stays same
        area_m2 = rec.area_m2
        volume_m3 = rec.volume_m3
        rec.thick = rec.thick
        assert_allclose(rec.thick, thick)
        assert_allclose(rec.widths, widths)
        assert_allclose(rec.widths_m, widths_m)
        assert_allclose(rec.section, section)
        assert_allclose(rec.area_m2, area_m2)
        assert_allclose(rec.volume_m3, volume_m3)
        rec.section = rec.section
        assert_allclose(rec.thick, thick)
        assert_allclose(rec.widths, widths)
        assert_allclose(rec.widths_m, widths_m)
        assert_allclose(rec.section, section)
        assert_allclose(rec.area_m2, area_m2)
        assert_allclose(rec.volume_m3, volume_m3)
        rec.surface_h = rec.surface_h
        assert_allclose(rec.thick, thick)
        assert_allclose(rec.surface_h, surface_h)
        assert_allclose(rec.widths, widths)
        assert_allclose(rec.widths_m, widths_m)
        assert_allclose(rec.section, section)
        assert_allclose(rec.area_m2, area_m2)
        assert_allclose(rec.volume_m3, volume_m3)
        rec.surface_h = rec.surface_h - 10
        assert_allclose(rec.thick, thick - 10)
        assert_allclose(rec.surface_h, surface_h - 10)

        # Water level
        rec.water_level = 0
        assert rec.volume_bsl_km3 == 0

        rec.water_level = 5000
        assert rec.volume_bwl_km3 == rec.volume_km3
        assert rec.volume_bsl_km3 == 0

        rec.water_level = 2500
        assert 0 < rec.volume_bwl_km3 < rec.volume_km3
        assert rec.volume_bsl_km3 == 0

    def test_trapezoid_at_min_section(self):
        # A trapezoid whose section sits exactly at its physical minimum
        # (lambda * thick**2 / 2) is the degenerate, triangular case with
        # w0 = 0. It is not constructible, but a section a hair above the
        # minimum must be - in particular the origin width must not be eaten
        # by the surface_h -> bed_h -> thick round trip.
        map_dx = 100.
        dx = 1.
        nx = 5
        coords = np.arange(0, nx - 0.5, 1)
        line = shpg.LineString(np.vstack([coords, coords * 0.]).T)

        lambdas = np.zeros(nx) + 2.
        is_trap = np.ones(nx, dtype=bool)

        # chosen so that surface_h - bed_h is not bit-identical to thick
        surface_h = np.zeros(nx) + 2035.4648741007702
        bed_h = surface_h - 381.1762046038554
        assert np.any((surface_h - bed_h) != 381.1762046038554)

        min_section = lambdas * (surface_h - bed_h) ** 2 / 2
        section = min_section * (1 + 64 * np.finfo(np.float64).eps)

        fl = MixedBedFlowline(line=line, dx=dx, map_dx=map_dx,
                              surface_h=surface_h, bed_h=bed_h,
                              section=section, bed_shape=np.zeros(nx),
                              is_trapezoid=is_trap, lambdas=lambdas)
        assert np.all(fl._w0_m > 0)
        assert_allclose(fl.section, section)

        with pytest.raises(ValueError, match='origin widths'):
            MixedBedFlowline(line=line, dx=dx, map_dx=map_dx,
                             surface_h=surface_h, bed_h=bed_h,
                             section=min_section, bed_shape=np.zeros(nx),
                             is_trapezoid=is_trap, lambdas=lambdas)

    def test_stabilize_trapezoid_section(self):
        # A section sitting exactly on the physical minimum of a trapezoid
        # (w0 = 0) has to be nudged back to a constructible flowline. The
        # surface_h -> bed_h -> thick round trip is not exact, so this is
        # checked over many elevation / thickness combinations.
        rng = np.random.default_rng(42)
        nx = 2000
        lam = 2.

        surface_h = rng.uniform(-50, 4000, nx)
        inv_thick = rng.uniform(1, 900, nx)
        bed_h = surface_h - inv_thick
        lambdas = np.zeros(nx) + lam

        # the boundary as the inversion computes it, i.e. from its own
        # thickness - which is not what MixedBedFlowline will recompute
        assert np.any((surface_h - bed_h) != inv_thick)
        section = lam * inv_thick ** 2 / 2

        section = stabilize_trapezoid_section(section, surface_h, bed_h,
                                              lambdas)

        map_dx = 100.
        dx = 1.
        coords = np.arange(0, nx - 0.5, 1)
        line = shpg.LineString(np.vstack([coords, coords * 0.]).T)

        fl = MixedBedFlowline(line=line, dx=dx, map_dx=map_dx,
                              surface_h=surface_h, bed_h=bed_h,
                              section=section, bed_shape=np.zeros(nx),
                              is_trapezoid=np.ones(nx, dtype=bool),
                              lambdas=lambdas)
        assert np.all(fl._w0_m > 0)
        # the correction is numerical noise only
        assert_allclose(section, lam * inv_thick ** 2 / 2, rtol=1e-12)

        # parabolic (nan) and rectangular (zero) grid points are left alone,
        # they have no such constraint
        no_slope = np.where(np.arange(nx) % 2, 0., np.nan)
        out = stabilize_trapezoid_section(section * 0.5, surface_h, bed_h,
                                          no_slope)
        assert_allclose(out, section * 0.5)

        # a section materially below the minimum is a real error
        with pytest.raises(ValueError, match='physical minimum'):
            stabilize_trapezoid_section(section * 0.5, surface_h, bed_h,
                                        lambdas)

    def test_length_methods(self):

        cfg.initialize()

        map_dx = 100.
        dx = 1.
        nx = 200
        coords = np.arange(0, nx - 0.5, 1)
        line = shpg.LineString(np.vstack([coords, coords * 0.]).T)

        bed_h = np.linspace(3000, 1000, nx)
        surface_h = bed_h + 100
        surface_h[:20] += 50
        surface_h[-20:] -= 100
        widths = bed_h * 0. + 20
        widths[:30] = 40
        widths[-30:] = 10
        ref_l = 18000
        full_l = 20000

        rec = RectangularBedFlowline(line=line, dx=dx, map_dx=map_dx,
                                     surface_h=surface_h, bed_h=bed_h,
                                     widths=widths)

        assert rec.length_m == ref_l
        rec.thick = rec.thick * 0 + 100
        assert rec.length_m == full_l
        assert rec.terminus_index == nx - 1

        rec.glacier_length_method = 'consecutive'
        assert rec.length_m == full_l
        assert rec.terminus_index == nx - 1

        rec.min_ice_thick_for_length = 1
        rec.thick = rec.thick * 0 + 0.5
        assert rec.length_m == 0
        assert rec.terminus_index == -1

        rec.glacier_length_method = 'naive'
        assert rec.length_m == 0
        assert rec.terminus_index == -1

        t = rec.thick * 0 + 20
        t[10] = 0.5
        rec.thick = t
        assert rec.length_m == full_l - map_dx
        assert rec.terminus_index == nx - 1

        rec.glacier_length_method = 'consecutive'
        assert rec.length_m == 1000
        assert rec.terminus_index == 9


@pytest.fixture(scope='class')
def io_init_gdir(hef_gdir):
    init_present_time_glacier(hef_gdir)


@pytest.mark.test_env("models_dynamics")
class TestTrapezoidBoundary():
    """The inversion brackets the trapezoid thickness at width / lambda,
    i.e. exactly where the origin width of the trapezoid is zero. Check that
    ``init_present_time_glacier`` can cope with sections landing on (or a few
    ulp below) that physical boundary."""

    def _put_on_boundary(self, gdir, fac):
        """Sets one trapezoid grid point to a section of ``fac * minimum``."""
        lam = gdir.settings['trapezoid_lambdas']
        map_dx = gdir.grid.dx

        invs = gdir.read_store('inversion_output')
        cls = gdir.read_store('inversion_flowlines')
        cl, inv = cls[-1], invs[-1]

        pok = np.flatnonzero(inv['is_trapezoid'] & (inv['thick'] > 0))
        assert len(pok) > 0
        i = pok[len(pok) // 2]

        # the minimum section, using the thickness as it is recomputed
        # downstream (surface_h - bed_h)
        thick = cl.surface_h[i] - (cl.surface_h[i] - inv['thick'][i])
        inv['volume'][i] = lam * thick ** 2 / 2 * fac * cl.dx * map_dx

        gdir.write_store(invs, 'inversion_output')
        return i

    def test_section_at_boundary(self, hef_gdir):
        gdir = hef_gdir
        # a few ulp below the minimum: this is numerical noise, we correct it
        i = self._put_on_boundary(gdir, 1 - 8 * np.finfo(np.float64).eps)

        init_present_time_glacier(gdir)

        fl = gdir.read_store('model_flowlines')[-1]
        assert np.all(fl._w0_m[fl.is_trapezoid] > 0)
        assert fl._w0_m[i] > 0

    def test_section_below_boundary(self, hef_gdir):
        gdir = hef_gdir
        # materially below the minimum: this is a real error, we raise
        self._put_on_boundary(gdir, 0.5)

        with pytest.raises(ValueError, match='physical minimum'):
            init_present_time_glacier(gdir)


@pytest.mark.usefixtures('io_init_gdir')
@pytest.mark.test_env("models_dynamics")
class TestIO():
    glen_a = 2.4e-24

    @pytest.mark.parametrize("bed", [dummy_constant_bed, dummy_width_bed,
                                     dummy_noisy_bed, dummy_bumpy_bed,
                                     dummy_parabolic_bed,
                                     dummy_trapezoidal_bed, dummy_mixed_bed])
    def test_flowline_to_geometry_dataset(self, bed):
        fl = bed()[0]
        ds = fl.to_geometry_dataset()
        fl_ = flowline_from_dataset(ds)
        ds_ = fl_.to_geometry_dataset()
        assert ds_.equals(ds)

    def test_model_to_file(self, class_case_dir):

        p = os.path.join(class_case_dir, 'grp.nc')
        if os.path.isfile(p):
            os.remove(p)

        fls = dummy_width_bed_tributary()
        model = FluxBasedModel(fls)
        model.to_geometry_netcdf(p)
        fls_ = glacier_from_netcdf(p)

        for fl, fl_ in zip(fls, fls_):
            ds = fl.to_geometry_dataset()
            ds_ = fl_.to_geometry_dataset()
            assert ds_.equals(ds)

        assert fls_[0].flows_to is fls_[1]
        assert fls[0].flows_to_indice == fls_[0].flows_to_indice

        # They should be sorted
        to_test = [fl.order for fl in fls_]
        assert np.array_equal(np.sort(to_test), to_test)

        # They should be able to start a run
        mb = LinearMassBalance(2600.)
        model = FluxBasedModel(fls_, mb_model=mb, y0=0.,
                               glen_a=self.glen_a)
        model.run_until(100)

    @pytest.mark.slow
    def test_run(self, class_case_dir):
        mb = LinearMassBalance(2600.)

        fls = dummy_constant_bed()
        model = FluxBasedModel(fls, mb_model=mb, y0=0.,
                               glen_a=self.glen_a)
        ds_diag, ds_fl, ds = model.run_until_and_store(500,
                                                       store_monthly_step=True,
                                                       fl_diag_path=None,
                                                       geom_path=None)
        ds = ds[0]
        ds_fl = ds_fl[0]

        # Check attrs
        assert ds.attrs['mb_model_class'] == 'LinearMassBalance'
        assert ds.attrs['mb_model_ice_density'] == cfg.PARAMS['ice_density']
        assert ds_diag.attrs['mb_model_class'] == 'LinearMassBalance'
        assert ds_diag.attrs['mb_model_ela_h'] == 2600

        fls = dummy_constant_bed()
        model = FluxBasedModel(fls, mb_model=mb, y0=0.,
                               glen_a=self.glen_a)

        years = utils.float_years_timeseries(0, 500)
        vol_ref = []
        a_ref = []
        l_ref = []
        h_previous_timestep = model.fls[0].thick
        dhdt_ref = []
        surface_h_previous_timestep = model.fls[0].surface_h
        climatic_mb_ref = []
        flux_divergence_ref = []
        vol_diag = []
        a_diag = []
        l_diag = []
        ela_diag = []
        for i, yr in enumerate(years):
            model.run_until(yr)

            vol_diag.append(model.volume_m3)
            a_diag.append(model.area_m2)
            l_diag.append(model.length_m)
            ela_diag.append(model.mb_model.get_ela(year=yr))

            vol_ref.append(model.volume_m3)
            a_ref.append(model.area_m2)
            l_ref.append(model.length_m)

            if yr > 0:
                dhdt_ref.append(model.fls[0].thick -
                                h_previous_timestep)
                h_previous_timestep = model.fls[0].thick
                # for mb use previous surface height and previous year, only
                # save climatic mb where dhdt is non zero
                climatic_mb_ref.append(
                    np.where(np.isclose(dhdt_ref[-1], 0.),
                             0.,
                             model.get_mb(surface_h_previous_timestep,
                                          years[i-1],
                                          fl_id=0) *
                             model._get_sec_in_month(years[i-1]))  # converted to m yr-1
                )
                surface_h_previous_timestep = model.fls[0].surface_h

                # smooth flux divergence where glacier is getting ice free
                has_become_ice_free = np.logical_and(
                    np.isclose(model.fls[0].thick, 0.),
                    dhdt_ref[-1] < 0.)
                flux_divergence_ref.append(
                    (climatic_mb_ref[-1] - dhdt_ref[-1]) *
                    np.where(has_become_ice_free, 0.1, 1.))
            if int(yr) == 500:
                secfortest = model.fls[0].section
                hfortest = model.fls[0].thick

        np.testing.assert_allclose(ds.ts_section.isel(time=-1),
                                   secfortest)
        # The flowline diagnostics are float32 on disk
        np.testing.assert_allclose(ds_fl.thickness_m.isel(time=-1),
                                   hfortest, **F32_TOL)

        np.testing.assert_allclose(ds_diag.volume_m3, vol_diag)
        np.testing.assert_allclose(ds_diag.area_m2, a_diag)
        np.testing.assert_allclose(ds_diag.length_m, l_diag)

        np.testing.assert_allclose(ds_fl.volume_m3.sum(dim='dis_along_flowline'),
                                   vol_ref, rtol=1e-6)
        np.testing.assert_allclose(ds_fl.volume_bwl_m3.sum(dim='dis_along_flowline'),
                                   0)
        np.testing.assert_allclose(ds_fl.volume_bsl_m3.sum(dim='dis_along_flowline'),
                                   0)
        np.testing.assert_allclose(ds_fl.area_m2.sum(dim='dis_along_flowline'),
                                   a_ref, rtol=1e-6)

        np.testing.assert_allclose(dhdt_ref,
                                   ds_fl.dhdt[1:], **F32_TOL)  # first step is nan
        np.testing.assert_allclose(climatic_mb_ref,
                                   ds_fl.climatic_mb[1:], **F32_TOL)
        np.testing.assert_allclose(flux_divergence_ref,
                                   ds_fl.flux_divergence[1:], **F32_TOL)

        # Physical check of the flux divergence sign, independent of the
        # formula used above (Cogley et al., 2011: climatic_mb = dhdt +
        # flux_divergence). At the end of the run the glacier is in steady
        # state (dhdt ~ 0), so the flux divergence balances the climatic mass
        # balance: it must export ice (positive) in the accumulation area and
        # import ice (negative) in the ablation area. An inverted sign would
        # flip both checks.
        fdiv_end = ds_fl.flux_divergence.isel(time=-1).values
        cmb_end = ds_fl.climatic_mb.isel(time=-1).values
        dhdt_end = ds_fl.dhdt.isel(time=-1).values
        np.testing.assert_allclose(cmb_end, dhdt_end + fdiv_end, **F32_TOL)
        assert np.all(fdiv_end[cmb_end > 0] > 0)
        assert np.all(fdiv_end[cmb_end < 0] < 0)

        vel = ds_fl.ice_velocity_myr.isel(time=-1)
        assert 20 < vel.max() < 40

        fls = dummy_constant_bed()
        geom_path = os.path.join(class_case_dir, 'ts_ideal.nc')
        diag_path = os.path.join(class_case_dir, 'ts_diag.nc')
        fl_diag_path = os.path.join(class_case_dir, 'ts_fl_diag.nc')
        if os.path.exists(geom_path):
            os.remove(geom_path)
        if os.path.exists(diag_path):
            os.remove(diag_path)
        if os.path.exists(fl_diag_path):
            os.remove(fl_diag_path)
        model = FluxBasedModel(fls, mb_model=mb, y0=0.,
                               glen_a=self.glen_a)

        # We add this because this discovered a bug
        from oggm.core.flowline import zero_glacier_stop_criterion
        model.run_until_and_store(500, geom_path=geom_path,
                                  diag_path=diag_path,
                                  fl_diag_path=fl_diag_path,
                                  stop_criterion=zero_glacier_stop_criterion,
                                  store_monthly_step=True)

        with xr.open_dataset(diag_path) as ds_:
            # the identical (i.e. attrs + names) doesn't work because of date
            del ds_diag.attrs['creation_date']
            del ds_.attrs['creation_date']
            xr.testing.assert_identical(ds_diag, ds_)

        # Test new fl diags
        with xr.open_dataset(fl_diag_path, group='fl_0') as ds_fl:
            assert_allclose(ds_fl.volume_m3.sum(dim='dis_along_flowline'),
                            vol_ref, rtol=1e-6)
            assert_allclose(ds_fl.volume_bwl_m3.sum(dim='dis_along_flowline'),
                            0)
            assert_allclose(ds_fl.volume_bsl_m3.sum(dim='dis_along_flowline'),
                            0)
            assert_allclose(ds_fl.area_m2.sum(dim='dis_along_flowline'),
                            a_ref, rtol=1e-6)

        # Test restart files
        with pytest.warns(FutureWarning):
            with FileModel(geom_path):
                pass

        fmodel = FileModel(geom_path)
        assert fmodel.last_yr == 500

        with pytest.raises(IndexError):
            fmodel.run_until(500.1)

        with pytest.raises(IndexError):
            fmodel.run_until(500, 12)

        fls = dummy_constant_bed()
        model = FluxBasedModel(fls, mb_model=mb, y0=0.,
                               glen_a=self.glen_a)
        for yr in years:
            model.run_until(yr)
            if yr in [100, 300, 500]:
                # this is sloooooow so we test a little bit only
                fmodel.run_until(yr, 1)
                np.testing.assert_allclose(model.fls[0].section,
                                           fmodel.fls[0].section)
                np.testing.assert_allclose(model.fls[0].widths_m,
                                           fmodel.fls[0].widths_m)

        np.testing.assert_allclose(fmodel.volume_m3_ts(), vol_ref)
        np.testing.assert_allclose(fmodel.area_m2_ts(), a_ref)
        with pytest.raises(NotImplementedError):
            fmodel.length_m_ts()

        # Can we start a run from the middle?
        fmodel.run_until(300)
        model = FluxBasedModel(fmodel.fls, mb_model=mb, y0=300,
                               glen_a=self.glen_a)
        model.run_until(500)
        fmodel.run_until(500)
        np.testing.assert_allclose(model.fls[0].section,
                                   fmodel.fls[0].section)
        np.testing.assert_allclose(model.fls[0].thick,
                                   fmodel.fls[0].thick)

    @pytest.mark.slow
    def test_fixed_geom_spinup(self, class_case_dir):
        mb = LinearMassBalance(2600.)
        model = FluxBasedModel(dummy_constant_bed(), mb_model=mb, y0=0., glen_a=self.glen_a)
        model.run_until(200)

        mb = LinearMassBalance(2800.)
        model = FluxBasedModel(model.fls, mb_model=mb, y0=20, glen_a=self.glen_a)

        ds_diag, ds_fl, ds = model.run_until_and_store(40,
                                                       fl_diag_path=None,
                                                       geom_path=None,
                                                       fixed_geometry_spinup_yr=0)
        assert ds_diag.time[0] == 0
        assert ds_diag.time[-1] == 40

        area = ds_diag.area_m2.to_series()
        vol = ds_diag.volume_m3.to_series()
        is_spin = ds_diag.is_fixed_geometry_spinup.to_series()
        assert_allclose(area.loc[:19], area.loc[0])
        assert_allclose(is_spin.loc[:19], True)
        assert_allclose(is_spin.loc[20:], False)
        dv = vol.iloc[1:].values - vol.iloc[:-1]
        assert_allclose(dv.loc[:19], dv.loc[0])
        # This doesn't work though
        assert np.all(dv.loc[:19] != dv.loc[20])

    @pytest.mark.slow
    def test_calving_filemodel(self, class_case_dir):
        y1 = 1200
        geom_path = os.path.join(class_case_dir, 'ts_ideal.nc')
        diag_path = os.path.join(class_case_dir, 'ts_diag.nc')
        if os.path.exists(geom_path):
            os.remove(geom_path)
        if os.path.exists(diag_path):
            os.remove(diag_path)
        model = FluxBasedModel(bu_tidewater_bed(),
                               mb_model=massbalance.ScalarMassBalance(),
                               is_tidewater=True,
                               flux_gate=0.12, do_kcalving=True,
                               calving_k=0.2)
        diag, fl_diag, _ = model.run_until_and_store(y1,
                                                     fl_diag_path=None,
                                                     diag_path=diag_path,
                                                     geom_path=geom_path)
        assert model.calving_m3_since_y0 > 0

        assert_allclose(model.volume_m3 + model.calving_m3_since_y0,
                        model.flux_gate_m3_since_y0)
        assert_allclose(diag.volume_m3.max() + diag.calving_m3.max(),
                        model.flux_gate_m3_since_y0)

        fmodel = FileModel(geom_path)
        assert fmodel.last_yr == y1
        assert fmodel.do_calving

        assert_allclose(fmodel.volume_m3_ts(), diag.volume_m3)
        assert_allclose(fmodel.area_m2_ts(), diag.area_m2)

        fl_diag = fl_diag[0]
        assert_allclose(fl_diag.volume_m3.sum(dim='dis_along_flowline') -
                        fl_diag.calving_bucket_m3,
                        diag.volume_m3)
        assert_allclose(fl_diag.area_m2.sum(dim='dis_along_flowline'),
                        diag.area_m2)

        fmodel.run_until(y1)
        assert_allclose(fmodel.volume_m3 + fmodel.calving_m3_since_y0,
                        model.flux_gate_m3_since_y0)

    @pytest.mark.slow
    def test_run_annual_step(self, class_case_dir):
        mb = LinearMassBalance(2600.)

        fls = dummy_constant_bed()
        model = FluxBasedModel(fls, mb_model=mb, y0=0.,
                               glen_a=self.glen_a)
        ds_diag, ds = model.run_until_and_store(500, geom_path=None)
        ds = ds[0]

        fls = dummy_constant_bed()
        model = FluxBasedModel(fls, mb_model=mb, y0=0.,
                               glen_a=self.glen_a)

        years = np.arange(0, 501)
        vol_ref = []
        a_ref = []
        l_ref = []
        vol_diag = []
        a_diag = []
        l_diag = []
        ela_diag = []
        for yr in years:
            model.run_until(yr)
            vol_diag.append(model.volume_m3)
            a_diag.append(model.area_m2)
            l_diag.append(model.length_m)
            ela_diag.append(model.mb_model.get_ela(year=yr))
            vol_ref.append(model.volume_m3)
            a_ref.append(model.area_m2)
            l_ref.append(model.length_m)
            if int(yr) == 500:
                secfortest = model.fls[0].section

        np.testing.assert_allclose(ds.ts_section.isel(time=-1),
                                   secfortest)

        np.testing.assert_allclose(ds_diag.volume_m3, vol_diag)
        np.testing.assert_allclose(ds_diag.area_m2, a_diag)
        np.testing.assert_allclose(ds_diag.length_m, l_diag)

        fls = dummy_constant_bed()
        geom_path = os.path.join(class_case_dir, 'ts_ideal.nc')
        diag_path = os.path.join(class_case_dir, 'ts_diag.nc')
        if os.path.exists(geom_path):
            os.remove(geom_path)
        if os.path.exists(diag_path):
            os.remove(diag_path)
        model = FluxBasedModel(fls, mb_model=mb, y0=0.,
                               glen_a=self.glen_a)
        model.run_until_and_store(500, geom_path=geom_path,
                                  diag_path=diag_path)

        with xr.open_dataset(diag_path) as ds_:
            # the identical (i.e. attrs + names) doesn't work because of date
            del ds_diag.attrs['creation_date']
            del ds_.attrs['creation_date']
            xr.testing.assert_identical(ds_diag, ds_)

        fmodel = FileModel(geom_path)
        assert fmodel.last_yr == 500
        fls = dummy_constant_bed()
        model = FluxBasedModel(fls, mb_model=mb, y0=0.,
                               glen_a=self.glen_a)

        for yr in years:
            model.run_until(yr)
            if yr in [100, 300, 500]:
                # this used to be sloooooow so we test a little bit only
                fmodel.run_until(yr)
                np.testing.assert_allclose(model.fls[0].section,
                                           fmodel.fls[0].section)
                np.testing.assert_allclose(model.fls[0].widths_m,
                                           fmodel.fls[0].widths_m)

        np.testing.assert_allclose(fmodel.volume_m3_ts(), vol_ref)
        np.testing.assert_allclose(fmodel.area_m2_ts(), a_ref)

        # Can we start a run from the middle?
        fmodel.run_until(300)
        model = FluxBasedModel(fmodel.fls, mb_model=mb, y0=300,
                               glen_a=self.glen_a)
        model.run_until(500)
        fmodel.run_until(500)
        np.testing.assert_allclose(model.fls[0].section,
                                   fmodel.fls[0].section)

    def test_gdir_copy(self, hef_gdir, tmpdir):

        new_dir = tmpdir.join('tmp_testcopy')
        if os.path.exists(new_dir):
            shutil.rmtree(new_dir)
        new_gdir = tasks.copy_to_basedir(hef_gdir, base_dir=new_dir,
                                         setup='all')
        init_present_time_glacier(new_gdir)
        shutil.rmtree(new_dir)

        new_gdir = tasks.copy_to_basedir(hef_gdir, base_dir=new_dir,
                                         setup='run')
        task_status = new_gdir.get_task_status('init_present_time_glacier')
        assert task_status == 'SUCCESS'
        assert new_gdir.grid
        run_random_climate(new_gdir, nyears=10, y0=1985)
        shutil.rmtree(new_dir)

        new_gdir = tasks.copy_to_basedir(hef_gdir, base_dir=new_dir,
                                         setup='inversion')
        inversion.prepare_for_inversion(new_gdir, invert_all_rectangular=True)
        inversion.mass_conservation_inversion(new_gdir)
        init_present_time_glacier(new_gdir)
        run_constant_climate(new_gdir, nyears=10, bias=0, y0=1985)
        shutil.rmtree(new_dir)

        # run/spinup also keeps the past runs and the mass balance model
        # state needed to restart from them (dummy files are enough here)
        src_dir = tmpdir.join('tmp_testcopy_src')
        src_gdir = tasks.copy_to_basedir(hef_gdir, base_dir=src_dir,
                                         setup='all')
        bns = ['model_geometry', 'model_diagnostics', 'mb_model_state']
        for bn in bns:
            open(src_gdir.get_filepath(bn, filesuffix='_spinup'), 'w').close()
        new_gdir = tasks.copy_to_basedir(src_gdir, base_dir=new_dir,
                                         setup='run/spinup')
        for bn in bns:
            assert os.path.exists(new_gdir.get_filepath(bn,
                                                        filesuffix='_spinup'))
        assert new_gdir.grid
        shutil.rmtree(new_dir)
        shutil.rmtree(src_dir)

    def test_hef(self, class_case_dir, hef_gdir):

        p = os.path.join(class_case_dir, 'grp_hef.nc')
        if os.path.isfile(p):
            os.remove(p)

        init_present_time_glacier(hef_gdir)

        fls = hef_gdir.read_store('model_flowlines')
        model = FluxBasedModel(fls)

        model.to_geometry_netcdf(p)
        fls_ = glacier_from_netcdf(p)

        for fl, fl_ in zip(fls, fls_):
            ds = fl.to_geometry_dataset()
            ds_ = fl_.to_geometry_dataset()
            for v in ds.variables.keys():
                np.testing.assert_allclose(ds_[v], ds[v], equal_nan=True)

        for fl, fl_ in zip(fls[:-1], fls_[:-1]):
            assert fl.flows_to_indice == fl_.flows_to_indice

        # mixed flowline
        fls = hef_gdir.read_store('model_flowlines')
        model = FluxBasedModel(fls)

        p = os.path.join(class_case_dir, 'grp_hef_mix.nc')
        if os.path.isfile(p):
            os.remove(p)
        model.to_geometry_netcdf(p)
        fls_ = glacier_from_netcdf(p)

        np.testing.assert_allclose(fls[0].section, fls_[0].section)
        np.testing.assert_allclose(fls[0]._ptrap, fls_[0]._ptrap)
        np.testing.assert_allclose(fls[0].bed_h, fls_[0].bed_h)

        for fl, fl_ in zip(fls, fls_):
            ds = fl.to_geometry_dataset()
            ds_ = fl_.to_geometry_dataset()
            np.testing.assert_allclose(fl.section, fl_.section)
            np.testing.assert_allclose(fl._ptrap, fl_._ptrap)
            np.testing.assert_allclose(fl.bed_h, fl_.bed_h)
            xr.testing.assert_allclose(ds, ds_)

        for fl, fl_ in zip(fls[:-1], fls_[:-1]):
            assert fl.flows_to_indice == fl_.flows_to_indice


@pytest.fixture(scope='class')
def inversion_gdir(class_case_dir):
    from oggm import GlacierDirectory
    from oggm.tasks import define_glacier_region
    import geopandas as gpd

    # Init
    cfg.initialize()
    cfg.PATHS['dem_file'] = get_demo_file('hef_srtm.tif')
    cfg.PATHS['climate_file'] = get_demo_file('histalp_merged_hef.nc')

    hef_file = get_demo_file('Hintereisferner_RGI5.shp')
    entity = gpd.read_file(hef_file).iloc[0]

    gdir = GlacierDirectory(entity, base_dir=class_case_dir, reset=True,
                            intersects=get_demo_file('rgi_intersect_oetztal.shp'))
    define_glacier_region(gdir)
    return gdir


@pytest.mark.test_env("models_dynamics")
class TestLeapYears:
    """Tests for leap-year-aware time conversion in FlowlineModel."""

    def _make_model(self, y0, use_leap_years):
        cfg.initialize()
        fls = dummy_constant_bed()
        mb = LinearMassBalance(2600., use_leap_years=use_leap_years)
        glen_a = 2.4e-24
        return FluxBasedModel(fls, mb_model=mb, y0=float(y0), glen_a=glen_a)

    def test_yr_to_seconds_known_values(self):
        """_yr_to_seconds must accumulate 366 days for leap years, 365 for others."""
        model = self._make_model(1980, use_leap_years=True)
        SEC = 86400
        # 1980 is a leap year (366 d)
        assert model._yr_to_seconds(1981.0) == 366 * SEC
        # 1981 is not (365 d)
        assert model._yr_to_seconds(1982.0) == (366 + 365) * SEC
        # 1980–1984 spans two leap years (1980, 1984) and three normal ones
        assert model._yr_to_seconds(1985) == (366 + 365 + 365 + 365 + 366) * SEC
        # Fractional year: 0.5 through a 365-day year
        assert model._yr_to_seconds(1981.5) == (366 + 0.5 * 365) * SEC

    def test_round_trip(self):
        """_seconds_to_yr must be the exact inverse of _yr_to_seconds."""
        model = self._make_model(1980, use_leap_years=True)
        # float_years_timeseries covers monthly steps over 5 years (1980–1984),
        # including two leap years (1980, 1984) and the Feb-29 transitions.
        for yr in utils.float_years_timeseries(1980., 1985.):
            t = model._yr_to_seconds(yr)
            np.testing.assert_allclose(model._seconds_to_yr(t), yr, atol=1e-9,
                                       err_msg=f'Round-trip failed for yr={yr}')

    def test_yr_property_after_run(self):
        """After run_until(y1), self.yr must equal y1 and self.t the correct seconds."""
        model = self._make_model(1980, use_leap_years=True)
        model.run_until(1985.)
        np.testing.assert_allclose(model.yr, 1985., atol=1e-9)
        expected_t = (366 + 365 + 365 + 365 + 366) * 86400  # 1980–1984
        np.testing.assert_allclose(model.t, expected_t, rtol=1e-9)

    def test_no_leap_unchanged(self):
        """With use_leap_years=False the old SEC_IN_YEAR behaviour must be preserved."""
        model = self._make_model(1980, use_leap_years=False)
        model.run_until(1985.)
        np.testing.assert_allclose(model.t, 5 * SEC_IN_YEAR)
        np.testing.assert_allclose(model.yr, 1985.)

    def test_lookup_extension(self):
        """_yr_to_seconds/_seconds_to_yr must work beyond the initial 100-year window."""
        model = self._make_model(1980, use_leap_years=True)
        yr_far = 2090.75  # 110 years past y0, beyond default 100-year window
        t = model._yr_to_seconds(yr_far)
        np.testing.assert_allclose(model._seconds_to_yr(t), yr_far, atol=1e-9)

    def test_run_until_monthly_steps(self):
        """Monthly time steps through a leap year must land on exact targets."""
        model = self._make_model(1980, use_leap_years=True)
        monthly_ts = utils.float_years_timeseries(1980., 1981.)
        for yr in monthly_ts:
            model.run_until(yr)
            np.testing.assert_allclose(model.yr, yr, atol=1e-9,
                                       err_msg=f'Missed target month at yr={yr}')

    def test_calendar_attr(self, tmp_path):
        """Output datasets must carry the correct calendar string."""
        model = self._make_model(1980, use_leap_years=True)
        ds_diag, _ = model.run_until_and_store(1985., geom_path=None)
        assert ds_diag.attrs['calendar'] == '365/366-day (Gregorian, leap years)'

        model2 = self._make_model(1980, use_leap_years=False)
        ds_diag2, _ = model2.run_until_and_store(1985., geom_path=None)
        assert ds_diag2.attrs['calendar'] == '365-day (no leap)'

    def test_leap_years_with_monthly_ti_model(self, hef_gdir):
        """Comprehensive test of leap-year handling with MonthlyTIModel.

        Covers:
        - _get_sec_in_year / _get_sec_in_month delegation in FlowlineModel
        - February climatic_mb differnce: cmb_leap - cmb_noleap = -melt_f * tmelt_pd / rho
        - get_annual_mb normalisation by sec_in_year
        - MultipleFlowlineMassBalance.sec_in_year / sec_in_month delegation
        """
        from oggm.core.massbalance import MonthlyTIModel, MultipleFlowlineMassBalance

        feb_1980 = utils.date_to_floatyear(1980, 2)  # 1980 is a leap year
        feb_1981 = utils.date_to_floatyear(1981, 2)  # 1981 is not

        mb_leap = MonthlyTIModel(hef_gdir, use_leap_years=True)
        mb_noleap = MonthlyTIModel(hef_gdir, use_leap_years=False)

        # --- 1. _get_sec_in_year / _get_sec_in_month ---
        fls = dummy_constant_bed()
        model_leap = FluxBasedModel(fls, mb_model=mb_leap, y0=1980.)
        model_noleap = FluxBasedModel(dummy_constant_bed(), mb_model=mb_noleap, y0=1980.)

        assert model_leap._get_sec_in_year(feb_1980) == 366 * 86400  # 1980 is leap
        assert model_noleap._get_sec_in_year(feb_1980) == 365 * 86400
        assert model_leap._get_sec_in_year(feb_1981) == 365 * 86400  # 1981 not leap
        assert model_noleap._get_sec_in_year(feb_1981) == 365 * 86400  # identical

        assert model_leap._get_sec_in_month(feb_1980) == 29 * 86400  # leap February
        assert model_noleap._get_sec_in_month(feb_1980) == 28 * 86400
        assert model_leap._get_sec_in_month(feb_1981) == 28 * 86400  # non-leap February
        assert model_noleap._get_sec_in_month(feb_1981) == 28 * 86400  # identical

        # --- 2. February climatic_mb ---
        # climatic_mb = get_monthly_mb(heights, year) * sec_in_month
        # For February in a leap year (N=29 days) vs non-leap (N=28 days):
        #   cmb_leap   = (prcpsol - melt_f * 29 * tmelt_pd) / rho
        #   cmb_noleap = (prcpsol - melt_f * 28 * tmelt_pd) / rho
        #   difference = -melt_f * tmelt_pd / rho  (zero if no February melt)
        heights = fls[0].surface_h
        cmb_leap = (mb_leap.get_monthly_mb(heights, year=feb_1980)
                    * mb_leap.sec_in_month(feb_1980))
        cmb_noleap = (mb_noleap.get_monthly_mb(heights, year=feb_1980)
                      * mb_noleap.sec_in_month(feb_1980))

        _, tmelt_feb_leap, _, _ = mb_leap.get_monthly_climate(heights, year=feb_1980)
        tmelt_per_day = tmelt_feb_leap / 29  # tmelt_feb_leap was scaled by 29 days
        expected_diff = -mb_leap.melt_f * tmelt_per_day / mb_leap.ice_density
        # test for some magnitude of expected_diff
        assert np.any(np.abs(expected_diff) > 1e-2)
        np.testing.assert_allclose(cmb_leap - cmb_noleap, expected_diff, rtol=1e-6)

        # For a non-leap February both models must give the same climatic_mb
        cmb_leap_1981 = (mb_leap.get_monthly_mb(heights, year=feb_1981)
                         * mb_leap.sec_in_month(feb_1981))
        cmb_noleap_1981 = (mb_noleap.get_monthly_mb(heights, year=feb_1981)
                           * mb_noleap.sec_in_month(feb_1981))
        np.testing.assert_allclose(cmb_leap_1981, cmb_noleap_1981)

        # --- 3. get_annual_mb: sec_in_year normalisation ---
        # the same "expected_diff" as above
        mb_a_leap = mb_leap.get_annual_mb(heights, year=1980.)
        mb_a_noleap = mb_noleap.get_annual_mb(heights, year=1980.)
        np.testing.assert_allclose(
            mb_a_leap * 366 * 86400 - mb_a_noleap * 365 * 86400,
            expected_diff,
            atol=1e-14,
        )
        # For a non-leap year the two models give identical annual MB
        np.testing.assert_allclose(
            mb_leap.get_annual_mb(heights, year=1981.),
            mb_noleap.get_annual_mb(heights, year=1981.),
        )

        # --- 4. MultipleFlowlineMassBalance.sec_in_year / sec_in_month ---
        mb_multi_leap = MultipleFlowlineMassBalance(
            hef_gdir, mb_model_class=MonthlyTIModel,
            use_leap_years=True, use_inversion_flowlines=True)
        mb_multi_noleap = MultipleFlowlineMassBalance(
            hef_gdir, mb_model_class=MonthlyTIModel,
            use_leap_years=False, use_inversion_flowlines=True)

        assert mb_multi_leap.sec_in_year(feb_1980) == 366 * 86400
        assert mb_multi_noleap.sec_in_year(feb_1980) == 365 * 86400
        assert mb_multi_leap.sec_in_month(feb_1980) == 29 * 86400
        assert mb_multi_noleap.sec_in_month(feb_1980) == 28 * 86400

        # Delegation must match the first inner flowline model
        inner = mb_multi_leap.flowline_mb_models[0]
        assert mb_multi_leap.sec_in_year(feb_1980) == inner.sec_in_year(feb_1980)
        assert mb_multi_leap.sec_in_month(feb_1980) == inner.sec_in_month(feb_1980)

        # use_leap_years is synced from inner models
        assert mb_multi_leap.use_leap_years is True
        assert mb_multi_noleap.use_leap_years is False


@pytest.mark.test_env("models_dynamics")
class TestMBOfStoragePeriod:
    """The period of the MB call follows mb_elev_feedback, the period of the
    stored output follows store_monthly_step: they have to be decoupled."""

    @pytest.mark.slow
    def test_fl_diag_climatic_mb(self, hef_elev_gdir):

        gdir = hef_elev_gdir
        init_present_time_glacier(gdir)
        mb_mod = massbalance.MultipleFlowlineMassBalance(
            gdir, mb_model_class=massbalance.MonthlyTIModel)

        def _monthly(h, yr_mo):
            return (mb_mod.get_monthly_mb(h, year=yr_mo, fl_id=0) *
                    mb_mod.sec_in_month(yr_mo))

        def _annual(h, yr):
            return (mb_mod.get_annual_mb(h, year=yr, fl_id=0) *
                    mb_mod.sec_in_year(yr))

        for feedback in ['annual', 'monthly', 'always']:
            for monthly_step in [False, True]:
                sfx = f'_{feedback}_{int(monthly_step)}'
                with warnings.catch_warnings():
                    # annual feedback with monthly steps warns
                    warnings.simplefilter('ignore')
                    run_from_climate_data(gdir, ys=1980, ye=1984,
                                          mb_elev_feedback=feedback,
                                          store_monthly_step=monthly_step,
                                          store_fl_diagnostics=True,
                                          store_model_geometry=True,
                                          output_filesuffix=sfx)
                fp = gdir.get_filepath('fl_diagnostics', filesuffix=sfx)
                with xr.open_dataset(fp, group='fl_0') as ds:
                    ds = ds.load()
                fmod = FileModel(gdir.get_filepath('model_geometry',
                                                   filesuffix=sfx))
                has_ref = False
                for i in range(1, len(ds.time)):
                    # MB of the period before, on the surface at its start
                    t0 = float(ds.time[i - 1])
                    yr = int(np.floor(t0))
                    fmod.run_until(t0)
                    h = fmod.fls[0].surface_h
                    if monthly_step and feedback == 'annual':
                        # Annual rate applied during one month: the model
                        # uses the surface of the start of the year
                        fmod.run_until(yr)
                        ref = (mb_mod.get_annual_mb(fmod.fls[0].surface_h,
                                                    year=yr, fl_id=0) *
                               mb_mod.sec_in_month(t0))
                    elif monthly_step:
                        ref = _monthly(h, t0)
                    else:
                        # The full year, whatever the feedback is
                        ref = _annual(h, yr)
                        ref_sum = sum(
                            [_monthly(h, utils.date_to_floatyear(yr, m))
                             for m in range(1, 13)])
                        assert_allclose(ref, ref_sum, atol=1e-10)

                    dhdt = ds.dhdt.data[i]
                    pok = ~np.isclose(dhdt, 0.)
                    has_ref = has_ref or pok.sum() > 10
                    cmb = ds.climatic_mb.data[i]
                    assert_allclose(cmb[pok], ref[pok], **F32_TOL)
                    assert_allclose(cmb[~pok], 0)

                    # mb = dhdt + flux divergence, which is damped where
                    # the glacier became ice free
                    fmod.run_until(float(ds.time[i]))
                    fac = np.where(np.isclose(fmod.fls[0].thick, 0.) &
                                   (dhdt < 0.), 0.1, 1.)
                    assert_allclose(ds.flux_divergence.data[i],
                                    (cmb - dhdt) * fac, **F32_TOL)
                # we did test something
                assert has_ref

    @pytest.mark.slow
    def test_fl_diag_climatic_mb_sfc_type(self, hef_elev_gdir):
        """MB models with memory can not be asked for the past again: the
        diagnostic is made of the values they stored during the run."""

        gdir = hef_elev_gdir
        init_present_time_glacier(gdir)
        sfc_class = partial(massbalance.SfcTypeTIModel,
                            mb_model_class=massbalance.MonthlyTIModel)
        ys, ye = 1990, 1994

        def _run(feedback, monthly_step):
            sfx = f'_sfc_{feedback}_{int(monthly_step)}'
            with warnings.catch_warnings():
                # annual feedback with monthly steps warns
                warnings.simplefilter('ignore')
                model = run_from_climate_data(
                    gdir, ys=ys, ye=ye, mb_model_class=sfc_class,
                    mb_elev_feedback=feedback,
                    store_monthly_step=monthly_step,
                    store_fl_diagnostics=True, output_filesuffix=sfx)
            fp = gdir.get_filepath('fl_diagnostics', filesuffix=sfx)
            with xr.open_dataset(fp, group='fl_0') as ds:
                return model, ds.load()

        for feedback in ['annual', 'monthly']:
            model, ds = _run(feedback, False)
            mb_mod = model.mb_model.flowline_mb_models[0]
            # the model still refuses to go back in time after the run
            assert not mb_mod.use_previous_mbs

            cmb = ds.climatic_mb.data[1:]
            dhdt = ds.dhdt.data[1:]
            pok = ~np.isclose(dhdt, 0.)
            assert pok.sum() > 100

            # Reference 1: the monthly values stored by the MB model during
            # the run (the heights are ignored), added up for each year
            mb_mod.use_previous_mbs = True
            h = model.fls[0].surface_h
            ref = np.zeros_like(cmb)
            for j, yr in enumerate(range(ys, ye)):
                for m in range(1, 13):
                    yr_mo = utils.date_to_floatyear(yr, m)
                    ref[j] += (mb_mod.get_monthly_mb(
                        h, year=yr_mo, climatic_mb_or_ice_mb='ice_mb') *
                               mb_mod.sec_in_month(yr_mo))
            assert_allclose(cmb[pok], ref[pok], **F32_TOL)
            assert_allclose(cmb[~pok], 0)

            # Reference 2: the monthly diagnostics of the same run with
            # monthly storage, added up for each year
            _, ds_m = _run(feedback, True)
            cmb_m = ds_m.climatic_mb.data[1:].reshape(ye - ys, 12, -1)
            dhdt_m = ds_m.dhdt.data[1:].reshape(ye - ys, 12, -1)
            pok_m = pok & np.all(~np.isclose(dhdt_m, 0.), axis=1)
            assert pok_m.sum() > 100
            assert_allclose(cmb[pok_m], cmb_m.sum(axis=1)[pok_m], **F32_TOL)

            # mb = dhdt + flux divergence, where the glacier did not become
            # ice free (there the flux divergence is damped). dhdt is the
            # one of the ice, without the snow and firn on top
            thick = ds.thickness_ice_m.data[1:]
            pfd = ~(np.isclose(thick, 0.) & (dhdt < 0.))
            assert_allclose(ds.flux_divergence.data[1:][pfd],
                            (cmb - dhdt)[pfd], **F32_TOL)

    @pytest.mark.slow
    def test_fixed_geometry_spinup(self, hef_elev_gdir):

        gdir = hef_elev_gdir
        init_present_time_glacier(gdir)

        # During the spinup the geometry is fixed: the volume change must not
        # depend on the period of the MB call or of the storage
        vols = {}
        for feedback in ['annual', 'monthly', 'always']:
            for monthly_step in [False, True]:
                sfx = f'_spin_{feedback}_{int(monthly_step)}'
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    run_from_climate_data(gdir, fixed_geometry_spinup_yr=1990,
                                          ys=2000, ye=2002,
                                          mb_elev_feedback=feedback,
                                          store_monthly_step=monthly_step,
                                          output_filesuffix=sfx)
                fp = gdir.get_filepath('model_diagnostics', filesuffix=sfx)
                with xr.open_dataset(fp) as ds:
                    ds = ds.load()
                # start of the years of the spinup
                ds = ds.isel(time=ds.is_fixed_geometry_spinup.data)
                ds = ds.isel(time=np.isclose(ds.time, np.floor(ds.time)))
                assert len(ds.time) >= 5
                vols[sfx] = ds.volume_m3.data
        ref = vols.pop('_spin_annual_0')
        assert np.std(ref) > 0
        for sfx, vol in vols.items():
            assert_allclose(vol, ref, rtol=1e-10, err_msg=sfx)


@pytest.mark.test_env("models_dynamics")
class TestIdealisedInversion():
    def simple_plot(self, model, gdir):  # pragma: no cover
        ocls = gdir.read_store('inversion_output')
        ithick = ocls[-1]['thick']
        pg = np.where((model.fls[-1].thick > 0) & (model.fls[-1].widths_m > 1))
        plt.figure()
        bh = model.fls[-1].bed_h[pg]
        sh = model.fls[-1].surface_h[pg]
        plt.plot(sh, 'k')
        plt.plot(bh, 'C0', label='Real bed')
        plt.plot(sh - ithick, 'C3', label='Computed bed')
        plt.title('Compare Shape')
        plt.xlabel('[dx]')
        plt.ylabel('Elevation [m]')
        plt.legend(loc=3)
        plt.show()

    def double_plot(self, model, gdir):  # pragma: no cover
        ocls = gdir.read_store('inversion_output')
        f, axs = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
        for i, ax in enumerate(axs):
            ithick = ocls[i]['thick']
            pg = model.fls[i].thick > 0
            bh = model.fls[i].bed_h[pg]
            sh = model.fls[i].surface_h[pg]
            ax.plot(sh, 'k')
            ax.plot(bh, 'C0', label='Real bed')
            ax.plot(sh - ithick, 'C3', label='Computed bed')
            ax.set_title('Compare Shape')
            ax.set_xlabel('[dx]')
            ax.legend(loc=3)
        plt.show()

    def test_inversion_rectangular(self, inversion_gdir):

        fls = dummy_constant_bed(map_dx=inversion_gdir.grid.dx, widths=10)
        mb = LinearMassBalance(2600.)

        model = FluxBasedModel(fls, mb_model=mb, y0=0.)
        model.run_until_equilibrium()

        fls = []
        for fl in model.fls:
            pg = np.where(fl.thick > 0)
            line = shpg.LineString([fl.line.coords[int(p)] for p in pg[0]])
            flo = centerlines.Centerline(line, dx=fl.dx,
                                         surface_h=fl.surface_h[pg])
            flo.widths = fl.widths[pg]
            flo.is_rectangular = np.ones(flo.nx).astype(bool)
            fls.append(flo)
        inversion_gdir.write_store(copy.deepcopy(fls), 'inversion_flowlines')

        massbalance.apparent_mb_from_linear_mb(inversion_gdir)
        inversion.prepare_for_inversion(inversion_gdir)
        v = inversion.mass_conservation_inversion(inversion_gdir)

        assert_allclose(v, model.volume_m3, rtol=0.01)

        # Equations
        mb_on_z = mb.get_annual_mb(fl.surface_h[pg])
        flux = np.cumsum(fl.widths_m[pg] * fl.dx_meter * mb_on_z)

        inv_out = inversion_gdir.read_store('inversion_input')
        inv_flux = inv_out[0]['flux']

        slope = - np.gradient(fl.surface_h[pg], fl.dx_meter)

        est_h = inversion.sia_thickness(slope, fl.widths_m[pg], flux)
        est_ho = inversion.sia_thickness_via_optim(slope, fl.widths_m[pg],
                                                   flux)
        mod_h = fl.thick[pg]

        # Test in the middle where slope is not too important
        assert_allclose(est_h[25:75], mod_h[25:75], rtol=0.01)
        assert_allclose(est_ho[25:75], mod_h[25:75], rtol=0.01)
        assert_allclose(est_h, est_ho, rtol=0.01)

        # OGGM internal flux
        est_h_ofl = inversion.sia_thickness(slope, fl.widths_m[pg], inv_flux)
        est_ho = inversion.sia_thickness_via_optim(slope, fl.widths_m[pg],
                                                   inv_flux)

        # Test in the middle where slope is not too important
        assert_allclose(est_h_ofl[25:75], mod_h[25:75], rtol=0.02)
        assert_allclose(est_ho[25:75], mod_h[25:75], rtol=0.02)
        assert_allclose(est_h_ofl, est_ho, rtol=0.01)

        # OK so what's happening here is following: the flux computed in
        # OGGM intern is less good than the real one with the real MB,
        # because of the zero-flux assumption at the last grid-point
        # so this RMSD is smaller:
        assert (utils.rmsd(est_h[25:95], mod_h[25:95]) <
                utils.rmsd(est_h_ofl[25:95], mod_h[25:95]))

        # And with our current inversion?
        inv_out = inversion_gdir.read_store('inversion_output')
        our_h = inv_out[0]['thick']
        assert_allclose(est_h[25:75], our_h[25:75], rtol=0.01)

        # Check with scalars
        assert inversion.sia_thickness(slope[-5], fl.widths_m[pg][-5],
                                       inv_flux[-5]) > 1

        if do_plot:  # pragma: no cover
            self.simple_plot(model, inversion_gdir)

    def test_inversion_trapeze(self, inversion_gdir):

        fls = dummy_trapezoidal_bed(map_dx=inversion_gdir.grid.dx,
                                    def_lambdas=cfg.PARAMS['trapezoid_lambdas'])
        mb = LinearMassBalance(2600.)

        model = FluxBasedModel(fls, mb_model=mb, y0=0.)
        model.run_until_equilibrium()

        fls = []
        for fl in model.fls:
            pg = np.where(fl.thick > 0)
            line = shpg.LineString([fl.line.coords[int(p)] for p in pg[0]])
            flo = centerlines.Centerline(line, dx=fl.dx,
                                         surface_h=fl.surface_h[pg])
            flo.widths = fl.widths[pg]
            flo.is_rectangular = np.ones(flo.nx).astype(bool)
            fls.append(flo)
        inversion_gdir.write_store(copy.deepcopy(fls), 'inversion_flowlines')

        massbalance.apparent_mb_from_linear_mb(inversion_gdir)

        # Equations
        mb_on_z = mb.get_annual_mb(fl.surface_h[pg])
        flux = np.cumsum(fl.widths_m[pg] * fl.dx_meter * mb_on_z)

        slope = - np.gradient(fl.surface_h[pg], fl.dx_meter)
        est_ho = inversion.sia_thickness_via_optim(slope, fl.widths_m[pg],
                                                   flux, shape='trapezoid')
        mod_h = fl.thick[pg]

        # Test in the middle where slope is not too important
        assert_allclose(est_ho[25:75], mod_h[25:75], rtol=0.01)

        if do_plot:  # pragma: no cover
            plt.plot(mod_h)
            plt.plot(est_ho)
            plt.show()

    def test_inversion_parabolic(self, inversion_gdir):

        fls = dummy_parabolic_bed(map_dx=inversion_gdir.grid.dx)
        mb = LinearMassBalance(2500.)

        model = FluxBasedModel(fls, mb_model=mb, y0=0.)
        model.run_until_equilibrium()

        fls = []
        for fl in model.fls:
            pg = np.where((fl.thick > 0) & (fl.widths_m > 1))
            line = shpg.LineString([fl.line.coords[int(p)] for p in pg[0]])
            flo = centerlines.Centerline(line, dx=fl.dx,
                                         surface_h=fl.surface_h[pg])
            flo.widths = fl.widths[pg]
            flo.is_rectangular = np.zeros(flo.nx).astype(bool)
            fls.append(flo)
        inversion_gdir.write_store(copy.deepcopy(fls), 'inversion_flowlines')

        massbalance.apparent_mb_from_linear_mb(inversion_gdir)
        inversion.prepare_for_inversion(inversion_gdir)
        v = inversion.mass_conservation_inversion(inversion_gdir)
        assert_allclose(v, model.volume_m3, rtol=0.01)

        inv = inversion_gdir.read_store('inversion_output')[-1]
        bed_shape_gl = 4 * inv['thick'] / \
                       (flo.widths * inversion_gdir.grid.dx) ** 2
        bed_shape_ref = (4 * fl.thick[pg] /
                         (flo.widths * inversion_gdir.grid.dx) ** 2)

        # Equations
        mb_on_z = mb.get_annual_mb(fl.surface_h[pg])
        flux = np.cumsum(fl.widths_m[pg] * fl.dx_meter * mb_on_z)

        inv_out = inversion_gdir.read_store('inversion_input')
        inv_flux = inv_out[0]['flux']

        slope = - np.gradient(fl.surface_h[pg], fl.dx_meter)

        est_h = inversion.sia_thickness(slope, fl.widths_m[pg], flux,
                                        shape='parabolic')
        est_ho = inversion.sia_thickness_via_optim(slope, fl.widths_m[pg],
                                                   flux, shape='parabolic')
        mod_h = fl.thick[pg]

        # Test in the middle where slope is not too important
        assert_allclose(est_h[25:75], mod_h[25:75], rtol=0.01)
        assert_allclose(est_ho[25:75], mod_h[25:75], rtol=0.01)
        assert_allclose(est_h, est_ho, rtol=0.01)

        # OGGM internal flux
        est_h_ofl = inversion.sia_thickness(slope, fl.widths_m[pg], inv_flux)

        # Test in the middle where slope is not too important
        assert_allclose(est_h[25:75], mod_h[25:75], rtol=0.01)

        # OK so what's happening here is following: the flux computed in
        # OGGM intern is less good than the real one with the real MB,
        # because of the zero-flux assumption at the last grid-point
        # so this RMSD is smaller:
        assert (utils.rmsd(est_h[25:95], mod_h[25:95]) <
                utils.rmsd(est_h_ofl[25:95], mod_h[25:95]))

        # And with our current inversion?
        inv_out = inversion_gdir.read_store('inversion_output')
        our_h = inv_out[0]['thick']
        assert_allclose(est_h[25:75], our_h[25:75], rtol=0.01)

        # assert utils.rmsd(fl.bed_shape[pg], bed_shape_gl) < 0.001
        if do_plot:  # pragma: no cover
            plt.plot(bed_shape_ref[:-3])
            plt.plot(bed_shape_gl[:-3])
            plt.show()

    @pytest.mark.slow
    def test_inversion_mixed(self, inversion_gdir):

        fls = dummy_mixed_bed(deflambdas=0, map_dx=inversion_gdir.grid.dx,
                              mixslice=slice(10, 30))
        mb = LinearMassBalance(2600.)

        model = FluxBasedModel(fls, mb_model=mb, y0=0.)
        # This reduces the test's accuracy but makes it much faster.
        model.run_until_equilibrium(rate=0.01)

        fls = []
        for fl in model.fls:
            pg = np.where((fl.thick > 0) & (fl.widths_m > 1))
            line = shpg.LineString([fl.line.coords[int(p)] for p in pg[0]])
            sh = fl.surface_h[pg]
            flo = centerlines.Centerline(line, dx=fl.dx,
                                         surface_h=sh)
            flo.widths = fl.widths[pg]
            flo.is_rectangular = fl.is_trapezoid[pg]
            fls.append(flo)
        inversion_gdir.write_store(copy.deepcopy(fls), 'inversion_flowlines')

        massbalance.apparent_mb_from_linear_mb(inversion_gdir)
        inversion.prepare_for_inversion(inversion_gdir)
        v = inversion.mass_conservation_inversion(inversion_gdir)

        assert_allclose(v, model.volume_m3, rtol=0.05)
        if do_plot:  # pragma: no cover
            self.simple_plot(model, inversion_gdir)

    @pytest.mark.slow
    def test_inversion_cliff(self, inversion_gdir):

        fls = dummy_constant_bed_cliff(map_dx=inversion_gdir.grid.dx,
                                       cliff_height=100)
        mb = LinearMassBalance(2600.)

        model = FluxBasedModel(fls, mb_model=mb, y0=0.)
        model.run_until_equilibrium()
        fls = []
        for fl in model.fls:
            pg = np.where((fl.thick > 0) & (fl.widths_m > 1))
            line = shpg.LineString([fl.line.coords[int(p)] for p in pg[0]])
            sh = fl.surface_h[pg]
            flo = centerlines.Centerline(line, dx=fl.dx,
                                         surface_h=sh)
            flo.widths = fl.widths[pg]
            flo.is_rectangular = np.ones(flo.nx).astype(bool)
            fls.append(flo)
        inversion_gdir.write_store(copy.deepcopy(fls), 'inversion_flowlines')

        massbalance.apparent_mb_from_linear_mb(inversion_gdir)
        inversion.prepare_for_inversion(inversion_gdir)
        v = inversion.mass_conservation_inversion(inversion_gdir)

        assert_allclose(v, model.volume_m3, rtol=0.05)
        if do_plot:  # pragma: no cover
            self.simple_plot(model, inversion_gdir)

    def test_inversion_noisy(self, inversion_gdir):

        fls = dummy_noisy_bed(map_dx=inversion_gdir.grid.dx)
        mb = LinearMassBalance(2600.)

        model = FluxBasedModel(fls, mb_model=mb, y0=0.)
        model.run_until_equilibrium()
        fls = []
        for fl in model.fls:
            pg = np.where((fl.thick > 0) & (fl.widths_m > 1))
            line = shpg.LineString([fl.line.coords[int(p)] for p in pg[0]])
            sh = fl.surface_h[pg]
            flo = centerlines.Centerline(line, dx=fl.dx,
                                         surface_h=sh)
            flo.widths = fl.widths[pg]
            flo.is_rectangular = np.ones(flo.nx).astype(bool)
            fls.append(flo)
        inversion_gdir.write_store(copy.deepcopy(fls), 'inversion_flowlines')

        massbalance.apparent_mb_from_linear_mb(inversion_gdir)
        inversion.prepare_for_inversion(inversion_gdir)
        v = inversion.mass_conservation_inversion(inversion_gdir)

        assert_allclose(v, model.volume_m3, rtol=0.05)
        if do_plot:  # pragma: no cover
            self.simple_plot(model, inversion_gdir)

    def test_prepare_for_inversion_shape_flags(self, inversion_gdir):
        # The shape selection flags of prepare_for_inversion used to overwrite
        # the rectangular flag in the trapezoid branch instead of the trapezoid
        # one. The default code path (both flags True) hid the bug, hence this
        # explicit check of all combinations - see GH #1931.
        fls = dummy_constant_bed(map_dx=inversion_gdir.grid.dx)
        mb = LinearMassBalance(2600.)

        model = FluxBasedModel(fls, mb_model=mb, y0=0.)
        model.run_until_equilibrium()

        fls = []
        for fl in model.fls:
            pg = np.where((fl.thick > 0) & (fl.widths_m > 1))
            line = shpg.LineString([fl.line.coords[int(p)] for p in pg[0]])
            sh = fl.surface_h[pg]
            flo = centerlines.Centerline(line, dx=fl.dx, surface_h=sh)
            flo.widths = fl.widths[pg]
            # a mix of rectangular, trapezoid and (the rest) parabolic sections
            is_rect = np.zeros(flo.nx, dtype=bool)
            is_trap = np.zeros(flo.nx, dtype=bool)
            is_rect[::3] = True
            is_trap[1::3] = True
            flo.is_rectangular = is_rect
            flo.is_trapezoid = is_trap
            fls.append(flo)
        inversion_gdir.write_store(copy.deepcopy(fls), 'inversion_flowlines')
        massbalance.apparent_mb_from_linear_mb(inversion_gdir)

        ref_rect = fls[0].is_rectangular.copy()
        ref_trap = fls[0].is_trapezoid.copy()
        assert ref_rect.any() and ref_trap.any()

        # Default: both shapes are kept as is
        inversion.prepare_for_inversion(inversion_gdir)
        cl = inversion_gdir.read_store('inversion_input')[0]
        np.testing.assert_array_equal(cl['is_rectangular'], ref_rect)
        np.testing.assert_array_equal(cl['is_trapezoid'], ref_trap)

        # No trapezoid: trapezoid flag is cleared, rectangular untouched
        inversion.prepare_for_inversion(inversion_gdir,
                                        invert_with_trapezoid=False)
        cl = inversion_gdir.read_store('inversion_input')[0]
        np.testing.assert_array_equal(cl['is_rectangular'], ref_rect)
        assert not cl['is_trapezoid'].any()

        # No rectangular: rectangular flag is cleared, trapezoid untouched
        inversion.prepare_for_inversion(inversion_gdir,
                                        invert_with_rectangular=False)
        cl = inversion_gdir.read_store('inversion_input')[0]
        assert not cl['is_rectangular'].any()
        np.testing.assert_array_equal(cl['is_trapezoid'], ref_trap)

        # Force all trapezoid / all rectangular
        inversion.prepare_for_inversion(inversion_gdir,
                                        invert_all_trapezoid=True)
        cl = inversion_gdir.read_store('inversion_input')[0]
        assert cl['is_trapezoid'].all()

        inversion.prepare_for_inversion(inversion_gdir,
                                        invert_all_rectangular=True)
        cl = inversion_gdir.read_store('inversion_input')[0]
        assert cl['is_rectangular'].all()

    def test_inversion_tributary(self, inversion_gdir):

        fls = dummy_width_bed_tributary(map_dx=inversion_gdir.grid.dx)
        mb = LinearMassBalance(2600.)

        model = FluxBasedModel(fls, mb_model=mb, y0=0.)
        model.run_until_equilibrium()

        fls = []
        for fl in model.fls:
            pg = np.where((fl.thick > 0) & (fl.widths_m > 1))
            line = shpg.LineString([fl.line.coords[int(p)] for p in pg[0]])
            sh = fl.surface_h[pg]
            flo = centerlines.Centerline(line, dx=fl.dx,
                                         surface_h=sh)
            flo.widths = fl.widths[pg]
            flo.is_rectangular = np.ones(flo.nx).astype(bool)
            fls.append(flo)

        fls[0].set_flows_to(fls[1])

        inversion_gdir.write_store(copy.deepcopy(fls), 'inversion_flowlines')

        massbalance.apparent_mb_from_linear_mb(inversion_gdir)
        inversion.prepare_for_inversion(inversion_gdir)
        v = inversion.mass_conservation_inversion(inversion_gdir)

        assert_allclose(v, model.volume_m3, rtol=0.02)
        if do_plot:  # pragma: no cover
            self.double_plot(model, inversion_gdir)

    def test_inversion_non_equilibrium(self, inversion_gdir):

        fls = dummy_constant_bed(map_dx=inversion_gdir.grid.dx)
        mb = LinearMassBalance(2600.)

        model = FluxBasedModel(fls, mb_model=mb, y0=0.)
        model.run_until_equilibrium()

        mb = LinearMassBalance(2800.)
        model = FluxBasedModel(fls, mb_model=mb, y0=0)
        model.run_until(50)

        fls = []
        for fl in model.fls:
            pg = np.where((fl.thick > 0) & (fl.widths_m > 1))
            line = shpg.LineString([fl.line.coords[int(p)] for p in pg[0]])
            sh = fl.surface_h[pg]
            flo = centerlines.Centerline(line, dx=fl.dx,
                                         surface_h=sh)
            flo.widths = fl.widths[pg]
            flo.is_rectangular = np.ones(flo.nx).astype(bool)
            fls.append(flo)
        inversion_gdir.write_store(copy.deepcopy(fls), 'inversion_flowlines')

        massbalance.apparent_mb_from_linear_mb(inversion_gdir)
        inversion.prepare_for_inversion(inversion_gdir)
        v = inversion.mass_conservation_inversion(inversion_gdir)

        # expected errors
        assert v > model.volume_m3
        ocls = inversion_gdir.read_store('inversion_output')
        ithick = ocls[0]['thick']
        assert np.mean(ithick) > np.mean(model.fls[0].thick) * 1.1
        if do_plot:  # pragma: no cover
            self.simple_plot(model, inversion_gdir)

    def test_inversion_and_run(self, inversion_gdir):

        fls = dummy_parabolic_bed(map_dx=inversion_gdir.grid.dx)
        mb = LinearMassBalance(2500.)

        model = FluxBasedModel(fls, mb_model=mb, y0=0.)
        model.run_until_equilibrium()
        fls = []
        for fl in model.fls:
            pg = np.where((fl.thick > 0) & (fl.widths_m > 1))
            line = shpg.LineString([fl.line.coords[int(p)] for p in pg[0]])
            sh = fl.surface_h[pg]
            flo = centerlines.Centerline(line, dx=fl.dx,
                                         surface_h=sh)
            flo.widths = fl.widths[pg]
            flo.is_rectangular = np.zeros(flo.nx).astype(bool)
            fls.append(flo)
        inversion_gdir.write_store(copy.deepcopy(fls), 'inversion_flowlines')

        massbalance.apparent_mb_from_linear_mb(inversion_gdir)
        inversion.prepare_for_inversion(inversion_gdir)
        v = inversion.mass_conservation_inversion(inversion_gdir)

        assert_allclose(v, model.volume_m3, rtol=0.01)

        inv = inversion_gdir.read_store('inversion_output')[-1]
        bed_shape_gl = 4 * inv['thick'] / (flo.widths * inversion_gdir.grid.dx) ** 2

        ithick = inv['thick']
        fls = dummy_parabolic_bed(map_dx=inversion_gdir.grid.dx,
                                  from_other_shape=bed_shape_gl[:-2],
                                  from_other_bed=(sh - ithick)[:-2])
        model2 = FluxBasedModel(fls, mb_model=mb, y0=0.)
        model2.run_until_equilibrium()
        assert_allclose(model2.volume_m3, model.volume_m3, rtol=0.01)

        if do_plot:  # pragma: no cover
            plt.figure()
            plt.plot(model.fls[-1].bed_h, 'C0')
            plt.plot(model2.fls[-1].bed_h, 'C3')
            plt.plot(model.fls[-1].surface_h, 'C0')
            plt.plot(model2.fls[-1].surface_h, 'C3')
            plt.title('Compare Shape')
            plt.xlabel('[m]')
            plt.ylabel('Elevation [m]')
            plt.show()


@pytest.fixture(scope='class')
def gdir_sh(request, tmp_path_factory, hef_gdir):
    dir_sh = str(tmp_path_factory.mktemp(request.cls.__name__ + '_sh'))
    gdir_sh = tasks.copy_to_basedir(hef_gdir, base_dir=dir_sh,
                                    setup='all')
    gdir_sh.hemisphere = 'sh'
    yield gdir_sh
    # teardown
    if os.path.exists(dir_sh):
        shutil.rmtree(dir_sh)


@pytest.fixture(scope='class')
def gdir_calving(request, tmp_path_factory, hef_gdir):
    dir_sh = str(tmp_path_factory.mktemp(request.cls.__name__ + '_calving'))
    gdir_sh = tasks.copy_to_basedir(hef_gdir, base_dir=dir_sh,
                                    setup='all')
    gdir_sh.is_tidewater = True
    yield gdir_sh
    # teardown
    if os.path.exists(dir_sh):
        shutil.rmtree(dir_sh)


@pytest.fixture(scope='class')
def with_class_wd(request, tmp_path_factory, hef_gdir):
    # dependency on hef_gdir to ensure proper initialization order
    prev_wd = cfg.PATHS['working_dir']
    cfg.PATHS["working_dir"] = str(
        tmp_path_factory.mktemp(request.cls.__name__ + '_wd')
    )
    yield
    # teardown
    cfg.PATHS['working_dir'] = prev_wd


@pytest.mark.usefixtures('with_class_wd')
@pytest.mark.test_env("models_dynamics")
class TestClassFixtureDirs:
    """Tests that the class fixtures write to temporary directories."""

    def test_dirs_are_temporary(self, gdir_sh, gdir_calving, tmp_path_factory):
        basetemp = str(tmp_path_factory.getbasetemp())
        for d in (
            gdir_sh.base_dir,
            gdir_calving.base_dir,
            cfg.PATHS['working_dir'],
        ):
            assert d.startswith(basetemp)


@pytest.fixture(scope='class')
def inversion_params(hef_gdir):
    diag = hef_gdir.get_diagnostics()
    return {k: diag[k] for k in ('inversion_glen_a', 'inversion_fs')}


@pytest.mark.usefixtures('with_class_wd')
@pytest.mark.test_env("models_dynamics")
class TestHEFNonPolluted:
    """The tests are so convoluted that this does not work when all class
    tests are run """

    @pytest.mark.slow
    def test_flux_gate_on_hef(self, hef_gdir, inversion_params):

        # As long as hef_gdir uses 1, we need to use 1 here as well
        cfg.PARAMS['trapezoid_lambdas'] = 1
        init_present_time_glacier(hef_gdir)

        mb_mod = massbalance.ScalarMassBalance()
        fls = hef_gdir.read_store('model_flowlines')
        for fl in fls:
            fl.thick = fl.thick * 0
        model = FluxBasedModel(fls, mb_model=mb_mod, y0=0.,
                               flux_gate=0.03, flux_gate_build_up=50)
        model.run_until(500)
        assert_allclose(model.volume_m3, model.flux_gate_m3_since_y0)
        beds = np.unique(model.fls[-1].shape_str[model.fls[-1].thick > 0])
        assert len(beds) == 3
        if do_plot:
            from oggm import graphics
            graphics.plot_modeloutput_section_withtrib(model)
            plt.show()

    @pytest.mark.slow
    def test_output_management(self, hef_gdir, inversion_params):

        gdir = hef_gdir
        gdir.rgi_date = 1990
        cfg.PARAMS['store_model_geometry'] = True
        cfg.PARAMS['store_fl_diagnostics'] = True

        # Try minimal output and see if it works
        cfg.PARAMS['store_diagnostic_variables'] = ['volume', 'area', 'length',
                                                    'terminus_thick_0',
                                                    'terminus_thick_1',
                                                    'terminus_thick_2',
                                                    ]
        cfg.PARAMS['store_fl_diagnostic_variables'] = ['area', 'volume']
        # using relative large min ice thick due to overdeepening of inversion
        # -> sometimes small thicknesses after overdeepening (important for
        # terminus thickness check)
        cfg.PARAMS['min_ice_thick_for_length'] = 0.1

        init_present_time_glacier(gdir)
        tasks.run_from_climate_data(gdir, min_ys=1980,
                                    output_filesuffix='_hist')
        tasks.run_from_climate_data(gdir, fixed_geometry_spinup_yr=1980,
                                    output_filesuffix='_spin')

        # Check fl diagnostics
        fl_diag_path = gdir.get_filepath('fl_diagnostics', filesuffix='_hist')
        with xr.open_dataset(fl_diag_path, group='fl_0') as ds_fl:
            assert 'area_m2' in ds_fl
            assert 'volume_m3' in ds_fl
            assert 'volume_bsl_m3' not in ds_fl

        past_run_file = os.path.join(cfg.PATHS['working_dir'], 'compiled.nc')
        diag_dir = os.path.join(cfg.PATHS['working_dir'], 'compiled_diags')
        mb_file = os.path.join(cfg.PATHS['working_dir'], 'fixed_mb.csv')
        stats_file = os.path.join(cfg.PATHS['working_dir'], 'stats.csv')
        out_path = os.path.join(cfg.PATHS['working_dir'], 'extended.nc')

        # Check stats
        df = utils.compile_glacier_statistics([gdir], path=stats_file)
        assert df.loc[gdir.rgi_id, 'error_task'] is None
        assert not df.loc[gdir.rgi_id, 'is_tidewater']

        # Compile stuff
        utils.compile_fixed_geometry_mass_balance([gdir], path=mb_file)
        utils.compile_run_output([gdir], path=past_run_file,
                                 input_filesuffix='_hist')
        utils.compile_fl_diagnostics([gdir], path=diag_dir,
                                     input_filesuffix='_hist')

        # Extend
        utils.extend_past_climate_run(past_run_file=past_run_file,
                                      fixed_geometry_mb_file=mb_file,
                                      glacier_statistics_file=stats_file,
                                      path=out_path)

        diag_file = os.path.join(diag_dir, 'RGI50-11.00',
                                 'RGI50-11.00897_fl_diagnostics_hist.nc')
        with xr.open_dataset(out_path) as ods, \
                xr.open_dataset(past_run_file) as ds, \
                    xr.open_dataset(diag_file, group='fl_0') as dds:

            ref = ds.volume
            new = ods.volume
            for y in [1992, 2000, 2003]:
                assert new.sel(time=y).data == ref.sel(time=y).data

            new = ods.volume_fixed_geom
            np.testing.assert_allclose(new.sel(time=2000), ref.sel(time=2000),
                                       rtol=0.01)

            del ods['volume_fixed_geom']
            all_vars = list(ds.data_vars)
            no_term = [vn for vn in all_vars if 'terminus_thick_' not in vn]
            assert sorted(no_term) == sorted(list(ods.data_vars))

            assert np.all(ds.terminus_thick_0 > 0.1)
            assert np.all(ds.terminus_thick_1 >= ds.terminus_thick_0)
            # exclude first two time steps because of bed geometry
            assert np.all(ds.terminus_thick_2[2:] > ds.terminus_thick_1[2:])

            for vn in ['area']:
                ref = ds[vn]
                new = ods[vn]
                for y in [1992, 2000, 2003]:
                    assert new.sel(time=y).data == ref.sel(time=y).data
                assert new.sel(time=1950).data == new.sel(time=1980).data

            for vn in ['volume_ice', 'volume_firn']:
                # should be nan for fixed geometry spinup period
                assert np.all(np.isnan(ods[vn].sel(time=[1850, 1900, 1990])))
                # should have some values after fixed geometry spinup period
                assert ~np.all(np.isnan(ods[vn].sel(time=[1991, 2000, 2003])))

            # We pick symmetry around rgi date so show that somehow it works
            for vn in ['volume']:
                rtol = 0.5
                np.testing.assert_allclose(ods[vn].sel(time=2000) -
                                           ods[vn].sel(time=1990),
                                           ods[vn].sel(time=1990) -
                                           ods[vn].sel(time=1980),
                                           rtol=rtol)

            # The test cant be too quantitative because of multiple flowlines
            # Here we are testing only fl_0
            ratio = ds.isel(rgi_id=0)['volume']/dds.volume_m3.sum(dim='dis_along_flowline')
            np.testing.assert_allclose(ratio, 15, atol=3)


@pytest.mark.usefixtures('with_class_wd')
@pytest.mark.test_env("models_dynamics")
class TestHEF:

    @pytest.mark.slow
    def test_stop_criterion(self, hef_gdir, inversion_params):
        # As long as hef_gdir uses 1, we need to use 1 here as well
        cfg.PARAMS['trapezoid_lambdas'] = 1
        init_present_time_glacier(hef_gdir)
        cfg.PARAMS['min_ice_thick_for_length'] = 1

        # Check more output
        cfg.PARAMS['store_fl_diagnostics'] = True
        cfg.PARAMS['store_model_geometry'] = True

        run_random_climate(hef_gdir, y0=1985, nyears=200,
                           stop_criterion=equilibrium_stop_criterion,
                           output_filesuffix='_stop', seed=1)
        run_random_climate(hef_gdir, y0=1985, nyears=200,
                           output_filesuffix='_nostop', seed=1)

        ft = 'fl_diagnostics'
        fp = hef_gdir.get_filepath(ft, filesuffix='_stop')
        with xr.open_dataset(fp, group='fl_2') as ds:
            ds_stop = ds.load()
        fp = hef_gdir.get_filepath(ft, filesuffix='_nostop')
        with xr.open_dataset(fp, group='fl_2') as ds:
            ds_nostop = ds.load()

        ds_stop = ds_stop.volume_m3.sum(dim='dis_along_flowline')
        ds_nostop = ds_nostop.volume_m3.sum(dim='dis_along_flowline')

        assert ds_stop.isnull().sum() == 0
        assert ds_nostop.isnull().sum() == 0

        assert_allclose(ds_stop.isel(time=-1), ds_nostop.isel(time=-1), rtol=0.2)
        assert ds_stop.time[-1] < 150

        ft = 'model_diagnostics'
        fp = hef_gdir.get_filepath(ft, filesuffix='_stop')
        with xr.open_dataset(fp) as ds:
            ds_stop = ds.load()
        fp = hef_gdir.get_filepath(ft, filesuffix='_nostop')
        with xr.open_dataset(fp) as ds:
            ds_nostop = ds.load()

        assert ds_stop.volume_m3.isnull().sum() == 0
        assert ds_nostop.volume_m3.isnull().sum() == 0

        ds_stop = ds_stop.volume_m3
        ds_nostop = ds_nostop.volume_m3
        assert_allclose(ds_stop.isel(time=-1), ds_nostop.isel(time=-1), rtol=0.2)
        assert ds_stop.time[-1] < 150

        if do_plot:
            ds_nostop.plot(label='NoStop')
            ds_stop.plot(label='Stop')
            plt.legend()
            plt.show()

    @pytest.mark.slow
    def test_compile_time_workflow(self, hef_gdir, hef_copy_gdir, inversion_params):
        # As long as hef_gdir uses 1, we need to use 1 here as well
        cfg.PARAMS['trapezoid_lambdas'] = 1
        init_present_time_glacier(hef_gdir)
        init_present_time_glacier(hef_copy_gdir)
        cfg.PARAMS['min_ice_thick_for_length'] = 1
        cfg.PARAMS['store_model_geometry'] = True

        run_with_hydro(hef_gdir, run_task=run_from_climate_data,
                       ys=1985, ye=1995, store_monthly_hydro=True)
        run_with_hydro(hef_copy_gdir, run_task=run_from_climate_data,
                       ys=1985, ye=1995, store_monthly_hydro=True)

        # Roundtrip
        ds1 = utils.compile_run_output([hef_gdir, hef_copy_gdir])
        ds2 = utils.compile_run_output([hef_copy_gdir, hef_gdir])
        xr.testing.assert_allclose(ds1.sum(dim='rgi_id'), ds2.sum(dim='rgi_id'))

        # If we were using xarray (which we should), we get:
        fps = [gd.get_filepath('model_diagnostics') for gd in [hef_gdir, hef_copy_gdir]]
        ds = xr.open_mfdataset(fps, combine='nested', concat_dim='rgi_id')
        assert_allclose(ds.volume_m3.T, ds1.volume)
        assert_allclose(ds.area_m2.T, ds1.area)
        assert_allclose(ds.calving_m3.T, ds1.calving)

        fps = [gd.get_filepath('model_diagnostics') for gd in [hef_copy_gdir, hef_gdir]]
        ds = xr.open_mfdataset(fps, combine='nested', concat_dim='rgi_id')
        assert_allclose(ds.volume_m3.T, ds2.volume)
        assert_allclose(ds.area_m2.T, ds2.area)
        assert_allclose(ds.calving_m3.T, ds2.calving)

    def test_compile_run_output_different_lengths(self, hef_gdir,
                                                  hef_copy_gdir,
                                                  inversion_params):
        # compile_run_output must merge runs of different length (which
        # happens with store_output_on_error) onto a common (union) time axis.
        cfg.PARAMS['trapezoid_lambdas'] = 1
        init_present_time_glacier(hef_gdir)
        init_present_time_glacier(hef_copy_gdir)

        # Two runs that end at different years
        run_from_climate_data(hef_gdir, ys=1985, ye=2000,
                              output_filesuffix='_dl')
        run_from_climate_data(hef_copy_gdir, ys=1985, ye=1995,
                              output_filesuffix='_dl')

        long_id = hef_gdir.rgi_id
        short_id = hef_copy_gdir.rgi_id

        # Both orders, so the short file is also exercised as the template
        for order in ([hef_gdir, hef_copy_gdir], [hef_copy_gdir, hef_gdir]):
            ds = utils.compile_run_output(order, input_filesuffix='_dl',
                                          path=False)
            # Union time spans the longer run
            assert ds['time'].values[0] == 1985
            assert ds['time'].values[-1] == 2000
            vlong = ds.volume.sel(rgi_id=long_id)
            vshort = ds.volume.sel(rgi_id=short_id)
            # Long run is finite everywhere
            assert vlong.notnull().all()
            # Short run is finite up to 1995 then NaN
            assert vshort.sel(time=slice(1985, 1995)).notnull().all()
            assert vshort.sel(time=slice(1996, 2000)).isnull().all()
            # Status vars are always present; neither run errored
            assert float(ds['is_partial_output'].sel(rgi_id=long_id)) == 0
            assert float(ds['is_partial_output'].sel(rgi_id=short_id)) == 0
            assert str(ds['error_during_run'].sel(rgi_id=short_id).values) == ''

    def test_compile_run_output_with_partial(self, hef_gdir, hef_copy_gdir,
                                             inversion_params, monkeypatch):
        # A run truncated by a mid-run error (store_output_on_error) must
        # compile, with its tail NaN and the error recorded in the output.
        import tempfile
        cfg.PARAMS['trapezoid_lambdas'] = 1
        cfg.PARAMS['store_output_on_error'] = True
        cfg.PARAMS['evolution_model'] = 'FluxBased'
        init_present_time_glacier(hef_gdir)
        init_present_time_glacier(hef_copy_gdir)

        # Full run first (before monkeypatching)
        run_from_climate_data(hef_gdir, ys=1985, ye=2000,
                              output_filesuffix='_pp')

        # Now make the dynamic run fail mid-simulation at 1992
        from oggm.core.flowline import FluxBasedModel
        orig_run_until = FluxBasedModel.run_until

        def failing_run_until(self, y1):
            if y1 > 1992:
                raise RuntimeError('Glacier exceeds domain boundaries, '
                                   'at year: {}'.format(y1))
            return orig_run_until(self, y1)

        monkeypatch.setattr(FluxBasedModel, 'run_until', failing_run_until)
        # continue_on_error so the partial file is written and the error
        # swallowed (the file still carries the error in its attributes)
        run_from_climate_data(hef_copy_gdir, ys=1985, ye=2000,
                              output_filesuffix='_pp', continue_on_error=True)

        full_id = hef_gdir.rgi_id
        part_id = hef_copy_gdir.rgi_id

        # Write to disk too, to exercise the (string) error var encoding
        tmpdir = tempfile.mkdtemp()
        try:
            out = os.path.join(tmpdir, 'compiled_pp.nc')
            utils.compile_run_output([hef_gdir, hef_copy_gdir],
                                     input_filesuffix='_pp', path=out)
            with xr.open_dataset(out) as ds:
                assert ds['time'].values[-1] == 2000
                vpart = ds.volume.sel(rgi_id=part_id)
                assert vpart.sel(time=slice(1985, 1992)).notnull().all()
                assert bool(vpart.sel(time=2000).isnull())
                assert ds.volume.sel(rgi_id=full_id).notnull().all()
                # Status recorded
                assert float(ds['is_partial_output'].sel(rgi_id=part_id)) == 1
                assert float(ds['is_partial_output'].sel(rgi_id=full_id)) == 0
                assert 'domain boundaries' in str(
                    ds['error_during_run'].sel(rgi_id=part_id).values)
                assert str(
                    ds['error_during_run'].sel(rgi_id=full_id).values) == ''
        finally:
            shutil.rmtree(tmpdir)

    @pytest.mark.slow
    def test_equilibrium_glacier_wide(self, hef_gdir, inversion_params):

        # As long as hef_gdir uses 1, we need to use 1 here as well
        cfg.PARAMS['trapezoid_lambdas'] = 1
        cfg.PARAMS['min_ice_thick_for_length'] = 1

        # We calibrate to zero
        df = massbalance.mb_calibration_from_scalar_mb(hef_gdir,
                                                       observations_filesuffix='_eq_glacier_wide',
                                                       calibrate_param1='temp_bias',
                                                       ref_mb=0,
                                                       ref_mb_years=(1970, 2001),
                                                       write_to_gdir=False)

        cl = massbalance.ConstantMassBalance
        mb_mod = massbalance.MultipleFlowlineMassBalance(hef_gdir,
                                                         melt_f=df['melt_f'],
                                                         temp_bias=df['temp_bias'],
                                                         prcp_fac=df['prcp_fac'],
                                                         y0=1985,
                                                         mb_model_class=cl)

        # We invert again
        massbalance.apparent_mb_from_any_mb(hef_gdir, mb_model=mb_mod,
                                            mb_years=(1970, 2001))

        inversion.mass_conservation_inversion(hef_gdir,
                                              fs=inversion_params['inversion_fs'],
                                              glen_a=inversion_params['inversion_glen_a'])
        init_present_time_glacier(hef_gdir)

        fls = hef_gdir.read_store('model_flowlines')
        model = FluxBasedModel(fls, mb_model=mb_mod, y0=0.,
                               fs=inversion_params['inversion_fs'],
                               glen_a=inversion_params['inversion_glen_a'],
                               mb_elev_feedback='never')

        ref_vol = model.volume_km3
        ref_area = model.area_km2
        ref_len = model.fls[-1].length_m

        np.testing.assert_allclose(ref_area, hef_gdir.rgi_area_km2)

        model.run_until_equilibrium(rate=1e-4)

        assert model.yr >= 30
        after_vol = model.volume_km3
        after_area = model.area_km2
        after_len = model.fls[-1].length_m

        np.testing.assert_allclose(ref_vol, after_vol, rtol=0.1)
        np.testing.assert_allclose(ref_area, after_area, rtol=0.01)
        np.testing.assert_allclose(ref_len, after_len, atol=200.01)

    @pytest.mark.slow
    def test_commitment(self, hef_gdir, inversion_params):

        # As long as hef_gdir uses 1, we need to use 1 here as well
        cfg.PARAMS['trapezoid_lambdas'] = 1
        init_present_time_glacier(hef_gdir)

        mb_mod = massbalance.ConstantMassBalance(hef_gdir, y0=2002 - 15)

        fls = hef_gdir.read_store('model_flowlines')
        model = FluxBasedModel(fls, mb_model=mb_mod, y0=0.,
                               fs=inversion_params['inversion_fs'],
                               glen_a=inversion_params['inversion_glen_a'])

        ref_area = model.area_km2
        np.testing.assert_allclose(ref_area, hef_gdir.rgi_area_km2)

        model.run_until_equilibrium()
        assert model.yr > 100

        after_vol_1 = model.volume_km3

        init_present_time_glacier(hef_gdir)

        glacier = hef_gdir.read_store('model_flowlines')

        fls = hef_gdir.read_store('model_flowlines')
        model = FluxBasedModel(fls, mb_model=mb_mod, y0=0.,
                               fs=inversion_params['inversion_fs'],
                               glen_a=inversion_params['inversion_glen_a'])

        ref_vol = model.volume_km3
        ref_area = model.area_km2
        np.testing.assert_allclose(ref_area, hef_gdir.rgi_area_km2)

        model.run_until_equilibrium()
        assert model.yr > 100

        after_vol_2 = model.volume_km3

        assert after_vol_1 < (0.5 * ref_vol)
        assert after_vol_2 < (0.5 * ref_vol)

        if do_plot:  # pragma: no cover
            plt.figure()
            plt.plot(glacier[-1].surface_h, 'b', label='start')
            plt.plot(model.fls[-1].surface_h, 'r', label='end')

            plt.plot(glacier[-1].bed_h, 'gray', linewidth=2)
            plt.legend(loc='best')
            plt.show()

    @pytest.mark.slow
    def test_random(self, hef_gdir, inversion_params):

        cfg.PARAMS['store_model_geometry'] = True

        init_present_time_glacier(hef_gdir)

        # Try something else here - find out the bias needed for 0 mb
        dfo = hef_gdir.read_yml('settings')
        df = massbalance.mb_calibration_from_scalar_mb(hef_gdir,
                                                       observations_filesuffix='_random',
                                                       calibrate_param1='temp_bias',
                                                       melt_f=dfo['melt_f'],
                                                       ref_mb=0,
                                                       ref_mb_years=(1970, 2001),
                                                       write_to_gdir=False)

        assert dfo['temp_bias'] == 0
        assert dfo['melt_f'] == df['melt_f']
        assert df['temp_bias'] < 0.5

        run_random_climate(hef_gdir, nyears=100, seed=6, y0=2002 - 15,
                           fs=inversion_params['inversion_fs'],
                           glen_a=inversion_params['inversion_glen_a'],
                           bias=0, output_filesuffix='_rdn',
                           temperature_bias=df['temp_bias'])
        run_constant_climate(hef_gdir, nyears=100, y0=2002 - 15,
                             fs=inversion_params['inversion_fs'],
                             glen_a=inversion_params['inversion_glen_a'],
                             bias=0, output_filesuffix='_ct',
                             temperature_bias=df['temp_bias'])

        paths = [hef_gdir.get_filepath('model_geometry', filesuffix='_rdn'),
                 hef_gdir.get_filepath('model_geometry', filesuffix='_ct'),
                 ]

        for path in paths:
            model = FileModel(path)
            vol = model.volume_km3_ts()
            area = model.area_km2_ts()
            np.testing.assert_allclose(vol.iloc[0], np.mean(vol),
                                       rtol=0.12)
            np.testing.assert_allclose(area.iloc[0], np.mean(area),
                                       rtol=0.1)

    @pytest.mark.slow
    def test_start_from_date(self, hef_gdir, inversion_params):

        cfg.PARAMS['store_model_geometry'] = True

        init_present_time_glacier(hef_gdir)
        run_constant_climate(hef_gdir, nyears=20, y0=1985,
                             fs=inversion_params['inversion_fs'],
                             glen_a=inversion_params['inversion_glen_a'],
                             bias=0, output_filesuffix='_ct')

        run_constant_climate(hef_gdir, nyears=10, y0=1985,
                             fs=inversion_params['inversion_fs'],
                             glen_a=inversion_params['inversion_glen_a'],
                             bias=0, output_filesuffix='_ct_1')
        run_constant_climate(hef_gdir, nyears=10, y0=1985,
                             fs=inversion_params['inversion_fs'],
                             glen_a=inversion_params['inversion_glen_a'],
                             init_model_filesuffix='_ct_1',
                             bias=0, output_filesuffix='_ct_2')

        ds = utils.compile_run_output([hef_gdir], input_filesuffix='_ct')
        ds1 = utils.compile_run_output([hef_gdir], input_filesuffix='_ct_1')
        ds2 = utils.compile_run_output([hef_gdir], input_filesuffix='_ct_2')

        ds_ = xr.concat([ds1.isel(time=slice(0, -1)), ds2], dim='time')
        np.testing.assert_allclose(ds.volume, ds_.volume, rtol=2e-5)

    @pytest.mark.slow
    def test_compile_calving(self, hef_gdir, gdir_calving):

        # This works because no calving output
        cfg.PARAMS['use_kcalving_for_run'] = False
        init_present_time_glacier(hef_gdir)
        init_present_time_glacier(gdir_calving)
        run_constant_climate(hef_gdir, nyears=10, y0=1985,
                             bias=0, output_filesuffix='_def')
        run_constant_climate(gdir_calving, nyears=10, y0=1985,
                             bias=0, output_filesuffix='_def')
        # tmp_file_size=1 means compiled output is written to disk and
        # not returned
        assert (
            utils.compile_run_output(
                [gdir_calving, hef_gdir], input_filesuffix="_def", tmp_file_size=1
            )
            is None
        )
        fp = os.path.join(cfg.PATHS["working_dir"], "run_output_def.nc")
        with xr.open_dataset(fp) as ds:
            ds = ds.load()
        assert sorted(ds.rgi_id.data) == sorted([gdir_calving.rgi_id, hef_gdir.rgi_id])
        assert np.all(np.isfinite(ds.volume.data))
        assert np.all(ds.volume.data > 0)

        # This should work although one calves the other not
        cfg.PARAMS['use_kcalving_for_run'] = True
        init_present_time_glacier(hef_gdir)
        init_present_time_glacier(gdir_calving)
        run_constant_climate(hef_gdir, nyears=10, y0=1985,
                             bias=0, output_filesuffix='_def')
        run_constant_climate(gdir_calving, nyears=10, water_level=0,
                             bias=0, y0=1985, output_filesuffix='_def')
        utils.compile_run_output([gdir_calving, hef_gdir],
                                 input_filesuffix='_def',
                                 tmp_file_size=1)
        with xr.open_dataset(fp) as ds:
            ds = ds.load()
        # gdir_calving is copy of HEF flagged tidewater, but no calving
        # actually occurs, so test finite, non-negative and non-decreasing.
        assert 'calving' in ds
        for i in range(2):
            calving = ds.calving.isel(rgi_id=i).data
            assert np.all(np.isfinite(calving))
            assert np.all(calving >= 0)
            assert np.all(np.diff(calving) >= 0)
        assert np.all(np.isfinite(ds.volume.data))
        assert np.all(ds.volume.data > 0)

    def test_start_from_spinup(self, hef_gdir):

        init_present_time_glacier(hef_gdir)
        cfg.PARAMS['store_model_geometry'] = True

        fls = hef_gdir.read_store('model_flowlines')
        vol = 0
        area = 0
        for fl in fls:
            vol += fl.volume_km3
            area += fl.area_km2
        assert hef_gdir.rgi_date == 2003

        # Make a dummy run for 0 years
        run_from_climate_data(hef_gdir, ye=2004, output_filesuffix='_1')

        fp = hef_gdir.get_filepath('model_geometry', filesuffix='_1')
        fmod = FileModel(fp)
        fmod.run_until(fmod.last_yr)
        np.testing.assert_allclose(fmod.area_km2, area)
        np.testing.assert_allclose(fmod.volume_km3, vol)

        # Again
        run_from_climate_data(hef_gdir, ye=2004, init_model_filesuffix='_1',
                              output_filesuffix='_2')
        fp = hef_gdir.get_filepath('model_geometry', filesuffix='_2')
        fmod = FileModel(fp)
        fmod.run_until(fmod.last_yr)
        np.testing.assert_allclose(fmod.area_km2, area)
        np.testing.assert_allclose(fmod.volume_km3, vol)

    def test_start_from_spinup_minmax_ys(self, hef_gdir):

        init_present_time_glacier(hef_gdir)
        cfg.PARAMS['store_model_geometry'] = True

        fls = hef_gdir.read_store('model_flowlines')
        vol = 0
        area = 0
        for fl in fls:
            vol += fl.volume_km3
            area += fl.area_km2
        assert hef_gdir.rgi_date == 2003

        # Make a dummy run for 0 years
        run_from_climate_data(hef_gdir, ye=2002, max_ys=2002,
                              output_filesuffix='_1')

        fp = hef_gdir.get_filepath('model_geometry', filesuffix='_1')
        fmod = FileModel(fp)
        fmod.run_until(fmod.last_yr)
        np.testing.assert_allclose(fmod.area_km2, area)
        np.testing.assert_allclose(fmod.volume_km3, vol)

        # Again
        run_from_climate_data(hef_gdir, ye=2005, min_ys=2005,
                              output_filesuffix='_2')
        fp = hef_gdir.get_filepath('model_geometry', filesuffix='_2')
        fmod = FileModel(fp)
        fmod.run_until(fmod.last_yr)
        np.testing.assert_allclose(fmod.area_km2, area)
        np.testing.assert_allclose(fmod.volume_km3, vol)

        # Again
        run_from_climate_data(hef_gdir, ys=2002, ye=2003,
                              init_model_filesuffix='_1',
                              output_filesuffix='_3')
        fp = hef_gdir.get_filepath('model_geometry', filesuffix='_3')
        fmod = FileModel(fp)
        fmod.run_until(fmod.last_yr)
        np.testing.assert_allclose(fmod.area_km2, area, rtol=0.05)
        np.testing.assert_allclose(fmod.volume_km3, vol, rtol=0.05)

        # Again to check that time is correct
        run_from_climate_data(hef_gdir, ys=None, ye=None,
                              init_model_filesuffix='_1',
                              output_filesuffix='_4')
        fp = hef_gdir.get_filepath('model_geometry', filesuffix='_4')
        fmod = FileModel(fp)
        assert fmod.y0 == 2002
        assert fmod.last_yr == 2003

    @pytest.mark.slow
    def test_cesm(self, hef_gdir):

        cfg.PARAMS['store_model_geometry'] = True

        gdir = hef_gdir

        # init
        f = get_demo_file('cesm.TREFHT.160001-200512.selection.nc')
        cfg.PATHS['cesm_temp_file'] = f
        f = get_demo_file('cesm.PRECC.160001-200512.selection.nc')
        cfg.PATHS['cesm_precc_file'] = f
        f = get_demo_file('cesm.PRECL.160001-200512.selection.nc')
        cfg.PATHS['cesm_precl_file'] = f
        gcm_climate.process_cesm_data(gdir)

        # Climate data
        fh = gdir.get_filepath('climate_historical')
        fcesm = gdir.get_filepath('gcm_data')
        try:
            decode_times = xr.coders.CFDatetimeCoder(use_cftime=True)
            cftime_kwargs = {'decode_times': decode_times}
        except AttributeError:
            cftime_kwargs = {'use_cftime': True}
        with xr.open_dataset(fh) as hist, xr.open_dataset(fcesm, **cftime_kwargs) as cesm:
            # Let's do some basic checks
            shist = hist.sel(time=slice('1961', '1990'))
            scesm = cesm.sel(time=slice('1961', '1990'))
            # Climate during the chosen period should be the same
            np.testing.assert_allclose(shist.temp.mean(),
                                       scesm.temp.mean(),
                                       rtol=1e-3)
            np.testing.assert_allclose(shist.prcp.mean(),
                                       scesm.prcp.mean(),
                                       rtol=1e-3)
            # And also the annual cycle
            scru = shist.groupby('time.month').mean(dim='time')
            scesm = scesm.groupby('time.month').mean(dim='time')
            np.testing.assert_allclose(scru.temp, scesm.temp, rtol=5e-3)
            np.testing.assert_allclose(scru.prcp, scesm.prcp, rtol=1e-3)

        # Mass balance models
        mb_cru = massbalance.MonthlyTIModel(gdir)
        mb_cesm = massbalance.MonthlyTIModel(gdir, filename='gcm_data')

        # Average over 1961-1990
        h, w = gdir.get_inversion_flowline_hw()
        yrs = np.arange(1961, 1991)
        ts1 = mb_cru.get_specific_mb(h, w, year=yrs)
        ts2 = mb_cesm.get_specific_mb(h, w, year=yrs)
        # due to nonlinear effects the MBs are not equivalent! See if they
        # aren't too far:
        assert np.abs(np.mean(ts1) - np.mean(ts2)) < 100

        # For my own interest, some statistics
        yrs = np.arange(1851, 2003)
        ts1 = mb_cru.get_specific_mb(h, w, year=yrs)
        ts2 = mb_cesm.get_specific_mb(h, w, year=yrs)
        if do_plot:
            df = pd.DataFrame(index=yrs)
            k1 = 'Histalp (mean={:.1f}, stddev={:.1f})'.format(np.mean(ts1),
                                                               np.std(ts1))
            k2 = 'CESM (mean={:.1f}, stddev={:.1f})'.format(np.mean(ts2),
                                                            np.std(ts2))
            df[k1] = ts1
            df[k2] = ts2

            df.plot()
            plt.plot(yrs,
                     df[k1].rolling(31, center=True, min_periods=15).mean(),
                     color='C0', linewidth=3)
            plt.plot(yrs,
                     df[k2].rolling(31, center=True, min_periods=15).mean(),
                     color='C1', linewidth=3)
            plt.title('SMB Hintereisferner Histalp VS CESM')
            plt.show()

        # See what that means for a run
        init_present_time_glacier(gdir)
        run_from_climate_data(gdir, ys=1961, ye=1990,
                              output_filesuffix='_hist')
        run_from_climate_data(gdir, ys=1961, ye=1990,
                              climate_filename='gcm_data',
                              output_filesuffix='_cesm')

        ds1 = utils.compile_run_output([gdir], input_filesuffix='_hist')
        ds2 = utils.compile_run_output([gdir], input_filesuffix='_cesm')

        assert_allclose(ds1.volume.isel(rgi_id=0, time=-1),
                        ds2.volume.isel(rgi_id=0, time=-1),
                        rtol=0.1)

        # Do a spinup run
        run_constant_climate(gdir, nyears=100, y0=1985,
                             temperature_bias=-1,
                             output_filesuffix='_spinup')
        run_from_climate_data(gdir, ys=1961, ye=1990,
                              init_model_filesuffix='_spinup',
                              output_filesuffix='_afterspinup')
        ds3 = utils.compile_run_output([gdir], path=False,
                                       input_filesuffix='_afterspinup')
        assert (ds1.volume.isel(rgi_id=0, time=-1).data <
                0.85 * ds3.volume.isel(rgi_id=0, time=-1).data)
        ds3.close()

        # Try the compile optimisation
        out = utils.compile_run_output([gdir, gdir, gdir],
                                       tmp_file_size=2,
                                       input_filesuffix='_hist',
                                       output_filesuffix='_rehist')
        assert out is None
        path = os.path.join(cfg.PATHS['working_dir'], 'run_output_rehist.nc')
        with xr.open_dataset(path) as ds:
            assert len(ds.rgi_id) == 3

    @pytest.mark.slow
    def test_elevation_feedback(self, hef_gdir):

        init_present_time_glacier(hef_gdir)

        feedbacks = ['annual', 'monthly', 'always', 'never']
        # Mutliproc
        tasks = []
        for feedback in feedbacks:
            tasks.append((run_random_climate,
                          dict(nyears=200, seed=5,
                               y0=1985, temperature_bias=-0.5,
                               mb_elev_feedback=feedback,
                               output_filesuffix=feedback,
                               store_monthly_step=True)))
        with warnings.catch_warnings():
            # Warning about MB model update
            warnings.filterwarnings("ignore", category=UserWarning)
            workflow.execute_parallel_tasks(hef_gdir, tasks)

        out = []
        for feedback in feedbacks:
            out.append(utils.compile_run_output([hef_gdir], path=False,
                                                input_filesuffix=feedback))

        # Check that volume isn't so different
        assert_allclose(out[0].volume, out[1].volume, rtol=0.05)
        assert_allclose(out[0].volume, out[2].volume, rtol=0.05)
        assert_allclose(out[1].volume, out[2].volume, rtol=0.05)
        # Except for "never", where things are different and less variable
        assert out[3].volume.min() > out[2].volume.min()
        assert out[3].volume.max() < out[2].volume.max()

        if do_plot:
            plt.figure()
            for ds, lab in zip(out, feedbacks):
                (ds.volume * 1e-9).plot(label=lab)
            plt.xlabel('Vol (km3)')
            plt.legend()
            plt.show()

    @pytest.mark.slow
    def test_fl_diag_quantiles(self, hef_gdir):
        cfg.PARAMS['store_fl_diagnostics'] = True

        # conduct three runs from which to calculate the quantiles
        output_suffixes = ['_run1', '_run2', '_run3']
        for i, output_suffix in enumerate(output_suffixes):
            run_random_climate(hef_gdir, y0=1985-i*5, nyears=10,
                               output_filesuffix=output_suffix, seed=i)

        # only calculate the median
        workflow.execute_entity_task(tasks.compute_fl_diagnostics_quantiles,
                                     hef_gdir,
                                     input_filesuffixes=output_suffixes,
                                     quantiles=0.5,
                                     output_filesuffix='_median'
                                     )

        # calculate 5th and 95th quantiles together
        workflow.execute_entity_task(tasks.compute_fl_diagnostics_quantiles,
                                     hef_gdir,
                                     input_filesuffixes=output_suffixes,
                                     quantiles=[0.05, 0.95],
                                     output_filesuffix='_iqr'
                                     )

        ft = 'fl_diagnostics'
        with xr.open_dataset(
                hef_gdir.get_filepath(ft, filesuffix=output_suffixes[0])) as ds:
            fl_ids = ds.flowlines.data

        for fl_id in fl_ids:
            # open data of current flowline
            ds_runs = []
            for output_suffix in output_suffixes:
                fp = hef_gdir.get_filepath(ft, filesuffix=output_suffix)
                with xr.open_dataset(fp, group=f'fl_{fl_id}') as ds:
                    ds_runs.append(ds.load())
            fp = hef_gdir.get_filepath(ft, filesuffix='_median')
            with xr.open_dataset(fp, group=f'fl_{fl_id}') as ds:
                ds_median = ds.load()
            fp = hef_gdir.get_filepath(ft, filesuffix='_iqr')
            with xr.open_dataset(fp, group=f'fl_{fl_id}') as ds:
                ds_iqr = ds.load()

            # computed quantiles should match run quantiles
            variables_to_check = ['volume_m3', 'area_m2', 'thickness_m']
            for var in variables_to_check:
                var_das = []
                for ds_run in ds_runs:
                    var_das.append(ds_run[var])
                var_stack = xr.concat(var_das, dim='runs')

                var_min = var_stack.min(dim='runs')
                var_max = var_stack.max(dim='runs')

                # The quantile files are float32: compare with float32
                # tolerances (atol for the values at the float32 limit)
                tol = dict(rtol=1e-6, atol=1e-6)
                var_median = ds_median[var]
                np.testing.assert_allclose(var_median,
                                           var_stack.median(dim="runs"), **tol)
                assert (var_min <= var_median).all()
                assert (var_median <= var_max).all()

                var_5th = ds_iqr.loc[{"quantile": 0.05}][var]
                var_95th = ds_iqr.loc[{"quantile": 0.95}][var]
                np.testing.assert_allclose(
                    var_5th, var_stack.quantile(0.05, dim="runs"), **tol
                )
                np.testing.assert_allclose(
                    var_95th, var_stack.quantile(0.95, dim="runs"), **tol
                )

                # median should be larger/smaller than 5th/95th quantile
                assert (var_median >= var_5th).all()
                assert (var_median <= var_95th).all()


@pytest.mark.test_env("models_dynamics")
class TestDynamicSpinupPeriods:
    """Tests for the order in which the spinup periods are tried.

    These are pure unit tests of _get_spinup_periods_to_run, no glacier
    involved. We express everything in start years, as this is easier to read
    (start year = target_yr - spinup_period).
    """

    @staticmethod
    def start_years(target_yr, ys, yr_min=1901, min_spinup_period=10,
                    spinup_start_yr_max=None, **kwargs):
        # mimic what run_dynamic_spinup does with spinup_start_yr and
        # spinup_start_yr_max before defining the periods
        if (spinup_start_yr_max is not None and
                target_yr - spinup_start_yr_max > min_spinup_period):
            min_spinup_period = target_yr - spinup_start_yr_max
        periods = _get_spinup_periods_to_run(
            target_yr=target_yr,
            spinup_period_initial=min(target_yr - ys, target_yr - yr_min),
            min_spinup_period=min_spinup_period,
            yr_min=yr_min,
            **kwargs)
        return [target_yr - period for period in periods]

    def test_default_behaviour(self):
        # without extra years we get the 'old' behaviour: the requested start
        # year, then two shorter spinups (down to spinup_start_yr_max). The
        # intermediate period is rounded up, so we always start at a whole year
        assert self.start_years(target_yr=2011, ys=1975,
                                spinup_start_yr_max=2000) == \
            [1975, 1987, 2000]  # intermediate period (36 + 11) / 2 -> 24

        # if the requested start year is later than spinup_start_yr_max the
        # spinup starts earlier than requested (and there is nothing to shorten)
        assert self.start_years(target_yr=2011, ys=2005,
                                spinup_start_yr_max=2000) == [2000]

    def test_extra_years_are_tried_last(self):
        # extra years always start before the requested start year, shortest
        # extension first, and only after all shorter spinups were tried
        assert self.start_years(target_yr=2011, ys=1975,
                                spinup_start_yr_max=2000,
                                spinup_extra_years_to_try=[20, 10]) == \
            [1975, 1987, 2000, 1965, 1955]

        # no shorter spinup periods if not allowed
        assert self.start_years(target_yr=2011, ys=1975,
                                spinup_start_yr_max=2000,
                                spinup_extra_years_to_try=[10, 20],
                                allow_shorter_spinup=False) == \
            [1975, 1965, 1955]

        # extra years which do not result in an earlier start year are ignored
        # (here the spinup must start at spinup_start_yr_max = 2000 anyway)
        assert self.start_years(target_yr=2011, ys=2005,
                                spinup_start_yr_max=2000,
                                spinup_extra_years_to_try=[10, 20]) == \
            [2000, 1995, 1985]

    def test_clipping_to_climate_data(self):
        # start years before the start of the climate data are clipped to it,
        # and we do not try the same start year twice
        assert self.start_years(target_yr=2011, ys=1975, yr_min=1950,
                                spinup_start_yr_max=2000,
                                spinup_extra_years_to_try=[10, 20, 30, 40]) == \
            [1975, 1987, 2000, 1965, 1955, 1950]

        # the requested start year itself is clipped as well, and then there is
        # no room left for the extra years to try
        assert self.start_years(target_yr=2011, ys=1975, yr_min=1979,
                                spinup_start_yr_max=2000,
                                spinup_extra_years_to_try=[10, 20]) == \
            [1979, 1989, 2000]

    def test_target_year_before_start_year(self):
        # if the outline is older than the requested start year the spinup
        # starts before the requested start year (min_spinup_period is used)
        assert self.start_years(target_yr=1971, ys=1975,
                                spinup_extra_years_to_try=[10, 20, 30]) == \
            [1961, 1955, 1945]

        # ... and this is not affected by allow_shorter_spinup
        assert self.start_years(target_yr=1971, ys=1975,
                                spinup_extra_years_to_try=[10, 20, 30],
                                allow_shorter_spinup=False) == \
            [1961, 1955, 1945]

    def test_period_first_try(self):
        # the period which was successful in the previous melt_f iteration is
        # tried after the shorter periods (as before), and not tried twice
        assert self.start_years(target_yr=2011, ys=1975,
                                spinup_start_yr_max=2000,
                                spinup_extra_years_to_try=[10],
                                spinup_period_first_try=2011 - 1990) == \
            [1975, 1987, 2000, 1990, 1965]

        # if it is already tried anyway it does not show up twice
        assert self.start_years(target_yr=2011, ys=1975,
                                spinup_start_yr_max=2000,
                                spinup_extra_years_to_try=[10],
                                spinup_period_first_try=2011 - 1965) == \
            [1975, 1987, 2000, 1965]

        # but a shorter one is ignored if shorter spinups are not allowed
        assert self.start_years(target_yr=2011, ys=1975,
                                spinup_start_yr_max=2000,
                                allow_shorter_spinup=False,
                                spinup_period_first_try=2011 - 2000) == [1975]


@pytest.mark.usefixtures('with_class_wd')
@pytest.mark.test_env("models_dynamics")
class TestDynamicSpinup:

    @pytest.mark.parametrize('minimise_for', ['area', 'volume'])
    @pytest.mark.slow
    @pytest.mark.skipif(not has_shapely2, reason="requires shapely2")
    def test_run_dynamic_spinup(self, hef_gdir, minimise_for):

        # value we want to match after dynamic spinup
        fls = hef_gdir.read_store('model_flowlines')
        ref_value = 0
        if minimise_for == 'area':
            unit = 'km2'
            unit_conversion = 1e6  # converting m2 and km2
            obs_var = 'ref_area_m2'
        elif minimise_for == 'volume':
            unit = 'km3'
            unit_conversion = 1e9  # converting m3 and km3
            obs_var = 'ref_volume_m3'
        else:
            raise ValueError('Unknown variable to minimise for!')
        var_name = f'{minimise_for}_{unit}'
        for fl in fls:
            ref_value += getattr(fl, var_name)
        # add to observations file
        # is needed because the test climate dataset has ye = 2003
        assert hef_gdir.rgi_date == 2003
        yr_rgi = 2002
        ref_value_obs_file = {
            'value': ref_value * unit_conversion,
            'year':  yr_rgi,
        }
        hef_gdir.observations[obs_var] = ref_value_obs_file

        precision_percent = 10
        # this value is chosen in a way that it effects the result in the 'area'
        # run but not in the 'volume' run
        precision_absolute = 0.1
        min_ice_thickness = 10
        # test version were the whole model evolution is saved and when it is
        # not saved
        for store_model_evolution in [True, False]:
            model_dynamic_spinup = run_dynamic_spinup(
                hef_gdir,
                minimise_for=minimise_for,
                precision_percent=precision_percent,
                precision_absolute=precision_absolute,
                min_ice_thickness=min_ice_thickness,
                output_filesuffix='_dynamic_spinup',
                store_model_evolution=store_model_evolution)

            # check if resulting model match wanted value with prescribed precision
            if var_name == 'area_km2':
                model_value = np.sum(
                    [np.sum(fl.bin_area_m2[fl.thick > min_ice_thickness])
                     for fl in model_dynamic_spinup.fls]) * 1e-6
            elif var_name == 'volume_km3':
                model_value = np.sum(
                    [np.sum((fl.section * fl.dx_meter)[fl.thick > min_ice_thickness])
                     for fl in model_dynamic_spinup.fls]) * 1e-9
            else:
                raise NotImplementedError(f'{var_name}')
            assert np.isclose(model_value, ref_value,
                              rtol=precision_percent / 100, atol=0)
            assert np.isclose(model_value, ref_value,
                              rtol=0, atol=precision_absolute)
            assert model_dynamic_spinup.yr == yr_rgi
            assert len(model_dynamic_spinup.fls) == len(fls)
            # but surface_h should not be the same
            # (also checks all individual flowlines has same number of grid points)
            assert not np.allclose(model_dynamic_spinup.fls[0].surface_h,
                                   fls[0].surface_h)
            assert not np.allclose(model_dynamic_spinup.fls[1].surface_h,
                                   fls[1].surface_h)
            assert not np.allclose(model_dynamic_spinup.fls[2].surface_h,
                                   fls[2].surface_h)

            # check if stuff is saved in model diagnostics
            gdir_diagnostics = hef_gdir.get_diagnostics()
            assert 'temp_bias_dynamic_spinup' in gdir_diagnostics.keys()
            assert 'dynamic_spinup_period' in gdir_diagnostics.keys()
            assert 'dynamic_spinup_forward_model_iterations' in gdir_diagnostics.keys()
            mismatch_key = f'{minimise_for}_mismatch_dynamic_spinup_{unit}_percent'
            assert mismatch_key in gdir_diagnostics.keys()

            # check if model geometry is correctly saved in gdir with
            fp = hef_gdir.get_filepath('model_geometry',
                                       filesuffix='_dynamic_spinup')
            fmod = FileModel(fp)
            if store_model_evolution:
                assert len(fmod.years) > 1
            else:
                assert len(fmod.years) == 1
            fmod.run_until(fmod.last_yr)
            assert np.isclose(getattr(model_dynamic_spinup, var_name),
                              getattr(fmod, var_name))
            assert fmod.last_yr == yr_rgi
            assert len(model_dynamic_spinup.fls) == len(fmod.fls)

        # test user provided target year and value
        target_yr = 2000
        if minimise_for == 'area':
            ref_value = 8.5
        elif minimise_for == 'volume':
            ref_value = 0.6
        model_dynamic_spinup_target_yr = run_dynamic_spinup(
            hef_gdir,
            overwrite_observations=True,
            target_yr=target_yr,
            target_value=ref_value,
            minimise_for=minimise_for,
            precision_percent=precision_percent,
            precision_absolute=precision_absolute,
            min_ice_thickness=min_ice_thickness,
            output_filesuffix='_dynamic_spinup',
            store_model_evolution=store_model_evolution)

        # check if resulting model match wanted value with prescribed precision
        if var_name == 'area_km2':
            model_value = np.sum(
                [np.sum(fl.bin_area_m2[fl.thick > min_ice_thickness])
                 for fl in model_dynamic_spinup_target_yr.fls]) * 1e-6
        elif var_name == 'volume_km3':
            model_value = np.sum(
                [np.sum((fl.section * fl.dx_meter)[fl.thick > min_ice_thickness])
                 for fl in model_dynamic_spinup_target_yr.fls]) * 1e-9
        else:
            raise NotImplementedError(f'{var_name}')
        assert np.isclose(model_value, ref_value,
                          rtol=precision_percent / 100, atol=0)
        assert np.isclose(model_value, ref_value,
                          rtol=0, atol=precision_absolute)
        assert model_dynamic_spinup_target_yr.yr == target_yr
        assert len(model_dynamic_spinup_target_yr.fls) == len(fls)

        # test if spinup_start_yr is handled correctly and overrides the spinup_period
        hef_gdir.observations[obs_var] = ref_value_obs_file
        spinup_start_yr = yr_rgi - 20
        model_dynamic_spinup_ys = run_dynamic_spinup(
            hef_gdir,
            spinup_period_initial=40,
            spinup_start_yr=spinup_start_yr,
            minimise_for=minimise_for,
            precision_percent=precision_percent,
            precision_absolute=precision_absolute,
            min_ice_thickness=min_ice_thickness,
            output_filesuffix='_dynamic_spinup_ys', )
        # check that is the same if we provide spinup_start_yr instead of spinup_period
        assert np.isclose(model_dynamic_spinup_ys.volume_km3,
                          model_dynamic_spinup.volume_km3)
        assert np.isclose(model_dynamic_spinup_ys.area_km2,
                          model_dynamic_spinup.area_km2)
        assert np.isclose(model_dynamic_spinup_ys.yr,
                          model_dynamic_spinup.yr)

        # Here start with test if errors are handled correctly by the dynamic
        # spinup function and if 'ignore_errors' works

        # create a flowline with zero ice
        fls_zero_ice = hef_gdir.read_store('model_flowlines')
        for i in range(len(fls_zero_ice)):
            fls_zero_ice[i].section = np.zeros(len(fls_zero_ice[i].section))

        # first we artificially produce some errors in hef_gdir using extreme kwargs
        error_settings = {
            'Not able to conduct one error free run. Error is "ice_free"':
                {'first_guess_t_spinup': 100},
            'The difference between the rgi_date and the start year of the '
            'climate data is too small to run a dynamic spinup!':
                {'min_spinup_period': 300},
            'Not able to conduct one error free run. Error is "out_of_domain"':
                {'first_guess_t_spinup': -100},
            'Could not find mismatch smaller 0.1%':
                {'precision_percent': 0.1},
            'The given reference value is Zero, no dynamic spinup possible!':
                {'target_value': 0, 'target_yr': yr_rgi,
                 'overwrite_observations': True},
        }

        for err_msg, kwarg_dyn_spn in error_settings.items():
            # test that error is thrown
            ignore_errors = False
            with pytest.raises(RuntimeError,
                               match=err_msg):
                run_dynamic_spinup(
                    hef_gdir,
                    minimise_for=minimise_for,
                    ye=2002,
                    ignore_errors=ignore_errors,
                    spinup_period_initial=10,
                    maxiter=2,
                    output_filesuffix='_dynamic_spinup',
                    **kwarg_dyn_spn)
            for filename in ['model_geometry', 'fl_diagnostics',
                             'model_diagnostics']:
                assert not os.path.exists(
                    hef_gdir.get_filepath(filename,
                                          filesuffix='_dynamic_spinup', ))

            # check that it passes with ignore_errors=True
            ignore_errors = True
            model = run_dynamic_spinup(
                hef_gdir,
                minimise_for=minimise_for,
                ye=2002,
                ignore_errors=ignore_errors,
                maxiter=2,
                output_filesuffix='_dynamic_spinup',
                **kwarg_dyn_spn)

            fmod = FileModel(fp)
            fmod.run_until(fmod.last_yr)
            assert np.isclose(getattr(model, var_name),
                              getattr(fmod, var_name))
            yr_min = hef_gdir.get_climate_info()['baseline_yr_0']
            yr_rgi = 2002
            assert fmod.last_yr == np.clip(yr_rgi, yr_min, None)
            assert len(model.fls) == len(fmod.fls)

        yr_rgi = 2000
        target_var = hef_gdir.observations[obs_var]
        target_var['value'] = ref_value * unit_conversion
        target_var['year'] = yr_rgi
        hef_gdir.observations[obs_var] = target_var
        yr_min = hef_gdir.get_climate_info()['baseline_yr_0']
        ye = hef_gdir.get_climate_info()['baseline_yr_1'] + 1
        precision_percent = 1
        precision_absolute = 1
        model_dynamic_spinup_ye, t_spinup = run_dynamic_spinup(
            hef_gdir,
            spinup_period_initial=40,
            spinup_start_yr=spinup_start_yr,
            ye=ye,
            return_t_spinup_best=True,
            minimise_for=minimise_for,
            precision_percent=precision_percent,
            precision_absolute=precision_absolute,
            output_filesuffix='_dynamic_spinup_historical', )

        assert isinstance(t_spinup, float)
        assert model_dynamic_spinup_ye.yr == ye
        ds = utils.compile_run_output(
            hef_gdir, input_filesuffix='_dynamic_spinup_historical', path=False)
        if minimise_for == 'volume':
            assert np.isclose(ds.loc[{'time': yr_rgi}].volume.values,
                              model_dynamic_spinup.volume_m3,
                              rtol=precision_percent,
                              atol=precision_absolute)
        elif minimise_for == 'area':
            assert np.isclose(ds.loc[{'time': yr_rgi}].area.values,
                              model_dynamic_spinup.area_m2,
                              rtol=precision_percent,
                              atol=precision_absolute)
        else:
            raise ValueError(f'Unknown parameter for minimise for '
                             f'"{minimise_for}"!')

        # test parameter and spinup_start_yr_max, should override spinup_period
        # to start at spinup_start_yr_max
        run_dynamic_spinup(
            hef_gdir,
            spinup_period_initial=5,
            spinup_start_yr=None,
            spinup_start_yr_max=1990,
            minimise_for=minimise_for,
            precision_percent=precision_percent,
            precision_absolute=precision_absolute,
            min_ice_thickness=min_ice_thickness,
            output_filesuffix='_dynamic_spinup_max_start', )
        ds = utils.compile_run_output(
            hef_gdir, input_filesuffix='_dynamic_spinup_max_start', path=False)
        assert ds.time.min().values == 1990

        # test that provided start_yr_max is inside climate data
        with pytest.raises(RuntimeError,
                           match='The provided maximum start year *'):
            run_dynamic_spinup(
                hef_gdir,
                minimise_for=minimise_for,
                spinup_start_yr_max=yr_min - 1)

        # test that provided start year is smaller than start_yr_max
        with pytest.raises(RuntimeError,
                           match='The provided start year *'):
            run_dynamic_spinup(
                hef_gdir,
                minimise_for=minimise_for,
                spinup_start_yr_max=yr_rgi - 10,
                spinup_start_yr=yr_rgi - 5)

        # test that provided ye is larger than target_yr
        with pytest.raises(RuntimeError,
                           match='The provided end year *'):
            run_dynamic_spinup(
                hef_gdir,
                minimise_for=minimise_for,
                target_yr=yr_rgi,
                ye=yr_rgi - 1)

        # test if provided model geometry works and some other principle
        # parameter tests (use_inversion_params_for_run and
        # store_model_geometry)
        cfg.PARAMS['use_inversion_params_for_run'] = False
        cfg.PARAMS['store_model_geometry'] = True
        workflow.execute_entity_task(tasks.run_from_climate_data, [hef_gdir],
                                     ys=yr_rgi - 1, ye=yr_rgi,
                                     output_filesuffix='_one_yr')
        run_dynamic_spinup(
            hef_gdir,
            minimise_for=minimise_for,
            init_model_filesuffix='_one_yr',
            init_model_yr=yr_rgi - 1,
            store_model_geometry=False)

        # test that error is raised if mb_elev_feedback not annual
        with pytest.raises(InvalidParamsError,
                           match='Only use annual mb_elev_feedback with the '
                                 'dynamic spinup function!'):
            run_dynamic_spinup(
                hef_gdir,
                minimise_for=minimise_for,
                mb_elev_feedback='monthly')

        # test that error is raised if used together with calving
        hef_gdir.settings['use_kcalving_for_run'] = True
        with pytest.raises(InvalidParamsError,
                           match='Dynamic spinup not tested with *'):
            run_dynamic_spinup(
                hef_gdir,
                minimise_for=minimise_for)
        hef_gdir.settings['use_kcalving_for_run'] = False
        cfg.PARAMS['use_inversion_params_for_run'] = True

        # test that fixed_geometry_spinup is added correctly if spinup period
        # is shorten due to too large precision
        if minimise_for == 'area':
            run_dynamic_spinup(
                hef_gdir,
                spinup_start_yr=1979,
                precision_percent=0.0027,
                minimise_for=minimise_for,
                output_filesuffix='_without_fixed_spinup',
                add_fixed_geometry_spinup=False)
            run_without_fixed_spinup = utils.compile_run_output(
                hef_gdir, input_filesuffix='_without_fixed_spinup', path=False)

            # now add fixed spinup to the whole period
            run_dynamic_spinup(
                hef_gdir,
                spinup_start_yr=1979,
                precision_percent=0.0027,
                minimise_for=minimise_for,
                output_filesuffix='_with_fixed_spinup',
                add_fixed_geometry_spinup=True)
            run_with_fixed_spinup = utils.compile_run_output(
                hef_gdir, input_filesuffix='_with_fixed_spinup', path=False)
            assert (run_without_fixed_spinup.time.values[0] >=
                    run_with_fixed_spinup.time.values[0])
            assert run_with_fixed_spinup.time.values[0] == 1979

    def test_run_dynamic_spinup_needs_diagnostic_variables(self, hef_gdir):
        # the area and volume at the target year are read from the stored
        # diagnostics: the variables are not added silently
        ovars = ['volume', 'area', 'length']
        # not in hef_gdir.settings: the directory is shared by the tests of
        # this class, while cfg.PARAMS is restored after each test
        cfg.PARAMS['store_diagnostic_variables'] = list(ovars)
        with pytest.raises(InvalidParamsError, match='area_min_h'):
            run_dynamic_spinup(hef_gdir)
        assert cfg.PARAMS['store_diagnostic_variables'] == ovars
        assert 'store_diagnostic_variables' not in hef_gdir.settings.data

    @pytest.mark.slow
    @pytest.mark.skipif(not has_shapely2, reason="requires shapely2")
    def test_run_dynamic_spinup_start_yr_after_target_yr(self, hef_gdir):
        # if the requested start year is after the target year (e.g. an outline
        # which is older than the start year of the simulation) the spinup
        # starts before the requested start year, using min_spinup_period
        fls = hef_gdir.read_store('model_flowlines')
        yr_rgi = 2002  # the test climate dataset ends in 2003
        hef_gdir.observations['ref_area_m2'] = {
            'value': np.sum([fl.area_m2 for fl in fls]),
            'year': yr_rgi,
        }

        min_spinup_period = 10
        model = run_dynamic_spinup(
            hef_gdir,
            minimise_for='area',
            precision_percent=10,
            precision_absolute=0.1,
            min_ice_thickness=10,
            spinup_start_yr=yr_rgi + 5,
            min_spinup_period=min_spinup_period,
            add_fixed_geometry_spinup=True,
            output_filesuffix='_spinup_start_after_target')

        assert model.yr == yr_rgi
        assert (hef_gdir.get_diagnostics()['dynamic_spinup_period'] ==
                min_spinup_period)
        # no fixed geometry spinup is added after the start of the dynamic run
        ds = utils.compile_run_output(
            hef_gdir, input_filesuffix='_spinup_start_after_target', path=False)
        assert ds.time.values[0] == yr_rgi - min_spinup_period

    @pytest.mark.parametrize("minimise_for", ["area", "volume"])
    @pytest.mark.slow
    @pytest.mark.skip(
        reason="Disabled since the new MB calibration "
        "(PR #1527). Needs a rewrite for the new "
        "architecture before it can run again"
    )
    @pytest.mark.skipif(not has_shapely2, reason="requires shapely2")
    def test_run_dynamic_spinup_special_cases(self, hef_gdir, minimise_for):

        if minimise_for == 'area':
            unit = 'km2'
        elif minimise_for == 'volume':
            unit = 'km3'
        else:
            raise ValueError('Unknown variable to minimise for!')
        var_name = f'{minimise_for}_{unit}'

        # for some errors we need to use other glaciers
        rgi_ids = {
            'RGI60-04.03249': 'Not able to minimise without ice '
                              'free glacier',
            'RGI60-04.03109': 'Not able to minimise! Problem is unknown, '
                              'need to check by hand!',
            'RGI60-04.02180': 'Not able to minimise without '
                              'exceeding the domain!',
        }
        gdirs = workflow.init_glacier_directories(
            rgi_ids.keys(), from_prepro_level=3, prepro_border=160,
            prepro_base_url='https://cluster.klima.uni-bremen.de/~oggm/test_gdirs/'
                            'oggm_v1.6/L3-L5_files/2023.1/elev_bands/W5E5/')

        for gdir in gdirs:
            # Test that the correct error is raised
            ignore_errors = False
            with pytest.raises(RuntimeError,
                               match=rgi_ids[gdir.rgi_id]):
                run_dynamic_spinup(gdir,
                                   minimise_for=minimise_for,
                                   output_filesuffix='_dynamic_spinup',
                                   maxiter=10,
                                   ignore_errors=ignore_errors,
                                   )
            # check that all _dynamic_spinup files are deleted if error occurred
            for filename in ['model_geometry', 'fl_diagnostics',
                             'model_diagnostics']:
                assert not os.path.exists(
                    gdir.get_filepath(filename,
                                      filesuffix='_dynamic_spinup', ))

            # check that ignore_error is working correctly
            ignore_errors = True

            model_dynamic_spinup_error, t_spinup_best = run_dynamic_spinup(
                gdir,
                minimise_for=minimise_for,
                output_filesuffix='_dynamic_spinup',
                maxiter=10,
                ignore_errors=ignore_errors,
                return_t_spinup_best=True)

            # check if model geometry is correctly saved in gdir
            fp = gdir.get_filepath('model_geometry',
                                   filesuffix='_dynamic_spinup')
            fmod = FileModel(fp)
            fmod.run_until(fmod.last_yr)
            assert np.isclose(getattr(model_dynamic_spinup_error, var_name),
                              getattr(fmod, var_name))
            yr_min = gdir.get_climate_info()['baseline_yr_0']
            yr_rgi = gdir.rgi_date + 1  # convert to hydro year
            assert fmod.last_yr == np.clip(yr_rgi, yr_min, None)
            assert len(model_dynamic_spinup_error.fls) == len(fmod.fls)
            assert np.isnan(t_spinup_best)

    @pytest.mark.parametrize('do_inversion', [True, False])
    @pytest.mark.parametrize('minimise_for', ['area', 'volume'])
    @pytest.mark.slow
    @pytest.mark.skipif(not has_shapely2, reason="requires shapely2")
    def test_run_dynamic_melt_f_calibration_with_dynamic_spinup(self,
                                                                minimise_for,
                                                                do_inversion):

        # use a prepro dir as the hef_gdir climate data only goes to 2003 and
        # for the geodetic data we need climate data up to 2020
        gdir = workflow.init_glacier_directories(
            ['RGI60-11.00897'],  # Hintereisferner
            from_prepro_level=3, prepro_border=160,
            prepro_base_url='https://cluster.klima.uni-bremen.de/~oggm/test_gdirs/'
                            'oggm_v1.6/L3-L5_files/2023.1/elev_bands/W5E5/')[0]

        # redo the calibration and inversion to be sure we start from a clean
        # state which is up to date with the current oggm implementation
        workflow.execute_entity_task(tasks.mb_calibration_from_geodetic_mb,
                                     gdir, )
        tasks.apparent_mb_from_any_mb(gdir, add_to_log_file=False,)
        # do inversion with A calibration to current volume
        fls_ref = gdir.read_store('model_flowlines')
        vol_m3_ref = np.sum([f.volume_m3 for f in fls_ref])
        workflow.calibrate_inversion_from_ref_table(
            [gdir], apply_fs_on_mismatch=True, error_on_mismatch=False,
            filter_inversion_output=True,
            ref_volume_m3=vol_m3_ref,
            add_to_log_file=False)

        # save original melt_f to be able to reset back to default for testing
        melt_f_orig = gdir.read_json('mb_calib')['melt_f']

        def reset_melt_f():
            mb_calib = gdir.read_json('mb_calib')
            mb_calib['melt_f'] = melt_f_orig
            gdir.write_json(mb_calib, 'mb_calib')

        # value we want to match after dynamic melt_f calibration with dynamic
        # spinup
        fls = gdir.read_store('model_flowlines')
        ref_value_dynamic_spinup = 0
        if minimise_for == 'area':
            unit = 'km2'
        elif minimise_for == 'volume':
            unit = 'km3'
        else:
            raise ValueError('Unknown variable to minimise for!')
        var_name = f'{minimise_for}_{unit}'
        for fl in fls:
            ref_value_dynamic_spinup += getattr(fl, var_name)

        ref_mb_period = cfg.PARAMS['geodetic_mb_period']

        yr0_ref_dmdtda, yr1_ref_dmdtda = ref_mb_period.split('_')
        yr0_ref_dmdtda = int(yr0_ref_dmdtda.split('-')[0])
        yr1_ref_dmdtda = int(yr1_ref_dmdtda.split('-')[0])

        df_ref_dmdtda = utils.get_geodetic_mb_dataframe(rgi_version='62').loc[gdir.rgi_id]
        sel = df_ref_dmdtda.loc[df_ref_dmdtda['period'] == ref_mb_period].iloc[0]
        ref_dmdtda = float(sel['dmdtda'])
        ref_dmdtda *= 1000  # kg m-2 yr-1
        err_ref_dmdtda = float(sel['err_dmdtda'])
        err_ref_dmdtda *= 1000  # kg m-2 yr-1

        if do_inversion:
            # before the run, check that the dyn model flowlines does not exist
            # only important if inversion is included, so original
            # model_flowlines are unchagned (to be able to conduct more dynamic
            # calibration runs in the same gdir)
            assert not gdir.has_file('model_flowlines', '_dyn_melt_f_calib')

        # conduct a run including a dynamic spinup and inversion
        melt_f_max = 1000 * 12 / 365
        precision_percent = 10
        precision_absolute = 0.1
        ye = gdir.get_climate_info()['baseline_yr_1'] + 1
        yr_rgi = gdir.rgi_date
        run_dynamic_melt_f_calibration(
            gdir, melt_f_max=melt_f_max,
            run_function=dynamic_melt_f_run_with_dynamic_spinup,
            kwargs_run_function={'minimise_for': minimise_for,
                                 'precision_percent': precision_percent,
                                 'precision_absolute': precision_absolute,
                                 'do_inversion': do_inversion},
            fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
            kwargs_fallback_function={'minimise_for': minimise_for,
                                      'precision_percent': precision_percent,
                                      'precision_absolute': precision_absolute,
                                      'do_inversion': do_inversion},
            output_filesuffix='_dyn_melt_f_calib_spinup_inversion',
            ys=1979, ye=ye)

        # this is used later
        ref_mb_hugonnet = gdir.observations['ref_mb']
        melt_f_hugonnet = gdir.settings['melt_f']

        # check that we are matching all desired ref values
        ds = utils.compile_run_output(
            gdir, input_filesuffix='_dyn_melt_f_calib_spinup_inversion',
            path=False)
        if minimise_for == 'volume':
            assert np.isclose(ds.loc[{'time': yr_rgi}].volume.values * 1e-9,
                              ref_value_dynamic_spinup,
                              rtol=precision_percent / 100,
                              atol=precision_absolute)
        elif minimise_for == 'area':
            assert np.isclose(ds.loc[{'time': yr_rgi}].area.values * 1e-6,
                              ref_value_dynamic_spinup,
                              rtol=precision_percent / 100,
                              atol=precision_absolute)
        dmdtda_mdl = ((ds.volume.loc[yr1_ref_dmdtda].values -
                       ds.volume.loc[yr0_ref_dmdtda].values) /
                      gdir.rgi_area_m2 /
                      (yr1_ref_dmdtda - yr0_ref_dmdtda) *
                      cfg.PARAMS['ice_density'])
        assert np.isclose(dmdtda_mdl, ref_dmdtda,
                          rtol=np.abs(err_ref_dmdtda / ref_dmdtda))
        assert gdir.get_diagnostics()['used_spinup_option'] == \
               'dynamic melt_f calibration (full success)'

        if do_inversion:
            # after the run, check that the dyn model flowlines exists and that
            # the original model flowlines are unchanged
            assert gdir.has_file('model_flowlines', '_dyn_melt_f_calib')
            assert np.all([np.all(getattr(fl_prev, 'surface_h') ==
                                  getattr(fl_now, 'surface_h')) and
                           np.all(getattr(fl_prev, 'bed_h') ==
                                  getattr(fl_now, 'bed_h'))
                           for fl_prev, fl_now in
                           zip(fls, gdir.read_store('model_flowlines'))])

        # test that error is raised if ignore_error=False
        reset_melt_f()

        with pytest.raises(RuntimeError,
                           match='Dynamic melt_f calibration not successful.*'):
            run_dynamic_melt_f_calibration(
                gdir, melt_f_max=melt_f_max,
                run_function=dynamic_melt_f_run_with_dynamic_spinup,
                kwargs_run_function={'minimise_for': minimise_for,
                                     'do_inversion': do_inversion,
                                     'precision_percent': 6,
                                     'maxiter': 2},
                fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
                kwargs_fallback_function={'minimise_for': minimise_for,
                                          'do_inversion': do_inversion,
                                          'precision_percent': 6,
                                          'maxiter': 2},
                output_filesuffix='_dyn_melt_f_calib_spinup_inversion_error',
                ignore_errors=False,
                ref_mb=ref_dmdtda, ref_mb_err=0.000001,
                ref_mb_period=gdir.settings['geodetic_mb_period'],
                overwrite_observations=True,
                maxiter=2)

        # test that error is raised if no dict is provided for local_variables
        # in dynamic_melt_f_run_with_dynamic_spinup
        for local_variables in [None, []]:
            with pytest.raises(ValueError,
                               match='You must provide a dict for '
                                     'local_variables.*'):
                dynamic_melt_f_run_with_dynamic_spinup(
                    gdir,
                    melt_f=gdir.read_json('mb_calib')['melt_f'],
                    yr0_ref_mb=yr0_ref_dmdtda,
                    yr1_ref_mb=yr1_ref_dmdtda,
                    fls_init=fls, ys=1980, ye=2020, do_inversion=do_inversion,
                    local_variables=local_variables)

        # test that error is raised if user provided dmdtda is given without an
        # error and vice versa
        for use_ref_dmdtda, use_err_ref_dmdtda in zip([ref_dmdtda, None],
                                                      [None, err_ref_dmdtda]):
            with pytest.raises(RuntimeError,
                               match='If you provide a reference geodetic '
                                     'mass balance .*'):
                run_dynamic_melt_f_calibration(
                    gdir, overwrite_observations=True,
                    melt_f_max=melt_f_max,
                    ref_mb=use_ref_dmdtda,
                    ref_mb_err=use_err_ref_dmdtda)

        # test that error is raised if user provided dmdtda error is 0 or
        # negative
        for use_err_ref_dmdtda in [0., -0.1]:
            with pytest.raises(RuntimeError,
                               match='The provided error for the geodetic '
                                     'mass-balance.*'):
                run_dynamic_melt_f_calibration(
                    gdir, overwrite_observations=True,
                    melt_f_max=melt_f_max,
                    ref_mb=ref_dmdtda,
                    ref_mb_err=use_err_ref_dmdtda)

        if minimise_for == 'area' and do_inversion:
            # test providing adapted observations through the observations file
            ref_mb_adapted = ref_mb_hugonnet
            # shift by two errors, so that the melt_f calibrated to hugonnet
            # is for sure outside the tolerance and the calibration must move
            ref_mb_adapted['value'] = (ref_mb_adapted['value'] +
                                       2 * ref_mb_adapted['err'])
            gdir.observations_filesuffix = '_hugonnet_adapted'
            gdir.observations['ref_mb'] = ref_mb_adapted

            # start from the melt_f calibrated to hugonnet (the runs above
            # changed it)
            gdir.settings_filesuffix = ''
            gdir.settings['melt_f'] = melt_f_hugonnet

            run_dynamic_melt_f_calibration(
                gdir,
                observations_filesuffix='_hugonnet_adapted',
                melt_f_max=melt_f_max,
                run_function=dynamic_melt_f_run_with_dynamic_spinup,
                kwargs_run_function={'minimise_for': minimise_for,
                                     'precision_percent': precision_percent,
                                     'precision_absolute': precision_absolute,
                                     'do_inversion': do_inversion},
                fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
                kwargs_fallback_function={'minimise_for': minimise_for,
                                          'precision_percent': precision_percent,
                                          'precision_absolute': precision_absolute,
                                          'do_inversion': do_inversion},
                output_filesuffix='_dyn_melt_f_hugonnet_adapted',
                ys=1979, ye=ye)

            # with a less negative geodetic mass balance the melt f should be
            # smaller after calibration
            assert gdir.settings['melt_f'] < melt_f_hugonnet

    @pytest.mark.parametrize("do_inversion", [True, False])
    @pytest.mark.parametrize("minimise_for", ["area", "volume"])
    @pytest.mark.slow
    @pytest.mark.skip(
        reason="Disabled since the new MB calibration "
        "(PR #1527). Needs a rewrite for the new "
        "architecture before it can run again"
    )
    @pytest.mark.skipif(not has_shapely2, reason="requires shapely2")
    def test_run_dynamic_melt_f_calibration_with_dynamic_spinup_special_cases(
            self, minimise_for, do_inversion):

        # use a prepro dir as the hef_gdir climate data only goes to 2003 and
        # for the geodetic data we need climate data up to 2020
        gdir = workflow.init_glacier_directories(
            ['RGI60-11.00897'],  # Hintereisferner
            from_prepro_level=3, prepro_border=160,
            prepro_base_url='https://cluster.klima.uni-bremen.de/~oggm/test_gdirs/'
                            'oggm_v1.6/L3-L5_files/2023.1/elev_bands/W5E5/')[0]

        # save original melt_f to be able to reset back to default for testing
        melt_f_orig = gdir.read_json('mb_calib')['melt_f']

        def reset_melt_f():
            mb_calib = gdir.read_json('mb_calib')
            mb_calib['melt_f'] = melt_f_orig
            gdir.write_json(mb_calib, 'mb_calib')

        # value we want to match after dynamic melt_f calibration with dynamic
        # spinup
        fls = gdir.read_store('model_flowlines')
        ref_value_dynamic_spinup = 0
        if minimise_for == 'area':
            unit = 'km2'
        elif minimise_for == 'volume':
            unit = 'km3'
        else:
            raise ValueError('Unknown variable to minimise for!')
        var_name = f'{minimise_for}_{unit}'
        for fl in fls:
            ref_value_dynamic_spinup += getattr(fl, var_name)

        ref_mb_period = cfg.PARAMS['geodetic_mb_period']

        yr0_ref_dmdtda, yr1_ref_dmdtda = ref_mb_period.split('_')
        yr0_ref_dmdtda = int(yr0_ref_dmdtda.split('-')[0])
        yr1_ref_dmdtda = int(yr1_ref_dmdtda.split('-')[0])

        df_ref_dmdtda = utils.get_geodetic_mb_dataframe(rgi_version='62').loc[gdir.rgi_id]
        sel = df_ref_dmdtda.loc[df_ref_dmdtda['period'] == ref_mb_period]
        ref_dmdtda = float(sel['dmdtda'].iloc[0])
        ref_dmdtda *= 1000  # kg m-2 yr-1
        err_ref_dmdtda = float(sel['err_dmdtda'].iloc[0])
        err_ref_dmdtda *= 1000  # kg m-2 yr-1

        melt_f_max = 1000 * 12 / 365
        precision_percent = 10
        precision_absolute = 0.1
        ye = gdir.get_climate_info()['baseline_yr_1'] + 1
        yr_rgi = gdir.rgi_date

        # successful run to compare to
        run_dynamic_melt_f_calibration(
            gdir, melt_f_max=melt_f_max,
            run_function=dynamic_melt_f_run_with_dynamic_spinup,
            kwargs_run_function={'minimise_for': minimise_for,
                                 'precision_percent': precision_percent,
                                 'precision_absolute': precision_absolute,
                                 'do_inversion': do_inversion},
            fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
            kwargs_fallback_function={'minimise_for': minimise_for,
                                      'precision_percent': precision_percent,
                                      'precision_absolute': precision_absolute,
                                      'do_inversion': do_inversion},
            output_filesuffix='_dyn_melt_f_calib_spinup_inversion',
            ys=1979, ye=ye)

        # check that we are matching all desired ref values
        ds = utils.compile_run_output(
            gdir, input_filesuffix='_dyn_melt_f_calib_spinup_inversion',
            path=False)
        dmdtda_mdl = ((ds.volume.loc[yr1_ref_dmdtda].values -
                       ds.volume.loc[yr0_ref_dmdtda].values) /
                      gdir.rgi_area_m2 /
                      (yr1_ref_dmdtda - yr0_ref_dmdtda) *
                      cfg.PARAMS['ice_density'])

        # test err_dmdtda_scaling_factor (not working for volume with inversion)
        if not (do_inversion and minimise_for == 'volume'):
            err_dmdtda_scaling_factor = 0.2
            run_dynamic_melt_f_calibration(
                gdir, melt_f_max=melt_f_max,
                ref_mb_err_scaling_factor=err_dmdtda_scaling_factor,
                run_function=dynamic_melt_f_run_with_dynamic_spinup,
                kwargs_run_function={'minimise_for': minimise_for,
                                     'precision_percent': precision_percent,
                                     'precision_absolute': precision_absolute,
                                     'do_inversion': do_inversion},
                fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
                kwargs_fallback_function={'minimise_for': minimise_for,
                                          'precision_percent': precision_percent,
                                          'precision_absolute': precision_absolute,
                                          'do_inversion': do_inversion},
                output_filesuffix='_dyn_melt_f_calib_err_scaling',
                ys=1979, ye=ye)

            # check that we are matching all desired ref values
            ds = utils.compile_run_output(
                gdir, input_filesuffix='_dyn_melt_f_calib_err_scaling',
                path=False)
            if minimise_for == 'volume':
                assert np.isclose(ds.loc[{'time': yr_rgi}].volume.values * 1e-9,
                                  ref_value_dynamic_spinup,
                                  rtol=precision_percent / 100,
                                  atol=precision_absolute)
            elif minimise_for == 'area':
                assert np.isclose(ds.loc[{'time': yr_rgi}].area.values * 1e-6,
                                  ref_value_dynamic_spinup,
                                  rtol=precision_percent / 100,
                                  atol=precision_absolute)
            dmdtda_mdl_scale = ((ds.volume.loc[yr1_ref_dmdtda].values -
                                 ds.volume.loc[yr0_ref_dmdtda].values) /
                                gdir.rgi_area_m2 /
                                (yr1_ref_dmdtda - yr0_ref_dmdtda) *
                                cfg.PARAMS['ice_density'])
            assert np.isclose(dmdtda_mdl_scale, ref_dmdtda,
                              rtol=np.abs(err_ref_dmdtda *
                                          err_dmdtda_scaling_factor / ref_dmdtda))
            # check that calibration without scaling factor is outside adapted
            # uncertainty (use previous result without err scaling factor), this
            # tests if the scaling factor has any effect
            assert not np.isclose(dmdtda_mdl, ref_dmdtda,
                                  rtol=np.abs(err_ref_dmdtda *
                                              err_dmdtda_scaling_factor /
                                              ref_dmdtda))
            assert gdir.get_diagnostics()['used_spinup_option'] == \
                   'dynamic melt_f calibration (full success)'
            err_scaling_key = 'dmdtda_dynamic_calibration_error_scaling_factor'
            assert gdir.get_diagnostics()[err_scaling_key] == \
                   err_dmdtda_scaling_factor

        # test that error is raised if user provides flowlines but want to
        # include inversion during dynamic melt_f calibration
        if do_inversion:
            # artificial change of flowlines to force error
            fls[0].thick = np.zeros(fls[0].nx)
            with pytest.raises(InvalidWorkflowError,
                               match='If you want to perform a dynamic '
                                     'melt_f calibration including an '
                                     'inversion*'):
                run_dynamic_melt_f_calibration(
                    gdir, melt_f_max=melt_f_max,
                    run_function=dynamic_melt_f_run_with_dynamic_spinup,
                    kwargs_run_function={'minimise_for': minimise_for,
                                         'precision_percent': precision_percent,
                                         'precision_absolute': precision_absolute,
                                         'do_inversion': do_inversion},
                    fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
                    kwargs_fallback_function={'minimise_for': minimise_for,
                                              'precision_percent': precision_percent,
                                              'precision_absolute': precision_absolute,
                                              'do_inversion': do_inversion},
                    output_filesuffix='_dyn_melt_f_calib_spinup_inversion',
                    ys=1979, ye=ye, init_model_fls=fls)

        # test that fallback function works as expected if ignore_error=True and
        # if the first guess can improve (but not enough)
        model_fallback = run_dynamic_melt_f_calibration(
            gdir, melt_f_max=melt_f_max,
            run_function=dynamic_melt_f_run_with_dynamic_spinup,
            kwargs_run_function={'minimise_for': minimise_for,
                                 'precision_percent': precision_percent,
                                 'precision_absolute': precision_absolute,
                                 'do_inversion': do_inversion},
            fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
            kwargs_fallback_function={'minimise_for': minimise_for,
                                      'precision_percent': precision_percent,
                                      'precision_absolute': precision_absolute,
                                      'do_inversion': do_inversion},
            output_filesuffix='_dyn_melt_f_calib_spinup_inversion_error',
            ignore_errors=True,
            ref_mb=ref_dmdtda, ref_mb_err=0.000001,
            maxiter=2)
        assert isinstance(model_fallback, oggm.core.flowline.FluxBasedModel)
        assert gdir.get_diagnostics()['used_spinup_option'] == \
               'dynamic melt_f calibration (part success)'
        ds = utils.compile_run_output(
            gdir, input_filesuffix='_dyn_melt_f_calib_spinup_inversion_error',
            path=False)
        if minimise_for == 'volume':
            assert np.isclose(ds.loc[{'time': yr_rgi}].volume.values * 1e-9,
                              ref_value_dynamic_spinup,
                              rtol=precision_percent / 100,
                              atol=precision_absolute)
        elif minimise_for == 'area':
            assert np.isclose(ds.loc[{'time': yr_rgi}].area.values * 1e-6,
                              ref_value_dynamic_spinup,
                              rtol=precision_percent / 100,
                              atol=precision_absolute)

        # test that fallback function works as expected if ignore_error=True and
        # if no successful run can be conducted
        model_fallback = run_dynamic_melt_f_calibration(
            gdir, melt_f_max=melt_f_max,
            run_function=dynamic_melt_f_run_with_dynamic_spinup,
            kwargs_run_function={'minimise_for': minimise_for,
                                 'precision_percent': 0.1,
                                 'precision_absolute': 0.0001,
                                 'maxiter': 2,
                                 'do_inversion': do_inversion},
            fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
            kwargs_fallback_function={'minimise_for': minimise_for,
                                      'precision_percent': 0.1,
                                      'precision_absolute': 0.0001,
                                      'maxiter': 2,
                                      'do_inversion': do_inversion},
            output_filesuffix='_dyn_melt_f_calib_spinup_inversion_error',
            ignore_errors=True,
            ref_mb=ref_dmdtda, ref_mb_err=0.000001,
            maxiter=2)
        assert isinstance(model_fallback, oggm.core.flowline.FluxBasedModel)
        assert gdir.get_diagnostics()['used_spinup_option'] == \
               'fixed geometry spinup'
        if do_inversion:
            # check that the dyn model flowlines are deleted if no success
            assert not os.path.isfile(
                os.path.join(gdir.dir, 'model_flowlines_dyn_melt_f_calib.pkl'))

        # test if fallback function is resetting melt_f correctly
        mb_calib_params = gdir.read_json('mb_calib')
        original_melt_f = mb_calib_params['melt_f']
        mb_calib_params['melt_f'] = original_melt_f - 10 * 12 / 365
        gdir.write_json(mb_calib_params, 'mb_calib')
        assert original_melt_f != gdir.read_json('mb_calib')['melt_f']
        dynamic_melt_f_run_with_dynamic_spinup_fallback(
            gdir,
            melt_f=original_melt_f,
            fls_init=gdir.read_store('model_flowlines'),
            ys=gdir.get_climate_info()['baseline_yr_0'],
            ye=gdir.get_climate_info()['baseline_yr_1'] + 1,
            minimise_for=minimise_for
        )
        assert original_melt_f == gdir.read_json('mb_calib')['melt_f']

        # only testing for area, because for volume we need to search for other
        # parameters for the test
        if minimise_for == 'area':
            # tests for user provided dmdtda
            reset_melt_f()

            delta_ref_dmdtda = 100
            delta_err_ref_dmdtda = -50
            run_dynamic_melt_f_calibration(
                gdir, melt_f_max=melt_f_max,
                ref_mb=ref_dmdtda + delta_ref_dmdtda,
                ref_mb_err=err_ref_dmdtda + delta_err_ref_dmdtda,
                run_function=dynamic_melt_f_run_with_dynamic_spinup,
                kwargs_run_function={'minimise_for': minimise_for,
                                     'precision_percent': precision_percent,
                                     'precision_absolute': precision_absolute,
                                     'do_inversion': do_inversion},
                fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
                kwargs_fallback_function={'minimise_for': minimise_for,
                                          'precision_percent': precision_percent,
                                          'precision_absolute': precision_absolute,
                                          'do_inversion': do_inversion},
                output_filesuffix='_dyn_melt_f_calib_spinup_inversion_user_dmdtda',
                ys=1979, ye=ye)
            ds = utils.compile_run_output(
                gdir, input_filesuffix='_dyn_melt_f_calib_spinup_inversion_user_dmdtda',
                path=False)
            dmdtda_mdl = ((ds.volume.loc[yr1_ref_dmdtda].values -
                           ds.volume.loc[yr0_ref_dmdtda].values) /
                          gdir.rgi_area_m2 /
                          (yr1_ref_dmdtda - yr0_ref_dmdtda) *
                          cfg.PARAMS['ice_density'])
            assert np.isclose(dmdtda_mdl, ref_dmdtda + delta_ref_dmdtda,
                              rtol=np.abs((err_ref_dmdtda + delta_err_ref_dmdtda) /
                                          (ref_dmdtda + delta_ref_dmdtda)))

            # check if spinup_start_year_max works as expected, for this use a
            # glacier where the period is shorten
            gdir = workflow.init_glacier_directories(
                ['RGI60-11.00033'],
                from_prepro_level=3, prepro_border=160,
                prepro_base_url='https://cluster.klima.uni-bremen.de/~oggm/test_gdirs/'
                                'oggm_v1.6/L3-L5_files/2023.1/elev_bands/W5E5/')[0]

            df_ref_dmdtda = utils.get_geodetic_mb_dataframe(rgi_version='62').loc[gdir.rgi_id]
            sel = df_ref_dmdtda.loc[df_ref_dmdtda['period'] == ref_mb_period].iloc[0]
            ref_dmdtda = float(sel['dmdtda'])
            ref_dmdtda *= 1000  # kg m-2 yr-1
            err_ref_dmdtda = float(sel['err_dmdtda'])
            err_ref_dmdtda *= 1000  # kg m-2 yr-1
            delta_ref_dmdtda = 100
            delta_err_ref_dmdtda = -50
            precision_percent = 1
            precision_absolute = 0.1
            ye = gdir.get_climate_info()['baseline_yr_1'] + 1

            # run without max spinup_start_yr_max
            run_dynamic_melt_f_calibration(
                gdir, melt_f_max=melt_f_max,
                ref_mb=ref_dmdtda + delta_ref_dmdtda,
                ref_mb_err=err_ref_dmdtda + delta_err_ref_dmdtda,
                run_function=dynamic_melt_f_run_with_dynamic_spinup,
                kwargs_run_function={'minimise_for': minimise_for,
                                     'precision_percent': precision_percent,
                                     'precision_absolute': precision_absolute,
                                     'do_inversion': do_inversion,
                                     'add_fixed_geometry_spinup': False},
                fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
                kwargs_fallback_function={'minimise_for': minimise_for,
                                          'precision_percent': precision_percent,
                                          'precision_absolute': precision_absolute,
                                          'do_inversion': do_inversion,
                                          'add_fixed_geometry_spinup': False},
                output_filesuffix='_dyn_melt_f_calib_spinup_reduce_period_no_limit',
                ys=1979, ye=ye)
            # run with max limit
            run_dynamic_melt_f_calibration(
                gdir, melt_f_max=melt_f_max,
                ref_mb=ref_dmdtda + delta_ref_dmdtda,
                ref_mb_err=err_ref_dmdtda + delta_err_ref_dmdtda,
                ignore_errors=True,
                run_function=dynamic_melt_f_run_with_dynamic_spinup,
                kwargs_run_function={'minimise_for': minimise_for,
                                     'spinup_start_yr_max': 1979,
                                     'add_fixed_geometry_spinup': False,
                                     'precision_percent': precision_percent,
                                     'precision_absolute': precision_absolute,
                                     'do_inversion': do_inversion},
                fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
                kwargs_fallback_function={'minimise_for': minimise_for,
                                          'spinup_start_yr_max': 1979,
                                          'add_fixed_geometry_spinup': False,
                                          'precision_percent': precision_percent,
                                          'precision_absolute': precision_absolute,
                                          'do_inversion': do_inversion},
                output_filesuffix='_dyn_melt_f_calib_spinup_reduce_period',
                ys=1979, ye=ye)

            with xr.open_dataset(
                    gdir.get_filepath(
                        'model_diagnostics',
                        filesuffix='_dyn_melt_f_calib_spinup_reduce_period_'
                                   'no_limit')) as ds:
                run_no_limit = ds.load()
            with xr.open_dataset(
                    gdir.get_filepath(
                        'model_diagnostics',
                        filesuffix='_dyn_melt_f_calib_spinup_reduce_period')) as ds:
                run_with_limit = ds.load()

            assert run_no_limit.time.values[0] > run_with_limit.time.values[0]
            assert run_with_limit.time.values[0] == 1979

            # test if add_fixed_geomtry_spinup of dynamic spinup works here as well
            # run with add_fixed_geometry_spinup
            run_dynamic_melt_f_calibration(
                gdir, melt_f_max=melt_f_max,
                ref_mb=ref_dmdtda + delta_ref_dmdtda,
                ref_mb_err=err_ref_dmdtda + delta_err_ref_dmdtda,
                ignore_errors=True,
                run_function=dynamic_melt_f_run_with_dynamic_spinup,
                kwargs_run_function={'minimise_for': minimise_for,
                                     'add_fixed_geometry_spinup': True,
                                     'precision_percent': precision_percent,
                                     'precision_absolute': precision_absolute,
                                     'do_inversion': do_inversion},
                fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
                kwargs_fallback_function={'minimise_for': minimise_for,
                                          'add_fixed_geometry_spinup': True,
                                          'precision_percent': precision_percent,
                                          'precision_absolute': precision_absolute,
                                          'do_inversion': do_inversion},
                output_filesuffix='_dyn_melt_f_calib_add_fixed_spinup',
                ys=1979, ye=ye)
            with xr.open_dataset(
                    gdir.get_filepath(
                        'model_diagnostics',
                        filesuffix='_dyn_melt_f_calib_add_fixed_spinup')) as ds:
                run_with_fixed_spinup = ds.load()

            assert (run_no_limit.time.values[0] >
                    run_with_fixed_spinup.time.values[0])
            assert run_with_fixed_spinup.time.values[0] == 1979
            # also compare the difference of spinup_start_yr_max and
            # add_fixed_geometry_spinup
            assert (run_with_limit.time.values[0] ==
                    run_with_fixed_spinup.time.values[0])
            assert (run_with_fixed_spinup.is_fixed_geometry_spinup.sum() <
                    run_with_limit.is_fixed_geometry_spinup.sum())

    @pytest.mark.slow
    @pytest.mark.skipif(not has_shapely2, reason="requires shapely2")
    def test_run_dynamic_melt_f_calibration_without_dynamic_spinup(self):

        # use a prepro dir as the hef_gdir climate data only goes to 2003 and
        # for the geodetic data we need climate data up to 2020
        gdir = workflow.init_glacier_directories(
            ['RGI60-11.00897'],  # Hintereisferner
            from_prepro_level=3, prepro_border=160,
            prepro_base_url='https://cluster.klima.uni-bremen.de/~oggm/test_gdirs/'
                            'oggm_v1.6/L3-L5_files/2023.1/elev_bands/W5E5/')[0]

        # redo the calibration and inversion to be sure we start from a clean
        # state which is up to date with the current oggm implementation
        workflow.execute_entity_task(tasks.mb_calibration_from_geodetic_mb,
                                     gdir, )
        tasks.apparent_mb_from_any_mb(gdir, add_to_log_file=False, )
        # do inversion with A calibration to current volume
        fls_ref = gdir.read_store('model_flowlines')
        vol_m3_ref = np.sum([f.volume_m3 for f in fls_ref])
        workflow.calibrate_inversion_from_ref_table(
            [gdir], apply_fs_on_mismatch=True, error_on_mismatch=False,
            filter_inversion_output=True,
            ref_volume_m3=vol_m3_ref,
            add_to_log_file=False)

        # save original melt_f to be able to reset back to default for testing
        melt_f_orig = gdir.read_json('mb_calib')['melt_f']

        def reset_melt_f():
            mb_calib = gdir.read_json('mb_calib')
            mb_calib['melt_f'] = melt_f_orig
            gdir.write_json(mb_calib, 'mb_calib')
            gdir.settings['melt_f'] = melt_f_orig

        # value we want to match after dynamic melt_f calibration
        ref_mb_period = cfg.PARAMS['geodetic_mb_period']

        yr0_ref_dmdtda, yr1_ref_dmdtda = ref_mb_period.split('_')
        yr0_ref_dmdtda = int(yr0_ref_dmdtda.split('-')[0])
        yr1_ref_dmdtda = int(yr1_ref_dmdtda.split('-')[0])

        df_ref_dmdtda = utils.get_geodetic_mb_dataframe(rgi_version='62').loc[gdir.rgi_id]
        sel = df_ref_dmdtda.loc[df_ref_dmdtda['period'] == ref_mb_period].iloc[0]
        ref_dmdtda = float(sel['dmdtda'])
        ref_dmdtda *= 1000  # kg m-2 yr-1
        err_ref_dmdtda = float(sel['err_dmdtda'])
        err_ref_dmdtda *= 1000  # kg m-2 yr-1

        # conduct the run
        melt_f_max = 1000 * 12 / 365
        ye = gdir.get_climate_info()['baseline_yr_1'] + 1
        yr_rgi = gdir.rgi_date
        run_dynamic_melt_f_calibration(
            gdir, melt_f_max=melt_f_max,
            run_function=dynamic_melt_f_run,
            fallback_function=dynamic_melt_f_run_fallback,
            output_filesuffix='_dyn_melt_f_calib',
            ys=1979, ye=ye)

        # check that we are matching all desired ref values
        ds = utils.compile_run_output(
            gdir, input_filesuffix='_dyn_melt_f_calib',
            path=False)
        dmdtda_mdl = ((ds.volume.loc[yr1_ref_dmdtda].values -
                       ds.volume.loc[yr0_ref_dmdtda].values) /
                      gdir.rgi_area_m2 /
                      (yr1_ref_dmdtda - yr0_ref_dmdtda) *
                      cfg.PARAMS['ice_density'])
        assert np.isclose(dmdtda_mdl, ref_dmdtda,
                          rtol=np.abs(err_ref_dmdtda / ref_dmdtda))
        assert gdir.get_diagnostics()['used_spinup_option'] == \
               'dynamic melt_f calibration (full success)'

        # test err_dmdtda_scaling_factor
        err_dmdtda_scaling_factor = 0.01
        run_dynamic_melt_f_calibration(
            gdir, melt_f_max=melt_f_max,
            ref_mb_err_scaling_factor=err_dmdtda_scaling_factor,
            run_function=dynamic_melt_f_run,
            fallback_function=dynamic_melt_f_run_fallback,
            output_filesuffix='_dyn_melt_f_calib_err_scaling',
            ys=1979, ye=ye)
        # check that we are matching all desired ref values
        ds = utils.compile_run_output(
            gdir, input_filesuffix='_dyn_melt_f_calib_err_scaling',
            path=False)

        dmdtda_mdl_scale = ((ds.volume.loc[yr1_ref_dmdtda].values -
                             ds.volume.loc[yr0_ref_dmdtda].values) /
                            gdir.rgi_area_m2 /
                            (yr1_ref_dmdtda - yr0_ref_dmdtda) *
                            cfg.PARAMS['ice_density'])
        assert np.isclose(dmdtda_mdl_scale, ref_dmdtda,
                          rtol=np.abs(err_ref_dmdtda *
                                      err_dmdtda_scaling_factor / ref_dmdtda))
        # check that calibration without scaling factor is outside adapted
        # uncertainty (use previous result without err scaling factor), this
        # tests if the scaling factor has any effect
        assert not np.isclose(dmdtda_mdl, ref_dmdtda,
                              rtol=np.abs(err_ref_dmdtda *
                                          err_dmdtda_scaling_factor /
                                          ref_dmdtda))
        assert gdir.get_diagnostics()['used_spinup_option'] == \
               'dynamic melt_f calibration (full success)'

        # tests for user provided dmdtda
        reset_melt_f()

        delta_ref_dmdtda = 100
        delta_err_ref_dmdtda = -50
        run_dynamic_melt_f_calibration(
            gdir, melt_f_max=melt_f_max,
            ref_mb=ref_dmdtda + delta_ref_dmdtda,
            ref_mb_err=err_ref_dmdtda + delta_err_ref_dmdtda,
            ref_mb_period=cfg.PARAMS['geodetic_mb_period'],
            overwrite_observations=True,
            run_function=dynamic_melt_f_run,
            fallback_function=dynamic_melt_f_run_fallback,
            output_filesuffix='_dyn_melt_f_calib_user_dmdtda',
            ys=1979, ye=ye)
        ds = utils.compile_run_output(
            gdir, input_filesuffix='_dyn_melt_f_calib_user_dmdtda',
            path=False)
        dmdtda_mdl = ((ds.volume.loc[yr1_ref_dmdtda].values -
                       ds.volume.loc[yr0_ref_dmdtda].values) /
                      gdir.rgi_area_m2 /
                      (yr1_ref_dmdtda - yr0_ref_dmdtda) *
                      cfg.PARAMS['ice_density'])
        assert np.isclose(dmdtda_mdl, ref_dmdtda + delta_ref_dmdtda,
                          rtol=np.abs((err_ref_dmdtda + delta_err_ref_dmdtda) /
                                      (ref_dmdtda + delta_ref_dmdtda)))

        # test that error is raised if ignore_error=False
        reset_melt_f()

        with pytest.raises(RuntimeError,
                           match='Dynamic melt_f calibration not successful.*'):
            run_dynamic_melt_f_calibration(
                gdir, melt_f_max=melt_f_max,
                run_function=dynamic_melt_f_run,
                fallback_function=dynamic_melt_f_run,
                output_filesuffix='_dyn_melt_f_calib_error',
                ignore_errors=False,
                ref_mb=ref_dmdtda, ref_mb_err=0.000001,
                ref_mb_period=cfg.PARAMS['geodetic_mb_period'],
                overwrite_observations=True,
                maxiter=2)
        # test that fallback function works as expected if ignore_error=True and
        # if the tolerance cannot be reached. Whether the second guess improves
        # the first depends on how far the first guess is from the optimum,
        # we only check that the label is consistent with the outcome
        model_fallback = run_dynamic_melt_f_calibration(
            gdir, melt_f_max=melt_f_max,
            run_function=dynamic_melt_f_run,
            fallback_function=dynamic_melt_f_run_fallback,
            output_filesuffix='_dyn_melt_f_calib_spinup_inversion_error',
            ignore_errors=True,
            ref_mb=ref_dmdtda, ref_mb_err=0.000001,
            ref_mb_period=cfg.PARAMS['geodetic_mb_period'],
            overwrite_observations=True,
            maxiter=2)
        assert isinstance(model_fallback, oggm.core.flowline.FluxBasedModel)
        diag = gdir.get_diagnostics()
        if diag['melt_f_dynamic_calibration'] == \
                diag['melt_f_before_dynamic_calibration']:
            assert diag['used_spinup_option'] == 'dynamic spinup only'
        else:
            assert diag['used_spinup_option'] == \
                   'dynamic melt_f calibration (part success)'
        assert 'Could not find mismatch' in \
               diag['run_dynamic_melt_f_calibration_stop_reason']

        # test that fallback function works as expected if ignore_error=True and
        # if no successful run can be conducted
        model_fallback = run_dynamic_melt_f_calibration(
            gdir, melt_f_max=melt_f_max,
            run_function=dynamic_melt_f_run,
            kwargs_run_function={'cfl_number': 1e-8},  # force an error
            fallback_function=dynamic_melt_f_run_fallback,
            output_filesuffix='_dyn_melt_f_calib_error',
            ignore_errors=True,
            ref_mb=ref_dmdtda, ref_mb_err=0.000001,
            ref_mb_period=cfg.PARAMS['geodetic_mb_period'],
            overwrite_observations=True,
            maxiter=2)
        assert isinstance(model_fallback, oggm.core.flowline.FluxBasedModel)
        assert gdir.get_diagnostics()['used_spinup_option'] == 'no spinup'

        # test that error is raised if user provided dmdtda is given without an
        # error and vice versa
        for use_ref_dmdtda, use_err_ref_dmdtda in zip([ref_dmdtda, None],
                                                      [None, err_ref_dmdtda]):
            with pytest.raises(RuntimeError,
                               match='If you provide a reference geodetic '
                                     'mass balance .*'):
                run_dynamic_melt_f_calibration(
                    gdir, observations_filesuffix='_failing_test',
                    melt_f_max=melt_f_max,
                    run_function=dynamic_melt_f_run,
                    fallback_function=dynamic_melt_f_run_fallback,
                    ref_mb=use_ref_dmdtda,
                    ref_mb_err=use_err_ref_dmdtda,
                    ref_mb_period=cfg.PARAMS['geodetic_mb_period'],
                    overwrite_observations=True,
                )

        # test error is raised if given years outside of geodetic period
        with pytest.raises(RuntimeError,
                           match='The provided ye is smaller than the end year'
                                 ' of the given *'):
            run_dynamic_melt_f_calibration(
                gdir, melt_f_max=melt_f_max,
                run_function=dynamic_melt_f_run,
                fallback_function=dynamic_melt_f_run_fallback,
                ye=yr1_ref_dmdtda - 1)

        with pytest.raises(RuntimeError,
                           match='The provided ys is larger than the start year'
                                 ' of the given *'):
            run_dynamic_melt_f_calibration(
                gdir, melt_f_max=melt_f_max,
                run_function=dynamic_melt_f_run,
                fallback_function=dynamic_melt_f_run_fallback,
                ys=yr0_ref_dmdtda + 1)

        # test initialisation from an previous glacier geometry
        gdir.settings['store_model_geometry'] = True
        workflow.execute_entity_task(tasks.run_from_climate_data, [gdir],
                                     ys=yr_rgi, ye=yr_rgi + 1,
                                     output_filesuffix='_one_yr')
        run_dynamic_melt_f_calibration(
            gdir, observations_filesuffix='_one_yr',
            melt_f_max=melt_f_max,
            init_model_filesuffix='_one_yr',
            run_function=dynamic_melt_f_run,
            fallback_function=dynamic_melt_f_run_fallback)

    def test_run_dynamic_melt_f_calibration_search(self, hef_gdir, case_dir):
        # tests the minimisation itself with a fake run_function, for which
        # dmdtda decreases linearly with melt_f (as it does in reality)
        gdir = tasks.copy_to_basedir(hef_gdir, base_dir=case_dir, setup='all')

        ref_mb = -1000.
        slope = 200.  # kg m-2 yr-1 per unit of melt_f
        target = {'melt_f': None, 'max_ok': np.inf, 'mismatch_fct': None}

        def fake_run(gdir, melt_f=None, set_local_variables=False, **kwargs):
            if set_local_variables:
                return None
            if melt_f > target['max_ok']:
                raise RuntimeError('Fake model error.')
            define_new_melt_f_in_gdir(gdir, melt_f)
            if target['mismatch_fct'] is not None:
                return None, ref_mb + target['mismatch_fct'](melt_f)
            return None, ref_mb - slope * (melt_f - target['melt_f'])

        def fake_fallback(gdir, **kwargs):
            gdir.add_to_diagnostics('used_spinup_option', 'fallback')

        def calib(melt_f_init, ref_mb_err=20., maxiter=20):
            gdir.settings['melt_f'] = melt_f_init
            run_dynamic_melt_f_calibration(
                gdir, ref_mb=ref_mb, ref_mb_err=ref_mb_err,
                ref_mb_period='2000-01-01_2020-01-01',
                overwrite_observations=True,
                melt_f_min=1.5, melt_f_max=17, maxiter=maxiter,
                ignore_errors=True, ys=2000, ye=2020,
                run_function=fake_run, fallback_function=fake_fallback)
            return gdir.get_diagnostics()

        # the target is further away than the distance to melt_f_min, which
        # was not reachable when the step length only considered melt_f_min
        target['melt_f'] = 12
        diag = calib(5)
        assert diag['used_spinup_option'] == \
               'dynamic melt_f calibration (full success)'
        assert np.isclose(gdir.settings['melt_f'], 12, atol=0.1)
        assert diag['run_dynamic_melt_f_calibration_stop_reason'] is None

        # starting at melt_f_max the second guess must go down, not be
        # clipped to melt_f_max (it went the wrong way before)
        target['melt_f'] = 15
        diag = calib(17)
        assert diag['used_spinup_option'] == \
               'dynamic melt_f calibration (full success)'
        assert np.isclose(gdir.settings['melt_f'], 15, atol=0.1)

        # with a linear response the second guess is in the right direction:
        # it improves the first guess, so this is a part success
        target['melt_f'] = 12
        diag = calib(5, ref_mb_err=1e-6, maxiter=2)
        assert diag['used_spinup_option'] == \
               'dynamic melt_f calibration (part success)'
        assert diag['melt_f_dynamic_calibration'] > 5
        assert 'Could not find mismatch' in \
               diag['run_dynamic_melt_f_calibration_stop_reason']

        # a non-monotonic response (as seen with the dynamic spinup): the
        # third guess is worse than the second, and the spline proposes the
        # third guess again. Instead we bisect the narrowest sign change
        # (between the first and the third guess) and find the root
        def mismatch_fct(melt_f):
            if melt_f <= 5.75:
                return 81 + (melt_f - 5.4) * 30
            return 91.5 - (melt_f - 5.75) * 826
        target['mismatch_fct'] = mismatch_fct
        diag = calib(6)
        assert diag['used_spinup_option'] == \
               'dynamic melt_f calibration (full success)'
        assert np.abs(mismatch_fct(gdir.settings['melt_f'])) < 20
        assert diag['run_dynamic_melt_f_calibration_iterations'] == 4
        target['mismatch_fct'] = None

        # all runs above the first guess fail: the error recovery searches
        # back towards the first guess, which stays the best guess
        target['max_ok'] = 5
        diag = calib(5)
        assert diag['used_spinup_option'] == 'dynamic spinup only'
        assert np.isclose(gdir.settings['melt_f'], 5)
        assert diag['run_dynamic_melt_f_calibration_stop_reason']
        # the recovery tried more than once (it stopped after one try before)
        assert diag['run_dynamic_melt_f_calibration_iterations'] > 3

    def test_run_dynamic_melt_f_calibration_recovers_from_error_at_limit(
            self, hef_gdir, case_dir):
        # if run_function fails with melt_f at a limit, calibration
        # should retry with a different limit instead of falling back.
        gdir = tasks.copy_to_basedir(hef_gdir, base_dir=case_dir, setup='all')
        melt_f_initial = gdir.settings['melt_f']
        ref_mb = -500.
        ref_mb_err = 100.

        calls = []

        def fake_run_function(gdir, melt_f=None, set_local_variables=False,
                              **kwargs):
            if set_local_variables:
                return
            define_new_melt_f_in_gdir(gdir, melt_f)
            calls.append(melt_f)
            if len(calls) == 1:
                # large positive mismatch pushes the second guess above the
                # upper melt_f limit
                return None, ref_mb + 10 * ref_mb_err
            elif len(calls) == 2:
                # fail while melt_f sits at the upper limit
                raise RuntimeError('planned error at melt_f limit')
            return None, ref_mb

        def fake_fallback_function(*args, **kwargs):
            raise AssertionError('fallback_function must not be called')

        run_dynamic_melt_f_calibration(
            gdir, observations_filesuffix='_recovery_test',
            ref_mb=ref_mb, ref_mb_err=ref_mb_err,
            ref_mb_period='1980-01-01_2000-01-01',
            ys=1980, ye=2000,
            # with these limits, melt_f_max_step_length is 1
            melt_f_min=1, melt_f_max=melt_f_initial + 10,
            melt_f_max_step_length_minimum=1.,
            run_function=fake_run_function,
            fallback_function=fake_fallback_function,
            output_filesuffix='_dyn_melt_f_recovery')

        # first guess, failing run at the upper limit, successful retry
        assert len(calls) == 3
        assert np.isclose(calls[0], melt_f_initial)
        # second guess was clipped to the upper limit
        assert np.isclose(calls[1], melt_f_initial + 1.)
        # retry below the failing limit in steps of melt_f_max_step_length / 10
        assert np.isclose(calls[2], melt_f_initial + 1. - 0.1)
        assert gdir.settings['used_spinup_option'] == \
               'dynamic melt_f calibration (full success)'


@pytest.mark.usefixtures('with_class_wd')
@pytest.mark.test_env("models_dynamics")
class TestHydro:

    def test_hydro_needs_mass(self, hef_gdir):
        # the check is done before the run
        def run_task(*args, **kwargs):
            raise AssertionError('the run should not start')

        cfg.PARAMS['store_model_geometry'] = True
        cfg.PARAMS['store_diagnostic_variables'] = ['volume', 'area']
        with pytest.raises(InvalidParamsError, match="'mass'"):
            tasks.run_with_hydro(hef_gdir, run_task=run_task)

    @pytest.mark.slow
    @pytest.mark.parametrize('store_monthly_hydro', [False, True], ids=['annual', 'monthly'])
    def test_hydro_out_from_no_glacier(self, hef_gdir, inversion_params, store_monthly_hydro):

        gdir = hef_gdir

        # Add debug vars
        cfg.PARAMS['store_diagnostic_variables'] = ALL_DIAGS
        # Needed for this to run
        cfg.PARAMS['store_model_geometry'] = True

        init_present_time_glacier(gdir)
        tasks.run_with_hydro(gdir, run_task=tasks.run_constant_climate,
                             store_monthly_hydro=store_monthly_hydro,
                             y0=1985, nyears=50, zero_initial_glacier=True,
                             output_filesuffix='_const')

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_const')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf = ds[sel_vars].to_dataframe().iloc[:-1]

        # Sanity checks
        # Tot prcp here is constant (constant climate)
        odf['tot_prcp'] = (odf['liq_prcp_off_glacier'] +
                           odf['liq_prcp_on_glacier'] +
                           odf['snowfall_off_glacier'] +
                           odf['snowfall_on_glacier'])
        # assert_allclose(odf['tot_prcp'], odf['tot_prcp'].iloc[0])
        # this test fails because snowfall_on_glacier changes, as the
        # formerly negative melt_on_glacier was added to snowfall_on_glacier
        # let's check instead if the remainning years are close:
        assert_allclose(odf['tot_prcp'].iloc[1:], odf['tot_prcp'].iloc[1])

        # So is domain area
        odf['dom_area'] = odf['on_area'] + odf['off_area']
        assert_allclose(odf['dom_area'], odf['dom_area'].iloc[0])

        # Glacier area is the same (remove on_area?)
        assert_allclose(odf['on_area'], odf['area_m2'])

        # Our MB is the same as the glacier dyn one
        odf['reconstructed_vol'] = odf['model_mb'].cumsum() / cfg.PARAMS['ice_density']
        assert_allclose(odf['volume_m3'].iloc[1:], odf['reconstructed_vol'].iloc[:-1])

        # Mass-conservation
        odf['runoff'] = (odf['melt_on_glacier'] +
                         odf['melt_off_glacier'] +
                         odf['liq_prcp_on_glacier'] +
                         odf['liq_prcp_off_glacier'])

        mass_in_glacier = odf['volume_m3'].iloc[-1] * cfg.PARAMS['ice_density']
        mass_in_snow = odf['snow_bucket'].iloc[-1]
        mass_in = odf['tot_prcp'].iloc[:-1].sum()
        mass_out = odf['runoff'].iloc[:-1].sum()
        assert_allclose(mass_in - mass_out - mass_in_snow - mass_in_glacier,
                        0, atol=1e-2)  # 0.01 kg is OK as numerical error

        # At the very first timesep there is no glacier so the
        # melt_on_glacier var is negative - this is a numerical artifact
        # from the residual
        # assert_allclose(odf['melt_on_glacier'].iloc[0],
        #                - odf['residual_mb'].iloc[0])
        # we changed that: if negative, the absolute value should go to snowfall_on_glacier
        # let's check that (this happens also at other times than the first step,
        # but only in the first step it always happens)
        assert_allclose(odf['snowfall_on_glacier'].iloc[0],
                        odf['residual_mb'].iloc[0])
        # check if melt on glacier is always above or equal zero
        assert np.all(odf['melt_on_glacier'] >= 0)
        # Now with zero ref area
        tasks.run_with_hydro(gdir, run_task=tasks.run_constant_climate,
                             store_monthly_hydro=store_monthly_hydro,
                             y0=1985, nyears=50, zero_initial_glacier=True,
                             ref_area_from_y0=True, output_filesuffix='_const_y0')

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_const_y0')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf = ds[sel_vars].to_dataframe().iloc[:-1]

        # Sanity checks
        # Tot prcp here is not constant but grows always since glacier area grows
        odf['tot_prcp'] = (odf['liq_prcp_off_glacier'] +
                           odf['liq_prcp_on_glacier'] +
                           odf['snowfall_off_glacier'] +
                           odf['snowfall_on_glacier'])
        assert np.all(odf['tot_prcp'].iloc[1:].values -
                      odf['tot_prcp'].iloc[:-1].values > 0)

        # So is domain area
        odf['dom_area'] = odf['on_area'] + odf['off_area']
        assert np.all(odf['dom_area'].iloc[1:].values -
                      odf['dom_area'].iloc[:-1].values > 0)

        # Glacier area is the same (remove on_area?)
        assert_allclose(odf['on_area'], odf['area_m2'])

        # Our MB is the same as the glacier dyn one
        odf['reconstructed_vol'] = odf['model_mb'].cumsum() / cfg.PARAMS['ice_density']
        assert_allclose(odf['volume_m3'].iloc[1:], odf['reconstructed_vol'].iloc[:-1])

        # Mass-conservation
        odf['runoff'] = (odf['melt_on_glacier'] +
                         odf['melt_off_glacier'] +
                         odf['liq_prcp_on_glacier'] +
                         odf['liq_prcp_off_glacier'])

        mass_in_glacier = odf['volume_m3'].iloc[-1] * cfg.PARAMS['ice_density']
        mass_in_snow = odf['snow_bucket'].iloc[-1]
        mass_in = odf['tot_prcp'].iloc[:-1].sum()
        mass_out = odf['runoff'].iloc[:-1].sum()
        assert_allclose(mass_in - mass_out - mass_in_snow - mass_in_glacier,
                        0, atol=1e-2)  # 0.01 kg is OK as numerical error

        # At the very first timesep there is no glacier so the
        # melt_on_glacier var is negative - this is a numerical artifact
        # from the residual
        # assert_allclose(odf['melt_on_glacier'].iloc[0],
        #                - odf['residual_mb'].iloc[0])
        # we changed, that, if negative, the absolute value should go to snowfall_on_glacier
        # let's check that (this happens also at other times than the first step,
        # but only in the first step it always happens)
        assert_allclose(odf['snowfall_on_glacier'].iloc[0],
                        odf['residual_mb'].iloc[0])

        # check if melt on glacier is always above or equal zero
        assert np.all(odf['melt_on_glacier'] >= 0)

    @pytest.mark.slow
    @pytest.mark.parametrize('store_monthly_hydro', [False, True], ids=['annual', 'monthly'])
    def test_hydro_out_commitment(self, hef_gdir, inversion_params, store_monthly_hydro):

        gdir = hef_gdir

        # Add debug vars
        cfg.PARAMS['store_diagnostic_variables'] = ALL_DIAGS
        # Needed for this to run
        cfg.PARAMS['store_model_geometry'] = True

        init_present_time_glacier(gdir)
        tasks.run_with_hydro(gdir, run_task=tasks.run_constant_climate,
                             store_monthly_hydro=store_monthly_hydro,
                             nyears=100, y0=2002 - 5, halfsize=5,
                             output_filesuffix='_const')

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_const')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf = ds[sel_vars].to_dataframe().iloc[:-1]

        # Sanity checks
        # Tot prcp here is constant (constant climate)
        odf['tot_prcp'] = (odf['liq_prcp_off_glacier'] +
                           odf['liq_prcp_on_glacier'] +
                           odf['snowfall_off_glacier'] +
                           odf['snowfall_on_glacier'])
        # this test failed in test above, maybe just a coincidence
        # that it works here
        assert_allclose(odf['tot_prcp'], odf['tot_prcp'].iloc[0])

        # Glacier area is the same (remove on_area?)
        assert_allclose(odf['on_area'], odf['area_m2'])

        # Our MB is the same as the glacier dyn one
        reconstructed_vol = (odf['model_mb'].cumsum() / cfg.PARAMS['ice_density'] +
                             odf['volume_m3'].iloc[0])
        assert_allclose(odf['volume_m3'].iloc[1:], reconstructed_vol.iloc[:-1])

        # Mass-conservation
        odf['runoff'] = (odf['melt_on_glacier'] +
                         odf['melt_off_glacier'] +
                         odf['liq_prcp_on_glacier'] +
                         odf['liq_prcp_off_glacier'])

        mass_in_glacier_end = odf['volume_m3'].iloc[-1] * cfg.PARAMS['ice_density']
        mass_in_glacier_start = odf['volume_m3'].iloc[0] * cfg.PARAMS['ice_density']

        mass_in_snow = odf['snow_bucket'].iloc[-1]
        mass_in = odf['tot_prcp'].iloc[:-1].sum()
        mass_out = odf['runoff'].iloc[:-1].sum()
        assert_allclose(mass_in_glacier_end,
                        mass_in_glacier_start + mass_in - mass_out - mass_in_snow,
                        atol=1e-2)  # 0.01 kg is OK as numerical error

        # Qualitative assessments
        assert odf['melt_on_glacier'].iloc[-1] < odf['melt_on_glacier'].iloc[0] * 0.7
        assert odf['liq_prcp_off_glacier'].iloc[-1] > odf['liq_prcp_on_glacier'].iloc[-1]
        assert odf['liq_prcp_off_glacier'].iloc[0] < odf['liq_prcp_on_glacier'].iloc[0]

        # Residual MB should not be crazy large
        frac = odf['residual_mb'] / odf['melt_on_glacier']
        assert_allclose(frac, 0, atol=0.025)

        # check if melt on glacier is always above or equal zero
        assert np.all(odf['melt_on_glacier'] >= 0)

    @pytest.mark.slow
    @pytest.mark.parametrize('store_monthly_hydro', [True, False], ids=['monthly', 'annual'])
    def test_hydro_out_past_climate(self, hef_gdir, inversion_params, store_monthly_hydro):

        gdir = hef_gdir
        gdir.rgi_date = 1990

        # Add debug vars
        cfg.PARAMS['store_diagnostic_variables'] = ALL_DIAGS
        # Needed for this to run
        cfg.PARAMS['store_model_geometry'] = True

        init_present_time_glacier(gdir)
        tasks.run_with_hydro(gdir, run_task=tasks.run_from_climate_data,
                             store_monthly_hydro=store_monthly_hydro,
                             min_ys=1980, output_filesuffix='_hist')

        tasks.run_with_hydro(gdir, run_task=tasks.run_from_climate_data,
                             store_monthly_hydro=store_monthly_hydro,
                             fixed_geometry_spinup_yr=1980,
                             output_filesuffix='_spin')

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_hist')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf = ds[sel_vars].to_dataframe().iloc[:-1]

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_spin')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf_spin = ds[sel_vars].to_dataframe().iloc[:-1]

        # Sanity checks
        odf['tot_prcp'] = (odf['liq_prcp_off_glacier'] +
                           odf['liq_prcp_on_glacier'] +
                           odf['snowfall_off_glacier'] +
                           odf['snowfall_on_glacier'])

        # Glacier area is the same (remove on_area?)
        assert_allclose(odf['on_area'], odf['area_m2'])

        # Our MB is the same as the glacier dyn one
        reconstructed_vol = (odf['model_mb'].cumsum() / cfg.PARAMS['ice_density'] +
                             odf['volume_m3'].iloc[0])
        assert_allclose(odf['volume_m3'].iloc[1:], reconstructed_vol.iloc[:-1])

        # Mass-conservation
        odf['runoff'] = (odf['melt_on_glacier'] +
                         odf['melt_off_glacier'] +
                         odf['liq_prcp_on_glacier'] +
                         odf['liq_prcp_off_glacier'])

        mass_in_glacier_end = odf['volume_m3'].iloc[-1] * cfg.PARAMS['ice_density']
        mass_in_glacier_start = odf['volume_m3'].iloc[0] * cfg.PARAMS['ice_density']

        mass_in_snow = odf['snow_bucket'].iloc[-1]
        mass_in = odf['tot_prcp'].iloc[:-1].sum()
        mass_out = odf['runoff'].iloc[:-1].sum()
        assert_allclose(mass_in_glacier_end,
                        mass_in_glacier_start + mass_in - mass_out - mass_in_snow,
                        atol=1e-2)  # 0.01 kg is OK as numerical error

        # Mass-conservation spinup
        odf_spin['tot_prcp'] = (odf_spin['liq_prcp_off_glacier'] +
                                odf_spin['liq_prcp_on_glacier'] +
                                odf_spin['snowfall_off_glacier'] +
                                odf_spin['snowfall_on_glacier'])

        odf_spin['runoff'] = (odf_spin['melt_on_glacier'] +
                              odf_spin['melt_off_glacier'] +
                              odf_spin['liq_prcp_on_glacier'] +
                              odf_spin['liq_prcp_off_glacier'])

        mass_in_glacier_end = odf_spin['volume_m3'].iloc[-1] * cfg.PARAMS['ice_density']
        mass_in_glacier_start = odf_spin['volume_m3'].iloc[0] * cfg.PARAMS['ice_density']

        mass_in_snow = odf_spin['snow_bucket'].iloc[-1]
        mass_in = odf_spin['tot_prcp'].iloc[:-1].sum()
        mass_out = odf_spin['runoff'].iloc[:-1].sum()
        assert_allclose(mass_in_glacier_end,
                        mass_in_glacier_start + mass_in - mass_out - mass_in_snow,
                        atol=1e-2)  # 0.01 kg is OK as numerical error
        # Other checks
        assert_allclose(odf_spin['is_fixed_geometry_spinup'].loc[:1990], 1)

        # Residual MB should not be crazy large
        frac = odf['residual_mb'] / odf['melt_on_glacier']
        assert_allclose(frac, 0, atol=0.05)
        # In the spinup run the residual is zero for the spinup part
        assert_allclose(odf_spin['residual_mb'].loc[:1990], 0)

        # Area-weighted temperatures
        for vn in ['temp_on_glacier', 'temp_ref_area']:
            assert np.all(np.isfinite(odf[vn]))
            assert np.all((odf[vn] > -20) & (odf[vn] < 5))
        # The fixed geometry one is a pure climate diagnostic: recompute it
        # here from the reference geometry the task used (default: max area
        # over the run, surface elevation of the first year)
        fmod = FileModel(gdir.get_filepath('model_geometry', filesuffix='_hist'))
        ref_elevs = [fl.surface_h.copy() for fl in fmod.fls]
        ref_areas = [fl.bin_area_m2 * 0 for fl in fmod.fls]
        for yr in fmod.years[:-1]:
            fmod.run_until(yr)
            for ref_area, fl in zip(ref_areas, fmod.fls):
                ref_area[:] = np.maximum(ref_area, fl.bin_area_m2)
        mbmod = massbalance.MonthlyTIModel(gdir)
        for yr in [odf.index[0], odf.index[-1]]:
            num, den = 0, 0
            for ref_area, ref_elev in zip(ref_areas, ref_elevs):
                t = mbmod.get_annual_climate(ref_elev, year=yr)[0]
                num += np.sum(t * ref_area)
                den += np.sum(ref_area)
            assert_allclose(odf['temp_ref_area'].loc[yr], num / den)

        # Also check output stuff
        nds = utils.compile_run_output([gdir], input_filesuffix='_hist')
        assert nds.residual_mb.attrs['unit'] == 'kg yr-1'
        assert nds.temp_ref_area.attrs['unit'] == 'degC'
        assert_allclose(nds['snowfall_on_glacier'].squeeze()[:-1],
                        odf['snowfall_on_glacier'])
        if 'month_2d' in nds:
            # 3d vars
            sel_vars = [v for v in nds.variables if 'month_2d' in nds[v].dims]
            odf_ma = nds[sel_vars].mean(dim=('time', 'rgi_id')).to_dataframe()
            odf_ma.columns = [c.replace('_monthly', '') for c in odf_ma.columns]
            # Runoff peak should follow a temperature curve
            assert_allclose(odf_ma['melt_on_glacier'].idxmax(), 8)
            # Temperature peaks in summer as well
            assert_allclose(odf_ma['temp_ref_area'].idxmax(), 8)
            # The annual value is the average of the monthly ones
            assert_allclose(nds['temp_ref_area_monthly'].mean(dim='month_2d'),
                            nds['temp_ref_area'])

        # check if melt on glacier is always above or equal zero
        assert np.all(odf['melt_on_glacier'] >= 0)

    @pytest.mark.slow
    def test_hydro_ref_area(self, hef_gdir, inversion_params):

        gdir = hef_gdir
        gdir.rgi_date = 1990

        # Add debug vars
        cfg.PARAMS['store_diagnostic_variables'] = ALL_DIAGS
        # Needed for this to run
        cfg.PARAMS['store_model_geometry'] = True

        init_present_time_glacier(gdir)
        tasks.run_with_hydro(gdir, run_task=tasks.run_from_climate_data,
                             store_monthly_hydro=False,
                             fixed_geometry_spinup_yr=1980,
                             ref_area_from_y0=True,
                             ye=1999,
                             output_filesuffix='_hist')
        tasks.run_with_hydro(gdir, run_task=tasks.run_from_climate_data,
                             store_monthly_hydro=False,
                             init_model_filesuffix='_hist',
                             ref_geometry_filesuffix='_hist',
                             ref_area_from_y0=True,
                             output_filesuffix='_run')

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_hist')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf_hist = ds[sel_vars].to_dataframe().iloc[:-1]

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_run')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf_run = ds[sel_vars].to_dataframe().iloc[:-1]

        assert odf_hist.index[0] == 1980
        assert odf_hist.index[-1] == 1998  # this matches because last year is removed above
        assert odf_run.index[0] == 1999

        odf = pd.concat([odf_hist, odf_run])
        # Domain area is constant and equal to the first year
        # Except at the beginning of the simulation where the glacier
        # advances a little
        odf['dom_area'] = odf['on_area'] + odf['off_area']
        assert_allclose(odf['dom_area'], odf['dom_area'].iloc[0], rtol=3e-3)
        assert_allclose(odf['dom_area'].iloc[0], odf['dom_area'].iloc[-1])

    @pytest.mark.slow
    def test_hydro_dynamical_spinup(self, hef_gdir, inversion_params):

        gdir = hef_gdir
        gdir.rgi_date = 1990

        # Add debug vars
        gdir.settings['store_diagnostic_variables'] = ALL_DIAGS
        # Needed for this to run
        gdir.settings['store_model_geometry'] = True

        init_present_time_glacier(gdir)
        tasks.run_with_hydro(gdir, run_task=tasks.run_dynamic_spinup,
                             store_monthly_hydro=True,
                             ref_area_from_y0=True,
                             output_filesuffix='_spinup')
        tasks.run_with_hydro(gdir, run_task=tasks.run_from_climate_data,
                             store_monthly_hydro=True,
                             init_model_filesuffix='_spinup',
                             ref_geometry_filesuffix='_spinup',
                             ref_area_from_y0=True,
                             output_filesuffix='_run')

        utils.merge_consecutive_run_outputs(gdir,
                                            input_filesuffix_1='_spinup',
                                            input_filesuffix_2='_run',
                                            output_filesuffix='_merged')

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_merged')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf = ds[sel_vars].to_dataframe().iloc[:-1]

        # Domain area is constant and equal to the first year
        odf['dom_area'] = odf['on_area'] + odf['off_area']

        # Sanity checks
        odf['tot_prcp'] = (odf['liq_prcp_off_glacier'] +
                           odf['liq_prcp_on_glacier'] +
                           odf['snowfall_off_glacier'] +
                           odf['snowfall_on_glacier'])

        # Glacier area is the same (remove on_area?)
        assert_allclose(odf['on_area'], odf['area_m2'])

        # Our MB is the same as the glacier dyn one
        reconstructed_vol = (odf['model_mb'].cumsum() / cfg.PARAMS['ice_density'] +
                             odf['volume_m3'].iloc[0])
        assert_allclose(odf['volume_m3'].iloc[1:], reconstructed_vol.iloc[:-1])

        # Ensure mass-conservation even at junction?
        odf['runoff'] = (odf['melt_on_glacier'] +
                         odf['melt_off_glacier'] +
                         odf['liq_prcp_on_glacier'] +
                         odf['liq_prcp_off_glacier'])

        mass_in_glacier_end = odf['volume_m3'].iloc[-1] * cfg.PARAMS['ice_density']
        mass_in_glacier_start = odf['volume_m3'].iloc[0] * cfg.PARAMS['ice_density']

        mass_in_snow = odf['snow_bucket'].iloc[-1]
        mass_in = odf['tot_prcp'].iloc[:-1].sum()
        mass_out = odf['runoff'].iloc[:-1].sum()
        assert_allclose(mass_in_glacier_end,
                        mass_in_glacier_start + mass_in - mass_out - mass_in_snow,
                        atol=1e-2)  # 0.01 kg is OK as numerical error

        # Residual MB should not be crazy large
        frac = odf['residual_mb'] / odf['melt_on_glacier']
        assert_allclose(frac, 0, atol=0.05)

        # check if melt on glacier is always above or equal zero
        assert np.all(odf['melt_on_glacier'] >= 0)

    @pytest.mark.parametrize('do_inversion', [True, False])
    @pytest.mark.slow
    @pytest.mark.skipif(not has_shapely2, reason="requires shapely2")
    def test_hydro_dynamic_melt_f_with_dynamic_spinup(self, inversion_params,
                                                      do_inversion):

        gdir = workflow.init_glacier_directories(
            ['RGI60-11.00897'],  # Hintereisferner
            from_prepro_level=3, prepro_border=160,
            prepro_base_url='https://cluster.klima.uni-bremen.de/~oggm/test_gdirs/'
                            'oggm_v1.6/L3-L5_files/2023.1/elev_bands/W5E5/')[0]

        # Add debug vars
        cfg.PARAMS['store_diagnostic_variables'] = ALL_DIAGS
        # Needed for this to run
        cfg.PARAMS['store_model_geometry'] = True

        melt_f_max = 1000 * 12 / 365
        tasks.run_with_hydro(
            gdir, run_task=tasks.run_dynamic_melt_f_calibration,
            store_monthly_hydro=True, ref_area_from_y0=True,
            output_filesuffix='_dyn_melt_f_calib', melt_f_max=melt_f_max,
            run_function=dynamic_melt_f_run_with_dynamic_spinup,
            kwargs_run_function={'do_inversion': do_inversion},
            fallback_function=dynamic_melt_f_run_with_dynamic_spinup_fallback,
            kwargs_fallback_function={'do_inversion': do_inversion},)

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_dyn_melt_f_calib')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf = ds[sel_vars].to_dataframe().iloc[:-1]

        # Domain area is constant and equal to the first year
        odf['dom_area'] = odf['on_area'] + odf['off_area']

        # Sanity checks
        odf['tot_prcp'] = (odf['liq_prcp_off_glacier'] +
                           odf['liq_prcp_on_glacier'] +
                           odf['snowfall_off_glacier'] +
                           odf['snowfall_on_glacier'])

        # Glacier area is the same (remove on_area?)
        assert_allclose(odf['on_area'], odf['area_m2'])

        # Our MB is the same as the glacier dyn one
        reconstructed_vol = (odf['model_mb'].cumsum() / cfg.PARAMS['ice_density'] +
                             odf['volume_m3'].iloc[0])
        assert_allclose(odf['volume_m3'].iloc[1:], reconstructed_vol.iloc[:-1])

        # Ensure mass-conservation even at junction?
        odf['runoff'] = (odf['melt_on_glacier'] +
                         odf['melt_off_glacier'] +
                         odf['liq_prcp_on_glacier'] +
                         odf['liq_prcp_off_glacier'])

        mass_in_glacier_end = odf['volume_m3'].iloc[-1] * cfg.PARAMS['ice_density']
        mass_in_glacier_start = odf['volume_m3'].iloc[0] * cfg.PARAMS['ice_density']

        mass_in_snow = odf['snow_bucket'].iloc[-1]
        mass_in = odf['tot_prcp'].iloc[:-1].sum()
        mass_out = odf['runoff'].iloc[:-1].sum()
        assert_allclose(mass_in_glacier_end,
                        mass_in_glacier_start + mass_in - mass_out - mass_in_snow,
                        atol=1e-2)  # 0.01 kg is OK as numerical error

        # Residual MB should not be crazy large
        frac = odf['residual_mb'] / odf['melt_on_glacier']
        assert_allclose(frac, 0, atol=0.05)

    @pytest.mark.slow
    @pytest.mark.skipif(not has_shapely2, reason="requires shapely2")
    def test_hydro_dynamic_melt_f_without_dynamic_spinup(self, inversion_params):

        gdir = workflow.init_glacier_directories(
            ['RGI60-11.00897'],  # Hintereisferner
            from_prepro_level=3, prepro_border=160,
            prepro_base_url='https://cluster.klima.uni-bremen.de/~oggm/test_gdirs/'
                            'oggm_v1.6/L3-L5_files/2023.1/elev_bands/W5E5/')[0]

        # Add debug vars
        cfg.PARAMS['store_diagnostic_variables'] = ALL_DIAGS
        # Needed for this to run
        cfg.PARAMS['store_model_geometry'] = True

        melt_f_max = 1000 * 12 / 365
        tasks.run_with_hydro(
            gdir, run_task=tasks.run_dynamic_melt_f_calibration,
            store_monthly_hydro=True, ref_area_from_y0=True,
            output_filesuffix='_dyn_melt_f_calib', melt_f_max=melt_f_max,
            run_function=dynamic_melt_f_run,
            fallback_function=dynamic_melt_f_run_fallback)

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_dyn_melt_f_calib')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf = ds[sel_vars].to_dataframe().iloc[:-1]

        # Domain area is constant and equal to the first year
        odf['dom_area'] = odf['on_area'] + odf['off_area']

        # Sanity checks
        odf['tot_prcp'] = (odf['liq_prcp_off_glacier'] +
                           odf['liq_prcp_on_glacier'] +
                           odf['snowfall_off_glacier'] +
                           odf['snowfall_on_glacier'])

        # Glacier area is the same (remove on_area?)
        assert_allclose(odf['on_area'], odf['area_m2'])

        # Our MB is the same as the glacier dyn one
        reconstructed_vol = (odf['model_mb'].cumsum() / cfg.PARAMS['ice_density'] +
                             odf['volume_m3'].iloc[0])
        assert_allclose(odf['volume_m3'].iloc[1:], reconstructed_vol.iloc[:-1])

        # Ensure mass-conservation even at junction?
        odf['runoff'] = (odf['melt_on_glacier'] +
                         odf['melt_off_glacier'] +
                         odf['liq_prcp_on_glacier'] +
                         odf['liq_prcp_off_glacier'])

        mass_in_glacier_end = odf['volume_m3'].iloc[-1] * cfg.PARAMS['ice_density']
        mass_in_glacier_start = odf['volume_m3'].iloc[0] * cfg.PARAMS['ice_density']

        mass_in_snow = odf['snow_bucket'].iloc[-1]
        mass_in = odf['tot_prcp'].iloc[:-1].sum()
        mass_out = odf['runoff'].iloc[:-1].sum()
        assert_allclose(mass_in_glacier_end,
                        mass_in_glacier_start + mass_in - mass_out - mass_in_snow,
                        atol=1e-2)  # 0.01 kg is OK as numerical error

        # Residual MB should not be crazy large
        frac = odf['residual_mb'] / odf['melt_on_glacier']
        assert_allclose(frac, 0, atol=0.05)

    @pytest.mark.slow
    @pytest.mark.parametrize('store_monthly_hydro', [False, True], ids=['annual', 'monthly'])
    def test_hydro_out_random(self, hef_gdir, inversion_params, store_monthly_hydro):

        gdir = hef_gdir

        # Add debug vars
        cfg.PARAMS['store_diagnostic_variables'] = ALL_DIAGS
        # Needed for this to run
        cfg.PARAMS['store_model_geometry'] = True

        init_present_time_glacier(gdir)
        tasks.run_with_hydro(gdir, run_task=tasks.run_random_climate,
                             store_monthly_hydro=store_monthly_hydro,
                             seed=0, nyears=100, y0=2002 - 5, halfsize=5,
                             output_filesuffix='_rand')

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_rand')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf = ds[sel_vars].to_dataframe().iloc[:-1]

        # Sanity checks
        # Tot prcp here is constant (constant climate)
        odf['tot_prcp'] = (odf['liq_prcp_off_glacier'] +
                           odf['liq_prcp_on_glacier'] +
                           odf['snowfall_off_glacier'] +
                           odf['snowfall_on_glacier'])

        # Glacier area is the same (remove on_area?)
        assert_allclose(odf['on_area'], odf['area_m2'])

        # Our MB is the same as the glacier dyn one
        reconstructed_vol = (odf['model_mb'].cumsum() / cfg.PARAMS['ice_density'] +
                             odf['volume_m3'].iloc[0])
        assert_allclose(odf['volume_m3'].iloc[1:], reconstructed_vol.iloc[:-1])

        # Mass-conservation
        odf['runoff'] = (odf['melt_on_glacier'] +
                         odf['melt_off_glacier'] +
                         odf['liq_prcp_on_glacier'] +
                         odf['liq_prcp_off_glacier'])

        mass_in_glacier_end = odf['volume_m3'].iloc[-1] * cfg.PARAMS['ice_density']
        mass_in_glacier_start = odf['volume_m3'].iloc[0] * cfg.PARAMS['ice_density']

        mass_in_snow = odf['snow_bucket'].iloc[-1]
        mass_in = odf['tot_prcp'].iloc[:-1].sum()
        mass_out = odf['runoff'].iloc[:-1].sum()
        assert_allclose(mass_in_glacier_end,
                        mass_in_glacier_start + mass_in - mass_out - mass_in_snow,
                        atol=1e-2)  # 0.01 kg is OK as numerical error

        # Qualitative assessments
        assert odf['melt_on_glacier'].iloc[-1] < odf['melt_on_glacier'].iloc[0] * 0.7
        assert odf['liq_prcp_off_glacier'].iloc[0] < odf['liq_prcp_on_glacier'].iloc[0]

        # Residual MB should not be crazy large
        frac = odf['residual_mb'] / odf['melt_on_glacier']
        assert_allclose(frac, 0, atol=0.044)  # annual can be large (prob)

        # check if melt on glacier is always above or equal zero
        assert np.all(odf['melt_on_glacier'] >= 0)

    @pytest.mark.slow
    @pytest.mark.parametrize('mb_type', ['random', 'const', 'hist'])
    @pytest.mark.parametrize('mb_bias', [500, -500, 0])
    def test_hydro_monthly_vs_annual(self, hef_gdir, inversion_params,
                                     mb_type, mb_bias):

        gdir = hef_gdir
        gdir.rgi_date = 1990

        # Add debug vars
        cfg.PARAMS['store_diagnostic_variables'] = ALL_DIAGS
        # Needed for this to run
        cfg.PARAMS['store_model_geometry'] = True

        init_present_time_glacier(gdir)

        if mb_type == 'random':
            tasks.run_with_hydro(gdir, run_task=tasks.run_random_climate,
                                 bias=mb_bias,
                                 store_monthly_hydro=False,
                                 seed=0, nyears=20, y0=2002 - 5, halfsize=5,
                                 output_filesuffix='_annual')
            tasks.run_with_hydro(gdir, run_task=tasks.run_random_climate,
                                 bias=mb_bias,
                                 store_monthly_hydro=True,
                                 seed=0, nyears=20, y0=2002 - 5, halfsize=5,
                                 output_filesuffix='_monthly')
        elif mb_type == 'const':
            tasks.run_with_hydro(gdir, run_task=tasks.run_constant_climate,
                                 bias=mb_bias,
                                 store_monthly_hydro=False,
                                 nyears=20, y0=2002 - 5, halfsize=5,
                                 output_filesuffix='_annual')
            tasks.run_with_hydro(gdir, run_task=tasks.run_constant_climate,
                                 bias=mb_bias,
                                 store_monthly_hydro=True,
                                 nyears=20, y0=2002 - 5, halfsize=5,
                                 output_filesuffix='_monthly')
        elif mb_type == 'hist':
            tasks.run_with_hydro(gdir, run_task=tasks.run_from_climate_data,
                                 bias=mb_bias,
                                 store_monthly_hydro=False,
                                 min_ys=1980, output_filesuffix='_annual')
            tasks.run_with_hydro(gdir, run_task=tasks.run_from_climate_data,
                                 bias=mb_bias,
                                 store_monthly_hydro=True,
                                 min_ys=1980, output_filesuffix='_monthly')

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_annual')) as ds:
            assert_allclose(ds.calendar_month.data, 1)
            assert_allclose(ds.hydro_month.data, 4)
            odf_a = ds.to_dataframe()

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_monthly')) as ds:
            sel_vars = [v for v in ds.variables if 'month_2d' not in ds[v].dims]
            odf_m = ds[sel_vars].to_dataframe()
            sel_vars = [v for v in ds.variables if 'month_2d' in ds[v].dims]
            odf_ma = ds[sel_vars].mean(dim='time').to_dataframe()
            odf_ma.columns = [c.replace('_monthly', '') for c in odf_ma.columns]

        # Check that yearly equals monthly
        np.testing.assert_array_equal(odf_a.columns, odf_m.columns)
        for c in odf_a.columns:
            if c == 'melt_off_glacier':
                # This one is quite different - reason is snow cover buildup
                # and melt. Monthly is better than annual
                assert_allclose(odf_a[c].iloc[-5:].mean(),
                                odf_m[c].iloc[-5:].mean(),
                                rtol=0.16)
                continue
            if c in ['snow_bucket']:
                continue
            assert_allclose(odf_a[c], odf_m[c], rtol=1e-5)

        # Check monthly stuff
        odf_ma['tot_prcp'] = (odf_ma['liq_prcp_off_glacier'] +
                              odf_ma['liq_prcp_on_glacier'] +
                              odf_ma['snowfall_off_glacier'] +
                              odf_ma['snowfall_on_glacier'])

        odf_ma['runoff'] = (odf_ma['melt_on_glacier'] +
                            odf_ma['melt_off_glacier'] +
                            odf_ma['liq_prcp_on_glacier'] +
                            odf_ma['liq_prcp_off_glacier'])

        # Regardless of MB bias the melt in winter months should be close to zero
        assert_allclose(odf_ma['melt_on_glacier'].loc[[12, 1, 2]], 0, atol=1e5)

        # Residual MB should not be crazy large
        frac = odf_ma['residual_mb'] / odf_ma['melt_on_glacier']
        frac[odf_ma['melt_on_glacier'] < 1e-4] = 0
        assert_allclose(frac.loc[~frac.isnull()], 0, atol=0.01)

        # Runoff peak should follow a temperature curve
        assert_allclose(odf_ma['runoff'].idxmax(), 8)

    @pytest.mark.slow
    def test_hydro_with_stop_criterion(self, hef_gdir, inversion_params):

        gdir = hef_gdir

        cfg.PARAMS['store_diagnostic_variables'] = ALL_DIAGS
        cfg.PARAMS['store_model_geometry'] = True

        init_present_time_glacier(gdir)

        # Constant climate reaches equilibrium well before nyears, so the
        # stop criterion truncates the run.
        tasks.run_with_hydro(gdir, run_task=tasks.run_constant_climate,
                             store_monthly_hydro=False,
                             y0=1985, nyears=300,
                             stop_criterion=equilibrium_stop_criterion,
                             output_filesuffix='_stop')

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_stop')) as ds:
            # The run stopped early (a full run would have 301 steps)
            assert ds['time'].size < 300
            # Both dynamic and hydro variables are present and aligned
            assert 'volume_m3' in ds
            assert 'melt_on_glacier' in ds
            assert ds['melt_on_glacier'].size == ds['volume_m3'].size
            # Hydro was actually computed over the truncated period (the very
            # last year is always NaN by design - "last year is never good")
            assert ds['melt_on_glacier'].isel(time=slice(0, -1)).isnull().sum() == 0

    @pytest.mark.slow
    def test_hydro_partial_output_on_error(self, hef_gdir, inversion_params):

        gdir = hef_gdir

        cfg.PARAMS['store_diagnostic_variables'] = ALL_DIAGS
        cfg.PARAMS['store_model_geometry'] = True
        cfg.PARAMS['store_output_on_error'] = True

        init_present_time_glacier(gdir)

        # Ask for a run that goes beyond the available climate data: the
        # dynamic run fails mid-simulation once the climate runs out. With
        # store_output_on_error this writes the truncated output, then
        # run_with_hydro adds the hydro diagnostics and re-raises (like a
        # simple run does).
        with pytest.raises(ValueError, match='time bounds'):
            tasks.run_with_hydro(gdir, run_task=tasks.run_from_climate_data,
                                 store_monthly_hydro=False,
                                 ys=2000, ye=2050,
                                 continue_on_error=False,
                                 output_filesuffix='_partial')

        with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                               filesuffix='_partial')) as ds:
            # Truncated to the last year with climate data (well before 2050)
            assert int(ds['time'][-1]) < 2050
            # Both dynamic and hydro variables are present and aligned
            assert 'volume_m3' in ds
            assert 'melt_on_glacier' in ds
            assert ds['melt_on_glacier'].size == ds['volume_m3'].size
            # Flagged as partial output
            assert ds.attrs['partial_output'] == 'True'


@pytest.mark.test_env("models_dynamics")
class TestMassRedis:

    @pytest.mark.parametrize("model", [massbalance.MonthlyTIModel,
                                       massbalance.DailyTIModel,])
    def test_hef_retreat(self, class_case_dir, model):

        import geopandas as gpd

        cfg.initialize()
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PATHS['dem_file'] = get_demo_file('hef_srtm.tif')
        cfg.PATHS['climate_file'] = get_demo_file('histalp_merged_hef.nc')
        cfg.PARAMS['border'] = 40
        cfg.PARAMS['baseline_climate'] = ''
        cfg.PARAMS['use_multiprocessing'] = False
        cfg.PARAMS['min_ice_thick_for_length'] = 5
        cfg.PARAMS['prcp_fac_default'] = 2.5

        hef_file = get_demo_file('Hintereisferner_RGI5.shp')
        entity = gpd.read_file(hef_file).iloc[0]

        gdir = oggm.GlacierDirectory(entity, base_dir=class_case_dir,
                                     intersects=get_demo_file('rgi_intersect_oetztal.shp'))
        tasks.define_glacier_region(gdir)
        tasks.simple_glacier_masks(gdir)
        tasks.elevation_band_flowline(gdir)
        tasks.fixed_dx_elevation_band_flowline(gdir)
        tasks.compute_downstream_line(gdir)
        tasks.compute_downstream_bedshape(gdir)
        tasks.process_custom_climate_data(gdir)

        if is_daily_model(model):
            workflow.execute_entity_task(
                gdirs=gdir, task=process_gswp3_w5e5_data, daily=True
            )
            climate_file = "climate_historical"
            settings_filesuffix = '_daily'
            ModelSettings(gdir, filesuffix='_daily', parent_filesuffix='')
        else:
            climate_file = "climate_historical"
            settings_filesuffix = ''

        mbdf = gdir.get_ref_mb_data()
        cfg.PARAMS['melt_f_max'] = 600 * 12 / 365
        ref_mb = mbdf.ANNUAL_BALANCE.mean()
        tasks.mb_calibration_from_scalar_mb(gdir,
                                            settings_filesuffix=settings_filesuffix,
                                            ref_mb=ref_mb,
                                            ref_mb_period='1953-01-01_2003-01-01',
                                            overwrite_gdir=True,
                                            mb_model_class=model,
                                            )
        tasks.apparent_mb_from_any_mb(
            gdir, settings_filesuffix=settings_filesuffix,
            mb_model_class=model, mb_years=[1953, 2003])
        # previously calibrate_inversion_from_consensus was used, but with the
        # RGI5 id not estimate is available and here we just use the first guess
        # as it is done in calibrate_inversion_from_consensus
        workflow.inversion_tasks(gdir, settings_filesuffix=settings_filesuffix,
                                 glen_a=0.1 * cfg.PARAMS['inversion_glen_a_default'])
        tasks.init_present_time_glacier(gdir,
                                        settings_filesuffix=settings_filesuffix)

        seed = 0

        odf_l = pd.DataFrame()
        odf_v = pd.DataFrame()
        biases = [-0.6, -0.3, 0]
        for bias in biases:
            tasks.run_random_climate(
                gdir,
                settings_filesuffix=settings_filesuffix,
                nyears=500, y0=1990, halfsize=10,
                temperature_bias=bias,
                seed=seed,
                mb_model_class=model,
                climate_filename=climate_file,
                flowlines_filesuffix=settings_filesuffix,
                output_filesuffix='_fl'
            )
            with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                                   filesuffix='_fl')) as ds:
                df_fl = ds.to_dataframe()

            odf_v[f'fl_t{bias}'] = df_fl['volume_m3']
            odf_l[f'fl_t{bias}'] = df_fl['length_m']

            for advance_method in [0, 1, 2]:
                MethodCurveModel = partial(MassRedistributionCurveModel,
                                           advance_method=advance_method)
                tasks.run_random_climate(
                    gdir,
                    settings_filesuffix=settings_filesuffix,
                    nyears=500, y0=1990, halfsize=10,
                    temperature_bias=bias,
                    seed=seed,
                    mb_model_class=model,
                    climate_filename=climate_file,
                    flowlines_filesuffix=settings_filesuffix,
                    evolution_model=MethodCurveModel,
                    output_filesuffix='_mr'
                )
                with xr.open_dataset(gdir.get_filepath('model_diagnostics',
                                                       filesuffix='_mr')) as ds:
                    df_mr = ds.to_dataframe()

                odf_v[f'mr_m{advance_method}_t{bias}'] = df_mr['volume_m3']
                odf_l[f'mr_m{advance_method}_t{bias}'] = df_mr['length_m']

        # Test that during the retreat phase all is very close
        # (incredibly close actually)
        for bias in biases:
            cc = [c for c in odf_v if f'_t{bias}' in c]
            sdf = odf_v[cc].loc[:100]
            for c in sdf.columns[1:]:
                rtol = 0.08 if is_daily_model(model) else 0.07
                assert_allclose(sdf[sdf.columns[0]], sdf[c], rtol=rtol)

        if do_plot:
            for advance_method in [0, 1, 2]:
                cc = [c for c in odf_v if f'_m{advance_method}' in c or 'fl' in c]
                v = odf_v[cc]
                l = odf_l[cc]

                f, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                v.plot(ax=ax1,
                       color=['C0'] * 2 + ['C1'] * 2 + ['C3'] * 2,
                       style=['-', ':'] * 3)
                ax1.set_title(f'Volume, advance_method={advance_method}')
                l.plot(ax=ax2,
                       color=['C0'] * 2 + ['C1'] * 2 + ['C3'] * 2,
                       style=['-', ':'] * 3)
                ax2.set_title(f'Length, advance_method={advance_method}')
                plt.show()


@pytest.fixture(scope='class')
def merged_hef_cfg(class_case_dir):

    # Init
    cfg.initialize()
    cfg.PATHS['dem_file'] = get_demo_file('srtm_oetztal.tif')
    cfg.PATHS['climate_file'] = get_demo_file('histalp_merged_hef.nc')
    cfg.PARAMS['baseline_climate'] = 'CUSTOM'
    # should this be resetting working_dir at teardown?
    cfg.PATHS['working_dir'] = class_case_dir
    cfg.PARAMS['border'] = 100
    cfg.PARAMS['prcp_fac_default'] = 1.75
    cfg.PARAMS['temp_melt'] = -1.75


@pytest.mark.usefixtures('merged_hef_cfg')
@pytest.mark.test_env("models_dynamics")
class TestMergedHEF:

    @pytest.mark.slow
    @pytest.mark.skip(
        reason="Merged simulations currently crash: "
        "FlowlineModel rejects the merged flowlines"
    )
    def test_merged_simulation(self):
        import geopandas as gpd

        hef_file = utils.get_demo_file('rgi_oetztal.shp')
        rgidf = gpd.read_file(hef_file)

        # Get HEF, Vernagt1/2 and Gepatschferner
        glcdf = rgidf.loc[(rgidf.RGIId == 'RGI50-11.00897') |
                          (rgidf.RGIId == 'RGI50-11.00719_d01') |
                          (rgidf.RGIId == 'RGI50-11.00779') |
                          (rgidf.RGIId == 'RGI50-11.00746')].copy()

        cfg.PARAMS['use_multiprocessing'] = True

        gdirs = workflow.init_glacier_directories(
            glcdf, intersects=get_demo_file('rgi_intersect_oetztal.shp'))
        workflow.gis_prepro_tasks(gdirs)
        # # Process climate data
        # execute_entity_task(tasks.process_climate_data, gdirs)
        # # mass balance and the apparent mass balance
        # execute_entity_task(tasks.mb_calibration_from_geodetic_mb, gdirs,
        #                     override_missing=override_missing,
        #                     overwrite_gdir=overwrite_gdir)
        # execute_entity_task(tasks.apparent_mb_from_any_mb, gdirs)
        # workflow.climate_tasks(gdirs, override_missing=-200,
        #                        ref_mb_years=(1980, 2000))
        workflow.inversion_tasks(gdirs)
        workflow.execute_entity_task(tasks.init_present_time_glacier, gdirs)

        # merge, but with 0 buffer, should not do anything
        merge0 = workflow.merge_glacier_tasks(gdirs,
                                              main_rgi_id='RGI50-11.00897',
                                              glcdf=glcdf, buffer=0)
        assert 'RGI50-11.00897' == np.unique([fl.rgi_id for fl in
                                              merge0.read_store(
                                                  'model_flowlines')])[0]

        # merge, but with 50 buffer. overlapping glaciers should be excluded
        merge1 = workflow.merge_glacier_tasks(gdirs,
                                              main_rgi_id='RGI50-11.00897',
                                              glcdf=glcdf, buffer=50)
        assert 'RGI50-11.00719_d01' in [fl.rgi_id for fl in
                                        merge1.read_store('model_flowlines')]
        assert 'RGI50-11.00779' not in [fl.rgi_id for fl in
                                        merge1.read_store('model_flowlines')]

        # merge HEF and Vernagt, include Gepatsch but it should not be merged
        gdir_merged = workflow.merge_glacier_tasks(gdirs,
                                                   main_rgi_id='RGI50-11.00897',
                                                   glcdf=glcdf)

        # test flowlines
        fls = gdir_merged.read_store('model_flowlines')

        # check for gepatsch, should not be there
        assert 'RGI50-11.00746' not in [fl.rgi_id for fl in fls]

        # ascending order
        assert np.all(np.diff([fl.order for fl in fls]) >= 0)
        # last flowline has max order
        assert np.max([fl.order for fl in fls]) == fls[-1].order
        # first flowline hast 0 order
        assert fls[0].order == 0

        # test flows to order
        fls1 = [fl for fl in fls if fl.rgi_id == 'RGI50-11.00779']
        assert fls1[0].flows_to == fls1[-1]
        assert fls1[-1].flows_to.rgi_id == 'RGI50-11.00719_d01'
        assert fls1[-1].flows_to.flows_to.rgi_id == 'RGI50-11.00897'

        # run parameters
        years = 200  # arbitrary
        tbias = -1.0  # arbitrary

        # run HEF and the two Vernagts as entities
        gdirs_entity = [gd for gd in gdirs if gd.rgi_id != 'RGI50-11.00746']
        workflow.execute_entity_task(tasks.run_constant_climate,
                                     gdirs_entity,
                                     y0=1985,
                                     nyears=years,
                                     output_filesuffix='_entity',
                                     temperature_bias=tbias)

        ds_entity = utils.compile_run_output(gdirs_entity,
                                             path=False,
                                             input_filesuffix='_entity')

        # and run the merged glacier
        workflow.execute_entity_task(tasks.run_constant_climate,
                                     gdir_merged, output_filesuffix='_merged',
                                     y0=1985,
                                     nyears=years,
                                     temperature_bias=tbias)

        ds_merged = utils.compile_run_output(gdir_merged,
                                             path=False,
                                             input_filesuffix='_merged')

        # areas should be quite similar after 10yrs
        assert_allclose(ds_entity.area.isel(time=10).sum(),
                        ds_merged.area.isel(time=10),
                        rtol=1e-3)

        # After 100yrs, merged one should be smaller as Vernagt1 is slightly
        # flowing into Vernagt2
        assert (ds_entity.area.isel(time=100).sum() >
                ds_merged.area.isel(time=100))

        # Merged glacier should have a larger area after 200yrs from advancing
        assert (ds_entity.area.isel(time=200).sum() <
                ds_merged.area.isel(time=200))


@pytest.mark.test_env("models_dynamics")
class TestSemiImplicitModel:

    @pytest.mark.slow
    def test_narrow_trapezoids(self, hef_elev_gdir_base, tmp_path):
        # Narrow trapezoids survive serialization, retreat and regrowth.
        gdir = tasks.copy_to_basedir(hef_elev_gdir_base,
                                     base_dir=str(tmp_path), setup='all')
        # (build parameters: other values than the ones of the directory
        # need their own settings file)
        sfx = '_narrow'
        gdir.create_new_settings(
            sfx, data={'trapezoid_lambdas': 12,
                       'downstream_line_shape': 'trapezoidal'})
        # keep the A and fs calibrated for the test glacier (an inversion
        # starts from the defaults otherwise)
        glen_a = gdir.settings['inversion_glen_a']
        fs = gdir.settings['inversion_fs']
        inversion.prepare_for_inversion(gdir)
        inversion.mass_conservation_inversion(gdir, settings_filesuffix=sfx,
                                              glen_a=glen_a, fs=fs)
        inversion.filter_inversion_output(gdir, settings_filesuffix=sfx)
        init_present_time_glacier(gdir, settings_filesuffix=sfx,
                                  input_filesuffix='', output_filesuffix='')

        for inv in gdir.read_store('inversion_output'):
            is_trap = inv['is_trapezoid']
            w0 = inv['width'] - inv['lambdas'] * inv['thick']
            w0_min = inversion.TRAPEZOID_MIN_BOTTOM_WIDTH
            assert np.all(w0[is_trap] >=
                          np.minimum(w0_min, inv['width'][is_trap]) - 1e-6)

        # this is a write / read round trip
        fls = gdir.read_store('model_flowlines')
        fl = fls[-1]
        is_tri = (fl.is_trapezoid & (fl.thick > 0) &
                  (fl._w0_m < inversion.TRAPEZOID_MIN_BOTTOM_WIDTH + 0.01))
        assert is_tri.sum() > 10
        assert np.all(fl._w0_m[is_tri] > 0)

        mb = massbalance.ConstantMassBalance(gdir, y0=1930)
        vols = []
        for model_class in [SemiImplicitModel, FluxBasedModel]:
            mb.temp_bias = 2
            model = model_class(fls, mb_model=mb, y0=0, glen_a=glen_a,
                                fs=fs)
            model.run_until(100)
            # the narrow trapezoids are ice free
            assert np.all(model.fls[-1].thick[is_tri] == 0)
            mb.temp_bias = 0
            model.run_until(400)
            # and covered again
            assert np.all(np.isfinite(model.fls[-1].thick))
            assert np.all(model.fls[-1].thick[is_tri] > 0)
            vols.append(model.volume_km3)

        assert_allclose(vols[0], vols[1], rtol=5e-3)

    @pytest.mark.slow
    def test_equilibrium(self, hef_elev_gdir, inversion_params):
        _init_trapezoidal_downstream(hef_elev_gdir)
        hef_elev_gdir.settings['min_ice_thick_for_length'] = 1

        # year 1930 is used with equilibrium climate period in mind (old t*)
        mb_mod = massbalance.ConstantMassBalance(hef_elev_gdir, y0=1930)

        fls = hef_elev_gdir.read_store('model_flowlines')
        model = SemiImplicitModel(fls, mb_model=mb_mod, y0=0,
                                  fs=inversion_params['inversion_fs'],
                                  glen_a=inversion_params['inversion_glen_a'],
                                  mb_elev_feedback='never')

        ref_vol = model.volume_km3
        ref_area = model.area_km2
        ref_len = model.fls[-1].length_m

        np.testing.assert_allclose(ref_area, hef_elev_gdir.rgi_area_km2)

        model.run_until_equilibrium(rate=1e-5)
        assert model.yr >= 50
        after_vol = model.volume_km3
        after_area = model.area_km2
        after_len = model.fls[-1].length_m

        # this tests assume we are currently close to equilibrium with mb_mod
        np.testing.assert_allclose(ref_vol, after_vol, rtol=0.4)
        np.testing.assert_allclose(ref_area, after_area, rtol=0.03)
        np.testing.assert_allclose(ref_len, after_len, atol=300.01)

        # compare to FluxBasedModel
        model_flux = FluxBasedModel(fls, mb_model=mb_mod, y0=0.,
                                    fs=inversion_params['inversion_fs'],
                                    glen_a=inversion_params['inversion_glen_a'],
                                    mb_elev_feedback='never')
        model_flux.run_until_equilibrium(rate=1e-5)

        np.testing.assert_allclose(model_flux.volume_km3, after_vol, rtol=7e-4)
        np.testing.assert_allclose(model_flux.area_km2, after_area, rtol=6e-5)
        np.testing.assert_allclose(model_flux.fls[-1].length_m, after_len)

        # now glacier wide with MultipleFlowlineMassBalance
        cl = massbalance.ConstantMassBalance
        mb_mod = massbalance.MultipleFlowlineMassBalance(hef_elev_gdir,
                                                         mb_model_class=cl,
                                                         y0=1930)

        model = SemiImplicitModel(fls, mb_model=mb_mod, y0=0,
                                  fs=inversion_params['inversion_fs'],
                                  glen_a=inversion_params['inversion_glen_a'],
                                  mb_elev_feedback='never')
        model.run_until_equilibrium(rate=1e-5)

        model_flux = FluxBasedModel(fls, mb_model=mb_mod, y0=0.,
                                    fs=inversion_params['inversion_fs'],
                                    glen_a=inversion_params['inversion_glen_a'],
                                    mb_elev_feedback='never')
        model_flux.run_until_equilibrium(rate=1e-5)

        assert model.yr >= 50

        after_vol = model.volume_km3
        after_area = model.area_km2
        after_len = model.fls[-1].length_m

        np.testing.assert_allclose(model_flux.volume_km3, after_vol, rtol=1e-3)
        np.testing.assert_allclose(model_flux.area_km2, after_area, rtol=3e-5)
        np.testing.assert_allclose(model_flux.fls[-1].length_m, after_len,
                                   atol=100.1)

    @pytest.mark.slow
    def test_random(self, hef_elev_gdir, inversion_params):
        hef_elev_gdir.settings['store_model_geometry'] = True

        _init_trapezoidal_downstream(hef_elev_gdir)
        run_random_climate(hef_elev_gdir, nyears=100, seed=6, y0=1930,
                           fs=inversion_params['inversion_fs'],
                           glen_a=inversion_params['inversion_glen_a'],
                           bias=0, output_filesuffix='_rdn',
                           evolution_model=SemiImplicitModel)
        run_constant_climate(hef_elev_gdir, nyears=100, y0=1930,
                             fs=inversion_params['inversion_fs'],
                             glen_a=inversion_params['inversion_glen_a'],
                             bias=0, output_filesuffix='_ct',
                             evolution_model=SemiImplicitModel)

        paths = [hef_elev_gdir.get_filepath('model_geometry', filesuffix='_rdn'),
                 hef_elev_gdir.get_filepath('model_geometry', filesuffix='_ct'),
                 ]

        for path in paths:
            model = FileModel(path)
            vol = model.volume_km3_ts()
            area = model.area_km2_ts()
            np.testing.assert_allclose(vol.iloc[0], np.mean(vol),
                                       rtol=0.26)
            np.testing.assert_allclose(area.iloc[0], np.mean(area),
                                       rtol=0.1)

    @pytest.mark.slow
    def test_sliding_and_compare_to_fluxbased(self, hef_elev_gdir,
                                              inversion_params):
        hef_elev_gdir.settings['store_model_geometry'] = True
        hef_elev_gdir.settings['store_fl_diagnostics'] = True
        _init_trapezoidal_downstream(hef_elev_gdir)
        hef_elev_gdir.settings['min_ice_thick_for_length'] = 1

        start_time_impl = time.time()
        run_random_climate(hef_elev_gdir, nyears=1000, seed=6, y0=1930,
                           fs=5.7e-20,
                           glen_a=inversion_params['inversion_glen_a'],
                           bias=0, output_filesuffix='_implicit_run',
                           evolution_model=SemiImplicitModel)
        impl_time_needed = time.time() - start_time_impl

        start_time_expl = time.time()
        run_random_climate(hef_elev_gdir, nyears=1000, seed=6, y0=1930,
                           fs=5.7e-20,
                           glen_a=inversion_params['inversion_glen_a'],
                           bias=0, output_filesuffix='_fluxbased_run',
                           evolution_model=FluxBasedModel)
        flux_time_needed = time.time() - start_time_expl

        fmod_impl = FileModel(
            hef_elev_gdir.get_filepath('model_geometry',
                                       filesuffix='_implicit_run'))
        fmod_flux = FileModel(
            hef_elev_gdir.get_filepath('model_geometry',
                                       filesuffix='_fluxbased_run'))

        # check that the two runs are close the whole time
        np.testing.assert_allclose(fmod_impl.volume_km3_ts(),
                                   fmod_flux.volume_km3_ts(),
                                   rtol=0.01)
        np.testing.assert_allclose(fmod_impl.area_km2_ts(),
                                   fmod_flux.area_km2_ts(),
                                   rtol=0.02)

        years = np.arange(0, 1001)
        if do_plot:
            plt.figure()
            plt.plot(years, fmod_impl.volume_km3_ts(), 'r')
            plt.plot(years, fmod_flux.volume_km3_ts(), 'b')
            plt.title('Compare Volume')
            plt.xlabel('years')
            plt.ylabel('[km3]')
            plt.legend(['Implicit', 'Flux'], loc=2)

            plt.figure()
            plt.plot(years, fmod_impl.area_km2_ts(), 'r')
            plt.plot(years, fmod_flux.area_km2_ts(), 'b')
            plt.title('Compare Area')
            plt.xlabel('years')
            plt.ylabel('[km2]')
            plt.legend(['Implicit', 'Flux'], loc=2)

            plt.show()

        for year in years:
            fmod_impl.run_until(year)
            fmod_flux.run_until(year)

            np.testing.assert_allclose(fmod_flux.fls[-1].length_m,
                                       fmod_impl.fls[-1].length_m,
                                       atol=200.1)
            assert utils.rmsd(fmod_impl.fls[-1].thick,
                              fmod_flux.fls[-1].thick) < 2.5

        # compare velocities
        f = hef_elev_gdir.get_filepath('fl_diagnostics',
                                       filesuffix='_implicit_run')
        with xr.open_dataset(f, group='fl_0') as ds_impl:
            ds_impl = ds_impl.load()

        f = hef_elev_gdir.get_filepath('fl_diagnostics',
                                       filesuffix='_fluxbased_run')
        with xr.open_dataset(f, group='fl_0') as ds_flux:
            ds_flux = ds_flux.load()

        # only used to plot the velocity with the largest difference
        max_velocity_rmsd = 0
        max_velocity_year = 0

        for year in np.arange(1, 1001):
            velocity_impl = ds_impl.ice_velocity_myr.loc[{'time': year}].values
            velocity_flux = ds_flux.ice_velocity_myr.loc[{'time': year}].values

            velocity_rmsd = utils.rmsd(velocity_impl, velocity_flux)
            if velocity_rmsd > max_velocity_rmsd:
                max_velocity_rmsd = velocity_rmsd
                max_velocity_year = year

            assert velocity_rmsd < 8

        if do_plot:
            plt.figure()
            plt.plot(ds_impl.ice_velocity_myr.loc[{'time': max_velocity_year}].values,
                     'r')
            plt.plot(ds_flux.ice_velocity_myr.loc[{'time': max_velocity_year}].values,
                     'b')
            plt.title(f'Compare Velocity at year {max_velocity_year}')
            plt.xlabel('gridpoints along flowline')
            plt.ylabel('[m yr-1]')
            plt.legend(['Implicit', 'Flux'], loc=2)

            plt.show()

        # Testing the run times should be the last test, as it is not
        # independent of the computing environment and by putting it as the
        # last test all other tests will still be executed
        if impl_time_needed > flux_time_needed / 2:
            pytest.xfail(f'SemiImplicitModel ({impl_time_needed:.2f} s) is '
                         f'not twice as fast as FluxBasedModel ('
                         f'{flux_time_needed:.2f} s).')

    @pytest.mark.slow
    def test_fixed_dt(self, hef_elev_gdir, inversion_params):
        hef_elev_gdir.settings['store_model_geometry'] = True
        hef_elev_gdir.settings['store_fl_diagnostics'] = True
        _init_trapezoidal_downstream(hef_elev_gdir)

        # test if a large fixed_dt results in an instability
        run_constant_climate(hef_elev_gdir, nyears=100, y0=1985,
                             temperature_bias=-1,
                             fs=inversion_params['inversion_fs'],
                             glen_a=inversion_params['inversion_glen_a'],
                             output_filesuffix='_cfl_criterion',
                             evolution_model=SemiImplicitModel)
        f = hef_elev_gdir.get_filepath('fl_diagnostics',
                                       filesuffix='_cfl_criterion')
        with xr.open_dataset(f, group='fl_0') as ds_cfl:
            ds_cfl = ds_cfl.load()

        run_constant_climate(hef_elev_gdir, nyears=100, y0=1985,
                             fixed_dt=SEC_IN_MONTH,
                             fs=inversion_params['inversion_fs'],
                             glen_a=inversion_params['inversion_glen_a'],
                             bias=0, output_filesuffix='_fixed_dt',
                             evolution_model=SemiImplicitModel)
        f = hef_elev_gdir.get_filepath('fl_diagnostics',
                                       filesuffix='_fixed_dt')
        with xr.open_dataset(f, group='fl_0') as ds_fixed_dt:
            ds_fixed_dt = ds_fixed_dt.load()

        # check there are instabilities when using fixed_dt
        max_velocity_rmsd = 0
        max_velocity_year = 0

        for year in np.arange(1, 101):
            velocity_cfl = ds_cfl.ice_velocity_myr.loc[{'time': year}].values
            velocity_fixed_dt = ds_fixed_dt.ice_velocity_myr.loc[{'time': year}].values

            velocity_rmsd = utils.rmsd(velocity_cfl, velocity_fixed_dt)
            if velocity_rmsd > max_velocity_rmsd:
                max_velocity_rmsd = velocity_rmsd
                max_velocity_year = year

        assert max_velocity_rmsd > 40

        if do_plot:
            plt.figure()
            plt.plot(ds_cfl.ice_velocity_myr.loc[{'time': max_velocity_year}].values,
                     'r')
            plt.plot(ds_fixed_dt.ice_velocity_myr.loc[{'time': max_velocity_year}].values,
                     'b')
            plt.title(f'Compare Velocity at year {max_velocity_year}')
            plt.xlabel('gridpoints along flowline')
            plt.ylabel('[m yr-1]')
            plt.legend(['CFL', 'Fixed dt'], loc=2)

            plt.show()


@pytest.mark.usefixtures('with_class_wd')
@pytest.mark.test_env("models_dynamics")
class TestDistribute2D:

    @pytest.mark.slow
    def test_distribute(self, hef_elev_gdir, inversion_params):
        _init_trapezoidal_downstream(hef_elev_gdir)
        hef_elev_gdir.settings['min_ice_thick_for_length'] = 1

        # This can be done without any run
        from oggm.sandbox import distribute_2d
        distribute_2d.add_smoothed_glacier_topo(hef_elev_gdir)
        tasks.distribute_thickness_per_altitude(hef_elev_gdir)
        distribute_2d.assign_points_to_band(hef_elev_gdir)

        mb_mod = massbalance.RandomMassBalance(hef_elev_gdir, y0=1980,
                                               seed=4)
        mb_mod.temp_bias = 0.5

        fls = hef_elev_gdir.read_store('model_flowlines')
        model = SemiImplicitModel(fls, mb_model=mb_mod, y0=2000,
                                  fs=inversion_params['inversion_fs'],
                                  glen_a=inversion_params['inversion_glen_a'])

        fl_diag_path = hef_elev_gdir.get_filepath('fl_diagnostics',
                                                  filesuffix='_commit',
                                                  delete=True)
        ds_diag, fl_diag = model.run_until_and_store(2100, fl_diag_path=fl_diag_path)
        fl_diag = fl_diag[0]

        distribute_2d.distribute_thickness_from_simulation(hef_elev_gdir,
                                                           input_filesuffix='_commit')
        fp = hef_elev_gdir.get_filepath('gridded_simulation', filesuffix='_commit')
        with xr.open_dataset(fp) as ds:
            thick = ds.simulated_thickness.load()

        fp = hef_elev_gdir.get_filepath('gridded_data')
        with xr.open_dataset(fp) as ds:
            ds = ds.load()
        dx2 = hef_elev_gdir.grid.dx ** 2

        area_dis = (thick > 0).sum(dim=('x', 'y')) * dx2
        vol_dis = thick.sum(dim=('x', 'y')) * dx2

        # We have a very close volume and area conservation
        assert_allclose(area_dis, ds_diag.area_m2, rtol=0.03)
        assert_allclose(vol_dis, ds_diag.volume_m3, rtol=0.01)

        # The flowline views should be quite good as well
        fl_diag['area_m2_dis'] = fl_diag['area_m2'] * 0
        fl_diag['volume_m3_dis'] = fl_diag['volume_m3'] * 0

        band_ids = np.unique(np.sort(ds.band_index.data[ds.glacier_mask == 1])).astype(int)
        fl_diag = fl_diag.isel(dis_along_flowline=slice(0, band_ids.max()+1))
        for bid in band_ids:
            thick_band = thick.where(ds.band_index == bid)
            fl_diag['volume_m3_dis'].data[:, bid] = thick_band.sum(dim=['x', 'y']
                                                                   ).values * dx2
            fl_diag['area_m2_dis'].data[:, bid] = (thick_band > 1).sum(dim=['x', 'y']
                                                                       ).values * dx2

        for yr in [2003]:
            # All the other years have larger errors but they somehow still look
            # OK - just harder to test
            sel = fl_diag.sel(time=yr)
            assert_allclose(sel['volume_m3_dis'], sel['volume_m3'], rtol=0.01, atol=2e6)
            assert_allclose(sel['area_m2_dis'], sel['area_m2'], rtol=0.01, atol=1e4)

        if do_plot:
            yr = 2030
            plt.figure()
            f, ax = plt.subplots()
            fl_diag.sel(time=yr)['volume_m3'].plot(ax=ax)
            fl_diag.sel(time=yr)['volume_m3_dis'].plot(ax=ax)
            plt.figure()
            f, ax = plt.subplots()
            fl_diag.sel(time=yr)['area_m2'].plot(ax=ax)
            fl_diag.sel(time=yr)['area_m2_dis'].plot(ax=ax)
            plt.figure()
            f, ax = plt.subplots()
            ds_diag.area_m2.plot(ax=ax)
            area_dis.plot(ax=ax)
            plt.figure()
            f, ax = plt.subplots()
            ds_diag.volume_m3.plot(ax=ax)
            vol_dis.plot(ax=ax)
            plt.show()

        if do_plot:
            from matplotlib import animation
            import matplotlib
            matplotlib.use("TkAgg")
            # Get a handle on the figure and the axes
            fig, ax = plt.subplots()
            # Plot the initial frame.
            cax = thick.isel(time=0).plot(add_colorbar=True, cmap='viridis',
                                          vmin=0, vmax=350,
                                          cbar_kwargs={'extend': 'neither'})

            def animate(frame):
                cax.set_array(thick.values[frame, :].flatten())
            animation.FuncAnimation(fig, animate, frames=len(thick.time),
                                    interval=200)
            plt.show()

    @pytest.mark.slow
    def test_merge_simulated_thickness(self):
        rgi_ids = ['RGI60-11.00897',  # Hintereisferner
                   'RGI60-11.00746',  # Gepatsch Ferner
                   'RGI60-11.00787',  # Kesselwandferner
                   ]

        gdirs = workflow.init_glacier_directories(
            rgi_ids, from_prepro_level=3, prepro_border=160,
            prepro_base_url='https://cluster.klima.uni-bremen.de/~oggm/test_gdirs/'
                            'oggm_v1.6/L3-L5_files/2023.1/elev_bands/W5E5/')

        # we run the first glacier with a larger temperature bias to force a
        # a complete retreat for testing
        workflow.execute_entity_task(tasks.run_random_climate, gdirs[0:1],
                                     y0=2014, halfsize=5, nyears=20, seed=0,
                                     temperature_bias=5,
                                     output_filesuffix='_random',
                                     store_fl_diagnostics=True)

        workflow.execute_entity_task(run_random_climate, gdirs[1:], y0=2014,
                                     halfsize=5, nyears=20, seed=0,
                                     output_filesuffix='_random',
                                     store_fl_diagnostics=True)

        # make redistribution
        from oggm.sandbox import distribute_2d
        redis_pretasks = [
            distribute_2d.add_smoothed_glacier_topo,
            tasks.distribute_thickness_per_altitude,
            distribute_2d.assign_points_to_band
        ]
        for task in redis_pretasks:
            workflow.execute_entity_task(task, gdirs)

        workflow.execute_entity_task(
            distribute_2d.distribute_thickness_from_simulation,
            gdirs,
            input_filesuffix='_random'
        )

        distribute_2d.merge_simulated_thickness(gdirs,
                                                simulation_filesuffix='_random',
                                                reset=True)

        # compare gridded merged data with flowline model run
        files_to_open = glob.glob(
            os.path.join(cfg.PATHS['working_dir'],
                         'gridded_simulation_merged_random*'))
        with xr.open_mfdataset(files_to_open) as ds:
            ds_merged = ds
        assert 'calendar_year' in ds_merged.coords
        assert 'calendar_month' in ds_merged.coords
        ds_run = utils.compile_run_output(gdirs, input_filesuffix='_random')

        years_to_test = [0, 10, 20]
        for yr in years_to_test:
            # check for each glacier individually if gridded volume match
            for gdir in gdirs:
                with xr.open_dataset(gdir.get_filepath('gridded_simulation',
                                                       filesuffix='_random')) as ds:
                    ds_sim = ds
                volume_sim = (
                    ds_sim.loc[{'time': yr}].simulated_thickness.sum().values *
                    ds_sim.salem.grid.dx**2 * 1e-9)
                volume_run_single = (
                    ds_run.loc[{'time': yr,
                                'rgi_id': gdir.rgi_id}].volume.values *
                    1e-9)
                # gridded_simulation is float32
                assert_allclose(volume_run_single, volume_sim, atol=5e-7)

            # now compare merged gridded data
            volume_run = ds_run.loc[{'time': yr}].volume.sum().values * 1e-9
            volume_merged = (
                ds_merged.loc[{'time': yr}].simulated_thickness.sum().values *
                ds_merged.salem.grid.dx**2 * 1e-9)
            assert_allclose(volume_run, volume_merged, atol=5e-7)

            if do_plot:
                ds_merged.loc[{'time': yr}].simulated_thickness.plot()
                plt.title(f'Year {yr}')
                plt.show()

        # try merging only for a few years, also testing use_multiprocessing
        # and save_as_multiple_files
        distribute_2d.merge_simulated_thickness(
            gdirs, simulation_filesuffix='_random',
            output_filename='gridded_simulation_only_selected_years',
            years_to_merge=years_to_test,
            use_multiprocessing=True,
            save_as_multiple_files=False,
            reset=True)
        with xr.open_dataset(
                os.path.join(cfg.PATHS['working_dir'],
                             'gridded_simulation_only_selected_years.nc')) as ds:
            ds_merged_selected_years = ds
        assert_allclose(ds_merged_selected_years.simulated_thickness.values,
                        ds_merged.loc[{'time': years_to_test}].simulated_thickness.values)

        # test merging of monthly distributed data
        workflow.execute_entity_task(run_random_climate, gdirs, y0=2014,
                                     halfsize=5, nyears=2, seed=0,
                                     output_filesuffix='_random_short',
                                     store_fl_diagnostics=True)
        workflow.execute_entity_task(
            distribute_2d.distribute_thickness_from_simulation,
            gdirs,
            input_filesuffix='_random_short',
            add_monthly=True,
        )
        distribute_2d.merge_simulated_thickness(
            gdirs,
            simulation_filesuffix='_random_short',
            reset=True)
        files_to_open_monthly = glob.glob(
            os.path.join(cfg.PATHS['working_dir'],
                         'gridded_simulation_merged_random_short*'))
        assert len(files_to_open_monthly) == 26
        with xr.open_mfdataset(files_to_open_monthly) as ds:
            ds_merged_monthly = ds

        assert len(ds_merged_monthly.time) == 25
