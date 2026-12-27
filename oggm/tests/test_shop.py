import os
import warnings

import matplotlib.pyplot as plt
import pytest

import oggm
import xarray as xr
import numpy as np
import pandas as pd
from oggm import utils, GlacierDirectory
from oggm.utils import get_demo_file
from oggm.shop import (its_live, rgitopo, bedtopo, millan22, cook23,
                       hugonnet_maps, glathida, iceboost)
from oggm.exceptions import InvalidWorkflowError, InvalidParamsError
from oggm.core import gis, centerlines
from oggm import cfg, tasks, workflow

salem = pytest.importorskip('salem')
gpd = pytest.importorskip('geopandas')
rioxr = pytest.importorskip('rioxarray')
pytestmark = pytest.mark.test_env("utils")

DO_PLOT = False


def test_raise_if_no_data():
    from types import SimpleNamespace
    from oggm.shop import _raise_if_no_data
    gdir = SimpleNamespace(rgi_id='RGI60-11.00000')
    data = np.full((3, 4), np.nan)
    for bad in [None, data, np.ma.masked_array(data + 1, mask=True)]:
        with pytest.raises(InvalidWorkflowError, match='no valid prod data'):
            _raise_if_no_data(gdir, bad, 'prod')
    data[1, 2] = 0.
    _raise_if_no_data(gdir, data, 'prod')
    _raise_if_no_data(gdir, np.ma.masked_invalid(data), 'prod')


class Test_its_live:

    @pytest.mark.slow
    def test_repro_to_glacier(self, class_case_dir, monkeypatch):

        # Init
        cfg.initialize()
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['dem_file'] = get_demo_file('dem_Columbia.tif')
        cfg.PARAMS['border'] = 10

        entity = gpd.read_file(get_demo_file('RGI60-01.10689.shp')).iloc[0]
        gdir = oggm.GlacierDirectory(entity)
        tasks.define_glacier_region(gdir)
        tasks.glacier_masks(gdir)

        # use our files
        base_url = ('https://cluster.klima.uni-bremen.de/~oggm/test_files/'
                    'itslive_v2/ITS_LIVE_velocity_120m_')
        monkeypatch.setattr(its_live, 'base_url', base_url)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            its_live.itslive_velocity_to_gdir(gdir)

        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            mask = ds.glacier_mask.data.astype(bool)
            vx = ds.itslive_vx.where(mask).data
            vy = ds.itslive_vy.where(mask).data

        vel = ds.itslive_v.where(mask).data
        assert np.nanmax(vel) > 2900
        assert np.nanmin(vel) < 2

        # We reproject with rasterio and check no big diff
        cfg.BASENAMES['itslive_vx'] = ('itslive_vx.tif', '')
        cfg.BASENAMES['itslive_vy'] = ('itslive_vy.tif', '')
        gis.rasterio_to_gdir(gdir, its_live.region_files['RGI01A']['vx'],
                             'itslive_vx',
                             resampling='bilinear')
        gis.rasterio_to_gdir(gdir, its_live.region_files['RGI01A']['vy'],
                             'itslive_vy',
                             resampling='bilinear')

        with rioxr.open_rasterio(gdir.get_filepath('itslive_vx')) as da:
            _vx = da.where(mask).data.squeeze()
        with rioxr.open_rasterio(gdir.get_filepath('itslive_vy')) as da:
            _vy = da.where(mask).data.squeeze()

        _vel = np.sqrt(_vx**2 + _vy**2)
        mask = mask & np.isfinite(_vel) & np.isfinite(vel)
        np.testing.assert_allclose(utils.rmsd(vel[mask], _vel[mask]), 0,
                                   atol=100)
        np.testing.assert_allclose(utils.md(vel[mask], _vel[mask]), 0,
                                   atol=8)

        df = its_live.compile_itslive_statistics([gdir]).iloc[0]
        assert df['itslive_avg_vel'] > 180
        assert df['itslive_max_vel'] > 2000
        assert df['itslive_perc_cov'] > 0.95

        if DO_PLOT:

            smap = salem.Map(gdir.grid.center_grid, countries=False)
            smap.set_shapefile(gdir.read_shapefile('outlines'))

            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                smap.set_topography(gdir.get_filepath('dem'))

            smap.set_data(vel)
            smap.set_plot_params(cmap='Blues', vmin=None, vmax=None)

            xx, yy = gdir.grid.center_grid.xy_coordinates
            xx, yy = smap.grid.transform(xx, yy, crs=gdir.grid.proj)

            yy = yy[2::5, 2::5]
            xx = xx[2::5, 2::5]
            vx = vx[2::5, 2::5]
            vy = vy[2::5, 2::5]

            f, ax = plt.subplots()
            smap.visualize(ax=ax, title='ITS_LIVE velocity',
                           cbar_title='m yr-1')
            ax.quiver(xx, yy, vx, vy)
            plt.show()

    @pytest.mark.slow
    def test_no_data_raises(self, tmp_path, monkeypatch):

        cfg.initialize()
        cfg.PATHS['working_dir'] = str(tmp_path)
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['dem_file'] = get_demo_file('dem_Columbia.tif')
        cfg.PARAMS['border'] = 10

        entity = gpd.read_file(get_demo_file('RGI60-01.10689.shp')).iloc[0]
        gdir = oggm.GlacierDirectory(entity)
        tasks.define_glacier_region(gdir)
        tasks.glacier_masks(gdir)

        base_url = ('https://cluster.klima.uni-bremen.de/~oggm/test_files/'
                    'itslive_v2/ITS_LIVE_velocity_120m_')
        monkeypatch.setattr(its_live, 'base_url', base_url)
        monkeypatch.setattr(its_live, 'region_files', {})

        # The mosaic covers the region, but has no valid data here
        get_vardata = salem.GeoTiff.get_vardata
        monkeypatch.setattr(salem.GeoTiff, 'get_vardata',
                            lambda self, *args, **kwargs: np.full_like(
                                get_vardata(self, *args, **kwargs), np.nan,
                                dtype=np.float64))

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            with pytest.raises(InvalidWorkflowError, match='ITS_LIVE'):
                its_live.itslive_velocity_to_gdir(gdir)

        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            assert 'itslive_v' not in ds


class Test_millan22:

    @pytest.mark.slow
    def test_thickvel_to_glacier(self, class_case_dir, monkeypatch):

        # Init
        cfg.initialize()
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['dem_file'] = get_demo_file('dem_Columbia.tif')
        cfg.PARAMS['border'] = 10

        entity = gpd.read_file(get_demo_file('RGI60-01.10689.shp')).iloc[0]
        gdir = oggm.GlacierDirectory(entity)
        tasks.define_glacier_region(gdir)
        tasks.glacier_masks(gdir)

        # use our files
        base_url = 'https://cluster.klima.uni-bremen.de/~oggm/test_files/millan22/'
        monkeypatch.setattr(millan22, 'default_base_url', base_url)

        millan22.millan_thickness_to_gdir(gdir)

        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            mask = ds.glacier_mask.data.astype(bool)
            thick = ds.millan_ice_thickness.where(mask).data

        # Simply some coverage and sanity checks
        assert np.isfinite(thick).sum() / mask.sum() > 0.92
        assert np.nanmax(thick) > 800
        assert np.nansum(thick) * gdir.grid.dx**2 * 1e-9 > 174

        # Velocity
        millan22.millan_velocity_to_gdir(gdir)

        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            mask = ds.glacier_mask.data.astype(bool)
            v = ds.millan_v.where(mask).data
            vx = ds.millan_vx.where(mask).data
            vy = ds.millan_vy.where(mask).data
            for vn in ['millan_v', 'millan_vx', 'millan_vy']:
                assert ds[vn].attrs['units'] == 'm yr-1'
            assert ds.millan_ice_thickness.attrs['units'] == 'm'

        # Simply some coverage and sanity checks
        assert np.isfinite(v).sum() / mask.sum() > 0.92
        assert np.nanmax(v) > 2000
        assert np.nanmax(vx) > 500
        assert np.nanmax(vy) > 400

        # Stats
        df = millan22.compile_millan_velocity_statistics([gdir]).iloc[0]
        assert df['millan_avg_vel'] > 180
        assert df['millan_max_vel'] > 2000
        assert df['millan_vel_perc_cov'] > 0.92
        assert 'millan_vol_km3' not in df
        df = millan22.compile_millan_thickness_statistics([gdir]).iloc[0]
        assert df['millan_perc_cov'] > 0.95
        assert df['millan_vol_km3'] > 174
        assert 'millan_avg_vel' not in df

        # reuse vx/vy because the test server doesn't have error files
        lookup = millan22._get_lookup_velocity().copy()
        lookup["err_vx"] = lookup["vx"]
        lookup["err_vy"] = lookup["vy"]
        # duplicate rows to cover the else block
        lookup = pd.concat([lookup, lookup], ignore_index=True)
        monkeypatch.setattr(millan22, "_lookup_velocity", lookup)

        millan22.millan_velocity_to_gdir(gdir, add_error=True)

        with xr.open_dataset(gdir.get_filepath("gridded_data")) as ds:
            mask = ds.glacier_mask.data.astype(bool)
            err_vx = ds.millan_err_vx.where(mask).data
            err_vy = ds.millan_err_vy.where(mask).data
            for vn in ['millan_err_vx', 'millan_err_vy']:
                assert ds[vn].attrs['units'] == 'm yr-1'

        assert np.isfinite(err_vx).sum() / mask.sum() > 0.9
        assert np.isfinite(err_vy).sum() / mask.sum() > 0.9

    @pytest.mark.slow
    def test_no_data_raises(self, tmp_path, monkeypatch):

        cfg.initialize()
        cfg.PATHS['working_dir'] = str(tmp_path)
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['dem_file'] = get_demo_file('dem_Columbia.tif')
        cfg.PARAMS['border'] = 10

        entity = gpd.read_file(get_demo_file('RGI60-01.10689.shp')).iloc[0]
        gdir = oggm.GlacierDirectory(entity)
        tasks.define_glacier_region(gdir)
        tasks.glacier_masks(gdir)

        base_url = 'https://cluster.klima.uni-bremen.de/~oggm/test_files/millan22/'
        monkeypatch.setattr(millan22, 'default_base_url', base_url)

        # The tiles cover the glacier, but have no valid data here
        _filter = millan22._filter
        monkeypatch.setattr(millan22, '_filter',
                            lambda ds: np.full_like(_filter(ds), np.nan))

        with pytest.raises(InvalidWorkflowError, match='Millan thickness'):
            millan22.millan_thickness_to_gdir(gdir)
        with pytest.raises(InvalidWorkflowError, match='Millan velocity'):
            millan22.millan_velocity_to_gdir(gdir)

        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            assert 'millan_ice_thickness' not in ds
            assert 'millan_v' not in ds

        df = millan22.compile_millan_thickness_statistics([gdir]).iloc[0]
        assert df['millan_perc_cov'] == 0
        df = millan22.compile_millan_velocity_statistics([gdir]).iloc[0]
        assert 'millan_avg_vel' not in df


class Test_cook23:

    @pytest.mark.slow
    def test_cook23_to_glacier(self, class_case_dir, monkeypatch):

        # Init
        cfg.initialize()
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['dem_file'] = get_demo_file('hef_srtm.tif')
        cfg.PARAMS['border'] = 10

        entity = gpd.read_file(get_demo_file('Hintereisferner_RGI5.shp')).iloc[0]
        gdir = oggm.GlacierDirectory(entity)
        tasks.define_glacier_region(gdir)
        tasks.glacier_masks(gdir)

        # use our files
        base_url = 'https://cluster.klima.uni-bremen.de/~oggm/test_files/cook23/'
        monkeypatch.setattr(cook23, 'default_base_url', base_url)

        cook23.cook23_to_gdir(gdir)

        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            mask = ds.glacier_mask.data.astype(bool)
            thick = ds.cook23_thk.where(mask).data

        # Simply some coverage and sanity checks
        assert np.isfinite(thick).sum() / mask.sum() > 0.98
        assert np.nanmax(thick) > 120
        assert np.nansum(thick) * gdir.grid.dx**2 * 1e-9 > 0.4

        # Stats
        df = cook23.compile_cook23_statistics([gdir]).iloc[0]
        assert df['cook23_perc_cov'] > 0.98
        assert df['cook23_vol_km3'] > 0.4


class Test_iceboost:

    @pytest.mark.slow
    def test_iceboost_to_gdir(self, class_case_dir):

        # Init
        cfg.initialize()
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['dem_file'] = get_demo_file('hef_srtm.tif')
        cfg.PARAMS['border'] = 10

        # RGI6
        entity = gpd.read_file(get_demo_file('Hintereisferner_RGI5.shp'))
        entity['RGIId'] = 'RGI60-11.00897'
        gdir = workflow.init_glacier_directories(entity)[0]
        tasks.define_glacier_region(gdir)
        tasks.glacier_masks(gdir)

        iceboost.iceboost_to_gdir(gdir, add_error=True)

        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            mask = ds.glacier_mask.data.astype(bool)
            thick = ds.iceboost_ice_thickness.where(mask).data
            err = ds.iceboost_ice_thickness_err.where(mask).data
            attrs = ds.iceboost_ice_thickness.attrs

        # IceBoost: 0.4216 km3 for this glacier, matched by default
        assert np.isfinite(thick).sum() / mask.sum() > 0.98
        assert 100 < np.nanmax(thick) < 200
        vol = np.nansum(thick) * gdir.grid.dx**2 * 1e-9
        np.testing.assert_allclose(vol, 0.4216, rtol=1e-4)
        np.testing.assert_allclose(attrs['iceboost_volume_km3'], 0.4216,
                                   rtol=1e-3)
        assert 0.9 < attrs['volume_correction_factor'] < 1
        assert np.all(np.isfinite(err[np.isfinite(thick)]))
        assert np.nanmean(err) > 0

        # Without volume matching, the volume differs a bit
        iceboost.iceboost_to_gdir(gdir, match_volume=False)
        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            thick_nm = ds.iceboost_ice_thickness.where(mask).data
            assert ds.iceboost_ice_thickness.volume_correction_factor == 1
        vol_nm = np.nansum(thick_nm) * gdir.grid.dx**2 * 1e-9
        np.testing.assert_allclose(vol_nm, 0.4216, rtol=0.1)
        assert vol_nm > vol * 1.02
        np.testing.assert_allclose(thick_nm * attrs['volume_correction_factor'],
                                   thick, rtol=1e-5)

        # RGI7C (a glacier complex)
        entity = gpd.read_file(get_demo_file('rgi7c_hef.shp'))
        gdir = workflow.init_glacier_directories(entity)[0]
        tasks.define_glacier_region(gdir)
        tasks.glacier_masks(gdir)

        # The source file has holes (nunataks): zeros with linear interp,
        # NaNs with nearest
        vols = []
        for interp in ['linear', 'nearest']:
            iceboost.iceboost_to_gdir(gdir, interp=interp)

            with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
                mask = ds.glacier_mask.data.astype(bool)
                thick = ds.iceboost_ice_thickness.where(mask).data
                assert 'iceboost_ice_thickness_err' not in ds

            if interp == 'linear':
                assert np.isfinite(thick).sum() / mask.sum() > 0.98
                assert (thick == 0).sum() / mask.sum() > 0.01
            else:
                assert 0.85 < np.isfinite(thick).sum() / mask.sum() < 0.95
                assert (thick == 0).sum() / mask.sum() < 0.001
            vols.append(np.nansum(thick) * gdir.grid.dx**2 * 1e-9)

        # IceBoost: 4.8165 km3 for this complex, matched by default
        np.testing.assert_allclose(vols, 4.8165, rtol=1e-4)

        # Errors
        with pytest.raises(InvalidParamsError):
            iceboost.iceboost_to_gdir(gdir, interp='cubic')
        gdir.rgi_version = '50'
        with pytest.raises(InvalidWorkflowError):
            iceboost.iceboost_to_gdir(gdir)


class Test_HugonnetMaps:

    @pytest.mark.slow
    def test_dhdt_to_glacier(self, class_case_dir, monkeypatch):

        # Init
        cfg.initialize()
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['dem_file'] = get_demo_file('dem_Columbia.tif')
        cfg.PARAMS['border'] = 10

        entity = gpd.read_file(get_demo_file('RGI60-01.10689.shp')).iloc[0]
        gdir = oggm.GlacierDirectory(entity)
        tasks.define_glacier_region(gdir)
        tasks.glacier_masks(gdir)

        # use our files
        base_url = 'https://cluster.klima.uni-bremen.de/~oggm/test_files/geodetic_ref_mb_maps/'
        monkeypatch.setattr(hugonnet_maps, 'default_base_url', base_url)

        hugonnet_maps.hugonnet_to_gdir(gdir)

        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            mask = ds.glacier_mask.data.astype(bool)
            dhdt = ds.hugonnet_dhdt.where(mask)
            assert ds.hugonnet_dhdt.attrs['units'] == 'm yr-1'

        # Simply some coverage and sanity checks
        assert np.isfinite(dhdt).sum() / mask.sum() > 0.97
        assert np.nanmax(dhdt) > 0
        assert np.nanmean(dhdt) < -3

        df = hugonnet_maps.compile_hugonnet_statistics([gdir]).iloc[0]
        assert df['hugonnet_perc_cov'] > 0.97
        assert df['hugonnet_avg_dhdt'] < -3


class Test_rgitopo:

    def test_from_dem(self, class_case_dir, monkeypatch):

        # Init
        cfg.initialize()
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PARAMS['border'] = 10

        monkeypatch.setattr(rgitopo, 'DEMS_URL', 'https://cluster.klima.uni-br'
                                                 'emen.de/~oggm/test_gdirs/dem'
                                                 's_v1/default/')

        gd = rgitopo.init_glacier_directories_from_rgitopo(['RGI60-09.01004'],
                                                           dem_source='COPDEM')
        gd = gd[0]

        assert gd.has_file('dem')
        assert gd.has_file('dem_source')
        assert gd.has_file('outlines')
        assert gd.has_file('intersects')

        # we can work from here
        tasks.glacier_masks(gd)

    def test_qc(self, class_case_dir, monkeypatch):

        # Init
        cfg.initialize()
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PARAMS['border'] = 10

        monkeypatch.setattr(rgitopo, 'DEMS_URL', 'https://cluster.klima.uni-br'
                                                 'emen.de/~oggm/test_gdirs/dem'
                                                 's_v1/default/')

        gd = rgitopo.init_glacier_directories_from_rgitopo(['RGI60-09.01004'],
                                                           dem_source='COPDEM',
                                                           keep_dem_folders=True)
        out = rgitopo.dem_quality_check(gd[0])
        assert len(out) > 5
        assert pd.Series(out).iloc[1:].sum() > 5

        # check that the file is not here if a wrong DEM is chosen
        cfg.PARAMS['continue_on_error'] = True
        rgitopo.select_dem_from_dir(gd[0], dem_source='REMA', keep_dem_folders=True)
        assert not os.path.exists(gd[0].get_filepath('dem'))
        cfg.PARAMS['continue_on_error'] = False


class Test_w5e5:
    """Test GSWP3/W5E5 support at various temporal resolutions."""

    @pytest.fixture(scope="class", name="w5e5_hef_gdir")
    def fixture_get_w5e5_hef_gdir(
        self, hef_gdir, class_case_dir
    ) -> GlacierDirectory:
        cfg.PATHS["working_dir"] = class_case_dir
        cfg.PARAMS["use_intersects"] = False
        cfg.PARAMS["hydro_month_nh"] = 1
        gdir = hef_gdir
        return gdir

    def test_fixture_get_w5e5_hef_gdir(self, w5e5_hef_gdir, class_case_dir):
        test_gdir = w5e5_hef_gdir
        assert isinstance(test_gdir, GlacierDirectory)
        assert cfg.PATHS["working_dir"] == class_case_dir
        assert not cfg.PARAMS["use_intersects"]
        assert cfg.PARAMS["hydro_month_nh"] == 1

    @pytest.mark.parametrize("dataset", ["", "_daily"])
    def test_get_gswp3_w5e5_file(self, dataset):

        from oggm.shop import w5e5

        d = f"GSWP3_W5E5{dataset}"
        for variables, _ in w5e5.BASENAMES[d].items():
            cache_path = w5e5.get_gswp3_w5e5_file(dataset=d, var=variables)
            assert cache_path is not None
            assert os.path.isfile(cache_path)
        with pytest.raises(ValueError):
            w5e5.get_gswp3_w5e5_file(d, "zoup")

    def test_glacier_gridpoint_selection(self):
        from oggm.shop import w5e5
        from oggm.shop import ecmwf
        for d in ['GSWP3_W5E5', 'GSWP3_W5E5_daily', 'ERA5']:
            # test is only done for the `inv` file, as the other files are only
            # downloaded for the HEF gridpoints as they would be too large otherwise.
            # However, the same test and other tests are done for all files
            # (also ISIMIP3b) and all glaciers in this notebook:
            # https://nbviewer.org/urls/cluster.klima.uni-bremen.de/~oggm/
            # climate/notebooks/flatten_glacier_gridpoint_tests.ipynb
            if d in ['GSWP3_W5E5', 'GSWP3_W5E5_daily']:
                res = 0.5
                with xr.open_dataset(w5e5.get_gswp3_w5e5_file(d, 'inv')) as dinv:
                    dinv = dinv.load()
            else:
                res = 0.25
                with xr.open_dataset(ecmwf.get_ecmwf_file('ERA5', 'inv')) as dinv:
                    dinv = dinv.load()

            diffs = np.sort(dinv.longitude)[1:] - np.sort(dinv.longitude)[:-1]
            np.testing.assert_allclose(diffs[diffs > 0].min(), res)

            glacier_coords = [(10.7584, 46.8003),  # HEF
                              (0, 0),  # random gridpoint not near to a glacier
                              ]
            # only test the other glaciers with monthly resolution
            if d in ['GSWP3_W5E5', 'ERA5']:
                # previous gswp3_w5e5 version, and two are only necessary for RGI7
                glacier_coords.extend(
                    [(-70.8931, -72.4474),  # RGI60-19.00124
                     (51.495, 30.9010),  # RGI60-12.01691
                     (0, 0),  # random gridpoint not near to a glacier
                     (-141.670274, 69.166921),  # in RGI7C, not in RGI6
                     (-66.855668, -67.535551),  # only in RGI7G, not in RGI6 or in RGI 7C
                     (-179.915527 + 360, 66.276108)  # RGI60-10.05049 	(near -180 longitude)
                     ]
                )

            for coord in glacier_coords:
                lon, lat = coord
                # for ERA5, all glaciers with longitudes (-0.125, 0.125) should
                # take the longitude 0 data
                # for glaciers between (-0.125 and 0) longitude, we do not want
                # to transform to +360!!!
                lon = lon + 360 if lon < dinv.longitude.min() - res / 2 else lon
                if d == 'GSWP3_W5E5':
                    # in case of GSWP3_W5E5, all glaciers with longitudes (0,1)
                    # will use the 0.5 gridpoint,
                    # and those within (-1,0) use the 359.5 point
                    # therefore, we only have the 0,360 transformation issue for ERA5
                    np.testing.assert_allclose(dinv.longitude.min() - res / 2, 0)

                # get the distances to the glacier coordinate
                c = (dinv.longitude - lon) ** 2 + (dinv.latitude - lat) ** 2
                c = c.to_dataframe('distance').sort_values('distance')
                # select the nearest climate point from the flattened glacier gridpoint
                lat_near, lon_near, dist = c.iloc[0]
                # for a randomly chosen gridpoint, the next climate gridpoint is far away
                if coord == (0, 0):
                    with pytest.raises(AssertionError):
                        assert np.abs(lat_near - lat) <= res/2
                        assert np.abs(lon_near - lon) <= res/2
                        assert dist <= ((res/2) ** 2 + (res/2)** 2) ** 0.5
                # for glaciers the next gridpoint should be the nearest
                # (GSWP3-W5E5 resolution is 0.5°)
                else:
                    assert np.abs(lat_near - lat) <= res/2
                    assert np.abs(lon_near - lon) <= res/2
                    assert dist <= ((res/2) ** 2 + (res/2) ** 2) ** 0.5

            # this only contains data for a few glaciers, let's still check some basics
            # both glaciers are not at latitude or longitude 0, but for one
            # glacier we need to pick longitude 0
            if d == 'GSWP3_W5E5':
                with xr.open_dataset(w5e5.get_gswp3_w5e5_file(d, 'temp_std')) as dtemp_std:
                    assert np.all(dtemp_std.latitude != 0)
                    assert np.all(dtemp_std.longitude != 0)
                    assert dtemp_std.isel(time=0).temp_std.std() > 0
                    assert dtemp_std.longitude.std() > 0
                    assert dtemp_std.latitude.std() > 0
            elif d == 'ERA5':
                with xr.open_dataset(ecmwf.get_ecmwf_file('ERA5', 'tmp')) as dtemp:
                    assert np.all(dtemp.latitude != 0)
                    assert np.all(dtemp.longitude >= 0)
                    assert dtemp.isel(time=0).t2m.std() > 0
                    assert dtemp.longitude.std() > 0
                    assert dtemp.latitude.std() > 0
                    # check begin and end date (this is already tested for GSWP3-W5E5)
                    assert dtemp.isel(time=0).time.values == np.datetime64('1940-01-01')
                    assert dtemp.isel(time=-1).time.values == np.datetime64('2025-12-01')

    def assert_data_bounds(
        self, dataset: xr.Dataset, period: tuple = (1901, 2019)
    ) -> bool:

        assert dataset.time[0]["time.year"] == period[0]
        assert dataset.time[-1]["time.year"] == period[1]
        assert dataset.time[0]["time.month"] == 1
        assert dataset.time[-1]["time.month"] == 12
        assert (dataset.ref_hgt > 2000) and (dataset.ref_hgt < 3000)
        assert (dataset.temp.mean() < 5) and (dataset.temp.mean() > -5)
        assert dataset.temp.min() > -30  # °C
        assert dataset.temp.max() < 30
        # prcp
        try:
            assert dataset.prcp.min() > 0  # kg/m2/month
        except AssertionError:
            # ok, we allow a small amount of months with just 0 prcp,
            # (here it is just one month)
            # values can be zero with daily data
            assert dataset.prcp.quantile(0.001) >= 0
            assert dataset.prcp.min() >= 0
        annual_prcp_sum = dataset.prcp.groupby("time.year").sum().values
        assert dataset.prcp.max() < annual_prcp_sum.mean()  # kg/m2/month
        assert np.all(annual_prcp_sum > 400)  # kg /m2/year
        assert np.all(annual_prcp_sum < 1500)

        return True

    @pytest.mark.parametrize(
        "daily,filesuffix",
        [(False, ""), (True, "_daily")],
    )
    def test_process_w5e5_data(self, w5e5_hef_gdir, daily, filesuffix):

        gdir = w5e5_hef_gdir
        from oggm.shop import w5e5

        w5e5.process_w5e5_data(gdir, daily=daily)
        path_clim = gdir.get_filepath('climate_historical',
                                      filesuffix=filesuffix)
        if not daily:
            assert "daily" not in path_clim
            assert not os.path.exists(
                gdir.get_filepath('climate_historical',
                                  filesuffix='_daily')
            )
        else:
            assert "daily" in path_clim
            assert os.path.exists(gdir.get_filepath('climate_historical',
                                                    filesuffix='_daily'))
        assert os.path.exists(path_clim)

        with xr.open_dataset(path_clim) as ds_clim:
            self.assert_data_bounds(dataset=ds_clim, period=(1979, 2019))
        if daily:
            assert ds_clim.time[0]["time.day"] == 1
            assert ds_clim.time["time.day"].max() == 31
        else:
            assert np.all(ds_clim.temp_std > 0)
            assert np.all(ds_clim.temp_std <= 10)

    def test_process_gswp3_w5e5_data(self, w5e5_hef_gdir):

        gdir = w5e5_hef_gdir  # init
        from oggm.shop import w5e5

        w5e5.process_gswp3_w5e5_data(gdir)
        path_clim = gdir.get_filepath("climate_historical")
        assert os.path.exists(path_clim)

        period = (1901, 2019)

        with xr.open_dataset(path_clim) as ds_clim:
            self.assert_data_bounds(dataset=ds_clim, period=period)
            ds_clim_monthly = ds_clim
            # temp_std
            assert np.all(ds_clim.temp_std > 0)
            assert np.all(ds_clim.temp_std <= 10)

        assert len(ds_clim_monthly.time) == (np.diff(period)[0] + 1) * 12

        # test climate statistics with winter_daily_mean_prcp
        df = utils.compile_climate_statistics([gdir], path=False,
                                              add_climate_period=[1999, 2010],
                                              add_raw_climate_statistics=True,
                                              halfsize=20)
        fs = '1979-2019'
        assert np.all(df[f'{fs}_uncorrected_winter_daily_mean_prcp'] > 1.5)
        assert np.all(df[f'{fs}_uncorrected_winter_daily_mean_prcp'] < 1.8)

        # we don't have climate data for that time period
        with pytest.raises(KeyError):
            df["1990-2030_uncorrected_winter_daily_mean_prcp"]

        # test daily implementation
        w5e5.process_gswp3_w5e5_data(gdir, daily=True)
        path_clim = gdir.get_filepath("climate_historical", filesuffix="_daily")
        assert os.path.exists(path_clim)

        with xr.open_dataset(path_clim) as ds_clim:
            self.assert_data_bounds(dataset=ds_clim, period=period)
            ds_clim_daily = ds_clim

        # compare monthly with daily
        # ignoring leap years this should hold
        assert len(ds_clim_daily.time) > (np.diff(period)[0] + 1) * 365

        # compare grid point selection
        climate_info_daily = gdir.get_climate_info(input_filesuffix='_daily')
        climate_info_monthly = gdir.get_climate_info()
        for key in ['baseline_yr_0', 'baseline_yr_1',
                    'baseline_climate_ref_hgt', 'baseline_climate_ref_pix_lon',
                    'baseline_climate_ref_pix_lat']:
            assert climate_info_daily[key] == climate_info_monthly[key]

        # compare monthly and daily precipitation
        prcp_sum_from_daily = ds_clim_daily.prcp.resample(time="MS").sum()
        np.testing.assert_allclose(prcp_sum_from_daily,
                                   ds_clim_monthly.prcp, atol=1e-4)

        # compare monthly and daily temperature
        temp_mean_from_daily = ds_clim_daily.temp.resample(time="MS").mean()
        np.testing.assert_allclose(temp_mean_from_daily,
                                   ds_clim_monthly.temp, atol=1e-4)

        # TODO: test climate statistics with winter_daily_mean_prcp
        # Currently utils.compile_climate_statistics doesn't support daily data


class Test_ecmwf:

    def test_get_ecmwf_file(self):
        from oggm.shop import ecmwf
        for d, vars in ecmwf._get_ecmwf_basenames().items():
            for v, _ in vars.items():
                assert os.path.isfile(ecmwf.get_ecmwf_file(d, v))

        with pytest.raises(ValueError):
            ecmwf.get_ecmwf_file('ERA5', 'zoup')
        with pytest.raises(ValueError):
            ecmwf.get_ecmwf_file('zoup', 'tmp')

    def test_ecmwf_historical_delta_method(self, class_case_dir):

        # Init
        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PATHS['dem_file'] = get_demo_file('hef_srtm.tif')
        cfg.PARAMS['hydro_month_nh'] = 10
        cfg.PARAMS['hydro_month_sh'] = 4

        hef_file = get_demo_file('Hintereisferner_RGI5.shp')

        gdir = workflow.init_glacier_directories(gpd.read_file(hef_file))[0]
        tasks.process_ecmwf_data(gdir, dataset='ERA5',
                                 output_filesuffix='ERA5')
        tasks.process_ecmwf_data(gdir, dataset='CERA',
                                 output_filesuffix='CERA')

        # Original BC
        tasks.historical_delta_method(gdir,
                                      replace_with_ref_data=False,
                                      delete_input_files=False,
                                      ref_filesuffix='ERA5',
                                      hist_filesuffix='CERA',
                                      output_filesuffix='CERA_alone')

        f_ref = gdir.get_filepath('climate_historical', filesuffix='ERA5')
        f_h = gdir.get_filepath('climate_historical', filesuffix='CERA_alone')
        with xr.open_dataset(f_ref) as ref, xr.open_dataset(f_h) as his:

            # Let's do some basic checks
            assert ref.attrs['ref_hgt'] == his.attrs['ref_hgt']
            ci = gdir.get_climate_info(input_filesuffix='CERA_alone')
            assert ci['baseline_climate_source'] == 'CERA|ERA5'
            assert ci['baseline_yr_0'] == 1901
            assert ci['baseline_yr_1'] == 2010

            # Climate on common period
            # (minus one year because of the automated stuff in code
            sref = ref.sel(time=slice(ref.time[0], his.time[-1]))
            shis = his.sel(time=slice(ref.time[0], his.time[-1]))

            # Climate during the chosen period should be the same
            np.testing.assert_allclose(sref.temp.mean(),
                                       shis.temp.mean(),
                                       atol=4e-3) # before 1e-3
            np.testing.assert_allclose(sref.prcp.mean(),
                                       shis.prcp.mean(),
                                       rtol=3e-3)

            # And also the annual cycle
            srefm = sref.groupby('time.month').mean(dim='time')
            shism = shis.groupby('time.month').mean(dim='time')
            np.testing.assert_allclose(srefm.temp, shism.temp, atol=4e-2)
            np.testing.assert_allclose(srefm.prcp, shism.prcp, rtol=2e-2)

            # And its std dev - but less strict
            srefm = sref.groupby('time.month').std(dim='time')
            shism = shis.groupby('time.month').std(dim='time')
            np.testing.assert_allclose(srefm.temp, shism.temp, rtol=5e-2)
            with pytest.raises(AssertionError):
                # This clearly is not scaled
                np.testing.assert_allclose(srefm.prcp, shism.prcp, rtol=0.5)

        # Replaced
        tasks.historical_delta_method(gdir,
                                      replace_with_ref_data=True,
                                      delete_input_files=False,
                                      ref_filesuffix='ERA5',
                                      hist_filesuffix='CERA',
                                      output_filesuffix='CERA_repl')

        f_ref = gdir.get_filepath('climate_historical', filesuffix='ERA5')
        f_h = gdir.get_filepath('climate_historical', filesuffix='CERA_repl')
        f_hr = gdir.get_filepath('climate_historical', filesuffix='CERA')
        with xr.open_dataset(f_ref) as ref, xr.open_dataset(f_h) as his, \
                xr.open_dataset(f_hr) as his_ref:

            # Let's do some basic checks
            assert ref.attrs['ref_hgt'] == his.attrs['ref_hgt']
            ci = gdir.get_climate_info(input_filesuffix='CERA_repl')
            assert ci['baseline_climate_source'] == 'CERA+ERA5'
            assert ci['baseline_yr_0'] == 1901
            assert ci['baseline_yr_1'] == 2025

            # Climate on common period
            sref = ref.sel(time=slice(ref.time[0], his.time[-1]))
            shis = his.sel(time=slice(ref.time[0], his.time[-1]))

            # Climate during the chosen period should be the same
            np.testing.assert_allclose(sref.temp.mean(),
                                       shis.temp.mean())
            np.testing.assert_allclose(sref.prcp.mean(),
                                       shis.prcp.mean())

            # And also the annual cycle
            srefm = sref.groupby('time.month').mean(dim='time')
            shism = shis.groupby('time.month').mean(dim='time')
            np.testing.assert_allclose(srefm.temp, shism.temp)
            np.testing.assert_allclose(srefm.prcp, shism.prcp)

            # And its std dev - should be same
            srefm = sref.groupby('time.month').std(dim='time')
            shism = shis.groupby('time.month').std(dim='time')
            np.testing.assert_allclose(srefm.temp, shism.temp)
            np.testing.assert_allclose(srefm.prcp, shism.prcp)

            # In the past the two CERA datasets are different
            his_ref = his_ref.sel(time=slice('1910', '1940'))
            his = his.sel(time=slice('1910', '1940'))
            assert np.abs(his.temp.mean() - his_ref.temp.mean()) > 1
            assert np.abs(his.temp.std() - his_ref.temp.std()) > 0.3

        # Delete files
        tasks.historical_delta_method(gdir,
                                      ref_filesuffix='ERA5',
                                      hist_filesuffix='CERA')
        assert not os.path.exists(gdir.get_filepath('climate_historical',
                                                    filesuffix='ERA5'))
        assert not os.path.exists(gdir.get_filepath('climate_historical',
                                                    filesuffix='CERA'))

    def test_ecmwf_lapserates_clim(self, tmp_path, monkeypatch):
        from oggm.shop import ecmwf
        from oggm.core.massbalance import MonthlyTIModel

        # Init
        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['working_dir'] = str(tmp_path)
        cfg.PATHS['dem_file'] = get_demo_file('hef_srtm.tif')
        hef_file = get_demo_file('Hintereisferner_RGI5.shp')
        gdir = workflow.init_glacier_directories(gpd.read_file(hef_file))[0]

        # Fake lapse rate climatology around HEF
        clim = -0.005 - 0.0001 * np.arange(1, 13)
        lons = np.arange(9.5, 12.01, 0.25)
        lats = np.arange(48, 45.49, -0.25)
        data = np.broadcast_to(clim[:, None, None],
                               (12, len(lats), len(lons)))
        fake = os.path.join(str(tmp_path), 'fake_lapserates_clim.nc')
        xr.Dataset({'lapserate': (('month', 'latitude', 'longitude'), data)},
                   coords={'month': np.arange(1, 13), 'latitude': lats,
                           'longitude': lons}).to_netcdf(fake)
        cfg.PARAMS['ecmwf_basenames']['ERA5']['lapserates_clim'] = 'fake.nc'
        orig = ecmwf.get_ecmwf_file

        def patched(dataset='ERA5', var=None):
            if dataset == 'ERA5' and var == 'lapserates_clim':
                return fake
            return orig(dataset=dataset, var=var)
        monkeypatch.setattr(ecmwf, 'get_ecmwf_file', patched)

        tasks.process_ecmwf_data(gdir, dataset='ERA5')
        tasks.process_ecmwf_data(gdir, dataset='CERA',
                                 output_filesuffix='_cera')

        # Default: constant gradient
        mb = MonthlyTIModel(gdir, melt_f=5, temp_bias=0, prcp_fac=2,
                            check_calib_params=False)
        assert not mb.temp_use_lapserates_clim
        np.testing.assert_allclose(mb.grad, -0.0065)

        # Local gradient without the monthly values. It is a build
        # parameter, recorded in the directory by the model above: another
        # value needs its own settings file
        gdir.create_new_settings('_clim',
                                 data={'temp_use_lapserates_clim': True})
        with pytest.raises(InvalidWorkflowError):
            MonthlyTIModel(gdir, melt_f=5, temp_bias=0, prcp_fac=2,
                           settings_filesuffix='_clim',
                           check_calib_params=False)

        tasks.process_lapserates_clim(gdir)
        np.testing.assert_allclose(gdir.settings['temp_lapserates_clim'], clim)

        # Same 12 values for all climate files
        for suffix, y0 in [('', 1940), ('_cera', 1901)]:
            mb = MonthlyTIModel(gdir, melt_f=5, temp_bias=0, prcp_fac=2,
                                settings_filesuffix='_clim',
                                input_filesuffix=suffix,
                                check_calib_params=False)
            assert mb.temp_use_lapserates_clim
            assert mb.ys == y0
            np.testing.assert_allclose(mb.grad, clim[mb.months - 1])
            h = np.array([mb.ref_hgt, mb.ref_hgt + 1000])
            for m in [1, 7]:
                yr = utils.date_to_floatyear(2000, m)
                t = mb.get_monthly_climate(h, year=yr)[0]
                np.testing.assert_allclose(t[1] - t[0], clim[m - 1] * 1000,
                                           rtol=1e-5)

        # The kwargs override the settings
        kw = dict(melt_f=5, temp_bias=0, prcp_fac=2, check_calib_params=False)
        kw_clim = dict(settings_filesuffix='_clim', input_filesuffix='', **kw)
        mb = MonthlyTIModel(gdir, temp_use_lapserates_clim=False, **kw_clim)
        assert not mb.temp_use_lapserates_clim
        np.testing.assert_allclose(mb.grad, -0.0065)
        mb = MonthlyTIModel(gdir, temp_use_lapserates_clim=False,
                            temp_default_gradient=-0.005, **kw_clim)
        np.testing.assert_allclose(mb.grad, -0.005)
        # A constant gradient can't be used with the monthly lapse rates
        with pytest.raises(InvalidParamsError):
            MonthlyTIModel(gdir, temp_default_gradient=-0.005, **kw_clim)
        # (the settings without suffix: constant gradient)
        mb = MonthlyTIModel(gdir, temp_use_lapserates_clim=True, **kw)
        assert mb.temp_use_lapserates_clim
        np.testing.assert_allclose(mb.grad, clim[mb.months - 1])

        # Not available for other datasets
        with pytest.raises(InvalidParamsError):
            tasks.process_lapserates_clim(gdir, dataset='ERA5L')

    def test_ecmwf_workflow(self, class_case_dir):

        # Init
        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PATHS['dem_file'] = get_demo_file('hef_srtm.tif')

        hef_file = get_demo_file('Hintereisferner_RGI5.shp')
        gdir = workflow.init_glacier_directories(gpd.read_file(hef_file))[0]

        cfg.PARAMS['baseline_climate'] = 'CERA+ERA5L'
        tasks.process_climate_data(gdir)
        assert gdir.get_filepath('climate_historical')
        # Let's do some basic checks
        ci = gdir.get_climate_info()
        assert ci['baseline_climate_source'] == 'CERA+ERA5L'
        assert ci['baseline_yr_0'] == 1901
        assert ci['baseline_yr_1'] == 2018

        # (a build parameter: another dataset in the same directory needs
        # its own settings file)
        gdir.create_new_settings('_alt',
                                 data={'baseline_climate': 'CERA|ERA5'})
        tasks.process_climate_data(gdir, settings_filesuffix='_alt',
                                   output_filesuffix='')
        assert gdir.get_filepath('climate_historical')
        # Let's do some basic checks
        ci = gdir.get_climate_info()
        assert ci['baseline_climate_source'] == 'CERA|ERA5'
        assert ci['baseline_yr_0'] == 1901
        assert ci['baseline_yr_1'] == 2010


class Test_climate_datasets:

    def test_all_at_once(self, class_case_dir):

        # Init
        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PATHS['dem_file'] = get_demo_file('hef_srtm.tif')

        hef_file = get_demo_file('Hintereisferner_RGI5.shp')

        gdir = workflow.init_glacier_directories(gpd.read_file(hef_file))[0]

        exps = ['W5E5', 'GSWP3_W5E5', 'CRU', 'HISTALP', 'ERA5', 'ERA5L', 'CERA']
        ref_hgts = []
        dft = []
        dfp = []
        for base in exps:
            # one settings file per dataset (the tests of the class share
            # the directory)
            gdir.create_new_settings(base, data={'baseline_climate': base},
                                     ignore_existing=True, overwrite=True)
            tasks.process_climate_data(gdir, settings_filesuffix=base,
                                       output_filesuffix=base)
            f = gdir.get_filepath('climate_historical', filesuffix=base)
            with xr.open_dataset(f) as ds:
                ref_hgts.append(ds.ref_hgt)
                assert ds.ref_pix_dis < 30000
                dft.append(ds.temp.to_series())
                dfp.append(ds.prcp.to_series())
        dft = pd.concat(dft, axis=1, keys=exps, sort=True)
        dfp = pd.concat(dfp, axis=1, keys=exps, sort=True)

        # Common period
        dfy = dft.resample('YS').mean().dropna().iloc[1:]
        dfm = dft.groupby(dft.index.month).mean()
        assert dfy.corr().min().min() > 0.44  # ERA5L and CERA do no correlate
        assert dfm.corr().min().min() > 0.97
        dfavg = dfy.describe()

        # Correct for hgt
        ref_h = ref_hgts[0]
        for h, d in zip(ref_hgts, exps):
            dfy[d] = dfy[d] - 0.0065 * (ref_h - h)
            dfm[d] = dfm[d] - 0.0065 * (ref_h - h)
        dfavg_cor = dfy.describe()

        # After correction less spread
        assert dfavg_cor.loc['mean'].std() < 0.8 * dfavg.loc['mean'].std()
        assert dfavg_cor.loc['mean'].std() < 2.1

        # PRECIP
        # Common period
        dfy = dfp.resample('YS').mean().dropna().iloc[1:] * 12
        dfm = dfp.groupby(dfp.index.month).mean()
        assert dfy.corr().min().min() > 0.5
        assert dfm.corr().min().min() > 0.8
        dfavg = dfy.describe()
        assert dfavg.loc['mean'].std() / dfavg.loc['mean'].mean() < 0.25  # %

    def test_vdr(self, class_case_dir):

        # Init
        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PATHS['dem_file'] = get_demo_file('hef_srtm.tif')

        hef_file = get_demo_file('Hintereisferner_RGI5.shp')

        gdir = workflow.init_glacier_directories(gpd.read_file(hef_file))[0]

        exps = ['ERA5', 'ERA5dr']
        files = []
        ref_hgts = []
        for base in exps:
            # one settings file per dataset (the tests of the class share
            # the directory)
            gdir.create_new_settings(base, data={'baseline_climate': base},
                                     ignore_existing=True, overwrite=True)
            tasks.process_climate_data(gdir, settings_filesuffix=base,
                                       output_filesuffix=base)
            files.append(gdir.get_filepath('climate_historical',
                                           filesuffix=base))
            with xr.open_dataset(files[-1]) as ds:
                ref_hgts.append(ds.ref_hgt)
                assert ds.ref_pix_dis < 10000

        with xr.open_dataset(files[0]) as d1, xr.open_dataset(files[1]) as d2:
            # there are some very small differences, likely because of different ERA5 "versions"???
            np.testing.assert_allclose(d1.temp.sel(time=slice('1979', '2018')),
                                       d2.temp.sel(time=slice('1979', '2018')),atol=1e-3)
            np.testing.assert_allclose(d1.prcp.sel(time=slice('1979', '2018')),
                                       d2.prcp.sel(time=slice('1979', '2018')), rtol=0.03)
            # Fake tests, the plots look plausible
            np.testing.assert_allclose(d2.temp_std.mean(), 3.35, atol=0.1)


class Test_bedtopo:

    def test_add_consensus(self, class_case_dir, rgi62_itmix_df, monkeypatch):

        # Init
        cfg.initialize()
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PATHS['dem_file'] = get_demo_file('hef_srtm.tif')

        entity = gpd.read_file(get_demo_file('Hintereisferner_RGI5.shp'))
        entity['RGIId'] = 'RGI60-11.00897'
        gdir = workflow.init_glacier_directories(entity)[0]
        tasks.define_glacier_region(gdir)
        tasks.glacier_masks(gdir)

        ft = utils.get_demo_file('RGI60-11.00897_thickness.tif')
        monkeypatch.setattr(utils, 'file_downloader', lambda x: ft)
        bedtopo.add_consensus_thickness(gdir)

        # Check with rasterio
        cfg.add_to_basenames('consensus', 'consensus.tif')
        gis.rasterio_to_gdir(gdir, ft, 'consensus', resampling='bilinear')

        with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
            mine = ds.consensus_ice_thickness.load()

        with rioxr.open_rasterio(gdir.get_filepath('consensus')) as ds:
            ref = ds.isel(band=0).load()

        # Check area
        my_area = np.sum(np.isfinite(mine.data)) * gdir.grid.dx**2
        np.testing.assert_allclose(my_area, gdir.rgi_area_m2, rtol=0.07)

        rio_area = np.sum(ref.data > 0) * gdir.grid.dx**2
        np.testing.assert_allclose(rio_area, gdir.rgi_area_m2, rtol=0.2)
        np.testing.assert_allclose(my_area, rio_area, rtol=0.17)

        # They are not same:
        # - interpolation not 1to1 same especially at borders
        # - we preserve total volume
        np.testing.assert_allclose(mine.sum(), ref.sum(), rtol=0.01)
        assert utils.rmsd(ref, mine) < 2

        # Check vol
        cdf = pd.read_parquet(rgi62_itmix_df, engine='pyarrow')
        ref_vol = cdf.loc[gdir.rgi_id].vol_itmix_m3
        my_vol = mine.sum() * gdir.grid.dx**2
        np.testing.assert_allclose(my_vol, ref_vol)

        # Now check the rest of the workflow
        # Check that no error when var not there
        vn = 'consensus_ice_thickness'
        centerlines.elevation_band_flowline(gdir, bin_variables=[vn, 'foo'])

        # Check vol
        df = pd.read_csv(gdir.get_filepath('elevation_band_flowline'),
                         index_col=0)
        my_vol = (df[vn] * df['area']).sum()
        np.testing.assert_allclose(my_vol, ref_vol)

        centerlines.fixed_dx_elevation_band_flowline(gdir,
                                                     bin_variables=[vn, 'foo'])
        fdf = pd.read_csv(gdir.get_filepath('elevation_band_flowline',
                                            filesuffix='_fixed_dx'),
                          index_col=0)

        # Check vol
        my_vol = (fdf[vn] * fdf['area_m2']).sum()
        np.testing.assert_allclose(my_vol, ref_vol)

        df = bedtopo.compile_consensus_statistics([gdir]).iloc[0]
        np.testing.assert_allclose(my_vol*1e-9, df['consensus_vol_km3'], rtol=1e-2)
        np.testing.assert_allclose(1, df['consensus_perc_cov'], rtol=0.05)


class Test_Glathida:

    @pytest.mark.slow
    def test_to_glacier(self, class_case_dir, monkeypatch):

        # Init
        cfg.initialize()
        cfg.PATHS['working_dir'] = class_case_dir
        cfg.PARAMS['use_intersects'] = False
        cfg.PATHS['dem_file'] = get_demo_file('dem_Columbia.tif')
        cfg.PARAMS['border'] = 10

        entity = gpd.read_file(get_demo_file('RGI60-01.10689.shp')).iloc[0]
        gdir = oggm.GlacierDirectory(entity)
        tasks.define_glacier_region(gdir)
        tasks.glacier_masks(gdir)

        # use our files
        base_url = ('https://cluster.klima.uni-bremen.de/~oggm/test_files/'
                    'glathida/glathida_2023-11-16_rgi_{}.parquet')
        monkeypatch.setattr(glathida, 'GTD_BASE_URL', base_url)

        df = glathida.glathida_to_gdir(gdir)
        assert 11000 < len(df) < 12000

        assert 'i_grid' in df
        assert 'x_proj' in df

        dsf = df[['ij_grid', 'thickness']].groupby('ij_grid').mean()
        assert 1600 < len(dsf) < 1700

        sdf = glathida.compile_glathida_statistics([gdir]).iloc[0]

        assert sdf['n_valid_gridded_points'] < sdf['n_valid_thick_points']
        assert sdf['date_mode'] < sdf['date_max']
        assert sdf['avg_thick'] < sdf['max_thick']

        odf = glathida.glathida_on_grid(gdir)
        assert odf is not None

        godf = glathida.compile_glathida_on_grid([gdir])

        assert godf is not None

    def test_to_glacier_filtered_read(self, hef_gdir, tmp_path, monkeypatch):

        gdir = hef_gdir
        n = 6
        # match format in regional files
        src = pd.DataFrame(
            {
                "survey_id": np.arange(n, dtype="int64"),
                "date": ["2000-01-01"] * n,
                "elevation_date": ["2000-01-01"] * n,
                "latitude": gdir.cenlat + np.linspace(-0.005, 0.005, n),
                "longitude": gdir.cenlon + np.linspace(-0.005, 0.005, n),
                "elevation": np.linspace(2800.0, 3000.0, n),
                "thickness": np.arange(10, 10 + n, dtype="int64"),
                "thickness_uncertainty": np.full(n, 5.0),
                "flag": [""] * n,
                "rgi_id": [gdir.rgi_id, "RGI50-11.99999"] * (n // 2),
            }
        )
        gtd_file = tmp_path / "gtd.parquet"
        src.to_parquet(gtd_file, index=False)
        monkeypatch.setattr(
            glathida.utils, "file_downloader", lambda url: str(gtd_file)
        )

        df = glathida.glathida_to_gdir(gdir)

        # Same rows, dtypes and order as the source, with a fresh index
        ref = src.iloc[[0, 2, 4]].reset_index(drop=True)
        pd.testing.assert_frame_equal(df[ref.columns], ref)
        dfc = pd.read_csv(gdir.get_filepath("glathida_data"))
        np.testing.assert_array_equal(dfc["survey_id"], ref["survey_id"])
        np.testing.assert_array_equal(dfc["ij_grid"], df["ij_grid"])

        # No data for this glacier
        src.loc[src.rgi_id == gdir.rgi_id, "rgi_id"] = "RGI50-11.99998"
        src.to_parquet(gtd_file, index=False)
        assert glathida.glathida_to_gdir(gdir) is None
