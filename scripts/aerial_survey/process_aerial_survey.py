import os
import sys

# conda cannot find the GDAL_DATA and PROJ_LIB paths, so we need to set them manually
if 'CONDA_PREFIX' in os.environ:
    # For Windows
    if sys.platform == 'win32':
        os.environ['GDAL_DATA'] = os.path.join(os.environ['CONDA_PREFIX'], 'Library', 'share', 'gdal')
        #os.environ['PROJ_LIB'] = os.path.join(os.environ['CONDA_PREFIX'], 'Library', 'share', 'proj')
    # For Linux / macOS
    else:
        os.environ['GDAL_DATA'] = os.path.join(os.environ['CONDA_PREFIX'], 'share', 'gdal')
        os.environ['PROJ_LIB'] = os.path.join(os.environ['CONDA_PREFIX'], 'share', 'proj')

import fiona
import geopandas as gpd
import pandas as pd

####################################
# Full range time-series
####################################

# Load CONUS defoliation data
gdb_path = "../../Data/Aerial_Survey/CONUS_Region9_AllYears.gdb"
layers = fiona.listlayers(gdb_path)
df = gpd.read_file(gdb_path, layer=layers[0])
sm = df[df['DCA_COMMON_NAME'] == 'spongy moth']

sm_year = sm.dissolve(by='SURVEY_YEAR', as_index=False)
sm_year['yearly_area_m2'] = sm_year['geometry'].area

# Load historical spongy moth data (from Lymantra dispar digest)
sm_hist = pd.read_csv(f"../../Data/Aerial_Survey/LD_digest/united_states.csv",
                      header=0, names=['SURVEY_YEAR', 'Acres Defoliated'],
                      thousands=',',
                      dtype={'SURVEY_YEAR': int, 'Acres Defoliated': float})
sm_hist['yearly_area_m2'] = sm_hist['Acres Defoliated']*4046.86
sm_hist = sm_hist[['SURVEY_YEAR', 'yearly_area_m2']]

# Merge historical and recent data
modern_start_year = sm_year['SURVEY_YEAR'].min()
sm_hist = sm_hist[sm_hist['SURVEY_YEAR'] <= modern_start_year]
sm_year = pd.concat([sm_hist, sm_year], ignore_index=True)

sm_year.to_csv("../../Data/Aerial_Survey/Processed/CONUS_SpongyMoth_AreaByYear.csv", index=False,
               columns=['SURVEY_YEAR', 'yearly_area_m2'])

####################################
# Specific state time-series
####################################

# Load US state boundaries
borders = gpd.read_file("../../Data/US_State_Boundaries/US_State_Boundaries.shp")
borders = borders.to_crs(sm.crs)

def get_state_area_by_year(state_name):
    state = borders[borders['NAME'] == state_name].union_all()

    # Load historical spongy moth data for the state (from Lymantra dispar digest)
    basename = state_name.replace(" ", "_").lower()
    sm_state_hist = pd.read_csv(f"../../Data/Aerial_Survey/LD_digest/{basename}.csv",
                                header=0, names=['SURVEY_YEAR', 'Acres Defoliated'],
                                thousands=',',
                                dtype={'SURVEY_YEAR': int, 'Acres Defoliated': float})
    sm_state_hist['yearly_area_m2'] = sm_state_hist['Acres Defoliated']*4046.86
    sm_state_hist = sm_state_hist[['SURVEY_YEAR', 'yearly_area_m2']]

    # Get recent aerial survey data for the state
    sm_state = sm[sm.intersects(state)]
    sm_state_year = sm_state.dissolve(by='SURVEY_YEAR', as_index=False)
    sm_state_year['yearly_area_m2'] = sm_state_year['geometry'].area
    sm_state_year = sm_state_year[['SURVEY_YEAR', 'yearly_area_m2']]

    # Merge historical and recent data
    modern_start_year = sm_state_year['SURVEY_YEAR'].min()
    sm_state_hist = sm_state_hist[sm_state_hist['SURVEY_YEAR'] <= modern_start_year]
    sm_state_year = pd.concat([sm_state_hist, sm_state_year], ignore_index=True)

    sm_state_year.to_csv(f"../../Data/Aerial_Survey/Processed/{basename}_SpongyMoth_AreaByYear.csv", index=False,
                        columns=['SURVEY_YEAR', 'yearly_area_m2'])

get_state_area_by_year("New York")
get_state_area_by_year("Massachusetts")
get_state_area_by_year("Pennsylvania")