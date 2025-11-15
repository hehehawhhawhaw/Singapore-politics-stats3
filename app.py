import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from scipy import stats
import io

try:
    import geopandas as gpd
    import folium
    from streamlit_folium import st_folium
    import json
    GEOSPATIAL_AVAILABLE = True
except ImportError:
    GEOSPATIAL_AVAILABLE = False

try:
    from utils.database import (init_db, get_db_session, AnalysisSession, SavedConfiguration, ScenarioModel, 
                                is_database_available, User, create_user, authenticate_user)
    init_db()
    DATABASE_AVAILABLE = is_database_available()
except Exception as e:
    DATABASE_AVAILABLE = False
    AnalysisSession = None
    SavedConfiguration = None
    ScenarioModel = None
    User = None
    get_db_session = None
    create_user = None
    authenticate_user = None

st.set_page_config(
    page_title="Singapore Electoral Boundaries Analysis",
    page_icon="🗳️",
    layout="wide"
)

if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
    st.session_state['user_id'] = None
    st.session_state['username'] = None

st.title("🗳️ Singapore Electoral Boundaries Analysis")
st.markdown("**Analyzing Electoral Representation and Compactness (1965-2025)**")

if not DATABASE_AVAILABLE:
    st.warning("⚠️ Database is not available. Some features like scenario saving will be disabled.", icon="⚠️")

@st.cache_data
def load_bundled_data(version=2):
    """Load bundled electoral data with correct MP counts for SMCs and GRCs."""
    try:
        from utils.data_processor import merge_electoral_data_with_mp_counts, derive_mp_counts_from_candidates
        
        mp_df = derive_mp_counts_from_candidates('data/Parliamentary General Election Results by Candidate.csv')
        
        warnings = mp_df.attrs.get('warnings', [])
        
        merged_df = merge_electoral_data_with_mp_counts(
            'data/Parliamentary General Election - Registered Electors, Rejected Votes and Spoilt Ballots.csv',
            'data/Parliamentary General Election Results by Candidate.csv'
        )
        
        result = merged_df[['year', 'constituency', 'registered_electors', 'mps', 'constituency_type']]
        
        if warnings:
            result.attrs['data_warnings'] = warnings
        
        return result
    except Exception as e:
        st.error(f"Error loading bundled data: {e}")
        return None

@st.cache_data
def process_uploaded_file(uploaded_file):
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

@st.cache_data
def process_geojson_file(uploaded_file):
    """Process uploaded GeoJSON file and calculate area and perimeter."""
    if not GEOSPATIAL_AVAILABLE:
        st.error("Geospatial libraries not available. Install geopandas, folium, and streamlit-folium.")
        return None
    
    try:
        geojson_data = json.load(uploaded_file)
        gdf = gpd.GeoDataFrame.from_features(geojson_data['features'])
        
        if gdf.crs is None:
            gdf.set_crs(epsg=4326, inplace=True)
        
        try:
            gdf_projected = gdf.to_crs(epsg=3414)
        except:
            gdf_projected = gdf.to_crs(gdf.estimate_utm_crs())
        
        gdf_projected['area_sqkm'] = gdf_projected.geometry.area / 1_000_000
        gdf_projected['perimeter_km'] = gdf_projected.geometry.length / 1_000
        
        gdf_projected['polsby_popper'] = gdf_projected.apply(
            lambda row: calculate_polsby_popper(row['area_sqkm'], row['perimeter_km']),
            axis=1
        )
        
        result_gdf = gdf.copy()
        result_gdf['area_sqkm'] = gdf_projected['area_sqkm'].values
        result_gdf['perimeter_km'] = gdf_projected['perimeter_km'].values
        result_gdf['polsby_popper'] = gdf_projected['polsby_popper'].values
        
        return result_gdf
    except Exception as e:
        st.error(f"Error processing GeoJSON file: {e}")
        return None

def calculate_representation_ratio(electors, mps):
    if mps == 0:
        return np.nan
    return electors / mps

def calculate_coefficient_of_variation(data):
    if len(data) == 0 or np.std(data) == 0:
        return 0
    return (np.std(data) / np.mean(data)) * 100

def calculate_gini_coefficient(data):
    sorted_data = np.sort(data)
    n = len(sorted_data)
    if n == 0:
        return 0
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * sorted_data)) / (n * np.sum(sorted_data)) - (n + 1) / n

def calculate_rei(ratios, ideal_ratio=30000):
    deviations = np.abs(ratios - ideal_ratio) / ideal_ratio
    return 1 - np.mean(deviations)

def calculate_polsby_popper(area, perimeter):
    if perimeter == 0:
        return 0
    return (4 * np.pi * area) / (perimeter ** 2)

def calculate_total_deviation_index(rep_deviation, compactness_deviation, w_rep=0.5, w_comp=0.5):
    """
    Calculate Total Deviation Index (TDI) combining representation and compactness deviations.
    Default weights are 0.5 each (equal importance).
    """
    return (w_rep * rep_deviation) + (w_comp * compactness_deviation)

def normalize_constituency_name(name):
    """Normalize constituency name for matching."""
    if pd.isna(name):
        return ""
    name_str = str(name).lower().strip()
    name_str = name_str.replace(' grc', '').replace(' smc', '')
    return name_str

def calculate_ideal_mps_proportional(electoral_df, total_mps):
    """
    Calculate ideal MP allocation per constituency based on proportional representation.
    Uses largest remainder method to ensure total MPs matches target.
    """
    df = electoral_df.copy()
    
    total_electors = df['registered_electors'].sum()
    
    df['exact_ideal_mps'] = (df['registered_electors'] / total_electors) * total_mps
    
    df['ideal_mps'] = np.floor(df['exact_ideal_mps']).astype(int)
    
    df['remainder'] = df['exact_ideal_mps'] - df['ideal_mps']
    allocated_mps = df['ideal_mps'].sum()
    remaining_seats = int(total_mps - allocated_mps)
    
    if remaining_seats > 0:
        top_remainders = df.nlargest(remaining_seats, 'remainder')
        df.loc[top_remainders.index, 'ideal_mps'] += 1
    
    df['ideal_voters_per_mp'] = df['registered_electors'] / df['ideal_mps'].replace(0, np.nan)
    
    return df

def create_ideal_vs_actual_dataset(electoral_df, gdf=None, name_column=None):
    """
    Create unified dataset with actual and ideal MP allocations, plus compactness if available.
    """
    df = electoral_df.copy()
    
    df['actual_voters_per_mp'] = df.apply(
        lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']), 
        axis=1
    )
    
    total_mps = int(df['mps'].sum())
    df = calculate_ideal_mps_proportional(df, total_mps)
    
    avg_voters_per_mp = df['registered_electors'].sum() / total_mps
    
    df['rep_deviation_pct'] = ((df['actual_voters_per_mp'] - avg_voters_per_mp) / avg_voters_per_mp) * 100
    
    df['match_key'] = df['constituency'].apply(normalize_constituency_name)
    
    if GEOSPATIAL_AVAILABLE and gdf is not None and name_column is not None:
        gdf_match = gdf.copy()
        gdf_match['match_key'] = gdf_match[name_column].apply(normalize_constituency_name)
        
        duplicates = gdf_match['match_key'].duplicated(keep=False)
        duplicate_keys = gdf_match[duplicates]['match_key'].unique()
        
        if len(duplicate_keys) > 0:
            dissolved_geoms = []
            failed_unions = []
            
            try:
                target_crs = 'EPSG:3414'
                gdf_match.to_crs(target_crs)
            except:
                target_crs = gdf_match.estimate_utm_crs()
            
            for key in gdf_match['match_key'].unique():
                key_geoms = gdf_match[gdf_match['match_key'] == key]
                
                if len(key_geoms) > 1:
                    try:
                        key_geoms_proj = key_geoms.to_crs(target_crs)
                        
                        buffered_gdf = gpd.GeoDataFrame(
                            {'geometry': key_geoms_proj.geometry.buffer(0)}, 
                            crs=target_crs
                        )
                        
                        unioned_geom_proj = buffered_gdf.geometry.unary_union
                        
                        if unioned_geom_proj.geom_type == 'GeometryCollection' or unioned_geom_proj.is_empty:
                            raise ValueError(f"Buffer produced GeometryCollection or empty for {key}")
                        
                        if not unioned_geom_proj.is_valid:
                            unioned_geom_proj = unioned_geom_proj.buffer(0)
                        
                        if not unioned_geom_proj.is_valid or unioned_geom_proj.is_empty:
                            raise ValueError(f"Invalid geometry after union for {key}")
                        
                        area_sqkm = unioned_geom_proj.area / 1_000_000
                        perimeter_km = unioned_geom_proj.length / 1_000
                        polsby_popper = calculate_polsby_popper(area_sqkm, perimeter_km)
                        
                        gdf_single = gpd.GeoDataFrame({'geometry': [unioned_geom_proj]}, crs=target_crs)
                        unioned_geom = gdf_single.to_crs(gdf.crs).geometry.iloc[0]
                        
                        dissolved_geoms.append({
                            'match_key': key,
                            'geometry': unioned_geom,
                            'area_sqkm': area_sqkm,
                            'perimeter_km': perimeter_km,
                            'polsby_popper': polsby_popper,
                            'union_success': True
                        })
                    except Exception as e:
                        failed_unions.append(key)
                        first_geom = key_geoms.iloc[0]
                        dissolved_geoms.append({
                            'match_key': key,
                            'geometry': first_geom['geometry'],
                            'area_sqkm': np.nan,
                            'perimeter_km': np.nan,
                            'polsby_popper': np.nan,
                            'union_success': False
                        })
                else:
                    geom = key_geoms.iloc[0]
                    dissolved_geoms.append({
                        'match_key': key,
                        'geometry': geom['geometry'],
                        'area_sqkm': geom.get('area_sqkm', np.nan),
                        'perimeter_km': geom.get('perimeter_km', np.nan),
                        'polsby_popper': geom.get('polsby_popper', np.nan),
                        'union_success': True
                    })
            
            gdf_match = gpd.GeoDataFrame(dissolved_geoms, crs=gdf.crs)
            
            df.attrs['geometry_dissolved'] = len(duplicate_keys)
            df.attrs['dissolved_keys'] = list(duplicate_keys)
            df.attrs['failed_unions'] = failed_unions
            df.attrs['failed_union_count'] = len(failed_unions)
        
        original_count = len(df)
        
        merge_columns = ['match_key', 'geometry', 'area_sqkm', 'perimeter_km', 'polsby_popper']
        if 'union_success' in gdf_match.columns:
            merge_columns.append('union_success')
        
        df = df.merge(
            gdf_match[merge_columns],
            on='match_key',
            how='left'
        )
        
        if len(df) != original_count:
            raise ValueError(f"Merge created duplicate rows: {original_count} → {len(df)}. This should not happen after dissolution.")
        
        if 'geometry' in df.columns and gdf.crs is not None:
            valid_geoms = df['geometry'].notna().any()
            if valid_geoms:
                df = gpd.GeoDataFrame(df, geometry='geometry', crs=gdf.crs)
    
    return df

def create_deviation_map(gdf, name_column=None):
    """Create an interactive Folium map colored by representation deviation percentage."""
    if not GEOSPATIAL_AVAILABLE:
        st.error("Geospatial libraries not available")
        return None
    
    gdf_valid = gdf[gdf.geometry.notna()].copy()
    
    if len(gdf_valid) == 0:
        raise ValueError("No valid geometries found in the dataset")
    
    gdf_map = gdf_valid.reset_index(drop=False)
    if 'index' in gdf_map.columns:
        gdf_map = gdf_map.rename(columns={'index': 'feature_id'})
    else:
        gdf_map['feature_id'] = range(len(gdf_map))
    
    if name_column is None:
        possible_names = ['name', 'Name', 'NAME', 'constituency', 'Constituency', 'PLN_AREA_N', 'district']
        for col in possible_names:
            if col in gdf_map.columns:
                name_column = col
                break
    
    bounds = gdf_map.total_bounds
    center_lat = (bounds[1] + bounds[3]) / 2
    center_lon = (bounds[0] + bounds[2]) / 2
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles='OpenStreetMap'
    )
    
    geojson_data = gdf_map.__geo_interface__
    for i, feature in enumerate(geojson_data['features']):
        feature['id'] = i
        if 'properties' not in feature:
            feature['properties'] = {}
        feature['properties']['feature_id'] = i
    
    folium.Choropleth(
        geo_data=geojson_data,
        data=gdf_map,
        columns=['feature_id', 'rep_deviation_pct'],
        key_on='feature.properties.feature_id',
        fill_color='RdYlGn_r',
        fill_opacity=0.7,
        line_opacity=0.2,
        legend_name='Representation Deviation (%)',
        nan_fill_color='gray'
    ).add_to(m)
    
    for idx, row in gdf_map.iterrows():
        if name_column and name_column in gdf_map.columns:
            name = row[name_column]
        elif 'constituency' in gdf_map.columns:
            name = row['constituency']
        else:
            name = f"Area {idx}"
        
        tooltip_parts = [f"<b>{name}</b>"]
        
        if 'mps' in row and not pd.isna(row['mps']):
            tooltip_parts.append(f"Actual MPs: {int(row['mps'])}")
        
        if 'ideal_mps' in row and not pd.isna(row['ideal_mps']):
            tooltip_parts.append(f"Ideal MPs: {row['ideal_mps']:.1f}")
        
        if 'rep_deviation_pct' in row and not pd.isna(row['rep_deviation_pct']):
            tooltip_parts.append(f"Deviation: {row['rep_deviation_pct']:.1f}%")
        
        if 'actual_voters_per_mp' in row and not pd.isna(row['actual_voters_per_mp']):
            tooltip_parts.append(f"Voters/MP: {row['actual_voters_per_mp']:.0f}")
        
        if 'polsby_popper' in row and not pd.isna(row['polsby_popper']):
            tooltip_parts.append(f"Compactness: {row['polsby_popper']:.3f}")
        
        tooltip_text = "<br>".join(tooltip_parts)
        
        folium.GeoJson(
            row.geometry,
            style_function=lambda x: {
                'fillColor': 'transparent',
                'color': 'transparent',
                'weight': 0
            },
            tooltip=tooltip_text
        ).add_to(m)
    
    return m

def create_compactness_map(gdf, name_column=None):
    """Create an interactive Folium map colored by compactness score."""
    if not GEOSPATIAL_AVAILABLE:
        st.error("Geospatial libraries not available")
        return None
    
    gdf_map = gdf.reset_index(drop=False)
    if 'index' in gdf_map.columns:
        gdf_map = gdf_map.rename(columns={'index': 'feature_id'})
    else:
        gdf_map['feature_id'] = range(len(gdf_map))
    
    if name_column is None:
        possible_names = ['name', 'Name', 'NAME', 'constituency', 'Constituency', 'PLN_AREA_N', 'district']
        for col in possible_names:
            if col in gdf_map.columns:
                name_column = col
                break
    
    bounds = gdf_map.total_bounds
    center_lat = (bounds[1] + bounds[3]) / 2
    center_lon = (bounds[0] + bounds[2]) / 2
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles='OpenStreetMap'
    )
    
    geojson_data = gdf_map.__geo_interface__
    for i, feature in enumerate(geojson_data['features']):
        feature['id'] = i
        if 'properties' not in feature:
            feature['properties'] = {}
        feature['properties']['feature_id'] = i
    
    folium.Choropleth(
        geo_data=geojson_data,
        data=gdf_map,
        columns=['feature_id', 'polsby_popper'],
        key_on='feature.properties.feature_id',
        fill_color='RdYlGn',
        fill_opacity=0.7,
        line_opacity=0.2,
        legend_name='Polsby-Popper Compactness Score',
        nan_fill_color='gray'
    ).add_to(m)
    
    for idx, row in gdf_map.iterrows():
        if name_column and name_column in gdf_map.columns:
            name = row[name_column]
        elif 'constituency' in gdf_map.columns:
            name = row['constituency']
        else:
            name = f"Area {idx}"
        tooltip_text = f"{name}<br>Compactness: {row['polsby_popper']:.3f}<br>Area: {row['area_sqkm']:.2f} km²<br>Perimeter: {row['perimeter_km']:.2f} km"
        
        folium.GeoJson(
            row.geometry,
            style_function=lambda x: {
                'fillColor': 'transparent',
                'color': 'transparent',
                'weight': 0
            },
            tooltip=tooltip_text
        ).add_to(m)
    
    return m

def create_tdi_map(gdf, name_column=None):
    """Create an interactive Folium map colored by Total Deviation Index (TDI)."""
    if not GEOSPATIAL_AVAILABLE:
        st.error("Geospatial libraries not available")
        return None
    
    gdf_valid = gdf[gdf.geometry.notna()].copy()
    
    if len(gdf_valid) == 0:
        raise ValueError("No valid geometries found in the dataset")
    
    gdf_map = gdf_valid.reset_index(drop=False)
    if 'index' in gdf_map.columns:
        gdf_map = gdf_map.rename(columns={'index': 'feature_id'})
    else:
        gdf_map['feature_id'] = range(len(gdf_map))
    
    if name_column is None:
        possible_names = ['name', 'Name', 'NAME', 'constituency', 'Constituency', 'PLN_AREA_N', 'district']
        for col in possible_names:
            if col in gdf_map.columns:
                name_column = col
                break
    
    bounds = gdf_map.total_bounds
    center_lat = (bounds[1] + bounds[3]) / 2
    center_lon = (bounds[0] + bounds[2]) / 2
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles='OpenStreetMap'
    )
    
    geojson_data = gdf_map.__geo_interface__
    for i, feature in enumerate(geojson_data['features']):
        feature['id'] = i
        if 'properties' not in feature:
            feature['properties'] = {}
        feature['properties']['feature_id'] = i
    
    folium.Choropleth(
        geo_data=geojson_data,
        data=gdf_map,
        columns=['feature_id', 'tdi'],
        key_on='feature.properties.feature_id',
        fill_color='RdYlGn_r',
        fill_opacity=0.7,
        line_opacity=0.2,
        legend_name='Total Deviation Index (%)',
        nan_fill_color='gray'
    ).add_to(m)
    
    for idx, row in gdf_map.iterrows():
        if name_column and name_column in gdf_map.columns:
            name = row[name_column]
        elif 'constituency' in gdf_map.columns:
            name = row['constituency']
        else:
            name = f"Area {idx}"
        
        tooltip_parts = [f"<b>{name}</b>"]
        
        if 'tdi' in row and not pd.isna(row['tdi']):
            tooltip_parts.append(f"<b>TDI:</b> {row['tdi']:.2f}%")
        
        if 'rep_deviation_pct' in row and not pd.isna(row['rep_deviation_pct']):
            tooltip_parts.append(f"Rep Deviation: {row['rep_deviation_pct']:.1f}%")
        
        if 'comp_deviation_pct' in row and not pd.isna(row['comp_deviation_pct']):
            tooltip_parts.append(f"Comp Deviation: {row['comp_deviation_pct']:.1f}%")
        
        if 'polsby_popper' in row and not pd.isna(row['polsby_popper']):
            tooltip_parts.append(f"Compactness: {row['polsby_popper']:.3f}")
        
        if 'actual_voters_per_mp' in row and not pd.isna(row['actual_voters_per_mp']):
            tooltip_parts.append(f"Voters/MP: {row['actual_voters_per_mp']:.0f}")
        
        tooltip_text = "<br>".join(tooltip_parts)
        
        folium.GeoJson(
            row.geometry,
            style_function=lambda x: {
                'fillColor': 'transparent',
                'color': 'transparent',
                'weight': 0
            },
            tooltip=tooltip_text
        ).add_to(m)
    
    return m

def create_ideal_map(gdf, name_column=None):
    """Create an interactive Folium map showing ideal vs actual MP allocation."""
    if not GEOSPATIAL_AVAILABLE:
        st.error("Geospatial libraries not available")
        return None
    
    gdf_valid = gdf[gdf.geometry.notna()].copy()
    
    if len(gdf_valid) == 0:
        raise ValueError("No valid geometries found in the dataset")
    
    gdf_map = gdf_valid.reset_index(drop=False)
    if 'index' in gdf_map.columns:
        gdf_map = gdf_map.rename(columns={'index': 'feature_id'})
    else:
        gdf_map['feature_id'] = range(len(gdf_map))
    
    if name_column is None:
        possible_names = ['name', 'Name', 'NAME', 'constituency', 'Constituency', 'PLN_AREA_N', 'district']
        for col in possible_names:
            if col in gdf_map.columns:
                name_column = col
                break
    
    if 'ideal_mps' not in gdf_map.columns or 'mps' not in gdf_map.columns:
        raise ValueError("Dataset must contain 'ideal_mps' and 'mps' columns")
    
    gdf_map['mp_deviation'] = gdf_map['mps'] - gdf_map['ideal_mps']
    
    bounds = gdf_map.total_bounds
    center_lat = (bounds[1] + bounds[3]) / 2
    center_lon = (bounds[0] + bounds[2]) / 2
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles='OpenStreetMap'
    )
    
    geojson_data = gdf_map.__geo_interface__
    for i, feature in enumerate(geojson_data['features']):
        feature['id'] = i
        if 'properties' not in feature:
            feature['properties'] = {}
        feature['properties']['feature_id'] = i
    
    folium.Choropleth(
        geo_data=geojson_data,
        data=gdf_map,
        columns=['feature_id', 'mp_deviation'],
        key_on='feature.properties.feature_id',
        fill_color='RdYlGn_r',
        fill_opacity=0.7,
        line_opacity=0.2,
        legend_name='MP Deviation from Ideal (Actual - Ideal)',
        nan_fill_color='gray'
    ).add_to(m)
    
    for idx, row in gdf_map.iterrows():
        if name_column and name_column in gdf_map.columns:
            name = row[name_column]
        elif 'constituency' in gdf_map.columns:
            name = row['constituency']
        else:
            name = f"Area {idx}"
        
        tooltip_parts = [f"<b>{name}</b>"]
        
        if 'mps' in row and not pd.isna(row['mps']):
            tooltip_parts.append(f"<b>Actual MPs:</b> {int(row['mps'])}")
        
        if 'ideal_mps' in row and not pd.isna(row['ideal_mps']):
            tooltip_parts.append(f"<b>Ideal MPs:</b> {row['ideal_mps']:.2f}")
        
        if 'mp_deviation' in row and not pd.isna(row['mp_deviation']):
            deviation_sign = "+" if row['mp_deviation'] > 0 else ""
            tooltip_parts.append(f"<b>Deviation:</b> {deviation_sign}{row['mp_deviation']:.2f}")
        
        if 'registered_electors' in row and not pd.isna(row['registered_electors']):
            tooltip_parts.append(f"Electors: {int(row['registered_electors']):,}")
        
        if 'actual_voters_per_mp' in row and not pd.isna(row['actual_voters_per_mp']):
            tooltip_parts.append(f"Actual Voters/MP: {row['actual_voters_per_mp']:.0f}")
        
        if 'ideal_voters_per_mp' in row and not pd.isna(row['ideal_voters_per_mp']):
            tooltip_parts.append(f"Ideal Voters/MP: {row['ideal_voters_per_mp']:.0f}")
        
        tooltip_text = "<br>".join(tooltip_parts)
        
        folium.GeoJson(
            row.geometry,
            style_function=lambda x: {
                'fillColor': 'transparent',
                'color': 'transparent',
                'weight': 0
            },
            tooltip=tooltip_text
        ).add_to(m)
    
    return m

tabs = st.tabs([
    "📊 Data Upload & Overview",
    "📈 Representation Analysis", 
    "🔷 Compactness Analysis",
    "🗺️ Ideal Map",
    "⚖️ Total Deviation Index (TDI)",
    "📊 Multi-Year Comparison",
    "🎯 Clustering Analysis",
    "🔍 Constituency Drill-Down",
    "🧪 Scenario Modeling",
    "📥 Download & Reports"
])

with tabs[0]:
    st.header("Data Upload & Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Electoral Data")
        data_source = st.radio(
            "Choose data source:",
            ["Use bundled Singapore data (1965-2025)", "Upload custom data"],
            key='data_source'
        )
        
        if data_source == "Use bundled Singapore data (1965-2025)":
            if st.button("Load Bundled Data"):
                with st.spinner("Loading Singapore electoral data..."):
                    df = load_bundled_data()
                    if df is not None:
                        st.session_state['main_df'] = df
                        st.success(f"✅ Loaded {len(df)} records from {df['year'].min()} to {df['year'].max()}")
                        
                        warnings = df.attrs.get('data_warnings', [])
                        if warnings:
                            with st.expander("⚠️ Data Quality Warnings", expanded=False):
                                st.warning(f"Found {len(warnings)} GRC constituencies where MP count could not be derived from candidate data:")
                                for warning in warnings:
                                    st.text(f"  • {warning}")
        else:
            uploaded_file = st.file_uploader(
                "Upload electoral data (CSV/Excel)",
                type=['csv', 'xlsx', 'xls'],
                key='electoral_upload'
            )
            
            if uploaded_file:
                user_data = process_uploaded_file(uploaded_file)
                
                if user_data is not None:
                    st.write("**Preview of uploaded data:**")
                    st.dataframe(user_data.head())
                    
                    required_cols = st.multiselect(
                        "Map columns to required fields:",
                        options=user_data.columns.tolist(),
                        key='col_mapping'
                    )
    
    with col2:
        st.subheader("Boundary Data (Optional)")
        if GEOSPATIAL_AVAILABLE:
            geo_file = st.file_uploader(
                "Upload constituency boundaries (GeoJSON)",
                type=['geojson', 'json'],
                key='geo_upload',
                help="Optional: Upload GeoJSON file with constituency boundaries for compactness analysis"
            )
        else:
            st.warning("⚠️ Geospatial libraries not installed. Boundary analysis unavailable.")
    
    if 'main_df' in st.session_state:
        df = st.session_state['main_df']
        st.subheader("📋 Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", len(df))
        col2.metric("Years Covered", f"{df['year'].min()}-{df['year'].max()}")
        col3.metric("Constituencies", df['constituency'].nunique())
        col4.metric("Total Electors (Latest)", f"{df[df['year']==df['year'].max()]['registered_electors'].sum():,}")
        
        st.dataframe(df.head(20), use_container_width=True)

with tabs[1]:
    st.header("Representation Analysis")
    
    if 'main_df' not in st.session_state:
        st.warning("⚠️ Please upload or load electoral data in the 'Data Upload & Overview' tab first.")
    else:
        df = st.session_state['main_df'].copy()
        
        df['voters_per_mp'] = df.apply(
            lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']), 
            axis=1
        )
        
        year_selector = st.selectbox(
            "Select year for analysis:",
            options=sorted(df['year'].unique()),
            index=len(df['year'].unique())-1
        )
        
        year_data = df[df['year'] == year_selector]
        
        st.subheader(f"📊 Representation Metrics for {year_selector}")
        
        col1, col2, col3, col4 = st.columns(4)
        
        avg_ratio = year_data['voters_per_mp'].mean()
        cv = calculate_coefficient_of_variation(year_data['voters_per_mp'].dropna())
        gini = calculate_gini_coefficient(year_data['voters_per_mp'].dropna())
        rei = calculate_rei(year_data['voters_per_mp'].dropna(), avg_ratio)
        
        col1.metric("Avg Voters/MP", f"{avg_ratio:,.0f}")
        col2.metric("Coefficient of Variation", f"{cv:.2f}%")
        col3.metric("Gini Coefficient", f"{gini:.3f}")
        col4.metric("REI Score", f"{rei:.3f}")
        
        fig = px.histogram(
            year_data,
            x='voters_per_mp',
            nbins=30,
            title=f'Distribution of Voters per MP ({year_selector})',
            labels={'voters_per_mp': 'Voters per MP'},
            color_discrete_sequence=['#636EFA']
        )
        fig.add_vline(x=avg_ratio, line_dash="dash", line_color="red", 
                     annotation_text="Average", annotation_position="top right")
        st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Top 10 Most Represented (Fewest Voters/MP)**")
            most_rep = year_data.nsmallest(10, 'voters_per_mp')[
                ['constituency', 'registered_electors', 'mps', 'voters_per_mp']
            ].copy()
            most_rep.columns = ['Constituency', 'Electors', 'MPs', 'Voters/MP']
            st.dataframe(most_rep, use_container_width=True)
        
        with col2:
            st.markdown("**Top 10 Least Represented (Most Voters/MP)**")
            least_rep = year_data.nlargest(10, 'voters_per_mp')[
                ['constituency', 'registered_electors', 'mps', 'voters_per_mp']
            ].copy()
            least_rep.columns = ['Constituency', 'Electors', 'MPs', 'Voters/MP']
            st.dataframe(least_rep, use_container_width=True)
        
        st.subheader("📈 Lorenz Curve - Representation Inequality")
        
        sorted_ratios = np.sort(year_data['voters_per_mp'].dropna())
        cumsum_ratios = np.cumsum(sorted_ratios)
        cumsum_normalized = cumsum_ratios / cumsum_ratios[-1]
        equal_line = np.linspace(0, 1, len(cumsum_normalized))
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=equal_line, y=equal_line,
            mode='lines',
            name='Perfect Equality',
            line=dict(dash='dash', color='gray')
        ))
        fig.add_trace(go.Scatter(
            x=equal_line, y=cumsum_normalized,
            mode='lines',
            name='Actual Distribution',
            line=dict(color='#636EFA', width=3),
            fill='tonexty'
        ))
        fig.update_layout(
            title=f'Lorenz Curve for Voters/MP Distribution ({year_selector})',
            xaxis_title='Cumulative Share of Constituencies',
            yaxis_title='Cumulative Share of Voters/MP',
            hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown(f"""
        **Gini Coefficient: {gini:.3f}**  
        - 0 = Perfect equality (all constituencies have identical voters/MP)
        - 1 = Maximum inequality  
        - Current value indicates {'low' if gini < 0.2 else 'moderate' if gini < 0.4 else 'high'} inequality
        """)

with tabs[2]:
    st.header("Compactness Analysis")
    
    if not GEOSPATIAL_AVAILABLE:
        st.error("⚠️ Geospatial libraries are not installed. Compactness analysis is unavailable.")
        st.info("To enable this feature, install: geopandas, folium, and streamlit-folium")
    else:
        geo_file = st.file_uploader(
            "Upload GeoJSON file with constituency boundaries",
            type=['geojson', 'json'],
            key='compactness_geo'
        )
        
        if geo_file:
            with st.spinner("Processing boundary data..."):
                gdf = process_geojson_file(geo_file)
            
            if gdf is not None:
                possible_names = ['name', 'Name', 'NAME', 'PLN_AREA_N', 'constituency', 'district']
                name_column = None
                for col in possible_names:
                    if col in gdf.columns:
                        name_column = col
                        break
                
                if name_column is None:
                    name_column = st.selectbox(
                        "Select the column containing constituency names:",
                        options=gdf.columns.tolist()
                    )
                
                st.success(f"✅ Loaded {len(gdf)} constituency boundaries")
                
                display_df = gdf[[name_column, 'area_sqkm', 'perimeter_km', 'polsby_popper']].copy()
                display_df.columns = ['Constituency', 'Area (km²)', 'Perimeter (km)', 'Polsby-Popper Score']
                display_df = display_df.sort_values('Polsby-Popper Score', ascending=False)
                
                st.subheader("📋 Compactness Scores")
                st.dataframe(display_df, use_container_width=True)
                
                st.subheader("🗺️ Interactive Compactness Map")
                st.markdown("**Green = More Compact, Red = Less Compact**")
                
                try:
                    map_obj = create_compactness_map(gdf, name_column)
                    if map_obj:
                        st_folium(map_obj, width=1200, height=600)
                except Exception as e:
                    st.error(f"Error creating map: {e}")
                
                fig = px.bar(
                    display_df.head(20),
                    x='Polsby-Popper Score',
                    y='Constituency',
                    orientation='h',
                    title='Top 20 Most Compact Constituencies',
                    color='Polsby-Popper Score',
                    color_continuous_scale='RdYlGn'
                )
                fig.update_layout(height=600)
                st.plotly_chart(fig, use_container_width=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Compactness Statistics:**")
                    st.write(f"- Mean: {gdf['polsby_popper'].mean():.3f}")
                    st.write(f"- Median: {gdf['polsby_popper'].median():.3f}")
                    st.write(f"- Std Dev: {gdf['polsby_popper'].std():.3f}")
                    st.write(f"- Min: {gdf['polsby_popper'].min():.3f}")
                    st.write(f"- Max: {gdf['polsby_popper'].max():.3f}")
                
                with col2:
                    st.markdown("**Area Statistics:**")
                    st.write(f"- Mean Area: {gdf['area_sqkm'].mean():.2f} km²")
                    st.write(f"- Median Area: {gdf['area_sqkm'].median():.2f} km²")
                    st.write(f"- Total Area: {gdf['area_sqkm'].sum():.2f} km²")
                    st.write(f"- Min Area: {gdf['area_sqkm'].min():.2f} km²")
                    st.write(f"- Max Area: {gdf['area_sqkm'].max():.2f} km²")
                
                st.session_state['compactness_df'] = display_df
                st.session_state['geometry_gdf'] = gdf
                st.session_state['geometry_name_column'] = name_column

with tabs[3]:
    st.header("🗺️ Ideal Map - Proportional Representation Analysis")
    
    st.markdown("""
    This map shows the **ideal MP allocation** based on proportional representation compared to **actual MP allocation**.
    
    - **Ideal MPs**: Calculated using the largest remainder method to ensure proportional representation
    - **Actual MPs**: Current MP allocation per constituency
    - **Deviation**: Difference between actual and ideal (positive = over-represented, negative = under-represented)
    """)
    
    if not GEOSPATIAL_AVAILABLE:
        st.error("⚠️ Geospatial libraries are not installed. Map visualization is unavailable.")
        st.info("To enable this feature, install: geopandas, folium, and streamlit-folium")
    elif 'main_df' not in st.session_state:
        st.warning("⚠️ Please upload or load electoral data in the 'Data Upload & Overview' tab first.")
    else:
        df = st.session_state['main_df'].copy()
        
        year_for_ideal = st.selectbox(
            "Select year for ideal map analysis:",
            options=sorted(df['year'].unique()),
            index=len(df['year'].unique())-1,
            key='ideal_map_year'
        )
        
        year_data = df[df['year'] == year_for_ideal].copy()
        
        has_geometry = 'geometry_gdf' in st.session_state and 'geometry_name_column' in st.session_state
        
        if not has_geometry:
            st.warning("""
            ⚠️ **No boundary data available.**  
            
            To visualize the ideal map:
            1. Go to the **Compactness Analysis** tab
            2. Upload a GeoJSON file with constituency boundaries
            3. Return to this tab to see the ideal map
            """)
            
            st.subheader("📊 Ideal vs Actual MP Allocation (Table View)")
            
            total_mps = int(year_data['mps'].sum())
            comparison_df = calculate_ideal_mps_proportional(year_data, total_mps)
            
            comparison_df['mp_deviation'] = comparison_df['mps'] - comparison_df['ideal_mps']
            comparison_df['actual_voters_per_mp'] = comparison_df['registered_electors'] / comparison_df['mps'].replace(0, np.nan)
            
            display_cols = comparison_df[['constituency', 'registered_electors', 'mps', 
                                          'ideal_mps', 'mp_deviation', 'actual_voters_per_mp', 
                                          'ideal_voters_per_mp']].copy()
            display_cols.columns = ['Constituency', 'Electors', 'Actual MPs', 'Ideal MPs', 
                                   'Deviation', 'Actual Voters/MP', 'Ideal Voters/MP']
            display_cols = display_cols.sort_values('Deviation', ascending=False)
            
            st.dataframe(
                display_cols.style.background_gradient(cmap='RdYlGn_r', subset=['Deviation']),
                use_container_width=True
            )
        else:
            gdf = st.session_state['geometry_gdf']
            name_col = st.session_state['geometry_name_column']
            
            if st.button("Generate Ideal Map", key='gen_ideal_map'):
                with st.spinner("Generating ideal MP allocation..."):
                    total_mps = int(year_data['mps'].sum())
                    comparison_df = create_ideal_vs_actual_dataset(year_data, gdf, name_col)
                    
                    comparison_df['mp_deviation'] = comparison_df['mps'] - comparison_df['ideal_mps']
                    
                    st.session_state['ideal_map_df'] = comparison_df
                    st.success(f"✅ Generated ideal map for {year_for_ideal}")
            
            if 'ideal_map_df' in st.session_state:
                ideal_df = st.session_state['ideal_map_df']
                
                st.subheader("📊 Summary Statistics")
                
                col1, col2, col3 = st.columns(3)
                total_actual_mps = int(ideal_df['mps'].sum())
                total_ideal_mps = ideal_df['ideal_mps'].sum()
                avg_deviation = ideal_df['mp_deviation'].abs().mean()
                
                col1.metric("Total MPs", total_actual_mps)
                col2.metric("Ideal Total MPs", f"{total_ideal_mps:.1f}")
                col3.metric("Avg Absolute Deviation", f"{avg_deviation:.2f}")
                
                st.markdown("---")
                
                st.subheader("🗺️ Interactive Ideal Map")
                st.markdown("""
                **Color Scale:**
                - **Red**: Over-represented (more MPs than ideal)
                - **Yellow**: Close to ideal
                - **Green**: Under-represented (fewer MPs than ideal)
                """)
                
                try:
                    map_obj = create_ideal_map(ideal_df, name_col)
                    if map_obj:
                        st_folium(map_obj, width=1200, height=600)
                except Exception as e:
                    st.error(f"Error creating map: {e}")
                
                st.subheader("📋 Detailed Analysis")
                
                over_represented = ideal_df[ideal_df['mp_deviation'] > 0].sort_values('mp_deviation', ascending=False)
                under_represented = ideal_df[ideal_df['mp_deviation'] < 0].sort_values('mp_deviation')
                ideal_represented = ideal_df[ideal_df['mp_deviation'].abs() < 0.5]
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown("**Over-Represented** (More MPs than ideal)")
                    if len(over_represented) > 0:
                        over_display = over_represented[['constituency', 'mps', 'ideal_mps', 'mp_deviation']].copy()
                        over_display.columns = ['Constituency', 'Actual', 'Ideal', 'Deviation']
                        st.dataframe(over_display.head(10), use_container_width=True)
                    else:
                        st.info("No over-represented constituencies")
                
                with col2:
                    st.markdown("**Close to Ideal** (Within ±0.5 MPs)")
                    if len(ideal_represented) > 0:
                        ideal_display = ideal_represented[['constituency', 'mps', 'ideal_mps', 'mp_deviation']].copy()
                        ideal_display.columns = ['Constituency', 'Actual', 'Ideal', 'Deviation']
                        st.dataframe(ideal_display.head(10), use_container_width=True)
                    else:
                        st.info("No constituencies close to ideal")
                
                with col3:
                    st.markdown("**Under-Represented** (Fewer MPs than ideal)")
                    if len(under_represented) > 0:
                        under_display = under_represented[['constituency', 'mps', 'ideal_mps', 'mp_deviation']].copy()
                        under_display.columns = ['Constituency', 'Actual', 'Ideal', 'Deviation']
                        st.dataframe(under_display.head(10), use_container_width=True)
                    else:
                        st.info("No under-represented constituencies")
                
                st.subheader("📊 MP Deviation Distribution")
                
                fig = px.histogram(
                    ideal_df,
                    x='mp_deviation',
                    nbins=30,
                    title='Distribution of MP Deviations from Ideal',
                    labels={'mp_deviation': 'MP Deviation (Actual - Ideal)'},
                    color_discrete_sequence=['#636EFA']
                )
                fig.add_vline(x=0, line_dash="dash", line_color="red", 
                             annotation_text="Perfect Representation")
                st.plotly_chart(fig, use_container_width=True)
                
                st.subheader("📥 Download Results")
                
                download_df = ideal_df[['constituency', 'registered_electors', 'mps', 
                                       'ideal_mps', 'mp_deviation', 'actual_voters_per_mp', 
                                       'ideal_voters_per_mp']].copy()
                
                if 'geometry' in download_df.columns:
                    download_df = download_df.drop(columns=['geometry', 'match_key'], errors='ignore')
                
                csv_data = download_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Ideal Map Analysis (CSV)",
                    data=csv_data,
                    file_name=f"ideal_map_analysis_{year_for_ideal}.csv",
                    mime="text/csv"
                )

with tabs[4]:
    st.header("⚖️ Total Deviation Index (TDI) Analysis")
    
    st.markdown("""
    The **Total Deviation Index (TDI)** combines two key dimensions of electoral fairness:
    
    1. **Representation Deviation** - How far each constituency deviates from equal representation (voters per MP)
    2. **Compactness Deviation** - How far each constituency's shape deviates from geometric ideals (Polsby-Popper score)
    
    **Formula:** `TDI = (w_rep × |Rep Deviation %|) + (w_comp × Comp Deviation %)`
    
    **Lower TDI = Better** (closer to ideal on both dimensions)
    """)
    
    if 'main_df' not in st.session_state:
        st.warning("⚠️ Please upload or load electoral data in the 'Data Upload & Overview' tab first.")
    else:
        df = st.session_state['main_df'].copy()
        
        year_for_tdi = st.selectbox(
            "Select year for TDI analysis:",
            options=sorted(df['year'].unique()),
            index=len(df['year'].unique())-1,
            key='tdi_year_select'
        )
        
        actual_year_data = df[df['year'] == year_for_tdi].copy()
        
        has_geometry = 'geometry_gdf' in st.session_state and 'geometry_name_column' in st.session_state
        
        col1, col2 = st.columns(2)
        with col1:
            w_rep = st.slider("Representation Weight", 0.0, 1.0, 0.5, 0.1, key='w_rep')
        with col2:
            w_comp = st.slider("Compactness Weight", 0.0, 1.0, 0.5, 0.1, key='w_comp')
        
        if abs(w_rep + w_comp - 1.0) > 0.01:
            st.warning(f"⚠️ Weights sum to {w_rep + w_comp:.1f}, not 1.0. Adjust for proper weighting.")
        
        if st.button("Calculate TDI", key='calc_tdi'):
            with st.spinner("Calculating Total Deviation Index..."):
                gdf = st.session_state.get('geometry_gdf') if has_geometry else None
                name_col = st.session_state.get('geometry_name_column') if has_geometry else None
                
                comparison_df = create_ideal_vs_actual_dataset(actual_year_data, gdf, name_col)
                
                avg_voters_per_mp = comparison_df['registered_electors'].sum() / comparison_df['mps'].sum()
                
                comparison_df['rep_deviation_abs'] = np.abs(comparison_df['rep_deviation_pct'])
                
                if 'polsby_popper' in comparison_df.columns:
                    comparison_df['comp_deviation_pct'] = (1 - comparison_df['polsby_popper']) * 100
                    comparison_df['tdi'] = calculate_total_deviation_index(
                        comparison_df['rep_deviation_abs'],
                        comparison_df['comp_deviation_pct'],
                        w_rep,
                        w_comp
                    )
                    st.session_state['tdi_has_compactness'] = True
                else:
                    st.warning(f"""
                    ⚠️ **No compactness data available.**  
                    
                    TDI is being calculated using **representation deviation only** (weighted at {w_rep*100:.0f}%).  
                    The compactness component is set to 0.
                    
                    To enable full TDI analysis with both representation and compactness:
                    1. Go to the **Compactness Analysis** tab
                    2. Upload a GeoJSON file with constituency boundaries
                    3. Return to this tab and recalculate TDI
                    """)
                    comparison_df['comp_deviation_pct'] = 0
                    comparison_df['tdi'] = comparison_df['rep_deviation_abs'] * w_rep
                    st.session_state['tdi_has_compactness'] = False
                
                st.session_state['tdi_df'] = comparison_df
                st.session_state['tdi_year'] = year_for_tdi
                st.success(f"✅ Calculated TDI for {year_for_tdi}")
        
        if 'tdi_df' in st.session_state:
            tdi_df = st.session_state['tdi_df']
            year = st.session_state.get('tdi_year', year_for_tdi)
            has_compactness = st.session_state.get('tdi_has_compactness', False)
            
            st.subheader("📊 TDI Summary Statistics")
            
            if not has_compactness:
                st.info("ℹ️ **Note:** This TDI analysis includes representation deviation only (no compactness data).")
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Mean TDI", f"{tdi_df['tdi'].mean():.2f}%")
            col2.metric("Median TDI", f"{tdi_df['tdi'].median():.2f}%")
            col3.metric("Min TDI (Best)", f"{tdi_df['tdi'].min():.2f}%")
            col4.metric("Max TDI (Worst)", f"{tdi_df['tdi'].max():.2f}%")
            
            if GEOSPATIAL_AVAILABLE and has_geometry and 'geometry' in tdi_df.columns:
                st.subheader("🗺️ TDI Heatmap")
                st.markdown("**Green = Low TDI (Closer to Ideal), Red = High TDI (Further from Ideal)**")
                
                try:
                    map_obj = create_tdi_map(tdi_df, 'constituency')
                    if map_obj:
                        st_folium(map_obj, width=1200, height=600)
                except Exception as e:
                    st.warning(f"Unable to display map: {e}")
            
            st.subheader("🏆 Best and Worst Performers")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**🟢 Top 10 Best (Lowest TDI)**")
                best_cols = ['constituency', 'rep_deviation_abs', 'comp_deviation_pct', 'tdi', 'actual_voters_per_mp']
                if 'polsby_popper' in tdi_df.columns:
                    best_cols.append('polsby_popper')
                
                best_df = tdi_df.nsmallest(10, 'tdi')[best_cols].copy()
                best_col_names = ['Constituency', 'Rep Dev %', 'Comp Dev %', 'TDI %', 'Voters/MP']
                if 'polsby_popper' in tdi_df.columns:
                    best_col_names.append('Compactness')
                best_df.columns = best_col_names
                st.dataframe(best_df.style.background_gradient(cmap='RdYlGn_r', subset=['TDI %']), use_container_width=True)
            
            with col2:
                st.markdown("**🔴 Top 10 Worst (Highest TDI)**")
                worst_cols = ['constituency', 'rep_deviation_abs', 'comp_deviation_pct', 'tdi', 'actual_voters_per_mp']
                if 'polsby_popper' in tdi_df.columns:
                    worst_cols.append('polsby_popper')
                
                worst_df = tdi_df.nlargest(10, 'tdi')[worst_cols].copy()
                worst_col_names = ['Constituency', 'Rep Dev %', 'Comp Dev %', 'TDI %', 'Voters/MP']
                if 'polsby_popper' in tdi_df.columns:
                    worst_col_names.append('Compactness')
                worst_df.columns = worst_col_names
                st.dataframe(worst_df.style.background_gradient(cmap='RdYlGn_r', subset=['TDI %']), use_container_width=True)
            
            st.subheader("📈 TDI Distribution")
            
            fig = px.histogram(
                tdi_df,
                x='tdi',
                nbins=30,
                title=f'Distribution of Total Deviation Index ({year})',
                labels={'tdi': 'TDI (%)'},
                color_discrete_sequence=['#636EFA']
            )
            fig.add_vline(x=tdi_df['tdi'].mean(), line_dash="dash", line_color="red",
                         annotation_text="Mean TDI", annotation_position="top right")
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("📊 Scatter Plot: Representation vs Compactness Deviation")
            
            if 'polsby_popper' in tdi_df.columns:
                valid_data = tdi_df[
                    tdi_df['polsby_popper'].notna() & 
                    tdi_df['rep_deviation_pct'].notna()
                ].copy()
                
                if len(valid_data) > 0:
                    fig = px.scatter(
                        valid_data,
                        x='rep_deviation_pct',
                        y='comp_deviation_pct',
                        size='tdi',
                        color='tdi',
                        hover_data=['constituency'],
                        title='Representation Deviation vs Compactness Deviation',
                        labels={
                            'rep_deviation_pct': 'Representation Deviation (%)',
                            'comp_deviation_pct': 'Compactness Deviation (%)',
                            'tdi': 'TDI (%)'
                        },
                        color_continuous_scale='RdYlGn_r'
                    )
                    fig.add_hline(y=valid_data['comp_deviation_pct'].mean(), line_dash="dash", line_color="gray",
                                 annotation_text="Avg Comp Dev")
                    fig.add_vline(x=0, line_dash="dash", line_color="gray")
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("""
                    **Quadrant Interpretation:**
                    - **Bottom Left:** Low deviation on both (ideal)
                    - **Top Left:** Good representation, poor compactness
                    - **Bottom Right:** Good compactness, poor representation
                    - **Top Right:** High deviation on both (problematic)
                    """)
            
            st.subheader("📋 Full TDI Rankings")
            
            full_tdi = tdi_df[['constituency', 'registered_electors', 'mps', 'actual_voters_per_mp', 
                              'rep_deviation_pct', 'rep_deviation_abs', 'comp_deviation_pct', 'tdi']].copy()
            
            if 'polsby_popper' in tdi_df.columns:
                full_tdi['polsby_popper'] = tdi_df['polsby_popper']
            
            full_tdi = full_tdi.sort_values('tdi', ascending=False)
            full_tdi.columns = ['Constituency', 'Electors', 'MPs', 'Voters/MP', 
                               'Rep Dev %', 'Rep Dev (Abs)', 'Comp Dev %', 'TDI %'] + (
                               ['Polsby-Popper'] if 'polsby_popper' in tdi_df.columns else []
                              )
            
            st.dataframe(
                full_tdi.style.background_gradient(cmap='RdYlGn_r', subset=['TDI %']),
                use_container_width=True
            )

with tabs[5]:
    st.header("📊 Multi-Year Comparative Analysis")
    
    st.markdown("""
    Compare electoral metrics across multiple years to identify trends and changes in representation and compactness.
    """)
    
    if 'main_df' not in st.session_state:
        st.warning("⚠️ Please upload or load electoral data first.")
    else:
        df = st.session_state['main_df'].copy()
        
        available_years = sorted(df['year'].unique())
        
        col1, col2 = st.columns(2)
        with col1:
            selected_years = st.multiselect(
                "Select years to compare (2-5 recommended):",
                options=available_years,
                default=available_years[-3:] if len(available_years) >= 3 else available_years,
                key='comparison_years'
            )
        
        with col2:
            metric_to_compare = st.selectbox(
                "Primary metric to compare:",
                ["Voters per MP", "Representation Deviation", "TDI (if available)", "Number of Constituencies"],
                key='comparison_metric'
            )
        
        if len(selected_years) >= 2:
            st.subheader(f"📈 {metric_to_compare} Across Years")
            
            comparison_data = []
            for year in selected_years:
                year_data = df[df['year'] == year].copy()
                year_data['voters_per_mp'] = year_data.apply(
                    lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']),
                    axis=1
                )
                
                avg_voters_per_mp = year_data['registered_electors'].sum() / year_data['mps'].sum()
                cv = calculate_coefficient_of_variation(year_data['voters_per_mp'].dropna())
                gini = calculate_gini_coefficient(year_data['voters_per_mp'].dropna())
                
                comparison_data.append({
                    'Year': year,
                    'Constituencies': len(year_data),
                    'Total MPs': int(year_data['mps'].sum()),
                    'Avg Voters/MP': avg_voters_per_mp,
                    'CV': cv,
                    'Gini': gini,
                    'SMCs': len(year_data[year_data['constituency_type'] == 'SMC']),
                    'GRCs': len(year_data[year_data['constituency_type'] == 'GRC'])
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            
            st.dataframe(comparison_df.style.format({
                'Avg Voters/MP': '{:.0f}',
                'CV': '{:.2f}',
                'Gini': '{:.3f}'
            }), use_container_width=True)
            
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Average Voters per MP', 'Coefficient of Variation', 
                               'Gini Coefficient', 'SMC vs GRC Split'),
                specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
                       [{'type': 'scatter'}, {'type': 'bar'}]]
            )
            
            fig.add_trace(
                go.Scatter(x=comparison_df['Year'], y=comparison_df['Avg Voters/MP'], 
                          mode='lines+markers', name='Avg Voters/MP', line=dict(width=3)),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=comparison_df['Year'], y=comparison_df['CV'], 
                          mode='lines+markers', name='CV', line=dict(width=3, color='orange')),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Scatter(x=comparison_df['Year'], y=comparison_df['Gini'], 
                          mode='lines+markers', name='Gini', line=dict(width=3, color='red')),
                row=2, col=1
            )
            
            fig.add_trace(
                go.Bar(x=comparison_df['Year'], y=comparison_df['SMCs'], name='SMCs'),
                row=2, col=2
            )
            fig.add_trace(
                go.Bar(x=comparison_df['Year'], y=comparison_df['GRCs'], name='GRCs'),
                row=2, col=2
            )
            
            fig.update_layout(height=800, showlegend=True, title_text="Multi-Year Electoral Metrics Comparison")
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("📊 Distribution Changes Over Time")
            
            fig_violin = go.Figure()
            for year in selected_years:
                year_data = df[df['year'] == year].copy()
                year_data['voters_per_mp'] = year_data.apply(
                    lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']),
                    axis=1
                )
                
                fig_violin.add_trace(go.Violin(
                    y=year_data['voters_per_mp'],
                    name=str(year),
                    box_visible=True,
                    meanline_visible=True
                ))
            
            fig_violin.update_layout(
                title="Voters per MP Distribution by Year",
                yaxis_title="Voters per MP",
                height=500
            )
            st.plotly_chart(fig_violin, use_container_width=True)
            
            st.subheader("📈 Trend Forecasting & Statistical Analysis")
            
            st.markdown("""
            Analyze historical trends and forecast future electoral metrics using linear regression.
            """)
            
            if len(selected_years) >= 3:
                from sklearn.linear_model import LinearRegression
                
                forecast_metric = st.selectbox(
                    "Select metric to forecast:",
                    ["Avg Voters/MP", "CV", "Gini Coefficient", "Total MPs"],
                    key='forecast_metric'
                )
                
                future_years = st.slider(
                    "Years to forecast:",
                    min_value=1,
                    max_value=20,
                    value=5,
                    key='forecast_years'
                )
                
                metric_map = {
                    "Avg Voters/MP": 'Avg Voters/MP',
                    "CV": 'CV',
                    "Gini Coefficient": 'Gini',
                    "Total MPs": 'Total MPs'
                }
                
                metric_col = metric_map[forecast_metric]
                
                X = comparison_df[['Year']].values
                y = comparison_df[metric_col].values
                
                model = LinearRegression()
                model.fit(X, y)
                
                r_squared = model.score(X, y)
                
                future_years_array = np.arange(
                    comparison_df['Year'].max() + 1,
                    comparison_df['Year'].max() + future_years + 1
                ).reshape(-1, 1)
                
                forecast_values = model.predict(future_years_array)
                
                all_years = np.concatenate([X, future_years_array])
                all_values = np.concatenate([y, forecast_values])
                
                fig_forecast = go.Figure()
                
                fig_forecast.add_trace(go.Scatter(
                    x=comparison_df['Year'],
                    y=comparison_df[metric_col],
                    mode='markers+lines',
                    name='Historical Data',
                    marker=dict(size=10, color='blue'),
                    line=dict(width=3, color='blue')
                ))
                
                fig_forecast.add_trace(go.Scatter(
                    x=future_years_array.flatten(),
                    y=forecast_values,
                    mode='markers+lines',
                    name='Forecast',
                    marker=dict(size=10, color='red', symbol='diamond'),
                    line=dict(width=2, color='red', dash='dash')
                ))
                
                fig_forecast.add_trace(go.Scatter(
                    x=all_years.flatten(),
                    y=model.predict(all_years),
                    mode='lines',
                    name='Trend Line',
                    line=dict(width=2, color='green', dash='dot')
                ))
                
                fig_forecast.update_layout(
                    title=f"{forecast_metric} - Historical Trend & Forecast",
                    xaxis_title="Year",
                    yaxis_title=forecast_metric,
                    height=500,
                    hovermode='x unified'
                )
                
                st.plotly_chart(fig_forecast, use_container_width=True)
                
                col1, col2, col3 = st.columns(3)
                col1.metric("R² Score", f"{r_squared:.4f}")
                col2.metric("Trend Slope", f"{model.coef_[0]:.2f} per year")
                col3.metric(f"Forecast for {int(future_years_array[-1][0])}", 
                           f"{forecast_values[-1]:.2f}")
                
                with st.expander("📊 Forecast Details"):
                    forecast_df = pd.DataFrame({
                        'Year': future_years_array.flatten(),
                        'Forecasted Value': forecast_values
                    })
                    st.dataframe(forecast_df, use_container_width=True)
                    
                    st.markdown(f"""
                    **Model Statistics:**
                    - **R² Score**: {r_squared:.4f} (closer to 1 = better fit)
                    - **Trend**: {"Increasing" if model.coef_[0] > 0 else "Decreasing"} by {abs(model.coef_[0]):.2f} units per year
                    - **Intercept**: {model.intercept_:.2f}
                    
                    **Note:** These are simple linear projections and should be used for exploratory analysis only.
                    Electoral systems are complex and influenced by many policy decisions.
                    """)
            else:
                st.info("Please select at least 3 years to enable trend forecasting")
        else:
            st.info("Please select at least 2 years for comparison")

with tabs[6]:
    st.header("🎯 Clustering Analysis")
    
    st.markdown("""
    Use K-means clustering to group constituencies based on electoral metrics like representation ratios, 
    population size, and compactness scores. This helps identify patterns and similar constituencies.
    """)
    
    if 'main_df' not in st.session_state:
        st.warning("⚠️ Please upload or load electoral data first.")
    else:
        df = st.session_state['main_df'].copy()
        
        available_years = sorted(df['year'].unique())
        
        col1, col2 = st.columns(2)
        
        with col1:
            cluster_year = st.selectbox(
                "Select year for clustering analysis:",
                options=available_years,
                index=len(available_years)-1,
                key='cluster_year'
            )
        
        with col2:
            n_clusters = st.slider(
                "Number of clusters:",
                min_value=2,
                max_value=8,
                value=3,
                key='n_clusters'
            )
        
        year_df = df[df['year'] == cluster_year].copy()
        year_df['voters_per_mp'] = year_df.apply(
            lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']),
            axis=1
        )
        
        st.subheader("🔧 Feature Selection")
        
        available_features = {
            'Registered Electors': 'registered_electors',
            'Number of MPs': 'mps',
            'Voters per MP': 'voters_per_mp'
        }
        
        if 'polsby_popper' in year_df.columns and year_df['polsby_popper'].notna().any():
            available_features['Polsby-Popper Score'] = 'polsby_popper'
        
        selected_features = st.multiselect(
            "Select features for clustering:",
            options=list(available_features.keys()),
            default=['Registered Electors', 'Voters per MP'],
            key='cluster_features'
        )
        
        if len(selected_features) >= 2:
            feature_cols = [available_features[f] for f in selected_features]
            
            cluster_df = year_df[['constituency'] + feature_cols].dropna()
            
            if len(cluster_df) < n_clusters:
                st.error(f"Not enough constituencies ({len(cluster_df)}) for {n_clusters} clusters. Please reduce the number of clusters.")
            else:
                X = cluster_df[feature_cols].values
                
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                cluster_df['cluster'] = kmeans.fit_predict(X_scaled)
                
                st.subheader("📊 Clustering Results")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Constituencies", len(cluster_df))
                col2.metric("Number of Clusters", n_clusters)
                col3.metric("Features Used", len(selected_features))
                
                st.markdown("---")
                
                st.subheader("📈 Cluster Visualization")
                
                if len(selected_features) >= 2:
                    x_feat = available_features[selected_features[0]]
                    y_feat = available_features[selected_features[1]]
                    
                    fig = px.scatter(
                        cluster_df,
                        x=x_feat,
                        y=y_feat,
                        color='cluster',
                        hover_data=['constituency'] + feature_cols,
                        title=f"Constituency Clusters: {selected_features[0]} vs {selected_features[1]}",
                        labels={x_feat: selected_features[0], y_feat: selected_features[1]},
                        color_continuous_scale='Viridis'
                    )
                    
                    centroids_scaled = kmeans.cluster_centers_
                    centroids = scaler.inverse_transform(centroids_scaled)
                    
                    fig.add_trace(go.Scatter(
                        x=centroids[:, 0],
                        y=centroids[:, 1],
                        mode='markers',
                        marker=dict(
                            size=15,
                            color='red',
                            symbol='x',
                            line=dict(width=2, color='white')
                        ),
                        name='Cluster Centers',
                        showlegend=True
                    ))
                    
                    fig.update_layout(height=600)
                    st.plotly_chart(fig, use_container_width=True)
                
                if len(selected_features) >= 3:
                    st.subheader("🔷 3D Cluster Visualization")
                    
                    x_feat = available_features[selected_features[0]]
                    y_feat = available_features[selected_features[1]]
                    z_feat = available_features[selected_features[2]]
                    
                    fig_3d = px.scatter_3d(
                        cluster_df,
                        x=x_feat,
                        y=y_feat,
                        z=z_feat,
                        color='cluster',
                        hover_data=['constituency'] + feature_cols,
                        title=f"3D Cluster Visualization",
                        labels={
                            x_feat: selected_features[0],
                            y_feat: selected_features[1],
                            z_feat: selected_features[2]
                        },
                        color_continuous_scale='Viridis'
                    )
                    fig_3d.update_layout(height=700)
                    st.plotly_chart(fig_3d, use_container_width=True)
                
                st.subheader("📋 Cluster Summary Statistics")
                
                cluster_summary = cluster_df.groupby('cluster')[feature_cols].agg(['mean', 'std', 'min', 'max'])
                
                for cluster_id in range(n_clusters):
                    with st.expander(f"📌 Cluster {cluster_id} ({len(cluster_df[cluster_df['cluster'] == cluster_id])} constituencies)"):
                        cluster_members = cluster_df[cluster_df['cluster'] == cluster_id]
                        
                        st.write("**Constituencies in this cluster:**")
                        st.write(", ".join(cluster_members['constituency'].tolist()))
                        
                        st.write("**Cluster Statistics:**")
                        stats_df = cluster_summary.loc[cluster_id].reset_index()
                        stats_df.columns = ['Feature', 'Metric', 'Value']
                        st.dataframe(
                            stats_df.pivot(index='Feature', columns='Metric', values='Value'),
                            use_container_width=True
                        )
                
                st.subheader("📊 Cluster Characteristics")
                
                fig_box = go.Figure()
                for feat_name, feat_col in zip(selected_features, feature_cols):
                    for cluster_id in range(n_clusters):
                        cluster_data = cluster_df[cluster_df['cluster'] == cluster_id][feat_col]
                        fig_box.add_trace(go.Box(
                            y=cluster_data,
                            name=f"Cluster {cluster_id}",
                            legendgroup=f"cluster_{cluster_id}",
                            marker_color=px.colors.qualitative.Plotly[cluster_id % len(px.colors.qualitative.Plotly)]
                        ))
                
                fig_box.update_layout(
                    title="Distribution of Features by Cluster",
                    yaxis_title="Value",
                    height=500,
                    showlegend=True
                )
                st.plotly_chart(fig_box, use_container_width=True)
                
                st.subheader("📥 Export Clustering Results")
                
                csv_data = cluster_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Clustering Results (CSV)",
                    data=csv_data,
                    file_name=f"clustering_results_{cluster_year}_{n_clusters}clusters.csv",
                    mime="text/csv"
                )
        else:
            st.info("Please select at least 2 features for clustering analysis.")

with tabs[7]:
    st.header("🔍 Constituency Drill-Down Analysis")
    
    st.markdown("Examine detailed historical trends and metrics for specific constituencies.")
    
    if 'main_df' not in st.session_state:
        st.warning("⚠️ Please upload or load electoral data first.")
    else:
        df = st.session_state['main_df'].copy()
        
        all_constituencies = sorted(df['constituency'].unique())
        
        selected_constituency = st.selectbox(
            "Select a constituency to analyze:",
            options=all_constituencies,
            key='drill_down_constituency'
        )
        
        if selected_constituency:
            const_data = df[df['constituency'] == selected_constituency].sort_values('year')
            
            const_data['voters_per_mp'] = const_data.apply(
                lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']),
                axis=1
            )
            
            st.subheader(f"📋 {selected_constituency} - Historical Overview")
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Years Active", len(const_data))
            col2.metric("Current Type", const_data.iloc[-1]['constituency_type'] if len(const_data) > 0 else 'N/A')
            col3.metric("Current MPs", int(const_data.iloc[-1]['mps']) if len(const_data) > 0 else 0)
            col4.metric("Latest Voters/MP", f"{const_data.iloc[-1]['voters_per_mp']:.0f}" if len(const_data) > 0 else 'N/A')
            
            st.subheader("📈 Historical Trends")
            
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Registered Electors', 'Number of MPs', 'Voters per MP', 'Constituency Type'),
                specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
                       [{'type': 'scatter'}, {'type': 'scatter'}]]
            )
            
            fig.add_trace(
                go.Scatter(x=const_data['year'], y=const_data['registered_electors'],
                          mode='lines+markers', name='Electors', line=dict(width=3)),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=const_data['year'], y=const_data['mps'],
                          mode='lines+markers', name='MPs', line=dict(width=3, color='orange')),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Scatter(x=const_data['year'], y=const_data['voters_per_mp'],
                          mode='lines+markers', name='Voters/MP', line=dict(width=3, color='green')),
                row=2, col=1
            )
            
            type_values = const_data['constituency_type'].map({'SMC': 1, 'GRC': 2, 'na': 0})
            fig.add_trace(
                go.Scatter(x=const_data['year'], y=type_values,
                          mode='markers', name='Type', marker=dict(size=12)),
                row=2, col=2
            )
            
            fig.update_layout(height=700, showlegend=True, title_text=f"Historical Trends: {selected_constituency}")
            fig.update_yaxes(title_text="Count", row=1, col=1)
            fig.update_yaxes(title_text="MPs", row=1, col=2)
            fig.update_yaxes(title_text="Voters/MP", row=2, col=1)
            fig.update_yaxes(title_text="Type (0=na, 1=SMC, 2=GRC)", row=2, col=2)
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("📋 Detailed Data Table")
            display_const = const_data[['year', 'registered_electors', 'mps', 'constituency_type', 'voters_per_mp']].copy()
            display_const.columns = ['Year', 'Registered Electors', 'MPs', 'Type', 'Voters/MP']
            st.dataframe(display_const, use_container_width=True)

with tabs[8]:
    st.header("🧪 Scenario Modeling")
    
    st.markdown("""
    Create hypothetical scenarios by modifying constituency boundaries and MP allocations to see their impact on representation metrics.
    """)
    
    if 'main_df' not in st.session_state:
        st.warning("⚠️ Please upload or load electoral data first.")
    else:
        df = st.session_state['main_df'].copy()
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            scenario_name = st.text_input("Scenario Name:", "Custom Scenario 1", key='scenario_name')
            base_year = st.selectbox(
                "Base Year:",
                options=sorted(df['year'].unique()),
                index=len(df['year'].unique())-1,
                key='scenario_base_year'
            )
        
        with col2:
            scenario_description = st.text_area(
                "Description:",
                "Describe the changes you're testing...",
                key='scenario_description'
            )
        
        st.subheader("🔧 Modify Constituencies")
        
        base_data = df[df['year'] == base_year].copy()
        base_data['voters_per_mp'] = base_data.apply(
            lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']),
            axis=1
        )
        
        if 'scenario_data' not in st.session_state:
            st.session_state['scenario_data'] = base_data.copy()
        
        st.markdown("**Edit constituency data below:**")
        
        edited_df = st.data_editor(
            st.session_state['scenario_data'][['constituency', 'registered_electors', 'mps', 'constituency_type']],
            use_container_width=True,
            num_rows="dynamic",
            key='scenario_editor'
        )
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("💾 Save Scenario", key='save_scenario'):
                if not DATABASE_AVAILABLE:
                    st.error("❌ Database is not available. Cannot save scenarios.")
                elif not st.session_state['logged_in']:
                    st.warning("⚠️ Please login to save scenarios")
                else:
                    try:
                        import json
                        
                        edited_df['voters_per_mp'] = edited_df.apply(
                            lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']),
                            axis=1
                        )
                        
                        avg_voters_per_mp = edited_df['registered_electors'].sum() / edited_df['mps'].sum()
                        cv = calculate_coefficient_of_variation(edited_df['voters_per_mp'].dropna())
                        gini = calculate_gini_coefficient(edited_df['voters_per_mp'].dropna())
                        
                        tdi_results = {
                            'avg_voters_per_mp': float(avg_voters_per_mp),
                            'cv': float(cv),
                            'gini': float(gini),
                            'total_constituencies': len(edited_df),
                            'total_mps': int(edited_df['mps'].sum())
                        }
                        
                        db = get_db_session()
                        scenario = ScenarioModel(
                            user_id=st.session_state['user_id'],
                            scenario_name=str(scenario_name),
                            base_year=int(base_year),
                            description=str(scenario_description),
                            modified_data=json.loads(edited_df.to_json(orient='records')),
                            tdi_results=tdi_results
                        )
                        db.add(scenario)
                        db.commit()
                        db.close()
                        
                        st.success(f"✅ Scenario '{scenario_name}' saved successfully!")
                    except Exception as e:
                        st.error(f"Error saving scenario: {e}")
        
        with col2:
            if st.button("🔄 Reset to Base Year", key='reset_scenario'):
                st.session_state['scenario_data'] = base_data.copy()
                st.rerun()
        
        with col3:
            if st.button("📊 Calculate Impact", key='calc_scenario'):
                edited_df['voters_per_mp'] = edited_df.apply(
                    lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']),
                    axis=1
                )
                
                st.session_state['scenario_data'] = edited_df
                st.session_state['scenario_calculated'] = True
        
        if st.session_state.get('scenario_calculated', False):
            st.subheader("📊 Scenario Results vs Base Year")
            
            edited_df['voters_per_mp'] = edited_df.apply(
                lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']),
                axis=1
            )
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Base Year Metrics:**")
                base_avg = base_data['registered_electors'].sum() / base_data['mps'].sum()
                base_cv = calculate_coefficient_of_variation(base_data['voters_per_mp'].dropna())
                base_gini = calculate_gini_coefficient(base_data['voters_per_mp'].dropna())
                
                st.metric("Avg Voters/MP", f"{base_avg:.0f}")
                st.metric("CV", f"{base_cv:.2f}%")
                st.metric("Gini Coefficient", f"{base_gini:.3f}")
            
            with col2:
                st.markdown("**Scenario Metrics:**")
                scenario_avg = edited_df['registered_electors'].sum() / edited_df['mps'].sum()
                scenario_cv = calculate_coefficient_of_variation(edited_df['voters_per_mp'].dropna())
                scenario_gini = calculate_gini_coefficient(edited_df['voters_per_mp'].dropna())
                
                st.metric("Avg Voters/MP", f"{scenario_avg:.0f}", 
                         delta=f"{scenario_avg - base_avg:.0f}")
                st.metric("CV", f"{scenario_cv:.2f}%", 
                         delta=f"{scenario_cv - base_cv:.2f}%")
                st.metric("Gini Coefficient", f"{scenario_gini:.3f}", 
                         delta=f"{scenario_gini - base_gini:.3f}")
            
            st.subheader("📈 Distribution Comparison")
            
            fig = go.Figure()
            fig.add_trace(go.Box(y=base_data['voters_per_mp'], name='Base Year', marker_color='lightblue'))
            fig.add_trace(go.Box(y=edited_df['voters_per_mp'], name='Scenario', marker_color='lightcoral'))
            fig.update_layout(
                title="Voters per MP Distribution: Base vs Scenario",
                yaxis_title="Voters per MP",
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("📁 Saved Scenarios")
        
        if not DATABASE_AVAILABLE:
            st.info("💡 Database is not available. Scenario persistence is disabled.")
        elif not st.session_state['logged_in']:
            st.info("💡 Login to see your saved scenarios")
        else:
            try:
                db = get_db_session()
                scenarios = db.query(ScenarioModel).filter(
                    ScenarioModel.user_id == st.session_state['user_id']
                ).order_by(ScenarioModel.created_at.desc()).all()
                db.close()
                
                if scenarios:
                    st.markdown(f"**Your Saved Scenarios ({len(scenarios)}):**")
                    for scenario in scenarios:
                        with st.expander(f"📋 {scenario.scenario_name} (Base: {scenario.base_year})"):
                            st.write(f"**Created:** {scenario.created_at.strftime('%Y-%m-%d %H:%M')}")
                            st.write(f"**Description:** {scenario.description}")
                            
                            if scenario.tdi_results:
                                st.write("**Results:**")
                                col1, col2, col3 = st.columns(3)
                                col1.metric("Avg Voters/MP", f"{scenario.tdi_results.get('avg_voters_per_mp', 0):.0f}")
                                col2.metric("CV", f"{scenario.tdi_results.get('cv', 0):.2f}%")
                                col3.metric("Gini", f"{scenario.tdi_results.get('gini', 0):.3f}")
                else:
                    st.info("No saved scenarios yet. Create and save a scenario above.")
            except Exception as e:
                st.error(f"Error loading scenarios: {e}")

with tabs[9]:
    st.header("Download & Reports")
    
    st.markdown("Download your analysis results for further processing or reporting.")
    
    st.subheader("📄 Generate PDF Report")
    
    if st.button("📄 Generate Comprehensive PDF Report"):
        if 'main_df' in st.session_state:
            try:
                from reportlab.lib.pagesizes import letter, A4
                from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
                from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                from reportlab.lib.units import inch
                from reportlab.lib import colors
                from datetime import datetime
                import tempfile
                
                buffer = io.BytesIO()
                doc = SimpleDocTemplate(buffer, pagesize=A4)
                elements = []
                styles = getSampleStyleSheet()
                
                title_style = ParagraphStyle(
                    'CustomTitle',
                    parent=styles['Heading1'],
                    fontSize=24,
                    textColor=colors.HexColor('#1f77b4'),
                    spaceAfter=30,
                )
                
                elements.append(Paragraph("Singapore Electoral Boundaries Analysis", title_style))
                elements.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles['Normal']))
                elements.append(Spacer(1, 0.3*inch))
                
                df = st.session_state['main_df'].copy()
                df['voters_per_mp'] = df.apply(
                    lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']),
                    axis=1
                )
                
                elements.append(Paragraph("Executive Summary", styles['Heading2']))
                summary_data = [
                    ['Metric', 'Value'],
                    ['Years Covered', f"{df['year'].min()} - {df['year'].max()}"],
                    ['Total Constituencies', str(df['constituency'].nunique())],
                    ['Latest Year', str(df['year'].max())],
                    ['Latest Total MPs', str(int(df[df['year'] == df['year'].max()]['mps'].sum()))]
                ]
                
                summary_table = Table(summary_data, colWidths=[3*inch, 3*inch])
                summary_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 14),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                elements.append(summary_table)
                elements.append(Spacer(1, 0.3*inch))
                
                if 'tdi_df' in st.session_state:
                    elements.append(PageBreak())
                    elements.append(Paragraph("Total Deviation Index (TDI) Analysis", styles['Heading2']))
                    
                    tdi_df = st.session_state['tdi_df'].copy()
                    
                    elements.append(Paragraph(f"Mean TDI: {tdi_df['tdi'].mean():.2f}%", styles['Normal']))
                    elements.append(Paragraph(f"Median TDI: {tdi_df['tdi'].median():.2f}%", styles['Normal']))
                    elements.append(Spacer(1, 0.2*inch))
                    
                    elements.append(Paragraph("Top 10 Best Performers (Lowest TDI)", styles['Heading3']))
                    best_performers = tdi_df.nsmallest(10, 'tdi')[['constituency', 'tdi', 'rep_deviation_pct']].values.tolist()
                    best_data = [['Constituency', 'TDI %', 'Rep Dev %']] + [[str(x) for x in row] for row in best_performers]
                    
                    best_table = Table(best_data, colWidths=[2.5*inch, 1.5*inch, 1.5*inch])
                    best_table.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.green),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                        ('FONTSIZE', (0, 0), (-1, -1), 10),
                        ('GRID', (0, 0), (-1, -1), 1, colors.black)
                    ]))
                    elements.append(best_table)
                
                doc.build(elements)
                buffer.seek(0)
                
                st.download_button(
                    label="📥 Download PDF Report",
                    data=buffer,
                    file_name=f"electoral_analysis_report_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf"
                )
                st.success("✅ PDF report generated successfully!")
                
            except Exception as e:
                st.error(f"Error generating PDF: {e}")
        else:
            st.warning("Please load electoral data first")
    
    st.markdown("---")
    st.subheader("📊 CSV Downloads")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Electoral Data")
        if 'main_df' in st.session_state:
            df = st.session_state['main_df'].copy()
            df['voters_per_mp'] = df.apply(lambda x: calculate_representation_ratio(x['registered_electors'], x['mps']), axis=1)
            
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Electoral Data (CSV)",
                data=csv,
                file_name="electoral_analysis.csv",
                mime="text/csv"
            )
        else:
            st.info("No electoral data loaded yet")
    
    with col2:
        st.subheader("Compactness Analysis")
        if 'compactness_df' in st.session_state:
            compactness_csv = st.session_state['compactness_df'].to_csv(index=False)
            st.download_button(
                label="📥 Download Compactness Data (CSV)",
                data=compactness_csv,
                file_name="compactness_analysis.csv",
                mime="text/csv"
            )
        else:
            st.info("No compactness analysis performed yet")
    
    with col3:
        st.subheader("TDI Analysis")
        if 'tdi_df' in st.session_state:
            tdi_csv_df = st.session_state['tdi_df'].copy()
            
            if 'geometry' in tdi_csv_df.columns:
                tdi_csv_df = tdi_csv_df.drop(columns=['geometry', 'match_key'], errors='ignore')
            
            tdi_csv = tdi_csv_df.to_csv(index=False)
            st.download_button(
                label="📥 Download TDI Results (CSV)",
                data=tdi_csv,
                file_name="tdi_analysis.csv",
                mime="text/csv"
            )
        else:
            st.info("No TDI analysis performed yet")

st.sidebar.header("👤 User Authentication")

if DATABASE_AVAILABLE and authenticate_user is not None:
    if not st.session_state['logged_in']:
        auth_mode = st.sidebar.radio("Choose action:", ["Login", "Sign Up"], key='auth_mode')
        
        with st.sidebar.form("auth_form"):
            username_input = st.text_input("Username:", key='username_input')
            password_input = st.text_input("Password:", type="password", key='password_input')
            submit_button = st.form_submit_button("Submit")
            
            if submit_button:
                if not username_input or not password_input:
                    st.error("Please enter both username and password")
                elif auth_mode == "Sign Up":
                    try:
                        user = create_user(username_input, password_input)
                        st.session_state['logged_in'] = True
                        st.session_state['user_id'] = user.id
                        st.session_state['username'] = user.username
                        st.success(f"✅ Account created! Welcome, {user.username}!")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
                    except Exception as e:
                        st.error(f"Error creating account: {e}")
                else:
                    user = authenticate_user(username_input, password_input)
                    if user:
                        st.session_state['logged_in'] = True
                        st.session_state['user_id'] = user.id
                        st.session_state['username'] = user.username
                        st.success(f"✅ Welcome back, {user.username}!")
                        st.rerun()
                    else:
                        st.error("❌ Invalid username or password")
    else:
        st.sidebar.success(f"Logged in as: **{st.session_state['username']}**")
        if st.sidebar.button("🚪 Logout", key='logout_button'):
            st.session_state['logged_in'] = False
            st.session_state['user_id'] = None
            st.session_state['username'] = None
            st.success("Logged out successfully")
            st.rerun()
else:
    st.sidebar.info("💡 Login not available (database offline)")

st.sidebar.markdown("---")

st.sidebar.header("💾 Session Management")

with st.sidebar.expander("Save/Load Analysis", expanded=False):
    session_name = st.text_input("Session Name:", key='sidebar_session_name')
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("💾 Save", key='save_session_sidebar'):
            if not DATABASE_AVAILABLE:
                st.error("❌ Database not available")
            elif not st.session_state['logged_in']:
                st.warning("⚠️ Please login to save sessions")
            elif session_name and 'main_df' in st.session_state:
                try:
                    import json
                    
                    analysis_results = {}
                    if 'tdi_df' in st.session_state:
                        tdi_df = st.session_state['tdi_df'].copy()
                        if 'geometry' in tdi_df.columns:
                            tdi_df = tdi_df.drop(columns=['geometry', 'match_key'], errors='ignore')
                        analysis_results['tdi'] = json.loads(tdi_df.to_json(orient='records'))
                    
                    db = get_db_session()
                    
                    existing = db.query(AnalysisSession).filter(
                        AnalysisSession.session_name == session_name,
                        AnalysisSession.user_id == st.session_state['user_id']
                    ).first()
                    
                    if existing:
                        existing.selected_year = st.session_state.get('tdi_year', None)
                        existing.tdi_weight_rep = st.session_state.get('w_rep', 0.5)
                        existing.tdi_weight_comp = st.session_state.get('w_comp', 0.5)
                        existing.analysis_results = analysis_results
                        existing.updated_at = datetime.now()
                    else:
                        session = AnalysisSession(
                            user_id=st.session_state['user_id'],
                            session_name=session_name,
                            selected_year=st.session_state.get('tdi_year', None),
                            tdi_weight_rep=st.session_state.get('w_rep', 0.5),
                            tdi_weight_comp=st.session_state.get('w_comp', 0.5),
                            analysis_results=analysis_results
                        )
                        db.add(session)
                    
                    db.commit()
                    db.close()
                    st.success(f"✅ Session '{session_name}' saved!")
                except Exception as e:
                    st.error(f"Error saving session: {e}")
            else:
                st.warning("Please enter a session name and load data first")
    
    with col2:
        if st.button("📂 Load", key='load_session_sidebar'):
            if not DATABASE_AVAILABLE:
                st.error("❌ Database not available")
            elif not st.session_state['logged_in']:
                st.warning("⚠️ Please login to load sessions")
            elif session_name:
                try:
                    db = get_db_session()
                    session = db.query(AnalysisSession).filter(
                        AnalysisSession.session_name == session_name,
                        AnalysisSession.user_id == st.session_state['user_id']
                    ).first()
                    db.close()
                    
                    if session:
                        st.session_state['tdi_year'] = session.selected_year
                        st.session_state['w_rep'] = session.tdi_weight_rep
                        st.session_state['w_comp'] = session.tdi_weight_comp
                        st.success(f"✅ Session '{session_name}' loaded!")
                        st.info("Note: Main data needs to be reloaded separately")
                    else:
                        st.warning(f"Session '{session_name}' not found in your sessions")
                except Exception as e:
                    st.error(f"Error loading session: {e}")
            else:
                st.warning("Please enter a session name")
    
    if DATABASE_AVAILABLE and st.session_state['logged_in']:
        try:
            db = get_db_session()
            sessions = db.query(AnalysisSession).filter(
                AnalysisSession.user_id == st.session_state['user_id']
            ).order_by(AnalysisSession.updated_at.desc()).limit(5).all()
            db.close()
            
            if sessions:
                st.markdown("**Your Recent Sessions:**")
                for sess in sessions:
                    st.text(f"• {sess.session_name} ({sess.updated_at.strftime('%Y-%m-%d')})")
        except:
            pass
    elif DATABASE_AVAILABLE:
        st.info("💡 Login to see your saved sessions")
    else:
        st.info("💡 Database not available")

st.sidebar.markdown("---")

st.sidebar.header("About This Tool")
st.sidebar.markdown("""
This application analyzes electoral boundaries using:
- **Representation Ratios**: Voters per MP
- **Inequality Metrics**: CV, Gini, REI
- **Compactness Analysis**: Polsby-Popper scores
- **Total Deviation Index (TDI)**: Combined metric for fairness assessment

Upload your data to get started!
""")

st.sidebar.markdown("---")
st.sidebar.markdown("📊 **Built with Streamlit**")
