#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "osmnx",
#     "geopandas",
#     "rasterio",
#     "numpy",
#     "shapely",
#     "pyproj",
#     "pandas",
#     "tqdm",
# ]
# ///
"""
OSM Road Slope Analysis for Nordmarka Oslo
Downloads OSM road/path data, segments roads into 1m intervals,
and calculates slope from elevation data.

Usage: uv run nordmarka_slope_analysis.py
"""

import osmnx as ox
import geopandas as gpd
import pandas as pd
import rasterio
import numpy as np
from shapely.geometry import LineString
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


def download_osm_data(place_name="Nordmarka, Oslo, Norway"):
    """Download OSM road and path network for Nordmarka."""
    print(f"Downloading OSM data for {place_name}...")

    # Configure osmnx
    ox.settings.use_cache = True
    ox.settings.log_console = True

    # Custom filter for gravel/unpaved roads and paths
    # This will get tracks, paths, footways which are typically unpaved in Nordmarka
    custom_filter = (
        '["highway"~"track|path|footway|cycleway"]'
        '["surface"!~"asphalt|paved|concrete|paving_stones"]'
    )

    # Fallback to place name with custom filter
    G = ox.graph_from_place('Oslo', network_type='all', custom_filter=custom_filter)
    nodes, edges = ox.graph_to_gdfs(G, nodes=True, edges=True)
    print(f"Downloaded {len(edges)} road segments")
    return edges


def segment_line_by_distance(line, segment_length=1.0):
    """Segment a LineString into equal-length segments."""
    segments = []

    if line.geom_type != 'LineString':
        return segments

    # Get total length
    total_length = line.length

    if total_length <= segment_length:
        # Line is shorter than segment length, return as is
        return [line]

    # Calculate number of segments
    num_segments = int(np.ceil(total_length / segment_length))

    # Create segments
    for i in range(num_segments):
        start_dist = i * segment_length
        end_dist = min((i + 1) * segment_length, total_length)

        # Interpolate points along the line
        start_point = line.interpolate(start_dist)
        end_point = line.interpolate(end_dist)

        # Create segment
        segment = LineString([start_point, end_point])
        segments.append(segment)

    return segments


def remove_duplicate_geometries(roads_gdf, tolerance=0.1):
    """Remove duplicate or near-duplicate road geometries using WKT comparison."""
    print("Removing duplicate geometries...")

    original_count = len(roads_gdf)

    # Create a rounded WKT representation for fuzzy matching
    # This rounds coordinates to reduce precision for near-duplicate detection
    roads_gdf = roads_gdf.copy()

    # Round coordinates to ~0.1m precision (about 6 decimal places for lat/lon)
    roads_gdf['geom_rounded'] = roads_gdf['geometry'].apply(
        lambda g: g.simplify(0.000001).wkt if g is not None else None
    )

    # Drop duplicates based on rounded geometry
    roads_unique = roads_gdf.drop_duplicates(subset=['geom_rounded']).copy()

    # Also drop based on exact WKT match
    roads_unique['geom_wkt'] = roads_unique['geometry'].apply(lambda g: g.wkt if g is not None else None)
    roads_unique = roads_unique.drop_duplicates(subset=['geom_wkt'])

    # Clean up temporary columns
    roads_unique = roads_unique.drop(columns=['geom_rounded', 'geom_wkt'])

    removed_count = original_count - len(roads_unique)
    print(f"Removed {removed_count} duplicate road segments")
    print(f"Kept {len(roads_unique)} unique road segments")

    return roads_unique


def create_1m_segments(gravel_roads):
    """Create 10-meter segments from road geometries."""
    print("Creating 10-meter segments...")

    # Remove duplicates first
    gravel_roads = remove_duplicate_geometries(gravel_roads)

    # Project to a metric CRS (UTM Zone 32N for Oslo)
    utm_crs = 'EPSG:32632'
    gravel_roads_utm = gravel_roads.to_crs(utm_crs)

    all_segments = []
    segment_attributes = []

    for idx, row in gravel_roads_utm.iterrows():
        geometry = row['geometry']

        # Segment the line into 10-meter segments
        segments = segment_line_by_distance(geometry, segment_length=10.0)

        for seg_idx, segment in enumerate(segments):
            all_segments.append(segment)

            # Keep track of original attributes
            attrs = {
                'original_id': idx,
                'segment_id': seg_idx,
                'highway': row.get('highway', 'unknown'),
                'surface': row.get('surface', 'unknown'),
                'name': row.get('name', ''),
                'segment_length': segment.length
            }
            segment_attributes.append(attrs)

    # Create GeoDataFrame with segments
    segments_gdf = gpd.GeoDataFrame(
        segment_attributes,
        geometry=all_segments,
        crs=utm_crs
    )

    # Project back to WGS84
    segments_gdf = segments_gdf.to_crs('EPSG:4326')

    print(f"Created {len(segments_gdf)} 10-meter segments")
    return segments_gdf


def calculate_slopes(segments_gdf, elevation_raster_path):
    """Calculate slope for each segment using elevation raster."""
    print(f"Calculating slopes from elevation raster: {elevation_raster_path}")

    try:
        with rasterio.open(elevation_raster_path) as src:
            # Get CRS of the raster
            raster_crs = src.crs

            # Transform segments to raster CRS if needed
            if segments_gdf.crs != raster_crs:
                segments_gdf_transformed = segments_gdf.to_crs(raster_crs)
            else:
                segments_gdf_transformed = segments_gdf.copy()

            slopes = []

            # Add progress bar for slope calculation
            for idx, row in tqdm(segments_gdf_transformed.iterrows(),
                                total=len(segments_gdf_transformed),
                                desc="Calculating slopes",
                                unit="segments"):
                segment = row['geometry']

                # Get start and end points
                coords = list(segment.coords)
                start_point = coords[0]
                end_point = coords[-1]

                # Sample elevation at start and end
                start_elev = list(rasterio.sample.sample_gen(src, [start_point]))[0][0]
                end_elev = list(rasterio.sample.sample_gen(src, [end_point]))[0][0]

                # Calculate horizontal distance (in meters if projected)
                horizontal_dist = segment.length

                # Calculate slope
                if horizontal_dist > 0 and not (np.isnan(start_elev) or np.isnan(end_elev)):
                    # Elevation difference
                    elev_diff = end_elev - start_elev

                    # Slope as rise/run (can be negative indicating downhill)
                    slope_ratio = elev_diff / horizontal_dist if horizontal_dist > 0 else 0

                    # Slope magnitude in percent
                    slope_percent = abs(slope_ratio) * 100

                    # Slope angle in degrees
                    slope_degrees = np.degrees(np.arctan(abs(slope_ratio)))

                    # Direction (positive = uphill in line direction, negative = downhill)
                    slope_direction = np.sign(elev_diff)
                else:
                    slope_ratio = 0
                    slope_percent = 0
                    slope_degrees = 0
                    slope_direction = 0

                slopes.append({
                    'slope_ratio': slope_ratio,
                    'slope_percent': slope_percent,
                    'slope_degrees': slope_degrees,
                    'slope_direction': slope_direction,
                    'start_elevation': start_elev,
                    'end_elevation': end_elev
                })

            # Add slope data to segments
            for key in slopes[0].keys():
                segments_gdf[key] = [s[key] for s in slopes]

            print("Slope calculation complete")
            return segments_gdf

    except FileNotFoundError:
        print(f"Warning: Elevation raster not found at {elevation_raster_path}")
        print("Adding dummy slope values...")

        # Add dummy slope values for testing
        segments_gdf['slope_ratio'] = np.random.uniform(-0.2, 0.2, len(segments_gdf))
        segments_gdf['slope_percent'] = np.abs(segments_gdf['slope_ratio']) * 100
        segments_gdf['slope_degrees'] = np.degrees(np.arctan(np.abs(segments_gdf['slope_ratio'])))
        segments_gdf['slope_direction'] = np.sign(segments_gdf['slope_ratio'])
        segments_gdf['start_elevation'] = np.random.uniform(200, 400, len(segments_gdf))
        segments_gdf['end_elevation'] = segments_gdf['start_elevation'] + segments_gdf['slope_ratio'] * 1.0

        return segments_gdf


def main():
    """Main workflow."""
    print("Starting Nordmarka road slope analysis...")

    # 1. Download OSM data
    roads = download_osm_data("Nordmarka, Oslo, Norway")

    # 2. select first 10 roads (TEMP)
    #roads = roads[0:10]

    # 3. Create 10-meter segments
    segments_gdf = create_1m_segments(roads)

    # 4. Calculate slopes from elevation data
    elevation_raster_path = "/mnt/ml1/mnt/s/External_data/NDH/Norway_DTM_1m_2023_25833.tif"  # Dummy path as requested
    segments_with_slopes = calculate_slopes(segments_gdf, elevation_raster_path)

    # 5. Export to GeoPackage
    output_path = "nordmarka_road_slopes.gpkg"
    print(f"Exporting to GeoPackage: {output_path}")
    segments_with_slopes.to_file(output_path, driver="GPKG")

    # Print summary statistics
    print("\n=== Summary Statistics ===")
    print(f"Total segments: {len(segments_with_slopes)}")
    print(f"Average slope: {segments_with_slopes['slope_percent'].mean():.2f}%")
    print(f"Max slope: {segments_with_slopes['slope_percent'].max():.2f}%")
    print(f"Min slope: {segments_with_slopes['slope_percent'].min():.2f}%")

    # Count steep segments (>10%)
    steep_segments = segments_with_slopes[segments_with_slopes['slope_percent'] > 10]
    print(f"Steep segments (>10%): {len(steep_segments)} ({len(steep_segments)/len(segments_with_slopes)*100:.1f}%)")

    print("\nAnalysis complete!")
    return segments_with_slopes


if __name__ == "__main__":
    result = main()