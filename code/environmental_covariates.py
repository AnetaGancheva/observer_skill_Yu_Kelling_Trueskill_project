"""
Environmental Covariate Extraction Module

Extracts environmental covariates from MCD12Q1 landcover TIF files for the Kelling model.
The MCD12Q1 product provides global land cover data at 500m resolution.

Author: eBird Observer Skill Analysis Project
Date: November 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import warnings

# Try to import rasterio for TIF file handling
try:
    import rasterio
    from rasterio.windows import Window
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    warnings.warn("rasterio not available. Install with: pip install rasterio")


class MCD12Q1CovariateExtractor:
    """
    Extracts environmental covariates from MCD12Q1 land cover TIF files.
    
    The MCD12Q1 product classifies land cover into 14 categories using the
    University of Maryland classification scheme:
    
    0: Water
    1: Evergreen Needleleaf forest
    2: Evergreen Broadleaf forest
    3: Deciduous Needleleaf forest
    4: Deciduous Broadleaf forest
    5: Mixed forest
    6: Closed shrublands
    7: Open shrublands
    8: Woody savannas
    9: Savannas
    10: Grasslands
    11: Permanent wetlands
    12: Croplands
    13: Urban and built-up
    14: Cropland/Natural vegetation mosaic
    15: Snow and ice
    16: Barren or sparsely vegetated
    
    Attributes:
        mcd12q1_dir: Directory containing MCD12Q1 TIF files
        buffer_size_m: Buffer radius in meters for extracting landcover (default: 1500m = 3km box)
        cache: Dictionary caching extracted covariates
    """
    
    # UMD Classification scheme names
    LANDCOVER_CLASSES = [
        'Water', 'Evergreen_Needleleaf', 'Evergreen_Broadleaf', 
        'Deciduous_Needleleaf', 'Deciduous_Broadleaf', 'Mixed_forest',
        'Closed_shrublands', 'Open_shrublands', 'Woody_savannas',
        'Savannas', 'Grasslands', 'Permanent_wetlands', 'Croplands',
        'Urban', 'Cropland_Natural_mosaic', 'Snow_ice', 'Barren'
    ]
    
    def __init__(
        self,
        mcd12q1_dir: Union[str, Path],
        buffer_size_m: float = 1500.0,
        enable_cache: bool = True
    ):
        """
        Initialize the covariate extractor.
        
        Args:
            mcd12q1_dir: Directory containing MCD12Q1 TIF files
            buffer_size_m: Buffer radius in meters (default: 1500m for 3km x 3km area)
            enable_cache: Whether to cache extracted covariates
        """
        if not RASTERIO_AVAILABLE:
            raise ImportError(
                "rasterio is required for extracting covariates from TIF files. "
                "Install with: pip install rasterio"
            )
        
        self.mcd12q1_dir = Path(mcd12q1_dir)
        if not self.mcd12q1_dir.exists():
            raise FileNotFoundError(f"MCD12Q1 directory not found: {mcd12q1_dir}")
        
        self.buffer_size_m = buffer_size_m
        self.enable_cache = enable_cache
        self.cache = {} if enable_cache else None
        
        # Find available TIF files
        self.tif_files = list(self.mcd12q1_dir.glob("*.tif")) + \
                         list(self.mcd12q1_dir.glob("*.TIF"))
        
        if len(self.tif_files) == 0:
            warnings.warn(f"No TIF files found in {mcd12q1_dir}")
    
    def extract_landcover_proportions(
        self,
        latitude: float,
        longitude: float,
        year: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Extract land cover proportions around a given location.
        
        Args:
            latitude: Latitude in decimal degrees
            longitude: Longitude in decimal degrees
            year: Year for temporal data (if multiple years available)
        
        Returns:
            Dictionary mapping landcover class names to proportions (0-1)
        """
        # Create cache key
        cache_key = (round(latitude, 6), round(longitude, 6), year)
        
        if self.enable_cache and cache_key in self.cache:
            return self.cache[cache_key]
        
        # Find appropriate TIF file
        tif_file = self._find_tif_file(latitude, longitude, year)
        
        if tif_file is None:
            # Return default (no data) if file not found
            return self._create_default_proportions()
        
        try:
            # Extract landcover data around the point
            landcover_values = self._extract_from_tif(tif_file, latitude, longitude)
            
            # Compute proportions for each class
            proportions = self._compute_landcover_proportions(landcover_values)
            
            # Cache result
            if self.enable_cache:
                self.cache[cache_key] = proportions
            
            return proportions
            
        except Exception as e:
            warnings.warn(f"Error extracting covariates at ({latitude}, {longitude}): {e}")
            return self._create_default_proportions()
    
    def compute_habitat_diversity(self, landcover_proportions: Dict[str, float]) -> float:
        """
        Compute Gini-Simpson habitat diversity index.
        
        The Gini-Simpson index is: 1 - Σ(p_i²) where p_i is the proportion of class i.
        It ranges from 0 (one landcover class) to ~1 (equal proportions of all classes).
        
        Args:
            landcover_proportions: Dictionary of landcover proportions
        
        Returns:
            Gini-Simpson diversity index (0-1)
        """
        proportions = np.array(list(landcover_proportions.values()))
        # Remove zero proportions for computation
        proportions = proportions[proportions > 0]
        
        if len(proportions) == 0:
            return 0.0
        
        gini_simpson = 1.0 - np.sum(proportions ** 2)
        return float(gini_simpson)
    
    def extract_covariates_for_checklist(
        self,
        latitude: float,
        longitude: float,
        date: pd.Timestamp,
        time_of_day: float,
        year: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Extract all environmental covariates for a checklist.
        
        Args:
            latitude: Latitude in decimal degrees
            longitude: Longitude in decimal degrees
            date: Date of observation (pandas Timestamp)
            time_of_day: Time of day in decimal hours (0-24)
            year: Year for landcover data (if None, uses date.year)
        
        Returns:
            Dictionary containing:
                - landcover proportions (one key per class)
                - 'habitat_diversity': Gini-Simpson index
                - 'day_of_year': Day of year (1-366)
                - 'time_of_day': Time in decimal hours
        """
        if year is None and date is not None:
            year = date.year
        
        # Extract landcover proportions
        landcover_props = self.extract_landcover_proportions(latitude, longitude, year)
        
        # Compute habitat diversity
        habitat_div = self.compute_habitat_diversity(landcover_props)
        
        # Temporal features
        day_of_year = date.dayofyear if date is not None else 244  # Sept 1
        
        # Combine all covariates
        covariates = {
            **landcover_props,
            'habitat_diversity': habitat_div,
            'day_of_year': float(day_of_year),
            'time_of_day': float(time_of_day)
        }
        
        return covariates
    
    def extract_covariates_batch(
        self,
        df: pd.DataFrame,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        date_col: str = 'observation_date',
        time_col: str = 'time_observations_started',
        year_col: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Extract environmental covariates for a batch of checklists.
        
        Args:
            df: DataFrame containing checklist information
            lat_col: Column name for latitude
            lon_col: Column name for longitude
            date_col: Column name for date
            time_col: Column name for time (decimal hours or HH:MM:SS)
            year_col: Optional column name for year
        
        Returns:
            DataFrame with original columns plus environmental covariates
        """
        df = df.copy()
        
        # Parse time if needed
        if time_col in df.columns:
            time_of_day = self._parse_time_column(df[time_col])
        else:
            time_of_day = np.full(len(df), 7.0)  # Default 7am
        
        # Convert date to pandas timestamp if needed
        if date_col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df[date_col] = pd.to_datetime(df[date_col])
        
        # Extract covariates for each row
        covariate_list = []
        
        for idx, row in df.iterrows():
            lat = row[lat_col]
            lon = row[lon_col]
            date = row[date_col] if date_col in df.columns else None
            time = time_of_day[idx] if hasattr(time_of_day, '__getitem__') else time_of_day
            year = row[year_col] if year_col and year_col in df.columns else None
            
            covariates = self.extract_covariates_for_checklist(lat, lon, date, time, year)
            covariate_list.append(covariates)
        
        # Convert to DataFrame
        covariates_df = pd.DataFrame(covariate_list)
        
        # Concatenate with original DataFrame
        result_df = pd.concat([df.reset_index(drop=True), covariates_df], axis=1)
        
        return result_df
    
    def _find_tif_file(
        self,
        latitude: float,
        longitude: float,
        year: Optional[int] = None
    ) -> Optional[Path]:
        """
        Find the appropriate TIF file for a given location and year.
        
        For global MCD12Q1 data, this might involve tile-based naming.
        Simplified version returns the first available file.
        """
        if len(self.tif_files) == 0:
            return None
        
        # For simplicity, return the first TIF file
        # In production, would need to handle tile-based file selection
        # based on lat/lon and year
        return self.tif_files[0]
    
    def _extract_from_tif(
        self,
        tif_file: Path,
        latitude: float,
        longitude: float
    ) -> np.ndarray:
        """
        Extract landcover values from TIF file around a point.
        
        Args:
            tif_file: Path to TIF file
            latitude: Latitude in decimal degrees
            longitude: Longitude in decimal degrees
        
        Returns:
            Array of landcover class values
        """
        with rasterio.open(tif_file) as src:
            # Convert lat/lon to pixel coordinates
            py, px = src.index(longitude, latitude)
            
            # Calculate window size in pixels
            # MCD12Q1 is 500m resolution
            pixel_size_m = 500.0
            buffer_pixels = int(self.buffer_size_m / pixel_size_m)
            
            # Define window
            window = Window(
                px - buffer_pixels,
                py - buffer_pixels,
                2 * buffer_pixels + 1,
                2 * buffer_pixels + 1
            )
            
            # Read data
            try:
                data = src.read(1, window=window)
                return data.flatten()
            except Exception:
                # If window is out of bounds, try smaller window
                return np.array([src.read(1, window=Window(px, py, 1, 1))[0, 0]])
    
    def _compute_landcover_proportions(self, landcover_values: np.ndarray) -> Dict[str, float]:
        """
        Compute proportions of each landcover class.
        
        Args:
            landcover_values: Array of landcover class integers
        
        Returns:
            Dictionary mapping class names to proportions
        """
        # Remove nodata values (typically 255 or negative)
        valid_values = landcover_values[(landcover_values >= 0) & (landcover_values < 17)]
        
        if len(valid_values) == 0:
            return self._create_default_proportions()
        
        # Count each class
        unique, counts = np.unique(valid_values, return_counts=True)
        total = counts.sum()
        
        # Initialize all classes to 0
        proportions = {class_name: 0.0 for class_name in self.LANDCOVER_CLASSES}
        
        # Fill in observed proportions
        for class_id, count in zip(unique, counts):
            if 0 <= class_id < len(self.LANDCOVER_CLASSES):
                class_name = self.LANDCOVER_CLASSES[int(class_id)]
                proportions[class_name] = float(count / total)
        
        return proportions
    
    def _create_default_proportions(self) -> Dict[str, float]:
        """Create default landcover proportions (all zeros)."""
        return {class_name: 0.0 for class_name in self.LANDCOVER_CLASSES}
    
    def _parse_time_column(self, time_series: pd.Series) -> np.ndarray:
        """
        Parse time column to decimal hours.
        
        Args:
            time_series: Series containing time values (HH:MM:SS or decimal hours)
        
        Returns:
            Array of decimal hours (0-24)
        """
        # If already numeric, return as is
        if pd.api.types.is_numeric_dtype(time_series):
            return time_series.values
        
        # Parse string format HH:MM:SS
        parsed_times = []
        for time_val in time_series:
            if pd.isna(time_val):
                parsed_times.append(7.0)  # Default 7am
            elif isinstance(time_val, str):
                try:
                    time_parts = time_val.split(':')
                    hours = float(time_parts[0])
                    minutes = float(time_parts[1]) if len(time_parts) > 1 else 0
                    seconds = float(time_parts[2]) if len(time_parts) > 2 else 0
                    decimal_hours = hours + minutes/60 + seconds/3600
                    parsed_times.append(decimal_hours)
                except:
                    parsed_times.append(7.0)
            else:
                parsed_times.append(7.0)
        
        return np.array(parsed_times)
    
    def clear_cache(self):
        """Clear the covariate cache."""
        if self.cache is not None:
            self.cache.clear()
    
    def get_cache_size(self) -> int:
        """Return number of cached entries."""
        return len(self.cache) if self.cache is not None else 0


# Simplified extractor for when TIF files are not available
class SimplifiedCovariateExtractor:
    """
    Simplified covariate extractor that provides default or mock values.
    
    Use this when MCD12Q1 TIF files are not available or for testing.
    """
    
    LANDCOVER_CLASSES = MCD12Q1CovariateExtractor.LANDCOVER_CLASSES
    
    def __init__(self, default_diversity: float = 0.5):
        """
        Initialize simplified extractor.
        
        Args:
            default_diversity: Default habitat diversity value (0-1)
        """
        self.default_diversity = default_diversity
    
    def extract_covariates_for_checklist(
        self,
        latitude: float,
        longitude: float,
        date: pd.Timestamp,
        time_of_day: float,
        year: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Extract simplified covariates (temporal only, no landcover).
        
        Returns temporal covariates without requiring TIF files.
        """
        # Default landcover proportions (uniform)
        n_classes = len(self.LANDCOVER_CLASSES)
        landcover_props = {
            class_name: 1.0 / n_classes for class_name in self.LANDCOVER_CLASSES
        }
        
        # Temporal features
        day_of_year = date.dayofyear if date is not None else 244
        
        covariates = {
            **landcover_props,
            'habitat_diversity': self.default_diversity,
            'day_of_year': float(day_of_year),
            'time_of_day': float(time_of_day)
        }
        
        return covariates
    
    def extract_covariates_batch(
        self,
        df: pd.DataFrame,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        date_col: str = 'observation_date',
        time_col: str = 'time_observations_started',
        year_col: Optional[str] = None
    ) -> pd.DataFrame:
        """Extract simplified covariates for batch of checklists."""
        df = df.copy()
        
        # Parse time
        if time_col in df.columns and pd.api.types.is_numeric_dtype(df[time_col]):
            time_of_day = df[time_col].values
        else:
            time_of_day = np.full(len(df), 7.0)
        
        # Convert date if needed
        if date_col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df[date_col] = pd.to_datetime(df[date_col])
        
        # Extract covariates
        covariate_list = []
        for idx, row in df.iterrows():
            date = row[date_col] if date_col in df.columns else None
            time = time_of_day[idx] if hasattr(time_of_day, '__getitem__') else time_of_day
            
            covariates = self.extract_covariates_for_checklist(
                row[lat_col], row[lon_col], date, time, None
            )
            covariate_list.append(covariates)
        
        covariates_df = pd.DataFrame(covariate_list)
        result_df = pd.concat([df.reset_index(drop=True), covariates_df], axis=1)
        
        return result_df
