"""
COSMOSWeb Galaxy Generator
Load and extract galaxy data from the COSMOSWeb master catalog
"""

import numpy as np
from astropy.io import fits
from astropy.table import Table, hstack
from pathlib import Path

from .config import load_sim_config


class COSMOSWebCatalog:
    """Class to handle COSMOSWeb galaxy catalog data"""

    def __init__(
        self,
        catalog_path=None,
        required_columns_only=False,
        required_columns=None,
        warn_flag_cut=0,
        galaxies_only=True,
        filter_invalid_mags=False,
        mag_sentinel=999.0,
        use_bulge_disk=False,
    ):
        """
        Initialize the catalog

        Parameters:
        -----------
        catalog_path : str, optional
            Path to the COSMOSWeb FITS catalog file. If not provided,
            loads path from config file (galgenai_config.yaml).
            The catalog is not included in the package and must be
            downloaded separately.
        required_columns_only : bool, optional
            If True, only load columns specified in required_columns
            (default: False)
        required_columns : list of str, optional
            List of column names to load from the catalog
            (default: None, loads all columns)
        warn_flag_cut : int, optional
            Filter galaxies by warn_flag value. If None, no filtering
            applied (default: 0)
        galaxies_only : bool, optional
            If True, filter out stars and QSOs, keeping only galaxies
            (default: True). The classification comes from LePHARE.
        filter_invalid_mags : bool, optional
            If True, filter out galaxies with sentinel magnitude values
            (default: False)
        mag_sentinel : float, optional
            Sentinel value indicating missing magnitude data
            (default: 999.0)
        use_bulge_disk : bool, optional
            If True, load bulge+disk decomposition from HDU 6 instead
            of single Sersic profiles from HDU 1+2 (default: False)
        """
        if catalog_path is None:
            # Try config file first
            config_dict = load_sim_config()
            catalog_path = config_dict["cosmos"]["catalog_path"]
            if not Path(catalog_path).exists():
                raise ValueError(
                    "The COSMOSWeb catalog is not included in the package.\n"
                    "Please download it and specify its path."
                )

        print(f"Loading COSMOSWeb catalog from {catalog_path}...")
        self.catalog_path = catalog_path
        self.data = None
        self.warn_flag_cut = warn_flag_cut
        self.galaxies_only = (
            galaxies_only  # If True: No stars/qso objects (comes from LePHARE)
        )
        self.filter_invalid_mags = filter_invalid_mags
        self.mag_sentinel = mag_sentinel
        self.use_bulge_disk = use_bulge_disk
        if required_columns_only:
            if required_columns is None:
                if use_bulge_disk:
                    # Bulge+disk decomposition columns from B+D HDU
                    required_columns = [
                        # Filtering columns from photometry and redshift HDUs
                        "id",  # From photometry HDU
                        "ra",  # From photometry HDU
                        "dec",  # From photometry HDU
                        "snr_hst-f814w",  # From photometry HDU
                        "warn_flag",  # From redshift/LEPHARE HDU
                        "type",  # From redshift/LEPHARE HDU
                        "zfinal",  # From redshift/LEPHARE HDU
                        # B+D morphology columns from B+D HDU
                        "disk_radius_deg",
                        "bulge_radius_deg",
                        "disk_axratio",
                        "bulge_axratio",
                        "angle_bd",
                        # B+D magnitude columns from B+D HDU
                        "mag_model_bulge_hsc-g",
                        "mag_model_bulge_hsc-r",
                        "mag_model_bulge_hsc-i",
                        "mag_model_bulge_hsc-z",
                        "mag_model_bulge_hsc-y",
                        "mag_model_disk_hsc-g",
                        "mag_model_disk_hsc-r",
                        "mag_model_disk_hsc-i",
                        "mag_model_disk_hsc-z",
                        "mag_model_disk_hsc-y",
                    ]
                else:
                    # Single Sersic profile columns from photometry HDU
                    required_columns = [
                        "id",
                        "ra",
                        "dec",
                        "snr_hst-f814w",
                        "mag_model_hsc-g",
                        "mag_model_hsc-r",
                        "mag_model_hsc-i",
                        "mag_model_hsc-z",
                        "mag_model_hsc-y",
                        "radius_sersic",
                        "sersic",
                        "axratio_sersic",
                        "angle_sersic",
                        "zfinal",
                        "type",
                        "warn_flag",
                    ]

        self.load_catalog(
            required_columns=required_columns,
            required_columns_only=required_columns_only,
        )

    def load_catalog(self, required_columns=None, required_columns_only=False):
        with fits.open(self.catalog_path) as hdul:
            if self.use_bulge_disk:
                # Load bulge+disk decomposition from HDU 6
                # Also load photometry HDU 1 for filtering columns
                fitsdata_bd = hdul[6].data
                fitsdata_photometry = hdul[1].data
                fitsdata_redshift = hdul[2].data

                if required_columns_only:
                    # Dynamically determine which columns are in each HDU
                    bd_cols = [
                        col
                        for col in required_columns
                        if col in fitsdata_bd.names
                    ]
                    photometry_cols = [
                        col
                        for col in required_columns
                        if col in fitsdata_photometry.names and col not in fitsdata_bd.names
                    ]
                    redshift_cols = [
                        col
                        for col in required_columns
                        if col in fitsdata_redshift.names and col not in fitsdata_photometry.names and col not in fitsdata_bd.names
                    ]

                    tables_to_stack = []
                    if photometry_cols:
                        tables_to_stack.append(Table({col: fitsdata_photometry[col] for col in photometry_cols}))
                    if bd_cols:
                        tables_to_stack.append(Table({col: fitsdata_bd[col] for col in bd_cols}))
                    if redshift_cols:
                        tables_to_stack.append(Table({col: fitsdata_redshift[col] for col in redshift_cols}))
                else:
                    tables_to_stack = [Table(fitsdata_photometry), Table(fitsdata_bd), Table(fitsdata_redshift)]

                self.data = hstack(tables_to_stack)
            else:
                # Load single Sersic profiles from HDU 1 + 2
                fitsdata_photoetry = hdul[1].data
                fitsdata_redshift = hdul[2].data
                if required_columns_only:
                    photometry_cols = [
                        col
                        for col in required_columns
                        if col in fitsdata_photoetry.names
                    ]
                    redshift_cols = [
                        col
                        for col in required_columns
                        if col in fitsdata_redshift.names
                    ]
                    photometry = Table(
                        {col: fitsdata_photoetry[col] for col in photometry_cols}
                    )
                    redshift = Table(
                        {col: fitsdata_redshift[col] for col in redshift_cols}
                    )
                else:
                    photometry = Table(fitsdata_photoetry)
                    redshift = Table(fitsdata_redshift)

                self.data = hstack([photometry, redshift])

        initial_count = len(self.data)

        if self.warn_flag_cut is not None:
            self.data = self.data[self.data["warn_flag"] == self.warn_flag_cut]
            print(
                f"Applied warn_flag={self.warn_flag_cut} "
                f"filter: {len(self.data)}/{initial_count} "
                f"remaining"
            )

        if self.galaxies_only:
            before_count = len(self.data)
            self.data = self.data[
                self.data["type"] == 0
            ]  # LePHARE classification 0: galaxy, 1: star, 2: qso
            print(
                f"Applied galaxies_only filter: "
                f"{len(self.data)}/{before_count} remaining"
            )

        # Filter out galaxies with invalid magnitudes
        if self.filter_invalid_mags:
            before_count = len(self.data)
            # Find all magnitude columns (mag_model_hsc-*)
            mag_cols = [
                col
                for col in self.data.colnames
                if col.startswith("mag_model_hsc-")
            ]
            if mag_cols:
                mask = np.ones(len(self.data), dtype=bool)
                for mag_col in mag_cols:
                    # Filter out rows where magnitude equals
                    # sentinel value
                    col_mask = self.data[mag_col] != self.mag_sentinel
                    mask &= col_mask
                self.data = self.data[mask]
                n_removed = before_count - len(self.data)
                print(
                    f"Filtered {n_removed} galaxies with "
                    f"invalid mags "
                    f"(sentinel={self.mag_sentinel})"
                )
                print(f"Final catalog size: {len(self.data)} galaxies")

    def get_column_names(self):
        """Return all available column names"""
        return self.data.colnames

    def get_galaxies(self, n_galaxies=None, filters=None):
        """
        Extract galaxy data from the photometry catalog

        Parameters:
        -----------
        n_galaxies : int, optional
            Number of galaxies to return (None = all)
        filters : dict, optional
            Dictionary of filters to apply, e.g., {'mag_auto': (20, 25)}

        Returns:
        --------
        astropy.table.Table
            Table containing galaxy data
        """
        galaxies = self.data.copy()

        # Apply filters if provided
        if filters:
            for col, (min_val, max_val) in filters.items():
                if col in galaxies.colnames:
                    mask = (galaxies[col] >= min_val) & (
                        galaxies[col] <= max_val
                    )
                    galaxies = galaxies[mask]
                    print(
                        f"Applied filter {col}: "
                        f"[{min_val}, {max_val}] -> "
                        f"{len(galaxies)} objects remaining"
                    )

        # Limit number if specified
        if n_galaxies and n_galaxies < len(galaxies):
            galaxies = galaxies[:n_galaxies]

        return galaxies

    def find_matching_col_names(self, pattern, verbose=0):
        matching_cols = [
            col for col in self.get_column_names() if pattern in col.lower()
        ]

        if verbose:
            print(
                f"Found {len(matching_cols)} column(s) containing '{pattern}':"
            )
            for col in matching_cols:
                print(f"  {col}")

        return matching_cols


class COSMOS2020Catalog:
    """
    Minimal loader for the COSMOS2020 catalog (Weaver et al. 2022).

    COSMOS2020 is a single binary-table HDU. It covers ~2 deg^2, i.e.
    the full HST/ACS COSMOS field, so it can supply HSC photometry and
    photo-z for (nearly) all GalSim COSMOS real-galaxy stamps.

    Exposes the same ``.data`` (astropy Table) interface as
    :class:`COSMOSWebCatalog`. Column names are configurable because
    they differ between the Classic and Farmer versions; the defaults
    are those of the Farmer catalog.
    """

    def __init__(
        self,
        catalog_path,
        columns=None,
        hdu=1,
        flag_col="FLAG_COMBINED",
        flag_value=0,
        type_col="lp_type",
        galaxy_type_value=0,
        redshift_col="lp_zBEST",
        mag_cols=None,
        max_valid_mag=50.0,
    ):
        """
        Parameters
        ----------
        catalog_path : str
            Path to the COSMOS2020 FITS file.
        columns : list of str, optional
            Columns to load (default: all). Columns used for filtering
            are added automatically.
        hdu : int, optional
            HDU holding the table (default: 1).
        flag_col, flag_value : str, int or None
            Keep rows with ``flag_col == flag_value``;
            ``None`` disables.
        type_col, galaxy_type_value : str, int or None
            Keep rows with ``type_col == galaxy_type_value`` (LePhare:
            0 = galaxy); ``None`` disables.
        redshift_col : str or None
            Keep rows with a finite, positive redshift; ``None``
            disables.
        mag_cols : list of str, optional
            Keep rows whose magnitudes are all finite and in
            ``(0, max_valid_mag)``.
        """
        print(f"Loading COSMOS2020 catalog from {catalog_path}...")
        self.catalog_path = catalog_path
        mag_cols = list(mag_cols or [])
        filter_cols = [
            c for c in (flag_col, type_col, redshift_col) if c is not None
        ]

        with fits.open(catalog_path, memmap=True) as hdul:
            rec = hdul[hdu].data
            if columns is None:
                load = list(rec.names)
            else:
                load = list(dict.fromkeys(
                    list(columns) + filter_cols + mag_cols
                ))
                missing = [c for c in load if c not in rec.names]
                if missing:
                    raise KeyError(
                        f"Columns not found in {catalog_path}: {missing}"
                    )
            self.data = Table({c: np.array(rec[c]) for c in load})

        n0 = len(self.data)
        mask = np.ones(n0, dtype=bool)
        if flag_col is not None and flag_value is not None:
            mask &= self.data[flag_col] == flag_value
        if type_col is not None and galaxy_type_value is not None:
            mask &= self.data[type_col] == galaxy_type_value
        if redshift_col is not None:
            z = np.asarray(self.data[redshift_col], dtype=float)
            mask &= np.isfinite(z) & (z > 0)
        for c in mag_cols:
            m = np.asarray(self.data[c], dtype=float)
            mask &= np.isfinite(m) & (m > 0) & (m < max_valid_mag)
        self.data = self.data[mask]
        print(f"COSMOS2020 quality cuts: {len(self.data)}/{n0} remaining")

    def get_column_names(self):
        """Return all available column names"""
        return self.data.colnames
