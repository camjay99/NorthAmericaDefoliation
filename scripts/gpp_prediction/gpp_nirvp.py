import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

##############################################################
# Parse arguments
##############################################################

parser = argparse.ArgumentParser(
    description='Options for comparing footprint-weighted NIRvP against '
                'AmeriFlux FLUXNET GPP and fitting a linear relationship '
                'between them.')

# Directory containing one subfolder per site of AmeriFlux FLUXNET exports
# (AMF_<SITE>_FLUXNET_*), used to read each site's daily GPP.
parser.add_argument('--fluxnet_dir', '-f', action='store', default='../../Data/AmeriFlux')

# Directory containing one footprint-weighted NIRvP CSV per site
# (<SITE>_nirvp_footprint.csv), as written by nirvp_footprints.py.
parser.add_argument('--nirvp_dir', '-n', action='store',
                     default='../../Data/AmeriFlux/nirvp_footprint_series')

# Directory to write the comparison plot(s) into.
parser.add_argument('--out_dir', '-o', action='store', default='../../Data/AmeriFlux/gpp_nirvp')

# Site IDs to process (e.g. US-Ha1 CA-TPD). Default: every site with both a
# FLUXNET GPP record and a footprint-weighted NIRvP series.
parser.add_argument('--sites', '-s', action='store', nargs='+', default=None)

# FLUXNET daily GPP variable to compare against NIRvP.
parser.add_argument('--gpp_var', '-g', action='store', default='GPP_NT_VUT_REF')

args = parser.parse_args()


##############################################################
# Site discovery
##############################################################

def find_file(directory, pattern):
    """Find exactly one file in a directory matching a glob pattern.

    Parameters:
    directory (str): Directory to search in.
    pattern (str): Glob pattern to match files against.

    Returns:
    str: Path of the single matching file.
    """
    matches = glob.glob(os.path.join(directory, pattern))
    assert len(matches) == 1, (
        f"Expected exactly one file matching '{pattern}' in {directory}, "
        f"found {len(matches)}.")
    return matches[0]


def discover_sites(fluxnet_dir, nirvp_dir, sites=None):
    """Find sites with both a FLUXNET export and a footprint-weighted NIRvP
    series.

    Parameters:
    fluxnet_dir (str): Directory containing one subfolder per site of
        AmeriFlux FLUXNET exports.
    nirvp_dir (str): Directory containing one footprint-weighted NIRvP CSV
        per site.
    sites (list, optional): Site IDs to restrict to. Default: every site
        found with both inputs present.

    Returns:
    dict: Mapping of site ID to a dict with keys 'fluxnet_dir' and
        'nirvp_path'.
    """
    fluxnet_site_dirs = glob.glob(os.path.join(fluxnet_dir, 'AMF_*_FLUXNET_*'))
    site_info = {}
    for site_dir in fluxnet_site_dirs:
        name = os.path.basename(site_dir)
        site = name.split('_FLUXNET_')[0][len('AMF_'):]
        if sites is not None and site not in sites:
            continue
        nirvp_path = os.path.join(nirvp_dir, f'{site}_nirvp_footprint.csv')
        if not os.path.exists(nirvp_path):
            continue
        site_info[site] = {'fluxnet_dir': site_dir, 'nirvp_path': nirvp_path}

    if sites is not None:
        missing = set(sites) - set(site_info)
        if missing != set():
            print(f"Could not find both FLUXNET GPP and NIRvP data for site(s): {missing}")
    return site_info


##############################################################
# Input loading
##############################################################

def load_gpp(site_dir, site, gpp_var):
    """Load a site's daily GPP time series from its FLUXNET export.

    Parameters:
    site_dir (str): Path to the site's FLUXNET export directory.
    site (str): Site ID.
    gpp_var (str): FLUXNET daily GPP variable to load.

    Returns:
    pd.Series: GPP (umol CO2 m-2 s-1) indexed by date (normalized timestamp).
    """
    path = find_file(site_dir, f'AMF_{site}_FLUXNET_FLUXMET_DD_*.csv')
    df = pd.read_csv(path, usecols=['TIMESTAMP', gpp_var], na_values=[-9999])
    df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'], format='%Y%m%d')
    return df.set_index('TIMESTAMP')[gpp_var]


def load_nirvp(nirvp_path):
    """Load a site's daily footprint-weighted NIRvP time series.

    Parameters:
    nirvp_path (str): Path to the site's <SITE>_nirvp_footprint.csv.

    Returns:
    pd.Series: NIRvP indexed by date (normalized timestamp).
    """
    df = pd.read_csv(nirvp_path, parse_dates=['date'])
    df['date'] = df['date'].dt.normalize()
    return df.set_index('date')['NIRvP']


##############################################################
# Fitting and plotting
##############################################################

def fit_linear(nirvp, gpp):
    """Fit gpp = a * nirvp + b by ordinary least squares.

    Parameters:
    nirvp (array-like): Footprint-weighted NIRvP values.
    gpp (array-like): Corresponding GPP values.

    Returns:
    dict: Keys 'a' (slope), 'b' (intercept), 'r2' (coefficient of
        determination).
    """
    result = stats.linregress(nirvp, gpp)
    return {'a': result.slope, 'b': result.intercept, 'r2': result.rvalue ** 2}


def plot_site(site, nirvp, gpp, fit, out_path):
    """Scatter-plot a site's GPP against footprint-weighted NIRvP, with the
    fitted linear regression line and its R2.

    Parameters:
    site (str): Site ID.
    nirvp (array-like): Footprint-weighted NIRvP values.
    gpp (array-like): Corresponding GPP values.
    fit (dict): Output of fit_linear.
    out_path (str): Path to write the plot to.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(nirvp, gpp, s=12, alpha=0.5, color='tab:green', label='Observations')

    x_line = np.linspace(min(nirvp), max(nirvp), 100)
    y_line = fit['a'] * x_line + fit['b']
    sign = '+' if fit['b'] >= 0 else '-'
    label = (f"GPP = {fit['a']:.3f}*NIRvP {sign} {abs(fit['b']):.3f}\n"
             f"R2 = {fit['r2']:.3f}")
    ax.plot(x_line, y_line, color='tab:red', label=label)

    ax.set_xlabel('Footprint-weighted NIRvP')
    ax.set_ylabel('GPP (umol CO2 m-2 s-1)')
    ax.set_title(site)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


##############################################################
# Per-site processing
##############################################################

def process_site(site, site_info, args):
    """Compare footprint-weighted NIRvP against GPP for one site and fit
    their linear relationship.

    Parameters:
    site (str): Site ID.
    site_info (dict): Dict with keys 'fluxnet_dir' and 'nirvp_path'.
    args (argparse.Namespace): Parsed command-line arguments.

    Returns:
    tuple: (pd.DataFrame with columns date, NIRvP, GPP; dict fit, output of
        fit_linear), or (None, None) if no overlapping days were found.
    """
    gpp = load_gpp(site_info['fluxnet_dir'], site, args.gpp_var)
    nirvp = load_nirvp(site_info['nirvp_path'])

    df = pd.concat([nirvp.rename('NIRvP'), gpp.rename('GPP')], axis=1, join='inner')
    df = df.dropna().reset_index(names='date')
    df = df[df['NIRvP'] != 0]
    if df.empty:
        return None, None

    fit = fit_linear(df['NIRvP'], df['GPP'])
    return df, fit


if __name__ == '__main__':
    os.makedirs(args.out_dir, exist_ok=True)
    site_info = discover_sites(args.fluxnet_dir, args.nirvp_dir, args.sites)

    for site, info in site_info.items():
        df, fit = process_site(site, info, args)
        if df is None:
            print(f"No overlapping GPP/NIRvP days found for {site}; skipping.")
            continue

        out_path = os.path.join(args.out_dir, f'{site}_gpp_nirvp.png')
        plot_site(site, df['NIRvP'], df['GPP'], fit, out_path)
        print(f"{site}: n={len(df)}, GPP = {fit['a']:.3f}*NIRvP + {fit['b']:.3f}, "
              f"R2 = {fit['r2']:.3f}; wrote plot to {out_path}")
