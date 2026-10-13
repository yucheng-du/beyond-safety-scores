"""Shared typography and semantic colors; each figure uses colors as needed."""
from pathlib import Path
import warnings

COLORS = {
    'ink': '#24282D', 'muted': '#454B52', 'outline': '#526C7E',
    'blue': '#4DAFD7', 'blue_ink': '#327F9F', 'blue_fill': '#E8F5FC',
    'mint': '#71BE9B', 'mint_fill': '#EAF8F1', 'mint_mid': '#D9F3E4',
    'success': '#287C61', 'failure': '#A7683E', 'failure_fill': '#FEF1E5',
    'unknown': '#697B8D', 'gray': '#AEB6BE', 'gray_fill': '#F3F4F5',
    'ivory_fill': '#FBF9F2', 'ivory_edge': '#D8D0B9',
    'rose_fill': '#FFF2F7', 'rose_edge': '#DDB5CB', 'rose_ink': '#9B6483',
    'violet_fill': '#F1EEFD', 'violet_edge': '#A18ABD', 'violet_ink': '#80669F',
    'neutral_fill': '#FBFCFE', 'neutral_edge': '#CED9E2',
    'grid': '#DDE4E9', 'white': '#FFFFFF',
}
MACOS_FONTS = Path('/System/Library/Fonts/Supplemental')
ARIAL_FILES = ['Arial.ttf', 'Arial Bold.ttf', 'Arial Italic.ttf', 'Arial Bold Italic.ttf']
ARIAL_AVAILABLE = None  # set by configure_matplotlib


def register_arial() -> bool:
    """Register Arial from the macOS system fonts, else rely on any installed Arial.

    Returns whether Arial is available. Without it, Matplotlib falls back to
    DejaVu Sans and the figures differ from the paper's files.
    """
    from matplotlib import font_manager
    for name in ARIAL_FILES:
        path = MACOS_FONTS / name
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    available = any(entry.name == 'Arial' for entry in font_manager.fontManager.ttflist)
    if not available:
        warnings.warn('Arial is not installed; using DejaVu Sans. Figures will render, '
                      'but their SVG/PDF bytes will differ from the paper.', stacklevel=2)
    return available


def configure_matplotlib(font_size=8.5):
    global ARIAL_AVAILABLE
    import matplotlib
    ARIAL_AVAILABLE = register_arial()
    matplotlib.rcParams.update({
        'font.family': ['Arial', 'DejaVu Sans'], 'font.size': font_size,
        'text.color': COLORS['ink'], 'axes.labelcolor': COLORS['ink'],
        'xtick.color': COLORS['muted'], 'ytick.color': COLORS['muted'],
        'axes.edgecolor': COLORS['gray'], 'axes.linewidth': .65,
        'grid.color': COLORS['grid'], 'grid.linewidth': .45,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'lines.solid_capstyle': 'round', 'figure.facecolor': COLORS['white'],
        'axes.facecolor': COLORS['white'],
    })


def check_layout(violations) -> None:
    """Fail on layout-check violations; with a fallback font, only warn.

    The containment and overlap checks are tuned to Arial's metrics.
    """
    if not violations:
        return
    if ARIAL_AVAILABLE:
        raise AssertionError(violations)
    warnings.warn(f'layout checks with the fallback font: {violations}', stacklevel=2)


def save_previews(pdf_path: Path, stem_path: Path, resolutions=((240, ''), (96, '.paper-scale'))) -> bool:
    """PNG previews of the PDF with Poppler's pdftoppm, if installed."""
    import shutil
    import subprocess
    if shutil.which('pdftoppm') is None:
        print(f'  pdftoppm not found; skipping PNG previews of {pdf_path.name}')
        return False
    for dpi, suffix in resolutions:
        subprocess.run(['pdftoppm', '-r', str(dpi), '-png', '-singlefile', str(pdf_path),
                        str(stem_path) + suffix], check=True)
    return True
