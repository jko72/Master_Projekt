"""Headless Rangeview figures and circular detail selection for residual analysis."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from scipy.ndimage import label


GT = (['#000000', '#434950', '#37ce87', '#888888'], ['Leer', 'Statisch', 'Bewegt', 'Ignoriert'])
ERROR = (['#000000', '#42474e', '#38cd82', '#f1454f', '#ffad45', '#777777'],
         ['Leer', 'TN', 'TP', 'FP', 'FN', 'Ignoriert'])
VALIDITY = (['#000000', '#cc70f6', '#53b5ef', '#e1d8ad'], ['Leer', 'Nur Current', 'Nur History', 'Beide'])
TRANSITIONS = (['#000000', '#42474e', '#39d58c', '#f4aa43', '#5bcaff', '#f1454f'],
               ['Leer / ignoriert', 'Unverändert', 'FN → TP', 'TP → FN', 'FP → TN', 'TN → FP'])
HYPOTHESES = (['#000000', '#41d585', '#469af6', '#ffaa3d', '#fb434d', '#ce79f1', '#62666e', '#a7a7a7'],
              ['Leer', 'H1', 'H2', 'H3', 'H4', 'Kein gültiger Vergleich', 'Übrige', 'Ignoriert'])
AGREEMENT = (['#000000', '#535e64', '#50bfff', '#51dc93', '#f3445a'],
             ['Leer / ignoriert', 'Beide richtig', 'Nur A richtig', 'Nur C richtig', 'Beide falsch'])


@dataclass(frozen=True)
class Panel:
    title: str
    image: np.ndarray
    palette: object
    limits: tuple[float, float] | None = None
    units: str = ''


def continuous(title, values, cmap, bounds, units='', valid=None, invalid='#000000'):
    image = np.ma.masked_invalid(values) if valid is None else np.ma.masked_where(~valid, values)
    colors = matplotlib.colormaps[cmap].with_extremes(bad=invalid)
    return Panel(title, image, colors, bounds, units)


def crop(image, bounds):
    if bounds is None:
        return image
    y0, y1, x0, width = bounds
    return image[y0:y1][:, (x0 + np.arange(width)) % image.shape[1]]


def tight_bounds(rows, cols, shape, padding):
    h, w = shape
    cols = np.unique(cols)
    gap = np.diff(np.r_[cols, cols[0]+w])
    seam = int(np.argmax(gap))
    start = int(cols[(seam+1) % len(cols)])
    span = int(w-gap[seam]+1)
    side = max(padding, (48-span+1)//2)
    y0, y1 = int(rows.min()), int(rows.max())+1
    return (max(0, y0-padding), min(h, y1+padding), (start-side) % w, min(w, span+2*side))


def components(mask):
    """Largest 8-connected regions, treating azimuth as a circle."""
    ids, count = label(mask, structure=np.ones((3, 3), bool))
    parent = list(range(count+1))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for row in np.flatnonzero(mask[:, 0]):
        for other in range(max(0, row-1), min(mask.shape[0], row+2)):
            if mask[other, -1]:
                a, b = root(ids[row, 0]), root(ids[other, -1])
                if a != b:
                    parent[b] = a
    merged = np.asarray([root(i) for i in range(count+1)])[ids]
    sizes = np.bincount(merged.ravel(), minlength=count+1)
    sizes[0] = 0
    for i in np.argsort(-sizes, kind='stable')[:5]:
        if sizes[i]:
            yield np.where(merged == i)


def select_rois(data, settings, arm='A'):
    gt = data['gt']
    if f'{arm}_full_errors' not in data:
        return []
    errors = data[f'{arm}_full_errors']
    hmap, transitions = data[f'{arm}_hypotheses'], data[f'{arm}_transitions']
    objects = []
    # SemanticKITTI instance IDs permit a fixed crop across consecutive scans.
    for instance in np.unique(data['instance'][gt == 1]):
        if instance > 0:
            rc = np.where((data['instance'] == instance) & (gt == 1))
            objects.append((f'Bewegte Instanz {instance}', int(instance), rc))
    objects.sort(key=lambda c: -len(c[2][0]))
    sources = [('Zusammenhängende False Positives', errors == 3), ('History verbessert bewegte Punkte', transitions == 1),
               ('Zusammenhängende False Negatives', errors == 4), ('History verschlechtert bewegte Punkte', transitions == 2),
               ('Schwaches Residual und korrekte Bewegung (H1)', hmap == 1),
               ('Starkes Residual und übersehene Bewegung (H3)', hmap == 3),
               ('Schwaches Residual und History-Fehlalarm (H4)', hmap == 4)]
    if int(data['frame']) == 3246:
        sources = sources[2:4]+sources[:2]+sources[4:]
    candidates = objects[:1]
    tails = []
    for reason, mask in sources:
        groups = [coords for coords in components(mask) if len(coords[0]) >= 5]
        candidates.extend((reason, 0, coords) for coords in groups[:1])
        tails.extend((reason, 0, coords) for coords in groups[1:])
    candidates.extend(objects[1:]+tails)
    if not candidates:
        candidates.extend(('Zusammenhängende bewegte Ground Truth', 0, rc) for rc in components(gt == 1))
    rois, coverage = [], np.zeros(gt.shape, bool)
    for reason, instance, (rows, cols) in candidates:
        _, _, start, span = tight_bounds(rows, cols, gt.shape, padding=0)
        if span > 420:
            w = gt.shape[1]
            bins = np.bincount(cols, minlength=w)
            scores = sum(np.roll(bins, -offset) for offset in range(220))
            start = int(np.argmax(scores))
            keep = ((cols-start) % w) < 220
            rows, cols = rows[keep], cols[keep]
        if coverage[rows, cols].mean() >= .75:
            continue
        bounds = tight_bounds(rows, cols, gt.shape, int(settings['roi_padding']))
        y0, y1, x0, width = bounds
        coverage[y0:y1, (x0+np.arange(width)) % gt.shape[1]] = True
        rois.append(dict(reason=reason, instance=instance, bounds=bounds, source_pixels=len(rows)))
        if len(rois) >= int(settings['rois_per_frame']):
            break
    if len(rois) < int(settings['rois_per_frame']):
        # A compact inset can show two different causes inside one broad FP region.
        fp = errors == 3
        inset_masks = [('Detail · History-Fehlalarme mit schwachem Residual', hmap == 4),
                       ('Detail · starke Residuals bei Fehlalarmen', fp & data['residual_high']),
                       ('Detail · Fehlalarme ohne belegtes History-Pixel', fp & ~data['history_valid']),
                       ('Detail · History verschlechtert bewegte Punkte', transitions == 2)]
        for reason, mask in inset_masks:
            if mask.sum() < 5:
                continue
            y, x = np.where(mask)
            width = gt.shape[1]
            bins = np.bincount(x, minlength=width)
            start = int(np.argmax(sum(np.roll(bins, -offset) for offset in range(28))))
            keep = ((x-start) % width) < 28
            if keep.sum() < 5:
                continue
            bounds = tight_bounds(y[keep], x[keep], gt.shape, padding=5)
            if any(bounds == roi['bounds'] for roi in rois):
                continue
            rois.append(dict(reason=reason, instance=0, bounds=bounds, source_pixels=int(keep.sum())))
            if len(rois) >= int(settings['rois_per_frame']):
                break
    return rois


def clip_bounds(frames, rois, center, arm):
    if not rois:
        return None
    # For static cases retain all selected recurring FP regions. For moving
    # cases follow the dominant instance when it is labeled across the clip.
    reference = rois[:2] if not (frames[center]['gt'] == 1).any() else rois[:1]
    h, w = frames[center]['gt'].shape
    rows, cols = [], []
    for roi in reference:
        y0, y1, x0, span = roi['bounds']
        rows.extend((y0, y1-1))
        cols.extend((x0+np.arange(span)) % w)
        if instance := roi['instance']:
            for data in frames.values():
                y, x = np.where((data['instance'] == instance) & (data['gt'] == 1))
                rows.extend(y)
                cols.extend(x)
        else:
            for data in frames.values():
                for y, x in components(data[f'{arm}_full_errors'] == 3):
                    in_x = ((x-x0+10) % w) < span+20
                    if np.any(in_x & (y >= y0-3) & (y < y1+3)):
                        rows.extend(y)
                        cols.extend(x)
    return tight_bounds(np.asarray(rows), np.asarray(cols), (h, w), padding=3)


def base_panels(data, settings):
    rmax = float(settings['range_max_m'])
    difference = float(settings['difference_max_m'])
    r = dict(
        now=continuous('Current-Range', data['current_range_m'], 'viridis', (0, rmax), 'm', data['current_valid']),
        past=continuous('History-Range · ego-kompensiert', data['history_range_m'], 'viridis', (0, rmax),
                        'm', data['history_valid']),
        distance=continuous('Absolute Range-Differenz · blaugrau = ungültig', data['absolute_difference_m'],
                            'inferno', (0, difference), 'm', invalid='#4b6597'),
        residual=continuous('MF-MOS-Residual · 2–50 m · blaugrau = ungültig', data['mfmos_residual'], 'magma',
                            (0, float(settings['residual_max'])), '|Δr|/r', data['residual_valid'], '#4b6597'),
        validity=Panel('Gültigkeit nach MF-MOS-Rangefilter', data['residual_validity'], VALIDITY),
        gt=Panel('Ground Truth · sichtbarer Punkt', np.where(data['current_valid'],
                  np.where(data['gt'] < 0, 3, data['gt']+1), 0), GT))
    for arm in ('A', 'C', 'B', 'Alt'):
        if f'{arm}_full_probability' not in data:
            continue
        r[arm+'_full'] = continuous(f'{arm} · P(bewegt) · korrekte History', data[f'{arm}_full_probability'],
                                    'cividis', (0, 1), 'P', data['current_valid'])
        r[arm+'_masked'] = continuous(f'{arm} · P(bewegt) · maskierte History', data[f'{arm}_mask_history_probability'],
                                      'cividis', (0, 1), 'P', data['current_valid'])
        r[arm+'_delta'] = continuous(f'{arm} · ΔP korrekt minus maskiert', data[arm+'_delta_probability'],
                                     'coolwarm', (-1, 1), 'ΔP', data['current_valid'])
        r[arm+'_pred'] = Panel(f'{arm} · binäre Vorhersage',
                              np.where(data['current_valid'], data[arm+'_full_prediction'].astype(np.uint8)+1, 0), GT)
        r[arm+'_errors'] = Panel(f'{arm} · Fehler mit korrekter History', data[f'{arm}_full_errors'], ERROR)
        r[arm+'_transitions'] = Panel(f'{arm} · Änderungen maskiert → korrekt',
                                     np.where(data['gt'] >= 0, data[arm+'_transitions']+1, 0), TRANSITIONS)
        r[arm+'_hypotheses'] = Panel(f'{arm} · Residual und Modellentscheidung', data[arm+'_hypotheses'], HYPOTHESES)
    if 'A_full' in r and 'C_full' in r:
        aa, cc = (data[key+'_full_prediction'] == data['gt'] for key in ('A', 'C'))
        r['agreement'] = Panel('A und C · räumlicher Entscheidungsvergleich',
                               np.where(data['gt'] >= 0, np.where(aa, np.where(cc, 1, 2), np.where(cc, 3, 4)), 0),
                               AGREEMENT)
    return r


def draw(ax, panel, bounds=None, *, title=True):
    values = crop(panel.image, bounds)
    if panel.limits is None:
        colors, labels = panel.palette
        artist = ax.imshow(values, origin='upper', aspect='auto', interpolation='nearest',
                           cmap=ListedColormap(colors), vmin=-.5, vmax=len(colors)-.5)
    else:
        limits = panel.limits
        kwargs = {'norm': TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)} if limits == (-1, 1) else dict(
            vmin=limits[0], vmax=limits[1])
        artist = ax.imshow(values, origin='upper', aspect='auto', interpolation='nearest', cmap=panel.palette, **kwargs)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(panel.title, fontsize=9, loc='left', pad=3)
    return artist


def legend(ax, fig, artist, panel):
    if panel.limits:
        bar = fig.colorbar(artist, cax=ax, ticks=np.linspace(*panel.limits, 3))
        ax.set_title(panel.units, fontsize=7, loc='left')
        bar.ax.tick_params(labelsize=7)
    else:
        ax.axis('off')
        colors, labels = panel.palette
        ax.legend([Line2D([0], [0], color=c, lw=4) for c in colors], labels, loc='center left',
                  frameon=False, handlelength=1, borderaxespad=0, fontsize=7, ncol=1 if len(labels) <= 5 else 2)


def figure(path, title, panels, settings, bounds=None, columns=1):
    n = (len(panels)+columns-1)//columns
    fig = plt.figure(figsize=(16 if bounds is None else 15, 1.26*n+.6 if bounds is None else 2.45*n+.7),
                     layout='constrained')
    grid = fig.add_gridspec(n, columns*3, width_ratios=[21, .22, 3.4]*columns)
    for i, panel in enumerate(panels):
        row, col = divmod(i, columns)
        ax = fig.add_subplot(grid[row, col*3])
        artist = draw(ax, panel, bounds)
        slot = col*3+1
        legend(fig.add_subplot(grid[row, slot] if panel.limits else grid[row, slot:col*3+3]), fig, artist, panel)
    fig.suptitle(title, x=.015, ha='left', fontsize=13)
    fig.savefig(path, dpi=int(settings['dpi']), facecolor='white')
    plt.close(fig)


def roi_overview(path, title, data, panel, settings):
    fig, ax = plt.subplots(figsize=(16, 2.0), layout='constrained')
    draw(ax, panel, title=False)
    width = data['gt'].shape[1]
    for i, (y0, y1, x0, span) in enumerate(data['roi_bounds'], 1):
        ink = ['#31e3ff', '#fc7845', '#ffef66', '#e124ff'][(i-1) % 4]
        segments = [(x0, min(span, width-x0))]
        if x0+span > width:
            segments.append((0, x0+span-width))
        for x, length in segments:
            ax.add_patch(Rectangle((x-.5, y0-.5), length, y1-y0, fill=False, edgecolor=ink, linewidth=1.5))
            ax.text(x+3, y0+1, str(i), va='top', color=ink, fontsize=10, backgroundcolor='black')
    ax.set_title(title, loc='left')
    fig.savefig(path, dpi=int(settings['dpi']))
    plt.close(fig)


def render_frame(output, sequence, frame, data, settings):
    p = base_panels(data, settings)
    title = f'Sequenz {sequence} · Current {frame:06d} · History {int(data["history_frame"]):06d}'
    def make(name, keys, crop_bounds=None):
        figure(output/name, title, [p[key] for key in keys], settings, crop_bounds, 2 if crop_bounds is not None else 1)

    make('geometry.png', ('now', 'past', 'distance', 'residual', 'validity', 'gt'))
    if 'A_full' in p:
        make('model_A_history_effect.png', ('now', 'residual', 'gt', 'A_full', 'A_masked', 'A_delta',
                                            'A_errors', 'A_transitions'))
    if 'agreement' in p:
        make('model_comparison.png', ('now', 'residual', 'gt', 'A_full', 'C_full', 'A_errors', 'C_errors', 'agreement'))
    hkeys = [f'{arm}_hypotheses' for arm in ('A', 'C') if f'{arm}_hypotheses' in p]
    if hkeys:
        make('residual_model_comparison.png', ('now', 'residual', 'gt', *hkeys))
    if 'roi_bounds' not in data:
        return
    refs = [key for arm in ('B', 'Alt') if f'{arm}_full' in p for key in (arm+'_full', arm+'_errors')]
    if refs:
        make('optional_model_comparison.png', ('now', 'gt', *refs))
    roi_overview(output/'overview_rois.png', title, data, p['now'], settings)
    keys = ('now', 'past', 'residual', 'gt', 'A_full', 'C_full', 'A_delta', 'A_errors', 'C_errors', 'A_hypotheses')
    for i, bounds in enumerate(data['roi_bounds'], 1):
        figure(output/f'roi_{i:02d}.png', f'{title} · Ausschnitt {i} · {data["roi_reasons"][i-1]}',
               [p[k] for k in keys if k in p], settings, bounds, 2)


def render_clip(output, sequence, center, frames, bounds, settings):
    labels = ('Current Range', 'MF-MOS-Residual', 'Ground Truth', 'A · Vorhersage', 'C · Vorhersage', 'A · Fehler')
    keys = ('now', 'residual', 'gt', 'A_pred', 'C_pred', 'A_errors')
    fig, axes = plt.subplots(len(frames), len(keys), figsize=(17, 1.25*len(frames)+.7), layout='constrained', squeeze=False)
    for i, (frame, data) in enumerate(frames.items()):
        p = base_panels(data, settings)
        for j, key in enumerate(keys):
            ax = axes[i, j]
            if key in p:
                draw(ax, p[key], bounds, title=False)
            else:
                ax.set_axis_off()
            if i == 0:
                ax.set_title(labels[j], fontsize=9, loc='left')
        axes[i, 0].set_ylabel(f'{frame:06d} ({frame-center:+d})', rotation=0, labelpad=35, va='center', fontsize=8)
    fig.suptitle(f'Sequenz {sequence} · Clip um {center:06d} · Fester Rangeview-Ausschnitt', fontsize=13)
    fig.supxlabel(f'Range 0–{settings["range_max_m"]} m · Residual 0–{settings["residual_max"]} · '
                  'Blaugrau = Residual ungültig · Grün = bewegt bzw. TP · Rot = FP · Orange = FN',
                  fontsize=9)
    fig.savefig(output/'clip_overview.png', dpi=int(settings['dpi']), facecolor='white')
    plt.close(fig)


def render_all(output, sequence, frames, clips, settings):
    for frame, data in frames.items():
        directory = Path(output)/f'frame_{frame:06d}'
        directory.mkdir(parents=True, exist_ok=True)
        render_frame(directory, sequence, frame, data, settings)
        if frame in clips:
            ids = clips[frame]
            bounds = data.get('clip_bounds')
            render_clip(directory, sequence, frame, {i: frames[i] for i in ids}, bounds, settings)
