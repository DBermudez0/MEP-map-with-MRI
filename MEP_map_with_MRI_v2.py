"""
=============================================================================
Implementation of Machine Learning Classification for Motor Evoked Potential
acquired through Transcranial Magnetic Stimulation
=============================================================================

Modified for classification of MEP data obtained from neuronavigated TMS and
mapping of contour classification onto MRI by Dalton H Bermudez.

Modes
-----
  2D  : (original) SVM decision map over one sagittal/coronal slice of a .nii
  3D  : (original) SVM decision map over a 2D screenshot of a 3D brain render
  T1  : (new) full 3D pipeline on a T1-weighted volume:
          1. skull-strips the T1w volume and reconstructs the cortical surface
          2. maps the navigator coordinates (CSV columns 1-3) into MRI space,
             using the navigator's normalized-discrete-map screenshot as the
             visual reference for picking the right coordinate convention
          3. projects every stimulation site onto the cortical surface and
             draws the measured MEPs (CSV columns 4 and 5) on it
          4. trains the RBF-SVM in 3D and paints its continuous decision map
             onto the reconstructed surface (one panel per muscle)
          5. right-click (or press P) anywhere on the surface: the script
             infers the MEP amplitude at that spot from the SVM map calibrated
             against the measured points and prints it, together with the MRI
             coordinates of the spot, in the figure.

Start code (interactive, same as before):
  >>> import MEP_map_with_MRI as MEP_soft
  >>> MEP_soft.MEP_map_with_MRI()

or non-interactive T1 mode from a shell:
  python MEP_map_with_MRI.py --t1 T1.nii --csv 001-U-POST.csv \
         --nav-image Normalized_Discritize_Map_001_U_Post.PNG \
         --thresh-hand 0.2 --thresh-muscle2 0.2

Requirements: numpy pandas scipy scikit-learn scikit-image nibabel pyvista
              matplotlib pillow
"""

import os
import sys
import glob
import json
import argparse
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Defaults (edit here or override from the command line)
# ---------------------------------------------------------------------------
MUSCLE_NAMES = ("Hand", "Forearm")    # CSV column 4 and column 5
BLANK_AS_ZERO = True    # blank MEP cell = stimulated but no MEP (0 uV).
                        # Set False to drop blank rows like the original code.
SVM_C = 0.025           # original classifier (used by the 2D/3D modes)
SVM_GAMMA = "auto"
# T1 mode: with C=0.025 and ~15-30 % MEP+ sites the SVM predicts "no MEP"
# everywhere (5-fold balanced accuracy 0.50 on 001-U-POST), so the 3D map
# uses a class-balanced SVM. --original-svm restores C=0.025/gamma='auto'.
T1_SVM_C = 1.0
T1_SVM_GAMMA = 1.0
T1_CLASS_WEIGHT = "balanced"
HEATMAP_RADIUS_MM = 10.0   # paint the heat map only within this distance of
                           # a stimulated site (no blind extrapolation)
RESIDUAL_SIGMA_MM = 4.0    # spatial scale for the local correction from the
                           # measured points in the MEP inference
CLICK_WITH_LEFT_BUTTON = False   # False: right-click or "P" key picks a spot


# ===========================================================================
# Shared helpers
# ===========================================================================
def load_mep_csv(path, blank_as_zero=BLANK_AS_ZERO):
    """Read a navigator export: x, y, z, MEP muscle 1, MEP muscle 2.

    Returns coords (N,3) float and meps (N,2) float (NaN = missing when
    blank_as_zero is False).
    """
    df = pd.read_csv(path, header=None, skipinitialspace=True,
                     na_values=["-", "", " "], keep_default_na=True,
                     usecols=range(5))
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=[0, 1, 2]).reset_index(drop=True)   # header/blank
    coords = df.iloc[:, 0:3].to_numpy(float)
    meps = df.iloc[:, 3:5].to_numpy(float)
    if blank_as_zero:
        meps = np.nan_to_num(meps, nan=0.0)
    return coords, meps


def muscle_dataset(coords, meps, col):
    """Rows with a value for this muscle, normalized MEP (MEP / max)."""
    ok = ~np.isnan(meps[:, col])
    amp = meps[ok, col]
    norm = amp / np.max(amp)
    return np.where(ok)[0], coords[ok], amp, norm


def ask_threshold(norm, label, preset=None):
    """Same threshold prompt as the original script (MEP/max >= thr -> 1)."""
    lo = round(float(np.min(norm)), 2)
    if preset is not None:
        return float(preset)
    while True:
        try:
            thr = float(input('Input a Threshold value between ' + str(lo) +
                              ' and 1 (for ' + label + '): '))
        except ValueError:
            thr = -1
        if lo < thr < 1:
            return thr
        print('Input Threshold must be between ' + str(lo) + ' and 1')


def binarize(norm, thr):
    return (norm >= thr).astype(int)


def make_classifier(C=SVM_C, gamma=SVM_GAMMA, class_weight=None):
    from sklearn.svm import SVC
    # gamma influences the level of background intensity and C the weighting
    # applied to each class (original comment)
    return SVC(kernel="rbf", gamma=gamma, C=C, class_weight=class_weight)


def _imresize(arr, size, interp="bilinear"):
    """Drop-in for the removed scipy.misc.imresize (bytescale + resize)."""
    from PIL import Image
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = a.astype(float)
        rng = a.max() - a.min()
        a = ((a - a.min()) / (rng if rng else 1) * 255).round().astype(np.uint8)
    res = {"bilinear": Image.BILINEAR, "nearest": Image.NEAREST,
           "bicubic": Image.BICUBIC}[interp]
    return np.asarray(Image.fromarray(a).resize((size[1], size[0]), res))


# ===========================================================================
# T1 pipeline: skull strip + surfaces
# ===========================================================================
class T1Brain:
    """T1w volume in RAS-canonical orientation with brain/head surfaces."""

    def __init__(self, t1_path, brain_mask_path=None, verbose=True):
        import nibabel as nib
        self.path = t1_path
        native = nib.load(t1_path)
        self.native_affine = native.affine
        can = nib.as_closest_canonical(native)
        self.data = can.get_fdata(dtype=np.float32)
        self.affine = can.affine                 # canonical voxel -> RAS mm
        self.inv_affine = np.linalg.inv(self.affine)
        self.zooms = np.array(can.header.get_zooms()[:3], float)
        self.verbose = verbose
        self.brain_mask_path = brain_mask_path
        self._log('T1 loaded: %s  shape %s  voxel %s mm  orientation %s'
                  % (os.path.basename(t1_path), self.data.shape,
                     tuple(np.round(self.zooms, 2)),
                     ''.join(nib.aff2axcodes(native.affine))))

    def _log(self, s):
        if self.verbose:
            print(s)

    # ---- coordinates -----------------------------------------------------
    def vox2ras(self, v):
        v = np.atleast_2d(v)
        return v @ self.affine[:3, :3].T + self.affine[:3, 3]

    def ras2vox(self, w):
        w = np.atleast_2d(w)
        return w @ self.inv_affine[:3, :3].T + self.inv_affine[:3, 3]

    def ras2native_vox(self, w):
        inv = np.linalg.inv(self.native_affine)
        w = np.atleast_2d(w)
        return w @ inv[:3, :3].T + inv[:3, 3]

    # ---- segmentation ----------------------------------------------------
    def skull_strip(self):
        """Morphological skull strip -> self.head_mask, self.brain_mask.

        Head = Otsu foreground. Brain = GM/WM intensity band, eroded to cut
        the bridges to scalp/marrow/dura, largest component, grown back and
        hole-filled. Pass --brain-mask (e.g. BET/FreeSurfer brainmask) to
        override it with an external segmentation.
        """
        import nibabel as nib
        from scipy import ndimage as ndi
        from skimage.filters import threshold_otsu

        d = ndi.gaussian_filter(self.data, 1.0)
        t_fg = threshold_otsu(d[d > np.percentile(d, 5) + 1e-3])
        head = ndi.binary_closing(d > 0.5 * t_fg, iterations=2)
        head = ndi.binary_fill_holes(head)
        lab, _ = ndi.label(head)
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        self.head_mask = lab == np.argmax(sizes)

        if self.brain_mask_path:
            m = nib.as_closest_canonical(nib.load(self.brain_mask_path))
            brain = m.get_fdata() > 0.5
            if brain.shape != self.data.shape:
                raise ValueError('brain mask grid does not match the T1 grid')
            self._log('Using external brain mask: ' + self.brain_mask_path)
        else:
            tissue = d[self.head_mask]
            t_tis = threshold_otsu(tissue)
            wm = np.median(d[self.head_mask & (d > t_tis)])   # bright tissue
            self.wm_level = wm
            band = (d > 0.55 * wm) & (d < 1.25 * wm) & self.head_mask
            st = ndi.generate_binary_structure(3, 1)
            n_er = int(round(4 / self.zooms.mean()))
            core = ndi.binary_erosion(band, structure=st, iterations=n_er)
            lab, _ = ndi.label(core)
            sizes = np.bincount(lab.ravel()); sizes[0] = 0
            core = lab == np.argmax(sizes)
            brain = ndi.binary_dilation(core, structure=st,
                                        iterations=n_er + 1)
            brain &= d > 0.35 * wm
            brain = ndi.binary_closing(brain, iterations=3)
            brain = ndi.binary_fill_holes(brain)
        self.brain_mask = brain
        if not hasattr(self, 'wm_level'):
            self.wm_level = np.median(d[brain])
        self._log('Skull strip: brain volume %.0f cc'
                  % (brain.sum() * np.prod(self.zooms) / 1000))
        return brain

    def skull_stripped_volume(self):
        return np.where(self.brain_mask, self.data, 0)

    # ---- surfaces --------------------------------------------------------
    def _mc(self, vol, level, step=1):
        import pyvista as pv
        from skimage import measure
        verts, faces, _, _ = measure.marching_cubes(vol, level,
                                                    step_size=step)
        verts = self.vox2ras(verts)
        faces = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
        mesh = pv.PolyData(verts, faces)
        return mesh.connectivity('largest').extract_surface()

    def build_surfaces(self, decimate=0.5):
        """Head (scalp) surface and gyral brain surface in RAS mm."""
        from scipy import ndimage as ndi
        self.head_surf = self._mc(
            ndi.gaussian_filter(self.head_mask.astype(np.float32), 2.0),
            0.5, step=2).compute_normals(auto_orient_normals=True)

        # gyral (pial-like) surface: GM/CSF boundary of the skull-stripped T1
        vol = ndi.gaussian_filter(self.skull_stripped_volume(), 0.8)
        level = 0.6 * self.wm_level
        brain = self._mc(vol, level, step=1)
        if decimate:
            brain = brain.triangulate().decimate(decimate)
        brain = brain.smooth_taubin(n_iter=30, pass_band=0.1)
        brain = brain.compute_normals(auto_orient_normals=True,
                                      split_vertices=False)
        # MRI texture: T1 intensity 2 mm under the surface (like the
        # navigator's peeled "curvilinear" view)
        from scipy.ndimage import map_coordinates
        p_in = brain.points - 2.0 * brain.point_data['Normals']
        tex = map_coordinates(self.data, self.ras2vox(p_in).T, order=1)
        brain.point_data['T1'] = tex
        self.brain_surf = brain
        self._log('Surfaces: brain %d vertices, head %d vertices'
                  % (brain.n_points, self.head_surf.n_points))

        # signed distance to scalp (mm, + inside) for coordinate scoring
        din = ndi.distance_transform_edt(self.head_mask, sampling=self.zooms)
        dout = ndi.distance_transform_edt(~self.head_mask,
                                          sampling=self.zooms)
        self.scalp_sdf = (din - dout).astype(np.float32)

        # navigator-style "peeled" curvilinear surface (scalp - 18 mm)
        peel = self._mc(self.scalp_sdf, 18.0 / self.zooms.mean(), step=1)
        peel.point_data['T1'] = map_coordinates(
            self.data, self.ras2vox(peel.points).T, order=1)
        self.peel_surf = peel.compute_normals(auto_orient_normals=True)

    def scalp_depth(self, ras):
        from scipy.ndimage import map_coordinates
        return map_coordinates(self.scalp_sdf, self.ras2vox(ras).T, order=1,
                               mode='nearest')


# ===========================================================================
# Navigator coordinates -> MRI space
# ===========================================================================
def _candidate_transforms(brain, coords):
    """Every common navigator convention (axis order x sign x origin).

    Each candidate is a 4x4 matrix M with  RAS_mm = M @ [x, y, z, 1].
    Origins tried: corner of the scanned field of view, corner of the volume
    (both mm from a corner, as most navigators export), and the scanner
    world frame in RAS or LPS.
    """
    import itertools
    shape = np.array(brain.data.shape)
    nz = np.argwhere(brain.data > 0)
    fov_lo, fov_hi = nz.min(0), nz.max(0)
    corners = {'FOV corner': (fov_lo, fov_hi),
               'volume corner': (np.zeros(3), shape - 1)}
    cands = []
    for perm in itertools.permutations(range(3)):
        P = np.zeros((3, 3))
        for k in range(3):
            P[k, perm[k]] = 1           # canonical axis k  <- CSV column
        for signs in itertools.product([1, -1], repeat=3):
            S = np.diag(signs)
            for oname, (lo, hi) in corners.items():
                org = np.where(np.array(signs) > 0, lo, hi).astype(float)
                V = np.eye(4)            # CSV mm -> canonical voxel
                V[:3, :3] = S @ P / brain.zooms[:, None]
                V[:3, 3] = org
                M = brain.affine @ V
                cands.append(dict(M=M, perm=perm, signs=signs, origin=oname))
            W = np.eye(4)                # CSV already world mm
            W[:3, :3] = S @ P
            cands.append(dict(M=W, perm=perm, signs=signs,
                              origin='scanner world'))
    return cands


def apply_transform(M, coords):
    return coords @ M[:3, :3].T + M[:3, 3]


def rank_transforms(brain, coords, top=6):
    """Score candidates: a navigated session lies on a smooth shell at a
    near-constant depth from the scalp, over the upper half of the head."""
    shape = np.array(brain.data.shape)
    hv = brain.vox2ras(np.argwhere(brain.head_mask)[::50])
    h_lo, h_hi = hv.min(0), hv.max(0)
    h_c, h_half = (h_lo + h_hi) / 2, (h_hi - h_lo) / 2
    out = []
    for c in _candidate_transforms(brain, coords):
        ras = apply_transform(c['M'], coords)
        vox = brain.ras2vox(ras)
        if not np.all((vox >= 0) & (vox <= shape - 1)):
            continue
        dep = brain.scalp_depth(ras)
        if not (-40 < np.mean(dep) < 30):
            continue
        rel = (ras.mean(0) - h_c) / h_half
        # prior for a motor map: over the upper head, central in A-P
        c['motor_prior'] = bool(rel[2] > 0.35 and abs(rel[1]) < 0.35 and
                                abs(rel[0]) < 0.8)
        c['depth_mean'], c['depth_std'] = float(np.mean(dep)), float(np.std(dep))
        c['score'] = c['depth_std'] + 0.02 * abs(c['depth_mean']) + \
            (0 if c['motor_prior'] else 100)
        out.append(c)
    out.sort(key=lambda c: c['score'])
    return out[:top]


def describe_transform(c):
    ax = 'RAS'
    parts = []
    for k in range(3):
        col = c['perm'][k]
        sgn = '+' if c['signs'][k] > 0 else '-'
        parts.append('CSV col%d -> %s%s' % (col + 1, sgn, ax[k]))
    return ', '.join(parts) + ' | origin: ' + c['origin']


def project_to_cortex(brain, ras, surf=None):
    """Project stimulation sites onto the brain surface along the inward
    scalp normal (ray cast); falls back to the closest surface point."""
    from scipy.spatial import cKDTree
    head = brain.head_surf
    _, hidx = cKDTree(head.points).query(ras)
    normals = head.point_data['Normals'][hidx]
    surf = brain.brain_surf if surf is None else surf
    tree = cKDTree(surf.points)
    proj = np.empty_like(ras)
    for i, (p, n) in enumerate(zip(ras, normals)):
        o = p + 60 * n
        pts, _ = surf.ray_trace(o, p - 120 * n)
        if len(pts):    # VTK does not sort hits: take the one nearest origin
            proj[i] = pts[np.argmin(np.linalg.norm(pts - o, axis=1))]
        else:
            proj[i] = surf.points[tree.query(p)[1]]
    return proj


def _patch_camera(brain, ras, dist=330):
    from scipy.spatial import cKDTree
    head = brain.head_surf
    _, hidx = cKDTree(head.points).query(ras)
    n = head.point_data['Normals'][hidx].mean(0)
    n /= np.linalg.norm(n)
    c = ras.mean(0)
    up = np.array([0, 1.0, 0]) if abs(n[2]) > 0.8 else np.array([0, 0, 1.0])
    return [tuple(c + dist * n), tuple(c), tuple(up)]


def choose_transform(brain, coords, meps, nav_image=None, cache=None,
                     interactive=True, offset=None):
    """Pick the navigator->MRI transform.

    Reuses a saved transform (JSON next to the CSV) when available.
    Otherwise ranks the conventions, renders the top ones next to the
    navigator's normalized discrete map screenshot and lets the user pick
    the one that matches (default = best scoring).
    """
    if cache and os.path.exists(cache):
        with open(cache) as f:
            M = np.array(json.load(f)['csv_to_ras'])
        print('Using saved navigator->MRI transform: ' + cache)
        return M
    cands = rank_transforms(brain, coords)
    if not cands:
        raise RuntimeError('No coordinate convention puts the points on the '
                           'head; supply --transform with a 4x4 matrix.')
    print('\nCandidate navigator -> MRI coordinate conventions:')
    for i, c in enumerate(cands):
        print('  [%d] %s   (depth from scalp %.1f +/- %.1f mm)%s'
              % (i + 1, describe_transform(c), c['depth_mean'],
                 c['depth_std'], '' if c['motor_prior'] else
                 '  [outside usual motor-map region]'))

    pick = 0
    if interactive:
        imgs = [_render_candidate(brain, apply_transform(c['M'], coords),
                                  meps) for c in cands]
        import matplotlib.pyplot as plt
        n = len(imgs) + (1 if nav_image else 0)
        cols = min(n, 4)
        rows = int(np.ceil(n / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows))
        axs = np.atleast_1d(axs).ravel()
        k = 0
        if nav_image:
            from PIL import Image
            axs[0].imshow(Image.open(nav_image))
            axs[0].set_title('Navigator map (reference)', fontweight='bold')
            k = 1
        for i, im in enumerate(imgs):
            axs[k + i].imshow(im)
            axs[k + i].set_title('[%d] %s' % (i + 1, describe_transform(
                cands[i]).replace(', CSV', '\nCSV').replace(' | ', '\n')),
                fontsize=8)
        for a in axs:
            a.axis('off')
        fig.suptitle('Pick the convention whose stimulation pattern matches '
                     'the navigator map', fontsize=13)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.5)
        ans = input('Which candidate matches the navigator map? '
                    '[1-%d, enter = 1]: ' % len(cands)).strip()
        plt.close(fig)
        if ans.isdigit() and 1 <= int(ans) <= len(cands):
            pick = int(ans) - 1
    c = cands[pick]
    M = c['M'].copy()
    if offset is not None:
        M[:3, 3] += np.asarray(offset, float)
    print('Selected: ' + describe_transform(c))
    if cache:
        with open(cache, 'w') as f:
            json.dump({'csv_to_ras': M.tolist(),
                       'description': describe_transform(c),
                       't1': os.path.abspath(brain.path)}, f, indent=2)
        print('Saved transform to ' + cache + ' (delete it to choose again)')
    return M


def _render_candidate(brain, ras, meps, size=(520, 460)):
    import pyvista as pv
    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background('black')
    # same look as the navigator: peeled T1 surface, sites dropped onto it
    p.add_mesh(brain.peel_surf, scalars='T1', cmap='gray',
               show_scalar_bar=False)
    amp = meps[:, 0]
    pts = pv.PolyData(project_to_cortex(brain, ras, brain.peel_surf))
    pts['amp'] = np.where(amp > 0, amp, np.nan)
    p.add_mesh(pts, scalars='amp', cmap='autumn_r', nan_color='gray',
               render_points_as_spheres=True, point_size=11,
               show_scalar_bar=False)
    p.add_mesh(pv.Sphere(2.5, pts.points[0]), color='red')   # first CSV row
    p.camera_position = _patch_camera(brain, ras, 210)
    img = p.screenshot(return_img=True)
    p.close()
    return img


# ===========================================================================
# 3D classifier, heat map and MEP inference
# ===========================================================================
class MuscleMap:
    """RBF-SVM in 3D cortical coordinates + MEP inference for one muscle."""

    def __init__(self, name, pts, amp, norm, thr, C=T1_SVM_C,
                 gamma=T1_SVM_GAMMA, class_weight=T1_CLASS_WEIGHT,
                 sigma=RESIDUAL_SIGMA_MM):
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        from sklearn.isotonic import IsotonicRegression
        from scipy.spatial import cKDTree
        self.name, self.pts, self.amp, self.thr = name, pts, amp, thr
        self.y = binarize(norm, thr)
        self.C, self.gamma, self.sigma = C, gamma, sigma
        self.cw = class_weight
        self.scaler = StandardScaler().fit(pts)
        X = self.scaler.transform(pts)

        # test score exactly as before: 50/50 split, random_state=42
        self.score = np.nan
        if len(np.unique(self.y)) == 2:
            try:
                Xtr, Xte, ytr, yte = train_test_split(
                    X, self.y, test_size=.5, random_state=42, stratify=self.y)
            except ValueError:
                Xtr, Xte, ytr, yte = train_test_split(
                    X, self.y, test_size=.5, random_state=42)
            if len(np.unique(ytr)) == 2:
                self.score = self._clf().fit(Xtr, ytr).score(Xte, yte)
        else:
            raise ValueError('%s: threshold leaves only one class' % name)
        from sklearn.model_selection import cross_val_score, StratifiedKFold
        k = int(min(5, np.bincount(self.y).min()))
        self.bal_acc = float(cross_val_score(
            self._clf(), X, self.y, scoring='balanced_accuracy',
            cv=StratifiedKFold(k, shuffle=True, random_state=0)).mean()) \
            if k >= 2 else np.nan

        # map model on all points
        self.clf = self._clf().fit(X, self.y)
        s = self.clf.decision_function(X)
        self.iso = IsotonicRegression(out_of_bounds='clip').fit(s, amp)
        self.resid = amp - self.iso.predict(s)
        self.tree = cKDTree(pts)
        self.loo = self._leave_one_out()

    def _clf(self):
        return make_classifier(self.C, self.gamma, self.cw)

    # --- core inference ---------------------------------------------------
    def decision(self, ras):
        return self.clf.decision_function(
            self.scaler.transform(np.atleast_2d(ras)))

    def _infer(self, ras, s, iso, resid, pts):
        """MEP(x) = f(SVM score) + locally weighted residual of the measured
        points (shrinks to f(score) away from measurements)."""
        base = iso.predict(s)
        d2 = ((ras[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * self.sigma ** 2))
        corr = (w * resid[None, :]).sum(1) / (w.sum(1) + 1.0)
        return np.clip(base + corr, 0, None)

    def infer_mep(self, ras):
        ras = np.atleast_2d(ras)
        out = np.empty(len(ras))
        for i in range(0, len(ras), 20000):       # chunk large vertex sets
            r = ras[i:i + 20000]
            out[i:i + 20000] = self._infer(r, self.decision(r), self.iso,
                                           self.resid, self.pts)
        return out

    def _leave_one_out(self):
        """Honest error of the inference at measured sites (refits SVM)."""
        from sklearn.isotonic import IsotonicRegression
        from scipy.stats import spearmanr
        n = len(self.pts)
        pred = np.empty(n)
        X = self.scaler.transform(self.pts)
        for i in range(n):
            m = np.ones(n, bool); m[i] = False
            if len(np.unique(self.y[m])) < 2:
                pred[i] = np.nan
                continue
            clf = self._clf().fit(X[m], self.y[m])
            s_tr = clf.decision_function(X[m])
            iso = IsotonicRegression(out_of_bounds='clip').fit(s_tr,
                                                               self.amp[m])
            res = self.amp[m] - iso.predict(s_tr)
            pred[i] = self._infer(self.pts[i:i + 1],
                                  clf.decision_function(X[i:i + 1]), iso,
                                  res, self.pts[m])[0]
        ok = ~np.isnan(pred)
        mae = float(np.mean(np.abs(pred[ok] - self.amp[ok])))
        rho = float(spearmanr(pred[ok], self.amp[ok])[0])
        return dict(mae=mae, rho=rho, pred=pred)

    def report(self, ras):
        ras = np.atleast_1d(np.asarray(ras, float)).reshape(1, 3)
        s = float(self.decision(ras)[0])
        mep = float(self.infer_mep(ras)[0])
        d, j = self.tree.query(ras[0])
        return dict(score=s, cls=int(s > 0), mep=mep, near_d=float(d),
                    near_amp=float(self.amp[j]), near_idx=int(j))


def run_t1_pipeline(t1_path, csv_path, nav_image=None, brain_mask=None,
                    thresholds=(None, None), muscle_names=MUSCLE_NAMES,
                    transform=None, offset=None, interactive=True,
                    out_dir=None, C=T1_SVM_C, gamma=T1_SVM_GAMMA,
                    class_weight=T1_CLASS_WEIGHT,
                    radius=HEATMAP_RADIUS_MM, show=True):
    import pyvista as pv
    from scipy.spatial import cKDTree

    session = os.path.splitext(os.path.basename(csv_path))[0]
    out_dir = out_dir or os.path.dirname(os.path.abspath(csv_path))

    coords, meps = load_mep_csv(csv_path)
    print('%s: %d stimulation sites' % (session, len(coords)))

    brain = T1Brain(t1_path, brain_mask)
    brain.skull_strip()
    brain.build_surfaces()

    # ---- navigator -> MRI -----------------------------------------------
    if transform is not None:
        M = np.loadtxt(transform) if isinstance(transform, str) else \
            np.asarray(transform)
        if offset is not None:
            M = M.copy(); M[:3, 3] += offset
    else:
        cache = os.path.join(out_dir, session + '_nav2mri_transform.json')
        M = choose_transform(brain, coords, meps, nav_image, cache,
                             interactive, offset)
    M_inv = np.linalg.inv(M)
    ras_nav = apply_transform(M, coords)
    ras_ctx = project_to_cortex(brain, ras_nav)
    dproj = np.linalg.norm(ras_nav - ras_ctx, axis=1)
    print('Sites projected onto the cortex: median %.1f mm along the scalp '
          'normal' % np.median(dproj))

    # ---- classifiers ----------------------------------------------------
    maps = []
    for col in range(2):
        rows, _, amp, norm = muscle_dataset(coords, meps, col)
        thr = ask_threshold(norm, muscle_names[col], thresholds[col])
        mm = MuscleMap(muscle_names[col], ras_ctx[rows], amp, norm, thr,
                       C, gamma, class_weight)
        print('%-8s thr %.2f | %d/%d MEP+ | test score %.2f | 5-fold balanced '
              'acc %.2f | inferred-MEP leave-one-out MAE %.0f uV, Spearman '
              '%.2f' % (mm.name, thr, mm.y.sum(), len(mm.y), mm.score,
                        mm.bal_acc, mm.loo['mae'], mm.loo['rho']))
        if np.all(mm.clf.decision_function(mm.scaler.transform(mm.pts)) < 0):
            print('  WARNING: the SVM predicts no MEP anywhere for %s; '
                  'lower the threshold or raise C' % mm.name)
        maps.append(mm)

    # ---- vertex-wise maps -----------------------------------------------
    surf = brain.brain_surf
    dist, _ = cKDTree(ras_ctx).query(surf.points)
    region = dist <= radius
    for mm in maps:
        z = np.full(surf.n_points, np.nan)
        e = np.full(surf.n_points, np.nan)
        z[region] = mm.decision(surf.points[region])
        e[region] = mm.infer_mep(surf.points[region])
        surf.point_data['SVM_' + mm.name] = z
        surf.point_data['MEPest_' + mm.name] = e
    surf.point_data['dist_to_site_mm'] = dist
    vtp = os.path.join(out_dir, session + '_MEP_surface_maps.vtp')
    surf.save(vtp)
    print('Saved surface + maps (open in ParaView/3D Slicer): ' + vtp)

    # ---- figure ---------------------------------------------------------
    pv.global_theme.font.color = 'white'
    p = pv.Plotter(shape=(1, 2), window_size=(1800, 900), off_screen=not show,
                   title=session)
    overlay_all = surf.extract_points(region, adjacent_cells=False,
                                      include_cells=True).extract_surface()
    overlay_all.points = overlay_all.points + \
        0.3 * overlay_all.point_data['Normals']
    cam = _patch_camera(brain, ras_nav, 230)
    texts = []
    for k, mm in enumerate(maps):
        p.subplot(0, k)
        p.set_background('black')
        p.add_mesh(surf.copy(), color='#a8a8a8', smooth_shading=True)
        key = 'SVM_' + mm.name
        ov = overlay_all.copy()
        lim = float(np.nanmax(np.abs(ov.point_data[key]))) or 1.0
        p.add_mesh(ov, scalars=key, cmap='bwr', clim=[-lim, lim],
                   opacity=0.85, smooth_shading=True,
                   scalar_bar_args=dict(title='SVM decision\n(%s)' % mm.name,
                                        vertical=True, position_x=0.88,
                                        position_y=0.55, height=0.35,
                                        width=0.06, fmt='%.2f',
                                        color='white'))
        try:
            iso0 = ov.contour([0.0], scalars=key)
            if iso0.n_points:
                p.add_mesh(iso0, color='yellow', line_width=3,
                           label='decision boundary')
        except Exception:
            pass
        lifted = mm.pts + 0.8 * _normals_at(surf, mm.pts)
        pos = mm.amp > 0
        if (~pos).any():
            p.add_mesh(pv.PolyData(lifted[~pos]), color='black',
                       render_points_as_spheres=True, point_size=6)
        sites = pv.PolyData(lifted[pos])
        sites['MEP (uV)'] = mm.amp[pos]
        p.add_mesh(sites, scalars='MEP (uV)', cmap='YlGn',
                   render_points_as_spheres=True, point_size=10,
                   scalar_bar_args=dict(title='Measured MEP\n%s (uV)\n'
                                        '(black = no MEP)' % mm.name,
                                        vertical=True, position_x=0.88,
                                        position_y=0.08, height=0.35,
                                        width=0.06, fmt='%.0f',
                                        color='white'))
        p.add_text('MEP %s   thr %.2f   test score %s   balanced acc %s' %
                   (mm.name, mm.thr, ('%.2f' % mm.score).lstrip('0'),
                    ('%.2f' % mm.bal_acc).lstrip('0')),
                   position='upper_left', font_size=12)
        texts.append(None)
        p.camera_position = cam
    p.link_views()

    def on_pick(point, *args):
        if point is None:
            return
        pt = np.asarray(point, float)
        n_pt = _normals_at(surf, pt[None])[0]
        vox = brain.ras2native_vox(pt)[0]
        nav = apply_transform(M_inv, pt[None])[0]
        dsite = float(cKDTree(ras_ctx).query(pt)[0])
        lines_common = ('RAS (%.1f, %.1f, %.1f) mm\nT1 voxel (%d, %d, %d)\n'
                        'navigator (%.1f, %.1f, %.1f)'
                        % (*pt, *np.round(vox).astype(int), *nav))
        print('\n--- picked point ---\n' + lines_common)
        for k, mm in enumerate(maps):
            r = mm.report(pt)
            conf = '' if dsite <= radius else \
                '\n(outside mapped area: extrapolated)'
            txt = ('%s\n%s: SVM %+.2f -> %s\nInferred MEP ~ %.0f uV '
                   '(LOO MAE %.0f uV)\nnearest measured: %.0f uV at %.1f mm%s'
                   % (lines_common, mm.name, r['score'],
                      'MEP+' if r['cls'] else 'MEP-', r['mep'],
                      mm.loo['mae'], r['near_amp'], r['near_d'], conf))
            print('%s: SVM %+.2f, inferred MEP %.0f uV, nearest measured '
                  '%.0f uV at %.1f mm' % (mm.name, r['score'], r['mep'],
                                          r['near_amp'], r['near_d']))
            p.subplot(0, k)
            p.add_mesh(pv.Sphere(radius=2.2, center=pt + 1.5 * n_pt),
                       color='magenta', name='pick_marker_%d' % k)
            p.add_text(txt, position='lower_left', font_size=10,
                       name='pick_text_%d' % k)
        p.render()

    p.subplot(0, 0)
    p.add_text('Right-click (or press P) on the surface to infer the MEP '
               'at that spot' if not CLICK_WITH_LEFT_BUTTON else
               'Click on the surface to infer the MEP at that spot',
               position='upper_right', font_size=9)
    p.enable_surface_point_picking(callback=on_pick, show_message=False,
                                   show_point=False,
                                   left_clicking=CLICK_WITH_LEFT_BUTTON)
    png = os.path.join(out_dir, session + '_MEP_3D_map.png')
    if show:
        p.show(screenshot=png, auto_close=False)
        p.close()
    else:
        p.screenshot(png)
    print('Figure saved: ' + png)
    return dict(brain=brain, maps=maps, M=M, ras_nav=ras_nav,
                ras_ctx=ras_ctx, plotter=p, png=png, vtp=vtp, on_pick=on_pick)


def _normals_at(surf, pts):
    from scipy.spatial import cKDTree
    _, idx = cKDTree(surf.points).query(pts)
    return surf.point_data['Normals'][idx]


# ===========================================================================
# Original 2D / 3D-screenshot modes (kept, ported to current libraries)
# ===========================================================================
def _legacy_maps(view, mri_data_image, im, allfiles, categies, Path,
                 thresholds=(None, None)):
    import matplotlib.pyplot as plt
    from pylab import ginput
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    def tellme(s):
        print(s)
        plt.title(s, fontsize=16)
        plt.draw()

    h = 0.1     # step size in the mesh
    names = ["RBF SVM"]
    classifiers = [make_classifier()]
    angle, count_fig = 0.0, 0
    for num in range(len(allfiles)):
        coords, meps = load_mep_csv(allfiles[num])
        datasets = []
        for col, label in ((0, 'Hand'), (1, 'Forearm')):
            _, xyz, amp, norm = muscle_dataset(coords, meps, col)
            thr = ask_threshold(norm, label, thresholds[col])
            datasets.append((xyz[:, [0, 2]], binarize(norm, thr)))

        i = 1
        figure = plt.figure(figsize=(20, 9))
        figure.suptitle(str(categies[num]), fontsize=14, fontweight='bold')
        plt.grid(False)
        for ds_cnt, ds in enumerate(datasets):
            X, y = ds
            X = StandardScaler().fit_transform(X)
            X_train, X_test, y_train, y_test = \
                train_test_split(X, y, test_size=.5, random_state=42)
            x_min, x_max = X[:, 0].min() - .5, X[:, 0].max() + .5
            y_min, y_max = X[:, 1].min() - .5, X[:, 1].max() + .5
            xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                                 np.arange(y_min, y_max, h))
            cm = plt.cm.bwr
            for name, clf in zip(names, classifiers):
                ax = plt.subplot(1, len(classifiers) + 1, i)
                clf.fit(X_train, y_train)
                score = clf.score(X_test, y_test)
                Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()])
                Z = Z.reshape(xx.shape)
                if view == '2D':
                    img = _imresize(mri_data_image, (1800, 1600))
                else:
                    if count_fig == 0:
                        im.show()
                        print('Orientation of 3D structures of the brain '
                              'needs to lie vertically')
                        angle = float(input('What angle you want to tilt the '
                                            'image to 3D Brain structures '
                                            'verticle? (- angle is '
                                            'clockwise):'))
                        count_fig += 1
                    img = _imresize(np.asarray(im.rotate(angle).convert('RGB')),
                                    (1800, 1600))
                ax.imshow(img, cmap='gray')
                tellme('Select one point in the area of TMS stimulation')
                pts = np.asarray(ginput(1))
                Z_scale = _imresize(Z, (40, 40))
                xx_scale = _imresize(xx, (40, 40)).astype(float)
                yy_scale = _imresize(yy, (40, 40)).astype(float)
                ax.contourf(xx_scale + pts[:, 0], yy_scale + pts[:, 1],
                            Z_scale, cmap=cm, alpha=0.7)
                ax.set_xticks(())
                ax.set_yticks(())
                ax.set_title("MEP Hand" if ds_cnt == 0 else "MEP Forearm")
                ax.text(float(xx_scale.max() + pts[0, 0] - .3),
                        float(yy_scale.max() + pts[0, 1] + .3),
                        ('%.2f' % score).lstrip('0'), size=10,
                        horizontalalignment='right')
                i += 1
    plt.tight_layout()
    plt.show()


# ===========================================================================
# Interactive entry point (same usage as the original)
# ===========================================================================
def MEP_map_with_MRI():
    import nibabel as nib
    from PIL import Image

    Path = None
    processed = 0
    while True:
        view = None
        while view is None:
            v = input('Do you want to see MEP maps in 2D structures, 3D '
                      'structure image, or on the 3D surface of a T1w volume '
                      '(type: 2D, 3D or T1): ').strip().upper()
            if v in ('2D', '3D', 'T1'):
                view = v
            else:
                print("Invalid input")

        mri_data_image = im = t1_path = nav_image = None
        if view == '2D':
            Path_MRI = str(input('Specify the Path to nii?:'))
            File_name = str(input('What is the name of file?:'))
            mri = nib.load(os.path.join(Path_MRI, File_name))
            mri_data = np.asanyarray(mri.dataobj)
            sl = min(350, mri_data.shape[1] - 1)
            mri_data_image = mri_data[:, sl, :]
        elif view == '3D':
            Path_MRI = str(input('Specify the Path to 3D structure image?:'))
            File_name = str(input('What is the name of file?:'))
            im = Image.open(os.path.join(Path_MRI, File_name))
        else:
            Path_MRI = str(input('Specify the Path to the T1w .nii?:'))
            File_name = str(input('What is the name of the T1w file?:'))
            t1_path = os.path.join(Path_MRI, File_name)
            nav = input('Path to the navigator normalized discrete map '
                        'image (enter to skip):').strip()
            nav_image = nav or None

        Path_inquery = 'y' if Path is None else str(input(
            'Do you want to specify a new Path to files?[Y or enter key to '
            'keep the previous]:'))
        if Path_inquery.lower() == 'y':
            Path = input('Specify the Path of all the CSV file:')
        allfile_in_dir = sorted(glob.glob(os.path.join(Path, '*.csv')))
        for i, f in enumerate(allfile_in_dir):
            print('[' + str(i + 1) + '] ' +
                  os.path.splitext(os.path.basename(f))[0])

        Patient_file = input('Specify the Patient file name to be processed:')
        allfiles = glob.glob(os.path.join(Path, Patient_file + '.csv'))
        if not allfiles:
            print('No file named ' + Patient_file + '.csv in ' + Path)
            continue
        categies = [os.path.splitext(os.path.basename(f))[0]
                    for f in allfiles]

        if view == 'T1':
            for f in allfiles:
                run_t1_pipeline(t1_path, f, nav_image=nav_image)
        else:
            _legacy_maps(view, mri_data_image, im, allfiles, categies, Path)

        processed += len(allfiles)
        terminate = str(input('Do you want to quit? (Q or press enter key to '
                              'continue):'))
        if processed >= len(allfile_in_dir):
            print('You have processed all the patient cases in this folder')
            break
        if terminate.lower() == 'q':
            break


def _cli(argv=None):
    ap = argparse.ArgumentParser(description='MEP maps on a T1w surface')
    ap.add_argument('--t1', required=True, help='T1-weighted .nii/.nii.gz')
    ap.add_argument('--csv', required=True, help='navigator CSV export')
    ap.add_argument('--nav-image', help='normalized discrete map screenshot')
    ap.add_argument('--brain-mask', help='optional external brain mask .nii')
    ap.add_argument('--transform', help='optional 4x4 CSV->RAS matrix (txt)')
    ap.add_argument('--offset', nargs=3, type=float,
                    help='extra translation (mm, RAS) added to the transform')
    ap.add_argument('--thresh-hand', type=float)
    ap.add_argument('--thresh-muscle2', type=float)
    ap.add_argument('--names', nargs=2, default=list(MUSCLE_NAMES))
    ap.add_argument('--C', type=float, default=T1_SVM_C)
    ap.add_argument('--gamma', default=str(T1_SVM_GAMMA))
    ap.add_argument('--original-svm', action='store_true',
                    help="use the original C=0.025, gamma='auto', unweighted")
    ap.add_argument('--radius', type=float, default=HEATMAP_RADIUS_MM)
    ap.add_argument('--auto', action='store_true',
                    help='no prompts: take the best-scoring convention')
    ap.add_argument('--no-show', action='store_true',
                    help='render off screen and only save the PNG/VTP')
    ap.add_argument('--out-dir')
    a = ap.parse_args(argv)
    gamma = a.gamma if a.gamma in ('auto', 'scale') else float(a.gamma)
    C, cw = a.C, T1_CLASS_WEIGHT
    if a.original_svm:
        C, gamma, cw = SVM_C, SVM_GAMMA, None
    return run_t1_pipeline(a.t1, a.csv, a.nav_image, a.brain_mask,
                           (a.thresh_hand, a.thresh_muscle2), tuple(a.names),
                           a.transform, a.offset, not a.auto, a.out_dir,
                           C, gamma, cw, a.radius, not a.no_show)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        _cli()
    else:
        MEP_map_with_MRI()
