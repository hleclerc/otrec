"""TRUNCATED tomography in 2D: the same object, twice.

A `ball_packing` disc of radius `R_obj` ( in radii of the field ) is measured ( a ) on all the rays -- the
reference, what the OT reaches without truncation -- and ( b ) only on the central window | u | <= 1 of each
view -- the truncated problem: the missing rays | u | > 1 carry no information, but the long chords that still
cross the unmeasured annulus pin it down. In ( b ) the shapes may stand all the way out to `outer = R_obj`
( `Reconstruction( outer = )` ): the deposit is extended, only the window is compared with the data.

One object, one truth, one disk metric: the disk | x | <= 1 is measured where it can be required ( in ( b ) the
annulus beyond is, on purpose, left out of the number that is compared ). A third run ( b' ) completes the
missing rays: the FBP of the truncated data, zeroed inside the disk and projected back, is pasted onto the
measured sinogram.

From ~/Projects:  errand run --env torch -o 'otrec/experiments/exp_2d_truncated.py::*'
"""
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

from otrec import Reconstruction, Recorder, Sinogram, ball_packing, viz, metrics
from otrec.projection import filtered_backprojection, project_image
from otrec.shapes import sized

# ---------------- data ----------------
extent   = 2.0            # the field: the disk of radius 1
R_obj    = 1.3            # the object, in radii of the field ( 1 = no truncation )
gap      = 0.025
device   = "cuda"
seed     = 0
truth_nb = 512            # the size of the truth and the FBP images

# ---------------- sdot reconstruction ----------------
n_start      = 1250       # shapes of the first stage, about
n            = 15000      # shapes at the end
division     = 4          # each shape is divided in that many between two stages
views        = 600
bins         = 1024
move_tol     = 0.01       # a stage stops when the shapes move less than that fraction of their radius in 10
record_every = 20
sigma        = 0.02       # blur of the first stage of the truncated run: the outer shapes start far, and the
                          # window says little about them


def truncated_sino( image, R_obj, nb_views, nb_bins, extent = 2.0 ):
    """The sinogram of `image` ( on the square of side 2*R_obj: the whole object ) as measured only on the central
    window | u | <= extent / 2 of each view: the object is first projected on a full detector ( each measured pixel
    is a full ray, as a camera gives it ), then the lines are cut to the window and re-binned ( cumsum + interp,
    as in `Scan.sinogram` ). The returned Sinogram is on the usual frame ( window of radius 1 )."""
    full = Sinogram.from_image( image, nb_views, round( 2 * nb_bins * R_obj ), extent = 2 * R_obj )
    N = full.nb_bins
    lo = ( 1 - extent / ( 2 * R_obj ) ) * N / 2          # the window, in full bins
    hi = ( 1 + extent / ( 2 * R_obj ) ) * N / 2
    cum = np.concatenate( [ np.zeros( ( nb_views, 1 ) ), np.cumsum( full.values, 1 ) ], 1 )
    edges = lo + ( hi - lo ) * np.arange( nb_bins + 1 ) / nb_bins
    window = np.diff( np.stack( [ np.interp( edges, np.arange( N + 1 ), c ) for c in cum ] ), axis = 1 )
    return Sinogram( 2, nb_views, nb_bins, extent, axes = full.axes, values = window )


def complete_sino( sino, frame_truth, R_obj, nb_views, nb_bins ):
    """The missing rays | u | > 1 estimated and pasted onto the measured ones: the FBP of the truncated data,
    zeroed inside the disk | x | <= 1 ( the measured part is kept as is ), projected back over the full object.
    A heuristic completion, not a measured sinogram."""
    f = 2 * R_obj
    fbp = filtered_backprojection( sino.values, sino.extent, sino.axes[ :, 0, :2 ], frame_truth.shape[ 0 ] )
    x = -f / 2 + f / frame_truth.shape[ 0 ] * ( np.arange( frame_truth.shape[ 0 ] ) + 0.5 )
    X, Y = np.meshgrid( x, x, indexing = "ij" )
    fbp[ X ** 2 + Y ** 2 <= 1 ] = 0.0
    angles = np.linspace( 0, np.pi, nb_views, endpoint = False )
    axes = np.stack( [ np.cos( angles ), np.sin( angles ) ], -1 )[ :, None, : ]
    full = project_image( fbp, f, axes[ :, 0, :2 ], 2 * nb_bins )
    # the measured window | u | <= 1 is the central `nb_bins` bins of the `2 * nb_bins` bins of side 2*R_obj
    lo = int( round( ( 1 - sino.extent / f ) * nb_bins ) )
    full[ :, lo:lo + nb_bins ] = sino.values
    cum = np.concatenate( [ np.zeros( ( nb_views, 1 ) ), np.cumsum( full, 1 ) ], 1 )
    edges = np.linspace( 0, 2 * nb_bins, nb_bins + 1 )
    return Sinogram( 2, nb_views, nb_bins, extent = f, axes = axes,
                     values = np.diff( np.stack( [ np.interp( edges, np.arange( 2 * nb_bins + 1 ), c )
                                                   for c in cum ] ), 1 ) )


def masked_error( truth, frame, rec, mask ):
    """`metrics.make_image_error`, but the cloud rasterized on the square of side `frame` ( the object: the shapes
    stand out to `outer` ) and only where `mask` ( same shape as `truth` )"""
    md = rec.model
    img = np.asarray( sized.density( md.tensor( rec.points ), md.tensor( rec.radii ), truth.shape[ 0 ], frame, md.k ) )
    if img.sum() > 0:
        img = img * ( truth.sum() / img.sum() )
    return float( np.abs( img - truth )[ mask ].sum() / np.maximum( truth[ mask ].sum(), 1e-300 ) )


def run( sino, outer, sigma0, tag ):
    t0 = time.time()
    rec = Reconstruction( sino, outer = outer, device = device,
                          recorder = Recorder( record_every, verbose = True ) )
    rec.add_random_balls( n_start, radius = sino.h )
    rec.adjust_parameters( centers = True, x_tol = move_tol, sigma = sigma0 )
    rec.multiscale( n_start, n, division, x_tol = move_tol )
    dt = int( time.time() - t0 )
    return rec, dt


# ---------------- the object and the truth ----------------
out_dir = Path( "debug_output" )
out_dir.mkdir( parents = True, exist_ok = True )

cache_file = out_dir / f"ball_packing_truncated_{seed}_{R_obj}_{gap}.npy"
if cache_file.exists():
    image = np.load( cache_file )
    print( "image loaded from cache:", cache_file )
else:
    image = ball_packing( round( 512 * R_obj ), dim = 2, extent = 2 * R_obj,
                          radius = R_obj, gap = gap, seed = seed )
    np.save( cache_file, image )
    print( "image generated and cached" )

frame = 2 * R_obj                                     # everything below lives on this square
truth = zoom( image, truth_nb / image.shape[ 0 ], order = 1 )
x = -R_obj + frame / truth_nb * ( np.arange( truth_nb ) + 0.5 )
X, Y = np.meshgrid( x, x, indexing = "ij" )
disk = X ** 2 + Y ** 2 <= 1                           # the disk: where the metric is compared, in BOTH runs
angles = np.linspace( 0, np.pi, views, endpoint = False )
sino_axes = np.stack( [ np.cos( angles ), np.sin( angles ) ], -1 )[ :, None, : ]

# ---------------- ( a ) the reference: no truncation ----------------
sino_full = Sinogram.from_image( image, views, bins, extent = frame )
fbp_full = filtered_backprojection( sino_full.values, frame, sino_axes[ :, 0, :2 ], truth_nb )
rec_full, dt_full = run( sino_full, R_obj, 0.0, "full" )
rec_full.recorder.write_html( out_dir / "cloud_full.html",
                              title = f"otrec 2D -- complete data, R_obj = { R_obj }, { rec_full.nb_points } shapes",
                              truth_edges = viz.contours( truth, frame ),
                              images = { "FBP" : ( fbp_full, frame ) } )
disk_full = masked_error( truth, frame, rec_full, disk )
fbp_full_d = float( np.abs( np.clip( fbp_full, 0, None ) - truth )[ disk ].sum() / truth[ disk ].sum() )

# ---------------- ( b ) the truncated problem ----------------
sino_trunc = truncated_sino( image, R_obj, views, bins, extent )
fbp_trunc = filtered_backprojection( sino_trunc.values, sino_trunc.extent, sino_trunc.axes[ :, 0, :2 ], truth_nb )
rec_trunc, dt_trunc = run( sino_trunc, R_obj, sigma, "truncated" )
rec_trunc.recorder.write_html( out_dir / "cloud_truncated.html",
                               title = f"otrec 2D -- truncated, R_obj = { R_obj }, { rec_trunc.nb_points } shapes",
                               truth_edges = viz.contours( truth, frame ),
                               images = { "FBP (truncated)" : ( fbp_trunc, extent ) } )
disk_trunc = masked_error( truth, frame, rec_trunc, disk )

truth_win = zoom(truth, extent / frame, order=1)
fbp_win = zoom(fbp_trunc, truth_win.shape[0] / fbp_trunc.shape[0], order=1)

fbp_trunc_d = float(np.abs(np.clip(fbp_win, 0, None) - truth_win).sum()
                    / np.maximum(truth_win.sum(), 1e-300))

# ---------------- ( b' ) the truncated data, missing rays completed ----------------
sino_done = complete_sino( sino_trunc, truth, R_obj, views, bins )
rec_done, dt_done = run( sino_done, R_obj, 0.0, "completed" )
rec_done.recorder.write_html( out_dir / "cloud_completed.html",
                              title = f"otrec 2D -- truncated + completed rays, R_obj = { R_obj }, { rec_done.nb_points } shapes",
                              truth_edges = viz.contours( truth, frame ),
                              images = { "FBP (completed)" : (
                                  filtered_backprojection( sino_done.values, sino_done.extent,
                                                          sino_done.axes[ :, 0, :2 ], truth_nb ), frame ) } )
disk_done = masked_error( truth, frame, rec_done, disk )

# ---------------- the numbers ----------------
print( f"( a ) complete data    : {dt_full}s   disk | x | <= 1 : {disk_full:7.3%}   FBP: {fbp_full_d:7.3%}" )
print( f"( b ) truncated        : {dt_trunc}s   disk | x | <= 1 : {disk_trunc:7.3%}   FBP: {fbp_trunc_d:7.3%}" )
print( f"( b' ) truncated+done  : {dt_done}s   disk | x | <= 1 : {disk_done:7.3%}" )
print( f"truncation cost ( disk ): {disk_trunc - disk_full:7.3%} above the complete-data error" )