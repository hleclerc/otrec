"""TRUNCATED tomography: an object LARGER THAN THE FIELD. The truth is a packing of balls, a disc of radius `object`
( in radii of the field, 1 ); the data are the views of which the detector keeps the window [- 1, 1 ]. Three ways of
compensating the missing observation, compared on the same truth. Metrics: `field`, the L1 gap with the object in the
FIELD only ( what the measurements can determine, the fair comparison: the mass the cloud puts around the field is
ignored ); `image`, the same in ALL of the object ( its floor is the annulus the treatment gives up: 0.82 for `none`
and `removed`, 0.30 for `outer` at 1.3 / 1.2 ); `residual`, with the truncated sinogram :

    none       the shapes stay in the field: the mass the field misses is piled on its border ( a ring, as in the FBP )
    removed    what the matter beyond the field adds to the views is estimated and taken off
               ( `Scan.outside_removed( 1 )` ), the views made consistent ( `Scan.moments_matched` ); the shapes stay
               in the field. The annulus of the object beyond the field is given up: `image` holds its mass as a floor
    outer      the shapes may stand up to `outer`, around the field ( `Reconstruction( outer = )` ); the matter beyond
               `outer` is taken off ( `Scan.outside_removed( outer )` ), the closest matter, which an extension
               guesses the worst, left to the shapes

    errand run --env torch -o 'otrec/experiments/exp_2d_trunc.py::trunc' --treatment=none
    errand run --env torch -o 'otrec/experiments/exp_2d_trunc.py::trunc' --treatment=removed
    errand run --env torch -o 'otrec/experiments/exp_2d_trunc.py::trunc' --treatment=outer
    ( fast, to try things: --n=500 --nb_splits=0 --views=360 --bins=256 )"""
from errand import experiment, Param

if p := experiment( "trunc",
        object = Param( 1.3, help = "radius of the object, in radii of the field ( 1 ); 1: not truncated" ),
        treatment = Param( "none", help = "none, removed, or outer" ),
        outer = Param( 1.2, help = "treatment outer: the radius where the shapes may be" ),
        views = Param( 720 ), bins = Param( 512 ),
        n = Param( 5000, help = "shapes at the end, in the field" ),
        nb_splits = Param( 1 ),
        x_tol = Param( 0.1 ), record_every = Param( 20 ), seed = Param( 0 ),
        ellipses = Param( False, help = "a final stage: a covariance each ( the profile of the balls, stretched )" ),
        device = Param( "default", help = "cpu, cuda, or loom's default" ) ):

    import numpy as np
    from otrec import Reconstruction, Scan, Sinogram, Recorder, ball_packing, viz
    from otrec.metrics import make_image_error, sinogram_residual
    from otrec.projection import project_image

    if p.treatment not in ( "none", "removed", "outer" ):
        raise ValueError( f"treatment: none, removed, or outer ( { p.treatment } )" )

    # -- the truth, and the data: the window of the field in every view ----------------------------------------------------
    R = p.object
    image = ball_packing( 512, extent = 2 * R, radius = R, ball_radii = ( 0.05 * R, 0.1 * R ), gap = 0.025, seed = p.seed )
    directions = Sinogram.default_axes( 2, p.views )[ :, 0, : 2 ]

    nb_full = int( round( p.bins * R ) )                                            # the same bin width as the window
    full = project_image( image, 2 * R, directions, nb_full )
    edges, window = -R + 2 * R / nb_full * np.arange( nb_full + 1 ), -1 + 2 / p.bins * np.arange( p.bins + 1 )
    cum = np.concatenate( [ np.zeros( ( p.views, 1 ) ), np.cumsum( full, 1 ) ], 1 )
    values = np.diff( np.stack( [ np.interp( window, edges, c ) for c in cum ] ), axis = 1 )

    sino = Sinogram( 2, p.views, p.bins, 2.0, values = values )
    angles = np.pi * np.arange( p.views ) / p.views

    # -- the treatment of the missing observation --------------------------------------------------------------------------
    if p.treatment == "none":
        data = sino
    else:
        radius = 1.0 if p.treatment == "removed" else p.outer
        scan = Scan( sino.values, angles, cor = ( sino.nb_bins - 1 ) / 2 ).outside_removed( radius = radius )
        scan = scan.moments_matched() if p.treatment == "removed" else scan
        data = scan.clipped().sinogram()                                          # the subtraction can go under 0

    rec = Reconstruction( data,
                          outer = p.outer if p.treatment == "outer" else None,
                          device = None if p.device == "default" else p.device,
                          recorder = Recorder( p.record_every, verbose = True ) )

    i0 = int( round( image.shape[ 0 ] * ( R - 1.0 ) / ( 2 * R ) ) )               # the pixels of the object in the field
    rec.recorder.metrics[ "field" ] = make_image_error( image[ i0 : -i0, i0 : -i0 ], 2.0, rec )
    rec.recorder.metrics[ "image" ] = make_image_error( image, 2 * R, rec )
    rec.recorder.metrics[ "residual" ] = lambda points, radii: sinogram_residual( rec )

    # -- the same strategy as exp_2d_real: as many shapes around the field as in it ------------------------------------------
    n = round( p.n * ( rec.model.limit / ( data.extent / 2 ) ) ** 2 )
    rec.add_random_balls( n // 4 ** p.nb_splits, radius = data.h )
    rec.adjust_parameters( centers = True, x_tol = p.x_tol )
    
    for split in range( p.nb_splits + 1 ):

        rec.radius = rec.nominal_radius()
        if split:
            rec.split_items( division = 4, noise_ratio = 0.5 )
        rec.adjust_parameters( centers = True, x_tol = p.x_tol )

    if p.ellipses:
        rec.adjust_parameters( centers = True, cov_matrices = True, x_tol = p.x_tol )
    # the shapes the views under-constrain ( around the field ) may sit alone in the air: taken off, the rest settles
    rec.remove_isolated( 1.5 )
    rec.adjust_parameters( centers = True, x_tol = p.x_tol )

    m = rec.recorder.metrics
    print( f"trunc { p.treatment }: object { R }, { rec.nb_points } shapes, "
           f"field error {m['field']( rec.points, rec.radii ):.4f}, "
           f"image error {m['image']( rec.points, rec.radii ):.4f}, residual {sinogram_residual(rec):.4f}" )

    rec.recorder.write_html( p.out_dir / f"trunc_{ p.treatment }.html",
        title = f"otrec 2D truncated -- an object of radius { R } in the field, treatment { p.treatment }",
        truth_edges = viz.contours( image, 2 * R ),
        images = { "FBP ( truncated )": ( sino.fbp( 512 ), 2.0 ) } )
