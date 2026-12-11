import fitsio
import numpy as np
from tractor.psf import PixelizedPSF, lanczos_shift_image
from tractor import Patch, ModelMask
from tractor import ducks, BaseParams

class OversampledPSF(object):
    pass
#class SphereXPsf(PixelizedPSF):
class SphereXPsf(BaseParams, ducks.ImageCalibration, OversampledPSF):
    def __init__(self, filename):
        if filename is not None:
            '''
            The SPHEREx ePSF model looks like:
            - a grid of NX x NY cells (~ 11)
            - each cell has a 33 x 33 pixel image
            - oversampled by 5,5
            - the grid is described as a list of XCENTER, YCENTER, XWIDTH, YWIDTH
            - so the epsf_pix is a NROWS x 33 x 33 array
            '''
            F = fitsio.FITS(filename)
            epsf = F['EPSF'].read()
            epsf_hdr = F['EPSF'].read_header()
            self.epsf_pix = epsf['EPSF']
            self.xc = epsf['XCENTER']
            self.yc = epsf['YCENTER']
            self.xw = epsf['XWIDTH']
            self.yw = epsf['YWIDTH']
            self.ovx = epsf_hdr['OVSMPX']
            self.ovy = epsf_hdr['OVSMPY']
            assert(len(np.unique(self.xw)) == 1)
            assert(len(np.unique(self.yw)) == 1)
        self.out_psf_rad = 3
        self.x0 = 0
        self.y0 = 0

    def copy(self):
        c = self.__class__(None)
        c.epsf_pix = self.epsf_pix.copy()
        c.xc = self.xc
        c.yc = self.yc
        c.xw = self.xw
        c.yw = self.yw
        c.ovx = self.ovx
        c.ovy = self.ovy
        c.x0 = self.x0
        c.y0 = self.y0
        return c

    def getShifted(self, dx, dy):
        c = self.copy()
        c.x0 += dx
        c.y0 += dy
        return c

    def constantPsfAt(self, x, y):
        # kinda not spatially varying in that way
        return self

    def getRadius(self):
        return self.out_psf_rad

    def getPsfModelImage(self, px, py):
        '''
        Returns a pixel-center image of the PSF at the PSF model's resolution.
        '''
        pass

    def getShiftedImage(self, ix, iy, in_dx, in_dy):
        dx = -in_dx
        dy = -in_dy

        assert(np.abs(dx) <= 0.5)
        assert(np.abs(dy) <= 0.5)

        # Find the nearest XCENTER,YCENTER cell
        # NOT THINKING TOO MUCH ABOUT 1/0-indexed pixels here
        epsf_row = np.argmin(np.hypot(ix + self.x0 - self.xc,
                                      iy + self.y0 - self.yc))
        psfpix = self.epsf_pix[epsf_row]
        #print('PSF pix:', psfpix.shape)
        ph,pw = psfpix.shape
        pcx,pcy = pw//2, ph//2

        # pad for lanczos shift
        L = 3
        padding = L
        sh = np.zeros((ph + 2*padding, pw + 2*padding), np.float32)
        sh[padding:padding+ph, padding:padding+pw] = psfpix

        subx = 1. / self.ovx
        suby = 1. / self.ovy
        
        dxpix = int(np.round(dx * self.ovx))
        dypix = int(np.round(dy * self.ovy))

        dxsub = (dxpix - dx * self.ovx)
        dysub = (dypix - dy * self.ovy)

        #print('Shift of %f,%f = shift of %i,%i pix (x%i, x%i) + %f, %f' %
        #      (dx, dy, dxpix, dypix, self.ovx, self.ovy, dxsub, dysub))

        sh = lanczos_shift_image(sh, dxsub, dysub)

        # the size of the output PSF model we will produce!
        R = self.out_psf_rad
        xx = np.arange(-R, R+1)
        yy = np.arange(-R, R+1)

        outpix = (sh[padding + pcy + dypix + yy * self.ovy, :]
                    [:, padding + pcx + dxpix + xx * self.ovx])
        return outpix

    def getPointSourcePatch(self, px, py, minval=0., modelMask=None,
                            radius=None, derivs=False, **kwargs):
        from astrometry.util.miscutils import get_overlapping_region

        ix = int(np.round(float(px)))
        iy = int(np.round(float(py)))
        dx = px - ix
        dy = py - iy

        # get PSF image at desired sub-pixel location
        img = self.getShiftedImage(ix, iy, dx, dy)

        H,W = img.shape
        x0 = ix - W // 2
        y0 = iy - H // 2

        # if radius is not None:
        #     R = int(np.ceil(radius))
        #     H,W = img.shape
        #     cx = W//2
        #     cy = H//2
        #     img = img[max(cy-R, 0) : min(cy+R+1,H-1),
        #               max(cx-R, 0) : min(cx+R+1,W-1)]

        if modelMask is None:
            return Patch(x0, y0, img)

        mh, mw = modelMask.shape
        mx0, my0 = modelMask.x0, modelMask.y0

        if ((mx0 >= x0 + W) or (mx0 + mw <= x0) or
            (my0 >= y0 + H) or (my0 + mh <= y0)):
            # No overlap
            return None

        mm = np.zeros((mh, mw), np.float32)
        yi,yo = get_overlapping_region(my0-y0, my0-y0+mh-1, 0, H-1)
        xi,xo = get_overlapping_region(mx0-x0, mx0-x0+mw-1, 0, W-1)
        mm[yo,xo] = img[yi,xi]
        assert(np.all(np.isfinite(mm)))
        patch = Patch(mx0, my0, mm)
        if not derivs:
            return patch

        # FIXME -- we could pull out the derivatives from the getShiftedImage()
        # call, at a smaller step size (the oversampling factor), most likely.

        # Return a tuple of original, dx, dy patches.
        # We leave a 1-pixel margin of zeros around the outside, matched in both
        # directions - it's kind of nice for the dx and dy to have the same footprint?
        dx = np.zeros_like(patch.patch)
        dx[1:-1, 1:-1] = -(patch.patch[1:-1, 2:] - patch.patch[1:-1, :-2]) / 2.
        dy = np.zeros_like(patch.patch)
        dy[1:-1, 1:-1] = -(patch.patch[2:, 1:-1] - patch.patch[:-2, 1:-1]) / 2.
        patch_dx = Patch(patch.x0, patch.y0, dx)
        patch_dy = Patch(patch.x0, patch.y0, dy)
        return patch, patch_dx, patch_dy

from legacypipe.image import LegacySurveyImage

class SphereXImage(LegacySurveyImage):
    def __init__(self, survey, ccd, image_fn=None, image_hdu=0,
                 camera_setup=False):
        image_hdu = 1
        super().__init__(survey, ccd, image_fn=image_fn, image_hdu=image_hdu,
                         camera_setup=camera_setup)

    def read_invvar(self, **kwargs):
        img = super().read_invvar(**kwargs)
        # spherex images have a variance extension
        with np.errstate(divide='ignore'):
            iv = 1./img
        iv[img == 0] = 0.
        return iv

    def read_image(self, slc=None, header=None, **kwargs):
        img = super().read_image(slc=slc, header=header, **kwargs)
        if header:
            img,hdr = img
        # Subtract ZODI
        zodi = self._read_fits(self.imgfn, 'ZODI', slc=slc)
        img -= zodi
        if header:
            return img,hdr
    # Heh, it's complicated
    def get_band(self, primhdr):
        hdr = self.read_image_header(ext=self.hdu)
        band = hdr['DETECTOR']
        return str(band)

    def get_expnum(self, primhdr):
        hdr = self.read_image_header(ext=self.hdu)
        return hdr['EXPIDN']

    def get_camera(self, primhdr):
        return 'spherex'

    def get_fwhm(self, primhdr, imghdr):
        fwhm_arcsec = imghdr['PSF_FWHM']
        return fwhm_arcsec / self.get_pixscale(primhdr, imghdr)

    def compute_filenames(self):
        self.dqfn = self.imgfn
        self.wtfn = self.imgfn
        self.dq_hdu = 'FLAGS'
        self.wt_hdu = 'VARIANCE'

    def set_calib_filenames(self):
        self.name = 'exp%idet%s' % (self.expnum, self.band)
        self.psffn = None
        self.merged_psffn = None
        self.skyfn = None
        self.merged_skyfn = None
        self.old_merged_skyfns = []

    def read_sky_model(self, slc=None, **kwargs):
        from tractor import ConstantSky
        sky = ConstantSky(0.)
        return sky

    def get_mjd(self, primhdr):
        hdr = self.read_image_header(ext=self.hdu)
        return hdr.get('MJD-OBS')

    def read_psf_model(self, x0, y0, **kwargs):
        return SphereXPsf(self.imgfn)

    def galaxy_norm(self, tim, x=None, y=None):
        # HACK...
        return self.psf_norm(tim, x=x, y=y)

    #def psf_norm(self, tim, x=None, y=None):
    #    return 

from legacypipe.survey import LegacySurveyData
from tractor import RaDecPos, Flux, ExpGalaxy, Tractor, NanoMaggies, ProfileGalaxy
from tractor.ellipses import EllipseE, EllipseESoft

def renderOversampledGalaxy(tim, src):
    print('Render oversampled galaxy trick')
    pass


def main():
    import pylab as plt
    from astrometry.util.plotutils import PlotSequence
    ps = PlotSequence('spherex')

    spsf = SphereXPsf('/tmp/level2_2025W17_4B_0043_1D1_spx_l2b-v27-2026-196.fits')

    # (1763, 353) - galaxy

    fn = 'level2_2025W17_4B_0043_1D1_spx_l2b-v27-2026-196.fits'

    survey = LegacySurveyData('spherex-dir')
    im = survey.get_image_object(None, camera='spherex', image_fn=fn)
    tim = im.get_tractor_image(slc=(slice(340, 370), slice(1750, 1780)))

    pos = RaDecPos(153.4407, 3.425)
    # LS DR11 obj is a SER - https://www.legacysurvey.org/viewer/ls-dr11/cat?ralo=153.4397&rahi=153.4417&declo=3.4241&dechi=3.4261&objid=5424
    # sersic = 4.315737
    flux = NanoMaggies(**{'1': 100.})
    shape_r, shape_e1, shape_e2 = 118.63313, -0.34862813, 0.02628868
    shape = EllipseESoft.fromEllipseE(EllipseE(shape_r, shape_e1, shape_e2))
    gal = ExpGalaxy(pos, flux, shape)

    from legacypipe.spherex import OversampledPSF
    
    #print('Subclass', type(spsf), OversampledPSF, issubclass(type(spsf), OversampledPSF))
    
    tr = Tractor([tim], [gal])
    tr.addRenderingTrick(OversampledPSF, ProfileGalaxy, renderOversampledGalaxy)
    mod = tr.getModelImage(0)

    plt.clf()
    plt.imshow(mod, interpolation='nearest', origin='lower')
    ps.savefig()
    
    import sys
    sys.exit(0)

    for mm in [(0,0,40,40),
               (10,0,20,20),
               (15,15,10,10),
               (19,17,5,5),
               ]:
        mod = spsf.getPointSourcePatch(20., 20., modelMask = ModelMask(*mm))
        plt.clf()
        e = np.array(mod.extent)
        plt.imshow(mod.patch, extent=e-0.5, interpolation='nearest', origin='lower')
        plt.axhline(20, color='r')
        plt.axvline(20, color='r')
        ps.savefig()




    im1 = spsf.getShiftedImage(20, 20, 0., 0.)
    #print('im1:', im1)
    plt.clf()
    plt.imshow(im1, interpolation='nearest', origin='lower')
    ps.savefig()
    im2 = spsf.getShiftedImage(20, 20, 0.4, 0.)
    plt.clf()
    plt.imshow(im2, interpolation='nearest', origin='lower')
    ps.savefig()
    im2b = spsf.getShiftedImage(20, 20, 0.5, 0.)
    plt.clf()
    plt.imshow(im2b, interpolation='nearest', origin='lower')
    ps.savefig()

    im3 = spsf.getShiftedImage(20, 20, -0.4, 0.)
    plt.clf()
    plt.imshow(im3, interpolation='nearest', origin='lower')
    ps.savefig()
    im3b = spsf.getShiftedImage(20, 20, -0.5, 0.)
    plt.clf()
    plt.imshow(im3b, interpolation='nearest', origin='lower')
    ps.savefig()

    im4 = spsf.getShiftedImage(20, 20, 0., 0.4)
    plt.clf()
    plt.imshow(im4, interpolation='nearest', origin='lower')
    ps.savefig()
    im5 = spsf.getShiftedImage(20, 20, 0., 0.5)
    plt.clf()
    plt.imshow(im5, interpolation='nearest', origin='lower')
    ps.savefig()

    
if __name__ == '__main__':
    main()
