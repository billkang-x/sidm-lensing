"""Analytic benchmarks for frequency averaging before real-data use."""
import unittest
import numpy as np
from phase3_averaged_visibility_operator import (frequency_averaged_visibility,
    flat_spectrum_point_visibility,analytic_averaged_point_visibility)

class AveragingTests(unittest.TestCase):
    def test_point_sinc_transfer_including_w(self):
        scale=np.pi/(180*3600)
        for theta in (0.,.1,.5,1.):
            l,m=theta*scale,.2*theta*scale
            for coords in ((.06,-.02,.03),(-.06,.02,-.03),(0.,0.,0.)):
                actual=frequency_averaged_visibility(flat_spectrum_point_visibility(l,m),coords,1.65e9,8e6,
                                                     quadrature_nodes=32)
                expected=analytic_averaged_point_visibility(coords,1.65e9,8e6,l,m)
                self.assertLess(abs(actual-expected),1e-12)

    def test_zero_bandwidth_and_hermitian_symmetry(self):
        predictor=flat_spectrum_point_visibility(2e-6,-1e-6)
        coords=(.02,.04,-.01)
        central=predictor(1.6e9,*(1.6e9*x for x in coords))
        self.assertEqual(frequency_averaged_visibility(predictor,coords,1.6e9,0.),central)
        a=frequency_averaged_visibility(predictor,coords,1.6e9,8e6)
        b=frequency_averaged_visibility(predictor,tuple(-x for x in coords),1.6e9,8e6)
        self.assertLess(abs(a-b.conjugate()),1e-14)

    def test_spectral_prediction_is_averaged(self):
        def quadratic_spectrum(nu,u,v,w):
            return complex((nu/1e9)**2,0)
        actual=frequency_averaged_visibility(quadratic_spectrum,(0.,0.,0.),1.6e9,8e6)
        expected=(1.6e9**2+(8e6)**2/12)/1e18
        self.assertAlmostEqual(actual.real,expected,places=13)

    def test_invalid_band_and_nonfinite_prediction_rejected(self):
        with self.assertRaises(ValueError):
            frequency_averaged_visibility(lambda *x:1,(0.,0.,0.),1e6,3e6)
        with self.assertRaises(ValueError):
            frequency_averaged_visibility(lambda *x:complex('nan'),(0.,0.,0.),1e9,8e6)

if __name__=='__main__':
    unittest.main()
