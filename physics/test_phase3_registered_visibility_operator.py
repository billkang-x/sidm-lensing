"""Independent identities for the registered, averaged measurement operator."""
import unittest
import numpy as np
from phase3_registered_visibility_operator import response_matrix, registered_directions


class RegisteredOperatorTests(unittest.TestCase):
    def test_masked_nonuniform_flux_and_time(self):
        matrix = response_matrix(np.zeros((2, 3, 3)), [1e9, 1.1e9, 1.2e9],
                                 [1., 0., 4.], [1., 2., 3.], [[0., 0.], [1e-6, 2e-6]],
                                 registration_lm=(3e-6, -1e-6))
        np.testing.assert_allclose(matrix @ np.array([.6, .9]), [1.5, 1.5], atol=1e-15)

    def test_discrete_channels_and_finite_channel_width_match_integral(self):
        spacing, count, centre, delay = 250000., 32, 1.63e9, 9.2e-8
        freqs = centre+(np.arange(count)-15.5)*spacing
        # l=0.001 and u=delay/l; no w component. A geometric sum times the
        # individual-channel sinc must equal a continuous full 8 MHz integral.
        actual = response_matrix([[delay/.001, 0., 0.]], freqs, np.ones(count),
                                 [1.], [[.001, 0.]], channel_width_hz=spacing)[0, 0]
        expected = np.exp(-2j*np.pi*centre*delay)*np.sinc(count*spacing*delay)
        self.assertAlmostEqual(abs(actual-expected), 0., delta=1e-12)

    def test_nonuniform_multitime_matches_manual_measurement(self):
        uvw = np.array([[[.02, -.01, .008], [.0201, -.0101, .0082]]])
        freq = np.array([1.61e9, 1.62e9, 1.63e9])
        weights = np.array([[[1., 0., 3.], [2., 1., 1.]]])
        times = np.array([[1., 3.]])
        l, m = 2e-6, -1e-6
        n1 = -(l*l+m*m)/(1+np.sqrt(1-l*l-m*m))
        expected = 0j
        for j in range(2):
            for k in range(3):
                delay = np.dot(uvw[0, j], [l, m, n1])
                expected += (times[0, j]/4*weights[0, j, k]/4
                             *np.exp(-2j*np.pi*freq[k]*delay))
        actual = response_matrix(uvw, freq, weights, times, [[l, m]])[0, 0]
        self.assertAlmostEqual(abs(actual-expected), 0., delta=1e-12)

    def test_registration_must_precede_average(self):
        dl = np.deg2rad(.1/3600)
        freq = 1.63e9+(np.arange(32)-15.5)*250000
        actual = response_matrix([[.03828, 0., 0.]], freq, np.ones(32), [1.],
                                 [[0., 0.]], registration_lm=(dl, 0.))[0, 0]
        shifted_after = np.exp(-2j*np.pi*1.63e9*.03828*dl)
        self.assertGreater(abs(actual-shifted_after), .035)
        # In the monochromatic limit the shift does reduce to a pure phase.
        mono = response_matrix([[.03828, 0., 0.]], [1.63e9], [1.], [1.],
                               [[0., 0.]], registration_lm=(dl, 0.))[0, 0]
        self.assertAlmostEqual(abs(mono-shifted_after), 0., delta=1e-13)

    def test_spherical_frame_and_w_phase(self):
        a = registered_directions([[0., 0.]], registration_lm=(.1, .2))[0]
        np.testing.assert_allclose(a, [.1, .2, np.sqrt(.95)-1], atol=1e-16)
        rotated = registered_directions([[.1, 0.]], orientation_rad=np.pi/2)[0]
        np.testing.assert_allclose(rotated[:2], [0., .1], atol=1e-16)
        result = response_matrix([[0., 0., .03]], [1e9], [1.], [1.], [[1e-5, 0.]])[0, 0]
        expected = np.exp(2j*np.pi*1e9*.03*1e-10/(1+np.sqrt(1-1e-10)))
        self.assertAlmostEqual(abs(result-expected), 0., delta=1e-13)

    def test_invalid_or_empty_weights_rejected(self):
        for weights in ([0., 0.], [1., -1.], [1., np.nan]):
            with self.assertRaises(ValueError):
                response_matrix([[0., 0., 0.]], [1e9, 1.1e9], weights, [1.], [[0., 0.]])


if __name__ == '__main__':
    unittest.main()
