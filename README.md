# Mass profiles of perturbers in three strong lenses

This repository accompanies *Mass profiles of perturbers in three strong lenses*. It compares the aperture masses and projected slopes of dark perturbers in PJ011646, SDSS J0946+1006 and JVAS B1938+666 V, and tests how strongly the data distinguish their radial profiles.

## Reproduce the figures and the radio lens diagnostics

From the repository root, install the Python dependencies in a virtual environment and run the following commands. These calculations use the small numerical inputs supplied with the code.

    python -m pip install -r requirements.txt
    python three_lens_study/profile_test.py
    python physics/reproduce_b1938.py --critical-curves
    python three_lens_study/plot_results.py
    python three_lens_study/plot_system_tests.py
    python manuscript/figures/plot_measurements.py

The first command after installation matches circular profiles at each lens's observed radius. The radio calculation projects the supplied shells and evaluates the lens Jacobian. At 90 pc it recovers projected masses of 1,133,582 and 1,133,186 solar masses for the two configurations. On a 256 by 256 grid the extrema of the local critical curve shift by 2.63 and 4.80 microarcseconds. The five figures are written to manuscript/figures/.

## Refit the restored ALMA maps and check the optical search

    python three_lens_study/fetch_alma_maps.py
    python three_lens_study/pj_image_fit.py
    python three_lens_study/fetch_j0946.py
    python three_lens_study/check_observations.py

The four spectral-window maps for PJ011646 come from ALMA project 2022.1.01311.S. Each fit uses the restoring beam of its own image. The optical downloader retrieves the original smooth fits, the 25-cell search grids and the refined fits for four J0946 configurations at a pinned upstream revision. The hashes of the observational inputs used in this study appear in three_lens_study/input_manifest.json. The PDF figure scripts can also run directly from the supplied fit summaries. [ALMA archive](https://almascience.nrao.edu/aq/) · [Public optical fits](https://github.com/Jammy2211/autolens_subhalo/tree/6537736571db428e01a7b04a6dfe682e3886d628)

To repeat the optical-to-millimetre registration for PJ011646, place the continuum FITS file at three_lens_study/data/pj_band7.fits and run the registration script with the version-one observational paper. The vector contour extraction accepts the version-one three-lens comparison paper. Both scripts record the digest of the input PDF. [ALMA continuum image](https://almascience.nao.ac.jp/dataPortal/member.uid___A001_X2d20_X1204._PJ011646.8__sci.spw5_7_9_11.cont.I.pbcor.fits) · [Amvrosiadis et al.](https://arxiv.org/abs/2605.21212v1) · [Tekverk et al.](https://arxiv.org/abs/2610.31881v1)

    python three_lens_study/register_pj.py path/to/2605.21212v1.pdf
    python three_lens_study/extract_contours.py path/to/2610.31881v1.pdf

## Scientific code and data provenance

- The three_lens_study directory contains the contour extraction, circular mass profiles, finite-window slope matching, secondary aperture tests, image fitting, optical evidence comparisons and figure scripts. The optical 0.63 kpc and 1 kpc constraints use the same imaging observations. [Minor 2025](https://doi.org/10.3847/1538-4357/adb1b6)
- The physics directory contains the scattering and heat transport calculations, spherical halo evolution, projected lens mapping, frequency-averaged visibility operators, source and gain fitting, and critical-curve diagnostics. The b1938 subdirectory holds the numerical lens settings, spherical shell masses and reference mass lookup used by reproduce_b1938.py. The original full-row radio workflow uses experiment GM068 and derived visibility matrices. Repeating the original visibility optimisation requires preparing those data products separately. [GM068 observing archive](https://archive.jive.nl/scripts/toPipe.php?exp=GM068_111106&pass=gm068)
- The manuscript/figures directory supplies the code and compact numerical series for the appendix figures. The public repository distributes source code and reduced numerical inputs. The original observations are available through their respective archives.

Two analytic visibility-operator test suites can be run from the repository root.

    python -m unittest discover -s physics -p test_averaged_visibility_operator.py
    python -m unittest discover -s physics -p test_phase3_registered_visibility_operator.py

