Python examples
===============

The five scripts use the L-alanine data bundled with formfactory. Each runs on a CPU in
under a minute once the density model is cached. The first run downloads the model.

To run the examples locally, install the plotting packages and structure viewer
alongside formfactory.

.. code-block:: console

   $ pip install matplotlib "chemiscope>=1.1" ase

Start with :doc:`plot_form_factors` to see which atoms gain or lose electrons.
The :doc:`plot_deformation_density` example locates those changes in real space,
along bonds and around lone pairs.

Use :doc:`plot_tables` to write the reflection corrections that SHELXL reads and
the atomic form factors that Olex2 reads. Then compare
:doc:`plot_electron_form_factors` with the X-ray results to see why low-angle
electron diffraction is especially sensitive to atomic charge.

Finish with :doc:`plot_refinement`, which uses the experimental engine to compare
the X-ray fit and X–H distances from spherical and ML form factors. For a workflow
in SHELXL, ShelXle or Olex2, see the :doc:`/tutorials/index`.
