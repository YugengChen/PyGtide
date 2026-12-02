# Data Provenance

This package contains processed model inputs and diagnostics, not all raw
upstream datasets. The files are organized so that the included PyGTide source
code can be run with the supplied mesh, bathymetry, drag, and load-Love-number
inputs.

## Mesh Files

Files in `mesh/` are structured rotated-grid mesh files used by PyGTide at
1/6, 1/12, 1/30, and 1/60 degree nominal resolution. They contain the grid
geometry and metric terms needed by the model.

## Bathymetry and Ice-Cavity Files

Files in `bathymetry/` are processed PyGTide input products mapped to the
rotated model grids. The experiment IDs encode the open-ocean bathymetry source
and the Antarctic ice-cavity source:

`R`: RTopo-2.0.4.

`G`: GEBCO 2025.

`B`: BedMachine Antarctica V04.1.

For example, `RB_30` uses an RTopo open-ocean bathymetric background and
BedMachine Antarctic ice-cavity geometry at 1/30 degree resolution. The mapping
from experiment IDs to files is given in `experiments.tsv`.

Primary upstream references include:

Schaffer, J., Timmermann, R., Arndt, J. E., Kristensen, S. S., Mayer, C.,
Morlighem, M., and Steinhage, D.: A global, high-resolution data set of ice
sheet topography, cavity geometry, and ocean bathymetry, Earth System Science
Data, 8, 543-557, https://doi.org/10.5194/essd-8-543-2016, 2016.

Schaffer, J., Timmermann, R., Arndt, J. E., Rosier, S. H. R., Anker, P. G. D.,
Callard, S. L., Davis, P. E. D., Dorschel, B., Grob, H., Hattermann, T.,
Hofstede, C. M., Kanzow, T., Kappelsberger, M. T., Lloyd, J. M., O Cofaigh, C.,
and Roberts, D. H.: An update to Greenland and Antarctic ice sheet topography,
cavity geometry, and global bathymetry (RTopo-2.0.4) [Data set], PANGAEA,
https://doi.org/10.1594/PANGAEA.905295, 2019.

GEBCO Compilation Group: The GEBCO_2025 Grid - a continuous terrain model for
oceans and land at 15 arc-second intervals, British Oceanographic Data Centre,
National Oceanography Centre, NERC, UK,
https://doi.org/10.5285/37c52e96-24ea-67ce-e063-7086abc05f29, 2025.

Morlighem, M., Rignot, E., Binder, T., Blankenship, D. D., Drews, R., Eagles,
G., Eisen, O., Ferraccioli, F., Forsberg, R., Fretwell, P., Goel, V.,
Greenbaum, J. S., Gudmundsson, H., Guo, J., Helm, V., Hofstede, C., Howat, I.,
Humbert, A., Jokat, W., Karlsson, N. B., Lee, W., Matsuoka, K., Millan, R.,
Mouginot, J., Paden, J., Pattyn, F., Roberts, J. L., Rosier, S., Ruppel, A.,
Seroussi, H., Smith, E. C., Steinhage, D., Sun, B., van den Broeke, M. R.,
van Ommen, T., van Wessem, M., and Young, D. A.: Deep glacial troughs and
stabilizing ridges unveiled beneath the margins of the Antarctic ice sheet,
Nature Geoscience, 13, 132-137,
https://doi.org/10.1038/s41561-019-0510-8, 2020.

## Internal-Tide Wave-Drag Files

Files in `drag/` contain the precomputed internal-tide wave-drag tensor fields
used by the experiments. They were generated within the PyGTide preprocessing
workflow from the experiment geometry and stratification inputs. The model uses
these tensors with `wave_drag_scale = 1.3` and excludes wave drag in water
shallower than 100 m in the supplied configuration.

Relevant method/data references include:

Nycander, J.: Generation of internal waves in the deep ocean by tides, Journal
of Geophysical Research: Oceans, 110, C10028,
https://doi.org/10.1029/2004JC002487, 2005.

Locarnini, R. A., Mishonov, A. V., Baranova, O. K., Boyer, T. P., Zweng, M. M.,
Garcia, H. E., Reagan, J. R., Seidov, D., Weathers, K. W., Paver, C. R., and
Smolyar, I. V.: World Ocean Atlas 2018, Volume 1: Temperature, NOAA Atlas
NESDIS 81, https://doi.org/10.25923/e5rn-9711, 2019.

Zweng, M. M., Reagan, J. R., Seidov, D., Boyer, T. P., Locarnini, R. A.,
Garcia, H. E., Mishonov, A. V., Baranova, O. K., Weathers, K. W., Paver, C. R.,
and Smolyar, I. V.: World Ocean Atlas 2018, Volume 2: Salinity, NOAA Atlas
NESDIS 82, https://doi.org/10.25923/9pgv-1224, 2019.

## Load Love Numbers

`love_numbers/PREM-LLNs-truncated.dat` contains PREM-based load Love-number
components through spherical-harmonic degree 5000. The columns are
`n, h, l, k, nl, nk`. PyGTide uses the vertical-displacement and
gravitational-potential load Love-number components to construct the SAL kernel.
The SAL calculation in the manuscript experiments is truncated at `L_max = 1024`.

The table corresponds to Wang et al. (2012) and to the file distributed with
gravity-toolkit.

Wang, H., Xiang, L., Jia, L., Jiang, L., Wang, Z., Hu, B., and Gao, P.:
Load Love numbers and Green's functions for elastic Earth models PREM, iasp91,
ak135, and modified models with refined crustal structure from Crust 2.0,
Computers & Geosciences, 49, 190-199,
https://doi.org/10.1016/j.cageo.2012.06.022, 2012.

Sutterley, T. C., Velicogna, I., Mohajerani, Y., and Lecomte, H.:
gravity-toolkit (Version 1.2.5) [Software], Zenodo,
https://doi.org/10.5281/zenodo.17342903, 2025.

## Diagnostics

Files in `diagnostics/` contain processed analysis fields used in the
manuscript:

`PyGtide_global_vec_error.nc`: global vector tidal error fields for the seven
experiments listed in `experiments.tsv`.

`PyGtide_RB60_dissipation.nc`: RB_60 dissipation fields, including
bottom-friction, internal-tide wave-drag, viscous, and total dissipation.

## External Evaluation Data

The FES2022b reference product is not redistributed here. To rerun the
evaluation script, obtain the official FES2022b M2 file and provide it with
`--fes-m2-file` or the `FES_M2_FILE` environment variable. RTopo bathymetry for
the deep/shallow evaluation mask should likewise be provided with
`--rtopo-file` or the `RTOPO_FILE` environment variable.
