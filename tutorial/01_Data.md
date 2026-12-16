# Data 

## Provided datasets

Two versions of the same heterogeneous particle dataset has been provided for this tutorial.
The dataset in question is a set of 3 different ribosome complexes and the versions are a noiseless projection set and a simulated EM set. The EM set is taken directly from the Ribosembly dataset in the CryoBench benchmarking database. The projection set are projections of the 3d voxel densities of these complexes, also provided in the cryobench database. 1000 particle images are taken for each complex in both sets all at random orientations. They are stored as image stacks in `.mrcs` files, one for each complex. The datasets can be found [here](https://zenodo.org/records/25201179) 

## Data requirements

If you wish to use your own data the following format is required:

1. Images should be of particles only. 
2. Images should be stored in MRC file format either as stacks or single images.
3. Image file paths can be supplied as either directory path, a text file containing a list of files or STAR file format.
4. Particles should be centred in images, unless a STAR file with recentering information is provided. 