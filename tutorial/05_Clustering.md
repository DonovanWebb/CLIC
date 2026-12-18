# Clustering

## Specified Number of Clusters

The default method for clustering images is to first heirarchically cluster images based on average distances between sinogram lines and and then flatten the heirarchical cluster to a desired number of flat clusters. As such a desired number of clusters must be set using the `--clusters` option. for the datasets provided. this value should be set to 3 as particle images of 3 different complexes are used.

## Unknown Number of Clusters (under development)

CLIC can be used if the desired number of clusters is not known. This can be done by not specifying the `--cluster` option. For unknown clustering the centroid of sinogram lines for each image in the reduced dimensionality space and unsupervised clustering algortihms are then used to perform clustering. there are 2 unsupervised clustering algorithms that can be employed; HDBSCAN and OPTICS. These can be set with the `--cluster-method` option. 