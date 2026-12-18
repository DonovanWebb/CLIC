# Dimensional Reduction

## Reduction Method

Dimensional reduction of the sinogram lines can be performed in CLIC using a number of different methods including PCA, UMAP, TSNE, LLE, ISOMAP, MDS and TRIMAP. There is also an option to run PCA and UMAP concurrently. The method can be specified using the `--model` option. Note that if the PCA+UMAP option is two `cent_reddim.npy` files will be produced `cent_reddim0.npy` for the PCA reduction and `cent_reddim1.npy` for the UMAP reduction. 


## Number of Components
The resultant number of dimensions of the reduction can be specified using the `--comps` option. If the PCA+UMAP method is used for reduction, the numbers of components for the PCA and UMAP methods should both be provided seperated by a comma:


### Command 1
```bash
clic-run --dataset path/to/particle_dir --num 2000 --model PCA+UMAP --lowpass 10 --highpass 50 --comps 80,3 --gpu --clusters 3
```

In command 1 the PCA+UMAP reduction methodology is specified with 80 components for the PCA reduction and 3 components for the UMAP reduction. 

## Further UMAP options

Further parameters can be set specifically for UMAP reduction. In particular the minimum distance and the number of nearest neighbours which can be set by the `--min-distance` and `--nearest-neighbours` options respectively. These options effect how much local and global connections are considered in the UMAP algorithm. More information on how these parameters effect the dimentsional reduction can be found [here](https://umap-learn.readthedocs.io/en/latest/parameters.html?googsrc=ai-uk)
